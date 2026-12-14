//! OpenAI-совместимый loopback API для локальной модели DI-NET (M5 v3).
//!
//! Маршруты: `GET /v1/models`, `POST /v1/chat/completions` (обычный и
//! SSE-стриминг, `tools`/`tool_calls`), `POST /v1/completions` (сырой
//! промпт, FIM через `suffix`, стриминг), `POST /v1/embeddings`
//! (эмбеддинги GGUF-модели для локального RAG кода), `GET /health`.
//! Сервер слушает только loopback, аккаунтов/биллинга/телеметрии нет;
//! тело запроса и ответа не логируется.
//!
//! Инструменты — честный промпт-протокол `<tool_call>`: llama.cpp 0.1.160
//! не передаёт `tools` в Jinja-шаблон, поэтому сервер сам добавляет
//! system-инструкцию, разбирает вызовы и возвращает их клиенту. Исполняет
//! инструмент клиент. С фичей `p2p` запрос может уйти в рой
//! (`--swarm`); при молчании роя отвечает локальная модель, а ответ несёт
//! провенанс `dinet.network`. v2c: `tool_choice` `required`/именованный,
//! `response_format=json_object` ограничен настоящей GBNF-грамматикой
//! llama.cpp. v2d: `n` 1..=8 — варианты считаются последовательно и
//! локально (рой не спрашивается), usage суммируется честно. v2e: выбор
//! узла роя по локальной подписанной репутации; `quality` в `/v1/models`
//! честно `null`, пока качество удалённых моделей не измерено. v2f:
//! опциональный обмен подписанными снапшотами наблюдений (`--rep-gossip`)
//! с потолками вклада. v2g: сеть (запросы к рою и приём) включена по
//! умолчанию в p2p-сборке (`--no-swarm`/`--no-swarm-serve` выключают),
//! `--quality-probe` измеряет 9 rule-based задач локально, `--quality-gate`
//! не даёт включить роль сервера ниже порога. v3: `/v1/embeddings` на
//! GGUF (mean pooling + L2, батчи, `float`/`base64`), toy честно 400.
//! Неподдержанное отклоняется явно, а не игнорируется.

use dinet_chat::{ChatModel, ToyChatModel};
use dinet_llama::{Embedding, GenOptions, GenStats, LlamaChatModel};
use std::io::{Read, Write};

#[cfg(feature = "p2p")]
pub mod swarm;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Максимальный заголовок запроса: защита от медленного/огромного мусора.
pub const MAX_HEADER: usize = 64 * 1024;
/// Максимальное тело JSON: 1 МиБ, как у импорта документов.
pub const MAX_BODY: usize = 1024 * 1024;
/// Дефолтный лимит генерации, если запрос не задал `max_tokens`.
pub const DEFAULT_MAX_TOKENS: usize = 128;
/// Версия контракта API: показывается в `/health` и `dinet.api` модели.
pub const API_VERSION: &str = "v3";

// ---------------------------------------------------------------------------
// Модель
// ---------------------------------------------------------------------------

/// Локальный бэкенд: настоящая GGUF через llama.cpp или toy-полигон.
pub enum Backend {
    Toy(ToyChatModel),
    Llama(Box<LlamaChatModel>),
}

impl Backend {
    /// Имя бэкенда для `/v1/models` и журнала.
    pub fn name(&self) -> &'static str {
        match self {
            Backend::Toy(_) => "toy",
            Backend::Llama(_) => "llama.cpp",
        }
    }

    /// Формат промпта: у toy — шаблонный, у GGUF — реальный chat-template.
    pub fn prompt_mode(&self) -> &'static str {
        match self {
            Backend::Toy(_) => "toy",
            Backend::Llama(m) => m.prompt_mode(),
        }
    }

    /// Один ход по сообщениям OpenAI. Ошибка — текст для JSON, не паника.
    pub fn complete(
        &mut self,
        messages: &[(String, String)],
        gen: &GenOptions,
    ) -> Result<(String, GenStats), String> {
        match self {
            Backend::Toy(m) => {
                let user = messages
                    .iter()
                    .rev()
                    .find(|(role, _)| role == "user")
                    .map(|(_, content)| content.as_str())
                    .ok_or_else(|| "messages: нет user-сообщения".to_string())?;
                let context: Vec<String> = messages
                    .iter()
                    .filter(|(role, _)| role == "user" || role == "assistant")
                    .map(|(_, content)| content.clone())
                    .collect();
                let mut text = m.respond(user, &context);
                if let Some(p) = first_stop(&text, &gen.stop) {
                    text.truncate(p);
                }
                // toy не имеет токенизатора: usage — честная оценка по
                // словам, а не «токены модели» (это указано в docs).
                let prompt_tokens = messages.iter().map(|(_, c)| words(c)).sum();
                let completion_tokens = words(&text);
                Ok((
                    text,
                    GenStats {
                        prompt_tokens,
                        generated_tokens: completion_tokens,
                        ..GenStats::default()
                    },
                ))
            }
            Backend::Llama(m) => m.bench_messages(messages, gen),
        }
    }

    /// Есть ли у модели FIM-токены (prefix/suffix/middle).
    pub fn fim_supported(&self) -> bool {
        match self {
            Backend::Toy(_) => false,
            Backend::Llama(m) => m.fim_supported(),
        }
    }

    /// Может ли бэкенд гарантировать JSON-объект грамматикой декодера.
    /// У toy грамматики нет, поэтому `json_object` — явная ошибка.
    pub fn json_supported(&self) -> bool {
        matches!(self, Backend::Llama(_))
    }

    /// Сырой completion по готовому промпту, без chat-template.
    /// Нужен `/v1/completions` и FIM.
    pub fn complete_prompt(
        &mut self,
        prompt: &str,
        gen: &GenOptions,
    ) -> Result<(String, GenStats), String> {
        match self {
            Backend::Toy(m) => {
                let mut text = m.respond(prompt, &[]);
                if let Some(p) = first_stop(&text, &gen.stop) {
                    text.truncate(p);
                }
                let prompt_tokens = words(prompt);
                let completion_tokens = words(&text);
                Ok((
                    text,
                    GenStats {
                        prompt_tokens,
                        generated_tokens: completion_tokens,
                        ..GenStats::default()
                    },
                ))
            }
            Backend::Llama(m) => m.bench_prompt(prompt, gen),
        }
    }

    /// FIM-completion: `<|fim_prefix|>…<|fim_suffix|>…<|fim_middle|>`.
    /// `Err`, если у модели нет FIM-токенов — вызывающий отдаёт 400.
    pub fn complete_fim(
        &mut self,
        prefix: &str,
        suffix: &str,
        gen: &GenOptions,
    ) -> Result<(String, GenStats), String> {
        match self {
            Backend::Toy(_) => Err("suffix не поддержан: у toy-режима нет FIM".to_string()),
            Backend::Llama(m) => {
                let prompt = m
                    .fim_prompt(prefix, suffix)
                    .ok_or_else(|| "suffix не поддержан этой моделью: нет FIM-токенов".to_string())?;
                m.bench_prompt(&prompt, gen)
            }
        }
    }

    /// Один ход по запросу роя: та же модель, тот же путь, что у HTTP.
    /// Вызывается только при явном `--swarm-serve`.
    pub fn complete_ask(&mut self, ask: &SwarmAsk) -> Result<(String, GenStats), String> {
        match ask {
            SwarmAsk::Chat { messages, gen } => {
                if gen.json && !self.json_supported() {
                    return Err(
                        "response_format=json_object требует GGUF-модель \
                         (у toy нет грамматики)"
                            .to_string(),
                    );
                }
                self.complete(messages, gen)
            }
            SwarmAsk::Completion { prompt, suffix, gen } => match suffix {
                Some(suffix) => self.complete_fim(prompt, suffix, gen),
                None => self.complete_prompt(prompt, gen),
            },
        }
    }

    /// Эмбеддинги текстов для локального RAG. У toy их нет: честная
    /// ошибка, а не псевдовектор из хеша.
    pub fn embed_texts(&mut self, texts: &[String]) -> Result<Vec<Embedding>, String> {
        match self {
            Backend::Toy(_) => Err(
                "embeddings: toy-режим не считает векторы; укажите --model PATH.gguf"
                    .to_string(),
            ),
            Backend::Llama(m) => m.embed_texts(texts),
        }
    }

    /// Может ли бэкенд считать настоящие эмбеддинги (только GGUF).
    pub fn embeddings_supported(&self) -> bool {
        matches!(self, Backend::Llama(_))
    }

    /// Потоковый ход по сообщениям: куски — уже валидный UTF-8.
    pub fn stream_messages(
        &mut self,
        messages: &[(String, String)],
        gen: &GenOptions,
        on: &mut dyn FnMut(&str),
    ) -> Result<GenStats, String> {
        match self {
            Backend::Llama(m) => return m.stream_messages(messages, gen, on),
            Backend::Toy(_) => {}
        }
        let (text, stats) = self.complete(messages, gen)?;
        if !text.is_empty() {
            on(&text);
        }
        Ok(stats)
    }

    /// Потоковый сырой completion.
    pub fn stream_prompt(
        &mut self,
        prompt: &str,
        gen: &GenOptions,
        on: &mut dyn FnMut(&str),
    ) -> Result<GenStats, String> {
        match self {
            Backend::Llama(m) => return m.stream_prompt(prompt, gen, on),
            Backend::Toy(_) => {}
        }
        let (text, stats) = self.complete_prompt(prompt, gen)?;
        if !text.is_empty() {
            on(&text);
        }
        Ok(stats)
    }

    /// Потоковый FIM-completion; ошибка — до первого куска.
    pub fn stream_fim(
        &mut self,
        prefix: &str,
        suffix: &str,
        gen: &GenOptions,
        on: &mut dyn FnMut(&str),
    ) -> Result<GenStats, String> {
        match self {
            Backend::Toy(_) => Err("suffix не поддержан: у toy-режима нет FIM".to_string()),
            Backend::Llama(m) => {
                let prompt = m
                    .fim_prompt(prefix, suffix)
                    .ok_or_else(|| "suffix не поддержан этой моделью: нет FIM-токенов".to_string())?;
                m.stream_prompt(&prompt, gen, on)
            }
        }
    }
}

fn first_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s))
        .min()
}

fn words(s: &str) -> usize {
    s.split_whitespace().count()
}

// ---------------------------------------------------------------------------
// Провенанс роя
// ---------------------------------------------------------------------------

/// Успешный ответ узла роя. `peer` — короткий hex адреса (pubkey), не
/// отдельная учётная запись; `model`/`backend` — ЧУЖИЕ, не локальные.
#[derive(Debug, Clone, PartialEq)]
pub struct SwarmOutcome {
    pub text: String,
    pub stats: GenStats,
    pub peer: String,
    pub model: String,
    pub backend: String,
    /// Как выбран этот узел: `broadcast`, `reputation` или
    /// `broadcast-discovery` (в режиме репутации ещё не было известных).
    pub selected_by: String,
}

/// Чем закончилась попытка спросить рой для одного HTTP-запроса.
#[derive(Debug, Clone, PartialEq)]
pub enum SwarmAttempt {
    /// Сеть выключена (`--swarm` не задан): форма ответа — как в v2a.
    Off,
    /// Ответ дал удалённый узел; локальная модель не вызывалась.
    Used(SwarmOutcome),
    /// Рой не ответил; локальная модель отработала сама. Строка — причина
    /// для `dinet.network.reason` (timeout, ошибка удалённой модели и т.п.).
    Fallback(String),
}

impl SwarmAttempt {
    /// JSON-провенанс для ответа/финального SSE-чанка. `None` — сеть
    /// выключена, и форма v2a не меняется.
    fn net_json(&self) -> Option<String> {
        match self {
            SwarmAttempt::Off => None,
            SwarmAttempt::Used(o) => Some(format!(
                "{{\"network\":\"swarm\",\"peer\":{},\"model\":{},\"backend\":{},\
                 \"selected_by\":{}}}",
                json_str(&o.peer),
                json_str(&o.model),
                json_str(&o.backend),
                json_str(&o.selected_by)
            )),
            SwarmAttempt::Fallback(reason) => Some(format!(
                "{{\"network\":\"local-fallback\",\"reason\":{}}}",
                json_str(reason)
            )),
        }
    }
}

/// Один сгенерированный вариант чата: готовые `wire`-вызовы и статистика.
struct ChatVariant {
    content: Option<String>,
    calls: Vec<WireToolCall>,
    stats: GenStats,
    finish: &'static str,
}

// ---------------------------------------------------------------------------
// Конфигурация и общий сервер
// ---------------------------------------------------------------------------

/// Настройки API-сервера. Меняются только при запуске.
#[derive(Debug, Clone)]
pub struct Config {
    /// id модели в `/v1/models` и ответах.
    pub model_name: String,
    /// Необязательный локальный bearer-токен.
    pub token: Option<String>,
    /// Верхняя граница `max_tokens` (обычно ctx_len - запас).
    pub max_tokens_cap: usize,
    /// Измеренное качество локальной модели (`--quality-probe` или
    /// `--quality-gate`). `None` — зонд не запускали, честно
    /// `quality:null`.
    pub quality: Option<dinet_llama::quality::QualitySummary>,
    /// Гейт роли сервера (`--quality-gate N`): роль `--swarm-serve`
    /// включается только при `pass >= required`. `None` — гейта нет.
    pub quality_gate: Option<QualityGate>,
}

/// Результат локального гейта роли. Не сертификат: 9 rule-based задач,
/// привязанных к SHA-256 модели.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualityGate {
    pub required: usize,
    pub passed: usize,
    pub total: usize,
}

impl QualityGate {
    pub fn ok(&self) -> bool {
        self.passed >= self.required
    }
}

/// Общее состояние: модель под мьютексом, конфиг, счётчик id.
pub struct Shared {
    /// Модель делят HTTP-потоки и responder роя, поэтому `Arc<Mutex<_>>`.
    backend: Arc<Mutex<Backend>>,
    cfg: Config,
    created: u64,
    counter: AtomicU64,
    /// Ручка роя (только с фичей `p2p`). `Some` и при `--swarm-serve`
    /// без `--swarm`: тогда входящие запросы обслуживаются, а исходящих нет.
    #[cfg(feature = "p2p")]
    swarm: Option<Arc<swarm::SwarmHandle>>,
}

/// Ответ на запрос: готовый JSON либо план SSE-потока.
pub enum Reply {
    Json(Response),
    Sse(SseReply),
}

/// Что именно стримить. Форма запроса уже проверена, поэтому ошибки
/// (400/404) уходят обычным JSON до открытия SSE-потока. `net` — итог
/// попытки роя, чтобы финальный чанк нёс честный провенанс.
pub enum SseReply {
    Chat {
        parsed: ChatRequest,
        net: Box<SwarmAttempt>,
    },
    Completion {
        parsed: CompletionRequest,
        net: Box<SwarmAttempt>,
    },
}

impl Shared {
    pub fn new(backend: Backend, cfg: Config) -> Arc<Self> {
        Arc::new(Shared {
            backend: Arc::new(Mutex::new(backend)),
            cfg,
            created: now_unix(),
            counter: AtomicU64::new(0),
            #[cfg(feature = "p2p")]
            swarm: None,
        })
    }

    /// Сервер с роем: модель уже в `Arc`, чтобы responder мог её делить
    /// с HTTP-потоками без копирования весов.
    #[cfg(feature = "p2p")]
    pub fn with_swarm(
        backend: Arc<Mutex<Backend>>,
        cfg: Config,
        swarm: Arc<swarm::SwarmHandle>,
    ) -> Arc<Self> {
        Arc::new(Shared {
            backend,
            cfg,
            created: now_unix(),
            counter: AtomicU64::new(0),
            swarm: Some(swarm),
        })
    }

    fn lock_backend(&self) -> MutexGuard<'_, Backend> {
        // Отравленный мьютекс не должен ронять сервер: модель можно
        // продолжить использовать, а паника уже залогирована.
        self.backend.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Спросить рой до локальной генерации. Сеть выключена → `Off`
    /// (форма v2a), включена и ответа нет → `Fallback` с причиной:
    /// локальная модель обязана ответить, а не вернуть 500.
    #[cfg(feature = "p2p")]
    fn ask_swarm(&self, ask: &SwarmAsk) -> SwarmAttempt {
        let Some(handle) = &self.swarm else {
            return SwarmAttempt::Off;
        };
        if !handle.ask_enabled() {
            return SwarmAttempt::Off;
        }
        match handle.ask(ask) {
            Ok(outcome) => SwarmAttempt::Used(outcome),
            Err(e) => {
                eprintln!("[openai] swarm: {e}; локальный fallback");
                SwarmAttempt::Fallback(e)
            }
        }
    }

    #[cfg(not(feature = "p2p"))]
    fn ask_swarm(&self, _ask: &SwarmAsk) -> SwarmAttempt {
        SwarmAttempt::Off
    }

    /// Провенанс для запроса, который не идёт в рой по устройству
    /// (например, `n>1`). Если сеть включена, честно помечаем локальный
    /// ответ, а не притворяемся, что спрашивали рой.
    fn local_net(&self, reason: &str) -> SwarmAttempt {
        #[cfg(feature = "p2p")]
        if let Some(h) = &self.swarm {
            if h.ask_enabled() {
                return SwarmAttempt::Fallback(reason.to_string());
            }
        }
        #[cfg(not(feature = "p2p"))]
        let _ = reason;
        SwarmAttempt::Off
    }

    fn network_label(&self) -> &'static str {
        #[cfg(feature = "p2p")]
        if let Some(h) = &self.swarm {
            if h.ask_enabled() {
                return "swarm";
            }
        }
        "off"
    }

    fn serve_label(&self) -> bool {
        #[cfg(feature = "p2p")]
        if let Some(h) = &self.swarm {
            return h.serve_enabled();
        }
        false
    }

    /// Режим выбора узла; без сети — `off`.
    fn selection_label(&self) -> &'static str {
        #[cfg(feature = "p2p")]
        if let Some(h) = &self.swarm {
            if h.ask_enabled() {
                return h.selection_label();
            }
        }
        "off"
    }

    fn known_servers(&self) -> usize {
        #[cfg(feature = "p2p")]
        if let Some(h) = &self.swarm {
            if h.ask_enabled() {
                return h.known_servers();
            }
        }
        0
    }

    fn rep_gossip_label(&self) -> bool {
        #[cfg(feature = "p2p")]
        if let Some(h) = &self.swarm {
            if h.ask_enabled() {
                return h.gossip_enabled();
            }
        }
        false
    }

    fn gossip_reporters(&self) -> usize {
        #[cfg(feature = "p2p")]
        if let Some(h) = &self.swarm {
            if h.ask_enabled() {
                return h.gossip_reporters();
            }
        }
        0
    }

    fn gossip_peers(&self) -> usize {
        #[cfg(feature = "p2p")]
        if let Some(h) = &self.swarm {
            if h.ask_enabled() {
                return h.gossip_peers();
            }
        }
        0
    }

    /// Измеренное качество (или `null`) — компактный JSON-объект.
    fn quality_json(&self) -> String {
        self.cfg
            .quality
            .as_ref()
            .map(dinet_llama::quality::QualitySummary::to_json)
            .unwrap_or_else(|| "null".to_string())
    }

    fn quality_source_label(&self) -> &'static str {
        if self.cfg.quality.is_some() {
            dinet_llama::quality::SOURCE
        } else {
            "not-measured"
        }
    }

    fn quality_gate_json(&self) -> String {
        match &self.cfg.quality_gate {
            Some(g) => format!(
                "{{\"required\":{},\"pass\":{},\"total\":{},\"ok\":{}}}",
                g.required,
                g.passed,
                g.total,
                g.ok()
            ),
            None => "null".to_string(),
        }
    }

    fn authorized(&self, req: &Request) -> bool {
        let Some(expected) = self.cfg.token.as_deref() else {
            return true;
        };
        let Some(value) = req.header("authorization") else {
            return false;
        };
        let mut parts = value.splitn(2, ' ');
        let scheme = parts.next().unwrap_or("");
        let got = parts.next().unwrap_or("").trim();
        scheme.eq_ignore_ascii_case("bearer") && token_eq(got.as_bytes(), expected.as_bytes())
    }

    fn next_id(&self, prefix: &str) -> String {
        format!(
            "{prefix}-{}-{}",
            self.created,
            self.counter.fetch_add(1, Ordering::Relaxed) + 1
        )
    }

    /// Проверка `model`: None — использовать загруженную; чужой id — 404.
    fn model_mismatch(&self, model: &Option<String>) -> Option<Response> {
        match model {
            Some(m) if m != &self.cfg.model_name => Some(Response::error(
                404,
                &format!(
                    "модель {m:?} не найдена; доступна {:?}",
                    self.cfg.model_name
                ),
                "invalid_request_error",
                Some("model_not_found"),
            )),
            _ => None,
        }
    }

    /// Обработчик запроса: чистый (без сокета), поэтому тестируется
    /// на toy-бэкенде без модели и сети.
    pub fn handle(&self, req: &Request) -> Reply {
        if req.path == "/health" || req.path == "/" {
            return Reply::Json(Response::ok(format!(
                "{{\"status\":\"ok\",\"service\":\"dinet-openai\",\"api\":{},\
                 \"model\":{},\"network\":{},\"swarm_serve\":{},\
                 \"selection\":{},\"known_servers\":{},\"rep_gossip\":{},\
                 \"gossip_reporters\":{},\"gossip_peers\":{},\
                 \"quality\":{},\"quality_source\":{},\"quality_gate\":{}}}",
                json_str(API_VERSION),
                json_str(&self.cfg.model_name),
                json_str(self.network_label()),
                self.serve_label(),
                json_str(self.selection_label()),
                self.known_servers(),
                self.rep_gossip_label(),
                self.gossip_reporters(),
                self.gossip_peers(),
                self.quality_json(),
                json_str(self.quality_source_label()),
                self.quality_gate_json()
            )));
        }
        if !self.authorized(req) {
            return Reply::Json(Response::error(
                401,
                "неверный или отсутствующий bearer-токен",
                "invalid_request_error",
                Some("invalid_api_key"),
            ));
        }
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/v1/models") => Reply::Json(Response::ok(format!(
                "{{\"object\":\"list\",\"data\":[{}]}}",
                self.model_json()
            ))),
            ("GET", path) if path.starts_with("/v1/models/") => {
                let id = &path["/v1/models/".len()..];
                if id == self.cfg.model_name {
                    Reply::Json(Response::ok(self.model_json()))
                } else {
                    Reply::Json(Response::error(
                        404,
                        &format!("модель {id:?} не найдена"),
                        "invalid_request_error",
                        Some("model_not_found"),
                    ))
                }
            }
            ("POST", "/v1/chat/completions") => self.chat(req),
            ("POST", "/v1/completions") => self.completions(req),
            ("POST", "/v1/embeddings") => self.embeddings(req),
            (_, path) if path.starts_with("/v1/") => Reply::Json(Response::error(
                404,
                &format!("неизвестный маршрут: {path}"),
                "invalid_request_error",
                None,
            )),
            _ => Reply::Json(Response::error(404, "не найдено", "invalid_request_error", None)),
        }
    }

    fn model_json(&self) -> String {
        let (backend, prompt_mode) = {
            let b = self.lock_backend();
            (b.name(), b.prompt_mode())
        };
        format!(
            "{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"dinet\",\
             \"dinet\":{{\"api\":{},\"backend\":{},\"prompt_mode\":{},\"network\":{},\
             \"swarm_serve\":{},\"selection\":{},\"known_servers\":{},\
             \"rep_gossip\":{},\"gossip_reporters\":{},\"gossip_peers\":{},\
             \"cost\":0,\"quality\":{},\"quality_source\":{},\
             \"quality_gate\":{}}}}}",
            json_str(&self.cfg.model_name),
            self.created,
            json_str(API_VERSION),
            json_str(backend),
            json_str(prompt_mode),
            json_str(self.network_label()),
            self.serve_label(),
            json_str(self.selection_label()),
            self.known_servers(),
            self.rep_gossip_label(),
            self.gossip_reporters(),
            self.gossip_peers(),
            self.quality_json(),
            json_str(self.quality_source_label()),
            self.quality_gate_json()
        )
    }

    fn chat(&self, req: &Request) -> Reply {
        let parsed = match parse_chat_request(&req.body, self.cfg.max_tokens_cap) {
            Ok(p) => p,
            Err(e) => {
                return Reply::Json(Response::error(400, &e, "invalid_request_error", None));
            }
        };
        if let Some(resp) = self.model_mismatch(&parsed.model) {
            return Reply::Json(resp);
        }
        let net = if parsed.n > 1 {
            self.local_net("n>1: варианты считает локальная модель последовательно")
        } else {
            self.ask_swarm(&SwarmAsk::Chat {
                messages: parsed.messages.clone(),
                gen: parsed.gen.clone(),
            })
        };
        // JSON-объект гарантирует только GGUF-грамматика. Если роя нет
        // (или он не ответил), toy-бэкенд — явная ошибка до SSE/генерации.
        if parsed.json
            && !matches!(&net, SwarmAttempt::Used(_))
            && !self.lock_backend().json_supported()
        {
            return Reply::Json(Response::error(
                400,
                "response_format=json_object требует GGUF-модель: у toy нет грамматики",
                "invalid_request_error",
                Some("unsupported_parameter"),
            ));
        }
        if parsed.stream {
            return Reply::Sse(SseReply::Chat {
                parsed,
                net: Box::new(net),
            });
        }
        if parsed.n > 1 {
            let mut choices = Vec::with_capacity(parsed.n);
            let mut all_stats = Vec::with_capacity(parsed.n);
            for index in 0..parsed.n {
                let variant = match self.chat_variant(&parsed, index) {
                    Ok(v) => v,
                    Err((e, code)) => {
                        return Reply::Json(Response::error(
                            500,
                            &e,
                            "server_error",
                            Some(code),
                        ));
                    }
                };
                all_stats.push(variant.stats.clone());
                choices.push(format!(
                    "{{\"index\":{index},\"message\":{},\"finish_reason\":{}}}",
                    assistant_message_json(
                        variant.content.as_deref(),
                        &variant.calls
                    ),
                    json_str(variant.finish)
                ));
            }
            let created = now_unix();
            let id = self.next_id("chatcmpl");
            let usage = aggregate_usage(&all_stats);
            let dinet = net
                .net_json()
                .map(|j| format!(",\"dinet\":{j}"))
                .unwrap_or_default();
            return Reply::Json(Response::ok(format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\
                 \"model\":{},\"choices\":[{}],\"usage\":{{\"prompt_tokens\":{},\
                 \"completion_tokens\":{},\"total_tokens\":{}}}{dinet}}}",
                json_str(&id),
                created,
                json_str(&self.cfg.model_name),
                choices.join(","),
                usage.prompt_tokens,
                usage.generated_tokens,
                usage.prompt_tokens + usage.generated_tokens
            )));
        }
        let (text, stats) = match &net {
            SwarmAttempt::Used(o) => (o.text.clone(), o.stats.clone()),
            _ => {
                let mut backend = self.lock_backend();
                match backend.complete(&parsed.messages, &parsed.gen) {
                    Ok(v) => v,
                    Err(e) => {
                        return Reply::Json(Response::error(500, &e, "server_error", None));
                    }
                }
            }
        };
        if parsed.json {
            if let Err(e) = ensure_json_object(&text) {
                return Reply::Json(Response::error(
                    500,
                    &e,
                    "server_error",
                    Some("invalid_json"),
                ));
            }
        }
        let tools_active = !parsed.tools.is_empty() && parsed.tool_choice.calls_allowed();
        let (content, calls) = if tools_active {
            match apply_tool_choice(&text, &parsed.tools, &parsed.tool_choice) {
                Ok((content, calls)) => (content, self.wire_calls(&calls)),
                Err(e) => {
                    return Reply::Json(Response::error(
                        500,
                        &e,
                        "server_error",
                        Some("tool_choice_unmet"),
                    ));
                }
            }
        } else {
            (Some(text), Vec::new())
        };
        let finish = if !calls.is_empty() {
            "tool_calls"
        } else if stats.stopped_by_limit {
            "length"
        } else {
            "stop"
        };
        let message = assistant_message_json(content.as_deref(), &calls);
        let created = now_unix();
        let id = self.next_id("chatcmpl");
        let prompt = stats.prompt_tokens;
        let completion = stats.generated_tokens;
        let dinet = net
            .net_json()
            .map(|j| format!(",\"dinet\":{j}"))
            .unwrap_or_default();
        Reply::Json(Response::ok(format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\
             \"model\":{},\"choices\":[{{\"index\":0,\"message\":{},\
             \"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\
             \"completion_tokens\":{},\"total_tokens\":{}}}{dinet}}}",
            json_str(&id),
            created,
            json_str(&self.cfg.model_name),
            message,
            json_str(finish),
            prompt,
            completion,
            prompt + completion
        )))
    }

    /// Присвоить вызовам wire-id вида `call-<created>-<n>`.
    fn wire_calls(&self, calls: &[ModelToolCall]) -> Vec<WireToolCall> {
        calls
            .iter()
            .map(|c| WireToolCall {
                id: self.next_id("call"),
                name: c.name.clone(),
                arguments: c.arguments.clone(),
            })
            .collect()
    }

    /// Сгенерировать и проверить один вариант чата. Ошибка несёт код для
    /// OpenAI-формы (`server_error`/`invalid_json`/`tool_choice_unmet`).
    fn chat_variant(
        &self,
        parsed: &ChatRequest,
        index: usize,
    ) -> Result<ChatVariant, (String, &'static str)> {
        let gen = choice_gen(&parsed.gen, index);
        let (text, stats) = {
            let mut backend = self.lock_backend();
            backend
                .complete(&parsed.messages, &gen)
                .map_err(|e| (e, "server_error"))?
        };
        if parsed.json {
            ensure_json_object(&text).map_err(|e| (e, "invalid_json"))?;
        }
        let tools_active =
            !parsed.tools.is_empty() && parsed.tool_choice.calls_allowed();
        let (content, calls) = if tools_active {
            let (content, calls) =
                apply_tool_choice(&text, &parsed.tools, &parsed.tool_choice)
                    .map_err(|e| (e, "tool_choice_unmet"))?;
            (content, self.wire_calls(&calls))
        } else {
            (Some(text), Vec::new())
        };
        let finish = if !calls.is_empty() {
            "tool_calls"
        } else if stats.stopped_by_limit {
            "length"
        } else {
            "stop"
        };
        Ok(ChatVariant { content, calls, stats, finish })
    }

    /// Сгенерировать один вариант completion (при наличии `suffix` — FIM).
    fn completion_variant(
        &self,
        parsed: &CompletionRequest,
        index: usize,
    ) -> Result<(String, GenStats, &'static str), String> {
        let gen = choice_gen(&parsed.gen, index);
        let mut backend = self.lock_backend();
        let (text, stats) = match &parsed.suffix {
            Some(suffix) => backend.complete_fim(&parsed.prompt, suffix, &gen),
            None => backend.complete_prompt(&parsed.prompt, &gen),
        }?;
        let finish = if stats.stopped_by_limit { "length" } else { "stop" };
        Ok((text, stats, finish))
    }

    fn completions(&self, req: &Request) -> Reply {
        let parsed = match parse_completion_request(&req.body, self.cfg.max_tokens_cap) {
            Ok(p) => p,
            Err(e) => {
                return Reply::Json(Response::error(400, &e, "invalid_request_error", None));
            }
        };
        if let Some(resp) = self.model_mismatch(&parsed.model) {
            return Reply::Json(resp);
        }
        let net = if parsed.n > 1 {
            self.local_net("n>1: варианты считает локальная модель последовательно")
        } else {
            self.ask_swarm(&SwarmAsk::Completion {
                prompt: parsed.prompt.clone(),
                suffix: parsed.suffix.clone(),
                gen: parsed.gen.clone(),
            })
        };
        let used = matches!(net, SwarmAttempt::Used(_));
        if parsed.suffix.is_some() && !used {
            let fim = self.lock_backend().fim_supported();
            if !fim {
                return Reply::Json(Response::error(
                    400,
                    "suffix не поддержан этой моделью: нет FIM-токенов \
                     (<|fim_prefix|>/<|fim_suffix|>/<|fim_middle|>)",
                    "invalid_request_error",
                    Some("unsupported_parameter"),
                ));
            }
        }
        if parsed.stream {
            return Reply::Sse(SseReply::Completion {
                parsed,
                net: Box::new(net),
            });
        }
        if parsed.n > 1 {
            let mut choices = Vec::with_capacity(parsed.n);
            let mut all_stats = Vec::with_capacity(parsed.n);
            for index in 0..parsed.n {
                let (text, stats, finish) = match self.completion_variant(&parsed, index) {
                    Ok(v) => v,
                    Err(e) => {
                        return Reply::Json(Response::error(
                            500,
                            &e,
                            "server_error",
                            None,
                        ));
                    }
                };
                all_stats.push(stats);
                choices.push(format!(
                    "{{\"text\":{},\"index\":{index},\"logprobs\":null,\
                     \"finish_reason\":{}}}",
                    json_str(&text),
                    json_str(finish)
                ));
            }
            let created = now_unix();
            let id = self.next_id("cmpl");
            let usage = aggregate_usage(&all_stats);
            let dinet = net
                .net_json()
                .map(|j| format!(",\"dinet\":{j}"))
                .unwrap_or_default();
            return Reply::Json(Response::ok(format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\
                 \"model\":{},\"choices\":[{}],\"usage\":{{\"prompt_tokens\":{},\
                 \"completion_tokens\":{},\"total_tokens\":{}}}{dinet}}}",
                json_str(&id),
                created,
                json_str(&self.cfg.model_name),
                choices.join(","),
                usage.prompt_tokens,
                usage.generated_tokens,
                usage.prompt_tokens + usage.generated_tokens
            )));
        }
        let (text, stats) = match &net {
            SwarmAttempt::Used(o) => (o.text.clone(), o.stats.clone()),
            _ => {
                let mut backend = self.lock_backend();
                let result = match &parsed.suffix {
                    Some(suffix) => backend.complete_fim(&parsed.prompt, suffix, &parsed.gen),
                    None => backend.complete_prompt(&parsed.prompt, &parsed.gen),
                };
                match result {
                    Ok(v) => v,
                    Err(e) => {
                        return Reply::Json(Response::error(500, &e, "server_error", None));
                    }
                }
            }
        };
        let finish = if stats.stopped_by_limit { "length" } else { "stop" };
        let created = now_unix();
        let id = self.next_id("cmpl");
        let prompt = stats.prompt_tokens;
        let completion = stats.generated_tokens;
        let dinet = net
            .net_json()
            .map(|j| format!(",\"dinet\":{j}"))
            .unwrap_or_default();
        Reply::Json(Response::ok(format!(
            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\
             \"model\":{},\"choices\":[{{\"text\":{},\"index\":0,\
             \"logprobs\":null,\"finish_reason\":{}}}],\"usage\":\
             {{\"prompt_tokens\":{},\"completion_tokens\":{},\
             \"total_tokens\":{}}}{dinet}}}",
            json_str(&id),
            created,
            json_str(&self.cfg.model_name),
            json_str(&text),
            json_str(finish),
            prompt,
            completion,
            prompt + completion
        )))
    }

    /// `POST /v1/embeddings`: локальные эмбеддинги для RAG кода.
    /// Рой не участвует: вектор считается только на этом устройстве.
    fn embeddings(&self, req: &Request) -> Reply {
        let parsed = match parse_embeddings_request(&req.body) {
            Ok(p) => p,
            Err(e) => {
                return Reply::Json(Response::error(
                    400,
                    &e,
                    "invalid_request_error",
                    Some("invalid_input"),
                ));
            }
        };
        if let Some(resp) = self.model_mismatch(&parsed.model) {
            return Reply::Json(resp);
        }
        if !self.lock_backend().embeddings_supported() {
            return Reply::Json(Response::error(
                400,
                "embeddings не поддержаны toy-режимом: укажите --model PATH.gguf",
                "invalid_request_error",
                Some("unsupported_parameter"),
            ));
        }
        let embeddings = {
            let mut backend = self.lock_backend();
            match backend.embed_texts(&parsed.inputs) {
                Ok(v) => v,
                Err(e) => {
                    // Ошибки входа llama-слоя начинаются с `embeddings[`;
                    // остальное — сбой модели/контекста.
                    let input_error =
                        e.starts_with("embeddings[") || e.starts_with("embeddings:");
                    let (status, kind, code) = if input_error {
                        (400, "invalid_request_error", Some("invalid_input"))
                    } else {
                        (500, "server_error", None)
                    };
                    return Reply::Json(Response::error(status, &e, kind, code));
                }
            }
        };
        Reply::Json(Response::ok(
            self.embeddings_json(&embeddings, parsed.format),
        ))
    }

    /// OpenAI-форма ответа: `object:list`, `data[]` с индексом,
    /// `embedding` (float-массив или base64) и честный `usage`.
    fn embeddings_json(&self, embeddings: &[Embedding], format: EmbeddingFormat) -> String {
        let mut data = String::with_capacity(embeddings.len() * 64);
        for (index, e) in embeddings.iter().enumerate() {
            if index > 0 {
                data.push(',');
            }
            let embedding = match format {
                EmbeddingFormat::Float => {
                    let mut s = String::with_capacity(e.vector.len() * 12 + 2);
                    s.push('[');
                    for (i, x) in e.vector.iter().enumerate() {
                        if i > 0 {
                            s.push(',');
                        }
                        s.push_str(&x.to_string());
                    }
                    s.push(']');
                    s
                }
                EmbeddingFormat::Base64 => {
                    let mut bytes = Vec::with_capacity(e.vector.len() * 4);
                    for x in &e.vector {
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                    json_str(&base64_encode(&bytes))
                }
            };
            data.push_str(&format!(
                "{{\"object\":\"embedding\",\"index\":{index},\
                 \"embedding\":{embedding}}}"
            ));
        }
        let tokens: usize = embeddings.iter().map(|e| e.tokens).sum();
        format!(
            "{{\"object\":\"list\",\"data\":[{data}],\"model\":{},\
             \"usage\":{{\"prompt_tokens\":{tokens},\"total_tokens\":{tokens}}}}}",
            json_str(&self.cfg.model_name)
        )
    }

    /// Записать SSE-поток в сокет (или в Vec<u8> в тестах). Заголовки
    /// пишет вызывающий: к этому моменту ошибки формы уже отсеяны.
    pub fn stream(&self, plan: SseReply, out: &mut dyn Write) -> std::io::Result<()> {
        match plan {
            SseReply::Chat { parsed, net } => self.stream_chat(parsed, *net, out),
            SseReply::Completion { parsed, net } => {
                self.stream_completion(parsed, *net, out)
            }
        }
    }

    fn stream_chat(
        &self,
        parsed: ChatRequest,
        net: SwarmAttempt,
        out: &mut dyn Write,
    ) -> std::io::Result<()> {
        if parsed.n > 1 {
            return self.stream_chat_multi(parsed, net, out);
        }
        let created = now_unix();
        let id = self.next_id("chatcmpl");
        let model = json_str(&self.cfg.model_name);
        let extra = net
            .net_json()
            .map(|j| format!(",\"dinet\":{j}"))
            .unwrap_or_default();
        let chunk = |index: usize, delta: &str, finish: &str, extra: &str| {
            format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\
                 \"model\":{},\"choices\":[{{\"index\":{},\"delta\":{},\
                 \"finish_reason\":{}{}}}]}}",
                json_str(&id),
                created,
                model,
                index,
                delta,
                finish,
                extra
            )
        };
        sse_data(
            out,
            &chunk(0, "{\"role\":\"assistant\",\"content\":\"\"}", "null", ""),
        )?;
        // С tools и json поток буферизуется: вызовы/валидность JSON нужно
        // знать до отдачи чанков. Без них — настоящий токен-стриминг.
        let tools_active = !parsed.tools.is_empty() && parsed.tool_choice.calls_allowed();
        let buffered = tools_active || parsed.json;
        // Ответ роя уже готов: отдаём его чанками (настоящий токен-поток
        // остался у локальной модели, удалённая генерация буферизуется).
        if let SwarmAttempt::Used(o) = &net {
            if buffered {
                let outcome = if parsed.json {
                    ensure_json_object(&o.text).map(|()| (Some(o.text.clone()), Vec::new()))
                } else {
                    apply_tool_choice(&o.text, &parsed.tools, &parsed.tool_choice)
                };
                let (content, model_calls) = match outcome {
                    Ok(v) => v,
                    Err(e) => {
                        sse_data(out, &sse_error(&e, "server_error"))?;
                        sse_data(out, "[DONE]")?;
                        return out.flush();
                    }
                };
                if let Some(content) = content {
                    let delta = format!("{{\"content\":{}}}", json_str(&content));
                    sse_data(out, &chunk(0, &delta, "null", ""))?;
                }
                let calls = self.wire_calls(&model_calls);
                if !calls.is_empty() {
                    sse_data(
                        out,
                        &chunk(0, &tool_calls_delta_json(&calls), "null", ""),
                    )?;
                }
                let finish = if !calls.is_empty() {
                    "tool_calls"
                } else if o.stats.stopped_by_limit {
                    "length"
                } else {
                    "stop"
                };
                sse_data(out, &chunk(0, "{}", &json_str(finish), &extra))?;
            } else {
                for piece in sse_text_chunks(&o.text) {
                    let delta = format!("{{\"content\":{}}}", json_str(piece));
                    sse_data(out, &chunk(0, &delta, "null", ""))?;
                }
                let finish = if o.stats.stopped_by_limit { "length" } else { "stop" };
                sse_data(out, &chunk(0, "{}", &json_str(finish), &extra))?;
            }
            if parsed.include_usage {
                let usage = usage_json(
                    "chat.completion.chunk",
                    &id,
                    created,
                    &self.cfg.model_name,
                    &o.stats,
                );
                sse_data(out, &usage)?;
            }
            sse_data(out, "[DONE]")?;
            return out.flush();
        }
        if buffered {
            let result = {
                let mut backend = self.lock_backend();
                backend.complete(&parsed.messages, &parsed.gen)
            };
            match result {
                Ok((text, stats)) => {
                    let outcome = if parsed.json {
                        ensure_json_object(&text).map(|()| (Some(text), Vec::new()))
                    } else {
                        apply_tool_choice(&text, &parsed.tools, &parsed.tool_choice)
                    };
                    match outcome {
                        Ok((content, model_calls)) => {
                            if let Some(content) = content {
                                let delta =
                                    format!("{{\"content\":{}}}", json_str(&content));
                                sse_data(out, &chunk(0, &delta, "null", ""))?;
                            }
                            let calls = self.wire_calls(&model_calls);
                            if !calls.is_empty() {
                                sse_data(
                                    out,
                                    &chunk(0, &tool_calls_delta_json(&calls), "null", ""),
                                )?;
                            }
                            let finish = if !calls.is_empty() {
                                "tool_calls"
                            } else if stats.stopped_by_limit {
                                "length"
                            } else {
                                "stop"
                            };
                            sse_data(out, &chunk(0, "{}", &json_str(finish), &extra))?;
                            if parsed.include_usage {
                                let usage = usage_json(
                                    "chat.completion.chunk",
                                    &id,
                                    created,
                                    &self.cfg.model_name,
                                    &stats,
                                );
                                sse_data(out, &usage)?;
                            }
                        }
                        Err(e) => {
                            sse_data(out, &sse_error(&e, "server_error"))?;
                        }
                    }
                }
                Err(e) => {
                    sse_data(out, &sse_error(&e, "server_error"))?;
                }
            }
            sse_data(out, "[DONE]")?;
            return out.flush();
        }
        let mut write_err: Option<std::io::Error> = None;
        let mut emit = |piece: &str| {
            if write_err.is_some() {
                return;
            }
            let delta = format!("{{\"content\":{}}}", json_str(piece));
            if let Err(e) = sse_data(out, &chunk(0, &delta, "null", "")) {
                write_err = Some(e);
            }
        };
        let result = {
            let mut backend = self.lock_backend();
            backend.stream_messages(&parsed.messages, &parsed.gen, &mut emit)
        };
        if let Some(e) = write_err {
            return Err(e);
        }
        match result {
            Ok(stats) => {
                let finish = if stats.stopped_by_limit { "length" } else { "stop" };
                sse_data(out, &chunk(0, "{}", &json_str(finish), &extra))?;
                if parsed.include_usage {
                    let usage = usage_json(
                        "chat.completion.chunk",
                        &id,
                        created,
                        &self.cfg.model_name,
                        &stats,
                    );
                    sse_data(out, &usage)?;
                }
            }
            Err(e) => {
                // Голова уже ушла: статус не меняем, отдаём SSE-ошибку.
                sse_data(out, &sse_error(&e, "server_error"))?;
            }
        }
        sse_data(out, "[DONE]")?;
        out.flush()
    }

    /// SSE для `n>1`: варианты считаются последовательно и буферизуются,
    /// затем отдаются чанками со своими `index`; usage — общий (промпт один
    /// раз, completion — сумма по вариантам).
    fn stream_chat_multi(
        &self,
        parsed: ChatRequest,
        net: SwarmAttempt,
        out: &mut dyn Write,
    ) -> std::io::Result<()> {
        let created = now_unix();
        let id = self.next_id("chatcmpl");
        let model = json_str(&self.cfg.model_name);
        let extra = net
            .net_json()
            .map(|j| format!(",\"dinet\":{j}"))
            .unwrap_or_default();
        let mut variants = Vec::with_capacity(parsed.n);
        for index in 0..parsed.n {
            match self.chat_variant(&parsed, index) {
                Ok(v) => variants.push(v),
                Err((e, _code)) => {
                    sse_data(out, &sse_error(&e, "server_error"))?;
                    sse_data(out, "[DONE]")?;
                    return out.flush();
                }
            }
        }
        let chunk = |index: usize, delta: &str, finish: &str, extra: &str| {
            format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\
                 \"model\":{},\"choices\":[{{\"index\":{},\"delta\":{},\
                 \"finish_reason\":{}{}}}]}}",
                json_str(&id),
                created,
                model,
                index,
                delta,
                finish,
                extra
            )
        };
        for (index, v) in variants.iter().enumerate() {
            sse_data(
                out,
                &chunk(
                    index,
                    "{\"role\":\"assistant\",\"content\":\"\"}",
                    "null",
                    "",
                ),
            )?;
            if let Some(content) = &v.content {
                for piece in sse_text_chunks(content) {
                    let delta = format!("{{\"content\":{}}}", json_str(piece));
                    sse_data(out, &chunk(index, &delta, "null", ""))?;
                }
            }
            if !v.calls.is_empty() {
                sse_data(
                    out,
                    &chunk(index, &tool_calls_delta_json(&v.calls), "null", ""),
                )?;
            }
            let last = if index + 1 == variants.len() { &extra } else { "" };
            sse_data(out, &chunk(index, "{}", &json_str(v.finish), last))?;
        }
        if parsed.include_usage {
            let all: Vec<GenStats> = variants.iter().map(|v| v.stats.clone()).collect();
            let usage = usage_json(
                "chat.completion.chunk",
                &id,
                created,
                &self.cfg.model_name,
                &aggregate_usage(&all),
            );
            sse_data(out, &usage)?;
        }
        sse_data(out, "[DONE]")?;
        out.flush()
    }

    fn stream_completion(
        &self,
        parsed: CompletionRequest,
        net: SwarmAttempt,
        out: &mut dyn Write,
    ) -> std::io::Result<()> {
        if parsed.n > 1 {
            return self.stream_completion_multi(parsed, net, out);
        }
        let created = now_unix();
        let id = self.next_id("cmpl");
        let model = json_str(&self.cfg.model_name);
        let extra = net
            .net_json()
            .map(|j| format!(",\"dinet\":{j}"))
            .unwrap_or_default();
        let chunk = |index: usize, text: &str, finish: &str, extra: &str| {
            format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\
                 \"model\":{},\"choices\":[{{\"text\":{},\"index\":{},\
                 \"logprobs\":null,\"finish_reason\":{}{}}}]}}",
                json_str(&id),
                created,
                model,
                json_str(text),
                index,
                finish,
                extra
            )
        };
        if let SwarmAttempt::Used(o) = &net {
            for piece in sse_text_chunks(&o.text) {
                sse_data(out, &chunk(0, piece, "null", ""))?;
            }
            let finish = if o.stats.stopped_by_limit { "length" } else { "stop" };
            sse_data(out, &chunk(0, "", &json_str(finish), &extra))?;
            if parsed.include_usage {
                let usage = usage_json(
                    "text_completion",
                    &id,
                    created,
                    &self.cfg.model_name,
                    &o.stats,
                );
                sse_data(out, &usage)?;
            }
            sse_data(out, "[DONE]")?;
            return out.flush();
        }
        let mut write_err: Option<std::io::Error> = None;
        let mut emit = |piece: &str| {
            if write_err.is_some() {
                return;
            }
            if let Err(e) = sse_data(out, &chunk(0, piece, "null", "")) {
                write_err = Some(e);
            }
        };
        let result = {
            let mut backend = self.lock_backend();
            match &parsed.suffix {
                Some(suffix) => {
                    backend.stream_fim(&parsed.prompt, suffix, &parsed.gen, &mut emit)
                }
                None => backend.stream_prompt(&parsed.prompt, &parsed.gen, &mut emit),
            }
        };
        if let Some(e) = write_err {
            return Err(e);
        }
        match result {
            Ok(stats) => {
                let finish = if stats.stopped_by_limit { "length" } else { "stop" };
                sse_data(out, &chunk(0, "", &json_str(finish), &extra))?;
                if parsed.include_usage {
                    let usage = usage_json(
                        "text_completion",
                        &id,
                        created,
                        &self.cfg.model_name,
                        &stats,
                    );
                    sse_data(out, &usage)?;
                }
            }
            Err(e) => {
                sse_data(out, &sse_error(&e, "server_error"))?;
            }
        }
        sse_data(out, "[DONE]")?;
        out.flush()
    }

    /// SSE для `n>1` completions: варианты считаются последовательно и
    /// буферизуются, затем отдаются чанками со своими `index`.
    fn stream_completion_multi(
        &self,
        parsed: CompletionRequest,
        net: SwarmAttempt,
        out: &mut dyn Write,
    ) -> std::io::Result<()> {
        let created = now_unix();
        let id = self.next_id("cmpl");
        let model = json_str(&self.cfg.model_name);
        let extra = net
            .net_json()
            .map(|j| format!(",\"dinet\":{j}"))
            .unwrap_or_default();
        let mut variants = Vec::with_capacity(parsed.n);
        for index in 0..parsed.n {
            match self.completion_variant(&parsed, index) {
                Ok(v) => variants.push(v),
                Err(e) => {
                    sse_data(out, &sse_error(&e, "server_error"))?;
                    sse_data(out, "[DONE]")?;
                    return out.flush();
                }
            }
        }
        let chunk = |index: usize, text: &str, finish: &str, extra: &str| {
            format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\
                 \"model\":{},\"choices\":[{{\"text\":{},\"index\":{},\
                 \"logprobs\":null,\"finish_reason\":{}{}}}]}}",
                json_str(&id),
                created,
                model,
                json_str(text),
                index,
                finish,
                extra
            )
        };
        for (index, (text, _, finish)) in variants.iter().enumerate() {
            for piece in sse_text_chunks(text) {
                sse_data(out, &chunk(index, piece, "null", ""))?;
            }
            let last = if index + 1 == variants.len() { &extra } else { "" };
            sse_data(out, &chunk(index, "", &json_str(finish), last))?;
        }
        if parsed.include_usage {
            let all: Vec<GenStats> = variants.iter().map(|(_, s, _)| s.clone()).collect();
            let usage = usage_json(
                "text_completion",
                &id,
                created,
                &self.cfg.model_name,
                &aggregate_usage(&all),
            );
            sse_data(out, &usage)?;
        }
        sse_data(out, "[DONE]")?;
        out.flush()
    }
}

/// Разбить готовый текст на чанки для SSE (по границам символов).
fn sse_text_chunks(text: &str) -> Vec<&str> {
    const CHUNK: usize = 80;
    let mut pieces = Vec::new();
    let mut start = 0usize;
    let mut count = 0usize;
    for (i, _) in text.char_indices() {
        if count == CHUNK {
            pieces.push(&text[start..i]);
            start = i;
            count = 0;
        }
        count += 1;
    }
    if start < text.len() {
        pieces.push(&text[start..]);
    }
    pieces
}


fn sse_data(out: &mut dyn Write, data: &str) -> std::io::Result<()> {
    out.write_all(b"data: ")?;
    out.write_all(data.as_bytes())?;
    out.write_all(b"\n\n")?;
    out.flush()
}

fn sse_error(message: &str, kind: &str) -> String {
    format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"param\":null,\"code\":null}}}}",
        json_str(message),
        json_str(kind)
    )
}

fn usage_json(object: &str, id: &str, created: u64, model: &str, stats: &GenStats) -> String {
    let total = stats.prompt_tokens + stats.generated_tokens;
    format!(
        "{{\"id\":{},\"object\":{},\"created\":{},\"model\":{},\
         \"choices\":[],\"usage\":{{\"prompt_tokens\":{},\
         \"completion_tokens\":{},\"total_tokens\":{}}}}}",
        json_str(id),
        json_str(object),
        created,
        json_str(model),
        stats.prompt_tokens,
        stats.generated_tokens,
        total
    )
}

/// Seed варианта: базовый seed + индекс. Иначе при фиксированном seed
/// все `n` ответов при `temperature>0` были бы одинаковыми.
fn choice_gen(gen: &GenOptions, index: usize) -> GenOptions {
    let mut out = gen.clone();
    if let Some(seed) = out.seed {
        out.seed = Some(seed.wrapping_add(index as u32));
    }
    out
}

/// usage для `n` вариантов: промпт считается один раз, completion — сумма
/// по всем вариантам (как в OpenAI API).
fn aggregate_usage(stats: &[GenStats]) -> GenStats {
    GenStats {
        prompt_tokens: stats.first().map_or(0, |s| s.prompt_tokens),
        generated_tokens: stats.iter().map(|s| s.generated_tokens).sum(),
        ..GenStats::default()
    }
}

fn token_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

/// Разобранный HTTP-запрос. Заголовки хранятся в нижнем регистре.
pub struct Request {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

pub struct Response {
    pub status: u16,
    pub body: String,
}

impl Response {
    pub fn ok(body: String) -> Response {
        Response { status: 200, body }
    }

    pub fn error(status: u16, message: &str, kind: &str, code: Option<&str>) -> Response {
        let code = code.map_or_else(|| "null".to_string(), json_str);
        Response {
            status,
            body: format!(
                "{{\"error\":{{\"message\":{},\"type\":{},\"param\":null,\"code\":{}}}}}",
                json_str(message),
                json_str(kind),
                code
            ),
        }
    }
}

struct ReadError {
    status: u16,
    message: String,
}

impl ReadError {
    fn new(status: u16, message: impl Into<String>) -> ReadError {
        ReadError { status, message: message.into() }
    }

    fn response(self) -> Response {
        Response::error(self.status, &self.message, "invalid_request_error", None)
    }
}

/// Прочитать один HTTP-запрос: заголовок до CRLFCRLF, затем тело по
/// Content-Length. Chunked не поддержан в v1 и отклоняется явно.
fn read_request(stream: &mut TcpStream) -> Result<Request, ReadError> {
    let mut head = Vec::with_capacity(1024);
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if head.len() >= MAX_HEADER {
            return Err(ReadError::new(431, "заголовок больше 64 КиБ"));
        }
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => head.push(byte[0]),
            Err(e) => return Err(ReadError::new(400, format!("чтение заголовка: {e}"))),
        }
    }
    if head.is_empty() {
        return Err(ReadError::new(400, "пустой запрос"));
    }
    let text = String::from_utf8_lossy(&head);
    let mut lines = text.lines();
    let first = lines.next().ok_or_else(|| ReadError::new(400, "нет request-line"))?;
    let mut parts = first.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| ReadError::new(400, "нет метода"))?
        .to_string();
    let target = parts
        .next()
        .ok_or_else(|| ReadError::new(400, "нет пути"))?;
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/1.") {
        return Err(ReadError::new(400, "нужен HTTP/1.x"));
    }
    let path = target.split('?').next().unwrap_or("").to_string();
    let mut headers = Vec::new();
    for line in lines {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ReadError::new(400, "битый заголовок"));
        };
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
    if headers.iter().any(|(k, v)| {
        k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked")
    }) {
        return Err(ReadError::new(
            400,
            "chunked body не поддержан в v1; используйте Content-Length",
        ));
    }
    let content_len = headers
        .iter()
        .rev()
        .find(|(k, _)| k == "content-length")
        .and_then(|(_, v)| v.parse::<usize>().ok())
        .unwrap_or(0);
    if content_len > MAX_BODY {
        return Err(ReadError::new(413, "тело больше 1 МиБ"));
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        stream
            .read_exact(&mut body)
            .map_err(|e| ReadError::new(400, format!("чтение тела: {e}")))?;
    }
    Ok(Request { method, path, headers, body })
}

/// Обслуживать соединения до остановки процесса.
pub fn serve(listener: TcpListener, shared: Arc<Shared>) -> std::io::Result<()> {
    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let started = Instant::now();
                    let reply = match read_request(&mut stream) {
                        Ok(req) => {
                            let reply = shared.handle(&req);
                            match &reply {
                                Reply::Json(response) => eprintln!(
                                    "[openai] {} {} -> {} ({:.0} ms)",
                                    req.method,
                                    req.path,
                                    response.status,
                                    started.elapsed().as_secs_f64() * 1000.0
                                ),
                                Reply::Sse(_) => eprintln!(
                                    "[openai] {} {} -> 200 SSE",
                                    req.method, req.path
                                ),
                            }
                            reply
                        }
                        Err(e) => {
                            let status = e.status;
                            eprintln!("[openai] bad request -> {status}");
                            Reply::Json(e.response())
                        }
                    };
                    match reply {
                        Reply::Json(response) => {
                            let _ = write_response(&mut stream, &response);
                        }
                        Reply::Sse(plan) => {
                            if let Err(e) = write_sse_head(&mut stream) {
                                eprintln!("[openai] SSE head: {e}");
                                return;
                            }
                            match shared.stream(plan, &mut stream) {
                                Ok(()) => eprintln!(
                                    "[openai] SSE завершён ({:.0} ms)",
                                    started.elapsed().as_secs_f64() * 1000.0
                                ),
                                Err(e) => eprintln!("[openai] SSE оборван: {e}"),
                            }
                        }
                    }
                });
            }
            Err(e) => eprintln!("[openai] accept: {e}"),
        }
    }
    Ok(())
}

fn write_sse_head(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\n\
          Content-Type: text/event-stream; charset=utf-8\r\n\
          Cache-Control: no-cache\r\n\
          Connection: close\r\n\
          X-Accel-Buffering: no\r\n\r\n",
    )?;
    stream.flush()
}

fn write_response(stream: &mut TcpStream, response: &Response) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        response.status,
        reason(response.status),
        response.body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(response.body.as_bytes())?;
    stream.flush()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        _ => "Unknown",
    }
}

/// Разрешить только loopback: API не выходит в сеть и не ждёт consent.
pub fn validate_listen(addr: &str) -> Result<SocketAddr, String> {
    let addr: SocketAddr = addr
        .parse()
        .map_err(|e| format!("адрес {addr:?}: {e}"))?;
    if !addr.ip().is_loopback() {
        return Err(format!(
            "API слушает только loopback, а не {}; сеть — по согласию в v2",
            addr.ip()
        ));
    }
    Ok(addr)
}

// ---------------------------------------------------------------------------
// Минимальный JSON (без serde: проект std-only)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => entries
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(n) => Some(*n),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(entries) => Some(entries),
            _ => None,
        }
    }

    /// Компактный JSON: аргументы инструментов уходят клиенту строкой.
    /// `f64` без дробной части печатается как целое (`4`, не `4.0`).
    fn render(&self) -> String {
        match self {
            Json::Null => "null".to_string(),
            Json::Bool(b) => b.to_string(),
            Json::Number(n) => format!("{n}"),
            Json::String(s) => json_str(s),
            Json::Array(items) => {
                let mut out = String::from("[");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&item.render());
                }
                out.push(']');
                out
            }
            Json::Object(entries) => {
                let mut out = String::from("{");
                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&json_str(key));
                    out.push(':');
                    out.push_str(&value.render());
                }
                out.push('}');
                out
            }
        }
    }
}

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
    /// Глубина вложенности: защита от рекурсивного стек-оверфлоу.
    depth: usize,
}

/// Максимальная глубина JSON: реальные OpenAI-запросы мельче, а
/// злонамеренный локальный клиент не должен ронять сервер.
const MAX_JSON_DEPTH: usize = 64;

impl JsonParser {
    fn new(text: &str) -> JsonParser {
        JsonParser { chars: text.chars().collect(), pos: 0, depth: 0 }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\n' | '\r' | '\t')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, want: char) -> Result<(), String> {
        match self.next() {
            Some(c) if c == want => Ok(()),
            Some(c) => Err(format!("ожидалось {want:?}, получено {c:?}")),
            None => Err(format!("ожидалось {want:?}, конец ввода")),
        }
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some('{') => self.parse_object(),
            Some('[') => self.parse_array(),
            Some('"') => Ok(Json::String(self.parse_string()?)),
            Some('t') => {
                self.literal("true")?;
                Ok(Json::Bool(true))
            }
            Some('f') => {
                self.literal("false")?;
                Ok(Json::Bool(false))
            }
            Some('n') => {
                self.literal("null")?;
                Ok(Json::Null)
            }
            Some('-' | '0'..='9') => self.parse_number(),
            Some(c) => Err(format!("неожиданный символ {c:?}")),
            None => Err("пустой JSON".to_string()),
        }
    }

    fn literal(&mut self, want: &str) -> Result<(), String> {
        for c in want.chars() {
            if self.next() != Some(c) {
                return Err(format!("ожидалось {want:?}"));
            }
        }
        Ok(())
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("JSON глубже {MAX_JSON_DEPTH} уровней"));
        }
        self.expect('{')?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some('}') {
            self.next();
            self.depth -= 1;
            return Ok(Json::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect(':')?;
            let value = self.parse_value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.next() {
                Some(',') => continue,
                Some('}') => {
                    self.depth -= 1;
                    return Ok(Json::Object(entries));
                }
                Some(c) => return Err(format!("в объекте ожидалось ',' или '}}', а не {c:?}")),
                None => return Err("незакрытый объект".to_string()),
            }
        }
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!("JSON глубже {MAX_JSON_DEPTH} уровней"));
        }
        self.expect('[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(']') {
            self.next();
            self.depth -= 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next() {
                Some(',') => continue,
                Some(']') => {
                    self.depth -= 1;
                    return Ok(Json::Array(items));
                }
                Some(c) => return Err(format!("в массиве ожидалось ',' или ']', а не {c:?}")),
                None => return Err("незакрытый массив".to_string()),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            match self.next() {
                Some('"') => return Ok(out),
                Some('\\') => {
                    let esc = self.next().ok_or("обрыв escape-последовательности")?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let hi = self.parse_hex4()?;
                            let code = if (0xD800..=0xDBFF).contains(&hi) {
                                if self.next() != Some('\\') || self.next() != Some('u') {
                                    return Err("суррогат без второй половины".to_string());
                                }
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err("невалидная вторая половина суррогата".to_string());
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                hi
                            };
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("невалидный Unicode U+{code:04X}"))?;
                            out.push(ch);
                        }
                        c => return Err(format!("неизвестный escape \\{c}")),
                    }
                }
                Some(c) if (c as u32) < 0x20 => {
                    return Err("управляющий символ в строке".to_string())
                }
                Some(c) => out.push(c),
                None => return Err("незакрытая строка".to_string()),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value = 0u32;
        for _ in 0..4 {
            let c = self.next().ok_or("обрыв \\uXXXX")?;
            let digit = c
                .to_digit(16)
                .ok_or_else(|| format!("не hex-цифра в \\u: {c:?}"))?;
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        while matches!(self.peek(), Some('-' | '+' | '.' | 'e' | 'E' | '0'..='9')) {
            self.pos += 1;
        }
        let token: String = self.chars[start..self.pos].iter().collect();
        let n = token
            .parse::<f64>()
            .map_err(|e| format!("число {token:?}: {e}"))?;
        if !n.is_finite() {
            return Err(format!("число {token:?} не конечно"));
        }
        Ok(Json::Number(n))
    }
}

fn parse_json(text: &str) -> Result<Json, String> {
    let mut p = JsonParser::new(text);
    let value = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.chars.len() {
        return Err("лишние символы после JSON".to_string());
    }
    Ok(value)
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Base64 (RFC 4648, стандартный алфавит) для `encoding_format=base64`.
/// OpenAI отдаёт в base64 little-endian f32, поэтому порядок байт задаёт
/// вызывающий, а не эта функция.
fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map_or(0, u32::from);
        let b2 = chunk.get(2).copied().map_or(0, u32::from);
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(ALPHABET[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Разбор OpenAI chat-запроса
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ToolSpec {
    name: String,
    description: Option<String>,
    parameters: Json,
}

#[derive(Debug, Clone, PartialEq)]
enum ToolChoice {
    Auto,
    None,
    /// Модель обязана вернуть хотя бы один вызов (`tool_choice=required`).
    Required,
    /// Модель обязана вызвать именно эту функцию (именованный `tool_choice`).
    Function(String),
}

impl ToolChoice {
    /// Может ли ответ содержать вызовы инструментов. `None` запрещает,
    /// `Auto` разрешает, `Required`/`Function` требуют.
    fn calls_allowed(&self) -> bool {
        !matches!(self, ToolChoice::None)
    }
}

#[derive(Debug)]
pub struct ChatRequest {
    model: Option<String>,
    messages: Vec<(String, String)>,
    gen: GenOptions,
    /// Сколько вариантов ответа вернуть (генерация последовательная).
    n: usize,
    stream: bool,
    include_usage: bool,
    tools: Vec<ToolSpec>,
    tool_choice: ToolChoice,
    /// `response_format=json_object`: выход ограничен грамматикой JSON.
    json: bool,
}

#[derive(Debug)]
pub struct CompletionRequest {
    model: Option<String>,
    prompt: String,
    suffix: Option<String>,
    gen: GenOptions,
    /// Сколько вариантов ответа вернуть (генерация последовательная).
    n: usize,
    stream: bool,
    include_usage: bool,
}

/// Формат `embedding` в ответе `/v1/embeddings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbeddingFormat {
    /// JSON-массив чисел (по умолчанию).
    Float,
    /// base64 от little-endian f32 — как у OpenAI/клиентов вроде LangChain.
    Base64,
}

#[derive(Debug)]
pub struct EmbeddingRequest {
    model: Option<String>,
    inputs: Vec<String>,
    format: EmbeddingFormat,
}

/// Поля, общие для `/v1/chat/completions` и `/v1/completions`.
struct CommonRequest {
    model: Option<String>,
    gen: GenOptions,
    /// Число вариантов ответа, 1..=MAX_N.
    n: usize,
    stream: bool,
    include_usage: bool,
    /// Требуется ровно один JSON-объект (`response_format=json_object`).
    json: bool,
}

/// Максимум вариантов `n` на запрос: локальная генерация последовательная,
/// поэтому предел защищает слабый узел от случайного `n=128`.
const MAX_N: u64 = 8;

fn parse_common(root: &Json, max_tokens_cap: usize) -> Result<CommonRequest, String> {
    let n = match root.get("n") {
        None | Some(Json::Null) => 1,
        Some(v) => {
            let n = as_u64(v)
                .ok_or_else(|| format!("n: нужно целое от 1 до {MAX_N}"))?;
            if n == 0 || n > MAX_N {
                return Err(format!(
                    "n={n}: допустимо 1..{MAX_N} (генерация последовательная)"
                ));
            }
            n as usize
        }
    };
    let json = match root.get("response_format") {
        None | Some(Json::Null) => false,
        Some(rf @ Json::Object(_)) => match rf.get("type").and_then(Json::as_str) {
            None | Some("text") => false,
            Some("json_object") => true,
            Some(other) => {
                return Err(format!(
                    "response_format={other:?}: доступны text/json_object"
                ));
            }
        },
        Some(_) => return Err("response_format: нужен объект".to_string()),
    };
    if root.get("functions").is_some_and(|v| !matches!(v, Json::Null)) {
        return Err("functions устарел; используйте tools в /v1/chat/completions".to_string());
    }
    if root
        .get("function_call")
        .is_some_and(|v| !matches!(v, Json::Null))
    {
        return Err("function_call устарел; используйте tool_choice".to_string());
    }

    let model = match root.get("model") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => return Err("model должен быть непустой строкой".to_string()),
    };
    let stream = match root.get("stream") {
        None | Some(Json::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "stream: нужно true или false".to_string())?,
    };
    let include_usage = match root.get("stream_options") {
        None | Some(Json::Null) => false,
        Some(v) if matches!(v, Json::Object(_)) => match v.get("include_usage") {
            None | Some(Json::Null) => false,
            Some(b) => b
                .as_bool()
                .ok_or_else(|| "stream_options.include_usage: нужно true или false".to_string())?,
        },
        Some(_) => return Err("stream_options: нужен объект".to_string()),
    };

    Ok(CommonRequest {
        model,
        gen: parse_gen_fields(root, max_tokens_cap)?,
        n,
        stream,
        include_usage,
        json,
    })
}

/// Параметры генерации: общие для HTTP-запроса и запроса к рою.
fn parse_gen_fields(root: &Json, max_tokens_cap: usize) -> Result<GenOptions, String> {
    let max_tokens = match root
        .get("max_tokens")
        .or_else(|| root.get("max_completion_tokens"))
    {
        None | Some(Json::Null) => None,
        Some(v) => {
            let n = as_u64(v).ok_or_else(|| "max_tokens: нужно целое >= 1".to_string())?;
            if n == 0 {
                return Err("max_tokens: нужно целое >= 1".to_string());
            }
            if n > max_tokens_cap as u64 {
                return Err(format!(
                    "max_tokens={n} больше лимита {max_tokens_cap}"
                ));
            }
            Some(n as usize)
        }
    };
    let temp = match root.get("temperature") {
        None | Some(Json::Null) => None,
        Some(v) => {
            let t = v
                .as_f64()
                .ok_or_else(|| "temperature: нужно число".to_string())?;
            if !(0.0..=2.0).contains(&t) {
                return Err("temperature: допустимо 0..2".to_string());
            }
            Some(t as f32)
        }
    };
    let top_p = match root.get("top_p") {
        None | Some(Json::Null) => None,
        Some(v) => {
            let p = v.as_f64().ok_or_else(|| "top_p: нужно число".to_string())?;
            if !(0.0..=1.0).contains(&p) {
                return Err("top_p: допустимо 0..1".to_string());
            }
            Some(p as f32)
        }
    };
    let seed = match root.get("seed") {
        None | Some(Json::Null) => None,
        Some(v) => {
            let s = as_u64(v).ok_or_else(|| "seed: нужно целое >= 0".to_string())?;
            if s > u32::MAX as u64 {
                return Err("seed: максимум 4294967295".to_string());
            }
            Some(s as u32)
        }
    };
    let stop = match root.get("stop") {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::String(s)) => vec![s.clone()],
        Some(Json::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| "stop: массив должен содержать строки".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("stop: строка или массив строк".to_string()),
    };
    if stop.len() > 4 {
        return Err("stop: не больше 4 строк (как у OpenAI)".to_string());
    }
    for s in &stop {
        if s.is_empty() {
            return Err("stop: пустая строка недопустима".to_string());
        }
        if s.chars().count() > 128 {
            return Err("stop: строка длиннее 128 символов".to_string());
        }
    }
    Ok(GenOptions { max_tokens, temp, top_p, seed, stop, json: false })
}

/// Лимит функций в одном запросе и суммарного текста их схем:
/// защита контекста модели от гигантского `tools`.
const MAX_TOOLS: usize = 32;
const MAX_TOOL_INSTRUCTION: usize = 32 * 1024;
/// Лимит сообщений в истории: больше — это уже не один ход чата.
const MAX_MESSAGES: usize = 128;
const MAX_MESSAGE_CHARS: usize = 32 * 1024;

fn valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Схема функции в том же виде, в каком её увидит модель: имя, описание
/// и JSON Schema параметров (без внешней обёртки `type/function`).
fn tool_schema_json(t: &ToolSpec) -> String {
    format!(
        "{{\"name\":{},\"description\":{},\"parameters\":{}}}",
        json_str(&t.name),
        t.description.as_deref().map_or("null".to_string(), json_str),
        t.parameters.render()
    )
}

fn parse_tools(root: &Json) -> Result<Vec<ToolSpec>, String> {
    let Some(v) = root.get("tools") else {
        return Ok(Vec::new());
    };
    if matches!(v, Json::Null) {
        return Ok(Vec::new());
    }
    let items = v.as_array().ok_or_else(|| "tools: нужен массив".to_string())?;
    if items.len() > MAX_TOOLS {
        return Err(format!("tools: не больше {MAX_TOOLS} функций"));
    }
    let mut out: Vec<ToolSpec> = Vec::with_capacity(items.len());
    let mut total = 0usize;
    for (i, item) in items.iter().enumerate() {
        let kind = match item.get("type") {
            None | Some(Json::Null) => "function",
            Some(v) => v
                .as_str()
                .ok_or_else(|| format!("tools[{i}].type: нужна строка"))?,
        };
        if kind != "function" {
            return Err(format!(
                "tools[{i}].type={kind:?}: поддержан только function"
            ));
        }
        let f = item.get("function");
        let Some(f) = f.filter(|f| f.as_object().is_some()) else {
            return Err(format!("tools[{i}].function: нужен объект"));
        };
        let name = f
            .get("name")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("tools[{i}].function.name: нужна строка"))?;
        if !valid_tool_name(name) {
            return Err(format!(
                "tools[{i}].function.name={name:?}: нужно 1..64 символов [A-Za-z0-9_-]"
            ));
        }
        if out.iter().any(|t| t.name == name) {
            return Err(format!(
                "tools[{i}].function.name={name:?}: имя повторяется"
            ));
        }
        let description = match f.get("description") {
            None | Some(Json::Null) => None,
            Some(Json::String(s)) => {
                if s.chars().count() > 1024 {
                    return Err(format!(
                        "tools[{i}].function.description: длиннее 1024 символов"
                    ));
                }
                Some(s.clone())
            }
            Some(_) => {
                return Err(format!(
                    "tools[{i}].function.description: нужна строка"
                ));
            }
        };
        let parameters = match f.get("parameters") {
            None | Some(Json::Null) => Json::Object(vec![
                ("type".to_string(), Json::String("object".to_string())),
                ("properties".to_string(), Json::Object(Vec::new())),
            ]),
            Some(p @ Json::Object(_)) => p.clone(),
            Some(_) => {
                return Err(format!(
                    "tools[{i}].function.parameters: нужен JSON-объект (схема)"
                ));
            }
        };
        let spec = ToolSpec { name: name.to_string(), description, parameters };
        total += tool_schema_json(&spec).chars().count();
        out.push(spec);
    }
    if total > MAX_TOOL_INSTRUCTION {
        return Err(format!(
            "tools: суммарные схемы длиннее {MAX_TOOL_INSTRUCTION} символов"
        ));
    }
    Ok(out)
}

fn parse_tool_choice(root: &Json, tools: &[ToolSpec]) -> Result<ToolChoice, String> {
    let no_tools = || {
        "tool_choice требует непустой tools (auto/none можно и без функций)".to_string()
    };
    match root.get("tool_choice") {
        None | Some(Json::Null) => Ok(ToolChoice::Auto),
        Some(Json::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => {
                if tools.is_empty() {
                    return Err(no_tools());
                }
                Ok(ToolChoice::Required)
            }
            other => Err(format!(
                "tool_choice={other:?}: доступны auto/none/required или именованная функция"
            )),
        },
        Some(obj @ Json::Object(_)) => {
            let kind = obj.get("type").and_then(Json::as_str).unwrap_or("function");
            if kind != "function" {
                return Err(format!(
                    "tool_choice.type={kind:?}: поддержана только function"
                ));
            }
            let name = obj
                .get("function")
                .filter(|f| f.as_object().is_some())
                .and_then(|f| f.get("name"))
                .and_then(Json::as_str)
                .ok_or_else(|| {
                    "tool_choice.function.name: нужна строка".to_string()
                })?;
            if !valid_tool_name(name) {
                return Err(format!(
                    "tool_choice.function.name={name:?}: нужно 1..64 символов [A-Za-z0-9_-]"
                ));
            }
            if !tools.iter().any(|t| t.name == name) {
                return Err(format!(
                    "tool_choice.function.name={name:?}: функции нет в tools"
                ));
            }
            Ok(ToolChoice::Function(name.to_string()))
        }
        Some(_) => Err("tool_choice: строка или объект функции".to_string()),
    }
}

/// Инструкция, заменяющая передачу `tools` в Jinja-шаблон: llama.cpp
/// 0.1.160 не умеет этого, поэтому протокол задаём текстом.
fn tools_instruction(tools: &[ToolSpec], choice: &ToolChoice) -> String {
    let mut s = String::from(
        "# Инструменты\n\n\
         Тебе доступны функции в формате JSON:\n<tools>\n",
    );
    for t in tools {
        s.push_str(&tool_schema_json(t));
        s.push('\n');
    }
    s.push_str(
        "</tools>\n\n\
         Вызов функции — один или несколько блоков и ничего кроме них:\n\
         <tool_call>{\"name\":\"имя\",\"arguments\":{...}}</tool_call>\n\
         `arguments` — JSON-объект по схеме `parameters`. Не выдумывай имена \
         функций.",
    );
    match choice {
        ToolChoice::Auto => {
            s.push_str(
                " Если для ответа нужен инструмент, верни блоки; если не \
                 нужен — ответь обычным текстом.",
            );
        }
        ToolChoice::Required => {
            s.push_str(
                " Обязательно верни хотя бы один блок <tool_call> и ничего \
                 кроме блоков. Обычный текст вместо вызова недопустим.",
            );
        }
        ToolChoice::Function(name) => {
            s.push_str(&format!(
                " Обязательно верни ровно один блок <tool_call> с name {} и \
                 ничего кроме него. Другие функции и обычный текст недопустимы.",
                json_str(name)
            ));
        }
        ToolChoice::None => {}
    }
    s
}

#[derive(Debug, Clone)]
struct HistoryToolCall {
    name: String,
    arguments: Json,
}

/// История `assistant.tool_calls`: в шаблон сообщений она попадает
/// синтезированными блоками `<tool_call>`, как их видел бы сам модель.
fn parse_history_tool_calls(m: &Json, i: usize) -> Result<Vec<HistoryToolCall>, String> {
    let Some(v) = m.get("tool_calls") else {
        return Ok(Vec::new());
    };
    if matches!(v, Json::Null) {
        return Ok(Vec::new());
    }
    let arr = v
        .as_array()
        .ok_or_else(|| format!("messages[{i}].tool_calls: нужен массив"))?;
    if arr.len() > MAX_TOOLS {
        return Err(format!(
            "messages[{i}].tool_calls: не больше {MAX_TOOLS} вызовов"
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (j, call) in arr.iter().enumerate() {
        let id = call
            .get("id")
            .and_then(Json::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("messages[{i}].tool_calls[{j}].id: нужна непустая строка"))?;
        if id.chars().count() > 128 {
            return Err(format!(
                "messages[{i}].tool_calls[{j}].id: длиннее 128 символов"
            ));
        }
        if let Some(kind) = call.get("type") {
            let kind = kind
                .as_str()
                .ok_or_else(|| format!("messages[{i}].tool_calls[{j}].type: нужна строка"))?;
            if kind != "function" {
                return Err(format!(
                    "messages[{i}].tool_calls[{j}].type={kind:?}: поддержан только function"
                ));
            }
        }
        let f = call
            .get("function")
            .filter(|f| f.as_object().is_some())
            .ok_or_else(|| format!("messages[{i}].tool_calls[{j}].function: нужен объект"))?;
        let name = f
            .get("name")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("messages[{i}].tool_calls[{j}].function.name: нужна строка"))?;
        if !valid_tool_name(name) {
            return Err(format!(
                "messages[{i}].tool_calls[{j}].function.name={name:?}: \
                 нужно 1..64 символов [A-Za-z0-9_-]"
            ));
        }
        let arguments = match f.get("arguments") {
            None | Some(Json::Null) => Json::Object(Vec::new()),
            Some(p @ Json::Object(_)) => p.clone(),
            Some(Json::String(s)) => {
                let parsed = parse_json(s).map_err(|e| {
                    format!(
                        "messages[{i}].tool_calls[{j}].function.arguments: {e}"
                    )
                })?;
                if parsed.as_object().is_none() {
                    return Err(format!(
                        "messages[{i}].tool_calls[{j}].function.arguments: \
                         нужен JSON-объект"
                    ));
                }
                parsed
            }
            Some(_) => {
                return Err(format!(
                    "messages[{i}].tool_calls[{j}].function.arguments: \
                     нужна строка с JSON-объектом"
                ));
            }
        };
        out.push(HistoryToolCall { name: name.to_string(), arguments });
    }
    Ok(out)
}

fn render_history_tool_calls(calls: &[HistoryToolCall]) -> String {
    let mut s = String::new();
    for c in calls {
        if !s.is_empty() {
            s.push('\n');
        }
        s.push_str("<tool_call>{\"name\":");
        s.push_str(&json_str(&c.name));
        s.push_str(",\"arguments\":");
        s.push_str(&c.arguments.render());
        s.push_str("}</tool_call>");
    }
    s
}

#[derive(Debug, Clone, PartialEq)]
struct ModelToolCall {
    name: String,
    arguments: Json,
}

/// Найти сбалансированный JSON-объект в начале строки (после пробелов).
fn balanced_json_object(s: &str) -> Option<(String, usize)> {
    let mut depth = 0usize;
    let mut started = false;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, c) in s.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => {
                depth += 1;
                started = true;
            }
            '}' if started => {
                depth -= 1;
                if depth == 0 {
                    let end = idx + c.len_utf8();
                    return Some((s[..end].to_string(), end));
                }
            }
            _ => {}
        }
    }
    None
}

/// Один блок `<tool_call>`: JSON-объект с `name` и `arguments`.
/// Закрывающий тег необязателен — Qwen иногда обрывает его на `stop`,
/// но сбалансированный JSON уже позволяет принять вызов.
fn parse_one_model_call(text: &str, tools: &[ToolSpec]) -> Option<(ModelToolCall, usize)> {
    let start = text.find('{')?;
    let prefix = text[..start].trim();
    if !prefix.is_empty() && prefix != "```" && prefix != "```json" {
        return None;
    }
    let (raw, json_len) = balanced_json_object(&text[start..])?;
    let value = parse_json(&raw).ok()?;
    let name = value.get("name")?.as_str()?;
    if !valid_tool_name(name) || !tools.iter().any(|t| t.name == name) {
        return None;
    }
    let arguments = match value.get("arguments") {
        None | Some(Json::Null) => Json::Object(Vec::new()),
        Some(p @ Json::Object(_)) => p.clone(),
        Some(Json::String(s)) => {
            let parsed = parse_json(s).ok()?;
            parsed.as_object()?;
            parsed
        }
        Some(_) => return None,
    };
    let mut used = start + json_len;
    let tail = &text[used..];
    let trimmed = tail.trim_start();
    if trimmed.starts_with("</tool_call>") {
        used += (tail.len() - trimmed.len()) + "</tool_call>".len();
    }
    Some((ModelToolCall { name: name.to_string(), arguments }, used))
}

/// Разобрать ответ модели: валидные вызовы — в `tool_calls`, остальное —
/// в `content`. Неизвестный инструмент или кривые аргументы остаются
/// текстом: сервер не выдаёт клиенту вызов, который тот не сможет
/// исполнить.
fn parse_model_tool_calls(
    text: &str,
    tools: &[ToolSpec],
) -> (Option<String>, Vec<ModelToolCall>) {
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        content.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        match parse_one_model_call(after, tools) {
            Some((call, used)) => {
                calls.push(call);
                rest = &after[used..];
            }
            None => {
                content.push_str("<tool_call>");
                rest = after;
            }
        }
    }
    content.push_str(rest);
    let content = content.trim().to_string();
    (if content.is_empty() { None } else { Some(content) }, calls)
}

/// Разобрать ответ с учётом контракта `tool_choice`: `auto` принимает
/// любые вызовы, `required` — хотя бы один, именованный — только указанную
/// функцию. Нарушение контракта — ошибка, а не тихая подмена ответа.
fn apply_tool_choice(
    text: &str,
    tools: &[ToolSpec],
    choice: &ToolChoice,
) -> Result<(Option<String>, Vec<ModelToolCall>), String> {
    if !choice.calls_allowed() || tools.is_empty() {
        return Ok((Some(text.to_string()), Vec::new()));
    }
    let (content, mut calls) = parse_model_tool_calls(text, tools);
    match choice {
        ToolChoice::Auto => Ok((content, calls)),
        ToolChoice::Required => {
            if calls.is_empty() {
                return Err(
                    "tool_choice=required: модель не вернула вызов инструмента".to_string()
                );
            }
            Ok((content, calls))
        }
        ToolChoice::Function(name) => {
            calls.retain(|c| c.name == *name);
            if calls.is_empty() {
                return Err(format!(
                    "tool_choice: модель не вызвала обязательный инструмент {name:?}"
                ));
            }
            Ok((content, calls))
        }
        ToolChoice::None => unreachable!("calls_allowed отсекает none"),
    }
}

/// `response_format=json_object` проверяется по факту: грамматика llama.cpp
/// обещает валидный JSON только для GGUF-пути. Ошибка честная, без
/// «починим» ответ.
fn ensure_json_object(text: &str) -> Result<(), String> {
    let value = parse_json(text)
        .map_err(|e| format!("response_format=json_object: ответ не JSON: {e}"))?;
    if value.as_object().is_none() {
        return Err(
            "response_format=json_object: ответ не является JSON-объектом".to_string()
        );
    }
    Ok(())
}

/// Вызов в форме ответа OpenAI: `arguments` — строка с JSON.
#[derive(Debug, Clone)]
struct WireToolCall {
    id: String,
    name: String,
    arguments: Json,
}

impl WireToolCall {
    fn json(&self) -> String {
        format!(
            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\
             \"arguments\":{}}}}}",
            json_str(&self.id),
            json_str(&self.name),
            json_str(&self.arguments.render())
        )
    }
}

fn assistant_message_json(content: Option<&str>, calls: &[WireToolCall]) -> String {
    let mut s = format!(
        "{{\"role\":\"assistant\",\"content\":{}}}",
        content.map_or("null".to_string(), json_str)
    );
    if calls.is_empty() {
        return s;
    }
    s.pop();
    s.push_str(",\"tool_calls\":[");
    for (i, call) in calls.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&call.json());
    }
    s.push_str("]}");
    s
}

fn tool_calls_delta_json(calls: &[WireToolCall]) -> String {
    let mut s = String::from("{\"tool_calls\":[");
    for (i, call) in calls.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"index\":{i},\"id\":{},\"type\":\"function\",\"function\":\
             {{\"name\":{},\"arguments\":{}}}}}",
            json_str(&call.id),
            json_str(&call.name),
            json_str(&call.arguments.render())
        ));
    }
    s.push_str("]}");
    s
}

fn parse_chat_request(body: &[u8], max_tokens_cap: usize) -> Result<ChatRequest, String> {
    let text = std::str::from_utf8(body).map_err(|e| format!("тело не UTF-8: {e}"))?;
    let root = parse_json(text)?;
    if !matches!(root, Json::Object(_)) {
        return Err("тело должно быть JSON-объектом".to_string());
    }
    let common = parse_common(&root, max_tokens_cap)?;
    let tools = parse_tools(&root)?;
    let tool_choice = parse_tool_choice(&root, &tools)?;
    if common.json && !tools.is_empty() {
        return Err(
            "response_format=json_object несовместим с tools: вызов инструмента \
             не является JSON-объектом сообщения"
                .to_string(),
        );
    }
    let messages_json = root
        .get("messages")
        .and_then(Json::as_array)
        .ok_or_else(|| "messages: нужен непустой массив".to_string())?;
    if messages_json.is_empty() {
        return Err("messages: нужен непустой массив".to_string());
    }
    if messages_json.len() > MAX_MESSAGES {
        return Err(format!("messages: не больше {MAX_MESSAGES} сообщений"));
    }
    let mut messages = Vec::with_capacity(messages_json.len() + 1);
    for (i, m) in messages_json.iter().enumerate() {
        let role = m
            .get("role")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("messages[{i}].role: нужна строка"))?;
        let mut content = match m.get("content") {
            None | Some(Json::Null) => String::new(),
            Some(Json::String(s)) => {
                if s.chars().count() > MAX_MESSAGE_CHARS {
                    return Err(format!(
                        "messages[{i}].content: длиннее {MAX_MESSAGE_CHARS} символов"
                    ));
                }
                s.clone()
            }
            Some(_) => {
                return Err(format!(
                    "messages[{i}].content: нужна строка или null"
                ));
            }
        };
        match role {
            "system" | "user" => {
                messages.push((role.to_string(), content));
            }
            "assistant" => {
                let calls = parse_history_tool_calls(m, i)?;
                if !calls.is_empty() {
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(&render_history_tool_calls(&calls));
                }
                messages.push(("assistant".to_string(), content));
            }
            "tool" => {
                let id = m
                    .get("tool_call_id")
                    .and_then(Json::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        format!("messages[{i}].tool_call_id: нужна непустая строка")
                    })?;
                if id.chars().count() > 128 {
                    return Err(format!(
                        "messages[{i}].tool_call_id: длиннее 128 символов"
                    ));
                }
                messages.push(("tool".to_string(), content));
            }
            other => {
                return Err(format!(
                    "messages[{i}].role={other:?} не поддержана \
                     (system/user/assistant/tool)"
                ));
            }
        }
    }
    if !messages.iter().any(|(role, _)| role == "user") {
        return Err("messages: нужен хотя бы один user-ход".to_string());
    }
    if tool_choice.calls_allowed() && !tools.is_empty() {
        messages.insert(
            0,
            ("system".to_string(), tools_instruction(&tools, &tool_choice)),
        );
    }
    if common.json {
        messages.insert(
            0,
            (
                "system".to_string(),
                "# Формат ответа\n\nВерни ровно один JSON-объект и ничего \
                 кроме него: без markdown, пояснений и текста вокруг."
                    .to_string(),
            ),
        );
    }
    let mut gen = common.gen;
    gen.json = common.json;

    Ok(ChatRequest {
        model: common.model,
        messages,
        gen,
        n: common.n,
        stream: common.stream,
        include_usage: common.include_usage,
        tools,
        tool_choice,
        json: common.json,
    })
}

fn parse_completion_request(
    body: &[u8],
    max_tokens_cap: usize,
) -> Result<CompletionRequest, String> {
    let text = std::str::from_utf8(body).map_err(|e| format!("тело не UTF-8: {e}"))?;
    let root = parse_json(text)?;
    if !matches!(root, Json::Object(_)) {
        return Err("тело должно быть JSON-объектом".to_string());
    }
    let common = parse_common(&root, max_tokens_cap)?;
    for key in ["tools", "tool_choice"] {
        if root.get(key).is_some_and(|v| !matches!(v, Json::Null)) {
            return Err(format!(
                "{key} не поддержан в /v1/completions; \
                 используйте /v1/chat/completions"
            ));
        }
    }
    // `text` — no-op, а JSON-режим требует чат-контракта и грамматики.
    if common.json {
        return Err(
            "response_format=json_object не поддержан в /v1/completions; \
             используйте /v1/chat/completions"
                .to_string(),
        );
    }
    let prompt = match root.get("prompt") {
        Some(Json::String(s)) if !s.is_empty() => s.clone(),
        Some(Json::String(_)) => return Err("prompt: нужна непустая строка".to_string()),
        Some(Json::Array(_)) => {
            return Err("prompt: в v1 поддержана одна строка, не массив".to_string())
        }
        None | Some(Json::Null) => return Err("prompt: нужна строка".to_string()),
        Some(_) => return Err("prompt: нужна строка".to_string()),
    };
    if prompt.chars().count() > 32_768 {
        return Err("prompt: длиннее 32 768 символов".to_string());
    }
    let suffix = match root.get("suffix") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) if s.is_empty() => None,
        Some(Json::String(s)) => Some(s.clone()),
        Some(_) => return Err("suffix: нужна строка".to_string()),
    };

    Ok(CompletionRequest {
        model: common.model,
        prompt,
        suffix,
        gen: common.gen,
        n: common.n,
        stream: common.stream,
        include_usage: common.include_usage,
    })
}

/// Лимиты embeddings-запроса: одна пачка не должна превращаться в
/// минуты счёта и мегабайты векторов. Тело целиком и так ≤1 МиБ.
const MAX_EMBED_INPUTS: usize = 64;
const MAX_EMBED_CHARS: usize = 32 * 1024;

fn validate_embed_text(s: &str, index: Option<usize>) -> Result<String, String> {
    let label = match index {
        Some(i) => format!("input[{i}]"),
        None => "input".to_string(),
    };
    if s.trim().is_empty() {
        return Err(format!("{label}: пустая строка"));
    }
    if s.chars().count() > MAX_EMBED_CHARS {
        return Err(format!(
            "{label}: длиннее {MAX_EMBED_CHARS} символов; разбейте текст"
        ));
    }
    Ok(s.to_string())
}

/// Разбор `POST /v1/embeddings`. Поддержаны `input` строкой или массивом
/// строк (до 64), `encoding_format=float|base64`; массивы токенов,
/// `dimensions` и `user` отклоняются явно: сервер не токенизирует за
/// клиента и не ведёт аккаунтов.
fn parse_embeddings_request(body: &[u8]) -> Result<EmbeddingRequest, String> {
    let text = std::str::from_utf8(body).map_err(|e| format!("тело не UTF-8: {e}"))?;
    let root = parse_json(text)?;
    if !matches!(root, Json::Object(_)) {
        return Err("тело должно быть JSON-объектом".to_string());
    }
    let model = match root.get("model") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => return Err("model должен быть непустой строкой".to_string()),
    };
    if root
        .get("dimensions")
        .is_some_and(|v| !matches!(v, Json::Null))
    {
        return Err(
            "dimensions не поддержан: размерность задаёт загруженная модель".to_string(),
        );
    }
    if root.get("user").is_some_and(|v| !matches!(v, Json::Null)) {
        return Err("user не поддержан: аккаунтов и идентификаторов нет".to_string());
    }
    let format = match root.get("encoding_format") {
        None | Some(Json::Null) => EmbeddingFormat::Float,
        Some(Json::String(s)) if s == "float" => EmbeddingFormat::Float,
        Some(Json::String(s)) if s == "base64" => EmbeddingFormat::Base64,
        Some(Json::String(s)) => {
            return Err(format!(
                "encoding_format={s:?}: доступны float/base64"
            ));
        }
        Some(_) => return Err("encoding_format: нужна строка".to_string()),
    };
    let input = root
        .get("input")
        .ok_or_else(|| "input: нужна строка или массив строк".to_string())?;
    let inputs = match input {
        Json::String(s) => vec![validate_embed_text(s, None)?],
        Json::Array(items) => {
            if items.is_empty() {
                return Err("input: нужен непустой массив строк".to_string());
            }
            if items.len() > MAX_EMBED_INPUTS {
                return Err(format!(
                    "input: не больше {MAX_EMBED_INPUTS} строк за запрос"
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for (i, v) in items.iter().enumerate() {
                match v {
                    Json::String(s) => out.push(validate_embed_text(s, Some(i))?),
                    Json::Array(_) => {
                        return Err(format!(
                            "input[{i}]: массивы токенов не поддержаны; нужна строка"
                        ));
                    }
                    _ => return Err(format!("input[{i}]: нужна строка")),
                }
            }
            out
        }
        Json::Null => return Err("input: нужна строка или массив строк".to_string()),
        _ => return Err("input: нужна строка или массив строк".to_string()),
    };
    Ok(EmbeddingRequest { model, inputs, format })
}

fn as_u64(v: &Json) -> Option<u64> {
    let n = v.as_f64()?;
    if n.is_finite() && n >= 0.0 && n.fract() == 0.0 && n <= u64::MAX as f64 {
        Some(n as u64)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Тело запроса/ответа роя (JSON внутри кадров InferAsk/InferReply)
// ---------------------------------------------------------------------------

/// Запрос к узлу роя. Сериализуется в JSON и едет кадром `InferAsk`;
/// принимающая сторона — тоже `dinet-openai`. Тело не содержит имён
/// файлов, ключей и памяти: только сообщения/промпт и параметры.
#[derive(Debug, Clone, PartialEq)]
pub enum SwarmAsk {
    Chat {
        messages: Vec<(String, String)>,
        gen: GenOptions,
    },
    Completion {
        prompt: String,
        suffix: Option<String>,
        gen: GenOptions,
    },
}

fn gen_json(gen: &GenOptions, out: &mut String) {
    if let Some(n) = gen.max_tokens {
        out.push_str(&format!(",\"max_tokens\":{n}"));
    }
    if let Some(t) = gen.temp {
        out.push_str(&format!(",\"temperature\":{t}"));
    }
    if let Some(p) = gen.top_p {
        out.push_str(&format!(",\"top_p\":{p}"));
    }
    if let Some(s) = gen.seed {
        out.push_str(&format!(",\"seed\":{s}"));
    }
    if !gen.stop.is_empty() {
        out.push_str(",\"stop\":[");
        for (i, s) in gen.stop.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&json_str(s));
        }
        out.push(']');
    }
    if gen.json {
        out.push_str(",\"json\":true");
    }
}

impl SwarmAsk {
    pub fn to_json(&self) -> String {
        match self {
            SwarmAsk::Chat { messages, gen } => {
                let mut s = String::from("{\"kind\":\"chat\",\"messages\":[");
                for (i, (role, content)) in messages.iter().enumerate() {
                    if i > 0 {
                        s.push(',');
                    }
                    s.push('[');
                    s.push_str(&json_str(role));
                    s.push(',');
                    s.push_str(&json_str(content));
                    s.push(']');
                }
                s.push(']');
                gen_json(gen, &mut s);
                s.push('}');
                s
            }
            SwarmAsk::Completion { prompt, suffix, gen } => {
                let mut s =
                    format!("{{\"kind\":\"completion\",\"prompt\":{}", json_str(prompt));
                if let Some(suffix) = suffix {
                    s.push_str(",\"suffix\":");
                    s.push_str(&json_str(suffix));
                }
                gen_json(gen, &mut s);
                s.push('}');
                s
            }
        }
    }

    /// Разбор на принимающем узле. Лимиты те же, что у HTTP-входа:
    /// чужой узел не должен прислать больше, чем разрешено локально.
    pub fn parse(body: &[u8], max_tokens_cap: usize) -> Result<SwarmAsk, String> {
        let text = std::str::from_utf8(body)
            .map_err(|e| format!("swarm: тело не UTF-8: {e}"))?;
        let root = parse_json(text)?;
        if root.as_object().is_none() {
            return Err("swarm: нужен JSON-объект".to_string());
        }
        let kind = root
            .get("kind")
            .and_then(Json::as_str)
            .ok_or_else(|| "swarm: kind: нужна строка".to_string())?;
        let mut gen = parse_gen_fields(&root, max_tokens_cap)?;
        match root.get("json") {
            None | Some(Json::Null) => {}
            Some(v) => {
                gen.json = v
                    .as_bool()
                    .ok_or_else(|| "swarm: json: нужно true или false".to_string())?;
            }
        }
        match kind {
            "chat" => {
                let arr = root
                    .get("messages")
                    .and_then(Json::as_array)
                    .ok_or_else(|| "swarm: messages: нужен массив".to_string())?;
                if arr.is_empty() || arr.len() > MAX_MESSAGES {
                    return Err(format!(
                        "swarm: messages: нужно 1..={MAX_MESSAGES} сообщений"
                    ));
                }
                let mut messages = Vec::with_capacity(arr.len());
                for (i, m) in arr.iter().enumerate() {
                    let pair = m
                        .as_array()
                        .ok_or_else(|| format!("swarm: messages[{i}]: нужна пара [role,content]"))?;
                    if pair.len() != 2 {
                        return Err(format!(
                            "swarm: messages[{i}]: нужна пара [role,content]"
                        ));
                    }
                    let role = pair[0]
                        .as_str()
                        .ok_or_else(|| format!("swarm: messages[{i}].role: нужна строка"))?;
                    if !matches!(role, "system" | "user" | "assistant" | "tool") {
                        return Err(format!(
                            "swarm: messages[{i}].role={role:?} не поддержана"
                        ));
                    }
                    let content = pair[1].as_str().ok_or_else(|| {
                        format!("swarm: messages[{i}].content: нужна строка")
                    })?;
                    if content.chars().count() > MAX_MESSAGE_CHARS {
                        return Err(format!(
                            "swarm: messages[{i}].content длиннее {MAX_MESSAGE_CHARS} символов"
                        ));
                    }
                    messages.push((role.to_string(), content.to_string()));
                }
                if !messages.iter().any(|(role, _)| role == "user") {
                    return Err("swarm: messages: нужен хотя бы один user-ход".to_string());
                }
                Ok(SwarmAsk::Chat { messages, gen })
            }
            "completion" => {
                let prompt = root
                    .get("prompt")
                    .and_then(Json::as_str)
                    .ok_or_else(|| "swarm: prompt: нужна строка".to_string())?;
                if prompt.is_empty() {
                    return Err("swarm: prompt: нужна непустая строка".to_string());
                }
                if prompt.chars().count() > 32_768 {
                    return Err("swarm: prompt длиннее 32 768 символов".to_string());
                }
                let suffix = match root.get("suffix") {
                    None | Some(Json::Null) => None,
                    Some(Json::String(s)) if s.is_empty() => None,
                    Some(Json::String(s)) => {
                        if s.chars().count() > 32_768 {
                            return Err(
                                "swarm: suffix длиннее 32 768 символов".to_string()
                            );
                        }
                        Some(s.clone())
                    }
                    Some(_) => return Err("swarm: suffix: нужна строка".to_string()),
                };
                Ok(SwarmAsk::Completion {
                    prompt: prompt.to_string(),
                    suffix,
                    gen,
                })
            }
            other => Err(format!(
                "swarm: kind={other:?}: поддержаны chat/completion"
            )),
        }
    }
}

/// Ответ узла роя. `stats` — реальные счётчики удалённой модели,
/// чтобы `usage` локального API оставался честным.
#[derive(Debug, Clone, PartialEq)]
pub struct SwarmReply {
    pub text: String,
    pub backend: String,
    pub model: String,
    pub stats: GenStats,
}

impl SwarmReply {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"text\":{},\"backend\":{},\"model\":{},\
             \"prompt_tokens\":{},\"completion_tokens\":{},\
             \"stopped_by_limit\":{}}}",
            json_str(&self.text),
            json_str(&self.backend),
            json_str(&self.model),
            self.stats.prompt_tokens,
            self.stats.generated_tokens,
            self.stats.stopped_by_limit
        )
    }

    pub fn parse(body: &[u8]) -> Result<SwarmReply, String> {
        let text = std::str::from_utf8(body)
            .map_err(|e| format!("swarm: ответ не UTF-8: {e}"))?;
        let root = parse_json(text)?;
        let text = root
            .get("text")
            .and_then(Json::as_str)
            .ok_or_else(|| "swarm: ответ без text".to_string())?;
        let stats = GenStats {
            prompt_tokens: root
                .get("prompt_tokens")
                .and_then(as_u64)
                .unwrap_or(0) as usize,
            generated_tokens: root
                .get("completion_tokens")
                .and_then(as_u64)
                .unwrap_or(0) as usize,
            stopped_by_limit: root
                .get("stopped_by_limit")
                .and_then(Json::as_bool)
                .unwrap_or(false),
            ..GenStats::default()
        };
        Ok(SwarmReply {
            text: text.to_string(),
            backend: root
                .get("backend")
                .and_then(Json::as_str)
                .unwrap_or("unknown")
                .to_string(),
            model: root
                .get("model")
                .and_then(Json::as_str)
                .unwrap_or("unknown")
                .to_string(),
            stats,
        })
    }
}

/// Сообщение об ошибке из `InferReply { ok:false }`.
#[cfg_attr(not(feature = "p2p"), allow(dead_code))]
fn swarm_error_message(body: &[u8]) -> String {
    std::str::from_utf8(body)
        .ok()
        .and_then(|t| parse_json(t).ok())
        .and_then(|j| j.get("error").and_then(Json::as_str).map(str::to_string))
        .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned())
}

// ---------------------------------------------------------------------------
// Тесты: без модели, сети и реальных сокетов
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Arc<Shared> {
        Shared::new(
            Backend::Toy(ToyChatModel::default()),
            Config {
                model_name: "toy-v0".to_string(),
                token: None,
                max_tokens_cap: 64,
                quality: None,
                quality_gate: None,
            },
        )
    }

    fn req(method: &str, path: &str, body: &str) -> Request {
        Request {
            method: method.to_string(),
            path: path.to_string(),
            headers: Vec::new(),
            body: body.as_bytes().to_vec(),
        }
    }

    fn json_reply(reply: Reply) -> Response {
        match reply {
            Reply::Json(r) => r,
            Reply::Sse(_) => panic!("ожидался JSON, получен SSE"),
        }
    }

    fn collect_sse(shared: &Shared, reply: Reply) -> String {
        let Reply::Sse(plan) = reply else {
            panic!("ожидался SSE");
        };
        let mut out = Vec::new();
        shared.stream(plan, &mut out).expect("SSE без ошибок записи");
        String::from_utf8(out).expect("SSE — валидный UTF-8")
    }

    #[test]
    fn json_parses_nested_unicode_and_escapes() {
        let v = parse_json(
            r#"{"a":"б\"в","b":[1,true,null,{"c":-2.5}],"u":"\u041f","emoji":"\ud83d\ude00"}"#,
        )
        .expect("json");
        assert_eq!(v.get("a").and_then(Json::as_str), Some("б\"в"));
        assert_eq!(v.get("u").and_then(Json::as_str), Some("П"));
        assert_eq!(v.get("emoji").and_then(Json::as_str), Some("😀"));
        let arr = v.get("b").and_then(Json::as_array).expect("array");
        assert_eq!(arr.len(), 4);
        assert_eq!(arr[2], Json::Null);
        assert_eq!(arr[3].get("c").and_then(Json::as_f64), Some(-2.5));
        assert!(parse_json("{\"a\":1,}").is_err());
        assert!(parse_json("[] мусор").is_err());
    }

    #[test]
    fn json_depth_is_limited() {
        let ok = format!(
            "{}{}",
            "[".repeat(MAX_JSON_DEPTH),
            "]".repeat(MAX_JSON_DEPTH)
        );
        assert!(parse_json(&ok).is_ok());
        let deep = "[".repeat(MAX_JSON_DEPTH + 1);
        let err = parse_json(&deep).expect_err("глубина");
        assert!(err.contains("глубже"), "{err}");
    }

    #[test]
    fn json_str_escapes_control_and_quotes() {
        assert_eq!(json_str("a\"b\\c\n\t\u{1}"), "\"a\\\"b\\\\c\\n\\t\\u0001\"");
        assert_eq!(json_str("Привет"), "\"Привет\"");
    }

    #[test]
    fn base64_encoding_matches_rfc4648() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"M"), "TQ==");
        assert_eq!(base64_encode(b"Ma"), "TWE=");
        assert_eq!(base64_encode(b"Man"), "TWFu");
        assert_eq!(base64_encode(&[0xFB, 0xFF, 0xFE]), "+//+");
    }

    #[test]
    fn chat_request_accepts_basic_fields() {
        let body = r#"{"model":"toy-v0","messages":[
            {"role":"system","content":"Отвечай кратко"},
            {"role":"user","content":"Привет"}],
            "temperature":0,"max_tokens":8,"top_p":0.9,"seed":7,
            "stop":["END"],"stream":false}"#;
        let p = parse_chat_request(body.as_bytes(), 64).expect("valid");
        assert_eq!(p.model.as_deref(), Some("toy-v0"));
        assert_eq!(p.messages.len(), 2);
        assert_eq!(p.gen.max_tokens, Some(8));
        assert_eq!(p.gen.temp, Some(0.0));
        assert_eq!(p.gen.top_p, Some(0.9));
        assert_eq!(p.gen.seed, Some(7));
        assert_eq!(p.gen.stop, vec!["END".to_string()]);
    }

    #[test]
    fn chat_request_rejects_unsupported_and_invalid() {
        let base = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        assert!(parse_chat_request(base.as_bytes(), 64).is_ok());
        for (needle, body) in [
            ("tool_call_id", r#"{"messages":[{"role":"tool","content":"hi"}]}"#),
            ("n", r#"{"n":0,"messages":[{"role":"user","content":"hi"}]}"#),
            ("n", r#"{"n":9,"messages":[{"role":"user","content":"hi"}]}"#),
            ("n", r#"{"n":"2","messages":[{"role":"user","content":"hi"}]}"#),
            ("response_format", r#"{"response_format":{"type":"json_schema"},"messages":[{"role":"user","content":"hi"}]}"#),
            ("max_tokens", r#"{"max_tokens":999,"messages":[{"role":"user","content":"hi"}]}"#),
            ("temperature", r#"{"temperature":3,"messages":[{"role":"user","content":"hi"}]}"#),
            ("top_p", r#"{"top_p":2,"messages":[{"role":"user","content":"hi"}]}"#),
            ("role", r#"{"messages":[{"role":"developer","content":"hi"}]}"#),
            ("user-ход", r#"{"messages":[{"role":"system","content":"hi"}]}"#),
            ("stop", r#"{"stop":["a","b","c","d","e"],"messages":[{"role":"user","content":"hi"}]}"#),
            ("stream", r#"{"stream":"yes","messages":[{"role":"user","content":"hi"}]}"#),
            ("stream_options", r#"{"stream_options":5,"messages":[{"role":"user","content":"hi"}]}"#),
            ("include_usage", r#"{"stream_options":{"include_usage":"yes"},"messages":[{"role":"user","content":"hi"}]}"#),
        ] {
            let err = parse_chat_request(body.as_bytes(), 64).expect_err(body);
            assert!(err.contains(needle), "{needle}: {err}");
        }
        assert!(parse_chat_request(b"{", 64).is_err());
        assert!(parse_chat_request(b"", 64).is_err());
    }

    #[test]
    fn chat_request_accepts_stream_and_stream_options() {
        let body = r#"{"messages":[{"role":"user","content":"hi"}],
            "stream":true,"stream_options":{"include_usage":true}}"#;
        let p = parse_chat_request(body.as_bytes(), 64).expect("valid");
        assert!(p.stream);
        assert!(p.include_usage);
        let no_usage = r#"{"messages":[{"role":"user","content":"hi"}],
            "stream":true,"stream_options":{}}"#;
        assert!(!parse_chat_request(no_usage.as_bytes(), 64).unwrap().include_usage);
        let off = r#"{"messages":[{"role":"user","content":"hi"}],"stream":false}"#;
        assert!(!parse_chat_request(off.as_bytes(), 64).unwrap().stream);
    }

    fn weather_tool() -> ToolSpec {
        ToolSpec {
            name: "get_weather".to_string(),
            description: Some("Погода в городе".to_string()),
            parameters: parse_json(
                r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#,
            )
            .expect("schema"),
        }
    }

    #[test]
    fn json_render_roundtrips_and_compacts_numbers() {
        let v = parse_json(r#"{"a":[1,true,null,"б\n\"в"],"b":-2.5,"c":4.0}"#)
            .expect("json");
        let rendered = v.render();
        assert_eq!(parse_json(&rendered).expect("rendered"), v);
        assert!(rendered.contains("\"c\":4}"), "{rendered}");
    }

    #[test]
    fn chat_request_parses_tools_and_injects_instruction() {
        let body = r#"{"messages":[
            {"role":"system","content":"Ты помощник"},
            {"role":"user","content":"Погода в Париже?"}],
            "tools":[{"type":"function","function":{
                "name":"get_weather","description":"Погода в городе",
                "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
            "tool_choice":"auto"}"#;
        let p = parse_chat_request(body.as_bytes(), 64).expect("tools");
        assert_eq!(p.tools.len(), 1);
        assert_eq!(p.tools[0].name, "get_weather");
        assert_eq!(p.tool_choice, ToolChoice::Auto);
        assert_eq!(p.messages.len(), 3);
        assert_eq!(p.messages[0].0, "system");
        assert!(p.messages[0].1.contains("<tools>"), "{}", p.messages[0].1);
        assert!(p.messages[0].1.contains("get_weather"), "{}", p.messages[0].1);
        assert!(p.messages[0].1.contains("<tool_call>"), "{}", p.messages[0].1);
        assert_eq!(p.messages[1].1, "Ты помощник");
        assert_eq!(p.messages[2].1, "Погода в Париже?");

        let no_choice = r#"{"messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"get_weather"}}]}"#;
        let p = parse_chat_request(no_choice.as_bytes(), 64).expect("default auto");
        assert_eq!(p.tool_choice, ToolChoice::Auto);
        assert!(p.messages[0].1.contains("<tools>"), "{}", p.messages[0].1);
    }

    #[test]
    fn chat_request_tool_choice_none_does_not_inject() {
        let body = r#"{"messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"get_weather"}}],
            "tool_choice":"none"}"#;
        let p = parse_chat_request(body.as_bytes(), 64).expect("none");
        assert_eq!(p.tool_choice, ToolChoice::None);
        assert_eq!(p.messages.len(), 1);
        assert_eq!(p.messages[0], ("user".to_string(), "hi".to_string()));
    }

    #[test]
    fn chat_request_supports_required_and_named_tool_choice() {
        let tools = r#""tools":[{"type":"function","function":{
            "name":"get_weather","description":"Погода",
            "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#;
        let required = format!(
            r#"{{"messages":[{{"role":"user","content":"Погода?"}}],{tools},
               "tool_choice":"required"}}"#
        );
        let p = parse_chat_request(required.as_bytes(), 64).expect("required");
        assert_eq!(p.tool_choice, ToolChoice::Required);
        assert!(p.messages[0].1.contains("Обязательно"), "{}", p.messages[0].1);
        assert!(p.messages[0].1.contains("<tool_call>"), "{}", p.messages[0].1);

        let named = format!(
            r#"{{"messages":[{{"role":"user","content":"Погода?"}}],{tools},
               "tool_choice":{{"type":"function","function":{{"name":"get_weather"}}}}}}"#
        );
        let p = parse_chat_request(named.as_bytes(), 64).expect("named");
        assert_eq!(p.tool_choice, ToolChoice::Function("get_weather".to_string()));
        assert!(p.messages[0].1.contains("Обязательно"), "{}", p.messages[0].1);
        assert!(p.messages[0].1.contains("get_weather"), "{}", p.messages[0].1);

        let unknown = format!(
            r#"{{"messages":[{{"role":"user","content":"Погода?"}}],{tools},
               "tool_choice":{{"type":"function","function":{{"name":"rm_rf"}}}}}}"#
        );
        let err = parse_chat_request(unknown.as_bytes(), 64).expect_err("unknown");
        assert!(err.contains("нет в tools"), "{err}");

        let no_tools = r#"{"messages":[{"role":"user","content":"hi"}],
            "tool_choice":"required"}"#;
        let err = parse_chat_request(no_tools.as_bytes(), 64).expect_err("no tools");
        assert!(err.contains("непустой tools"), "{err}");
    }

    #[test]
    fn chat_request_json_object_sets_grammar_and_instruction() {
        let body = r#"{"response_format":{"type":"json_object"},
            "messages":[{"role":"user","content":"Париж в JSON"}]}"#;
        let p = parse_chat_request(body.as_bytes(), 64).expect("json_object");
        assert!(p.json);
        assert!(p.gen.json, "грамматика должна дойти до декодера");
        assert_eq!(p.messages.len(), 2);
        assert_eq!(p.messages[0].0, "system");
        assert!(p.messages[0].1.contains("JSON-объект"), "{}", p.messages[0].1);
        assert_eq!(p.messages[1].1, "Париж в JSON");

        let text = r#"{"response_format":{"type":"text"},
            "messages":[{"role":"user","content":"hi"}]}"#;
        let p = parse_chat_request(text.as_bytes(), 64).expect("text");
        assert!(!p.json);
        assert!(!p.gen.json);

        let with_tools = r#"{"response_format":{"type":"json_object"},
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"a"}}]}"#;
        let err = parse_chat_request(with_tools.as_bytes(), 64).expect_err("tools+json");
        assert!(err.contains("несовместим с tools"), "{err}");
    }

    #[test]
    fn tool_choice_contract_is_enforced() {
        let tools = vec![weather_tool()];
        let call = "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Париж\"}}</tool_call>";
        let plain = "Просто текст без вызова";

        let (_, calls) = apply_tool_choice(call, &tools, &ToolChoice::Auto).expect("auto");
        assert_eq!(calls.len(), 1);

        let (_, calls) =
            apply_tool_choice(call, &tools, &ToolChoice::Required).expect("required met");
        assert_eq!(calls.len(), 1);
        let err = apply_tool_choice(plain, &tools, &ToolChoice::Required)
            .expect_err("required unmet");
        assert!(err.contains("required"), "{err}");

        let (_, calls) = apply_tool_choice(
            call,
            &tools,
            &ToolChoice::Function("get_weather".to_string()),
        )
        .expect("named met");
        assert_eq!(calls.len(), 1);
        let err = apply_tool_choice(
            plain,
            &tools,
            &ToolChoice::Function("get_weather".to_string()),
        )
        .expect_err("named unmet");
        assert!(err.contains("get_weather"), "{err}");

        let (_, calls) = apply_tool_choice(plain, &tools, &ToolChoice::None).expect("none");
        assert!(calls.is_empty());
    }

    #[test]
    fn json_object_validation_is_strict() {
        assert!(ensure_json_object(r#"{"city":"Париж","temp":21}"#).is_ok());
        assert!(ensure_json_object("  {\"a\":[1,2]}  ").is_ok());
        assert!(ensure_json_object(r#"["не объект"]"#).is_err());
        assert!(ensure_json_object("Вот JSON: {\"a\":1}").is_err());
        assert!(ensure_json_object("не JSON").is_err());
    }

    #[test]
    fn chat_request_parses_tool_history() {
        let body = r#"{"messages":[
            {"role":"user","content":"Погода в Париже?"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1",
                "type":"function","function":{"name":"get_weather",
                "arguments":"{\"city\":\"Paris\"}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"+21, ясно"},
            {"role":"user","content":"Спасибо"}]}"#;
        let p = parse_chat_request(body.as_bytes(), 64).expect("history");
        assert_eq!(p.messages.len(), 4);
        assert_eq!(p.messages[0].1, "Погода в Париже?");
        assert_eq!(p.messages[1].0, "assistant");
        assert!(
            p.messages[1].1.contains(
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>"
            ),
            "{}",
            p.messages[1].1
        );
        assert_eq!(p.messages[2], ("tool".to_string(), "+21, ясно".to_string()));
        assert_eq!(p.messages[3].1, "Спасибо");
        assert!(!p.messages[0].1.contains("<tools>"), "tools не переданы");
    }

    #[test]
    fn chat_request_rejects_bad_tools() {
        let msg = r#""messages":[{"role":"user","content":"hi"}]"#;
        for (needle, tail) in [
            ("tools", r#""tools":{}"#),
            (
                "tools",
                r#""tools":[{"type":"function","function":{"name":"bad name","parameters":{}}}]"#,
            ),
            (
                "tools",
                r#""tools":[{"type":"function","function":{"name":"a","parameters":[]}}]"#,
            ),
            (
                "tools",
                r#""tools":[{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"a"}}]"#,
            ),
            (
                "tool_choice",
                r#""tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":"sometimes""#,
            ),
            (
                "tool_choice",
                r#""tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function"}"#,
            ),
            ("functions", r#""functions":[{"name":"a"}]"#),
            ("function_call", r#""function_call":{"name":"a"}"#),
        ] {
            let body = format!("{{{msg},{tail}}}");
            let err = parse_chat_request(body.as_bytes(), 64).expect_err(&body);
            assert!(err.contains(needle), "{needle}: {err}");
        }
        let empty = format!("{{{msg},\"tools\":[]}}");
        let p = parse_chat_request(empty.as_bytes(), 64).expect("пустой tools");
        assert!(p.tools.is_empty());
        assert_eq!(p.messages.len(), 1);
    }

    #[test]
    fn tool_call_parser_accepts_closed_and_unclosed_blocks() {
        let tools = vec![weather_tool()];
        let (content, calls) = parse_model_tool_calls(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
            &tools,
        );
        assert!(content.is_none());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments.render(), "{\"city\":\"Paris\"}");

        // Qwen иногда не закрывает тег: сбалансированный JSON уже достаточен.
        let (content, calls) = parse_model_tool_calls(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Рим\"}}",
            &tools,
        );
        assert!(content.is_none());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments.render(), "{\"city\":\"Рим\"}");

        // Два блока подряд и текст вокруг.
        let (content, calls) = parse_model_tool_calls(
            "Сейчас узнаю.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Осло\"}}</tool_call>\n\
             <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Берген\"}}</tool_call>",
            &tools,
        );
        assert_eq!(content.as_deref(), Some("Сейчас узнаю."));
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn tool_call_parser_keeps_unknown_and_bad_calls_as_text() {
        let tools = vec![weather_tool()];
        let (content, calls) = parse_model_tool_calls(
            "x <tool_call>{\"name\":\"rm_rf\",\"arguments\":{}}</tool_call> y",
            &tools,
        );
        assert!(calls.is_empty());
        let c = content.expect("текст");
        assert!(c.contains("rm_rf"), "{c}");
        assert!(c.contains('x') && c.contains('y'), "{c}");

        let (content, calls) = parse_model_tool_calls(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":[1,2]}</tool_call>",
            &tools,
        );
        assert!(calls.is_empty());
        assert!(content.expect("текст").contains("get_weather"));

        // arguments строкой (как в OpenAI wire) тоже принимаются.
        let (_, calls) = parse_model_tool_calls(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Осло\\\"}\"}</tool_call>",
            &tools,
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("city").and_then(Json::as_str),
            Some("Осло")
        );

        // Незакрытый JSON не считается вызовом.
        let (content, calls) =
            parse_model_tool_calls("<tool_call>{\"name\":\"get_weather\"", &tools);
        assert!(calls.is_empty());
        assert!(content.expect("текст").contains("<tool_call>"));
    }

    #[test]
    fn assistant_message_and_tool_delta_shapes() {
        let calls = vec![WireToolCall {
            id: "call-1".to_string(),
            name: "get_weather".to_string(),
            arguments: parse_json(r#"{"city":"Париж"}"#).expect("args"),
        }];
        let msg = assistant_message_json(None, &calls);
        assert!(msg.contains("\"content\":null"), "{msg}");
        assert!(
            msg.contains("\"tool_calls\":[{\"id\":\"call-1\",\"type\":\"function\","),
            "{msg}"
        );
        assert!(
            msg.contains("\"arguments\":\"{\\\"city\\\":\\\"Париж\\\"}\""),
            "{msg}"
        );
        let plain = assistant_message_json(Some("4"), &[]);
        assert_eq!(plain, "{\"role\":\"assistant\",\"content\":\"4\"}");
        let delta = tool_calls_delta_json(&calls);
        assert!(delta.contains("\"index\":0"), "{delta}");
        assert!(delta.contains("\"id\":\"call-1\""), "{delta}");
    }

    #[test]
    fn completion_request_accepts_prompt_and_suffix() {
        let body = r#"{"model":"toy-v0","prompt":"def add(a, b):\n    ",
            "suffix":"\n    return c","max_tokens":16,"temperature":0,
            "stream":true,"stream_options":{"include_usage":true}}"#;
        let p = parse_completion_request(body.as_bytes(), 64).expect("valid");
        assert_eq!(p.model.as_deref(), Some("toy-v0"));
        assert_eq!(p.prompt, "def add(a, b):\n    ");
        assert_eq!(p.suffix.as_deref(), Some("\n    return c"));
        assert_eq!(p.gen.max_tokens, Some(16));
        assert!(p.stream && p.include_usage);

        // `text` — no-op; JSON-режим в completions отклоняется явно.
        let text = parse_completion_request(
            br#"{"prompt":"x","response_format":{"type":"text"}}"#,
            64,
        )
        .expect("text no-op");
        assert!(!text.gen.json);

        for (needle, body) in [
            ("prompt", r#"{"prompt":["a","b"]}"#),
            ("prompt", r#"{"prompt":""}"#),
            ("prompt", r#"{"prompt":123}"#),
            ("suffix", r#"{"prompt":"x","suffix":5}"#),
            ("tools", r#"{"prompt":"x","tools":[{"type":"function"}]}"#),
            (
                "response_format",
                r#"{"prompt":"x","response_format":{"type":"json_object"}}"#,
            ),
            (
                "response_format",
                r#"{"prompt":"x","response_format":{"type":"json_schema"}}"#,
            ),
        ] {
            let err = parse_completion_request(body.as_bytes(), 64).expect_err(body);
            assert!(err.contains(needle), "{needle}: {err}");
        }
    }

    #[test]
    fn measured_quality_and_gate_are_visible() {
        let shared = Shared::new(
            Backend::Toy(ToyChatModel::default()),
            Config {
                model_name: "toy-v0".to_string(),
                token: None,
                max_tokens_cap: 64,
                quality: Some(dinet_llama::quality::QualitySummary {
                    passed: 7,
                    clean: 7,
                    total: dinet_llama::quality::TASK_COUNT,
                    model: "toy-v0".to_string(),
                    sha256: "ab".repeat(32),
                    measured_at: 1,
                }),
                quality_gate: Some(QualityGate { required: 9, passed: 7, total: 9 }),
            },
        );
        let list = json_reply(shared.handle(&req("GET", "/v1/models", "")));
        assert_eq!(list.status, 200);
        assert!(list.body.contains("\"pass\":7"), "{}", list.body);
        assert!(list.body.contains("\"total\":9"), "{}", list.body);
        assert!(
            list.body.contains("\"source\":\"rule-based-smoke-9\""),
            "{}",
            list.body
        );
        assert!(list.body.contains("\"not_benchmark\":true"), "{}", list.body);
        assert!(
            list.body.contains("\"quality_source\":\"rule-based-smoke-9\""),
            "{}",
            list.body
        );
        assert!(
            list.body.contains("\"quality_gate\":{\"required\":9,\"pass\":7,\"total\":9,\"ok\":false}"),
            "{}",
            list.body
        );

        let health = json_reply(shared.handle(&req("GET", "/health", "")));
        assert!(health.body.contains("\"pass\":7"), "{}", health.body);
        assert!(health.body.contains("\"ok\":false"), "{}", health.body);
    }

    #[test]
    fn models_endpoint_is_honest_and_auth_works() {
        let shared = toy();
        let list = json_reply(shared.handle(&req("GET", "/v1/models", "")));
        assert_eq!(list.status, 200);
        assert!(list.body.contains("\"id\":\"toy-v0\""), "{}", list.body);
        assert!(list.body.contains("\"api\":\"v3\""), "{}", list.body);
        assert!(list.body.contains("\"backend\":\"toy\""), "{}", list.body);
        assert!(list.body.contains("\"network\":\"off\""), "{}", list.body);
        assert!(list.body.contains("\"selection\":\"off\""), "{}", list.body);
        assert!(list.body.contains("\"known_servers\":0"), "{}", list.body);
        assert!(list.body.contains("\"rep_gossip\":false"), "{}", list.body);
        assert!(list.body.contains("\"gossip_reporters\":0"), "{}", list.body);
        assert!(list.body.contains("\"gossip_peers\":0"), "{}", list.body);
        assert!(list.body.contains("\"cost\":0"), "{}", list.body);
        assert!(list.body.contains("\"quality\":null"), "{}", list.body);
        assert!(
            list.body.contains("\"quality_source\":\"not-measured\""),
            "{}",
            list.body
        );

        let locked = Shared::new(
            Backend::Toy(ToyChatModel::default()),
            Config {
                model_name: "toy-v0".to_string(),
                token: Some("secret".to_string()),
                max_tokens_cap: 64,
                quality: None,
                quality_gate: None,
            },
        );
        assert_eq!(json_reply(locked.handle(&req("GET", "/v1/models", ""))).status, 401);
        assert_eq!(json_reply(locked.handle(&req("GET", "/health", ""))).status, 200);
        let mut ok = req("GET", "/v1/models", "");
        ok.headers
            .push(("authorization".to_string(), "Bearer secret".to_string()));
        assert_eq!(json_reply(locked.handle(&ok)).status, 200);
        let mut bad = req("GET", "/v1/models", "");
        bad.headers
            .push(("authorization".to_string(), "Bearer wrong".to_string()));
        assert_eq!(json_reply(locked.handle(&bad)).status, 401);
    }

    #[test]
    fn chat_request_supports_n_and_derives_seed_usage() {
        let body = r#"{"messages":[{"role":"user","content":"hi"}],
            "n":3,"seed":7}"#;
        let p = parse_chat_request(body.as_bytes(), 64).expect("n=3");
        assert_eq!(p.n, 3);
        assert_eq!(choice_gen(&p.gen, 0).seed, Some(7));
        assert_eq!(choice_gen(&p.gen, 2).seed, Some(9));

        let default =
            parse_chat_request(br#"{"messages":[{"role":"user","content":"hi"}]}"#, 64)
                .expect("default");
        assert_eq!(default.n, 1);

        let stats = [
            GenStats { prompt_tokens: 10, generated_tokens: 3, ..GenStats::default() },
            GenStats { prompt_tokens: 10, generated_tokens: 4, ..GenStats::default() },
        ];
        let usage = aggregate_usage(&stats);
        assert_eq!(usage.prompt_tokens, 10, "промпт не суммируется");
        assert_eq!(usage.generated_tokens, 7);
    }

    #[test]
    fn chat_endpoint_returns_n_choices_with_summed_usage() {
        let shared = toy();
        let body = r#"{"messages":[{"role":"user","content":"привет"}],
            "n":2,"temperature":0}"#;
        let r = json_reply(shared.handle(&req("POST", "/v1/chat/completions", body)));
        assert_eq!(r.status, 200, "{}", r.body);
        let root = parse_json(&r.body).expect("json");
        let choices = root.get("choices").and_then(Json::as_array).expect("choices");
        assert_eq!(choices.len(), 2, "{}", r.body);
        assert_eq!(choices[0].get("index").and_then(as_u64), Some(0));
        assert_eq!(choices[1].get("index").and_then(as_u64), Some(1));
        assert_eq!(
            choices[0]
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(Json::as_str),
            choices[1]
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(Json::as_str),
            "toy отвечает одинаково, usage обязан быть удвоен"
        );
        let usage = root.get("usage").expect("usage");
        let prompt = usage.get("prompt_tokens").and_then(as_u64).unwrap();
        let completion = usage.get("completion_tokens").and_then(as_u64).unwrap();
        assert!(completion > 0, "{}", r.body);
        assert_eq!(
            usage.get("total_tokens").and_then(as_u64),
            Some(prompt + completion)
        );
    }

    #[test]
    fn completions_endpoint_returns_n_choices() {
        let shared = toy();
        let body = r#"{"prompt":"привет","n":2,"temperature":0}"#;
        let r = json_reply(shared.handle(&req("POST", "/v1/completions", body)));
        assert_eq!(r.status, 200, "{}", r.body);
        let root = parse_json(&r.body).expect("json");
        let choices = root.get("choices").and_then(Json::as_array).expect("choices");
        assert_eq!(choices.len(), 2, "{}", r.body);
        assert_eq!(choices[0].get("index").and_then(as_u64), Some(0));
        assert_eq!(choices[1].get("index").and_then(as_u64), Some(1));
    }

    #[test]
    fn chat_stream_with_n_emits_each_choice_index() {
        let shared = toy();
        let body = r#"{"messages":[{"role":"user","content":"привет"}],
            "n":2,"stream":true,"stream_options":{"include_usage":true}}"#;
        let sse = collect_sse(
            &shared,
            shared.handle(&req("POST", "/v1/chat/completions", body)),
        );
        assert!(sse.contains("\"index\":0"), "{sse}");
        assert!(sse.contains("\"index\":1"), "{sse}");
        assert!(sse.contains("\"finish_reason\":\"stop\""), "{sse}");
        assert!(sse.contains("\"usage\":{"), "{sse}");
        assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
        let usage = sse.rfind("\"usage\":{").unwrap();
        assert!(sse[usage..].contains("\"completion_tokens\":"), "{sse}");
    }

    #[test]
    fn chat_endpoint_returns_openai_shape() {
        let shared = toy();
        let body = r#"{"model":"toy-v0","messages":[{"role":"user","content":"привет"}],"temperature":0,"max_tokens":16}"#;
        let r = json_reply(shared.handle(&req("POST", "/v1/chat/completions", body)));
        assert_eq!(r.status, 200, "{}", r.body);
        assert!(r.body.contains("\"object\":\"chat.completion\""), "{}", r.body);
        assert!(r.body.contains("\"role\":\"assistant\""), "{}", r.body);
        assert!(r.body.contains("\"finish_reason\":\"stop\""), "{}", r.body);
        assert!(r.body.contains("\"usage\":{"), "{}", r.body);

        let missing = json_reply(shared.handle(&req(
            "POST",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        )));
        assert_eq!(missing.status, 200, "model необязателен");

        let wrong = json_reply(shared.handle(&req(
            "POST",
            "/v1/chat/completions",
            r#"{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}"#,
        )));
        assert_eq!(wrong.status, 404);
    }

    #[test]
    fn chat_endpoint_with_tools_keeps_plain_text() {
        let shared = toy();
        let body = r#"{"messages":[{"role":"user","content":"привет"}],
            "tools":[{"type":"function","function":{"name":"get_weather",
                "parameters":{"type":"object"}}}]}"#;
        let r = json_reply(shared.handle(&req("POST", "/v1/chat/completions", body)));
        assert_eq!(r.status, 200, "{}", r.body);
        assert!(!r.body.contains("\"tool_calls\""), "{}", r.body);
        assert!(r.body.contains("\"finish_reason\":\"stop\""), "{}", r.body);
        assert!(r.body.contains("\"content\":\"Из того, что я помню"), "{}", r.body);
    }

    #[test]
    fn chat_stream_with_tools_buffers_plain_text() {
        let shared = toy();
        let body = r#"{"messages":[{"role":"user","content":"привет"}],
            "tools":[{"type":"function","function":{"name":"get_weather",
                "parameters":{"type":"object"}}}],
            "stream":true,"stream_options":{"include_usage":true}}"#;
        let sse = collect_sse(
            &shared,
            shared.handle(&req("POST", "/v1/chat/completions", body)),
        );
        assert!(!sse.contains("\"tool_calls\""), "{sse}");
        assert!(sse.contains("\"content\":\"Из того, что я помню"), "{sse}");
        assert!(sse.contains("\"finish_reason\":\"stop\""), "{sse}");
        assert!(sse.contains("\"usage\":{"), "{sse}");
        assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    }

    #[test]
    fn completions_endpoint_returns_text_completion() {
        let shared = toy();
        let body = r#"{"model":"toy-v0","prompt":"привет","max_tokens":8}"#;
        let r = json_reply(shared.handle(&req("POST", "/v1/completions", body)));
        assert_eq!(r.status, 200, "{}", r.body);
        assert!(r.body.contains("\"object\":\"text_completion\""), "{}", r.body);
        assert!(r.body.contains("\"text\":\"Пока память"), "{}", r.body);
        assert!(r.body.contains("\"finish_reason\":\"stop\""), "{}", r.body);
        assert!(r.body.contains("\"usage\":{"), "{}", r.body);

        let wrong = json_reply(shared.handle(&req(
            "POST",
            "/v1/completions",
            r#"{"model":"gpt-4","prompt":"x"}"#,
        )));
        assert_eq!(wrong.status, 404);

        let suffix = json_reply(shared.handle(&req(
            "POST",
            "/v1/completions",
            r#"{"prompt":"fn f() {","suffix":"}"}"#,
        )));
        assert_eq!(suffix.status, 400, "{}", suffix.body);
        assert!(suffix.body.contains("suffix"), "{}", suffix.body);
    }

    #[test]
    fn embeddings_request_parses_string_array_and_formats() {
        let one = parse_embeddings_request(
            br#"{"model":"toy-v0","input":"fn main() {}"}"#,
        )
        .expect("строка");
        assert_eq!(one.model.as_deref(), Some("toy-v0"));
        assert_eq!(one.inputs, vec!["fn main() {}".to_string()]);
        assert_eq!(one.format, EmbeddingFormat::Float);

        let batch = parse_embeddings_request(
            br#"{"input":["a","b"],"encoding_format":"base64"}"#,
        )
        .expect("массив строк");
        assert_eq!(batch.inputs, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(batch.format, EmbeddingFormat::Base64);

        let nulls = parse_embeddings_request(
            br#"{"input":"x","encoding_format":null,"dimensions":null,"user":null}"#,
        )
        .expect("null-поля как отсутствие");
        assert_eq!(nulls.format, EmbeddingFormat::Float);
    }

    #[test]
    fn embeddings_request_rejects_invalid_and_unsupported() {
        for (needle, body) in [
            ("input", r#"{}"#),
            ("input", r#"{"input":null}"#),
            ("input", r#"{"input":""}"#),
            ("input", r#"{"input":"   "}"#),
            ("input", r#"{"input":[]}"#),
            ("input[0]", r#"{"input":[123]}"#),
            ("input[0]", r#"{"input":[["tok"]]}"#),
            ("input[1]", r#"{"input":["a",null]}"#),
            ("encoding_format", r#"{"input":"x","encoding_format":"hex"}"#),
            ("encoding_format", r#"{"input":"x","encoding_format":5}"#),
            ("dimensions", r#"{"input":"x","dimensions":256}"#),
            ("user", r#"{"input":"x","user":"me"}"#),
            ("model", r#"{"input":"x","model":5}"#),
        ] {
            let err = parse_embeddings_request(body.as_bytes()).expect_err(body);
            assert!(err.contains(needle), "{needle}: {err}");
        }
        assert!(parse_embeddings_request(b"").is_err());
        assert!(parse_embeddings_request(b"[]").is_err());
        assert!(parse_embeddings_request(br#"{"input":"x","model":""}"#).is_err());

        let many = vec!["\"x\""; MAX_EMBED_INPUTS + 1].join(",");
        let body = format!("{{\"input\":[{many}]}}");
        let err = parse_embeddings_request(body.as_bytes()).expect_err("слишком много");
        assert!(err.contains("не больше"), "{err}");

        let long = "x".repeat(MAX_EMBED_CHARS + 1);
        let body = format!("{{\"input\":\"{long}\"}}");
        let err = parse_embeddings_request(body.as_bytes()).expect_err("слишком длинно");
        assert!(err.contains("длиннее"), "{err}");
    }

    #[test]
    fn embeddings_toy_is_explicit_400_and_model_mismatch_404() {
        let shared = toy();
        let ok = json_reply(shared.handle(&req(
            "POST",
            "/v1/embeddings",
            r#"{"input":"fn main() {}"}"#,
        )));
        assert_eq!(ok.status, 400, "{}", ok.body);
        assert!(ok.body.contains("toy-режим"), "{}", ok.body);
        assert!(ok.body.contains("--model"), "{}", ok.body);

        let wrong = json_reply(shared.handle(&req(
            "POST",
            "/v1/embeddings",
            r#"{"model":"gpt-4","input":"x"}"#,
        )));
        assert_eq!(wrong.status, 404, "{}", wrong.body);

        let bad = json_reply(shared.handle(&req(
            "POST",
            "/v1/embeddings",
            r#"{"input":[]}"#,
        )));
        assert_eq!(bad.status, 400, "{}", bad.body);
        assert!(bad.body.contains("input"), "{}", bad.body);
    }

    #[test]
    fn embeddings_response_shape_and_base64_bytes() {
        let shared = toy();
        let embs = vec![
            Embedding { vector: vec![0.6, 0.8], tokens: 4 },
            Embedding { vector: vec![-1.0, 0.0], tokens: 3 },
        ];
        let body = shared.embeddings_json(&embs, EmbeddingFormat::Float);
        let root = parse_json(&body).expect("json");
        assert_eq!(root.get("object").and_then(Json::as_str), Some("list"));
        assert_eq!(root.get("model").and_then(Json::as_str), Some("toy-v0"));
        let data = root.get("data").and_then(Json::as_array).expect("data");
        assert_eq!(data.len(), 2);
        assert_eq!(data[0].get("object").and_then(Json::as_str), Some("embedding"));
        assert_eq!(data[0].get("index").and_then(as_u64), Some(0));
        assert_eq!(data[1].get("index").and_then(as_u64), Some(1));
        let first = data[0].get("embedding").and_then(Json::as_array).expect("vector");
        assert_eq!(first.len(), 2);
        assert!((first[0].as_f64().unwrap() - 0.6).abs() < 1e-6);
        assert!((first[1].as_f64().unwrap() - 0.8).abs() < 1e-6);
        let usage = root.get("usage").expect("usage");
        assert_eq!(usage.get("prompt_tokens").and_then(as_u64), Some(7));
        assert_eq!(usage.get("total_tokens").and_then(as_u64), Some(7));

        let body = shared.embeddings_json(&embs, EmbeddingFormat::Base64);
        let root = parse_json(&body).expect("base64 json");
        let data = root.get("data").and_then(Json::as_array).expect("data");
        let encoded = data[0]
            .get("embedding")
            .and_then(Json::as_str)
            .expect("base64-строка");
        let mut bytes = Vec::new();
        for x in &embs[0].vector {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        assert_eq!(encoded, base64_encode(&bytes));
    }

    #[test]
    fn chat_stream_emits_chunks_finish_and_done() {
        let shared = toy();
        let body = r#"{"model":"toy-v0","messages":[{"role":"user","content":"привет"}],
            "stream":true,"stream_options":{"include_usage":true}}"#;
        let sse = collect_sse(
            &shared,
            shared.handle(&req("POST", "/v1/chat/completions", body)),
        );
        assert!(sse.starts_with("data: {"), "{sse}");
        assert!(sse.contains("\"object\":\"chat.completion.chunk\""), "{sse}");
        assert!(sse.contains("\"role\":\"assistant\""), "{sse}");
        assert!(sse.contains("\"content\":\"Из того, что я помню"), "{sse}");
        assert!(sse.contains("\"finish_reason\":\"stop\""), "{sse}");
        assert!(sse.contains("\"usage\":{"), "{sse}");
        assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
        let role = sse.find("\"role\":\"assistant\"").unwrap();
        let content = sse.find("\"content\":\"Из того, что я помню").unwrap();
        let finish = sse.find("\"finish_reason\":\"stop\"").unwrap();
        let usage = sse.find("\"usage\":{").unwrap();
        let done = sse.find("data: [DONE]").unwrap();
        assert!(
            role < content && content < finish && finish < usage && usage < done,
            "порядок SSE: {sse}"
        );

        let no_usage = r#"{"messages":[{"role":"user","content":"привет"}],"stream":true}"#;
        let plain = collect_sse(
            &shared,
            shared.handle(&req("POST", "/v1/chat/completions", no_usage)),
        );
        assert!(!plain.contains("\"usage\":{"), "{plain}");
        assert!(plain.contains("data: [DONE]"), "{plain}");
    }

    #[test]
    fn completion_stream_emits_text_chunks_and_done() {
        let shared = toy();
        let body = r#"{"prompt":"привет","stream":true,
            "stream_options":{"include_usage":true}}"#;
        let sse = collect_sse(
            &shared,
            shared.handle(&req("POST", "/v1/completions", body)),
        );
        assert!(sse.contains("\"object\":\"text_completion\""), "{sse}");
        assert!(sse.contains("\"text\":\"Пока память"), "{sse}");
        assert!(sse.contains("\"usage\":{"), "{sse}");
        assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    }

    #[test]
    fn health_and_unknown_routes() {
        let shared = toy();
        let health = json_reply(shared.handle(&req("GET", "/health", "")));
        assert_eq!(health.status, 200);
        assert!(health.body.contains("\"api\":\"v3\""), "{}", health.body);
        assert!(health.body.contains("\"network\":\"off\""), "{}", health.body);
        assert!(health.body.contains("\"selection\":\"off\""), "{}", health.body);
        assert!(health.body.contains("\"known_servers\":0"), "{}", health.body);
        assert!(health.body.contains("\"rep_gossip\":false"), "{}", health.body);
        assert!(health.body.contains("\"gossip_reporters\":0"), "{}", health.body);
        let unknown = json_reply(shared.handle(&req("GET", "/v1/nope", "")));
        assert_eq!(unknown.status, 404);
        assert!(unknown.body.contains("неизвестный маршрут"), "{}", unknown.body);
    }

    #[test]
    fn listen_address_must_be_loopback() {
        assert!(validate_listen("127.0.0.1:8787").is_ok());
        assert!(validate_listen("[::1]:8787").is_ok());
        let err = validate_listen("0.0.0.0:8787").expect_err("не loopback");
        assert!(err.contains("только loopback"), "{err}");
        assert!(validate_listen("не-адрес").is_err());
    }

    #[test]
    fn swarm_ask_roundtrips_chat_and_completion() {
        let chat = SwarmAsk::Chat {
            messages: vec![
                ("system".to_string(), "ты помощник".to_string()),
                ("user".to_string(), "привет".to_string()),
            ],
            gen: GenOptions {
                max_tokens: Some(32),
                temp: Some(0.2),
                top_p: Some(0.9),
                seed: Some(7),
                stop: vec!["\nВопрос:".to_string()],
                json: true,
            },
        };
        let body = chat.to_json();
        assert_eq!(SwarmAsk::parse(body.as_bytes(), 64).unwrap(), chat);

        let completion = SwarmAsk::Completion {
            prompt: "fn main() {".to_string(),
            suffix: Some("}".to_string()),
            gen: GenOptions::default(),
        };
        let body = completion.to_json();
        assert_eq!(SwarmAsk::parse(body.as_bytes(), 64).unwrap(), completion);

        // Без suffix поле не появляется: тело не несёт лишнего.
        let plain = SwarmAsk::Completion {
            prompt: "привет".to_string(),
            suffix: None,
            gen: GenOptions::default(),
        };
        assert!(!plain.to_json().contains("suffix"));
    }

    #[test]
    fn swarm_ask_rejects_bad_bodies_and_limits() {
        assert!(SwarmAsk::parse(b"not json", 64).is_err());
        assert!(SwarmAsk::parse(br#"{"kind":"embedding"}"#, 64).is_err());
        assert!(SwarmAsk::parse(
            r#"{"kind":"chat","messages":[["assistant","без user"]]}"#.as_bytes(),
            64
        )
        .is_err());
        assert!(SwarmAsk::parse(
            br#"{"kind":"chat","messages":[["user","x"]],"max_tokens":65}"#,
            64
        )
        .is_err());
        // Роль вне протокола не прощается.
        assert!(SwarmAsk::parse(
            br#"{"kind":"chat","messages":[["system","x"],["user","y"],["hacker","z"]]}"#,
            64
        )
        .is_err());
    }

    #[test]
    fn swarm_reply_roundtrips_with_honest_stats() {
        let reply = SwarmReply {
            text: "привет".to_string(),
            backend: "llama.cpp".to_string(),
            model: "qwen".to_string(),
            stats: GenStats {
                prompt_tokens: 5,
                generated_tokens: 2,
                stopped_by_limit: true,
                ..GenStats::default()
            },
        };
        let parsed = SwarmReply::parse(reply.to_json().as_bytes()).expect("roundtrip");
        assert_eq!(parsed, reply);
        let err = format!("{{\"error\":{}}}", json_str("нет FIM"));
        assert_eq!(swarm_error_message(err.as_bytes()), "нет FIM");
    }

    #[test]
    fn swarm_provenance_is_explicit_and_silent_when_off() {
        assert!(SwarmAttempt::Off.net_json().is_none());

        let used = SwarmAttempt::Used(SwarmOutcome {
            text: "ok".to_string(),
            stats: GenStats::default(),
            peer: "0011223344556677".to_string(),
            model: "remote".to_string(),
            backend: "llama.cpp".to_string(),
            selected_by: "reputation".to_string(),
        });
        let net = used.net_json().expect("swarm provenance");
        assert!(net.contains("\"network\":\"swarm\""), "{net}");
        assert!(net.contains("\"peer\":\"0011223344556677\""), "{net}");
        assert!(net.contains("\"selected_by\":\"reputation\""), "{net}");

        let fallback = SwarmAttempt::Fallback("timeout".to_string());
        let net = fallback.net_json().expect("fallback provenance");
        assert!(net.contains("\"network\":\"local-fallback\""), "{net}");
        assert!(net.contains("\"reason\":\"timeout\""), "{net}");
    }
}
