//! OpenAI-совместимый loopback API для локальной модели DI-NET (M5 v1).
//!
//! Маршруты: `GET /v1/models`, `POST /v1/chat/completions` (обычный и
//! SSE-стриминг), `POST /v1/completions` (сырой промпт, FIM через
//! `suffix`, стриминг), `GET /health`. Сервер слушает только loopback,
//! аккаунтов/биллинга/телеметрии нет; тело запроса и ответа не логируется.
//!
//! Это не полная реализация OpenAI API: tools/сеть — v2, embeddings — v3.
//! Неподдержанное (`tools`, `n>1`, `suffix` без FIM-токенов) отклоняется
//! явно, а не игнорируется.

use dinet_chat::{ChatModel, ToyChatModel};
use dinet_llama::{GenOptions, GenStats, LlamaChatModel};
use std::io::{Read, Write};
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
}

/// Общее состояние: модель под мьютексом, конфиг, счётчик id.
pub struct Shared {
    backend: Mutex<Backend>,
    cfg: Config,
    created: u64,
    counter: AtomicU64,
}

/// Ответ на запрос: готовый JSON либо план SSE-потока.
pub enum Reply {
    Json(Response),
    Sse(SseReply),
}

/// Что именно стримить. Форма запроса уже проверена, поэтому ошибки
/// (400/404) уходят обычным JSON до открытия SSE-потока.
pub enum SseReply {
    Chat(ChatRequest),
    Completion(CompletionRequest),
}

impl Shared {
    pub fn new(backend: Backend, cfg: Config) -> Arc<Self> {
        Arc::new(Shared {
            backend: Mutex::new(backend),
            cfg,
            created: now_unix(),
            counter: AtomicU64::new(0),
        })
    }

    fn lock_backend(&self) -> MutexGuard<'_, Backend> {
        // Отравленный мьютекс не должен ронять сервер: модель можно
        // продолжить использовать, а паника уже залогирована.
        self.backend.lock().unwrap_or_else(|e| e.into_inner())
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
                "{{\"status\":\"ok\",\"service\":\"dinet-openai\",\"api\":\"v1\",\
                 \"model\":{},\"network\":\"off\"}}",
                json_str(&self.cfg.model_name)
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
             \"dinet\":{{\"backend\":{},\"prompt_mode\":{},\"network\":\"off\"}}}}",
            json_str(&self.cfg.model_name),
            self.created,
            json_str(backend),
            json_str(prompt_mode)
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
        if parsed.stream {
            return Reply::Sse(SseReply::Chat(parsed));
        }
        let (text, stats) = {
            let mut backend = self.lock_backend();
            match backend.complete(&parsed.messages, &parsed.gen) {
                Ok(v) => v,
                Err(e) => {
                    return Reply::Json(Response::error(500, &e, "server_error", None));
                }
            }
        };
        let finish = if stats.stopped_by_limit { "length" } else { "stop" };
        let created = now_unix();
        let id = self.next_id("chatcmpl");
        let prompt = stats.prompt_tokens;
        let completion = stats.generated_tokens;
        Reply::Json(Response::ok(format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\
             \"model\":{},\"choices\":[{{\"index\":0,\"message\":\
             {{\"role\":\"assistant\",\"content\":{}}},\
             \"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\
             \"completion_tokens\":{},\"total_tokens\":{}}}}}",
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
        if parsed.suffix.is_some() && !self.lock_backend().fim_supported() {
            return Reply::Json(Response::error(
                400,
                "suffix не поддержан этой моделью: нет FIM-токенов \
                 (<|fim_prefix|>/<|fim_suffix|>/<|fim_middle|>)",
                "invalid_request_error",
                Some("unsupported_parameter"),
            ));
        }
        if parsed.stream {
            return Reply::Sse(SseReply::Completion(parsed));
        }
        let (text, stats) = {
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
        };
        let finish = if stats.stopped_by_limit { "length" } else { "stop" };
        let created = now_unix();
        let id = self.next_id("cmpl");
        let prompt = stats.prompt_tokens;
        let completion = stats.generated_tokens;
        Reply::Json(Response::ok(format!(
            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\
             \"model\":{},\"choices\":[{{\"text\":{},\"index\":0,\
             \"logprobs\":null,\"finish_reason\":{}}}],\"usage\":\
             {{\"prompt_tokens\":{},\"completion_tokens\":{},\
             \"total_tokens\":{}}}}}",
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

    /// Записать SSE-поток в сокет (или в Vec<u8> в тестах). Заголовки
    /// пишет вызывающий: к этому моменту ошибки формы уже отсеяны.
    pub fn stream(&self, plan: SseReply, out: &mut dyn Write) -> std::io::Result<()> {
        match plan {
            SseReply::Chat(parsed) => self.stream_chat(parsed, out),
            SseReply::Completion(parsed) => self.stream_completion(parsed, out),
        }
    }

    fn stream_chat(
        &self,
        parsed: ChatRequest,
        out: &mut dyn Write,
    ) -> std::io::Result<()> {
        let created = now_unix();
        let id = self.next_id("chatcmpl");
        let model = json_str(&self.cfg.model_name);
        let chunk = |delta: &str, finish: &str| {
            format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\
                 \"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\
                 \"finish_reason\":{}}}]}}",
                json_str(&id),
                created,
                model,
                delta,
                finish
            )
        };
        sse_data(out, &chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null"))?;
        let mut write_err: Option<std::io::Error> = None;
        let mut emit = |piece: &str| {
            if write_err.is_some() {
                return;
            }
            let delta = format!("{{\"content\":{}}}", json_str(piece));
            if let Err(e) = sse_data(out, &chunk(&delta, "null")) {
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
                sse_data(out, &chunk("{}", &json_str(finish)))?;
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

    fn stream_completion(
        &self,
        parsed: CompletionRequest,
        out: &mut dyn Write,
    ) -> std::io::Result<()> {
        let created = now_unix();
        let id = self.next_id("cmpl");
        let model = json_str(&self.cfg.model_name);
        let chunk = |text: &str, finish: &str| {
            format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\
                 \"model\":{},\"choices\":[{{\"text\":{},\"index\":0,\
                 \"logprobs\":null,\"finish_reason\":{}}}]}}",
                json_str(&id),
                created,
                model,
                json_str(text),
                finish
            )
        };
        let mut write_err: Option<std::io::Error> = None;
        let mut emit = |piece: &str| {
            if write_err.is_some() {
                return;
            }
            if let Err(e) = sse_data(out, &chunk(piece, "null")) {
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
                sse_data(out, &chunk("", &json_str(finish)))?;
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

// ---------------------------------------------------------------------------
// Разбор OpenAI chat-запроса
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct ChatRequest {
    model: Option<String>,
    messages: Vec<(String, String)>,
    gen: GenOptions,
    stream: bool,
    include_usage: bool,
}

#[derive(Debug)]
pub struct CompletionRequest {
    model: Option<String>,
    prompt: String,
    suffix: Option<String>,
    gen: GenOptions,
    stream: bool,
    include_usage: bool,
}

/// Поля, общие для `/v1/chat/completions` и `/v1/completions`.
struct CommonRequest {
    model: Option<String>,
    gen: GenOptions,
    stream: bool,
    include_usage: bool,
}

fn parse_common(root: &Json, max_tokens_cap: usize) -> Result<CommonRequest, String> {
    if let Some(tools) = root.get("tools") {
        if tools.as_array().is_none_or(|a| !a.is_empty()) {
            return Err("tools не поддержаны в v1 (агентский слой — v2)".to_string());
        }
    }
    if let Some(functions) = root.get("functions") {
        if functions.as_array().is_none_or(|a| !a.is_empty()) {
            return Err("functions не поддержаны в v1 (агентский слой — v2)".to_string());
        }
    }
    if let Some(n) = root.get("n").and_then(as_u64) {
        if n != 1 {
            return Err(format!("n={n} не поддержано в v1: только один вариант"));
        }
    }
    if let Some(rf) = root.get("response_format") {
        let kind = rf.get("type").and_then(Json::as_str).unwrap_or("text");
        if kind != "text" {
            return Err(format!(
                "response_format={kind:?} не поддержан в v1; доступен text"
            ));
        }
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

    Ok(CommonRequest {
        model,
        gen: GenOptions { max_tokens, temp, top_p, seed, stop },
        stream,
        include_usage,
    })
}

fn parse_chat_request(body: &[u8], max_tokens_cap: usize) -> Result<ChatRequest, String> {
    let text = std::str::from_utf8(body).map_err(|e| format!("тело не UTF-8: {e}"))?;
    let root = parse_json(text)?;
    if !matches!(root, Json::Object(_)) {
        return Err("тело должно быть JSON-объектом".to_string());
    }
    let common = parse_common(&root, max_tokens_cap)?;
    let messages_json = root
        .get("messages")
        .and_then(Json::as_array)
        .ok_or_else(|| "messages: нужен непустой массив".to_string())?;
    if messages_json.is_empty() {
        return Err("messages: нужен непустой массив".to_string());
    }
    let mut messages = Vec::with_capacity(messages_json.len());
    for (i, m) in messages_json.iter().enumerate() {
        let role = m
            .get("role")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("messages[{i}].role: нужна строка"))?;
        if !matches!(role, "system" | "user" | "assistant") {
            return Err(format!(
                "messages[{i}].role={role:?} не поддержана в v1 (system/user/assistant)"
            ));
        }
        let content = m
            .get("content")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("messages[{i}].content: нужна строка"))?;
        messages.push((role.to_string(), content.to_string()));
    }
    if !messages.iter().any(|(role, _)| role == "user") {
        return Err("messages: нужен хотя бы один user-ход".to_string());
    }

    Ok(ChatRequest {
        model: common.model,
        messages,
        gen: common.gen,
        stream: common.stream,
        include_usage: common.include_usage,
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
        stream: common.stream,
        include_usage: common.include_usage,
    })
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
            ("tools", r#"{"tools":[{"type":"function"}],"messages":[{"role":"user","content":"hi"}]}"#),
            ("n", r#"{"n":2,"messages":[{"role":"user","content":"hi"}]}"#),
            ("response_format", r#"{"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"hi"}]}"#),
            ("max_tokens", r#"{"max_tokens":999,"messages":[{"role":"user","content":"hi"}]}"#),
            ("temperature", r#"{"temperature":3,"messages":[{"role":"user","content":"hi"}]}"#),
            ("top_p", r#"{"top_p":2,"messages":[{"role":"user","content":"hi"}]}"#),
            ("role", r#"{"messages":[{"role":"tool","content":"hi"}]}"#),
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

        for (needle, body) in [
            ("prompt", r#"{"prompt":["a","b"]}"#),
            ("prompt", r#"{"prompt":""}"#),
            ("prompt", r#"{"prompt":123}"#),
            ("suffix", r#"{"prompt":"x","suffix":5}"#),
            ("tools", r#"{"prompt":"x","tools":[{"type":"function"}]}"#),
        ] {
            let err = parse_completion_request(body.as_bytes(), 64).expect_err(body);
            assert!(err.contains(needle), "{needle}: {err}");
        }
    }

    #[test]
    fn models_endpoint_is_honest_and_auth_works() {
        let shared = toy();
        let list = json_reply(shared.handle(&req("GET", "/v1/models", "")));
        assert_eq!(list.status, 200);
        assert!(list.body.contains("\"id\":\"toy-v0\""), "{}", list.body);
        assert!(list.body.contains("\"backend\":\"toy\""), "{}", list.body);
        assert!(list.body.contains("\"network\":\"off\""), "{}", list.body);

        let locked = Shared::new(
            Backend::Toy(ToyChatModel::default()),
            Config {
                model_name: "toy-v0".to_string(),
                token: Some("secret".to_string()),
                max_tokens_cap: 64,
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
        assert!(health.body.contains("\"api\":\"v1\""), "{}", health.body);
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
}
