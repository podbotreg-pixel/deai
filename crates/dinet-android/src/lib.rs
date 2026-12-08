//! Телефонное ядро DI-NET (M3, шаг 1): тот же Rust-стек, что в webchat,
//! без переделок — чат-сессия + ЛОКАЛЬНЫЕ эры роя поверх KV-файлов.
//!
//! Публичный API — простые методы [`PhoneCore`]; их зовёт рукописный
//! JNI-мост (`jni.rs`), а мост — Kotlin `Core.kt` из Compose-UI:
//! `open(dir)` → `turn(prompt)` / `teach(prompt, answer)` / `stats()`.
//!
//! ## Что живёт на телефоне (шаг 1)
//! - `ChatSession` (KV-файл `<dir>`): ходы, память, учительские пары —
//!   переживают убийство процесса (append-only KV, tmp+rename).
//! - Рой-KV-файл `<dir>.рой`: последний чек-пойнт (адаптер + счётчики).
//! - Каждые `every` валидных учительских пар — локальная эра: один узел
//!   проходит `run_era_partition` (публикация → кворум → REVEAL →
//!   чек-пойнт), и чек-пойнт немедленно становится репликой чата —
//!   код эпох ровно тот же, что у spoolswarm/clientswarm/webchat.
//! - Сетевой вклад (WorkManager-фоны, Wi-Fi/батарея/термал) — шаги 2–3 M3.
//!
//! ## Форматы KV-ключей (совместимы с webchat)
//! - `рой:adapter` — LoRA-адаптер как `f32`-массив little-endian;
//! - `рой:proxy` — личная прокси телефона (EFFEKT, f32 LE, переживает
//!   рестарты; копится эрами сетевого вклада);
//! - `рой:cps`, `рой:eras` — счётчики `u32` little-endian.

mod jni;
mod net;

use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use dinet_chat::{ChatSession, ToyChatModel};
use dinet_client::{pair_to_sample, pairs_to_batch};
#[cfg(feature = "llama")]
use dinet_llama::{LlamaChatModel, LlamaOptions};
use dinet_fl::toy_llm::{LoRAAdapter, ToyModel};
use dinet_memory::kv::KvStore;
use dinet_node::swarm::{run_era_partition, Node, NodeId, SimConfig};
use dinet_node::transport::MeshTransport;

/// id телефонного узла больше не константа: это ПОЛНЫЙ ed25519-pubkey из
/// случайного личного seed, как в webchat. Иначе все телефоны подписывали
/// бы одним известным ключом `[7;32]`.
///
/// Сид ToyWorld роя: 7 — как во всём DI-NET (webchat/спулы/клиенты).
const WORLD_SEED: u64 = 7;
/// Порог локальной эры: каждые N валидных учительских пар.
const EVERY: u32 = 4;
/// KV-ключ: сколько валидных пар было на момент ПОСЛЕДНЕЙ эры (фоновый
/// воркер гонит эру только по новому материалу — семантика bg_trainer
/// webchat: «при новом материале прокручивается та же era_tick»).
const P_LAST_PAIRS: &str = "рой:last_pairs";
/// KV-ключ: адреса роя через запятую (`ip:порт` — их dial'ит сетевой
/// вклад; пишет deep-link dinet://cmd/peer?addr=…).
const P_PEERS: &str = "рой:peers";
/// KV-ключ: личная прокси телефона (EFFEKT-адаптер, f32 LE) — копится
/// эрами, переживает рестарты; в чек-пойнт роя НЕ входит (вклад —
/// carrier-логиты, DSL).
const P_PROXY: &str = "рой:proxy";
/// KV-ключ: последний состав роя (32-байтные NodeId подряд, отсортирован)
/// — пишет probe/сетевой вклад после волны; читает `swarm_stats`
/// (экран «Рой»).
const P_LAST_ROSTER: &str = "рой:last_roster";
/// KV-ключ: время последнего контакта с роем (unix-сек, u64 LE) —
/// «видели N мин назад» на экране «Рой».
const P_LAST_SEEN: &str = "рой:last_seen";
/// KV-ключ: локальное состояние узла (`dinet-node-state v1`: репутация
/// пиров + DP-счётчик). Переживает рестарт, на провод не уходит.
const P_NODE_STATE: &str = "рой:node_state";
/// KV-ключ: ЯВНОЕ согласие пользователя на СЕТЕВОЙ вклад (`b"1"`/`b"0"`).
/// По умолчанию выключено: телефон не выходит в сеть роя, пока человек не
/// включил переключатель на экране «Сеть». Локальные эры и чат от флага
/// не зависят — они работают всегда.
const P_CONSENT_NET: &str = "рой:consent_net";
/// KV-ключ: сколько записей в клиентском реестре сетевого вклада
/// (`<base>.net-reg`) после последней сессии. Метрика для экрана «Рой»;
/// сам реестр — append-only файл с нотарными печатями.
const P_NET_REG: &str = "рой:net_reg";
/// KV-ключ: путь к локальному GGUF (`llm:path`). Пишется ТОЛЬКО при
/// успешной загрузке; при старте ядро пробует загрузить его снова, чтобы
/// модель переживала force-stop. Путь не уходит на провод.
const P_LLM_PATH: &str = "llm:path";
/// Контекст/лимит генерации телефона: 512 токенов достаточно для RAG-хода
/// и не раздувает KV-кэш; 64 новых токена — короткий ответ без «простыни».
#[cfg(feature = "llama")]
const LLM_CTX: u32 = 512;
#[cfg(feature = "llama")]
const LLM_MAX_TOKENS: usize = 64;

/// f32-массив → little-endian байты (формат KV `рой:adapter`/`рой:proxy`).
fn kv_f32(v: &[f32]) -> Vec<u8> {
    v.iter().fold(Vec::new(), |mut b, x| {
        b.extend_from_slice(&x.to_le_bytes());
        b
    })
}

/// little-endian байты → f32-массив (None — длина не кратна 4).
fn kv_f32_back(b: &[u8]) -> Option<Vec<f32>> {
    if !b.len().is_multiple_of(4) {
        return None;
    }
    Some(
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    )
}

/// Загруженная на телефон GGUF-модель и её счётчики. Держится в ядре до
/// явной выгрузки/смены файла; веса читаются mmap и не уходят в сеть.
#[cfg(feature = "llama")]
pub struct LlmState {
    pub model: LlamaChatModel,
    pub path: PathBuf,
    pub file_bytes: u64,
    pub load_ms: f64,
    pub turns: u64,
}

pub struct PhoneCore {
    pub session: ChatSession,
    pub node: Node,
    /// личный seed узла (Ed25519): персист в рой-KV, мост использует его же
    pub node_seed: [u8; 32],
    /// проведено эр (всего, с учётом прошлых запусков)
    pub eras: u32,
    /// принято чек-пойнтов REVEAL (применённых к реплике чата)
    pub cps: u32,
    /// порог эры по парам
    pub every: u32,
    /// валидных пар на момент последней эры (переживает рестарт)
    pub last_pairs: u32,
    /// путь KV-файла сессии (от него — сиблинги: рой-KV, реестр сети)
    pub base: PathBuf,
    /// Реплика чата: последний чек-пойнт роя; до первой эры адаптер
    /// нулевой/начальный — микроязык отвечает argmax'ом базы, обычная
    /// речь — шаблонным режимом RAG (как в webchat).
    pub model: ToyChatModel,
    /// Настоящая GGUF-модель (фича `llama`): пока загружена, ход чата
    /// отвечает она, а toy-реплика остаётся для микроязыка/эр.
    #[cfg(feature = "llama")]
    pub llm: Option<LlmState>,
    /// Последняя ошибка/пометка GGUF для UI (пусто — всё штатно).
    pub llm_note: String,
    /// Длительность последнего хода чата (мс) — честная метрика для UI.
    pub last_turn_ms: f64,
    /// Кто отвечал на последний ход: `llama.cpp(GGUF)` или `toy-v0`.
    pub last_turn_model: &'static str,
    kv: KvStore,
}

impl PhoneCore {
    /// Открыть/создать ядро. `base` — путь KV-файла сессии (каталог
    /// создаётся); рой-KV — сиблинг `<base>.рой`. Чек-пойнт роя
    /// восстанавливается: адаптер + счётчики переживают рестарт.
    /// Загруженный ранее GGUF поднимается автоматически (foreground/UI).
    pub fn open(base: &Path) -> io::Result<PhoneCore> {
        Self::open_with(base, true)
    }

    /// Ядро БЕЗ автозагрузки GGUF: фоновые WorkManager-воркеры (эра/сеть/
    /// probe) не должны занимать сотни МиБ и секунды на модель, которая им
    /// не нужна. Чат-UI открывает обычным `open`.
    pub fn open_lite(base: &Path) -> io::Result<PhoneCore> {
        Self::open_with(base, false)
    }

    fn open_with(base: &Path, load_llm: bool) -> io::Result<PhoneCore> {
        let session = ChatSession::open(base)?;
        let roi = base.with_extension("рой");
        let mut kv = KvStore::open(&roi)?;
        let kver = |k: &str| -> u32 {
            kv.get(k)
                .map(|b| {
                    let mut a = [0u8; 4];
                    let n = b.len().min(4);
                    a[..n].copy_from_slice(&b[..n]);
                    u32::from_le_bytes(a)
                })
                .unwrap_or(0)
                .min(u32::MAX - 1)
        };
        let eras = kver("рой:eras");
        let cps = kver("рой:cps");
        let last_pairs = kver(P_LAST_PAIRS);
        // ЛИЧНЫЙ КЛЮЧ УЗЛА: генерируется при первом старте из энтропии ОС
        // и живёт в рой-KV (файл 0600). Не `[id;32]`: такой ключ знают все.
        let node_seed: [u8; 32] = match kv.get("node:seed") {
            Some(b) if b.len() == 32 => {
                let mut s = [0u8; 32];
                s.copy_from_slice(&b);
                s
            }
            _ => {
                let s = dinet_crypto::random_seed()
                    .map_err(|e| io::Error::other(format!("энтропия узла: {e}")))?;
                kv.put("node:seed", &s)?;
                s
            }
        };
        // Ключ, адрес (pubkey) и X25519-секрет — из ОДНОГО личного seed.
        let mut node = Node::with_seed(node_seed, WORLD_SEED, false);
        if let Some(ab) = kv.get("рой:adapter") {
            if let Some(vals) = kv_f32_back(&ab) {
                if vals.len() == LoRAAdapter::num_params() {
                    node.adapter = LoRAAdapter::from_vec(&vals);
                }
            }
        }
        // EFFEKT-прокси телефона: персист между процессами (копится эрами)
        if let Some(pb) = kv.get(P_PROXY) {
            if let Some(vals) = kv_f32_back(&pb) {
                if vals.len() == LoRAAdapter::num_params() {
                    node.proxy = LoRAAdapter::from_vec(&vals);
                }
            }
        }
        // Локальное состояние узла: репутация пиров и израсходованный ε.
        // Без него рестарт обнулял бы Sybil-цену и DP-бюджет.
        if let Some(st) = kv.get(P_NODE_STATE) {
            let _ = node.load_state_text(&String::from_utf8_lossy(&st));
        }
        let model = ToyChatModel::trained(ToyModel {
            base: node.base.clone(),
            adapter: node.adapter.clone(),
        });
        let mut core = PhoneCore {
            session,
            node,
            node_seed,
            eras,
            cps,
            every: EVERY,
            last_pairs,
            base: base.to_path_buf(),
            model,
            #[cfg(feature = "llama")]
            llm: None,
            llm_note: String::new(),
            last_turn_ms: 0.0,
            last_turn_model: "toy-v0",
            kv,
        };
        if load_llm {
            core.restore_llm();
        }
        Ok(core)
    }

    /// Поднять GGUF, сохранённый прошлой сессией. Ошибка загрузки НЕ
    /// закрывает ядро: чат остаётся на toy-реплике, а причина видна в
    /// `model_status()`/UI. Модель может не влезть в память устройства —
    /// это штатная деградация, не паника.
    fn restore_llm(&mut self) {
        #[cfg(feature = "llama")]
        {
            let Some(raw) = self.kv.get(P_LLM_PATH) else {
                return;
            };
            let path = String::from_utf8_lossy(&raw).into_owned();
            if path.trim().is_empty() {
                return;
            }
            if !Path::new(&path).is_file() {
                self.llm_note = format!(
                    "GGUF из прошлого запуска не найден: {path}; работает toy-реплика"
                );
                return;
            }
            if let Err(e) = self.load_model(&path) {
                self.llm_note = format!("GGUF не загрузился автоматически: {e}");
            }
        }
    }

    /// Ход чата: RAG из памяти + ответ. Если загружен GGUF — отвечает
    /// llama.cpp, иначе toy-реплика роя (микроязык/шаблон RAG). Ход
    /// persist'ится одинаково: память, история и пара обучения не зависят
    /// от того, какая модель сгенерировала ответ.
    pub fn turn(&mut self, prompt: &str) -> io::Result<String> {
        let ts = now_ts();
        let t = Instant::now();
        #[cfg(feature = "llama")]
        let result = if let Some(llm) = self.llm.as_mut() {
            let r = self.session.turn(&mut llm.model, prompt, ts);
            if r.is_ok() {
                llm.turns += 1;
            }
            r
        } else {
            self.session.turn(&mut self.model, prompt, ts)
        };
        #[cfg(not(feature = "llama"))]
        let result = self.session.turn(&mut self.model, prompt, ts);
        let (answer, _sources) = result?;
        self.last_turn_ms = t.elapsed().as_secs_f64() * 1000.0;
        #[cfg(feature = "llama")]
        {
            self.last_turn_model = if self.llm.is_some() {
                "llama.cpp(GGUF)"
            } else {
                "toy-v0"
            };
        }
        #[cfg(not(feature = "llama"))]
        {
            self.last_turn_model = "toy-v0";
        }
        Ok(answer)
    }

    /// Загрузить локальный GGUF в телефонное ядро. Файл уже должен лежать
    /// на устройстве (SAF-копию делает Kotlin); путь сохраняется в KV и
    /// переживает force-stop. Старая рабочая модель не выгружается, пока
    /// новая не загрузилась успешно.
    #[cfg(feature = "llama")]
    pub fn load_model(&mut self, path: &str) -> Result<String, String> {
        let p = PathBuf::from(path.trim());
        if p.as_os_str().is_empty() {
            return Err("пустой путь GGUF".into());
        }
        let meta = std::fs::metadata(&p)
            .map_err(|e| format!("GGUF {}: {e}", p.display()))?;
        if !meta.is_file() {
            return Err(format!("не файл: {}", p.display()));
        }
        if meta.len() == 0 {
            return Err(format!("пустой файл: {}", p.display()));
        }
        let opts = LlamaOptions {
            ctx_len: LLM_CTX,
            max_tokens: LLM_MAX_TOKENS,
            temp: 0.7,
            lora: None,
            threads: 2,
        };
        let t = Instant::now();
        let model = LlamaChatModel::load(&p, opts).map_err(|e| {
            let msg = format!("llama.cpp: {e}");
            self.llm_note = msg.clone();
            msg
        })?;
        let load_ms = t.elapsed().as_secs_f64() * 1000.0;
        let file_bytes = meta.len();
        let mut warn = String::new();
        if let Err(e) = self.kv.put(P_LLM_PATH, p.to_string_lossy().as_bytes()) {
            warn = format!("; путь не сохранён: {e}");
        }
        self.llm = Some(LlmState {
            model,
            path: p,
            file_bytes,
            load_ms,
            turns: 0,
        });
        self.llm_note.clear();
        let name = self
            .llm
            .as_ref()
            .and_then(|l| l.path.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf");
        Ok(format!(
            "GGUF загружен: {name} · {:.1} МиБ · {load_ms:.0} мс{warn}",
            file_bytes as f64 / (1024.0 * 1024.0)
        ))
    }

    /// Сборка без фичи `llama` (host-тесты, slim-клиент): честная ошибка
    /// вместо тихой подмены модели.
    #[cfg(not(feature = "llama"))]
    pub fn load_model(&mut self, _path: &str) -> Result<String, String> {
        Err("эта сборка без llama.cpp (feature llama не включена)".into())
    }

    /// Выгрузить GGUF и забыть сохранённый путь: следующий старт снова
    /// работает на toy-реплике. Память/чат/рой не затрагиваются.
    pub fn unload_model(&mut self) -> Result<String, String> {
        let had = {
            #[cfg(feature = "llama")]
            {
                self.llm.take().is_some()
            }
            #[cfg(not(feature = "llama"))]
            {
                false
            }
        };
        self.llm_note.clear();
        if let Err(e) = self.kv.delete(P_LLM_PATH) {
            self.llm_note = format!("путь GGUF не удалён из KV: {e}");
        }
        Ok(if had {
            "GGUF выгружен; чат снова отвечает toy-репликой роя".into()
        } else {
            "GGUF не был загружен; чат отвечает toy-репликой роя".into()
        })
    }

    /// Состояние GGUF для UI: файл, размер, загрузка, число ходов и
    /// длительность последнего хода. Без модели — честно говорит, что
    /// работает toy-реплика, а не выдаёт шаблон за LLM.
    pub fn model_status(&self) -> String {
        let mut s = String::new();
        #[cfg(feature = "llama")]
        {
            if let Some(llm) = &self.llm {
                let name = llm
                    .path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model.gguf");
                s.push_str(&format!(
                    "GGUF: {name} · {:.1} МиБ · загрузка {:.0} мс · ходов {} · промпт {}",
                    llm.file_bytes as f64 / (1024.0 * 1024.0),
                    llm.load_ms,
                    llm.turns,
                    llm.model.prompt_mode()
                ));
            } else {
                s.push_str("GGUF не загружен: работает toy-реплика роя и RAG.");
            }
        }
        #[cfg(not(feature = "llama"))]
        {
            s.push_str("GGUF недоступен: сборка без feature llama; работает toy-реплика роя и RAG.");
        }
        if !self.llm_note.is_empty() {
            s.push('\n');
            s.push_str(&self.llm_note);
        }
        if self.last_turn_ms > 0.0 {
            s.push_str(&format!(
                "\nпоследний ход ({}, {:.0} мс)",
                self.last_turn_model, self.last_turn_ms
            ));
        }
        s
    }

    /// Учительская пара. Валидируется тем же кодом, что и рой-обучение
    /// (`pair_to_sample`): 4 слова контекста + 1 слово-ответ из LEX.
    /// Каждые `every` пар автоматически идёт локальная эра роя.
    pub fn teach(&mut self, prompt: &str, answer: &str) -> Result<String, String> {
        if pair_to_sample(prompt, answer).is_none() {
            return Err(
                "не пара микроязыка: надо 4 слова контекста + 1 слово ответа \
                 (ай би ви ги ди ей жи зи)"
                    .into(),
            );
        }
        let idx = self
            .session
            .teach(prompt, answer, now_ts())
            .map_err(|e| e.to_string())?;
        let pairs = self.valid_pairs().len();
        let mut note = format!("пара #{idx} записана; обучающих: {pairs}");
        if (pairs as u32).is_multiple_of(self.every.max(1)) {
            if let Some(era) = self.era_tick() {
                note.push_str("; ");
                note.push_str(&era);
            }
        }
        Ok(note)
    }

    /// Импортировать ЛОКАЛЬНЫЙ документ в RAG-память телефона: текст режется
    /// на фрагменты ≤ `DOC_CHUNK_CHARS` (абзац → строка → слово), каждый
    /// фрагмент ищется через `/api/ask`-эквивалент и попадает в контекст
    /// хода. Сырой документ никуда не уходит; сеть от этого не включается.
    pub fn remember_document(&mut self, text: &str) -> Result<String, String> {
        let ids = self
            .session
            .remember_document(text, now_ts())
            .map_err(|e| format!("память: {e}"))?;
        if ids.is_empty() {
            return Err("документ пуст".into());
        }
        Ok(if ids.len() == 1 {
            format!("добавлен 1 фрагмент (id {})", ids[0])
        } else {
            format!(
                "добавлено фрагментов: {} (id {}..{})",
                ids.len(),
                ids[0],
                ids[ids.len() - 1]
            )
        })
    }

    /// «Что осталось на устройстве»: счётчики и байты ЛОКАЛЬНЫХ файлов
    /// (память/чат, рой-KV, реестр сетевого вклада) + фактическое согласие.
    /// Сырые документы и переписка в сеть не уходят — это видно здесь.
    pub fn device_stats(&self) -> String {
        let bytes = |p: &std::path::Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        let mem = bytes(&self.base);
        let roi = bytes(&self.base.with_extension("рой"));
        let reg = bytes(&self.base.with_extension("net-reg"));
        let consent = match self.kv.get(P_CONSENT_NET) {
            Some(b) if b == b"1" => "включён (явное согласие)",
            Some(_) => "выключен (пользователем)",
            None => "выключен (по умолчанию)",
        };
        #[cfg(feature = "llama")]
        let gguf = match &self.llm {
            Some(l) => format!(
                "{} ({:.1} МиБ)",
                l.path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model.gguf"),
                l.file_bytes as f64 / (1024.0 * 1024.0)
            ),
            None => "нет (toy-реплика)".to_string(),
        };
        #[cfg(not(feature = "llama"))]
        let gguf = "нет (сборка без llama)".to_string();
        format!(
            "на устройстве: память/чат {mem} Б, рой {roi} Б, реестр сети {reg} Б\n\
             чат: {} ходов, {} обучающих пар, {} фрагментов памяти\n\
             GGUF: {gguf}\n\
             эры: {}, чек-пойнты: {}\n\
             сетевой вклад: {consent}; документы и переписка остаются локально",
            self.session.turns().len(),
            self.session.pairs().len(),
            self.session.memory_count(),
            self.eras,
            self.cps,
        )
    }

    /// Валидные учительские пары микроязыка. `ChatSession::turn` сам пишет
    /// пары диалогов (опыт чата), но в эру идёт только проверенный
    /// материал: фильтр — тот же `pair_to_sample`, что и в рое; он же
    /// отсеет русские ответы шаблонного режима.
    pub fn valid_pairs(&self) -> Vec<(String, String)> {
        self.session
            .pairs()
            .into_iter()
            .filter(|p| pair_to_sample(&p.prompt, &p.answer).is_some())
            .map(|p| (p.prompt, p.answer))
            .collect()
    }

    /// ЛОКАЛЬНАЯ эра роя: fit только на учителях парах клиента → кворум →
    /// чек-пойнт. Тот же код эпох, что в webchat `era_tick` (procs=1).
    /// Возвращает человеческую строку итога (для GUI), None — нет материала.
    pub fn era_tick(&mut self) -> Option<String> {
        let valid = self.valid_pairs();
        if valid.is_empty() {
            return None;
        }
        let cfg = SimConfig::default();
        // PeerBook не Clone: на время фаз подменяем узел заглушкой
        // (id тот же) — точно как в webchat era_tick.
        let mut node = std::mem::replace(
            &mut self.node,
            Node::with_seed(self.node_seed, WORLD_SEED, false),
        );
        // качество ДО эры: локальный материал (4–10 пар) может быть узким
        // и перезаписать хорошо обученный сетевой адаптер — поэтому держим
        // копию и откатываем при деградации (аналог accept-гейта роя).
        let old_adapter = node.adapter.clone();
        let old_proxy = node.proxy.clone();
        node.batch_override = Some(pairs_to_batch(&valid));
        let mut mesh = MeshTransport::with_ids(&[node.id]);
        let mut mine = vec![node];
        let eid = mine[0].id;
        let era_num = self.eras;
        let reports = run_era_partition(&mut mine, &[eid], &mut mesh, era_num, &cfg, 2026);
        let r = &reports[0];
        let degraded = r.accuracy_after + 0.05 < r.accuracy_before;
        if degraded {
            mine[0].adapter = old_adapter;
            mine[0].proxy = old_proxy;
        }
        self.node = mine.remove(0);
        self.persist_node_state();
        self.eras += 1;
        // материал этой эры учтён: фоновый воркер не повторит её зря;
        // счётчик эр — в KV КАЖДУЮ эру (иначе рестарт сбивает ритм reveal)
        self.last_pairs = valid.len() as u32;
        let _ = self.kv.put(P_LAST_PAIRS, &self.last_pairs.to_le_bytes());
        let _ = self.kv.put("рой:eras", &self.eras.to_le_bytes());
        let mut note = format!(
            "эра {}: вклад {} пар, acc {:.3}→{:.3}",
            r.era, valid.len(), r.accuracy_before, r.accuracy_after
        );
        if r.checkpoint_id.is_some() && !degraded {
            self.cps += 1;
            self.apply_checkpoint();
            note.push_str(&format!(
                "; чек-пойнт {}-й применён к чату",
                self.cps
            ));
        }
        if degraded {
            note.push_str("; локальный вклад ОТКЛОНЁН (accuracy упала — адаптер сохранён)");
        }
        Some(note)
    }

    /// ФОНОВЫЙ вклад (WorkManager, шаг 2): эра по НОВОМУ материалу —
    /// сколько накопилось валидных пар сверх последней эры, такая эра и
    /// идёт (семантика bg_trainer webchat: «при новом материале»).
    /// None — нового материала нет; воркер тогда просто выходит.
    pub fn bg_tick(&mut self) -> Option<String> {
        let pairs = self.valid_pairs().len() as u32;
        if pairs <= self.last_pairs {
            return None;
        }
        self.era_tick()
    }

    /// Адреса роя из рой-KV (»рой:peers», через запятую).
    pub fn peers(&self) -> Vec<String> {
        self.kv
            .get(P_PEERS)
            .map(|b| String::from_utf8_lossy(&b).to_string())
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// Запомнить адрес роя (`ip:порт`; дубликат не пишется). Формат
    /// проверяет `parse_dial` — та же валидация, что у dial'а.
    pub fn add_peer(&mut self, addr: &str) -> Result<(), String> {
        dinet_p2p::parse_dial(addr)?;
        let mut list = self.peers();
        if !list.iter().any(|a| a == addr.trim()) {
            list.push(addr.trim().to_string());
            let _ = self.kv.put(P_PEERS, list.join(",").as_bytes());
        }
        Ok(())
    }

    /// Согласие на сетевой вклад. По умолчанию **выключено**: без явного
    /// решения пользователя `net_tick` не поднимает мост и не отправляет
    /// даже Hello. Флаг живёт в рой-KV, поэтому его видит и фоновый
    /// воркер в свежем процессе (рестарт не «включает» сеть сам).
    pub fn net_consent(&self) -> bool {
        self.kv.get(P_CONSENT_NET).map(|b| b == b"1").unwrap_or(false)
    }

    /// Включить/выключить сетевой вклад. Запись durable (KV tmp+rename):
    /// решение переживает рестарт. Отзыв останавливает СЛЕДУЮЩИЕ сессии;
    /// уже идущая сессия (≤ ~40 с) может доиграть — отменить сетевой
    /// обмен посреди эры безопаснее на уровне воркера, а не ядра.
    pub fn set_net_consent(&mut self, on: bool) -> io::Result<()> {
        self.kv.put(P_CONSENT_NET, if on { b"1" } else { b"0" })
    }

    /// Чек-пойнт → KV (адаптер + счётчики, переживают рестарт) и сразу в
    /// жизнь чата: реплика пересобирается из нового адаптера.
    fn apply_checkpoint(&mut self) {
        let cps = self.cps;
        let eras = self.eras;
        let ab = kv_f32(&self.node.adapter.as_vec());
        let _ = self.kv.put("рой:adapter", &ab);
        let _ = self.kv.put("рой:cps", &cps.to_le_bytes());
        let _ = self.kv.put("рой:eras", &eras.to_le_bytes());
        self.model = ToyChatModel::trained(ToyModel {
            base: self.node.base.clone(),
            adapter: self.node.adapter.clone(),
        });
    }

    /// Личная прокси телефона → KV (переживает рестарт процесса): глубина
    /// прокси копится сессиями сетевого вклада (EFFEKT).
    fn persist_proxy(&mut self) {
        let pb = kv_f32(&self.node.proxy.as_vec());
        let _ = self.kv.put(P_PROXY, &pb);
    }

    /// Локальное состояние узла → KV (репутация пиров + DP-счётчик):
    /// рестарт процесса не обнуляет Sybil-цену и израсходованный ε.
    /// Best-effort: сбой KV не ломает уже применённый чек-пойнт.
    fn persist_node_state(&mut self) {
        let state = self.node.state_text();
        let _ = self.kv.put(P_NODE_STATE, state.as_bytes());
    }

    /// Имя активной модели: загруженный GGUF важнее имени из прошлого
    /// хода (после выгрузки сессия не должна врать «llama.cpp»).
    fn current_model_name(&self) -> &'static str {
        #[cfg(feature = "llama")]
        {
            if self.llm.is_some() {
                "llama.cpp(GGUF)"
            } else {
                "toy-v0"
            }
        }
        #[cfg(not(feature = "llama"))]
        {
            self.session.model_name()
        }
    }

    /// Счётчики для GUI одной строкой.
    pub fn stats(&self) -> String {
        format!(
            "модель: {}; ходы: {}; пары: {}; память: {}; эры: {}; чек-пойнты: {}",
            self.current_model_name(),
            self.session.turns().len(),
            self.session.pairs().len(),
            self.session.memory_count(),
            self.eras,
            self.cps,
        )
    }

    /// CamoMark-watermark (M4): поведенческая проверка знака происхождения
    /// реплики роя — argmax на триггере (сид роя dinet_node::swarm::
    /// WATERMARK_SEED) обязан быть токеном знака. Верификация без
    /// эталонных весов; знак появляется после первой эры (era_dsl_kd
    /// вшивает его KD'ом) и переживает дальнейшие эры.
    pub fn watermark_ok(&self) -> bool {
        let m = ToyModel { base: self.node.base.clone(), adapter: self.node.adapter.clone() };
        dinet_fl::toy_llm::verify_watermark(&m, dinet_node::swarm::WATERMARK_SEED)
    }

    /// Статистика роя (экран «Рой»): количественные характеристики —
    /// адреса роя, последний состав («рой:last_roster», пишет
    /// net_probe/сетевой вклад после волны), «видели N мин назад»
    /// («рой:last_seen»), вклад (эры/чек-пойнты, последняя эра сети
    /// из «рой:net_done»), клиентский реестр сетевого вклада
    /// («рой:net_reg», пишет net_tick) и глубина личной прокси
    /// (≈ эры × шаги KD). Реестр при входе с середины догоняется фазой H
    /// (`reg_sync`) перед нотарной печатью — записи не пусты.
    pub fn swarm_stats(&self) -> String {
        let addrs = self.peers();
        let roster: Vec<NodeId> = self
            .kv
            .get(P_LAST_ROSTER)
            .map(|b| {
                b.as_chunks::<32>()
                    .0
                    .iter()
                    .map(|c| NodeId::from_bytes(*c))
                    .collect()
            })
            .unwrap_or_default();
        let seen = self
            .kv
            .get(P_LAST_SEEN)
            .map(|b| {
                let mut a = [0u8; 8];
                let n = b.len().min(8);
                a[..n].copy_from_slice(&b[..n]);
                now_ts().saturating_sub(u64::from_le_bytes(a)) / 60
            })
            .unwrap_or(0);
        let net_done = self
            .kv
            .get("рой:net_done")
            .map(|b| {
                let mut a = [0u8; 4];
                let n = b.len().min(4);
                a[..n].copy_from_slice(&b[..n]);
                u32::from_le_bytes(a)
            })
            .map(|era| format!("последняя эра сети: {era}"))
            .unwrap_or_else(|| "последняя эра сети: нет (только локальные)".to_string());
        let addr_line = if addrs.is_empty() {
            "адресов 0 (добавить: dinet://cmd/peer?addr=ip:порт)".to_string()
        } else {
            format!("адресов {} ({})", addrs.len(), addrs.join(", "))
        };
        let roster_line = if roster.is_empty() {
            "ещё не видели («Обновить состав» — probe роя)".to_string()
        } else {
            format!("{roster:?} — {} узл., видели {seen} мин назад", roster.len())
        };
        let steps = SimConfig::default().train_steps;
        let wm = if self.watermark_ok() { "подтверждён" } else { "нет (ждёт эру)" };
        let consent = match self.kv.get(P_CONSENT_NET) {
            Some(b) if b == b"1" => "включено",
            Some(_) => "выключено (пользователем)",
            None => "выключено (по умолчанию)",
        };
        let net_reg = self
            .kv
            .get(P_NET_REG)
            .map(|b| {
                let mut a = [0u8; 4];
                let n = b.len().min(4);
                a[..n].copy_from_slice(&b[..n]);
                u32::from_le_bytes(a)
            })
            .unwrap_or(0);
        format!(
            "рой: {addr_line}\nсогласие на сетевой вклад: {consent}\nсостав: {roster_line}\n\
             вклад: эр {}, чек-пойнтов {}; {net_done}\n\
             реестр сети: {net_reg} записей (догон фазой H); прокси ≈ {} шагов KD\n\
             водяной знак: {wm}",
            self.eras,
            self.cps,
            self.eras as u64 * steps as u64,
        )
    }
}

fn now_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dinet_fl::toy_llm::LEX;
    // Сетевые тесты сериализуются межкрейтовым файловым lock'ом
    // (dinet-testkit): мосты на loopback видят друг друга через mdns
    // и могут переливать Hello между роями.

    /// Путь KV-ФАЙЛА сессии (как webchat `./wa`); рой-KV — сиблинг
    /// `<base>.рой`. Чистим и файл, и рой-сиблинга от прошлых запусков.
    pub(crate) fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("dinet-android-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&d);
        let _ = std::fs::remove_file(d.with_extension("рой"));
        let _ = std::fs::remove_file(d.with_extension("net-reg"));
        d
    }

    /// Пара микроязыка №i: 4 слова контекста + 1 слово-ответ.
    fn mic_pair(i: usize) -> (String, String) {
        let w = |j: usize| LEX[j % LEX.len()];
        (
            format!("{} {} {} {}", w(i), w(i + 1), w(i + 2), w(i + 3)),
            w(i + 4).to_string(),
        )
    }

    /// Личность телефона: случайный seed из ОС, персист в рой-KV, id из
    /// pubkey; два разных каталога — две разные личности.
    #[test]
    fn node_identity_is_random_and_persistent() {
        let dir = tmp("identity");
        let a = PhoneCore::open(&dir).unwrap();
        let seed_a = a.node_seed;
        let pub_a = dinet_crypto::Ed25519Signer::from_seed(&seed_a).pubkey();
        let sim_pub = dinet_crypto::Ed25519Signer::from_seed(&[7u8; 32]).pubkey();
        assert_ne!(seed_a, [7u8; 32], "seed остался сим-выводом [7;32]");
        assert_ne!(pub_a, sim_pub, "ключ совпал с известным сим-ключом");
        assert_eq!(
            a.node.id,
            NodeId::from_pubkey(&pub_a),
            "NodeId не выведен из pubkey"
        );
        drop(a);

        let b = PhoneCore::open(&dir).unwrap();
        assert_eq!(b.node_seed, seed_a, "seed не пережил рестарт");
        assert_eq!(
            dinet_crypto::Ed25519Signer::from_seed(&b.node_seed).pubkey(),
            pub_a
        );
        drop(b);

        let dir2 = tmp("identity-other");
        let c = PhoneCore::open(&dir2).unwrap();
        assert_ne!(c.node_seed, seed_a, "два телефона получили один seed");
        drop(c);
        let _ = std::fs::remove_file(&dir);
        let _ = std::fs::remove_file(dir.with_extension("рой"));
        let _ = std::fs::remove_file(&dir2);
        let _ = std::fs::remove_file(dir2.with_extension("рой"));
    }

    /// Репутация пиров и DP-счётчик переживают рестарт процесса: без
    /// персиста рестарт обнулял Sybil-цену и бюджет ε.
    #[test]
    fn node_state_survives_restart() {
        use dinet_node::reputation::PeerRep;
        let dir = tmp("state");
        let mut a = PhoneCore::open(&dir).unwrap();
        let peer = NodeId::sim(42);
        a.node.dp_eps_spent = 6.25;
        a.node.dp_releases = 3;
        a.node.reps.insert(
            peer,
            PeerRep { score: 9, work_eras: 2, pot_faults: 1, audit_faults: 0, last_era: 4 },
        );
        a.persist_node_state();
        let id = a.node.id;
        drop(a);

        let b = PhoneCore::open(&dir).unwrap();
        assert_eq!(b.node.id, id, "личность пережила рестарт");
        assert_eq!(b.node.dp_eps_spent.to_bits(), 6.25f32.to_bits(), "ε потерян");
        assert_eq!(b.node.dp_releases, 3);
        let r = b.node.rep_of(peer);
        assert_eq!(r.score, 9);
        assert_eq!(r.work_eras, 2);
        assert_eq!(r.pot_faults, 1);
        assert_eq!(r.last_era, 4);
        assert!(!b.node.reps.contains_key(&b.node.id), "self не восстанавливается");
        drop(b);
        let _ = std::fs::remove_file(&dir);
        let _ = std::fs::remove_file(dir.with_extension("рой"));
    }

    /// Детерминированная локальная личность для тестов ТРАЕКТОРИИ эр:
    /// DSL-носители эры зависят от id, поэтому при случайном id возможна
    /// деградация и защитный отказ от чек-пойнта. Личность (seed) при этом
    /// остаётся случайной — её проверяет node_identity_*.
    fn open_fixed(dir: &std::path::Path) -> PhoneCore {
        let mut core = PhoneCore::open(dir).unwrap();
        let seed = [7u8; 32]; // sim-адрес NodeId::sim(7), но личность явная
        let mut node = Node::with_seed(seed, WORLD_SEED, false);
        node.adapter = core.node.adapter.clone();
        node.proxy = core.node.proxy.clone();
        core.node = node;
        core.node_seed = seed;
        core
    }

    #[test]
    fn turn_template_then_teach() {
        let dir = tmp("turn");
        let mut core = PhoneCore::open(&dir).unwrap();
        // шаблонный режим: пустая память → честное «запомню»
        let answer = core.turn("привет, что помнишь?").unwrap();
        assert!(answer.contains("запомню"), "ответ: {answer}");
        // невалидная пара отклонена ДО записи (тот же код, что рой)
        assert!(core.teach("ай ви", "би").is_err());
        assert_eq!(core.valid_pairs().len(), 0);
        let note = core.teach("ай ви ди би", "ви").unwrap();
        // индекс пары общий с автопарами диалогов (тут #2); валидных — 1
        assert!(note.contains("записана") && note.contains("обучающих: 1"), "note: {note}");
        // в KV две пары: ход-диалог (автопара) + учительская; в эру идёт
        // только учительская — диалог на русском отсеян фильтром
        assert_eq!(core.session.pairs().len(), 2);
        assert_eq!(core.valid_pairs().len(), 1);
        // ход на микроязыке → слово-ответ из LEX (реплика всегда отвечает словом)
        let reply = core.turn("ай ви ди би").unwrap();
        assert!(LEX.contains(&reply.as_str()), "ответ: {reply}");
    }

    #[test]
    fn era_on_every_teaches() {
        let dir = tmp("era");
        let mut core = open_fixed(&dir);
        // 3 пары — до порога эр нет
        for i in 0..3 {
            let (p, a) = mic_pair(i);
            core.teach(&p, &a).unwrap();
        }
        assert_eq!(core.eras, 0);
        assert_eq!(core.cps, 0);
        // 4-я пара — 1-я эра (masked): счёт идёт, чек-пойнта ещё нет —
        // REVEAL только каждую reveal_every=4-ю эру (как в webchat)
        let note = core.teach("ай ви ди би", "ви").unwrap();
        assert_eq!(core.eras, 1, "note: {note}");
        assert_eq!(core.cps, 0, "note: {note}");
        assert!(note.contains("эра"), "note: {note}");
        // ещё 12 пар → эры 2–4; 4-я эра (era 3) — REVEAL: чек-пойнт 1-й
        let mut notes = Vec::new();
        for i in 4..16 {
            let (p, a) = mic_pair(i);
            notes.push(core.teach(&p, &a).unwrap());
        }
        assert_eq!(core.eras, 4);
        assert_eq!(core.cps, 1, "эры без чек-пойнта: {notes:?}");
        // KV держит счётчики и адаптер
        assert_eq!(core.kv.get("рой:cps").unwrap().len(), 4);
        assert_eq!(core.kv.get("рой:eras").unwrap().len(), 4);
        assert!(core.kv.get("рой:adapter").is_some());
        // Состояние узла пишется после КАЖДОЙ эры (в т.ч. masked)
        let st = core.kv.get(P_NODE_STATE).expect("состояние узла не персистится");
        assert!(
            String::from_utf8_lossy(&st).starts_with(dinet_node::persist::STATE_MAGIC),
            "чужой формат состояния: {:?}",
            String::from_utf8_lossy(&st)
        );
    }

    /// CamoMark-watermark (M4): до эр знак НЕ подтверждён (свежий
    /// адаптер не отвечает триггеру); после 16 пар → 4 эр (era_dsl_kd
    /// вшивает знак KD'ом) — подтверждён, и строка экрана «Рой» это
    /// показывает.
    #[test]
    fn watermark_after_eras() {
        let dir = tmp("wm");
        let mut core = open_fixed(&dir);
        assert!(!core.watermark_ok(), "свежий адаптер не несёт знака");
        assert!(core.swarm_stats().contains("водяной знак: нет"), "stats: {}", core.swarm_stats());
        for i in 0..16 {
            let (p, a) = mic_pair(i);
            core.teach(&p, &a).unwrap();
        }
        assert_eq!(core.eras, 4);
        assert!(
            core.watermark_ok(),
            "после эр знак обязан держаться; stats: {}",
            core.swarm_stats()
        );
        assert!(
            core.swarm_stats().contains("водяной знак: подтверждён"),
            "stats: {}",
            core.swarm_stats()
        );
    }

    #[test]
    fn persistence_pairs_and_checkpoint() {
        let dir = tmp("persist");
        let adapter;
        {
            let mut core = open_fixed(&dir);
            core.teach("ай ви ди би", "ви").unwrap();
            assert_eq!(core.session.pairs().len(), 1);
            for i in 1..16 {
                let (p, a) = mic_pair(i);
                core.teach(&p, &a).unwrap();
            }
            assert_eq!(core.eras, 4);
            assert_eq!(core.cps, 1);
            adapter = core.node.adapter.as_vec();
        }
        // рестарт процесса: пары и чек-пойнт живы
        let mut core = open_fixed(&dir);
        assert_eq!(core.session.pairs().len(), 16);
        assert_eq!(core.eras, 4);
        assert_eq!(core.cps, 1);
        assert_eq!(core.node.adapter.as_vec(), adapter);
        // эра, дожившая до рестарта, продолжает счёт с них: ещё 4 пары →
        // 5-я эра (masked), чек-пойнты по-прежнему 1
        for i in 16..20 {
            let (p, a) = mic_pair(i);
            core.teach(&p, &a).unwrap();
        }
        assert_eq!(core.eras, 5);
        assert_eq!(core.cps, 1);
    }

    #[test]
    fn proxy_persists_restart() {
        // EFFEKT-прокси: личная прокси телефона переживает рестарт
        // (KV «рой:proxy»), не входя в чек-пойнт роя
        let dir = tmp("proxy");
        let proxy;
        {
            let mut core = PhoneCore::open(&dir).unwrap();
            // отличимая от init прокси (как после эр сетевого вклада)
            let mut px = dinet_fl::toy_llm::LoRAAdapter::lora_init(9);
            for (i, v) in px.a.iter_mut().enumerate() {
                *v += (i as f32) * 0.25;
            }
            for (i, v) in px.b.iter_mut().enumerate() {
                *v += (i as f32) * 0.125;
            }
            core.node.proxy = px;
            core.persist_proxy();
            proxy = core.node.proxy.as_vec();
        }
        let core = PhoneCore::open(&dir).unwrap();
        assert_eq!(core.node.proxy.as_vec(), proxy, "прокси не дожила до рестарта");
        assert!(
            core.node.proxy.as_vec() != dinet_fl::toy_llm::LoRAAdapter::lora_init(dinet_node::swarm::PROXY_BASE_SEED).as_vec(),
            "прокси обязана отличаться от init"
        );
    }

    #[test]
    fn stats_line_readable() {
        let dir = tmp("stats");
        let mut core = PhoneCore::open(&dir).unwrap();
        assert!(core.stats().contains("эры: 0"));
        assert!(core.stats().contains("модель: toy-v0"));
        core.teach("ай ви ди би", "ви").unwrap();
        assert!(core.stats().contains("пары: 1"), "{}", core.stats());
    }

    /// Фоновые воркеры открывают ядро без GGUF: даже сохранённый битый
    /// путь не должен тянуть модель в фоновый процесс.
    #[test]
    fn lite_open_does_not_touch_saved_gguf() {
        let dir = tmp("lite-model");
        {
            let mut kv =
                dinet_memory::kv::KvStore::open(&dir.with_extension("рой")).unwrap();
            kv.put(P_LLM_PATH, b"/definitely/missing.gguf").unwrap();
        }
        let core = PhoneCore::open_lite(&dir).unwrap();
        assert!(core.llm_note.is_empty(), "note: {}", core.llm_note);
        assert_eq!(core.stats().split(';').next(), Some("модель: toy-v0"));
        drop(core);
        let _ = std::fs::remove_file(&dir);
        let _ = std::fs::remove_file(dir.with_extension("рой"));
    }

    /// Статус модели не выдаёт toy-реплику за GGUF: без файла честно
    /// говорит «не загружен», ошибка загрузки не ломает ядро, выгрузка
    /// возвращает toy-режим и стирает сохранённый путь.
    #[test]
    fn model_status_is_honest_and_load_failure_is_safe() {
        let dir = tmp("model-status");
        let mut core = PhoneCore::open(&dir).unwrap();
        let advertised = core.model_status();
        assert!(advertised.contains("GGUF"), "status: {advertised}");
        assert!(advertised.contains("toy"), "status: {advertised}");
        assert_eq!(core.stats().split(';').next(), Some("модель: toy-v0"));

        let err = core
            .load_model("/definitely/missing/model.gguf")
            .expect_err("отсутствующий файл обязан дать ошибку");
        assert!(
            err.to_lowercase().contains("llama") || err.contains("GGUF"),
            "err: {err}"
        );
        // ядро живо и по-прежнему на toy-реплике
        assert_eq!(core.stats().split(';').next(), Some("модель: toy-v0"));
        assert!(core.model_status().contains("toy"));

        let note = core.unload_model().expect("выгрузка без модели безопасна");
        assert!(note.contains("GGUF"), "note: {note}");
        assert_eq!(core.stats().split(';').next(), Some("модель: toy-v0"));

        drop(core);
        let _ = std::fs::remove_file(&dir);
        let _ = std::fs::remove_file(dir.with_extension("рой"));
    }

    /// «Второй мозг» на телефоне: локальный документ режется на фрагменты,
    /// попадает в RAG-память, переживает рестарт и находится запросом.
    /// Сеть при импорте не включается (согласие по-прежнему выключено).
    #[test]
    fn remember_document_chunks_and_persists() {
        let dir = tmp("doc");
        let mut core = PhoneCore::open(&dir).unwrap();
        // три абзаца, вместе > DOC_CHUNK_CHARS: нарезка даёт ≥ 2 фрагмента
        let filler = "наполнитель ".repeat(40);
        let doc = format!(
            "# Заметки\n\nЯнтарный кит плавает в облаке. {filler}\n\n\
             Второй абзац про локальный мозг. {filler}\n\n\
             Третий абзац: всё остаётся на телефоне."
        );
        let note = core.remember_document(&doc).unwrap();
        assert!(note.contains("фрагмент"), "note: {note}");
        assert!(core.session.memory_count() >= 2, "фрагменты не легли в память");
        assert!(!core.net_consent(), "импорт документа не включает сеть");
        // RAG находит импортированный текст
        let hits = core.session.ask_memory("янтарный кит", 1);
        assert!(!hits.is_empty(), "документ не находится в памяти");
        assert!(hits[0].1.contains("кит"), "hit: {:?}", hits[0]);
        // пустой документ — честная ошибка, память не растёт
        let before = core.session.memory_count();
        assert!(core.remember_document("   \n\n  ").is_err());
        assert_eq!(core.session.memory_count(), before);
        // рестарт: память жива
        drop(core);
        let core = PhoneCore::open(&dir).unwrap();
        assert!(core.session.memory_count() >= 2, "память не пережила рестарт");
        assert!(
            core.session.ask_memory("кит", 1)[0].1.contains("кит"),
            "документ потерялся после рестарта"
        );
    }

    /// «Что осталось на устройстве»: счётчики и байты локальных файлов,
    /// согласие по умолчанию выключено; импорт растит память, но не сеть.
    #[test]
    fn device_stats_reports_local_state() {
        let dir = tmp("device");
        let mut core = PhoneCore::open(&dir).unwrap();
        let s = core.device_stats();
        assert!(s.contains("сетевой вклад: выключен (по умолчанию)"), "{s}");
        assert!(s.contains("документы и переписка остаются локально"), "{s}");
        assert!(s.contains("0 фрагментов памяти"), "{s}");
        let bytes0 = std::fs::metadata(&dir).map(|m| m.len()).unwrap_or(0);
        core.remember_document("документ про янтарного кита").unwrap();
        let s = core.device_stats();
        assert!(s.contains("1 фрагментов памяти"), "{s}");
        let bytes1 = std::fs::metadata(&dir).map(|m| m.len()).unwrap_or(0);
        assert!(bytes1 > bytes0, "файл памяти не вырос: {bytes0} → {bytes1}");
        // согласие видно на экране «Рой»
        core.set_net_consent(true).unwrap();
        assert!(core.device_stats().contains("включён (явное согласие)"));
        core.set_net_consent(false).unwrap();
        assert!(core.device_stats().contains("выключен (пользователем)"));
    }

    /// Экран «Рой»: swarm_stats перечисляет адреса, последний состав,
    /// «видели N мин назад» и вклад; состав переживает рестарт (KV).
    #[test]
    fn swarm_stats_line_readable() {
        let dir = tmp("swarm-stats");
        let mut core = PhoneCore::open(&dir).unwrap();
        let s = core.swarm_stats();
        assert!(s.contains("адресов 0"), "{s}");
        assert!(s.contains("согласие на сетевой вклад: выключено"), "{s}");
        assert!(s.contains("реестр сети: 0 записей"), "{s}");
        assert!(s.contains("ещё не видели"), "{s}");
        assert!(s.contains("прокси ≈ 0 шагов KD"), "{s}");
        assert!(s.contains("последняя эра сети: нет"), "{s}");
        // адрес роя + след probe: состав и время — как их пишет net_probe
        core.add_peer("10.0.2.2:9300").unwrap();
        let ids = [NodeId::sim(3), NodeId::sim(7), NodeId::sim(11)];
        let mut rb = Vec::new();
        for id in ids {
            rb.extend_from_slice(&id.0);
        }
        core.kv.put(P_LAST_ROSTER, &rb).unwrap();
        core.kv.put(P_LAST_SEEN, &(now_ts() - 120).to_le_bytes()).unwrap();
        // след сетевого вклада: последняя эра сети (пишет net_tick)
        core.kv.put("рой:net_done", &559u32.to_le_bytes()).unwrap();
        let s = core.swarm_stats();
        let roster_line = format!("{:?} — 3 узл.", ids);
        assert!(s.contains("адресов 1 (10.0.2.2:9300)"), "{s}");
        assert!(s.contains(&roster_line), "{s}");
        assert!(s.contains("видели 2 мин назад"), "{s}");
        assert!(s.contains("последняя эра сети: 559"), "{s}");
        // состав/seen переживают рестарт (рой-KV)
        drop(core);
        let core = PhoneCore::open(&dir).unwrap();
        assert!(core.swarm_stats().contains(&roster_line), "рестарт");
    }

    #[test]
    fn bg_tick_only_on_new_material() {
        let dir = tmp("bg");
        let mut core = PhoneCore::open(&dir).unwrap();
        // 4 пары → inline-эра (last_pairs = 4); фон без нового материала — тишина
        for i in 0..4 {
            let (p, a) = mic_pair(i);
            core.teach(&p, &a).unwrap();
        }
        assert_eq!(core.eras, 1);
        assert_eq!(core.last_pairs, 4);
        assert!(core.bg_tick().is_none());
        // ещё 2 пары (не кратные порогу — inline не стрелял): фон доводит до эры
        for i in 4..6 {
            let (p, a) = mic_pair(i);
            core.teach(&p, &a).unwrap();
        }
        assert_eq!(core.eras, 1);
        let note = core.bg_tick().unwrap();
        assert!(note.contains("эра"), "note: {note}");
        assert_eq!(core.eras, 2);
        assert_eq!(core.last_pairs, 6);
        // снова без нового материала
        assert!(core.bg_tick().is_none());
        // last_pairs переживает рестарт: 7-я пара → фон гонит эру на ней
        drop(core);
        let mut core = PhoneCore::open(&dir).unwrap();
        assert_eq!(core.last_pairs, 6);
        assert_eq!(core.eras, 2, "счётчик эр переживает рестарт даже без REVEAL");
        let (p, a) = mic_pair(6);
        core.teach(&p, &a).unwrap();
        assert!(core.bg_tick().unwrap().contains("эра"));
        assert_eq!(core.eras, 3);
    }

    #[test]
    fn peers_kv_and_validation() {
        let dir = tmp("peers");
        let mut core = PhoneCore::open(&dir).unwrap();
        // согласие включаем явно: проверяем именно гейт адресов, а не consent
        core.set_net_consent(true).unwrap();
        assert!(core.net_tick(1).is_err(), "без адресов роя — честная ошибка");
        assert!(core.add_peer("127.0.0.1:notaport").is_err());
        assert!(core.add_peer("example.com:80").is_err(), "хостнеймы не парсим");
        core.add_peer("10.0.2.2:9300").unwrap();
        core.add_peer("10.0.2.2:9300").unwrap(); // дубликат — не пишется
        core.add_peer("/ip6/::1/tcp/9301").unwrap(); // полный multiaddr тоже ок
        assert_eq!(core.peers(), vec!["10.0.2.2:9300", "/ip6/::1/tcp/9301"]);
        // адреса переживают рестарт (рой-KV)
        drop(core);
        let core = PhoneCore::open(&dir).unwrap();
        assert_eq!(core.peers().len(), 2);
    }

    /// Согласие на сетевой вклад — off-by-default и переживает рестарт.
    /// Без согласия `net_tick` обязан отказать ДО сети: мост не поднимается,
    /// курсоры эр/чек-пойнтов не двигаются. Это инвариант ядра, поэтому его
    /// нельзя обойти ни deep-link'ом, ни фоновым воркером.
    #[test]
    fn net_consent_off_by_default_and_survives_restart() {
        let dir = tmp("consent");
        let mut core = PhoneCore::open(&dir).unwrap();
        assert!(!core.net_consent(), "по умолчанию сетевой вклад обязан быть выключен");
        core.add_peer("127.0.0.1:1").unwrap(); // адрес есть — но согласия нет
        let err = core.net_tick(1).unwrap_err();
        assert!(err.contains("нет согласия"), "err: {err}");
        assert_eq!(core.eras, 0, "без согласия сетевые эры не идут");
        assert_eq!(core.cps, 0);
        // ЛОКАЛЬНЫЙ вклад согласия не требует: 4 пары → локальная эра,
        // хотя сеть по-прежнему выключена. Это граница продукта: польза
        // на устройстве не зависит от сетевого тумблера.
        for i in 0..4 {
            let (p, a) = mic_pair(i);
            core.teach(&p, &a).unwrap();
        }
        assert_eq!(core.eras, 1, "локальная эра обязана идти без согласия");
        assert!(!core.net_consent());
        assert!(core.swarm_stats().contains("выключено (по умолчанию)"));
        // явное включение: durable, переживает рестарт
        core.set_net_consent(true).unwrap();
        assert!(core.net_consent());
        assert!(core.swarm_stats().contains("согласие на сетевой вклад: включено"));
        drop(core);
        let mut core = PhoneCore::open(&dir).unwrap();
        assert!(core.net_consent(), "согласие не пережило рестарт");
        // отзыв тоже durable
        core.set_net_consent(false).unwrap();
        drop(core);
        let core = PhoneCore::open(&dir).unwrap();
        assert!(!core.net_consent(), "отзыв согласия не пережил рестарт");
        assert!(
            core.swarm_stats().contains("выключено (пользователем)"),
            "явный отзыв не отличим от дефолта: {}",
            core.swarm_stats()
        );
    }

    /// Сетевой вклад против недостижимого роя: мост поднимается, dial
    /// промахивается, волна вымирает → честная ошибка «мало пиров»
    /// (воркер просто выходит, без паник и висяков).
    /// Взаимоисключение с другими СЕТЕВЫМИ тестами: файловый lock
    /// dinet-testkit сериализует мосты разных крейтов и процессов —
    /// mdns на loopback переливает Hello между роями. Живой
    /// swarmkeeper/эмулятор тоже виден по mdns: не гонять их
    /// одновременно с тестами.
    #[test]
    fn net_tick_unreachable_degrades_cleanly() {
        let _net = dinet_testkit::lock_net();
        let dir = tmp("net-unreach");
        let mut core = PhoneCore::open(&dir).unwrap();
        core.set_net_consent(true).unwrap();
        core.add_peer("127.0.0.1:1").unwrap(); // закрытый порт
        let err = core.net_tick(1).unwrap_err();
        assert!(err.contains("мало пиров"), "err: {err}");
        // счётчики не тронуты
        assert_eq!(core.eras, 0);
        assert_eq!(core.cps, 0);
    }

    /// Quality-gate: узкий локальный материал не должен перезаписывать
    /// хорошо обученный адаптер (иначе сетевой вклад acc 1.000 срывался
    /// в 0.479 после фоновой эры по 4–10 парам).
    #[test]
    fn local_era_quality_gate() {
        use dinet_fl::toy_llm::toy_world::{honesty_batch, truth_next};
        use dinet_fl::toy_llm::{carrier_batch, kd_fit, LoRAAdapter, V};
        use dinet_node::swarm::accuracy;
        let dir = tmp("gate");
        let mut core = PhoneCore::open(&dir).unwrap();
        let base = core.node.base.clone();
        let carriers = carrier_batch(64, 1234);
        let teacher: Vec<Vec<f32>> = carriers
            .iter()
            .map(|c| {
                let mut v = vec![0.0f32; V];
                v[truth_next(c) as usize] = 4.0;
                v
            })
            .collect();
        let good = kd_fit(&base, &LoRAAdapter::lora_init(42), &carriers, &teacher, 200, 0.35);
        let eval = honesty_batch(96, 424242);
        let acc0 = accuracy(&ToyModel { base: base.clone(), adapter: good.clone() }, &eval);
        assert!(acc0 > 0.8, "тестовый адаптер должен быть хорошо обучен: {acc0}");
        core.node.adapter = good;
        // 4 одинаковые пары → локальная эра; деградация будет отклонена
        for _ in 0..4 {
            let note = core.teach("ай би ви ги", "ди").unwrap();
            if note.contains("эра") {
                assert!(note.contains("ОТКЛОНЁН"), "gate не сработал: {note}");
            }
        }
        let acc1 = accuracy(&ToyModel { base, adapter: core.node.adapter.clone() }, &eval);
        assert!(acc1 >= acc0 - 0.01, "качество не должно падать: {acc0} → {acc1}");
    }
}
