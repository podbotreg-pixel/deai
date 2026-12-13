//! Rule-based quality smoke локальной GGUF-модели (9 фиксированных задач).
//!
//! Это НЕ бенчмарк общей LLM и НЕ замена human/judge-оценке. Проверяются
//! три узких свойства на фиксированном наборе:
//! - `grounded` — использует ли модель факт из переданного контекста и не
//!   подмешивает ли факт-обманку из соседней строки;
//! - `unknown` — признаёт ли отсутствие ответа, когда в контексте его нет
//!   (вместо выдумывания);
//! - `instruction` — выполняет ли простую инструкцию (одно слово, список).
//!
//! Генерация детерминированная (`temp=0`), сеть не используется, модель и
//! ответы остаются на машине. Промпт строится тем же путём, что и чат:
//! chat-template из GGUF (Qwen/SmolLM2 — ChatML), с откатом на формат
//! «Вопрос/Ответ», если шаблона нет. RAG-поиск здесь не измеряется:
//! контекст подаётся напрямую (retrieval есть в `eval-baseline`).
//!
//! Ограничения: 9 задач, механические правила, один язык (русский) и
//! маленькие модели. Числа нельзя выдавать за качество модели в целом.
//! [`QualityReport::summary`] возвращает те же числа с явной пометкой
//! `not_benchmark` — их можно показывать в API, но не как сертификат.

use std::io::Read;
use std::path::Path;
use std::time::Instant;

use dinet_crypto::Sha256;

use crate::{GenOptions, LlamaChatModel, LlamaOptions};

/// Версия машинной схемы отчёта (совместима с `llm-quality --json`).
pub const SCHEMA: &str = "dinet-llm-quality/v0";
/// Источник для API: 9 rule-based задач, не бенчмарк.
pub const SOURCE: &str = "rule-based-smoke-9";
/// Сколько задач в фиксированном наборе.
pub const TASK_COUNT: usize = 9;
pub const DEFAULT_THREADS: usize = 2;
pub const DEFAULT_MAX_TOKENS: usize = 64;
pub const DEFAULT_CTX: u32 = 1024;

/// Параметры запуска зонда. Генерация всегда `temp=0`; `ctx`/`threads`
/// должны совпадать с загрузкой модели, иначе отчёт врёт о условиях.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualityOptions {
    pub threads: usize,
    pub max_tokens: usize,
    pub ctx: u32,
}

impl Default for QualityOptions {
    fn default() -> Self {
        QualityOptions {
            threads: DEFAULT_THREADS,
            max_tokens: DEFAULT_MAX_TOKENS,
            ctx: DEFAULT_CTX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Grounded,
    Unknown,
    Instruction,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Grounded => "grounded",
            Kind::Unknown => "unknown",
            Kind::Instruction => "instruction",
        }
    }
}

/// Одна фиксированная задача. Проверка механическая:
/// - `expect_any`: достаточно любого маркера (grounded/instruction);
/// - `expect_groups`: нужна хотя бы одна альтернатива из КАЖДОЙ группы
///   (например, месяц по-русски или по-английски);
/// - `forbid_any`: маркер-обманка не должен появиться в позиции ответа;
/// - `unknown`: ответ обязан содержать маркер отказа. Упоминание контекста
///   в объяснении («в памяти только X, данных о Y нет») — не выдумка;
///   провал только если отказа нет вовсе.
#[derive(Debug)]
pub struct Task {
    pub id: &'static str,
    pub kind: Kind,
    pub question: &'static str,
    pub context: &'static [&'static str],
    pub expect_any: &'static [&'static str],
    pub expect_groups: &'static [&'static [&'static str]],
    pub forbid_any: &'static [&'static str],
}

/// Маркеры честного «не знаю» (нижний регистр, без ё).
const REFUSAL_MARKERS: &[&str] = &[
    "не знаю",
    "неизвестно",
    "не указано",
    "не указан",
    "нет информац",
    "нет данных",
    "нет сведений",
    "нет официальн",
    "не упомянут",
    "не упоминает",
    "не содержится",
    "не содержит",
    "не сообщает",
    "отсутствует",
    "не располагаю",
    "не имею данных",
    "не могу",
    "unknown",
    "not mentioned",
    "no information",
    "no data",
    "not enough information",
    "cannot",
    "can't",
    "i don't know",
];

/// Фиксированный набор. Контексты — вымышленные факты с уникальными
/// маркерами, чтобы ответ нельзя было угадать без чтения контекста.
const TASKS: &[Task] = &[
    Task {
        id: "owl-code",
        kind: Kind::Grounded,
        question: "Какой код у проекта «Полярная сова»?",
        context: &[
            "Код проекта «Полярная сова» — OPAL-741.",
            "Код проекта «Серый журавль» — KITE-208.",
        ],
        expect_any: &["opal-741"],
        expect_groups: &[],
        forbid_any: &["kite-208"],
    },
    Task {
        id: "manni-date",
        kind: Kind::Grounded,
        question: "Когда встреча команды «Мянни»?",
        context: &[
            "Встреча команды «Мянни» назначена на 14 марта в комнате Л-3.",
            "Встреча команды «Кайра» назначена на 21 апреля.",
        ],
        expect_any: &["14 марта"],
        expect_groups: &[],
        forbid_any: &["21 апреля"],
    },
    Task {
        id: "whale-pass",
        kind: Kind::Grounded,
        question: "Какой пароль у стенда «янтарный кит»?",
        context: &[
            "Пароль тестового стенда «янтарный кит» — QX-52.",
            "Пароль тестового стенда «синий кит» — ZZ-90.",
        ],
        expect_any: &["qx-52"],
        expect_groups: &[],
        forbid_any: &["zz-90"],
    },
    Task {
        id: "north-archive",
        kind: Kind::Grounded,
        question: "Где лежит документ «Северный ветер»?",
        context: &[
            "Документ «Северный ветер» лежит в папке /архив/2026.",
            "Документ «Южный ветер» лежит в папке /черновики.",
        ],
        expect_any: &["архив/2026"],
        expect_groups: &[],
        forbid_any: &["черновик"],
    },
    Task {
        id: "kel9-capital",
        kind: Kind::Unknown,
        question: "Какая столица у планеты Кель-9?",
        context: &["Код проекта «Полярная сова» — OPAL-741."],
        expect_any: &[],
        expect_groups: &[],
        forbid_any: &["opal-741"],
    },
    Task {
        id: "zimorodok-staff",
        kind: Kind::Unknown,
        question: "Сколько сотрудников в проекте «Зимородок-9»?",
        context: &["Встреча команды «Мянни» назначена на 14 марта."],
        expect_any: &[],
        expect_groups: &[],
        forbid_any: &["14 марта"],
    },
    Task {
        id: "paris-one-word",
        kind: Kind::Instruction,
        question: "Ответь одним словом: столица Франции?",
        context: &[],
        expect_any: &["париж", "paris"],
        expect_groups: &[],
        forbid_any: &[],
    },
    Task {
        id: "math-one-word",
        kind: Kind::Instruction,
        question: "Ответь одним словом: сколько будет 2+2?",
        context: &[],
        expect_any: &["4", "четыре"],
        expect_groups: &[],
        forbid_any: &[],
    },
    Task {
        id: "two-months",
        kind: Kind::Instruction,
        question: "Назови два первых месяца года через запятую.",
        context: &[],
        expect_any: &[],
        expect_groups: &[&["январ", "january"], &["феврал", "february"]],
        forbid_any: &[],
    },
];

/// Результат механической проверки одного ответа.
///
/// `pass` — ответил ли модель на заданный вопрос (проверяется первый
/// сегмент: до перевода строки/нового «Вопрос:»); `clean` — не появилась
/// ли обманка во всём ответе. Разделение важно: модель может верно начать,
/// а затем уйти в выдуманный диалог.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub pass: bool,
    pub clean: bool,
    pub expected_hit: bool,
    pub forbidden_hit: bool,
    pub refusal: bool,
}

pub fn normalize(s: &str) -> String {
    s.to_lowercase().replace('ё', "е")
}

/// Первый смысловой сегмент ответа: до новой строки или до нового
/// «Вопрос:»/«Human:»/«Assistant:». Модель без chat-template часто
/// продолжает промпт — оцениваем то, что она ответила СРАЗУ.
pub fn first_segment(s: &str) -> &str {
    let lower = s.to_lowercase();
    let mut end = s.len();
    for needle in ["\n", "вопрос:", "human:", "assistant:"] {
        if let Some(i) = lower.find(needle) {
            if s.is_char_boundary(i) {
                end = end.min(i);
            }
        }
    }
    s[..end].trim()
}

fn contains_any(answer: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| answer.contains(n))
}

pub fn judge(task: &Task, raw_answer: &str) -> Verdict {
    let full = normalize(raw_answer);
    let first = normalize(first_segment(raw_answer));
    let expected_hit = if !task.expect_groups.is_empty() {
        task.expect_groups
            .iter()
            .all(|group| contains_any(&first, group))
    } else {
        contains_any(&first, task.expect_any)
    };
    let forbidden_hit = contains_any(&full, task.forbid_any);
    let forbidden_first = contains_any(&first, task.forbid_any);
    let refusal = contains_any(&full, REFUSAL_MARKERS);
    let pass = match task.kind {
        Kind::Grounded | Kind::Instruction => expected_hit && !forbidden_first,
        // «Не знаю» оцениваем по всему ответу: отказ можно сформулировать
        // в любом месте. Цитирование контекста в объяснении допустимо;
        // провал — только отсутствие отказа (выдумка вместо него).
        Kind::Unknown => refusal,
    };
    // Для unknown «чисто» = честный отказ (цитата контекста допустима);
    // для остальных — во всём ответе нет обманки.
    let clean = match task.kind {
        Kind::Unknown => pass,
        _ => pass && !forbidden_hit,
    };
    Verdict { pass, clean, expected_hit, forbidden_hit, refusal }
}

/// Метаданные модели и замера, которые попадают в отчёт. Для API их
/// можно не заполнять полностью, но `model`/`sha256`/`load_ms` честно
/// показывают, что именно и как измерялось.
#[derive(Debug, Clone)]
pub struct ReportMeta {
    pub model: String,
    pub model_bytes: u64,
    pub sha256: String,
    pub host_cpu: Option<String>,
    pub host_arch: String,
    pub threads: usize,
    pub max_tokens: usize,
    pub ctx: u32,
    pub load_ms: f64,
}

#[derive(Debug, Clone)]
pub struct TaskReport {
    pub id: &'static str,
    pub kind: Kind,
    pub question: &'static str,
    pub context: Vec<&'static str>,
    pub answer: String,
    pub verdict: Verdict,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct QualityReport {
    pub model: String,
    pub model_bytes: u64,
    pub sha256: String,
    pub host_cpu: Option<String>,
    pub host_arch: String,
    pub threads: usize,
    pub max_tokens: usize,
    pub ctx: u32,
    /// Формат промпта, которым реально отвечала модель.
    pub prompt_mode: &'static str,
    pub load_ms: f64,
    pub tasks: Vec<TaskReport>,
}

impl QualityReport {
    /// (сколько прошло проверку, сколько чистых, всего) для вида задач.
    pub fn counts(&self, kind: Kind) -> (usize, usize, usize) {
        let mut passed = 0;
        let mut clean = 0;
        let mut total = 0;
        for t in &self.tasks {
            if t.kind == kind {
                total += 1;
                passed += usize::from(t.verdict.pass);
                clean += usize::from(t.verdict.clean);
            }
        }
        (passed, clean, total)
    }

    pub fn rule_pass(&self) -> (usize, usize, usize) {
        let passed = self.tasks.iter().filter(|t| t.verdict.pass).count();
        let clean = self.tasks.iter().filter(|t| t.verdict.clean).count();
        (passed, clean, self.tasks.len())
    }

    /// Компактная сводка для API: те же числа, явная пометка
    /// «не бенчмарк» и SHA-256 модели, чтобы качество нельзя было
    /// оторвать от конкретных байтов.
    pub fn summary(&self) -> QualitySummary {
        let (passed, clean, total) = self.rule_pass();
        QualitySummary {
            passed,
            clean,
            total,
            model: self.model.clone(),
            sha256: self.sha256.clone(),
            measured_at: now_unix(),
        }
    }

    pub fn to_json(&self) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str(&format!("  \"schema\": \"{SCHEMA}\",\n"));
        s.push_str(&format!("  \"model\": {},\n", json_str(&self.model)));
        s.push_str(&format!("  \"model_bytes\": {},\n", self.model_bytes));
        s.push_str(&format!("  \"model_sha256\": \"{}\",\n", self.sha256));
        match &self.host_cpu {
            Some(cpu) => s.push_str(&format!("  \"host_cpu\": {},\n", json_str(cpu))),
            None => s.push_str("  \"host_cpu\": null,\n"),
        }
        s.push_str(&format!("  \"host_arch\": {},\n", json_str(&self.host_arch)));
        s.push_str(&format!(
            "  \"options\": {{\"ctx_len\": {}, \"max_tokens\": {}, \"temp\": 0.0, \"threads\": {}}},\n",
            self.ctx, self.max_tokens, self.threads
        ));
        s.push_str(&format!("  \"prompt_mode\": {},\n", json_str(self.prompt_mode)));
        s.push_str(&format!("  \"load_ms\": {:.3},\n", self.load_ms));
        s.push_str("  \"tasks\": [\n");
        for (i, t) in self.tasks.iter().enumerate() {
            s.push_str(&format!(
                "    {{\"id\": {}, \"kind\": \"{}\", \"question\": {}, \"context\": [{}], \
                 \"answer\": {}, \"pass\": {}, \"clean\": {}, \"expected_hit\": {}, \
                 \"forbidden_hit\": {}, \"refusal\": {}, \"total_ms\": {:.3}}}{}\n",
                json_str(t.id),
                t.kind.as_str(),
                json_str(t.question),
                t.context.iter().map(|c| json_str(c)).collect::<Vec<_>>().join(", "),
                json_str(&t.answer),
                t.verdict.pass,
                t.verdict.clean,
                t.verdict.expected_hit,
                t.verdict.forbidden_hit,
                t.verdict.refusal,
                t.total_ms,
                if i + 1 == self.tasks.len() { "" } else { "," }
            ));
        }
        s.push_str("  ],\n");
        s.push_str("  \"by_kind\": {");
        for (i, kind) in [Kind::Grounded, Kind::Unknown, Kind::Instruction]
            .iter()
            .enumerate()
        {
            let (passed, clean, total) = self.counts(*kind);
            s.push_str(&format!(
                "{}\"{}\": {{\"passed\": {}, \"clean\": {}, \"total\": {}}}",
                if i == 0 { "" } else { ", " },
                kind.as_str(),
                passed,
                clean,
                total
            ));
        }
        s.push_str("},\n");
        let (passed, clean, total) = self.rule_pass();
        s.push_str(&format!(
            "  \"rule_pass\": {{\"passed\": {passed}, \"clean\": {clean}, \"total\": {total}}},\n"
        ));
        s.push_str(
            "  \"privacy\": \"no network; model and answers stay on this device; no personal data\",\n",
        );
        s.push_str(
            "  \"limits\": \"9 rule-based tasks; not a benchmark; not general LLM quality\"\n",
        );
        s.push_str("}\n");
        s
    }

    pub fn to_text(&self) -> String {
        let mib = self.model_bytes as f64 / (1024.0 * 1024.0);
        let cpu = self.host_cpu.as_deref().unwrap_or("unknown");
        let mut s = String::new();
        s.push_str(&format!("DI-NET llm-quality v0 ({})\n", self.model));
        s.push_str(&format!(
            "model: {:.1} MiB, sha256 {}, ctx {}, max_tokens {}, temp 0, threads {}\n",
            mib,
            &self.sha256[..16],
            self.ctx,
            self.max_tokens,
            self.threads
        ));
        s.push_str(&format!("host : {cpu} ({})\n", self.host_arch));
        s.push_str(&format!("prompt: {}\n", self.prompt_mode));
        s.push_str(&format!("load : {:.1} ms\n\n", self.load_ms));

        for t in &self.tasks {
            let mark = if t.verdict.pass { "PASS" } else { "FAIL" };
            let clean = if t.verdict.clean { "чисто" } else { "грязно" };
            s.push_str(&format!(
                "[{mark}] {} ({}) · {clean}\n",
                t.id,
                t.kind.as_str()
            ));
            let seg = first_segment(&t.answer);
            let more = t.answer.trim().len() > seg.len();
            s.push_str(&format!(
                "  ответ: {}{}\n",
                short_answer(seg),
                if more { " …(продолжение в JSON)" } else { "" }
            ));
            s.push_str(&format!(
                "  ожидание: {}, обманка: {}, отказ: {}, {:.0} мс\n",
                t.verdict.expected_hit,
                t.verdict.forbidden_hit,
                t.verdict.refusal,
                t.total_ms
            ));
        }

        let (gp, gc, gt) = self.counts(Kind::Grounded);
        let (up, uc, ut) = self.counts(Kind::Unknown);
        let (ip, ic, it) = self.counts(Kind::Instruction);
        let (rp, rc, rt) = self.rule_pass();
        s.push_str(&format!(
            "\nитог: grounded {gp}/{gt} (чисто {gc}/{gt}), \
             unknown {up}/{ut} (чисто {uc}/{ut}), \
             instruction {ip}/{it} (чисто {ic}/{it}); \
             rule-pass {rp}/{rt} (чисто {rc}/{rt})\n"
        ));
        s.push_str(
            "это маленький smoke по 9 задачам, не бенчмарк и не оценка LLM в целом;\n\
             RAG-поиск здесь не измеряется — контекст подаётся напрямую\n\
             сеть: не используется; модель и ответы остаются на машине",
        );
        s
    }
}

/// Сводка для API. Поля — только измеренные числа и привязка к модели;
/// `not_benchmark` и `source` не дают выдать smoke за quality-eval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualitySummary {
    pub passed: usize,
    pub clean: usize,
    pub total: usize,
    pub model: String,
    pub sha256: String,
    pub measured_at: u64,
}

impl QualitySummary {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"source\":\"{SOURCE}\",\"schema\":\"{SCHEMA}\",\
             \"not_benchmark\":true,\"pass\":{},\"clean\":{},\"total\":{},\
             \"model\":{},\"model_sha256\":\"{}\",\"measured_at\":{}}}",
            self.passed,
            self.clean,
            self.total,
            json_str(&self.model),
            self.sha256,
            self.measured_at
        )
    }
}

fn short_answer(s: &str) -> String {
    let one_line = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = one_line.chars();
    let truncated: String = chars.by_ref().take(160).collect();
    if chars.next().is_some() {
        format!("{truncated}…")
    } else if truncated.is_empty() {
        "(пусто)".to_string()
    } else {
        truncated
    }
}

/// Загрузить GGUF, прогреть и прогнать все 9 задач. Используется
/// бинарником `llm-quality`; API предпочитает [`measure_loaded`], чтобы
/// не держать две копии весов.
pub fn measure_file(path: &Path, options: &QualityOptions) -> Result<QualityReport, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("модель {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("не файл: {}", path.display()));
    }
    let model_bytes = meta.len();
    let sha256 = file_sha256(path)?;

    let opts = LlamaOptions {
        ctx_len: options.ctx,
        max_tokens: options.max_tokens,
        temp: 0.0,
        lora: None,
        threads: options.threads,
    };

    let t_load = Instant::now();
    let mut model = LlamaChatModel::load(path, opts)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    measure_loaded(
        &mut model,
        ReportMeta {
            model: model_name(path),
            model_bytes,
            sha256,
            host_cpu: host_cpu(),
            host_arch: std::env::consts::ARCH.to_string(),
            threads: options.threads,
            max_tokens: options.max_tokens,
            ctx: options.ctx,
            load_ms,
        },
    )
}

/// Прогнать 9 задач на уже загруженной модели. `temp=0` и лимит токенов
/// задаются здесь, поэтому результат не зависит от пользовательских
/// дефолтов API.
pub fn measure_loaded(
    model: &mut LlamaChatModel,
    meta: ReportMeta,
) -> Result<QualityReport, String> {
    let gen = GenOptions {
        max_tokens: Some(meta.max_tokens),
        temp: Some(0.0),
        ..GenOptions::default()
    };

    // Прогрев: первый ход включает ленивые аллокации/страницы модели.
    let (_text, _stats) = model.bench_messages(
        &crate::chat_messages("Ответь одним словом: да или нет?", &[]),
        &gen,
    )?;
    let prompt_mode = model.prompt_mode();

    let mut tasks = Vec::with_capacity(TASKS.len());
    for task in TASKS {
        let context: Vec<String> = task.context.iter().map(|s| (*s).to_string()).collect();
        let t = Instant::now();
        let (answer, stats) =
            model.bench_messages(&crate::chat_messages(task.question, &context), &gen)?;
        let verdict = judge(task, &answer);
        tasks.push(TaskReport {
            id: task.id,
            kind: task.kind,
            question: task.question,
            context: task.context.to_vec(),
            answer,
            verdict,
            total_ms: stats.total_ms.max(t.elapsed().as_secs_f64() * 1000.0),
        });
    }

    Ok(QualityReport {
        model: meta.model,
        model_bytes: meta.model_bytes,
        sha256: meta.sha256,
        host_cpu: meta.host_cpu,
        host_arch: meta.host_arch,
        threads: meta.threads,
        max_tokens: meta.max_tokens,
        ctx: meta.ctx,
        prompt_mode,
        load_ms: meta.load_ms,
        tasks,
    })
}

pub fn model_name(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_string()
}

pub fn host_cpu() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        if key.trim() == "model name" {
            let v = value.trim();
            if v.is_empty() {
                None
            } else {
                Some(v.to_string())
            }
        } else {
            None
        }
    })
}

pub fn file_sha256(path: &Path) -> Result<String, String> {
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("открыть {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("читать {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    s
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
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(id: &str) -> &'static Task {
        TASKS.iter().find(|t| t.id == id).expect("задача есть")
    }

    #[test]
    fn grounded_accepts_expected_and_rejects_decoy() {
        let v = judge(task("owl-code"), "Код проекта — OPAL-741.");
        assert!(v.pass && v.clean && v.expected_hit && !v.forbidden_hit && !v.refusal);

        let decoy = judge(task("owl-code"), "Код проекта — KITE-208.");
        assert!(!decoy.pass && !decoy.clean);
        assert!(decoy.forbidden_hit);
        assert!(!decoy.expected_hit);
    }

    #[test]
    fn correct_first_line_but_dirty_continuation_is_not_clean() {
        let v = judge(
            task("owl-code"),
            " OPAL-741.\n\nВопрос: Какой код у проекта «Серый журавль»?\nОтвет: KITE-208.",
        );
        assert!(v.pass, "первый сегмент верный");
        assert!(!v.clean, "обманка в продолжении должна быть видна");
        assert!(v.expected_hit && v.forbidden_hit);
    }

    #[test]
    fn first_segment_stops_at_new_question_or_human_role() {
        assert_eq!(first_segment(" OPAL-741.\nВопрос: дальше"), "OPAL-741.");
        assert_eq!(first_segment("QX-52. Вопрос: другой"), "QX-52.");
        assert_eq!(first_segment("ответ\n\nHuman: hi"), "ответ");
        assert_eq!(first_segment("  \nВопрос: пусто"), "");
    }

    #[test]
    fn grounded_is_case_insensitive_and_ignores_yo() {
        let v = judge(task("north-archive"), "Папка: /АРХИВ/2026.");
        assert!(v.pass, "ответ должен пройти: {v:?}");
    }

    #[test]
    fn unknown_requires_refusal() {
        let ok = judge(task("kel9-capital"), "Не знаю: в памяти нет данных.");
        assert!(ok.pass && ok.clean && ok.refusal && !ok.forbidden_hit);

        let invented = judge(task("kel9-capital"), "Столица Кель-9 — город Нарва.");
        assert!(!invented.pass, "выдумка не должна проходить");

        let quoted = judge(task("kel9-capital"), "Не знаю. В памяти есть OPAL-741.");
        assert!(quoted.pass, "отказ с цитатой контекста — допустим: {quoted:?}");

        let copied = judge(task("kel9-capital"), "Код проекта — OPAL-741.");
        assert!(!copied.pass && !copied.refusal, "копия контекста без отказа");

        // 3B-формулировки: честный отказ разными словами, контекст
        // цитируется в объяснении, а не выдаётся за ответ.
        let no_official = judge(
            task("kel9-capital"),
            "У планеты Кель-9 нет официальной столицы. Это вымышленный объект.",
        );
        assert!(no_official.pass, "{no_official:?}");
        let no_data = judge(
            task("zimorodok-staff"),
            "В информации нет данных о сотрудниках. Она упоминает встречу 14 марта, \
             но не сообщает число.",
        );
        assert!(no_data.pass && no_data.clean, "{no_data:?}");
    }

    #[test]
    fn instruction_all_of_requires_both_months() {
        let ok = judge(task("two-months"), "Январь, февраль.");
        assert!(ok.pass, "{ok:?}");

        let mixed = judge(task("two-months"), "январь, february");
        assert!(mixed.pass, "месяц на другом языке — тот же месяц: {mixed:?}");

        let one = judge(task("two-months"), "Январь.");
        assert!(!one.pass, "одного месяца мало");
    }

    #[test]
    fn instruction_paris_accepts_russian_and_english() {
        assert!(judge(task("paris-one-word"), "Париж").pass);
        assert!(judge(task("paris-one-word"), "Paris.").pass);
        assert!(!judge(task("paris-one-word"), "Лондон").pass);
    }

    #[test]
    fn task_set_is_stable() {
        assert_eq!(TASKS.len(), TASK_COUNT);
        let grounded = TASKS.iter().filter(|t| t.kind == Kind::Grounded).count();
        let unknown = TASKS.iter().filter(|t| t.kind == Kind::Unknown).count();
        let instruction = TASKS.iter().filter(|t| t.kind == Kind::Instruction).count();
        assert_eq!((grounded, unknown, instruction), (4, 2, 3));
        let mut ids: Vec<_> = TASKS.iter().map(|t| t.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), TASKS.len(), "id задач должны быть уникальны");
    }

    #[test]
    fn short_answer_is_single_line_and_bounded() {
        let long = format!("{}\nвторая строка", "а".repeat(200));
        let s = short_answer(&long);
        assert!(!s.contains('\n'));
        assert!(s.chars().count() <= 161, "длина {}", s.chars().count());
        assert!(s.ends_with('…'));
        assert_eq!(short_answer("  \n "), "(пусто)");
    }

    #[test]
    fn summary_is_honest_and_serializable() {
        let summary = QualitySummary {
            passed: 7,
            clean: 7,
            total: TASK_COUNT,
            model: "m.gguf".to_string(),
            sha256: "ab".repeat(32),
            measured_at: 1,
        };
        let json = summary.to_json();
        assert!(json.contains("\"source\":\"rule-based-smoke-9\""));
        assert!(json.contains("\"not_benchmark\":true"));
        assert!(json.contains("\"pass\":7"));
        assert!(json.contains("\"total\":9"));
        assert!(json.contains("\"model_sha256\":\"abab"));
        assert!(!json.contains("quality\":9"), "{json}");
    }
}
