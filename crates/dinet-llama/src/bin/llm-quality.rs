//! llm-quality — маленький rule-based smoke качества локальной GGUF-модели.
//!
//! ```text
//! cargo run --release -p dinet-llama --bin llm-quality -- \
//!     --model /path/model.gguf
//! cargo run --release -p dinet-llama --bin llm-quality -- \
//!     --model /path/model.gguf --json --out quality.json
//! ```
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

use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

use dinet_crypto::Sha256;
use dinet_llama::{LlamaChatModel, LlamaOptions};

const SCHEMA: &str = "dinet-llm-quality/v0";
const DEFAULT_THREADS: usize = 2;
const DEFAULT_MAX_TOKENS: usize = 64;
const DEFAULT_CTX: u32 = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Grounded,
    Unknown,
    Instruction,
}

impl Kind {
    fn as_str(self) -> &'static str {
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
struct Task {
    id: &'static str,
    kind: Kind,
    question: &'static str,
    context: &'static [&'static str],
    expect_any: &'static [&'static str],
    expect_groups: &'static [&'static [&'static str]],
    forbid_any: &'static [&'static str],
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
struct Verdict {
    pass: bool,
    clean: bool,
    expected_hit: bool,
    forbidden_hit: bool,
    refusal: bool,
}

fn normalize(s: &str) -> String {
    s.to_lowercase().replace('ё', "е")
}

/// Первый смысловой сегмент ответа: до новой строки или до нового
/// «Вопрос:»/«Human:»/«Assistant:». Модель без chat-template часто
/// продолжает промпт — оцениваем то, что она ответила СРАЗУ.
fn first_segment(s: &str) -> &str {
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

fn judge(task: &Task, raw_answer: &str) -> Verdict {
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

struct Args {
    model: PathBuf,
    threads: usize,
    max_tokens: usize,
    ctx: u32,
    json: bool,
    out: Option<PathBuf>,
}

enum Parsed {
    Help,
    Run(Args),
}

struct TaskReport {
    id: &'static str,
    kind: Kind,
    question: &'static str,
    context: Vec<&'static str>,
    answer: String,
    verdict: Verdict,
    total_ms: f64,
}

struct Report {
    model: String,
    model_bytes: u64,
    sha256: String,
    host_cpu: Option<String>,
    host_arch: String,
    threads: usize,
    max_tokens: usize,
    ctx: u32,
    /// Формат промпта, которым реально отвечала модель.
    prompt_mode: &'static str,
    load_ms: f64,
    tasks: Vec<TaskReport>,
}

impl Report {
    /// (сколько прошло проверку, сколько чистых, всего) для вида задач.
    fn counts(&self, kind: Kind) -> (usize, usize, usize) {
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

    fn rule_pass(&self) -> (usize, usize, usize) {
        let passed = self.tasks.iter().filter(|t| t.verdict.pass).count();
        let clean = self.tasks.iter().filter(|t| t.verdict.clean).count();
        (passed, clean, self.tasks.len())
    }

    fn to_json(&self) -> String {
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

    fn to_text(&self) -> String {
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

fn main() {
    let parsed = match parse_args(std::env::args().skip(1)) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            eprintln!("см. --help");
            std::process::exit(2);
        }
    };
    let args = match parsed {
        Parsed::Help => {
            print_help();
            return;
        }
        Parsed::Run(a) => a,
    };
    if let Err(e) = run(&args) {
        eprintln!("llm-quality: {e}");
        std::process::exit(1);
    }
}

fn run(args: &Args) -> Result<(), String> {
    let meta = std::fs::metadata(&args.model)
        .map_err(|e| format!("модель {}: {e}", args.model.display()))?;
    if !meta.is_file() {
        return Err(format!("не файл: {}", args.model.display()));
    }
    let model_bytes = meta.len();
    let sha256 = file_sha256(&args.model)?;

    let opts = LlamaOptions {
        ctx_len: args.ctx,
        max_tokens: args.max_tokens,
        temp: 0.0,
        lora: None,
        threads: args.threads,
    };

    let t_load = Instant::now();
    let mut model = LlamaChatModel::load(&args.model, opts.clone())?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // Прогрев: первый ход включает ленивые аллокации/страницы модели.
    let (_text, _stats) = model.bench_chat("Ответь одним словом: да или нет?", &[])?;
    let prompt_mode = model.prompt_mode();

    let mut tasks = Vec::with_capacity(TASKS.len());
    for task in TASKS {
        let context: Vec<String> = task.context.iter().map(|s| (*s).to_string()).collect();
        let t = Instant::now();
        let (answer, stats) = model.bench_chat(task.question, &context)?;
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

    let report = Report {
        model: model_name(&args.model),
        model_bytes,
        sha256,
        host_cpu: host_cpu(),
        host_arch: std::env::consts::ARCH.to_string(),
        threads: args.threads,
        max_tokens: args.max_tokens,
        ctx: args.ctx,
        prompt_mode,
        load_ms,
        tasks,
    };
    let json = report.to_json();
    let text = report.to_text();

    let wrote = args.out.is_some();
    if let Some(path) = args.out.as_deref() {
        if let Err(e) = std::fs::write(path, &json) {
            return Err(format!("не удалось записать {}: {e}", path.display()));
        }
        if !args.json {
            println!("{text}");
            println!("JSON: {}", path.display());
        }
    }
    if args.json {
        print!("{json}");
    } else if !wrote {
        println!("{text}");
    }
    Ok(())
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Parsed, String> {
    let mut model: Option<PathBuf> = None;
    let mut threads = DEFAULT_THREADS;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut ctx = DEFAULT_CTX;
    let mut json = false;
    let mut out: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                let p = args.next().ok_or("--model требует путь")?;
                model = Some(PathBuf::from(p));
            }
            "--threads" => {
                let v = args.next().ok_or("--threads требует число")?;
                threads = v
                    .parse()
                    .map_err(|_| format!("--threads: не число: {v}"))?;
            }
            "--max-tokens" => {
                let v = args.next().ok_or("--max-tokens требует число")?;
                max_tokens = v
                    .parse()
                    .map_err(|_| format!("--max-tokens: не число: {v}"))?;
            }
            "--ctx" => {
                let v = args.next().ok_or("--ctx требует число")?;
                ctx = v.parse().map_err(|_| format!("--ctx: не число: {v}"))?;
            }
            "--json" => json = true,
            "--out" => {
                let p = args.next().ok_or("--out требует путь")?;
                out = Some(PathBuf::from(p));
            }
            "-h" | "--help" => return Ok(Parsed::Help),
            other => return Err(format!("неизвестный аргумент: {other}")),
        }
    }

    let model = model.ok_or("--model обязателен")?;
    if !(1..=256).contains(&threads) {
        return Err("--threads: допустимо 1..=256".into());
    }
    if !(1..=512).contains(&max_tokens) {
        return Err("--max-tokens: допустимо 1..=512".into());
    }
    if !(128..=8192).contains(&ctx) {
        return Err("--ctx: допустимо 128..=8192".into());
    }
    Ok(Parsed::Run(Args { model, threads, max_tokens, ctx, json, out }))
}

fn print_help() {
    println!(
        "DI-NET llm-quality v0\n\
         \n\
         Использование:\n\
           llm-quality --model PATH [--threads N] [--max-tokens N] [--ctx N] \
         [--json] [--out PATH]\n\
         \n\
         --model PATH     локальный GGUF-файл (обязателен)\n\
         --threads N      потоков инференса (по умолчанию {DEFAULT_THREADS})\n\
         --max-tokens N   максимум новых токенов на задачу (по умолчанию {DEFAULT_MAX_TOKENS})\n\
         --ctx N          размер контекста (по умолчанию {DEFAULT_CTX})\n\
         --json           только машинный JSON в stdout\n\
         --out PATH       записать JSON в файл\n\
         -h, --help       эта справка\n\
         \n\
         9 фиксированных задач: grounded-контекст, честное «не знаю»,\n\
         простые инструкции. Детерминированно (temp=0), без сети.\n\
         Это smoke, а не бенчмарк общей LLM."
    );
}

fn model_name(path: &std::path::Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_string()
}

fn host_cpu() -> Option<String> {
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

fn file_sha256(path: &std::path::Path) -> Result<String, String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn task(id: &str) -> &'static Task {
        TASKS.iter().find(|t| t.id == id).expect("задача есть")
    }

    fn args_of(v: &[&str]) -> Result<Parsed, String> {
        parse_args(v.iter().map(|s| s.to_string()))
    }

    fn run_args(v: &[&str]) -> Args {
        match args_of(v).expect("аргументы валидны") {
            Parsed::Run(a) => a,
            Parsed::Help => panic!("ожидался Run"),
        }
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
        assert_eq!(TASKS.len(), 9);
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
    fn defaults_are_stable() {
        let a = run_args(&["--model", "/tmp/x.gguf"]);
        assert_eq!(a.model, PathBuf::from("/tmp/x.gguf"));
        assert_eq!(a.threads, DEFAULT_THREADS);
        assert_eq!(a.max_tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(a.ctx, DEFAULT_CTX);
        assert!(!a.json);
        assert!(a.out.is_none());
    }

    #[test]
    fn flags_are_parsed() {
        let a = run_args(&[
            "--model", "/tmp/x.gguf", "--threads", "4", "--max-tokens", "32",
            "--ctx", "2048", "--json", "--out", "/tmp/q.json",
        ]);
        assert_eq!(a.threads, 4);
        assert_eq!(a.max_tokens, 32);
        assert_eq!(a.ctx, 2048);
        assert!(a.json);
        assert_eq!(a.out, Some(PathBuf::from("/tmp/q.json")));
    }

    #[test]
    fn help_and_errors() {
        assert!(matches!(args_of(&["--help"]), Ok(Parsed::Help)));
        assert!(args_of(&[]).is_err(), "без --model должно падать");
        assert!(args_of(&["--model"]).is_err(), "--model без пути");
        assert!(args_of(&["--model", "/tmp/x", "--bogus"]).is_err());
        assert!(args_of(&["--model", "/tmp/x", "--threads", "0"]).is_err());
        assert!(args_of(&["--model", "/tmp/x", "--max-tokens", "513"]).is_err());
        assert!(args_of(&["--model", "/tmp/x", "--ctx", "64"]).is_err());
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
}
