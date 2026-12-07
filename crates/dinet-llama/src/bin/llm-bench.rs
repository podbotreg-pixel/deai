//! llm-bench — воспроизводимый локальный замер llama.cpp:
//! загрузка модели, prefill, первый токен, decode tok/s.
//!
//! ```text
//! cargo run --release -p dinet-llama --bin llm-bench -- \
//!     --model /path/model.gguf
//! cargo run --release -p dinet-llama --bin llm-bench -- \
//!     --model /path/model.gguf --tokens 32 --threads 2 --runs 3 --json
//! ```
//!
//! Сеть не используется, модель никуда не уходит, телеметрии нет.
//! Цифры машинно-зависимы: сравнивать прогоны имеет смысл только на одном
//! хосте с одинаковыми `--threads`, сборкой и моделью (sha256 в отчёте).

use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

use dinet_crypto::Sha256;
use dinet_llama::{build_prompt, GenStats, LlamaChatModel, LlamaOptions};

const SCHEMA: &str = "dinet-llm-bench/v0";
const DEFAULT_PROMPT: &str = "Назови три преимущества локального ИИ.";
const DEFAULT_TOKENS: usize = 32;
const DEFAULT_THREADS: usize = 2;
const DEFAULT_RUNS: u32 = 3;

struct Args {
    model: PathBuf,
    tokens: usize,
    threads: usize,
    runs: u32,
    prompt: String,
    json: bool,
    out: Option<PathBuf>,
}

enum Parsed {
    Help,
    Run(Args),
}

#[derive(Debug, Clone, PartialEq)]
struct RunStats {
    prompt_tokens: usize,
    generated_tokens: usize,
    tokenize_ms: f64,
    prefill_ms: f64,
    decode_ms: f64,
    first_token_ms: f64,
    total_ms: f64,
}

impl From<GenStats> for RunStats {
    fn from(s: GenStats) -> Self {
        RunStats {
            prompt_tokens: s.prompt_tokens,
            generated_tokens: s.generated_tokens,
            tokenize_ms: s.tokenize_ms,
            prefill_ms: s.prefill_ms,
            decode_ms: s.decode_ms,
            first_token_ms: s.first_token_ms,
            total_ms: s.total_ms,
        }
    }
}

impl RunStats {
    fn prefill_tok_s(&self) -> f64 {
        rate(self.prompt_tokens, self.prefill_ms)
    }

    fn decode_tok_s(&self) -> f64 {
        rate(self.generated_tokens, self.decode_ms)
    }
}

fn rate(tokens: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        tokens as f64 * 1000.0 / ms
    }
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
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
        eprintln!("llm-bench: {e}");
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
        ctx_len: (args.tokens + 128).max(512) as u32,
        max_tokens: args.tokens,
        temp: 0.0,
        lora: None,
        threads: args.threads,
    };
    let prompt = build_prompt(&args.prompt, &[]);

    let t_load = Instant::now();
    let mut model = LlamaChatModel::load(&args.model, opts.clone())?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // Прогрев: первый ход включает ленивые аллокации/страницы модели.
    let (_text, _stats) = model.bench_turn(&prompt)?;

    let mut runs = Vec::with_capacity(args.runs as usize);
    for _ in 0..args.runs {
        let (_text, stats) = model.bench_turn(&prompt)?;
        runs.push(RunStats::from(stats));
    }

    let report = Report {
        model: model_name(&args.model),
        model_bytes,
        sha256,
        host_cpu: host_cpu(),
        host_arch: std::env::consts::ARCH.to_string(),
        threads: args.threads,
        ctx_len: opts.ctx_len,
        max_tokens: args.tokens,
        prompt: prompt.clone(),
        warmup_runs: 1,
        load_ms,
        runs,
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

struct Report {
    model: String,
    model_bytes: u64,
    sha256: String,
    host_cpu: Option<String>,
    host_arch: String,
    threads: usize,
    ctx_len: u32,
    max_tokens: usize,
    prompt: String,
    warmup_runs: u32,
    load_ms: f64,
    runs: Vec<RunStats>,
}

impl Report {
    fn median(&self) -> RunStats {
        let col = |f: fn(&RunStats) -> f64| median(&self.runs.iter().map(f).collect::<Vec<_>>());
        RunStats {
            prompt_tokens: self.runs.last().map_or(0, |r| r.prompt_tokens),
            generated_tokens: self.runs.last().map_or(0, |r| r.generated_tokens),
            tokenize_ms: col(|r| r.tokenize_ms),
            prefill_ms: col(|r| r.prefill_ms),
            decode_ms: col(|r| r.decode_ms),
            first_token_ms: col(|r| r.first_token_ms),
            total_ms: col(|r| r.total_ms),
        }
    }

    fn to_json(&self) -> String {
        let m = self.median();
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
        s.push_str(&format!("  \"threads\": {},\n", self.threads));
        s.push_str(&format!("  \"ctx_len\": {},\n", self.ctx_len));
        s.push_str(&format!("  \"max_tokens\": {},\n", self.max_tokens));
        s.push_str(&format!("  \"prompt\": {},\n", json_str(&self.prompt)));
        s.push_str(&format!("  \"warmup_runs\": {},\n", self.warmup_runs));
        s.push_str(&format!("  \"load_ms\": {:.3},\n", self.load_ms));
        s.push_str("  \"runs\": [\n");
        for (i, r) in self.runs.iter().enumerate() {
            s.push_str(&format!(
                "    {{\"prompt_tokens\": {}, \"generated_tokens\": {}, \
                 \"tokenize_ms\": {:.3}, \"prefill_ms\": {:.3}, \"decode_ms\": {:.3}, \
                 \"first_token_ms\": {:.3}, \"total_ms\": {:.3}, \
                 \"prefill_tok_s\": {:.2}, \"decode_tok_s\": {:.2}}}{}\n",
                r.prompt_tokens,
                r.generated_tokens,
                r.tokenize_ms,
                r.prefill_ms,
                r.decode_ms,
                r.first_token_ms,
                r.total_ms,
                r.prefill_tok_s(),
                r.decode_tok_s(),
                if i + 1 == self.runs.len() { "" } else { "," }
            ));
        }
        s.push_str("  ],\n");
        s.push_str(&format!(
            "  \"median\": {{\"tokenize_ms\": {:.3}, \"prefill_ms\": {:.3}, \
             \"prefill_tok_s\": {:.2}, \"first_token_ms\": {:.3}, \
             \"decode_ms\": {:.3}, \"decode_tok_s\": {:.2}, \"total_ms\": {:.3}}},\n",
            m.tokenize_ms,
            m.prefill_ms,
            m.prefill_tok_s(),
            m.first_token_ms,
            m.decode_ms,
            m.decode_tok_s(),
            m.total_ms
        ));
        s.push_str(
            "  \"privacy\": \"no network; model runs locally on this device\"\n",
        );
        s.push_str("}\n");
        s
    }

    fn to_text(&self) -> String {
        let m = self.median();
        let mib = self.model_bytes as f64 / (1024.0 * 1024.0);
        let cpu = self.host_cpu.as_deref().unwrap_or("unknown");
        let mut s = String::new();
        s.push_str(&format!("DI-NET llm-bench v0 ({})\n", self.model));
        s.push_str(&format!(
            "model: {:.1} MiB, sha256 {}, ctx {}, threads {}\n",
            mib,
            &self.sha256[..16],
            self.ctx_len,
            self.threads
        ));
        s.push_str(&format!("host : {cpu} ({})\n", self.host_arch));
        s.push_str(&format!(
            "load : {:.1} ms; warmup {}; замеров {}\n",
            self.load_ms,
            self.warmup_runs,
            self.runs.len()
        ));
        for (i, r) in self.runs.iter().enumerate() {
            s.push_str(&format!(
                "run {}: prefill {} tok / {:.2} ms ({:.1} tok/s), \
                 первый токен {:.1} ms, decode {} tok / {:.2} ms ({:.1} tok/s), \
                 всего {:.1} ms\n",
                i + 1,
                r.prompt_tokens,
                r.prefill_ms,
                r.prefill_tok_s(),
                r.first_token_ms,
                r.generated_tokens,
                r.decode_ms,
                r.decode_tok_s(),
                r.total_ms
            ));
        }
        s.push_str(&format!(
            "median: prefill {:.1} tok/s, первый токен {:.1} ms, decode {:.1} tok/s\n",
            m.prefill_tok_s(),
            m.first_token_ms,
            m.decode_tok_s()
        ));
        s.push_str("сеть: не используется; модель работает локально");
        s
    }
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Parsed, String> {
    let mut model: Option<PathBuf> = None;
    let mut tokens = DEFAULT_TOKENS;
    let mut threads = DEFAULT_THREADS;
    let mut runs = DEFAULT_RUNS;
    let mut prompt = DEFAULT_PROMPT.to_string();
    let mut json = false;
    let mut out: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                let p = args.next().ok_or("--model требует путь")?;
                model = Some(PathBuf::from(p));
            }
            "--tokens" => {
                let v = args.next().ok_or("--tokens требует число")?;
                tokens = v
                    .parse()
                    .map_err(|_| format!("--tokens: не число: {v}"))?;
            }
            "--threads" => {
                let v = args.next().ok_or("--threads требует число")?;
                threads = v
                    .parse()
                    .map_err(|_| format!("--threads: не число: {v}"))?;
            }
            "--runs" => {
                let v = args.next().ok_or("--runs требует число")?;
                runs = v.parse().map_err(|_| format!("--runs: не число: {v}"))?;
            }
            "--prompt" => {
                prompt = args.next().ok_or("--prompt требует текст")?;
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
    if !(1..=4096).contains(&tokens) {
        return Err("--tokens: допустимо 1..=4096".into());
    }
    if !(1..=256).contains(&threads) {
        return Err("--threads: допустимо 1..=256".into());
    }
    if !(1..=20).contains(&runs) {
        return Err("--runs: допустимо 1..=20".into());
    }
    if prompt.chars().count() > 2000 {
        return Err("--prompt: не длиннее 2000 символов".into());
    }
    Ok(Parsed::Run(Args { model, tokens, threads, runs, prompt, json, out }))
}

fn print_help() {
    println!(
        "DI-NET llm-bench v0\n\
         \n\
         Использование:\n\
           llm-bench --model PATH [--tokens N] [--threads N] [--runs N] \
         [--prompt TEXT] [--json] [--out PATH]\n\
         \n\
         --model PATH   локальный GGUF-файл (обязателен)\n\
         --tokens N     максимум новых токенов за ход (по умолчанию {DEFAULT_TOKENS})\n\
         --threads N    потоков инференса (по умолчанию {DEFAULT_THREADS})\n\
         --runs N       измеренных прогонов после прогрева (по умолчанию {DEFAULT_RUNS})\n\
         --prompt TEXT  вопрос для замера (по умолчанию синтетический)\n\
         --json         только машинный JSON в stdout\n\
         --out PATH     записать JSON в файл\n\
         -h, --help     эта справка\n\
         \n\
         Сеть не используется; модель работает локально; персональных данных нет."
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
    fn defaults_are_stable() {
        let a = run_args(&["--model", "/tmp/x.gguf"]);
        assert_eq!(a.model, PathBuf::from("/tmp/x.gguf"));
        assert_eq!(a.tokens, DEFAULT_TOKENS);
        assert_eq!(a.threads, DEFAULT_THREADS);
        assert_eq!(a.runs, DEFAULT_RUNS);
        assert!(!a.json);
        assert!(a.out.is_none());
    }

    #[test]
    fn flags_are_parsed() {
        let a = run_args(&[
            "--model", "/tmp/x.gguf", "--tokens", "8", "--threads", "4", "--runs", "2",
            "--prompt", "привет", "--json", "--out", "/tmp/o.json",
        ]);
        assert_eq!(a.tokens, 8);
        assert_eq!(a.threads, 4);
        assert_eq!(a.runs, 2);
        assert_eq!(a.prompt, "привет");
        assert!(a.json);
        assert_eq!(a.out, Some(PathBuf::from("/tmp/o.json")));
    }

    #[test]
    fn help_and_errors() {
        assert!(matches!(args_of(&["--help"]), Ok(Parsed::Help)));
        assert!(args_of(&[]).is_err(), "без --model должно падать");
        assert!(args_of(&["--model"]).is_err(), "--model без пути");
        assert!(args_of(&["--model", "/tmp/x", "--bogus"]).is_err());
        assert!(args_of(&["--model", "/tmp/x", "--tokens", "0"]).is_err());
        assert!(args_of(&["--model", "/tmp/x", "--runs", "21"]).is_err());
    }

    #[test]
    fn median_is_robust_to_order() {
        assert_eq!(median(&[]), 0.0);
        assert_eq!(median(&[3.0]), 3.0);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    #[test]
    fn json_escapes_and_has_schema() {
        let report = Report {
            model: "a\"b\\c".into(),
            model_bytes: 10,
            sha256: "ab".into(),
            host_cpu: None,
            host_arch: "x86_64".into(),
            threads: 2,
            ctx_len: 512,
            max_tokens: 8,
            prompt: "Вопрос:\nОтвет:".into(),
            warmup_runs: 1,
            load_ms: 1.0,
            runs: vec![RunStats {
                prompt_tokens: 2,
                generated_tokens: 1,
                tokenize_ms: 0.1,
                prefill_ms: 1.0,
                decode_ms: 2.0,
                first_token_ms: 3.0,
                total_ms: 4.0,
            }],
        };
        let j = report.to_json();
        assert!(j.starts_with('{') && j.ends_with("}\n"));
        assert!(j.contains(SCHEMA));
        assert!(j.contains("\"model\": \"a\\\"b\\\\c\""));
        assert!(j.contains("\\nОтвет:"));
        assert!(j.contains("\"median\""));
        assert!(j.contains("\"privacy\""));
    }
}
