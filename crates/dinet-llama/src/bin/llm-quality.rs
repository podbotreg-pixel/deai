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
//! три узких свойства на фиксированном наборе из 9 задач; подробности и
//! ограничения — в [`dinet_llama::quality`]. Генерация детерминированная
//! (`temp=0`), сеть не используется, модель и ответы остаются на машине.

use std::path::PathBuf;

use dinet_llama::quality::{
    self, QualityOptions, DEFAULT_CTX, DEFAULT_MAX_TOKENS, DEFAULT_THREADS,
};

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
    let report = quality::measure_file(
        &args.model,
        &QualityOptions {
            threads: args.threads,
            max_tokens: args.max_tokens,
            ctx: args.ctx,
        },
    )?;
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
}
