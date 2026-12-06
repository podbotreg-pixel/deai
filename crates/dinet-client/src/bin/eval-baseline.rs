//! Публичный eval baseline v0: одна команда, фиксированные сиды, без сети.
//!
//! ```text
//! cargo run -p dinet-client --bin eval-baseline
//! cargo run -p dinet-client --bin eval-baseline -- --json
//! cargo run -p dinet-client --bin eval-baseline -- --out eval.json
//! ```
//!
//! Считает toy-точность до/после локального обучения и RAG hit@1/hit@3/MRR.
//! Это baseline полигона, а не бенчмарк общей LLM; ограничения — в
//! `MODEL_CARD.md`.

use dinet_client::eval;

fn main() {
    let mut json_only = false;
    let mut out: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json_only = true,
            "--out" => {
                let Some(path) = args.next() else {
                    eprintln!("--out требует путь");
                    std::process::exit(2);
                };
                out = Some(path);
            }
            "-h" | "--help" => {
                print_help();
                return;
            }
            other => {
                eprintln!("неизвестный аргумент: {other}");
                print_help();
                std::process::exit(2);
            }
        }
    }

    let baseline = eval::run();
    let json = eval::to_json(&baseline);
    let wrote = out.is_some();
    if let Some(path) = out.as_deref() {
        if let Err(e) = std::fs::write(path, &json) {
            eprintln!("не удалось записать {path}: {e}");
            std::process::exit(1);
        }
        if !json_only {
            println!("{}", eval::to_text(&baseline));
            println!("JSON: {path}");
        }
    }
    if json_only {
        print!("{json}");
    } else if !wrote {
        println!("{}", eval::to_text(&baseline));
    }
}

fn print_help() {
    println!(
        "DI-NET eval baseline v0 ({})\n\
         \n\
         Использование:\n\
           eval-baseline [--json] [--out PATH]\n\
         \n\
         --json       только машинный JSON в stdout\n\
         --out PATH   записать JSON в файл\n\
         -h, --help   эта справка\n\
         \n\
         Детерминированно; сеть не используется; персональных данных нет.",
        eval::MODEL
    );
}
