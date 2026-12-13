//! Бин `dinet-openai`: поднять локальный OpenAI-совместимый API.
//!
//! По умолчанию — toy-режим без модели; для AI-кодинга:
//! `dinet-openai --model ~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf`.
//! Слушает только loopback; сеть роя не используется.

use dinet_chat::ToyChatModel;
use dinet_llama::{LlamaChatModel, LlamaOptions};
use dinet_openai::{serve, validate_listen, Backend, Config, Shared};
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::Instant;

const DEFAULT_LISTEN: &str = "127.0.0.1:8787";
const DEFAULT_CTX: u32 = 2048;
const DEFAULT_MAX_TOKENS: usize = 128;
const DEFAULT_TEMP: f32 = 0.2;
const DEFAULT_SWARM_TIMEOUT_MS: u64 = 15_000;
const DEFAULT_SWARM_LISTEN: &str = "/ip4/127.0.0.1/tcp/0";

struct Args {
    model: Option<PathBuf>,
    model_name: Option<String>,
    listen: String,
    threads: usize,
    ctx: u32,
    max_tokens: usize,
    temp: f32,
    token: Option<String>,
    swarm: bool,
    swarm_serve: bool,
    rep_gossip: bool,
    swarm_listen: String,
    swarm_peers: Vec<String>,
    swarm_timeout_ms: u64,
    swarm_select: String,
    swarm_tries: usize,
    swarm_seed: PathBuf,
    help: bool,
}

fn default_swarm_seed() -> PathBuf {
    if let Ok(dir) = std::env::var("XDG_DATA_HOME") {
        if !dir.is_empty() {
            return PathBuf::from(dir).join("dinet/openai-swarm.seed");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".local/share/dinet/openai-swarm.seed");
        }
    }
    PathBuf::from("dinet-openai-swarm.seed")
}

impl Default for Args {
    fn default() -> Self {
        Args {
            model: None,
            model_name: None,
            listen: DEFAULT_LISTEN.to_string(),
            threads: 2,
            ctx: DEFAULT_CTX,
            max_tokens: DEFAULT_MAX_TOKENS,
            temp: DEFAULT_TEMP,
            token: None,
            swarm: false,
            swarm_serve: false,
            rep_gossip: false,
            swarm_listen: DEFAULT_SWARM_LISTEN.to_string(),
            swarm_peers: Vec::new(),
            swarm_timeout_ms: DEFAULT_SWARM_TIMEOUT_MS,
            swarm_select: "broadcast".to_string(),
            swarm_tries: 2,
            swarm_seed: default_swarm_seed(),
            help: false,
        }
    }
}

fn usage() -> &'static str {
    "DI-NET OpenAI-совместимый API v2f (локально, loopback)\n\
     \n\
     Использование:\n\
       dinet-openai [--model PATH.gguf] [--model-name NAME] [опции]\n\
     \n\
     Опции:\n\
       --model PATH        GGUF-модель llama.cpp; без него — toy-режим\n\
       --model-name NAME   id модели в /v1/models (по умолчанию имя файла)\n\
       --listen ADDR       адрес, только loopback (по умолчанию 127.0.0.1:8787)\n\
       --threads N         потоков инференса, 1..256 (2)\n\
       --ctx N             контекст, 128..8192 (2048)\n\
       --max-tokens N      дефолтный лимит ответа, 1..ctx-4 (128)\n\
       --temp F            дефолтная температура, 0..2 (0.2)\n\
       --token TOKEN       локальный bearer-токен (или DINET_OPENAI_TOKEN)\n\
     \n\
     Рой (нужна сборка с --features p2p; оба согласия по умолчанию выключены):\n\
       --swarm             спрашивать рой до локальной модели (fallback локальный)\n\
       --swarm-serve       обслуживать чужие InferAsk своей моделью (compute-вклад)\n\
       --swarm-select MODE broadcast (первый ответивший) | reputation (по локальной\n\
                           подписанной репутации; известных нет — одна разведка)\n\
       --swarm-tries N     сколько известных узлов перебрать в reputation, 1..4 (2)\n\
       --rep-gossip        обмениваться подписанными снапшотами наблюдений\n\
                           (канал 13, нужен --swarm; по умолчанию выкл)\n\
       --swarm-listen ADDR мост: ip:порт или multiaddr (/ip4/127.0.0.1/tcp/0)\n\
       --swarm-peer ADDR   явный сосед, можно повторять (mDNS тоже работает)\n\
       --swarm-timeout-ms N ожидание ответа роя, 100..600000 (15000)\n\
       --swarm-seed PATH   ключ узла (~/.local/share/dinet/openai-swarm.seed)\n\
       -h, --help          эта справка\n\
     \n\
     Маршруты: GET /v1/models, POST /v1/chat/completions (stream=true — SSE,\n\
     tools/tool_calls — промпт-протокол, исполняет клиент),\n\
     POST /v1/completions (stream, suffix/FIM — если модель умеет).\n\
     \n\
     Пример:\n\
       dinet-openai --model ~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf\n\
       curl http://127.0.0.1:8787/v1/models\n\
       curl http://127.0.0.1:8787/v1/chat/completions \\\n\
         -H 'Content-Type: application/json' \\\n\
         -d '{\"model\":\"qwen2.5-1.5b-instruct-q4_k_m\",\"messages\":[{\"role\":\"user\",\"content\":\"привет\"}],\"stream\":true}'"
}

fn main() {
    let mut args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("dinet-openai: {e}");
            eprintln!("{}", usage());
            std::process::exit(2);
        }
    };
    if args.help {
        println!("{}", usage());
        return;
    }
    if args.token.is_none() {
        args.token = std::env::var("DINET_OPENAI_TOKEN")
            .ok()
            .filter(|s| !s.is_empty());
    }
    if let Err(e) = run(args) {
        eprintln!("dinet-openai: {e}");
        std::process::exit(1);
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => {
                args.model = Some(PathBuf::from(
                    it.next().ok_or("--model: нет значения")?,
                ));
            }
            "--model-name" => {
                args.model_name = Some(it.next().ok_or("--model-name: нет значения")?);
            }
            "--listen" => {
                args.listen = it.next().ok_or("--listen: нет значения")?;
            }
            "--threads" => {
                args.threads = it
                    .next()
                    .ok_or("--threads: нет значения")?
                    .parse()
                    .map_err(|e| format!("--threads: {e}"))?;
            }
            "--ctx" => {
                args.ctx = it
                    .next()
                    .ok_or("--ctx: нет значения")?
                    .parse()
                    .map_err(|e| format!("--ctx: {e}"))?;
            }
            "--max-tokens" => {
                args.max_tokens = it
                    .next()
                    .ok_or("--max-tokens: нет значения")?
                    .parse()
                    .map_err(|e| format!("--max-tokens: {e}"))?;
            }
            "--temp" => {
                args.temp = it
                    .next()
                    .ok_or("--temp: нет значения")?
                    .parse()
                    .map_err(|e| format!("--temp: {e}"))?;
            }
            "--token" => {
                let token = it.next().ok_or("--token: нет значения")?;
                if token.is_empty() {
                    return Err("--token: пустой токен".to_string());
                }
                args.token = Some(token);
            }
            "--swarm" => args.swarm = true,
            "--swarm-serve" => args.swarm_serve = true,
            "--rep-gossip" => args.rep_gossip = true,
            "--swarm-listen" => {
                args.swarm_listen = it.next().ok_or("--swarm-listen: нет значения")?;
            }
            "--swarm-peer" => {
                let peer = it.next().ok_or("--swarm-peer: нет значения")?;
                if peer.trim().is_empty() {
                    return Err("--swarm-peer: пустой адрес".to_string());
                }
                args.swarm_peers.push(peer);
            }
            "--swarm-timeout-ms" => {
                args.swarm_timeout_ms = it
                    .next()
                    .ok_or("--swarm-timeout-ms: нет значения")?
                    .parse()
                    .map_err(|e| format!("--swarm-timeout-ms: {e}"))?;
            }
            "--swarm-select" => {
                args.swarm_select = it.next().ok_or("--swarm-select: нет значения")?;
            }
            "--swarm-tries" => {
                args.swarm_tries = it
                    .next()
                    .ok_or("--swarm-tries: нет значения")?
                    .parse()
                    .map_err(|e| format!("--swarm-tries: {e}"))?;
            }
            "--swarm-seed" => {
                args.swarm_seed =
                    PathBuf::from(it.next().ok_or("--swarm-seed: нет значения")?);
            }
            "-h" | "--help" => args.help = true,
            other => return Err(format!("неизвестный аргумент {other:?}; см. --help")),
        }
    }
    if !(1..=256).contains(&args.threads) {
        return Err("--threads: допустимо 1..256".to_string());
    }
    if !(128..=8192).contains(&args.ctx) {
        return Err("--ctx: допустимо 128..8192".to_string());
    }
    if args.max_tokens == 0 || args.max_tokens > args.ctx.saturating_sub(4) as usize {
        return Err(format!(
            "--max-tokens: допустимо 1..{} (ctx-4)",
            args.ctx.saturating_sub(4)
        ));
    }
    if !(0.0..=2.0).contains(&args.temp) {
        return Err("--temp: допустимо 0..2".to_string());
    }
    if let Some(name) = &args.model_name {
        if name.is_empty() {
            return Err("--model-name: пустое имя".to_string());
        }
    }
    if !(100..=600_000).contains(&args.swarm_timeout_ms) {
        return Err("--swarm-timeout-ms: допустимо 100..600000".to_string());
    }
    if !matches!(args.swarm_select.as_str(), "broadcast" | "reputation") {
        return Err(format!(
            "--swarm-select {:?}: доступны broadcast/reputation",
            args.swarm_select
        ));
    }
    if !(1..=4).contains(&args.swarm_tries) {
        return Err("--swarm-tries: допустимо 1..4".to_string());
    }
    if args.rep_gossip && !args.swarm {
        return Err("--rep-gossip: требует явного --swarm".to_string());
    }
    Ok(args)
}

fn run(args: Args) -> Result<(), String> {
    let addr = validate_listen(&args.listen)?;
    let model_name = match (&args.model, &args.model_name) {
        (Some(_), Some(name)) => name.clone(),
        (Some(path), None) => path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dinet-local")
            .to_string(),
        (None, Some(name)) => name.clone(),
        (None, None) => "toy-v0".to_string(),
    };

    let backend = if let Some(path) = &args.model {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("GGUF {}: {e}", path.display()))?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(format!("GGUF {}: не файл или пуст", path.display()));
        }
        let opts = LlamaOptions {
            ctx_len: args.ctx,
            max_tokens: args.max_tokens,
            temp: args.temp,
            lora: None,
            threads: args.threads,
        };
        let started = Instant::now();
        let model = LlamaChatModel::load(path, opts)
            .map_err(|e| format!("GGUF {}: {e}", path.display()))?;
        eprintln!(
            "[openai] модель: {} · {:.1} МиБ · загрузка {:.0} мс · промпт {}",
            path.display(),
            meta.len() as f64 / (1024.0 * 1024.0),
            started.elapsed().as_secs_f64() * 1000.0,
            model.prompt_mode()
        );
        Backend::Llama(Box::new(model))
    } else {
        eprintln!(
            "[openai] toy-режим: ответы шаблонные; для AI-кодинга укажите --model PATH.gguf"
        );
        Backend::Toy(ToyChatModel::default())
    };

    let cfg = Config {
        model_name: model_name.clone(),
        token: args.token.clone(),
        max_tokens_cap: args.ctx.saturating_sub(4) as usize,
    };

    #[cfg(not(feature = "p2p"))]
    if args.swarm || args.swarm_serve {
        return Err(
            "рой не собран: пересоберите с --features p2p \
             (cargo build -p dinet-openai --features p2p)"
                .to_string(),
        );
    }

    #[cfg(feature = "p2p")]
    let shared = if args.swarm || args.swarm_serve {
        use dinet_openai::swarm::{SwarmHandle, SwarmOptions};
        use std::sync::{Arc, Mutex};
        let backend = Arc::new(Mutex::new(backend));
        let opts = SwarmOptions {
            seed_path: args.swarm_seed.clone(),
            listen: args.swarm_listen.clone(),
            peers: args.swarm_peers.clone(),
            ask: args.swarm,
            serve: args.swarm_serve,
            rep_gossip: args.rep_gossip,
            select: dinet_openai::swarm::SelectMode::parse(&args.swarm_select)?,
            tries: args.swarm_tries,
            timeout: std::time::Duration::from_millis(args.swarm_timeout_ms),
        };
        let handle = SwarmHandle::start(
            opts,
            Arc::clone(&backend),
            model_name.clone(),
            cfg.max_tokens_cap,
        )?;
        eprintln!(
            "[openai] swarm: узел {} · мост {}",
            handle.short_id(),
            handle.listen_addr()
        );
        eprintln!(
            "[openai] swarm: запросы в рой {}; приём чужих запросов {}; выбор {}; \
             обмен наблюдениями {}",
            if args.swarm { "ВКЛ" } else { "выкл" },
            if args.swarm_serve { "ВКЛ" } else { "выкл" },
            match args.swarm_select.as_str() {
                "reputation" => format!("репутация (до {} узлов)", args.swarm_tries),
                _ => "broadcast (первый ответивший)".to_string(),
            },
            if args.rep_gossip { "ВКЛ" } else { "выкл" }
        );
        Shared::with_swarm(backend, cfg, handle)
    } else {
        Shared::new(backend, cfg)
    };
    #[cfg(not(feature = "p2p"))]
    let shared = Shared::new(backend, cfg);

    let listener = TcpListener::bind(addr)
        .map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!("[openai] DI-NET OpenAI API v2f: http://{addr}/v1");
    eprintln!(
        "[openai] модель: {model_name}; сеть: {}; приём роя: {}; loopback-only",
        if args.swarm { "swarm" } else { "off" },
        if args.swarm_serve { "on" } else { "off" }
    );
    if args.token.is_some() {
        eprintln!("[openai] bearer-токен включён (значение не печатается)");
    }
    serve(listener, shared).map_err(|e| format!("serve: {e}"))
}
