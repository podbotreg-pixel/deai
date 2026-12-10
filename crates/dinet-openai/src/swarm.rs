//! Рой для локального OpenAI-сервера (M5 v2b).
//!
//! `--swarm` — клиент: HTTP-запрос сначала летит кадром `InferAsk` в
//! `CH_INFER`, ответ ждёт `InferReply` в адресной теме. `--swarm-serve` —
//! отдельное явное согласие: узел принимает `InferAsk`, считает локальной
//! моделью и отвечает `InferReply`. Оба флага по умолчанию выключены;
//! если рой молчит, сервер считает локально (fallback), а не отдаёт 500.
//!
//! По проводу ходят только сообщения/промпт и параметры генерации. Ни
//! памяти, ни файлов, ни ключей в теле запроса нет; кадр подписан ключом
//! узла, мост проверяет подпись до очереди.
//!
//! v0: запрос broadcast всем, отвечает первый успевший. Дубликаты
//! `(sender, req_id)` на принимающей стороне отбрасываются, повторная
//! публикация после потери первого кадра не запускает вторую генерацию.

use crate::{Backend, SwarmAsk, SwarmOutcome, SwarmReply};
use dinet_crypto::Ed25519Signer;
use dinet_node::swarm::NodeId;
use dinet_node::transport::{Transport as _, CH_INFER};
use dinet_p2p::{signed_frame_bytes, GossipBridge, GossipLink};
use dinet_proto::{
    Frame, MsgType, Payload, MAX_INFER_ASK_PAYLOAD, MAX_INFER_REPLY_PAYLOAD,
};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Через сколько секунд тишины в `CH_INFER` повторно dial'ить явных соседей.
/// Нужно, когда сосед перезапустился: mDNS в части сетей выключен, а
/// первоначальный dial уже отработал.
const REDIAL_IDLE_SECS: u64 = 10;

/// Настройки роя на один процесс. `ask` и `serve` — раздельные согласия.
#[derive(Debug, Clone)]
pub struct SwarmOptions {
    /// Файл ed25519-seed (32 байта); создаётся с правами 0600.
    pub seed_path: PathBuf,
    /// Адрес моста: `ip:порт` или multiaddr (`/ip4/127.0.0.1/tcp/8788`).
    pub listen: String,
    /// Явные адреса соседей (`ip:порт` / multiaddr); mDNS тоже работает.
    pub peers: Vec<String>,
    /// Спрашивать рой (`--swarm`).
    pub ask: bool,
    /// Обслуживать чужие запросы (`--swarm-serve`).
    pub serve: bool,
    /// Полное ожидание ответа, включая повторную публикацию.
    pub timeout: Duration,
}

/// Ручка живого роя. Потоки держат только свои копии каналов и флагов,
/// поэтому ручку можно класть в `Arc<Shared>` и использовать из HTTP-нитей.
pub struct SwarmHandle {
    seed: [u8; 32],
    me: NodeId,
    ask: bool,
    serve: bool,
    listen_addr: String,
    out_tx: mpsc::Sender<OutFrame>,
    waiters: Arc<Mutex<HashMap<[u8; 16], mpsc::Sender<RemoteReply>>>>,
    timeout: Duration,
    counter: AtomicU64,
    stop: Arc<AtomicBool>,
}

/// Кадр на публикацию: `to = None` — broadcast, `Some` — адресная тема.
struct OutFrame {
    to: Option<NodeId>,
    bytes: Vec<u8>,
}

struct RemoteReply {
    reply: Result<SwarmReply, String>,
    sender: [u8; 32],
}

/// Всё, что нужно responder'у одного запроса.
struct ResponderCtx {
    backend: Arc<Mutex<Backend>>,
    out_tx: mpsc::Sender<OutFrame>,
    seed: [u8; 32],
    model_name: String,
    max_tokens_cap: usize,
}

impl SwarmHandle {
    /// Поднять мост и сетевые нити. BLOCKS до готовности listen-адреса
    /// (мост ждёт его ≤5 с). `backend` — та же модель, что у HTTP-сервера.
    pub fn start(
        opts: SwarmOptions,
        backend: Arc<Mutex<Backend>>,
        model_name: String,
        max_tokens_cap: usize,
    ) -> Result<Arc<SwarmHandle>, String> {
        if !opts.ask && !opts.serve {
            return Err("swarm: нужен хотя бы --swarm или --swarm-serve".to_string());
        }
        let seed = dinet_crypto::load_or_create_seed(&opts.seed_path)?;
        let me = NodeId::from_pubkey(&Ed25519Signer::from_seed(&seed).pubkey());
        let bridge = GossipBridge::spawn_on(me, seed, &opts.listen)?;
        let listen_addr = bridge
            .addr
            .as_ref()
            .map(|a| a.to_string())
            .unwrap_or_else(|| opts.listen.clone());
        for peer in &opts.peers {
            bridge
                .dial_str(peer)
                .map_err(|e| format!("--swarm-peer {peer}: {e}"))?;
        }
        let collect_link = bridge.link();

        let stop = Arc::new(AtomicBool::new(false));
        let last_seen = Arc::new(AtomicU64::new(now_secs()));
        let waiters: Arc<Mutex<HashMap<[u8; 16], mpsc::Sender<RemoteReply>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let (out_tx, out_rx) = mpsc::channel::<OutFrame>();

        // Сетевой мост живёт в нити отправки: она же периодически повторяет
        // dial явных соседей, если в CH_INFER давно тихо.
        let peers = opts.peers.clone();
        std::thread::Builder::new()
            .name("dinet-swarm-send".to_string())
            .spawn({
                let stop = Arc::clone(&stop);
                let last_seen = Arc::clone(&last_seen);
                move || sender_loop(bridge, peers, out_rx, stop, last_seen)
            })
            .map_err(|e| format!("swarm: поток отправки: {e}"))?;

        let ctx = ResponderCtx {
            backend,
            out_tx: out_tx.clone(),
            seed,
            model_name,
            max_tokens_cap,
        };
        std::thread::Builder::new()
            .name("dinet-swarm-dispatch".to_string())
            .spawn({
                let waiters = Arc::clone(&waiters);
                let stop = Arc::clone(&stop);
                let last_seen = Arc::clone(&last_seen);
                let serve = opts.serve;
                move || dispatcher_loop(collect_link, waiters, ctx, serve, me, stop, last_seen)
            })
            .map_err(|e| format!("swarm: поток приёма: {e}"))?;

        Ok(Arc::new(SwarmHandle {
            seed,
            me,
            ask: opts.ask,
            serve: opts.serve,
            listen_addr,
            out_tx,
            waiters,
            timeout: opts.timeout,
            counter: AtomicU64::new(0),
            stop,
        }))
    }

    pub fn ask_enabled(&self) -> bool {
        self.ask
    }

    pub fn serve_enabled(&self) -> bool {
        self.serve
    }

    /// Фактический адрес слушателя (порт 0 → выбранный ОС).
    pub fn listen_addr(&self) -> &str {
        &self.listen_addr
    }

    /// Короткий адрес узла для журнала (не идентичность и не аккаунт).
    pub fn short_id(&self) -> String {
        short_peer(&self.me.0)
    }

    /// Спросить рой один раз (с повторной публикацией при потере кадра).
    /// `Err` — причина для локального fallback, не паника и не 500.
    pub fn ask(&self, ask: &SwarmAsk) -> Result<SwarmOutcome, String> {
        if !self.ask {
            return Err("рой не включён (--swarm)".to_string());
        }
        if self.stop.load(Ordering::Relaxed) {
            return Err("рой остановлен".to_string());
        }
        let body = ask.to_json();
        if body.len() > MAX_INFER_ASK_PAYLOAD {
            return Err(format!(
                "запрос роя {} Б больше лимита {MAX_INFER_ASK_PAYLOAD} Б",
                body.len()
            ));
        }
        let req_id = self.new_req_id();
        let frame = signed_frame_bytes(
            &Ed25519Signer::from_seed(&self.seed),
            MsgType::InferAsk,
            Payload::InferAsk { req_id, body: body.into_bytes() },
        )?;
        let (tx, rx) = mpsc::channel::<RemoteReply>();
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(req_id, tx);
        let result = self.exchange(&rx, frame);
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&req_id);
        result
    }

    fn exchange(
        &self,
        rx: &mpsc::Receiver<RemoteReply>,
        frame: Vec<u8>,
    ) -> Result<SwarmOutcome, String> {
        self.out_tx
            .send(OutFrame { to: None, bytes: frame.clone() })
            .map_err(|_| "сетевой поток роя остановлен".to_string())?;
        let deadline = Instant::now() + self.timeout;
        let retry_after = (self.timeout / 3).max(Duration::from_millis(50));
        let received = match rx.recv_timeout(retry_after) {
            Ok(r) => r,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Первый кадр мог потеряться до установления gossipsub-меша.
                // Тот же req_id: responder отбросит дубликат.
                let _ = self.out_tx.send(OutFrame { to: None, bytes: frame });
                let remaining = deadline
                    .saturating_duration_since(Instant::now())
                    .max(Duration::from_millis(50));
                match rx.recv_timeout(remaining) {
                    Ok(r) => r,
                    Err(_) => {
                        return Err(format!(
                            "рой не ответил за {} мс",
                            self.timeout.as_millis()
                        ))
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("канал ответа роя закрыт".to_string())
            }
        };
        let reply = received.reply?;
        Ok(SwarmOutcome {
            text: reply.text,
            stats: reply.stats,
            peer: short_peer(&received.sender),
            model: reply.model,
            backend: reply.backend,
        })
    }

    fn new_req_id(&self) -> [u8; 16] {
        let mut id = [0u8; 16];
        let mut random = false;
        if let Ok(seed) = dinet_crypto::random_seed() {
            id.copy_from_slice(&seed[..16]);
            random = true;
        }
        if !random {
            let n = self.counter.fetch_add(1, Ordering::Relaxed);
            let t = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            for (i, b) in id.iter_mut().enumerate() {
                *b = ((n >> (8 * (i % 8))) as u8) ^ ((t >> (8 * (i % 8))) as u8);
            }
        }
        // Счётчик поверх энтропии: даже при повторе seed/времени id разный.
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        for (i, b) in id.iter_mut().take(8).enumerate() {
            *b ^= (n >> (8 * i)) as u8;
        }
        id
    }
}

impl Drop for SwarmHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

/// Нить отправки: публикует кадры и при простое повторяет dial соседей.
fn sender_loop(
    bridge: GossipBridge,
    peers: Vec<String>,
    rx: mpsc::Receiver<OutFrame>,
    stop: Arc<AtomicBool>,
    last_seen: Arc<AtomicU64>,
) {
    while !stop.load(Ordering::Relaxed) {
        if !peers.is_empty()
            && now_secs().saturating_sub(last_seen.load(Ordering::Relaxed))
                >= REDIAL_IDLE_SECS
        {
            for peer in &peers {
                let _ = bridge.dial_str(peer);
            }
            // Отмечаем попытку, чтобы не долбить dial каждые 50 мс.
            last_seen.store(now_secs(), Ordering::Relaxed);
        }
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(f) => bridge.send_frame(CH_INFER, f.to, f.bytes),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

/// Приём `CH_INFER`: ответы будят ожидающих, запросы уходят responder'ам.
#[allow(clippy::too_many_arguments)]
fn dispatcher_loop(
    mut link: GossipLink,
    waiters: Arc<Mutex<HashMap<[u8; 16], mpsc::Sender<RemoteReply>>>>,
    ctx: ResponderCtx,
    serve: bool,
    me: NodeId,
    stop: Arc<AtomicBool>,
    last_seen: Arc<AtomicU64>,
) {
    let mut seen: HashSet<([u8; 32], [u8; 16])> = HashSet::new();
    while !stop.load(Ordering::Relaxed) {
        for raw in link.collect(CH_INFER, me) {
            last_seen.store(now_secs(), Ordering::Relaxed);
            let Ok(frame) = Frame::decode(&raw) else {
                continue;
            };
            match frame.payload {
                Payload::InferReply { req_id, ok, body } => {
                    let waiter = waiters
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&req_id)
                        .cloned();
                    let Some(tx) = waiter else {
                        continue; // запрос уже истёк/ответил другой узел
                    };
                    let reply = if ok {
                        SwarmReply::parse(&body)
                    } else {
                        Err(crate::swarm_error_message(&body))
                    };
                    let _ = tx.send(RemoteReply { reply, sender: frame.sender });
                }
                Payload::InferAsk { req_id, body } => {
                    // Своё эхо не считаем; без --swarm-serve не отвечаем.
                    if !serve || frame.sender == me.0 {
                        continue;
                    }
                    let key = (frame.sender, req_id);
                    if !seen.insert(key) {
                        continue; // повторная публикация того же запроса
                    }
                    if seen.len() > 4096 {
                        // Память не растёт бесконечно; текущий ключ сохраняем.
                        seen.clear();
                        seen.insert(key);
                    }
                    let send = ctx.out_tx.clone();
                    let backend = Arc::clone(&ctx.backend);
                    let seed = ctx.seed;
                    let model_name = ctx.model_name.clone();
                    let cap = ctx.max_tokens_cap;
                    std::thread::Builder::new()
                        .name("dinet-swarm-reply".to_string())
                        .spawn(move || {
                            respond(
                                backend, send, seed, model_name, cap, frame.sender, req_id,
                                body,
                            )
                        })
                        .ok();
                }
                _ => {}
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Сгенерировать ответ локальной моделью и опубликовать `InferReply`
/// адресно запросившему. Ошибка модели — честный `ok=false`.
#[allow(clippy::too_many_arguments)]
fn respond(
    backend: Arc<Mutex<Backend>>,
    out_tx: mpsc::Sender<OutFrame>,
    seed: [u8; 32],
    model_name: String,
    max_tokens_cap: usize,
    to: [u8; 32],
    req_id: [u8; 16],
    body: Vec<u8>,
) {
    let reply = match SwarmAsk::parse(&body, max_tokens_cap) {
        Ok(ask) => {
            let (result, backend_name) = {
                let mut b = backend.lock().unwrap_or_else(|e| e.into_inner());
                let name = b.name();
                (b.complete_ask(&ask), name)
            };
            match result {
                Ok((text, stats)) => SwarmReply {
                    text,
                    backend: backend_name.to_string(),
                    model: model_name,
                    stats,
                },
                Err(e) => return send_error(out_tx, seed, to, req_id, &e),
            }
        }
        Err(e) => return send_error(out_tx, seed, to, req_id, &e),
    };
    let body = reply.to_json();
    if body.len() > MAX_INFER_REPLY_PAYLOAD {
        return send_error(
            out_tx,
            seed,
            to,
            req_id,
            &format!(
                "ответ роя {} Б больше лимита {MAX_INFER_REPLY_PAYLOAD} Б",
                body.len()
            ),
        );
    }
    publish_reply(out_tx, seed, to, req_id, true, body.into_bytes());
}

fn send_error(
    out_tx: mpsc::Sender<OutFrame>,
    seed: [u8; 32],
    to: [u8; 32],
    req_id: [u8; 16],
    message: &str,
) {
    eprintln!("[openai] swarm-serve: {message}");
    let body = format!("{{\"error\":{}}}", crate::json_str(message)).into_bytes();
    publish_reply(out_tx, seed, to, req_id, false, body);
}

fn publish_reply(
    out_tx: mpsc::Sender<OutFrame>,
    seed: [u8; 32],
    to: [u8; 32],
    req_id: [u8; 16],
    ok: bool,
    body: Vec<u8>,
) {
    let frame = signed_frame_bytes(
        &Ed25519Signer::from_seed(&seed),
        MsgType::InferReply,
        Payload::InferReply { req_id, ok, body },
    );
    match frame {
        Ok(bytes) => {
            let _ = out_tx.send(OutFrame {
                to: Some(NodeId::from_bytes(to)),
                bytes,
            });
        }
        Err(e) => eprintln!("[openai] swarm-serve: подпись ответа: {e}"),
    }
}

/// Короткий hex (первые 8 байт pubkey) — только для журнала/провенанса.
fn short_peer(pk: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(16);
    for b in &pk[..8] {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
