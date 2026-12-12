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

use crate::{
    as_u64, json_str, parse_json, Backend, Json, SwarmAsk, SwarmOutcome, SwarmReply,
};
use dinet_crypto::{Ed25519Signer, Signer as _, Verifier as _};
use dinet_node::swarm::NodeId;
use dinet_node::transport::{Transport as _, CH_INFER};
use dinet_p2p::{signed_frame_bytes, GossipBridge, GossipLink};
use dinet_proto::{
    Frame, MsgType, Payload, MAX_INFER_ASK_PAYLOAD, MAX_INFER_REPLY_PAYLOAD,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Через сколько секунд тишины в `CH_INFER` повторно dial'ить явных соседей.
/// Нужно, когда сосед перезапустился: mDNS в части сетей выключен, а
/// первоначальный dial уже отработал.
const REDIAL_IDLE_SECS: u64 = 10;

/// Как выбирать получателя запроса при `--swarm`.
///
/// * `broadcast` — как в v2b: кадр всем, отвечает первый успевший;
/// * `reputation` — адресно лучшему известному узлу по локальным
///   наблюдениям; при молчании — следующему, затем broadcast-разведка
///   (если известных узлов нет) и локальный fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectMode {
    Broadcast,
    Reputation,
}

impl SelectMode {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            SelectMode::Broadcast => "broadcast",
            SelectMode::Reputation => "reputation",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "broadcast" => Ok(SelectMode::Broadcast),
            "reputation" => Ok(SelectMode::Reputation),
            other => Err(format!(
                "выбор узла {other:?}: доступны broadcast/reputation"
            )),
        }
    }
}

/// Локальное наблюдение за узлом-сервером. Это НЕ оценка качества модели:
/// только «ответил ли этот ключ на наш запрос». Никаких чужих заявлений.
#[derive(Debug, Clone, Default, PartialEq)]
struct PeerRep {
    /// Успешных ответов, которые клиент реально получил.
    ok: u32,
    /// Ошибок/таймаутов на адресный запрос к этому узлу.
    fail: u32,
    /// Время последнего успешного ответа (unix, сек).
    last_ok: u64,
    /// Последняя измеренная задержка ответа, мс.
    latency_ms: u64,
    /// Модель/бэкенд из последнего успешного ответа (для провенанса).
    model: String,
    backend: String,
}

type RepMap = HashMap<[u8; 32], PeerRep>;

/// Потолки для подписанного снапшота: файл не должен расти без предела,
/// даже если его подменили (подпись всё равно не сойдётся).
const MAX_REP_PEERS: usize = 256;
const MAX_REP_COUNTER: u32 = 1_000_000;
const MAX_REP_LATENCY_MS: u64 = 600_000;
const MAX_REP_TEXT: usize = 64;
const MAX_REP_FILE: u64 = 64 * 1024;

/// Счёт для порядка выбора: успех весит больше ошибки, но не обнуляет
/// историю. Отрицательный счёт не запрещает попытку: лучше спросить
/// единственного известного, чем сразу сдаться.
fn rep_score(r: &PeerRep) -> i64 {
    i64::from(r.ok) * 3 - i64::from(r.fail) * 2
}

/// Кандидаты в порядке убывания счёта; только те, кто хоть раз ответил.
fn select_order(map: &RepMap) -> Vec<[u8; 32]> {
    let mut out: Vec<[u8; 32]> = map
        .iter()
        .filter(|(_, r)| r.ok > 0)
        .map(|(pk, _)| *pk)
        .collect();
    out.sort_by(|a, b| {
        let ra = &map[a];
        let rb = &map[b];
        rep_score(rb)
            .cmp(&rep_score(ra))
            .then_with(|| rb.last_ok.cmp(&ra.last_ok))
            .then_with(|| a.cmp(b))
    });
    out
}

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
    /// Как выбирать получателя: broadcast или по локальной репутации.
    pub select: SelectMode,
    /// Сколько известных узлов максимум перебрать в режиме репутации.
    pub tries: usize,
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
    /// Локальные наблюдения за узлами-серверами (не глобальный консенсус).
    rep: Arc<Mutex<RepMap>>,
    /// Подписанный снапшот этих наблюдений; лежит рядом с seed.
    rep_path: PathBuf,
    /// Сериализует атомарную запись снапшота из разных HTTP-нитей.
    rep_save: Mutex<()>,
    select: SelectMode,
    tries: usize,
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
        let rep_path = rep_path_for(&opts.seed_path);
        let rep = match load_snapshot_file(&rep_path, &seed) {
            Ok(map) => {
                let known = map.values().filter(|r| r.ok > 0).count();
                if known > 0 {
                    eprintln!(
                        "[openai] swarm: репутация {known} узлов из {} (подпись ок)",
                        rep_path.display()
                    );
                }
                map
            }
            Err(e) => {
                eprintln!(
                    "[openai] swarm: снапшот репутации {} проигнорирован: {e}",
                    rep_path.display()
                );
                RepMap::new()
            }
        };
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
            rep: Arc::new(Mutex::new(rep)),
            rep_path,
            rep_save: Mutex::new(()),
            select: opts.select,
            tries: opts.tries.clamp(1, 4),
        }))
    }

    pub fn ask_enabled(&self) -> bool {
        self.ask
    }

    pub fn serve_enabled(&self) -> bool {
        self.serve
    }

    /// Режим выбора узла (`broadcast`/`reputation`) для `/v1/models`.
    pub fn selection_label(&self) -> &'static str {
        self.select.label()
    }

    /// Сколько узлов хоть раз успешно ответили (кандидаты репутации).
    pub fn known_servers(&self) -> usize {
        self.rep
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|r| r.ok > 0)
            .count()
    }

    /// Фактический адрес слушателя (порт 0 → выбранный ОС).
    pub fn listen_addr(&self) -> &str {
        &self.listen_addr
    }

    /// Короткий адрес узла для журнала (не идентичность и не аккаунт).
    pub fn short_id(&self) -> String {
        short_peer(&self.me.0)
    }

    /// Спросить рой один раз. В режиме репутации — адресно лучшему
    /// известному узлу, при молчании — следующему; если известных нет,
    /// одна broadcast-разведка. `Err` — причина локального fallback.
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

        if self.select == SelectMode::Reputation {
            let targets = {
                let map = self.rep.lock().unwrap_or_else(|e| e.into_inner());
                select_order(&map)
            };
            if !targets.is_empty() {
                let tries = self.tries.min(targets.len());
                // Общий таймаут делится между попытками: молчание первого
                // узла не должно съедать всё ожидание.
                let per = (self.timeout / tries as u32)
                    .max(Duration::from_millis(50));
                let mut last = "нет ответа".to_string();
                for target in targets.into_iter().take(tries) {
                    match self.ask_target(&body, target, per) {
                        Ok(outcome) => {
                            self.save_rep();
                            return Ok(outcome);
                        }
                        Err(e) => last = e,
                    }
                }
                self.save_rep();
                return Err(format!(
                    "репутация: {tries} известных узлов не ответили ({last})"
                ));
            }
            // Узлов ещё не знаем: одна разведка broadcast, чтобы выучить
            // первого ответившего; следующий запрос уже адресный.
            let result = self.ask_broadcast(&body, "broadcast-discovery");
            self.save_rep();
            return result;
        }

        let result = self.ask_broadcast(&body, "broadcast");
        self.save_rep();
        result
    }

    fn ask_target(
        &self,
        body: &str,
        target: [u8; 32],
        timeout: Duration,
    ) -> Result<SwarmOutcome, String> {
        let req_id = self.new_req_id();
        let frame = signed_frame_bytes(
            &Ed25519Signer::from_seed(&self.seed),
            MsgType::InferAsk,
            Payload::InferAsk { req_id, body: body.as_bytes().to_vec() },
        )?;
        let (tx, rx) = mpsc::channel::<RemoteReply>();
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(req_id, tx);
        let result = self.exchange(
            &rx,
            frame,
            Some(NodeId::from_bytes(target)),
            timeout,
            "reputation",
        );
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&req_id);
        result
    }

    fn ask_broadcast(
        &self,
        body: &str,
        label: &'static str,
    ) -> Result<SwarmOutcome, String> {
        let req_id = self.new_req_id();
        let frame = signed_frame_bytes(
            &Ed25519Signer::from_seed(&self.seed),
            MsgType::InferAsk,
            Payload::InferAsk { req_id, body: body.as_bytes().to_vec() },
        )?;
        let (tx, rx) = mpsc::channel::<RemoteReply>();
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(req_id, tx);
        let result = self.exchange(&rx, frame, None, self.timeout, label);
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&req_id);
        result
    }

    /// Публикация с одним повтором и ожидание. `to` — адресный запрос:
    /// ответ принимается только от выбранного ключа.
    fn exchange(
        &self,
        rx: &mpsc::Receiver<RemoteReply>,
        frame: Vec<u8>,
        to: Option<NodeId>,
        timeout: Duration,
        label: &'static str,
    ) -> Result<SwarmOutcome, String> {
        let start = Instant::now();
        self.out_tx
            .send(OutFrame { to, bytes: frame.clone() })
            .map_err(|_| "сетевой поток роя остановлен".to_string())?;
        let deadline = start + timeout;
        let retry_after = (timeout / 3).max(Duration::from_millis(50));
        let mut retried = false;
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let until = if retried {
                deadline
            } else {
                (start + retry_after).min(deadline)
            };
            let wait = until
                .saturating_duration_since(now)
                .max(Duration::from_millis(1));
            match rx.recv_timeout(wait) {
                Ok(received) => {
                    // Адресный ответ обязан прийти от выбранного ключа.
                    if let Some(target) = to {
                        if received.sender != target.0 {
                            continue;
                        }
                    }
                    let latency = start
                        .elapsed()
                        .as_millis()
                        .min(u128::from(MAX_REP_LATENCY_MS))
                        as u64;
                    return match received.reply {
                        Ok(reply) => {
                            self.note_ok(received.sender, &reply, latency);
                            Ok(SwarmOutcome {
                                text: reply.text,
                                stats: reply.stats,
                                peer: short_peer(&received.sender),
                                model: reply.model,
                                backend: reply.backend,
                                selected_by: label.to_string(),
                            })
                        }
                        Err(e) => {
                            self.note_fail(received.sender);
                            Err(e)
                        }
                    };
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if retried {
                        break;
                    }
                    // Первый кадр мог потеряться до установления
                    // gossipsub-меша. Тот же req_id: responder отбросит
                    // дубликат.
                    let _ = self.out_tx.send(OutFrame { to, bytes: frame.clone() });
                    retried = true;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("канал ответа роя закрыт".to_string())
                }
            }
        }
        // Таймаут адресного запроса — это провал выбранного узла; у
        // broadcast виновника нет, поэтому счёт не трогаем.
        if let Some(target) = to {
            self.note_fail(target.0);
        }
        Err(format!("рой не ответил за {} мс", timeout.as_millis()))
    }

    /// Успех: счётчик и последняя модель/задержка. Ошибка — только счётчик.
    fn note_ok(&self, peer: [u8; 32], reply: &SwarmReply, latency_ms: u64) {
        let mut map = self.rep.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(peer).or_default();
        entry.ok = entry.ok.saturating_add(1).min(MAX_REP_COUNTER);
        entry.last_ok = now_secs();
        entry.latency_ms = latency_ms.min(MAX_REP_LATENCY_MS);
        entry.model = truncate_text(&reply.model);
        entry.backend = truncate_text(&reply.backend);
    }

    fn note_fail(&self, peer: [u8; 32]) {
        let mut map = self.rep.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(peer).or_default();
        entry.fail = entry.fail.saturating_add(1).min(MAX_REP_COUNTER);
    }

    /// Атомарная запись подписанного снапшота; best-effort, без паники.
    fn save_rep(&self) {
        let _guard = self.rep_save.lock().unwrap_or_else(|e| e.into_inner());
        let map = {
            let guard = self.rep.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        if let Err(e) = save_snapshot_file(&self.rep_path, &self.seed, &map) {
            eprintln!(
                "[openai] swarm: снапшот репутации {}: {e}",
                self.rep_path.display()
            );
        }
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
        self.save_rep();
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

// ---------------------------------------------------------------------------
// Подписанный локальный снапшот репутации
// ---------------------------------------------------------------------------

/// Снапшот лежит рядом с seed: `openai-swarm.seed` → `openai-swarm.rep.json`.
fn rep_path_for(seed_path: &Path) -> PathBuf {
    seed_path.with_extension("rep.json")
}

fn truncate_text(s: &str) -> String {
    s.chars().take(MAX_REP_TEXT).collect()
}

fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn hex_decode<const N: usize>(s: &str) -> Option<[u8; N]> {
    let bytes = s.as_bytes();
    if bytes.len() != N * 2 {
        return None;
    }
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (hex_nibble(bytes[2 * i])? << 4) | hex_nibble(bytes[2 * i + 1])?;
    }
    Some(out)
}

/// Канонический payload: фиксированный порядок полей и ключей. Именно
/// эти байты подписываются; форматирование файла снаружи не доверяется.
fn snapshot_payload(node_hex: &str, updated: u64, peers: &RepMap) -> String {
    let mut keys: Vec<&[u8; 32]> = peers.keys().collect();
    keys.sort();
    let mut out = format!(
        "{{\"v\":1,\"node\":\"{node_hex}\",\"updated\":{updated},\"peers\":["
    );
    for (i, pk) in keys.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let r = &peers[*pk];
        out.push_str(&format!(
            "{{\"peer\":\"{}\",\"ok\":{},\"fail\":{},\"last_ok\":{},\
             \"latency_ms\":{},\"model\":{},\"backend\":{}}}",
            hex_encode(*pk),
            r.ok.min(MAX_REP_COUNTER),
            r.fail.min(MAX_REP_COUNTER),
            r.last_ok,
            r.latency_ms.min(MAX_REP_LATENCY_MS),
            json_str(&truncate_text(&r.model)),
            json_str(&truncate_text(&r.backend))
        ));
    }
    out.push_str("]}");
    out
}

/// Атомарная запись: tmp + rename, чтобы падение не оставило половину файла.
fn save_snapshot_file(
    path: &Path,
    seed: &[u8; 32],
    peers: &RepMap,
) -> Result<(), String> {
    let signer = Ed25519Signer::from_seed(seed);
    let node_hex = hex_encode(&signer.pubkey());
    let payload = snapshot_payload(&node_hex, now_secs(), peers);
    let sig = signer.sign(payload.as_bytes());
    let mut body = payload;
    body.pop(); // финальная `}`
    body.push_str(",\"sig\":\"");
    body.push_str(&hex_encode(&sig));
    body.push_str("\"}");
    let tmp = path.with_extension("rep.tmp");
    fs::write(&tmp, body.as_bytes())
        .map_err(|e| format!("запись {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
}

fn field_u64(item: &Json, name: &str) -> Result<u64, String> {
    item.get(name).and_then(as_u64).ok_or_else(|| {
        format!("peers[].{name}: нужно неотрицательное целое")
    })
}

fn field_text(item: &Json, name: &str) -> Result<String, String> {
    match item.get(name) {
        None => Ok(String::new()),
        Some(v) => v
            .as_str()
            .map(truncate_text)
            .ok_or_else(|| format!("peers[].{name}: нужна строка")),
    }
}

/// Загрузить и проверить снапшот. Нет файла — пустая карта, не ошибка.
/// Битая подпись/чужой узел/мусор — ошибка; вызывающий начинает с пустой.
fn load_snapshot_file(path: &Path, seed: &[u8; 32]) -> Result<RepMap, String> {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RepMap::new())
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if meta.len() > MAX_REP_FILE {
        return Err(format!("файл {} Б больше потолка {MAX_REP_FILE}", meta.len()));
    }
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| format!("не UTF-8: {e}"))?;
    let root = parse_json(text)?;
    if root.as_object().is_none() {
        return Err("нужен JSON-объект".to_string());
    }
    if root.get("v").and_then(as_u64) != Some(1) {
        return Err("версия снапшота не 1".to_string());
    }
    let signer = Ed25519Signer::from_seed(seed);
    let node_hex = hex_encode(&signer.pubkey());
    let stored_node = root
        .get("node")
        .and_then(Json::as_str)
        .ok_or("node: нужна строка")?;
    if stored_node != node_hex {
        return Err("снапшот другого узла (seed не совпадает)".to_string());
    }
    let updated = root.get("updated").and_then(as_u64).ok_or("updated")?;
    let arr = root
        .get("peers")
        .and_then(Json::as_array)
        .ok_or("peers: нужен массив")?;
    if arr.len() > MAX_REP_PEERS {
        return Err(format!("пиров {} больше потолка {MAX_REP_PEERS}", arr.len()));
    }
    let mut map = RepMap::new();
    for item in arr {
        if item.as_object().is_none() {
            return Err("peers[]: нужен объект".to_string());
        }
        let pk_text = item
            .get("peer")
            .and_then(Json::as_str)
            .ok_or("peers[].peer: нужна строка")?;
        let pk: [u8; 32] =
            hex_decode(pk_text).ok_or("peers[].peer: нужно 32 байта hex")?;
        if map.contains_key(&pk) {
            return Err("peers[]: дубликат ключа".to_string());
        }
        let ok = field_u64(item, "ok")?.min(u64::from(MAX_REP_COUNTER)) as u32;
        let fail = field_u64(item, "fail")?.min(u64::from(MAX_REP_COUNTER)) as u32;
        let last_ok = field_u64(item, "last_ok")?;
        let latency_ms = field_u64(item, "latency_ms")?
            .min(MAX_REP_LATENCY_MS);
        map.insert(
            pk,
            PeerRep {
                ok,
                fail,
                last_ok,
                latency_ms,
                model: field_text(item, "model")?,
                backend: field_text(item, "backend")?,
            },
        );
    }
    let payload = snapshot_payload(&node_hex, updated, &map);
    let sig_text = root
        .get("sig")
        .and_then(Json::as_str)
        .ok_or("sig: нужна строка")?;
    let sig: [u8; 64] =
        hex_decode(sig_text).ok_or("sig: нужно 64 байта hex")?;
    if !signer.verify(payload.as_bytes(), &sig) {
        return Err("подпись не сходится".to_string());
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "dinet-rep-{}-{}",
            std::process::id(),
            now_secs()
        ));
        fs::create_dir_all(&dir).expect("temp dir");
        dir.join(name)
    }

    #[test]
    fn select_mode_is_strict() {
        assert_eq!(
            SelectMode::parse("broadcast").expect("broadcast"),
            SelectMode::Broadcast
        );
        assert_eq!(
            SelectMode::parse("reputation").expect("reputation"),
            SelectMode::Reputation
        );
        assert!(SelectMode::parse("best").is_err());
        assert!(SelectMode::parse("").is_err());
    }

    #[test]
    fn selection_prefers_score_then_recency() {
        let mut map = RepMap::new();
        map.insert(
            [1u8; 32],
            PeerRep { ok: 1, last_ok: 10, ..PeerRep::default() },
        );
        map.insert(
            [2u8; 32],
            PeerRep { ok: 2, last_ok: 5, ..PeerRep::default() },
        );
        map.insert(
            [3u8; 32],
            PeerRep { ok: 2, last_ok: 9, ..PeerRep::default() },
        );
        map.insert(
            [4u8; 32],
            PeerRep { ok: 0, fail: 5, ..PeerRep::default() },
        );
        let order = select_order(&map);
        assert_eq!(order.len(), 3, "узел без успехов не кандидат");
        assert_eq!(order[0], [3u8; 32], "равный счёт — свежий выше");
        assert_eq!(order[1], [2u8; 32]);
        assert_eq!(order[2], [1u8; 32]);
        assert!(rep_score(&map[&[1u8; 32]]) > 0);
        assert!(rep_score(&map[&[4u8; 32]]) < 0);
    }

    #[test]
    fn signed_snapshot_roundtrips_and_rejects_tampering() {
        let path = temp_path("node.rep.json");
        let seed = [7u8; 32];
        let mut map = RepMap::new();
        map.insert(
            [1u8; 32],
            PeerRep {
                ok: 3,
                fail: 1,
                last_ok: 100,
                latency_ms: 42,
                model: "qwen".to_string(),
                backend: "llama.cpp".to_string(),
            },
        );
        map.insert(
            [2u8; 32],
            PeerRep {
                ok: 2,
                fail: 0,
                last_ok: 200,
                latency_ms: 7,
                model: "smol".to_string(),
                backend: "toy".to_string(),
            },
        );
        save_snapshot_file(&path, &seed, &map).expect("save");
        assert_eq!(load_snapshot_file(&path, &seed).expect("load"), map);

        let text = fs::read_to_string(&path).expect("read");
        let tampered = text.replacen("\"ok\":3", "\"ok\":9", 1);
        assert_ne!(tampered, text, "в снапшоте есть ok:3");
        fs::write(&path, tampered).expect("write tampered");
        let err = load_snapshot_file(&path, &seed).expect_err("подпись");
        assert!(err.contains("подпись"), "{err}");

        assert!(
            load_snapshot_file(&path, &[8u8; 32]).is_err(),
            "чужой seed не должен доверять снапшоту"
        );
        fs::remove_file(&path).ok();
    }

    #[test]
    fn missing_snapshot_is_not_an_error() {
        let path = temp_path("absent.rep.json");
        assert!(load_snapshot_file(&path, &[1u8; 32])
            .expect("missing ok")
            .is_empty());
        fs::remove_file(&path).ok();
    }
}
