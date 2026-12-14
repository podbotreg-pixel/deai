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
use dinet_crypto::{Ed25519Signer, Ed25519Verifier, Signer as _, Verifier as _};
use dinet_node::swarm::NodeId;
use dinet_node::transport::{Transport as _, CH_INFER, CH_REP};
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

/// Обмен снапшотами (v2f): жёсткие границы, чтобы один отчёт не мог
/// «накрутить» выбор и чтобы память не росла без предела.
///
/// Снапшот каждого узла — это его ЛИЧНЫЕ наблюдения. Мы принимаем не
/// больше [`MAX_GOSSIP_CLAIM`] успехов/ошибок от одного репортёра на
/// одного узла и ограничиваем суммарный вклад всех репортёров
/// [`MAX_GOSSIP_SCORE`]. Голос одного бесплатного ключа не перевешивает
/// локально проверенный ответ; сибиллы могут лишь предложить кандидата,
/// которого мы затем сами проверяем адресным запросом.
const MAX_GOSSIP_REPORTERS: usize = 64;
const MAX_GOSSIP_CLAIM: u32 = 4;
const MAX_GOSSIP_SCORE: i64 = 24;
/// Как часто максимум публиковать свой снапшот при изменениях.
const REP_PUB_SECS: u64 = 30;

/// Проверенный чужой снапшот: чей, насколько свежий, что наблюдал.
#[derive(Debug, Clone)]
struct VerifiedSnapshot {
    node: [u8; 32],
    updated: u64,
    peers: RepMap,
}

/// Последний подписанный снапшот каждого репортёра (в памяти, не на диске).
#[derive(Debug, Clone)]
struct GossipEntry {
    updated: u64,
    peers: RepMap,
}

type GossipMap = HashMap<[u8; 32], GossipEntry>;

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

/// Принять чужой снапшот: только строго новее того, что уже есть от
/// этого ключа (повтор/откат не перетирает). Память ограничена
/// [`MAX_GOSSIP_REPORTERS`]; при переполнении вытесняется самый старый.
fn merge_gossip(map: &mut GossipMap, node: [u8; 32], snap: VerifiedSnapshot) {
    if let Some(old) = map.get(&node) {
        if old.updated >= snap.updated {
            return;
        }
    }
    if !map.contains_key(&node) && map.len() >= MAX_GOSSIP_REPORTERS {
        if let Some(oldest) = map
            .iter()
            .min_by_key(|(_, e)| e.updated)
            .map(|(k, _)| *k)
        {
            map.remove(&oldest);
        }
    }
    map.insert(
        node,
        GossipEntry { updated: snap.updated, peers: snap.peers },
    );
}

/// Положительные «услышанные» наблюдения: узел → (счёт, свежесть).
/// Только `ok > 0` считается рекомендацией; ошибки уменьшают счёт, но
/// сами кандидата не создают.
fn gossip_claims(map: &GossipMap) -> HashMap<[u8; 32], (i64, u64)> {
    let mut acc: HashMap<[u8; 32], (i64, u64)> = HashMap::new();
    for entry in map.values() {
        for (pk, r) in &entry.peers {
            if r.ok == 0 {
                continue;
            }
            let claim = i64::from(r.ok.min(MAX_GOSSIP_CLAIM)) * 3
                - i64::from(r.fail.min(MAX_GOSSIP_CLAIM)) * 2;
            let slot = acc.entry(*pk).or_insert((0, 0));
            slot.0 = (slot.0 + claim).clamp(-MAX_GOSSIP_SCORE, MAX_GOSSIP_SCORE);
            slot.1 = slot.1.max(entry.updated);
        }
    }
    acc.retain(|_, (score, _)| *score > 0);
    acc
}

/// Услышанные кандидаты, которых локально ещё не проверяли успешно.
/// Локальные наблюдения всегда важнее: узел с `local_ok > 0` сюда не
/// попадает, его место определяет [`select_order`].
fn gossip_candidates(local: &RepMap, gossip: &GossipMap) -> Vec<[u8; 32]> {
    let claims = gossip_claims(gossip);
    let mut out: Vec<[u8; 32]> = claims
        .keys()
        .filter(|pk| local.get(*pk).map_or(0, |r| r.ok) == 0)
        .copied()
        .collect();
    out.sort_by(|a, b| {
        let ca = claims[a];
        let cb = claims[b];
        cb.0.cmp(&ca.0)
            .then_with(|| cb.1.cmp(&ca.1))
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
    /// Обмениваться подписанными снапшотами наблюдений (`--rep-gossip`).
    pub rep_gossip: bool,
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
    /// Обмен снапшотами включён явно (`--rep-gossip`).
    rep_gossip: bool,
    /// Последние подписанные снапшоты других узлов (только в памяти).
    gossip: Arc<Mutex<GossipMap>>,
    /// Когда последний раз публиковали свой снапшот (unix, сек).
    last_pub: AtomicU64,
}

/// Кадр на публикацию: `ch` — канал, `to = None` — broadcast,
/// `Some` — адресная тема.
struct OutFrame {
    ch: u8,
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
        if opts.rep_gossip && !opts.ask {
            return Err("--rep-gossip: требует явного --swarm".to_string());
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
        let bridge = if opts.listen == "auto" {
            GossipBridge::spawn_lan(me, seed)?
        } else {
            GossipBridge::spawn_on(me, seed, &opts.listen)?
        };
        let listen_addr = if bridge.addrs.is_empty() {
            opts.listen.clone()
        } else {
            bridge
                .addrs
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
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
        let gossip_map: Arc<Mutex<GossipMap>> = Arc::new(Mutex::new(GossipMap::new()));
        std::thread::Builder::new()
            .name("dinet-swarm-dispatch".to_string())
            .spawn({
                let waiters = Arc::clone(&waiters);
                let stop = Arc::clone(&stop);
                let last_seen = Arc::clone(&last_seen);
                let gossip = Arc::clone(&gossip_map);
                let serve = opts.serve;
                let rep_gossip = opts.rep_gossip;
                move || {
                    dispatcher_loop(
                        collect_link,
                        waiters,
                        ctx,
                        serve,
                        rep_gossip,
                        gossip,
                        me,
                        stop,
                        last_seen,
                    )
                }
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
            rep_gossip: opts.rep_gossip,
            gossip: gossip_map,
            last_pub: AtomicU64::new(0),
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

    /// Явно включён ли обмен подписанными снапшотами.
    pub fn gossip_enabled(&self) -> bool {
        self.rep_gossip
    }

    /// Сколько чужих подписанных снапшотов принято и хранится в памяти.
    pub fn gossip_reporters(&self) -> usize {
        self.gossip.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Сколько узлов имеют положительные «услышанные» наблюдения.
    pub fn gossip_peers(&self) -> usize {
        let map = self.gossip.lock().unwrap_or_else(|e| e.into_inner());
        gossip_claims(&map).len()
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
            let (targets, gossip_targets) = {
                let map = self.rep.lock().unwrap_or_else(|e| e.into_inner());
                let targets = select_order(&map);
                let mut gossip_targets = if self.rep_gossip {
                    let heard = self.gossip.lock().unwrap_or_else(|e| e.into_inner());
                    gossip_candidates(&map, &heard)
                } else {
                    Vec::new()
                };
                gossip_targets.retain(|pk| *pk != self.me.0);
                (targets, gossip_targets)
            };
            if !targets.is_empty() {
                let tries = self.tries.min(targets.len());
                // Общий таймаут делится между попытками: молчание первого
                // узла не должно съедать всё ожидание.
                let per = (self.timeout / tries as u32)
                    .max(Duration::from_millis(50));
                let mut last = "нет ответа".to_string();
                for target in targets.into_iter().take(tries) {
                    match self.ask_target(&body, target, per, "reputation") {
                        Ok(outcome) => {
                            self.save_rep();
                            return Ok(outcome);
                        }
                        Err(e) => last = e,
                    }
                }
                // Локальные кандидаты молчат: одна попытка «услышанному»
                // узлу. Gossip — только подсказка; проверяем сами, а не
                // верим отчёту. Вклад ограничен, локальные всегда выше.
                if let Some(target) = gossip_targets.first() {
                    match self.ask_target(&body, *target, per, "gossip") {
                        Ok(outcome) => {
                            self.save_rep();
                            return Ok(outcome);
                        }
                        Err(e) => last = format!("{last}; gossip: {e}"),
                    }
                }
                self.save_rep();
                return Err(format!(
                    "репутация: {tries} известных узлов не ответили ({last})"
                ));
            }
            if let Some(target) = gossip_targets.first() {
                // Локально никого не знаем, но есть подписанная подсказка:
                // половина бюджета — адресная проверка, остаток — разведка.
                let per = (self.timeout / 2).max(Duration::from_millis(50));
                match self.ask_target(&body, *target, per, "gossip") {
                    Ok(outcome) => {
                        self.save_rep();
                        return Ok(outcome);
                    }
                    Err(e) => {
                        let result = self.ask_broadcast(
                            &body,
                            "broadcast-discovery",
                            self.timeout.saturating_sub(per),
                        );
                        self.save_rep();
                        return result.map_err(|e2| {
                            format!("gossip: {e}; разведка: {e2}")
                        });
                    }
                }
            }
            // Узлов ещё не знаем: одна разведка broadcast, чтобы выучить
            // первого ответившего; следующий запрос уже адресный.
            let result = self.ask_broadcast(&body, "broadcast-discovery", self.timeout);
            self.save_rep();
            return result;
        }

        let result = self.ask_broadcast(&body, "broadcast", self.timeout);
        self.save_rep();
        result
    }

    fn ask_target(
        &self,
        body: &str,
        target: [u8; 32],
        timeout: Duration,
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
        let result = self.exchange(
            &rx,
            frame,
            Some(NodeId::from_bytes(target)),
            timeout,
            label,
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
        let result = self.exchange(&rx, frame, None, timeout, label);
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
            .send(OutFrame { ch: CH_INFER, to, bytes: frame.clone() })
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
                    let _ = self.out_tx.send(OutFrame {
                        ch: CH_INFER,
                        to,
                        bytes: frame.clone(),
                    });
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
        let body = match save_snapshot_file(&self.rep_path, &self.seed, &map) {
            Ok(body) => body,
            Err(e) => {
                eprintln!(
                    "[openai] swarm: снапшот репутации {}: {e}",
                    self.rep_path.display()
                );
                return;
            }
        };
        if !self.rep_gossip || map.values().all(|r| r.ok == 0) {
            return;
        }
        // Свой снапшот публикуем не чаще REP_PUB_SECS: наблюдатели
        // обновляются пачками, а не на каждый HTTP-запрос.
        let now = now_secs();
        let last = self.last_pub.load(Ordering::Relaxed);
        if now.saturating_sub(last) < REP_PUB_SECS && last != 0 {
            return;
        }
        let frame = signed_frame_bytes(
            &Ed25519Signer::from_seed(&self.seed),
            MsgType::RepGossip,
            Payload::RepGossip { body: body.into_bytes() },
        );
        match frame {
            Ok(bytes) => {
                self.last_pub.store(now, Ordering::Relaxed);
                let _ = self.out_tx.send(OutFrame { ch: CH_REP, to: None, bytes });
            }
            Err(e) => eprintln!("[openai] swarm: подпись gossip-снапшота: {e}"),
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
            Ok(f) => bridge.send_frame(f.ch, f.to, f.bytes),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

/// Приём `CH_INFER`: ответы будят ожидающих, запросы уходят responder'ам.
/// При `--rep-gossip` тот же цикл принимает `CH_REP`: проверяет подпись
/// снапшота его же ключом и хранит последний от каждого репортёра.
#[allow(clippy::too_many_arguments)]
fn dispatcher_loop(
    mut link: GossipLink,
    waiters: Arc<Mutex<HashMap<[u8; 16], mpsc::Sender<RemoteReply>>>>,
    ctx: ResponderCtx,
    serve: bool,
    rep_gossip: bool,
    gossip: Arc<Mutex<GossipMap>>,
    me: NodeId,
    stop: Arc<AtomicBool>,
    last_seen: Arc<AtomicU64>,
) {
    let mut seen: HashSet<([u8; 32], [u8; 16])> = HashSet::new();
    while !stop.load(Ordering::Relaxed) {
        if rep_gossip {
            for raw in link.collect(CH_REP, me) {
                let Ok(frame) = Frame::decode(&raw) else {
                    continue;
                };
                let Payload::RepGossip { body } = frame.payload else {
                    continue;
                };
                if frame.sender == me.0 {
                    continue; // своё эхо не нужно
                }
                match verify_snapshot(&body) {
                    // Снапшот обязан быть подписан тем же ключом, что и
                    // кадр: чужой снапшот нельзя переслать как свой.
                    Ok(snap) if snap.node == frame.sender => {
                        let mut map = gossip.lock().unwrap_or_else(|e| e.into_inner());
                        merge_gossip(&mut map, snap.node, snap);
                    }
                    Ok(_) => {
                        eprintln!(
                            "[openai] swarm: gossip от {} подписан другим ключом",
                            short_peer(&frame.sender)
                        );
                    }
                    Err(e) => eprintln!(
                        "[openai] swarm: gossip-снапшот от {}: {e}",
                        short_peer(&frame.sender)
                    ),
                }
            }
        }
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
                ch: CH_INFER,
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

/// Подписать снапшот своим ключом. Возвращает те же байты, что лягут в
/// файл и (при `--rep-gossip`) уйдут кадром `RepGossip`.
fn signed_snapshot(seed: &[u8; 32], peers: &RepMap) -> String {
    let signer = Ed25519Signer::from_seed(seed);
    let node_hex = hex_encode(&signer.pubkey());
    let payload = snapshot_payload(&node_hex, now_secs(), peers);
    let sig = signer.sign(payload.as_bytes());
    let mut body = payload;
    body.pop(); // финальная `}`
    body.push_str(",\"sig\":\"");
    body.push_str(&hex_encode(&sig));
    body.push_str("\"}");
    body
}

/// Атомарная запись: tmp + rename, чтобы падение не оставило половину файла.
fn save_snapshot_file(
    path: &Path,
    seed: &[u8; 32],
    peers: &RepMap,
) -> Result<String, String> {
    let body = signed_snapshot(seed, peers);
    let tmp = path.with_extension("rep.tmp");
    fs::write(&tmp, body.as_bytes())
        .map_err(|e| format!("запись {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(body)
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

/// Проверить снапшот по его собственной подписи (ключ берётся из поля
/// `node`). Используется и для файла, и для gossip-кадров: чужие байты
/// не доверяются, пока сходится ed25519-подпись и все потолки.
fn verify_snapshot(bytes: &[u8]) -> Result<VerifiedSnapshot, String> {
    if bytes.len() as u64 > MAX_REP_FILE {
        return Err(format!(
            "снапшот {} Б больше потолка {MAX_REP_FILE}",
            bytes.len()
        ));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|e| format!("не UTF-8: {e}"))?;
    let root = parse_json(text)?;
    if root.as_object().is_none() {
        return Err("нужен JSON-объект".to_string());
    }
    if root.get("v").and_then(as_u64) != Some(1) {
        return Err("версия снапшота не 1".to_string());
    }
    let stored_node = root
        .get("node")
        .and_then(Json::as_str)
        .ok_or("node: нужна строка")?;
    let node: [u8; 32] =
        hex_decode(stored_node).ok_or("node: нужно 32 байта hex")?;
    let node_hex = hex_encode(&node);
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
    let verifier = Ed25519Verifier::new(node)
        .ok_or("node: не публичный ключ ed25519")?;
    if !verifier.verify(payload.as_bytes(), &sig) {
        return Err("подпись не сходится".to_string());
    }
    Ok(VerifiedSnapshot { node, updated, peers: map })
}

/// Загрузить и проверить снапшот этого узла. Нет файла — пустая карта,
/// не ошибка. Битая подпись/чужой узел/мусор — ошибка; вызывающий
/// начинает с пустой.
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
    let snap = verify_snapshot(&bytes)?;
    let signer = Ed25519Signer::from_seed(seed);
    if snap.node != signer.pubkey() {
        return Err("снапшот другого узла (seed не совпадает)".to_string());
    }
    Ok(snap.peers)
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

    fn peer(ok: u32, fail: u32) -> PeerRep {
        PeerRep {
            ok,
            fail,
            last_ok: 100,
            latency_ms: 10,
            model: "m".to_string(),
            backend: "b".to_string(),
        }
    }

    #[test]
    fn foreign_snapshot_verifies_only_with_its_own_signature() {
        let seed = [9u8; 32];
        let node = Ed25519Signer::from_seed(&seed).pubkey();
        let mut map = RepMap::new();
        map.insert([3u8; 32], peer(2, 0));
        let body = signed_snapshot(&seed, &map);
        let snap = verify_snapshot(body.as_bytes()).expect("чужой снапшот ок");
        assert_eq!(snap.node, node);
        assert_eq!(snap.peers, map);

        let tampered = body.replacen("\"ok\":2", "\"ok\":7", 1);
        let err = verify_snapshot(tampered.as_bytes()).expect_err("подмена");
        assert!(err.contains("подпись"), "{err}");

        // Файл этого узла не принимается как «наш» при другом seed.
        let path = temp_path("foreign.rep.json");
        fs::write(&path, body.as_bytes()).expect("write");
        assert!(load_snapshot_file(&path, &[4u8; 32]).is_err());
        fs::remove_file(&path).ok();
    }

    #[test]
    fn gossip_merge_keeps_latest_and_rejects_rollback() {
        let mut heard = GossipMap::new();
        let mut newer = RepMap::new();
        newer.insert([1u8; 32], peer(2, 0));
        merge_gossip(
            &mut heard,
            [7u8; 32],
            VerifiedSnapshot { node: [7u8; 32], updated: 200, peers: newer.clone() },
        );
        let mut older = RepMap::new();
        older.insert([2u8; 32], peer(9, 0));
        merge_gossip(
            &mut heard,
            [7u8; 32],
            VerifiedSnapshot { node: [7u8; 32], updated: 100, peers: older },
        );
        assert_eq!(heard[&[7u8; 32]].updated, 200);
        assert_eq!(heard[&[7u8; 32]].peers, newer, "старый отчёт не перетирает");

        // Повтор с тем же updated — не повод менять карту.
        let mut same = RepMap::new();
        same.insert([3u8; 32], peer(1, 0));
        merge_gossip(
            &mut heard,
            [7u8; 32],
            VerifiedSnapshot { node: [7u8; 32], updated: 200, peers: same },
        );
        assert_eq!(heard[&[7u8; 32]].peers, newer);
    }

    #[test]
    fn gossip_claims_are_capped_and_local_wins() {
        let local: RepMap = [( [1u8; 32], peer(1, 0) )].into_iter().collect();
        let mut heard = GossipMap::new();
        // Один репортёр заявляет огромные числа: вклад обрезается.
        let mut huge = RepMap::new();
        huge.insert([1u8; 32], peer(1_000_000, 0));
        huge.insert([2u8; 32], peer(1_000_000, 0));
        heard.insert([10u8; 32], GossipEntry { updated: 10, peers: huge });
        let claims = gossip_claims(&heard);
        assert_eq!(claims[&[2u8; 32]].0, 12, "4 ok × 3");
        assert_eq!(
            gossip_candidates(&local, &heard),
            vec![[2u8; 32]],
            "локально проверенный узел не дублируется gossip-кандидатом"
        );

        // Десять бесплатных ключей не могут поднять вклад выше потолка.
        let mut sybil = GossipMap::new();
        for i in 0..10u8 {
            let mut m = RepMap::new();
            m.insert([2u8; 32], peer(1_000_000, 0));
            sybil.insert([20 + i; 32], GossipEntry { updated: 5, peers: m });
        }
        assert_eq!(gossip_claims(&sybil)[&[2u8; 32]].0, MAX_GOSSIP_SCORE);
    }

    #[test]
    fn gossip_merge_evicts_oldest_reporter_at_cap() {
        let mut heard = GossipMap::new();
        for i in 0..MAX_GOSSIP_REPORTERS as u64 {
            let mut m = RepMap::new();
            m.insert([1u8; 32], peer(1, 0));
            heard.insert(
                [i as u8; 32],
                GossipEntry { updated: i, peers: m },
            );
        }
        let mut m = RepMap::new();
        m.insert([2u8; 32], peer(1, 0));
        merge_gossip(
            &mut heard,
            [250u8; 32],
            VerifiedSnapshot { node: [250u8; 32], updated: 999, peers: m },
        );
        assert_eq!(heard.len(), MAX_GOSSIP_REPORTERS);
        assert!(!heard.contains_key(&[0u8; 32]), "самый старый вытеснен");
        assert!(heard.contains_key(&[250u8; 32]));
    }
}
