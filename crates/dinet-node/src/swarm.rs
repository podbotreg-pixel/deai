//! Роя-симуляция DI-NET (v0): вычисления идут ИЗ ПОЛУЧЕННЫХ wire-кадров.
//!
//! Проверяет главные гарантии M0/M1 (docs/ROADMAP.md):
//! 1. **DILoCo-расписание:** маскированные эры публикуют SecureAgg-share (0x11
//!    UPD_SHARE), редкие REVEAL-эры публикуют DP-дельты (0x22 ROBUST_INPUT).
//! 2. **Secure Aggregation:** сумма масок обнуляется точно; получатель не
//!    восстанавливает индивидуальные апдейты.
//! 3. **Byzantine-устойчивость:** 10% отравителей (уклоняются от DP-клипа)
//!    отсекаются: median norm-band → Krum-консенсус → trimmed mean.
//! 4. **Fork-choice:** чек-пойнт публикуется только если у ≥2/3 узлов качество
//!    не деградировало (EVAL_VOTE 0x31); иначе сеть остаётся на last-good.
//! 5. **Подпись кадров:** фальсифицированный/подменённый кадр выбрасывается.
//! 6. **Роутация размеров:** выход даже 40% узлов не останавливает сеть.
//!
//! Каждый узел — равный процессор эпохи (leaderless): сам считает скрининг,
//! сам голосует, сам применяет. Реплики честных узлов детерминированно
//! совпадают (одинаковые входы). Транспорт — `transport::Transport`;
//! libp2p вставится поверх того же набора сообщений.

// Стиль прототипа: явная индексация параллельных векторов (градиенты/буферы),
// tuple-структуры и драйверные API с большим числом аргументов — намеренный выбор;
// переписывать ради линта рискованно для бит-в-бит детерминизма.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use dinet_crypto::{sha256, Ed25519Signer, Signer, Verifier};
use dinet_fl::secure_agg::{aggregate, client_share, to_fx};
use dinet_fl::toy_llm::local_fit;
use dinet_fl::toy_llm::toy_world::{byz_batch, honesty_batch};
use dinet_fl::toy_llm::{
    carrier_batch, dequant_logits, kd_fit, quant_logits, watermark_onehot, watermark_target,
    LoRAAdapter, Sample, ToyBase, ToyModel, V,
};
use dinet_fl::{krum_select, norm2, Lcg};
use dinet_proto::{Frame, MsgType, Payload, SENDER_LEN};

use crate::registry_phase::{era_notary_collect, era_notary_seal};
use crate::reg_sync::{reg_sync_rounds, NET_SYNC_PAUSE_MS, NET_SYNC_ROUNDS};
use crate::reputation::{check_pot, PeerRep, POT_BAN_FAULTS};
use crate::transport::{Transport, CH_ANNOUNCE, CH_CARRIER, CH_LAZY, CH_SHARES, CH_VOTES};
use dinet_registry::RegistryLog;

/// Сетевой мост асинхронен: сборы фаз ждут ожидаемый состав кадр-за-кадром
/// (собранное остаётся, повторный collect достаёт поздних). Синхронные
/// транспорты (mesh/спул) возвращают всё в первой попытке — сна в них нет.
const WIRE_ATTEMPTS: u32 = 24;
const WIRE_ATTEMPT_MS: u64 = 40;

/// EFFEKT (arXiv:2608.08138) + DSL (arXiv:2610.05378): клиент учит ЛЁГКУЮ
/// прокси-модель (а не общую), вклад в рой — carrier-логиты прокси на
/// случайных task-unrelated входах; рой пулит их медианой и дистиллирует
/// в общий адаптер (kd_fit). Веса прокси не передаются. Базис прокси —
/// НЕЗАВИСИМЫЙ от роевого world_seed (v1 — toy-архитектура; GGUF-0.5B на
/// телефоне — v2).
pub const PROXY_BASE_SEED: u64 = 0x50B;
/// K carriers DSL на эру: логиты K×V = 512 байт i8 на узел за эру.
pub const DSL_CARRIERS: usize = 64;

/// Полный 32-байтный адрес узла: это ЕГО ed25519-pubkey (самосертификация
/// без отдельного поля id). 16-битных адресов в рое больше нет — подбор
/// префикса не даёт занять чужой адрес, а один ключ = один узел.
///
/// `sim(n)` — детерминированный адрес для тестов/симуляции: pubkey ключа
/// `[n as u8; 32]` (прежняя sim-схема). В проде id всегда личный pubkey.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct NodeId(pub [u8; 32]);

impl NodeId {
    pub const fn from_bytes(b: [u8; 32]) -> Self {
        NodeId(b)
    }

    /// Адрес = ключ кадра: отдельной привязки id↔pubkey не нужно.
    pub fn from_pubkey(pk: &[u8; 32]) -> Self {
        NodeId(*pk)
    }

    /// Тестовый/симуляционный адрес (pubkey ключа `[n as u8; 32]`).
    pub fn sim(n: u16) -> Self {
        NodeId(sim_pubkey(n))
    }

    /// Короткая метка для логов/UI (НЕ идентичность и НЕ адрес).
    pub fn short(&self) -> u16 {
        u16::from_be_bytes([self.0[0], self.0[1]])
    }

    /// Первые 8 байт как число — детерминированные сиды математики.
    pub fn hash_u64(&self) -> u64 {
        u64::from_be_bytes([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ])
    }

    /// Полный hex (темы/имена файлов — без коллизий префикса).
    pub fn hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }
}

impl From<u16> for NodeId {
    fn from(n: u16) -> Self {
        NodeId::sim(n)
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04x}", self.short())
    }
}

impl fmt::Debug for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04x}", self.short())
    }
}

/// pubkey sim-ключа `[n as u8; 32]` (прежняя схема; теперь это NodeId).
pub(crate) fn sim_pubkey(n: u16) -> [u8; 32] {
    Ed25519Signer::from_seed(&[n as u8; 32]).pubkey()
}

#[derive(Debug, Clone, Copy)]
pub struct SimConfig {
    pub train_steps: u32,
    pub lr: f32,
    pub max_norm: f32,
    pub sigma: f32,
    pub byzantine_pct: f32,
    /// интервал REVEAL-эры (DiLoCo: редкие тяжёлые раунды)
    pub reveal_every: u32,
    /// норм-полоса: доли МЕДИАНЫ честных норм (poison-heavy вылетает по ratio)
    pub norm_min: f32,
    pub norm_max: f32,
    /// порог Krum-консенсуса: drop при distance > ratio × медианы
    pub krum_ratio: f32,
    pub eval_size: u32,
    /// кусок блоба чек-пойнта для torrent-репликации (байтов).
    pub blob_chunk_len: u32,
    /// доля lazy-аудита masked-эры (v1.3 роли): ceil(pct × (N−1)) прочих
    /// узлов перепроверяют анонс агрегатора (0.10 → «10% аудит»).
    pub audit_pct: f32,
    /// сид CamoMark-watermark (поведенческий знак происхождения чек-
    /// пойнтов; вшивается KD'ом каждую эру). В v1 мир один — сид равен
    /// world_seed; рой с другим сидом даёт другой знак. 0 = знак
    /// отключён (экспериментальные рои).
    pub wm_seed: u64,
    /// Бюджет ε на узел (последовательная композиция reveal-релизов).
    /// `INFINITY` — без ограничения (совместимость/эксперименты).
    pub dp_budget: f32,
    /// δ гауссова механизма (вероятность нарушения).
    pub dp_delta: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        SimConfig {
            train_steps: 150,
            lr: 0.35,
            max_norm: 2.0,
            sigma: 0.002,
            byzantine_pct: 0.10,
            reveal_every: 4,
            norm_min: 0.25,
            norm_max: 3.0,
            krum_ratio: 2.5,
            eval_size: 96,
            blob_chunk_len: 8192,
            audit_pct: 0.10,
            wm_seed: WATERMARK_SEED,
            // ε одного релиза при σ=0.002, Δ=4, δ=1e-5 ≈ 9.7e3; бюджет
            // ~100 reveal-эр. Практическая приватность требует большего σ.
            dp_budget: 1_000_000.0,
            dp_delta: 1e-5,
        }
    }
}

/// Узел (leaderless: каждый считает всё из полученных кадров).
pub struct Node {
    pub id: NodeId,
    pub signer: Box<dyn Signer>,
    pub base: ToyBase,
    pub adapter: LoRAAdapter,
    /// ЛОКАЛЬНАЯ карта доверия к пирам (P1): PoT-lite, скрининг, голоса,
    /// аудиты. Не консенсус и не переносится на провод; каждый узел
    /// обновляет её из собранных подписанных кадров. Пустая у новичка.
    pub reps: BTreeMap<NodeId, PeerRep>,
    /// hash последнего принятого чек-пойнта (цепочка parent_id)
    pub last_cp: [u8; 32],
    /// сколько подделанных кадров выбрасывал этот узел
    pub rejected_frames: u32,
    /// израсходованный ε (последовательная композиция reveal-релизов)
    pub dp_eps_spent: f32,
    /// число индивидуальных reveal-релизов (для отчётов/тестов)
    pub dp_releases: u32,
    /// sim-метка отравителя
    pub byz: bool,
    /// Числовая метка sim-узла (для детерминированных батчей/сидов).
    /// В проде None: математика сеется от полного NodeId. Это НЕ адрес
    /// и не идентичность — только воспроизводимость тестов.
    pub sim_label: Option<u16>,
    /// склад кусков чек-пойнтов (torrent): manifest_id → (манифест, куски).
    pub blobs: crate::blob_torrent::BlobStore,
    /// РЕАЛЬНЫЕ данные клиента (диалоги чата, dtype `Sample`): Some —
    /// local_batch отдаёт их вместо sim-честного/отравленного батча.
    /// Точка прикрепления клиента-пользователя: dinet-client::pair_to_sample.
    pub batch_override: Option<Vec<Sample>>,
    /// X25519-секрет маскирования secure_agg, выведенный ИЗ ЛИЧНОГО
    /// ключа узла (единый ed25519 seed → RFC-конверсия в X25519;
    /// dinet_crypto::x25519_from_ed25519_seed). Есть у всех узлов:
    /// sim-ключ выводится из своего seed, реальный — из личного.
    pub x_sk: Option<dinet_crypto::X25519Key>,
    /// КНИГА КЛЮЧЕЙ узла (v1: TOFU-волна состава --net заполняет реальными
    /// pubkey, id = произвол владельца ключа, самосертированный роя-адрес).
    /// Sim-узлы держат ПУСТУЮ — фазы тогда выводят книгу детерминировано
    /// из id (peer_book_ids), прежнее поведение по умолчанию. Книга не
    /// Clone (Box<dyn Verifier>) — на местах вызова decode переносится
    /// std::mem::take'ом (см. decode_with_book).
    pub book: PeerBook,
    /// ПОСТОЯННЫЙ АККУМУЛЯТОР БАРОВ (эра, минёр, фаза) → кто отозвался.
    /// Каналы lossy (любой collect сносит всё, что не совпало с текущим
    /// (бар, фаза)) — накопитель делает бары ДОЛГОВЕЧНЫМИ: чужофазные
    /// и чужоэрные бары переждают свой момент и достаются соседним фазам
    /// и будущим приглашениям (иначе приглашение эры N теряется в хвосте
    /// эры N-1, состав расходится). Чистится по завершении эры (run_net_era).
    pub bars: BTreeMap<(u32, NodeId, u8), Vec<NodeId>>,
    /// ЛИЧНАЯ лёгкая прокси узла (EFFEKT): адаптер на независимом базисе
    /// `proxy_base()`, учится СВОИМ батчем эры, накапливается через эры.
    /// В чек-пойнт НЕ входит (вклад — carrier-логиты, DSL); телефон
    /// персистит её между сессиями в KV «рой:proxy».
    pub proxy: LoRAAdapter,
}

impl Node {
    /// Sim/тестовый узел: ключ детерминирован из `[id as u8; 32]`, адрес
    /// (`NodeId`) — pubkey этого ключа. `id` — только числовая метка для
    /// воспроизводимости батчей, в провод она не попадает.
    pub fn new(id: u16, world_seed: u64, byz: bool) -> Node {
        let seed = [id as u8; 32];
        let signer = Ed25519Signer::from_seed(&seed);
        let nid = NodeId::from_pubkey(&signer.pubkey());
        Node {
            id: nid,
            signer: Box::new(signer),
            base: ToyBase::from_seed(world_seed),
            // ОБЩИЙ LoRA-init для всех узлов (FedIT-принцип: дельты узлов
            // сравнимы при усреднении только от одинаковой точки старта).
            adapter: LoRAAdapter::lora_init(42),
            reps: BTreeMap::new(),
            last_cp: [0u8; 32],
            rejected_frames: 0,
            dp_eps_spent: 0.0,
            dp_releases: 0,
            byz,
            sim_label: Some(id),
            blobs: crate::blob_torrent::BlobStore::default(),
            batch_override: None,
            x_sk: Some(dinet_crypto::x25519_from_ed25519_seed(&seed)),
            book: PeerBook::empty(),
            bars: BTreeMap::new(),
            // ОБЩИЙ init прокси у всех узлов (детерминизм реплик: одинаковые
            // сиды → одинаковые прокси-траектории)
            proxy: LoRAAdapter::lora_init(PROXY_BASE_SEED),
        }
    }

    /// РЕАЛЬНЫЙ узел: личный seed → ed25519-ключ, `NodeId` = pubkey.
    /// Подпись, адрес и X25519-секрет выводятся из ОДНОГО seed — узел
    /// не может «сменить id» без смены ключа.
    pub fn with_seed(seed: [u8; 32], world_seed: u64, byz: bool) -> Node {
        let signer = Ed25519Signer::from_seed(&seed);
        let nid = NodeId::from_pubkey(&signer.pubkey());
        let mut node = Node::new(0, world_seed, byz);
        node.id = nid;
        node.signer = Box::new(signer);
        node.sim_label = None;
        node.x_sk = Some(dinet_crypto::x25519_from_ed25519_seed(&seed));
        node
    }

    /// Детерминированное число для сидов математики: sim-метка, иначе
    /// первые 8 байт полного адреса.
    pub fn det(&self) -> u64 {
        self.sim_label.map(u64::from).unwrap_or_else(|| self.id.hash_u64())
    }

    /// Локальная репутация пира; неизвестный ключ — нейтральный новичок.
    pub fn rep_of(&self, id: NodeId) -> PeerRep {
        self.reps.get(&id).copied().unwrap_or_default()
    }

    /// Вес голоса пира в локальном кворуме (1..=3).
    pub fn vote_weight(&self, id: NodeId) -> u32 {
        self.rep_of(id).vote_weight()
    }

    /// Мутабельная запись репутации: событие само двигает затухание по эре.
    fn rep_mut(&mut self, id: NodeId) -> &mut PeerRep {
        self.reps.entry(id).or_default()
    }

    fn local_batch(&self, n: u32) -> Vec<Sample> {
        if let Some(real) = &self.batch_override {
            return real.clone();
        }
        if self.byz {
            byz_batch(n, 9_001 + self.det())
        } else {
            honesty_batch(n, 1_001 + self.det())
        }
    }
}

/// PeerBook: sender (публичный ключ кадра) → проверка подписи.
/// Только публичные ключи — чужих секретов узел не знает никогда.
#[derive(Default)]
pub struct PeerBook {
    pub(crate) verifiers: BTreeMap<[u8; SENDER_LEN], Box<dyn Verifier>>,
    /// sim-привязка pubkey → NodeId (v1: NodeId сам выводит из DID/DHT)
    pub(crate) nid_by_sender: BTreeMap<[u8; SENDER_LEN], NodeId>,
    /// Обратная привязка NodeId → pubkey: один id не может принадлежать
    /// двум ключам. Коллизия (в т.ч. подбор 16-битного префикса) не
    /// заносится — иначе два узла давали бы вклады под одним id.
    pub(crate) sender_by_nid: BTreeMap<NodeId, [u8; SENDER_LEN]>,
    collisions: u32,
}

impl PeerBook {
    pub fn dids(&self) -> Vec<String> {
        self.verifiers.values().map(|v| v.did()).collect()
    }

    /// Пустая книга (для старта новичка).
    pub fn empty() -> PeerBook {
        PeerBook {
            verifiers: BTreeMap::new(),
            nid_by_sender: BTreeMap::new(),
            sender_by_nid: BTreeMap::new(),
            collisions: 0,
        }
    }

    /// Занести верификатор ключа. `nid` — роевой адрес, если он известен
    /// (иначе разбирается рутинг позже:belongsTo §Hello/PEX фаза J).
    /// Возврат `false` — id уже занят ДРУГИМ ключом (коллизия); ключ не
    /// заносится, чтобы не смешивать вклады двух узлов под одним id.
    pub fn enroll(&mut self, sender: [u8; 32], nid: Option<NodeId>) -> bool {
        if let Some(id) = nid {
            if let Some(owner) = self.sender_by_nid.get(&id) {
                if *owner != sender {
                    self.collisions += 1;
                    return false;
                }
            }
            // Ключ сменил id (PEX/повторный Hello): снимаем старую привязку.
            if let Some(old) = self.nid_by_sender.get(&sender) {
                if *old != id {
                    self.sender_by_nid.remove(old);
                }
            }
        }
        if let Some(v) = dinet_crypto::Ed25519Verifier::new(sender) {
            self.verifiers.insert(sender, Box::new(v));
        }
        if let Some(id) = nid {
            self.nid_by_sender.insert(sender, id);
            self.sender_by_nid.insert(id, sender);
        }
        true
    }

    /// Сколько раз отклоняли чужой ключ, претендующий на занятый NodeId.
    pub fn collisions(&self) -> u32 {
        self.collisions
    }

    /// Ключ уже в книге?
    pub fn knows(&self, sender: &[u8; 32]) -> bool {
        self.verifiers.contains_key(sender)
    }

    /// Занесённые ключи (дид-идентификаторы 32 байта).
    pub fn senders(&self) -> Vec<[u8; 32]> {
        self.verifiers.keys().copied().collect()
    }

    /// Верификатор конкретного ключа (если занесён).
    pub fn verifier(&self, sender: &[u8; 32]) -> Option<&dyn Verifier> {
        self.verifiers.get(sender).map(|b| b.as_ref())
    }

    /// Число занесённых ключей.
    pub fn len(&self) -> usize {
        self.verifiers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.verifiers.is_empty()
    }
}

/// decode по книге УЗЛА: у v1-клиента (--net webchat) своя книга
/// (TOFU-волна состава), у sim-узла пустая → детерминированный вывод
/// из id (peer_book_ids, прежнее поведение). Книга не Clone
/// (Box<dyn Verifier>) — на время вызова переносится из/в узла
/// std::mem::take'ом, после разбора вправляется на место строго та же.
pub(crate) fn decode_with_book(
    me: &mut Node,
    all_ids: &[NodeId],
    wire: Vec<Vec<u8>>,
) -> Vec<(NodeId, Payload)> {
    let saved = std::mem::take(&mut me.book);
    if saved.is_empty() {
        // sim: книга выводится из id, поле узла остаётся пустым (было так)
        let book = peer_book_ids(all_ids);
        decode_frames(me, &book, wire)
    } else {
        // v1: своя книга — на время разбора вынута, после вправлена
        let book = saved;
        let out = decode_frames(me, &book, wire);
        me.book = book;
        out
    }
}

/// КНИГА узла для ручного разбора чужих кадров (вне decode_frames):
/// своя у v1-клиента (TOFU-волна), sim-вывод из id у пустой. Возврат —
/// (книга, была ли книга СВОЯ); `book_back` вправляет исходное обратно.
/// Box<dyn Verifier> не клонируется — перенос на стеке, возврат строго.
pub(crate) fn book_take(me: &mut Node, all_ids: &[NodeId]) -> (PeerBook, bool) {
    let own = std::mem::take(&mut me.book);
    if own.is_empty() {
        (peer_book_ids(all_ids), false)
    } else {
        (own, true)
    }
}

/// Вправить книгу узла после ручного разбора (парная к book_take):
/// было СВОЁ — вернуть его; было ПУСТОЕ (sim-вывод) — не трогать вовсе:
/// в поле мог успеть дописаться новый знакомый (roster-волна в том же
/// потоке уже после take) — затирать его свежим пополнением нельзя.
pub(crate) fn book_back(me: &mut Node, book: PeerBook, was_own: bool) {
    if was_own {
        me.book = book;
    }
}

// ---------------------------------------------------------------------------
// СЕТЕВОЙ БАРЬЕР ФАЗЫ (--net): общий барьер-нити у многопроцессных
// клиентов невозможен — фазы сшиваются волнами подписанных баров
// (EraBar 0x5D поверх CH_BARRIER). GossipLink не даёт loopback —
// СВОЙ голос вещающий узел считает прямо здесь (push себя).
// ---------------------------------------------------------------------------

/// Бар ОДНОЙ ФАЗЫ (фаза 0 — приглашение к эре). Полного состава НЕ ждёт:
/// приглашение должно ловиться и узлами БЕЗ материала (net_wait_bar).
/// `era`/`miner` едут в кадре явно: полный 32-байтный минёр в 32 байта
/// `era_id` больше не влезает, и хешировать их нельзя — приёмник должен
/// разложить бар по ключу (эра, минёр, фаза).
pub fn net_bar_one(
    me: &mut Node,
    transport: &mut dyn Transport,
    era: u32,
    miner: NodeId,
    phase: u8,
) {
    let frame = sign_frame(me, MsgType::EraBar, Payload::EraBar { era, miner: miner.0, phase });
    transport.send(crate::transport::CH_BARRIER, me.id, None, &frame);
}

/// Полный барьер фазы: вещает СВОЙ бар (свой голос учтён — loopback нет)
/// и копит бары прочих до полного состава (окна WIRE_ATTEMPTS).
/// Возврат true — полный состав отдался этой фазе (иначе — идти с
/// частичным: эра продолжается, кворумы фаз решают последние).
pub fn net_bar(
    me: &mut Node,
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    miner: NodeId,
    phase: u8,
) -> bool {
    net_bar_one(me, transport, era, miner, phase);
    net_wait_bar(me, all_ids, transport, era, miner, phase)
}

// ---------------------------------------------------------------------------
// СЕТЕВАЯ ЭРА (--net): ход фаз А..F с сетевыми барами вместо общего
// барьера-нити. Единый путь многопроцессного клиента: интернет-чат
// `--net` и p2p-драйвер эр зовут один и тот же `run_net_era`.
// Перед вызовом: состав settle'нут волной (книга узла заполнена), `era`
// и `miner` — с бар-фазы-0 (собственное решение минёра или принятое
// приглашение). cfg у всех участников ОДИН (reveal_every = ритм reveal).
// ---------------------------------------------------------------------------

/// Один сетевой узел проходит фазу эры целиком (в процессе ровно один
/// узел); границами фаз вещает/копит бары. Фазам без разницы, минёр узел
/// или вошедший: каждый отмечает своё участие барами, чужие бары той же
/// (эта эра, эта фаза) лишь ускоряют сбор состава. Возврат — отчёт эры.
pub fn run_net_era(
    mine: &mut [Node],
    roster: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    miner: NodeId,
    cfg: &SimConfig,
    seed: u64,
    reg: &mut RegistryLog,
) -> EraReport {
    assert_eq!(mine.len(), 1, "сетевая эра многопроцессного клиента: 1 узел");
    // фаза 0: минёр вещает приглашение (при начале эры), вошедший просто
    // отмечает участие — идемпотентно, лишний бар безвреден
    net_bar(&mut mine[0], roster, transport, era, miner, 0);

    // --- ФАЗА A: локальный fit + публикация доли
    let _ = era_publish(mine, roster, transport, era, cfg, seed);
    net_bar(&mut mine[0], roster, transport, era, miner, 1);

    // --- ФАЗЫ B+C: сбор долей → скрининг → (reveal) голоса; (masked) роли
    let mids = era_collect_and_vote(mine, roster, transport, era, cfg, None);
    net_bar(&mut mine[0], roster, transport, era, miner, 2);

    // --- ФАЗА D: кворум/анонс (reveal), AggCommit + LazyAudit (masked)
    let mids = era_audit(mine, roster, transport, era, cfg, mids);
    net_bar(&mut mine[0], roster, transport, era, miner, 3);

    // --- ФАЗА D+ (DSL/EFFEKT): пул carrier-логитов (публикация была в
    //     фазе A) → медиана роя → KD в общий адаптер. ДО отчёта: acc-
    //     отчёт отражает эффект.
    era_dsl_kd(mine, roster, transport, era, cfg);
    net_bar(&mut mine[0], roster, transport, era, miner, 4);

    // --- ФАЗА E: отчёт (счётчики аудита дописываются в mids)
    let mut mids = mids;
    let mut reps = era_report(mine, roster, transport, era, cfg, &mut mids);
    net_bar(&mut mine[0], roster, transport, era, miner, 5);

    // --- ФАЗА F: печать reveal-эры в реестр клиента (шов между рассылкой
    //     и сбором печатей держит бар: мост асинхронен)
    if (era + 1).is_multiple_of(cfg.reveal_every) {
        // ФАЗА H (догон) — ДО печати: все участники уже на барьере 5,
        // головы зафиксированы, эра ещё не добавила запись. Вошедший с
        // середины получает хвост у пиров и печатает с ТОЙ ЖЕ головой;
        // append на чужих байтах заново проверяет цепочку/подписи/кворум.
        let (rounds, pause) = if transport.async_delivery() {
            (NET_SYNC_ROUNDS, NET_SYNC_PAUSE_MS)
        } else {
            (1, 0)
        };
        reg_sync_rounds(
            mine,
            roster,
            transport,
            std::slice::from_mut(reg),
            rounds,
            pause,
        );
        era_notary_seal(mine, roster, transport, era, cfg, &mids, std::slice::from_mut(reg));
        net_bar(&mut mine[0], roster, transport, era, miner, 6);
        era_notary_collect(mine, roster, transport, era, cfg, &mids, std::slice::from_mut(reg));
    }
    net_bar(&mut mine[0], roster, transport, era, miner, 7);
    // Бар-дальнобойщик этой эры отработал: записи эры ≤ текущей ушли,
    // будущие эры живут до их времени (накопитель не растёт).
    mine[0].bars.retain(|(en, _, _), _| *en > era);
    reps.pop().expect("фаза E всегда даёт отчёт своего узла")
}

/// ПРИЁМ барьера (вещать нельзя: узел без материала ждёт приглашения
/// фазы 0 от минёра эры). Копит подписанные бары до полного состава;
/// числа баров не накапливаются сквозь эры — каждая эра чистый счёт.
pub fn net_wait_bar(
    me: &mut Node,
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    miner: NodeId,
    phase: u8,
) -> bool {
    let want = all_ids.len().max(1);
    for attempt in 0..WIRE_ATTEMPTS {
        bar_absorb(me, all_ids, transport.collect(crate::transport::CH_BARRIER, me.id));
        // свой голос учтён сам (GossipLink не отражает собственные кадры)
        if bars_ready(me, era, miner, phase, want) {
            return true;
        }
        if attempt + 1 < WIRE_ATTEMPTS {
            std::thread::sleep(std::time::Duration::from_millis(WIRE_ATTEMPT_MS));
        }
    }
    bars_ready(me, era, miner, phase, want)
}

/// Пополнить накопитель баров (БЕЗ потерь: любой увиденный бар остаётся
/// в Node.bars — чужофазные и чужоэрные переждают свой момент: их достают
/// соседние фазы и будущие приглашения; раньше дрейн их уничтожал).
pub fn bar_absorb(me: &mut Node, all_ids: &[NodeId], wire: Vec<Vec<u8>>) {
    for (nid, pl) in decode_with_book(me, all_ids, wire) {
        if let Payload::EraBar { era, miner, phase } = pl {
            let v = me.bars.entry((era, NodeId(miner), phase)).or_default();
            if !v.contains(&nid) {
                v.push(nid);
            }
        }
    }
}

/// Полный состав фазы (эра `n`, минёр `m`, фаза `phase`) в накопителе?
fn bars_ready(me: &Node, n: u32, m: NodeId, phase: u8, want: usize) -> bool {
    me.bars.get(&(n, m, phase)).is_some_and(|v| v.len() + 1 >= want)
}

/// PeerBook по узлам этого процесса (тесты).
#[cfg(test)]
fn peer_book(nodes: &[Node]) -> PeerBook {
    let ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
    peer_book_ids(&ids)
}

/// PeerBook по известным id роя (sim: ключи выводятся ДЕТЕРМЕНИРОВАНО из id;
/// настоящий клиент обменивается реальными pubkey при handshake).
pub(crate) fn peer_book_ids(ids: &[NodeId]) -> PeerBook {
    let mut b = PeerBook {
        verifiers: BTreeMap::new(),
        nid_by_sender: BTreeMap::new(),
        sender_by_nid: BTreeMap::new(),
        collisions: 0,
    };
    for &id in ids {
        if let Some(v) = dinet_crypto::Ed25519Verifier::new(id.0) {
            b.verifiers.insert(id.0, Box::new(v));
            b.nid_by_sender.insert(id.0, id);
            b.sender_by_nid.insert(id, id.0);
        }
    }
    b
}

/// Вклад masked-эры (SecureAgg-share по wire).
#[derive(Debug, Clone)]
pub struct ShareEntry {
    pub node: NodeId,
    pub fx: Vec<i64>,
}

/// Вклад reveal-эры (DP'd дельта + норма по wire).
#[derive(Debug, Clone)]
pub struct RevealEntry {
    pub node: NodeId,
    pub delta: Vec<f32>,
    pub norm: f32,
    /// Заявленные шаги локального обучения (PoT-lite; проверяется в
    /// `era_collect_and_vote`, а не принимается на веру).
    pub steps: u32,
}

/// Отчёт эпохи (репортёр — узел 0 как один из равных).
#[derive(Debug, Clone)]
pub struct EraReport {
    pub era: u32,
    pub was_reveal: bool,
    pub contributors: usize,
    pub dropped: Vec<NodeId>,
    /// Отбракованные PoT-lite: ложные `steps`/нечисловые значения или
    /// локальный бан после серии нарушений. Входят и в `dropped`;
    /// отдельный список — для логов/аудита.
    pub pot_bad: Vec<NodeId>,
    pub checkpoint_id: Option<[u8; 32]>,
    pub accuracy_before: f32,
    pub accuracy_after: f32,
    pub mean_norm: f32,
    /// masked-эра (v1.3): «агрегация эры честна» по своей роли —
    /// агрегатор/аудитор сверяли сами, passive — по кворуму аудиторов.
    pub masked_sum_ok: bool,
    /// Ротация v1.3: агрегатор эры (None в reveal-эрах — там все считают сами).
    pub aggregator: Option<NodeId>,
    /// Роль этого узла в masked-эре.
    pub role: EraRole,
    /// lazy-audit: сколько pass/fail-вердиктов узел видел (masked-эры).
    pub audits_pass: u8,
    pub audits_fail: u8,
    /// Локальная карта доверия после эры (наблюдаемость): проверенные
    /// (`score ≥ TRUSTED_SCORE`) и наказанные (`score < 0`) ключи.
    pub trusted_peers: usize,
    pub penalized_peers: usize,
}

#[must_use]
pub fn accuracy(model: &ToyModel, eval: &[Sample]) -> f32 {
    let hits: u32 = eval
        .iter()
        .filter(|s| model.predict(&s.tokens) == s.chosen)
        .count() as u32;
    hits as f32 / eval.len() as f32
}

// ---------------------------------------------------------------------------
// Wire: сборка и проверка кадров
// ---------------------------------------------------------------------------

pub(crate) fn era_hash32(era: u32) -> [u8; 32] {
    let mut b = b"dinet-era|".to_vec();
    b.extend_from_slice(&era.to_le_bytes());
    sha256(&b)
}

pub(crate) fn cand_hash32(era: u32, agg_delta: &[f32]) -> [u8; 32] {
    let mut b = b"dinet-cand|".to_vec();
    b.extend_from_slice(&era.to_le_bytes());
    for v in agg_delta {
        b.extend_from_slice(&v.to_le_bytes());
    }
    sha256(&b)
}

fn fx_to_bytes(fx: &[i64]) -> Vec<u8> {
    fx.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Вклад эры на канале SHARES: UpdShare (masked) / RobustInput (reveal) —
/// для ожидания полного состава в сборе фаз B/C.
fn era_input(p: &Payload, ehash: [u8; 32], was_reveal: bool) -> bool {
    match p {
        Payload::UpdShare { era_id, .. } => *era_id == ehash && !was_reveal,
        Payload::RobustInput { era_id, .. } => *era_id == ehash && was_reveal,
        _ => false,
    }
}

fn bytes_to_fx(b: &[u8]) -> Vec<i64> {
    b.as_chunks::<8>().0.iter()
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

pub(crate) fn sign_frame(node: &Node, mt: MsgType, payload: Payload) -> Vec<u8> {
    let sender = node.signer.pubkey();
    let frame = Frame { msg_type: mt, sender, sig: [0u8; 64], payload };
    let body = frame.encode_payload().expect("payload помещается в лимит");
    let sig = node.signer.sign(&body);
    frame.encode_with_sender_sig(&sender, &sig).expect("кадр в лимите")
}

/// Разобрать входящие кадры: verify → Payload. Подделка = отбраковка.
/// Возвращает (NodeId, payload); reject учитывается в me.rejected_frames.
pub fn decode_frames(
    me: &mut Node,
    book: &PeerBook,
    wire: Vec<Vec<u8>>,
) -> Vec<(NodeId, Payload)> {
    let mut out = Vec::new();
    for w in wire {
        match Frame::decode(&w) {
            Err(_) => me.rejected_frames += 1,
            Ok(f) => {
                let body = match f.encode_payload() {
                    Ok(b) => b,
                    Err(_) => {
                        me.rejected_frames += 1;
                        continue;
                    }
                };
                match (book.verifiers.get(&f.sender), book.nid_by_sender.get(&f.sender)) {
                    (Some(v), Some(nid)) => {
                        if v.verify(&body, &f.sig) {
                            out.push((*nid, f.payload));
                        } else {
                            me.rejected_frames += 1;
                        }
                    }
                    _ => me.rejected_frames += 1,
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Robust-скрининг (reveal-эра)
// ---------------------------------------------------------------------------

/// norm band (по медиане) → Krum-консенсус → компонентный trimmed mean.
/// Возврат: (accepted nodes, dropped nodes, mean_delta).
pub fn robust_screen(
    contribs: &[RevealEntry],
    cfg: &SimConfig,
) -> (Vec<NodeId>, Vec<NodeId>, Vec<f32>) {
    let mut accepted: Vec<&RevealEntry> = Vec::new();
    let mut dropped: Vec<NodeId> = Vec::new();
    if contribs.is_empty() {
        return (Vec::new(), Vec::new(), vec![0.0; LoRAAdapter::num_params()]);
    }

    let mut norms: Vec<f32> = contribs.iter().map(|c| c.norm).collect();
    norms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = norms[norms.len() / 2].max(1e-6);
    let band = (median * cfg.norm_min, median * cfg.norm_max);

    for c in contribs {
        if c.norm >= band.0 && c.norm <= band.1 {
            accepted.push(c);
        } else {
            dropped.push(c.node);
        }
    }

    // Krum-консенсус: центр «скопления честных»; отдалённые отсекаются
    // (стандартное требование f < n/2).
    let deltas: Vec<Vec<f32>> = accepted.iter().map(|c| c.delta.clone()).collect();
    if deltas.len() >= 5 {
        let center_idx = krum_select(&deltas, 2).unwrap_or(0);
        let center = &deltas[center_idx];
        let dists: Vec<f32> = deltas
            .iter()
            .map(|d| norm2(&sub(d, center)))
            .collect();
        let mut sorted = dists.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted[sorted.len() / 2].max(1e-6);
        let threshold = med * cfg.krum_ratio;
        let suspects: Vec<NodeId> = dists
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > threshold)
            .map(|(k, _)| accepted[k].node)
            .collect();
        for s in suspects {
            if !dropped.contains(&s) {
                dropped.push(s);
            }
            accepted.retain(|c| c.node != s);
        }
    }

    // компонентный trimmed mean (β=1 с каждого края)
    let mut out = vec![0.0f32; LoRAAdapter::num_params()];
    if !accepted.is_empty() {
        let mut col: Vec<f32> = Vec::with_capacity(accepted.len());
        for d in 0..out.len() {
            col.clear();
            for c in &accepted {
                col.push(c.delta[d]);
            }
            col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = col.len();
            if n == 1 {
                out[d] = col[0];
                continue;
            }
            let lo = if n >= 3 { 1.min(n / 2) } else { 0 };
            let hi = n - lo;
            if hi <= lo {
                continue;
            }
            out[d] = col[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
        }
    }
    let acc_ids = accepted.iter().map(|c| c.node).collect();
    (acc_ids, dropped, out)
}

fn sub(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
}

/// Инвариант Secure Agg: сумма masked shares == Σθ (truth известен только
/// симуляционному харнесу; настоящая сеть проверяет mask-constraint иначе).
fn collab_masked_check(shares: &[ShareEntry], truths: &[(NodeId, Vec<f32>, Vec<i64>)]) -> bool {
    let fx_only: Vec<Vec<i64>> = shares.iter().map(|s| s.fx.clone()).collect();
    let agg = aggregate(&fx_only);
    let mut plain = vec![0i64; truths.first().map(|t| t.2.len()).unwrap_or(0)];
    for (_n, _d, fx) in truths {
        for (a, b) in plain.iter_mut().zip(fx.iter()) {
            *a = a.wrapping_add(*b);
        }
    }
    agg == plain
}

// ---------------------------------------------------------------------------
// Эпоха: фазы A–E через транспорт (никаких прямых вызовов между узлами)
// ---------------------------------------------------------------------------

/// Plain-дельты эпохи (truth харнеса: run_era сверяет с masked-суммой).
pub type Truth = (NodeId, Vec<f32>, Vec<i64>);

/// Роль узла в masked-эре (ротация v1.3): агрегатор, ленивый аудитор или
/// пассивный (верит кворуму аудиторов). В reveal-эрах все Passive —
/// DiLoCo-тяжёлый раунд каждый считает сам.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EraRole {
    Aggregator,
    Auditor,
    Passive,
}

/// Промежуточное состояние узла после фаз B/C (вход tally-фазы).
#[derive(Debug, Clone)]
pub struct MidNode {
    pub contributors: usize,
    pub dropped: Vec<NodeId>,
    /// Отбракованные PoT-lite/локально забаненные (отдельно от norm/Krum).
    pub pot_bad: Vec<NodeId>,
    pub agg_delta: Vec<f32>,
    pub mean_norm: f32,
    pub masked_ok: bool,
    pub before_replica: LoRAAdapter,
    pub vote: Option<Vote>,
    /// Ротация v1.3: СОБСТВЕННЫЕ роли этой эры верны (my role).
    pub role: EraRole,
    /// Хэш оглашённой masked-суммы (AggCommit агрегатора; masked-эра).
    pub agg_hash: Option<[u8; 32]>,
    /// Собранные СВОИ ShareEntry (аудиторы пересчитывают из них в фазе D).
    pub shares: Vec<ShareEntry>,
    /// lazy-audit: сколько аудиторских вердиктов pass/fail узел видел в фазе E.
    pub n_audits_pass: u8,
    pub n_audits_fail: u8,
}

/// Собственный голос узла (для tally).
#[derive(Debug, Clone)]
pub struct Vote {
    pub candhash: [u8; 32],
    /// точность «моя реплика + дельта» — гейт accept (локальная семантика)
    pub cand_acc: f32,
    /// точность «общий init + дельта» — канон нотарной записи
    /// (не зависит от истории входа узла в рой)
    pub canon_acc: f32,
    pub accept: bool,
    pub agg_delta: Vec<f32>,
}

/// ФАЗА A: Publish — локальный fit + подписанный wire-кадр (broadcast).
/// Возврат: plain-дельты СВОИХ узлов (truth; харнесу/тегам проверки).
pub fn era_publish(
    mine: &mut [Node],
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
    seed: u64,
) -> Vec<Truth> {
    let was_reveal = (era + 1).is_multiple_of(cfg.reveal_every);
    let ehash = era_hash32(era);
    // X25519-ключи роя: парный секрет secure_agg v1 = РЕАЛЬНЫЙ Диффи-Хеллман
    // (маскирование от ЛИЧНЫХ ed25519-ключей узлов, а не sim-вывода)
    let xk = peer_keys(all_ids, mine);
    let peers: Vec<([u8; 32], [u8; 32])> = all_ids
        .iter()
        .filter_map(|&id| xk.get(&id).map(|k| (id.0, k.pk)))
        .collect();
    // ε одного индивидуального reveal-релиза (Δ = 2·max_norm: замена
    // одного сэмпла меняет клипованную дельту не больше чем на 2·норму).
    let dp_eps = crate::dp::gaussian_epsilon(2.0 * cfg.max_norm, cfg.sigma, cfg.dp_delta);
    let mut truths: Vec<Truth> = Vec::with_capacity(mine.len());
    for node in mine.iter_mut() {
        let batch = node.local_batch(64);
        let max_norm = if node.byz { 1_000_000.0 } else { cfg.max_norm };
        // u64-арифметика: sim-метка или полный id, без усечения до u32.
        let rng_seed =
            seed ^ (era as u64).wrapping_mul(0x9E37_79B9).wrapping_mul(7 + node.det());
        let mut rng = Lcg::new(rng_seed);
        let fit = local_fit(
            &node.base,
            &node.adapter,
            &batch,
            cfg.train_steps,
            cfg.lr,
            2.0, // margin_preference (saturating hinge)
            max_norm,
            cfg.sigma,
            &mut rng,
        );
        let fx: Vec<i64> = fit.delta.iter().map(|&x| to_fx(x)).collect();
        truths.push((node.id, fit.delta.clone(), fx.clone()));
        if was_reveal {
            // Бюджет исчерпан — узел воздерживается от индивидуального
            // релиза (masked-эры идут дальше через secure-agg). Молчание
            // не раскрывает дельту; коллекторы переживут недобор.
            if node.dp_eps_spent + dp_eps <= cfg.dp_budget {
                node.dp_eps_spent += dp_eps;
                node.dp_releases += 1;
                let frame = sign_frame(
                    node,
                    MsgType::RobustInput,
                    Payload::RobustInput {
                        era_id: ehash,
                        delta: fit.delta.clone(),
                        norm: fit.raw_norm,
                        steps: fit.steps,
                    },
                );
                transport.send(CH_SHARES, node.id, None, &frame);
            }
        } else {
            let sk = &xk[&node.id].sk;
            let share = client_share(node.id.0, sk, &peers, &fx);
            let mut nonce = [0u8; 16];
            nonce.copy_from_slice(&node.id.0[..16]);
            let frame = sign_frame(
                node,
                MsgType::UpdShare,
                Payload::UpdShare {
                    era_id: ehash,
                    agg_id: ehash,
                    c_share: fx_to_bytes(&share),
                    nonce,
                },
            );
            transport.send(CH_SHARES, node.id, None, &frame);
        }
    }
    // --- Фаза A+ (DSL/EFFEKT): прокси-фит + публикация carrier-логитов
    // (все стороны публикуют ДО любых сборов — скрещивание фаз сохраняется)
    era_dsl_publish(mine, all_ids, transport, era, cfg);
    truths
}

/// ФАЗЫ B+C: Collect+Compute (скрининг по полученным кадрам) и собственный голос.
///
/// `checker` — только для run_era: (все plain- truths роя, id узла-репортёра);
/// партиция передаёт None (у неё нет чужих plain-дельт).
pub fn era_collect_and_vote(
    mine: &mut [Node],
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
    checker: Option<(&[Truth], NodeId)>,
) -> Vec<MidNode> {
    let was_reveal = (era + 1).is_multiple_of(cfg.reveal_every);
    let ehash = era_hash32(era);
    let mut mids = Vec::with_capacity(mine.len());
    for idx in 0..mine.len() {
        let mut payloads: Vec<(NodeId, Payload)> = Vec::new();
        // Мост асинхронен: копим вклады до полного состава (отобранные
        // остаются — повторные collect'ы достают только поздних).
        for attempt in 0..WIRE_ATTEMPTS {
            let wire = transport.collect(CH_SHARES, mine[idx].id);
            payloads.extend(decode_with_book(&mut mine[idx], all_ids, wire));
            let rel = payloads.iter().filter(|(_, p)| era_input(p, ehash, was_reveal)).count();
            if rel >= all_ids.len() {
                break;
            }
            if attempt + 1 < WIRE_ATTEMPTS {
                std::thread::sleep(std::time::Duration::from_millis(WIRE_ATTEMPT_MS));
            }
        }
        let mut shares: Vec<ShareEntry> = Vec::new();
        let mut reveals: Vec<RevealEntry> = Vec::new();
        for (nid, pl) in payloads.iter() {
            match pl {
                Payload::UpdShare { era_id, c_share, .. } if *era_id == ehash && !was_reveal => {
                    shares.push(ShareEntry { node: *nid, fx: bytes_to_fx(c_share) })
                }
                Payload::RobustInput { era_id, delta, norm, steps }
                    if *era_id == ehash && was_reveal && delta.len() == LoRAAdapter::num_params() => {
                    reveals.push(RevealEntry {
                        node: *nid,
                        delta: delta.clone(),
                        norm: *norm,
                        steps: *steps,
                    })
                }
                _ => {}
            }
        }
        shares.sort_by_key(|s| s.node);
        // Один ключ — один share: повторная маска от того же ключа ломала бы
        // secure-agg (сумма масок перестаёт обнуляться).
        shares.dedup_by_key(|s| s.node);
        reveals.sort_by_key(|r| r.node);
        // Один ключ — один вклад эры: повторный кадр (FileSpool/ретрансляция)
        // не должен удваивать вес в медиане/Krum.
        reveals.dedup_by_key(|r| r.node);
        let mut mid = MidNode {
            contributors: 0,
            dropped: Vec::new(),
            pot_bad: Vec::new(),
            agg_delta: vec![0.0; LoRAAdapter::num_params()],
            mean_norm: 0.0,
            masked_ok: true,
            before_replica: mine[idx].adapter.clone(),
            vote: None,
            role: EraRole::Passive,
            agg_hash: None,
            shares: Vec::new(),
            n_audits_pass: 0,
            n_audits_fail: 0,
        };
        if !was_reveal {
            mid.shares = shares.clone();
        }
        if was_reveal {
            let mean_norm = if reveals.is_empty() {
                0.0
            } else {
                reveals.iter().map(|r| r.norm).sum::<f32>() / reveals.len() as f32
            };
            // PoT-lite: заявленная работа проверяется ДО robust-скрининга.
            // Невалидный кадр не влияет на медиану/Krum и получает минус;
            // честный `steps == 0` (новичок без материала) не наказывается,
            // но и work-кредита не даёт.
            let mut valid: Vec<RevealEntry> = Vec::with_capacity(reveals.len());
            let mut pot_bad: Vec<NodeId> = Vec::new();
            let mut worked: BTreeSet<NodeId> = BTreeSet::new();
            for r in &reveals {
                // Своя репутация не начисляется: карта — per-PEER, а не
                // самооценка. Иначе объём собственной работы (который PoT
                // не доказывает) повышал бы вес СВОЕГО голоса в кворуме.
                let is_self = r.node == mine[idx].id;
                if !is_self && mine[idx].rep_of(r.node).pot_faults >= POT_BAN_FAULTS {
                    // ключ уже доказанно лгал о работе — вклад не принимаем
                    pot_bad.push(r.node);
                    continue;
                }
                match check_pot(r.steps, r.norm, &r.delta, cfg.train_steps) {
                    Ok(()) => {
                        let did_work = r.steps > 0;
                        if !is_self {
                            mine[idx].rep_mut(r.node).pot_valid(era, did_work);
                            if did_work {
                                worked.insert(r.node);
                            }
                        }
                        valid.push(r.clone());
                    }
                    Err(_) => {
                        // причина (`PotError::reason`) доступна диагностике;
                        // на провод она не уходит — важен сам факт нарушения
                        if !is_self {
                            mine[idx].rep_mut(r.node).pot_invalid(era);
                        }
                        pot_bad.push(r.node);
                    }
                }
            }
            let (accepted, mut dropped, agg_delta) = robust_screen(&valid, cfg);
            for &id in &accepted {
                if worked.contains(&id) {
                    mine[idx].rep_mut(id).screen_accepted(era);
                }
            }
            for &id in &dropped {
                if worked.contains(&id) {
                    mine[idx].rep_mut(id).screen_dropped(era);
                }
            }
            dropped.extend(pot_bad.iter().copied());
            dropped.sort_unstable();
            dropped.dedup();
            mid.contributors = accepted.len();
            mid.pot_bad = pot_bad;
            mid.dropped = dropped;
            mid.agg_delta = agg_delta;
            mid.mean_norm = mean_norm;
        } else {
            mid.contributors = shares.len();
            mid.mean_norm = norm2(&mine[idx].adapter.as_vec());
            // РОТАЦИЯ РОЛЕЙ v1.3: детерминированный вывод из (эра, пиры) —
            // выборов нет, каждый узел сам знает свою роль. Агрегатор
            // вычисляет masked-сумму и оглашает её хэш (AggCommit 0x20);
            // ленивые аудиторы (10%) пересчитают её в фазе D из СВОИХ
            // share'ов и выставят LazyAudit (0x23); остальные верят
            // кворуму — «ленивая» агрегация без собственной работы.
            let agg_id = crate::roles::aggregator_for(all_ids, era);
            let auditors = crate::roles::auditors_for(all_ids, era, cfg.audit_pct);
            mid.role = if mine[idx].id == agg_id {
                EraRole::Aggregator
            } else if auditors.contains(&mine[idx].id) {
                EraRole::Auditor
            } else {
                EraRole::Passive
            };
            if mid.role == EraRole::Aggregator {
                let sh_fx: Vec<Vec<i64>> = shares.iter().map(|s| s.fx.clone()).collect();
                let mut sum = aggregate(&sh_fx);
                // byz-агрегатор публикует кривую сумму (подмена в fx-domain)
                if mine[idx].byz && !sum.is_empty() {
                    sum[0] = sum[0].wrapping_add(1);
                }
                let h = sha256(&fx_to_bytes(&sum));
                mid.agg_hash = Some(h);
                let frame = sign_frame(
                    &mine[idx],
                    MsgType::AggCommit,
                    Payload::AggCommit {
                        era_id: ehash,
                        agg_result_hash: h,
                        num_contrib: shares.len() as u16,
                    },
                );
                transport.send(CH_VOTES, mine[idx].id, None, &frame);
                // harness-сверка с ЧИСТОЙ правдой: в run_era репортёр —
                // агрегатор эры; poisoned sum сам же нарушит инвариант
                if let Some((truths, reporter)) = checker {
                    if mine[idx].id == reporter {
                        mid.masked_ok = collab_masked_check(&shares, truths) && !mine[idx].byz;
                    }
                }
            }
        }
        // --- Фаза C: голос на СВОЕГО кандидата (только reveal)
        if was_reveal {
            // Две точности: cand_acc — «моя реплика + дельта» (гейт accept,
            // локальная семантика), canon_acc — «общий init + дельта» для
            // нотарного канона. Узел, вошедший в рой с середины, имеет
            // другую историю адаптера; если канон брать от локальной
            // реплики, печати кворума не собираются (keeper_dynamic_join).
            let replica = mine[idx].adapter.clone();
            let eval = honesty_batch(cfg.eval_size, 77_777 + era as u64);
            let cand_acc = accuracy(
                &ToyModel {
                    base: mine[idx].base.clone(),
                    adapter: apply_delta(replica.clone(), &mid.agg_delta),
                },
                &eval,
            );
            let canon_acc = accuracy(
                &ToyModel {
                    base: mine[idx].base.clone(),
                    adapter: apply_delta(LoRAAdapter::lora_init(42), &mid.agg_delta),
                },
                &eval,
            );
            let probe_acc =
                accuracy(&ToyModel { base: mine[idx].base.clone(), adapter: replica }, &eval);
            let cand_hash = cand_hash32(era, &mid.agg_delta);
            let accept = cand_acc + 0.005 >= probe_acc;
            let frame = sign_frame(
                &mine[idx],
                MsgType::EvalVote,
                Payload::EvalVote {
                    checkpoint_id: cand_hash,
                    ppl: cand_acc,
                    pass_at_k: if accept && !mine[idx].byz { 100 } else { 0 },
                },
            );
            transport.send(CH_VOTES, mine[idx].id, None, &frame);
            mid.vote = Some(Vote {
                candhash: cand_hash,
                cand_acc,
                canon_acc,
                accept,
                agg_delta: mid.agg_delta.clone(),
            });
        }
        mids.push(mid);
    }
    mids
}

/// ФАЗА D: reveal — применить чек-пойнт под кворумом и анонсировать
/// (CH_ANNOUNCE); masked — аудиторы (ротация M1) пересчитывают
/// masked-сумму из своих share'ов и выносят LazyAudit-вердикты (CH_LAZY).
/// Отдельная функция — сетевые драйверы (dinet-p2p::swarm_net) барьерируют
/// СТРОГО между D и E: у моста доставка асинхронна, «послал → тут же
/// собрал» гонит пустой кворум (синхронные mesh/спул гонку не видят).
pub fn era_audit(
    mine: &mut [Node],
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
    mut mids: Vec<MidNode>,
) -> Vec<MidNode> {
    let was_reveal = (era + 1).is_multiple_of(cfg.reveal_every);
    let ehash = era_hash32(era);

    // --- Фаза D
    for idx in 0..mine.len() {
        if was_reveal {
            // Кворум учитывает только голоса за МОЙ кандидат эры (кадр
            // EvalVote не знает era_id — чек-пойнт-id даёт эпоху): заодно
            // отсекаются хвосты чужих голосов прошлых эр (FileSpool в
            // broadcast'ах копит кадры до sweep — LazyAudit/AggCommit
            // добавляют файлы на тот же канал).
            let my_hash = mids[idx].vote.as_ref().map(|v| v.candhash);
            // Один ключ — один голос. Карта заодно отсекает повторы кадров
            // (FileSpool/ретрансляция) и эквивокацию: любой fail от того же
            // ключа трактуется консервативно как fail.
            let mut votes: BTreeMap<NodeId, bool> = BTreeMap::new();
            // мост асинхронен: копим голоса до полного состава роя
            for attempt in 0..WIRE_ATTEMPTS {
                let wire = transport.collect(CH_VOTES, mine[idx].id);
                let payloads = decode_with_book(&mut mine[idx], all_ids, wire);
                for (nid, pl) in payloads.iter() {
                    if let Payload::EvalVote { checkpoint_id, pass_at_k, .. } = pl {
                        if Some(checkpoint_id) == my_hash.as_ref() {
                            let ok = *pass_at_k == 100;
                            votes.entry(*nid).and_modify(|v| *v &= ok).or_insert(ok);
                        }
                    }
                }
                if votes.len() >= all_ids.len() {
                    break;
                }
                if attempt + 1 < WIRE_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(WIRE_ATTEMPT_MS));
                }
            }
            // Репутация взвешивает ЛОКАЛЬНЫЙ кворум: проверенный ключ
            // считается до 3 раз, новичок/подозрительный — 1. Голос не
            // обнуляется никогда, чтобы шторм свежих ключей не срывал кворум.
            let mut accepts_w = 0u64;
            let mut seen_w = 0u64;
            for (&nid, &ok) in &votes {
                let w = u64::from(mine[idx].vote_weight(nid));
                seen_w += w;
                if ok {
                    accepts_w += w;
                }
            }
            let quorum = accepts_w * 3 >= seen_w.max(1) * 2;
            // Репутацию двигаем только по ПОЛНОМУ набору голосов: частичный
            // сбор не должен наказывать честных за «несовпадение» с кворумом
            // из-за потери кадров.
            if votes.len() >= all_ids.len() {
                for (&nid, &ok) in &votes {
                    if nid == mine[idx].id {
                        continue; // своя репутация не влияет на свой же голос
                    }
                    mine[idx].rep_mut(nid).vote(era, ok == quorum);
                }
            }
            if let Some(mv) = mids[idx].vote.clone() {
                if quorum && mv.accept {
                    mine[idx].adapter = apply_delta(mine[idx].adapter.clone(), &mv.agg_delta);
                    let parent = mine[idx].last_cp;
                    mine[idx].last_cp = mv.candhash;
                    let mut buf = Vec::with_capacity(mv.agg_delta.len() * 4);
                    for v in &mv.agg_delta {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    let frame = sign_frame(
                        &mine[idx],
                        MsgType::CheckpointAnnounce,
                        Payload::CheckpointAnnounce {
                            id: mv.candhash,
                            parent_id: parent,
                            era_id: ehash,
                            merge_recipe_hash: sha256(&buf),
                            ppl: mv.cand_acc,
                            pass_at_k: mids[idx].contributors as u8,
                        },
                    );
                    transport.send(CH_ANNOUNCE, mine[idx].id, None, &frame);
                }
            }
        } else {
            // masked-эра: собрать AggCommit агрегатора; lazy-аудитор (10%)
            // ПЕРЕСЧИТЫВАЕТ masked-сумму из СВОИХ share'ов и выносит вердикт.
            let mut agg_hash = None;
            // мост асинхронен: ждём AggCommit агрегатора ЭТОЙ эры
            for attempt in 0..WIRE_ATTEMPTS {
                let wire = transport.collect(CH_VOTES, mine[idx].id);
                let payloads = decode_with_book(&mut mine[idx], all_ids, wire);
                for (_nid, pl) in payloads.iter() {
                    if let Payload::AggCommit { era_id, agg_result_hash, .. } = pl {
                        if *era_id == ehash {
                            agg_hash = Some(*agg_result_hash);
                        }
                    }
                }
                if agg_hash.is_some() {
                    break;
                }
                if attempt + 1 < WIRE_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(WIRE_ATTEMPT_MS));
                }
            }
            mids[idx].agg_hash = agg_hash;
            if mids[idx].role == EraRole::Auditor {
                if let Some(h) = agg_hash {
                    let sh_fx: Vec<Vec<i64>> =
                        mids[idx].shares.iter().map(|s| s.fx.clone()).collect();
                    let sum = aggregate(&sh_fx);
                    let mine_h = sha256(&fx_to_bytes(&sum));
                    // byz-аудитор злонамеренно мутит против честного анонса:
                    // вердикт всегда «провалю» — v0-поведение отравителя
                    let ok = mine_h == h && !mine[idx].byz;
                    let frame = sign_frame(
                        &mine[idx],
                        MsgType::LazyAudit,
                        Payload::LazyAudit {
                            auditor_id: mine[idx].signer.pubkey(),
                            checkpoint_id: h,
                            ppl_before: 0.0,
                            ppl_after: 0.0,
                            verdict: ok,
                        },
                    );
                    // Отдельный канал: LazyAudit'ы отправляются в D, кворум
                    // собирается в E — drain'ы других каналов их не режут
                    transport.send(CH_LAZY, mine[idx].id, None, &frame);
                }
            }
        }
    }
    mids
}

/// ФАЗА E: отчёт каждого своего узла (masked — кворум аудиторских
/// вердиктов; reveal — собр announce'ов) + accuracy-замеры. `mids` — по
/// ссылке: узел дописывает аудиторские счётчики (caller-драйвер может
/// дальше отдать их же в фазу F-нотариата).
pub fn era_report(
    mine: &mut [Node],
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
    mids: &mut [MidNode],
) -> Vec<EraReport> {
    let was_reveal = (era + 1).is_multiple_of(cfg.reveal_every);
    let ehash = era_hash32(era);

    // --- Фаза E: отчёт
    let mut reports = Vec::with_capacity(mine.len());
    for idx in 0..mine.len() {
        let announcements_valid: Vec<[u8; 32]> = if was_reveal {
            // мост асинхронен: копим анонсы чек-пойнта до полного состава
            let mut announcements: Vec<[u8; 32]> = Vec::new();
            for attempt in 0..WIRE_ATTEMPTS {
                let announces = transport.collect(CH_ANNOUNCE, mine[idx].id);
                let payloads = decode_with_book(&mut mine[idx], all_ids, announces);
                for (_nid, pl) in payloads.iter() {
                    if let Payload::CheckpointAnnounce { id, era_id, .. } = pl {
                        if *era_id == ehash {
                            announcements.push(*id);
                        }
                    }
                }
                if announcements.len() >= all_ids.len() {
                    break;
                }
                if attempt + 1 < WIRE_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(WIRE_ATTEMPT_MS));
                }
            }
            announcements
        } else {
            // masked-эра: LazyAudit-кворум от аудиторов (свой канал CH_LAZY:
            // аудиторы все отсылают в D, до E — частичный drain невозможен;
            // аудиторы видят и свой вердикт — broadcast включает автора).
            // Считаются ТОЛЬКО голоса панели этой эры и только один вердикт
            // на ключ: иначе посторонний/повторный LazyAudit накручивал бы
            // pass/fail мимо ролей.
            let panel_ids = crate::roles::auditors_for(all_ids, era, cfg.audit_pct);
            let panel = panel_ids.len();
            let mut verdicts: BTreeMap<NodeId, bool> = BTreeMap::new();
            // мост асинхронен: копим вердикты до полной панели аудиторов
            for attempt in 0..WIRE_ATTEMPTS {
                let wire = transport.collect(CH_LAZY, mine[idx].id);
                let payloads = decode_with_book(&mut mine[idx], all_ids, wire);
                for (nid, pl) in payloads.iter() {
                    if let Payload::LazyAudit { checkpoint_id, verdict, .. } = pl {
                        if let Some(h) = mids[idx].agg_hash {
                            if checkpoint_id == &h && panel_ids.contains(nid) {
                                verdicts
                                    .entry(*nid)
                                    .and_modify(|v| *v &= *verdict)
                                    .or_insert(*verdict);
                            }
                        }
                    }
                }
                if verdicts.len() >= panel {
                    break;
                }
                if attempt + 1 < WIRE_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(WIRE_ATTEMPT_MS));
                }
            }
            let pass_n = verdicts.values().filter(|v| **v).count();
            let fail_n = verdicts.len() - pass_n;
            mids[idx].n_audits_pass = u8::try_from(pass_n).unwrap_or(u8::MAX);
            mids[idx].n_audits_fail = u8::try_from(fail_n).unwrap_or(u8::MAX);
            // masked-эра: «агрегация эры честна» — по кворуму аудиторов
            // (панель ≥3: одиночный byz-аудитор не решает, а byz-агрегатор
            // ловится). Агрегатор тоже опирается на аудиторский кворум.
            let verdict_pass = pass_n >= fail_n && pass_n >= 1;
            mids[idx].masked_ok = mids[idx].agg_hash.is_some() && verdict_pass;
            // Репутация аудиторов: совпадение с кворумом — плюс, расхождение —
            // минус. Только по полной панели: иначе частичный сбор наказал бы
            // аудитора за потерянный кадр. Свой вердикт себе не начисляем.
            if verdicts.len() >= panel {
                for (&auditor, &verdict) in &verdicts {
                    if auditor == mine[idx].id {
                        continue;
                    }
                    mine[idx].rep_mut(auditor).audit(era, verdict == verdict_pass);
                }
            }
            // Репутация агрегатора: аудиторский кворум — локальное
            // свидетельство. Отсутствие AggCommit — пропуск роли.
            let agg = crate::roles::aggregator_for(all_ids, era);
            if agg != mine[idx].id && panel > 0 {
                if mids[idx].agg_hash.is_none() {
                    mine[idx].rep_mut(agg).aggregator_missing(era);
                } else if verdicts.len() >= panel {
                    if verdict_pass {
                        mine[idx].rep_mut(agg).aggregator_honest(era);
                    } else {
                        mine[idx].rep_mut(agg).aggregator_failed(era);
                    }
                }
            }
            Vec::new()
        };
        let eval = honesty_batch(cfg.eval_size, 77_777 + era as u64);
        let acc_before = accuracy(
            &ToyModel { base: mine[idx].base.clone(), adapter: mids[idx].before_replica.clone() },
            &eval,
        );
        let acc_after = accuracy(
            &ToyModel { base: mine[idx].base.clone(), adapter: mine[idx].adapter.clone() },
            &eval,
        );
        reports.push(EraReport {
            era,
            was_reveal,
            contributors: mids[idx].contributors,
            dropped: mids[idx].dropped.clone(),
            pot_bad: mids[idx].pot_bad.clone(),
            checkpoint_id: announcements_valid.first().copied(),
            accuracy_before: acc_before,
            accuracy_after: acc_after,
            mean_norm: mids[idx].mean_norm,
            masked_sum_ok: mids[idx].masked_ok,
            aggregator: if was_reveal {
                None
            } else {
                Some(crate::roles::aggregator_for(all_ids, era))
            },
            role: mids[idx].role,
            audits_pass: mids[idx].n_audits_pass,
            audits_fail: mids[idx].n_audits_fail,
            trusted_peers: mine[idx]
                .reps
                .values()
                .filter(|r| r.score >= crate::reputation::TRUSTED_SCORE)
                .count(),
            penalized_peers: mine[idx].reps.values().filter(|r| r.score < 0).count(),
        });
    }
    reports
}

/// Фазы D+E одной функцией: для синхронных транспортов (mesh/спул) итог тот
/// же; сетевые драйверы зовут фазы ПОРОЗНЬ (см. era_audit — барьер между D и E).
pub fn era_tally(
    mine: &mut [Node],
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
    mids: Vec<MidNode>,
) -> Vec<EraReport> {
    let mut mids = era_audit(mine, all_ids, transport, era, cfg, mids);
    // DSL-фаза (EFFEKT+DSL): KD-сбор ПОСЛЕ агрегации дельт (аудит), ДО
    // отчёта — KD-эффект входит в адаптер эры и отражается в acc-отчёте.
    // Публикация carriers — в фазе A (era_dsl_publish из era_publish):
    // все стороны публикуют ДО любых tally — скрещивание фаз партиций
    // и бит-в-бит совпадение с полным роем сохраняются.
    era_dsl_kd(mine, all_ids, transport, era, cfg);
    era_report(mine, all_ids, transport, era, cfg, &mut mids)
}

// ---------------------------------------------------------------------------
// DSL-фазы эры (EFFEKT arXiv:2608.08138 + DSL arXiv:2610.05378): знание
// переносится ПОВЕДЕНИЕМ, не весами. ДВЕ фазы с общим кодом у сим- и
// сетевого пути (реплики бит-в-бит):
//   A+  era_dsl_publish — каждый учит СВОЮ лёгкую прокси на независимом
//       базисе своим батчем эры и публикует ТОЛЬКО carrier-логиты
//       (квант i8 со общим scale, K×V байт);
//   D+  era_dsl_kd — пул логитов роя поэлементной МЕДИАНОЙ (устойчив к
//       византийцам и порядку приёма) дистиллируется в ОБЩИЙ адаптер эры
//       (kd_fit). Прокси-адаптер в чек-пойнт не входит — он персистентен
//       у узла (телефон: KV «рой:proxy»).
// ---------------------------------------------------------------------------

/// Базис лёгкого клиентского прокси (независим от роевого world_seed).
pub fn proxy_base() -> ToyBase {
    ToyBase::from_seed(PROXY_BASE_SEED)
}

/// Сид CamoMark-watermark роя (поведенческий знак происхождения чек-
/// пойнтов): в v1 мир один — равен WORLD_SEED 7; рой с другим сидом
/// (v2) даёт другой знак.
pub const WATERMARK_SEED: u64 = 7;

/// Поэлементная медиана пулов (византиец до половины узлов не двигает
/// медиану; порядок приёма не влияет — сортировка значений).
fn median_of(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Фаза A+ : прокси-фит (аккумулируется в Node.proxy) + публикация
/// carrier-логитов на канале CH_CARRIER.
pub fn era_dsl_publish(
    mine: &mut [Node],
    _all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
) {
    let ehash = era_hash32(era);
    // carriers: ОБЩИЙ сид от эры (не от состава и не от seed-волны сим-
    // публикации) — одинаковые входы у всех узлов, разные в разных эрах
    let carriers =
        carrier_batch(DSL_CARRIERS, 0xC422_25B9 ^ (era as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let pbase = proxy_base();

    for idx in 0..mine.len() {
        let batch = mine[idx].local_batch(64);
        // DP-гигиена прокси та же, что у основного фита: честный — клип,
        // byz — клип мимо (его отравленные carriers режет медиана пула).
        let max_norm = if mine[idx].byz { 1_000_000.0 } else { cfg.max_norm };
        // rng-волна прокси: детерминированная от (эра, id) — реплики совпадают
        let mut rng = Lcg::new(
            0xD15A_1C22 ^ ((era as u64) << 24) ^ mine[idx].det().wrapping_mul(7_919),
        );
        let fit = local_fit(
            &pbase,
            &mine[idx].proxy,
            &batch,
            cfg.train_steps,
            cfg.lr,
            2.0, // margin_preference — та же форма, что у основного фита
            max_norm,
            cfg.sigma,
            &mut rng,
        );
        let delta = fit.delta;
        let adapter = std::mem::replace(&mut mine[idx].proxy, LoRAAdapter::zero());
        mine[idx].proxy = apply_delta(adapter, &delta);

        let proxy_model = ToyModel { base: pbase.clone(), adapter: mine[idx].proxy.clone() };
        let logits: Vec<Vec<f32>> = carriers.iter().map(|c| proxy_model.logits(c)).collect();
        let (scale, q) = quant_logits(&logits);
        let frame = sign_frame(
            &mine[idx],
            MsgType::CarrierShare,
            Payload::CarrierShare { era_id: ehash, scale, q },
        );
        transport.send(CH_CARRIER, mine[idx].id, None, &frame);
    }
}

/// Фаза D+ : сбор carrier-логитов, поэлементная медиана, KD в общий
/// адаптер эры (вызывается ПОСЛЕ агрегации дельт, до отчёта).
pub fn era_dsl_kd(
    mine: &mut [Node],
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
) {
    let ehash = era_hash32(era);
    let mut carriers =
        carrier_batch(DSL_CARRIERS, 0xC422_25B9 ^ (era as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    // --- CamoMark-watermark (M4): ПОСЛЕДНИМ carrier'ом идёт триггер роя
    //     с one-hot учителем (сид — SimConfig.wm_seed, общий у роя и
    //     известный верификатору; 0 = знак отключён); снизу — короткая
    //     «печать» ТОЛЬКО на триггере, добивающая отступ знака до плюса.
    //     Две фазы: в общем батче знак едет поверх CarrierShare (канал
    //     не меняется) и не даёт совместному KD его стереть; печать
    //     делает знак независимым от состава батча. Знак вшивается
    //     КАЖДУЮ эру — переживает дальнейшее обучение (следующая эра
    //     перевшивает) и верифицируется поведенчески, без эталонных
    //     весов.
    let wm = if cfg.wm_seed != 0 { Some(watermark_target(cfg.wm_seed)) } else { None };
    if let Some((wm_carrier, _)) = &wm {
        carriers.push(*wm_carrier);
    }
    for idx in 0..mine.len() {
        let mut entries: Vec<(NodeId, f32, Vec<u8>)> = Vec::new();
        // мост асинхронен: копим carrier-вклады до полного состава
        for attempt in 0..WIRE_ATTEMPTS {
            let wire = transport.collect(CH_CARRIER, mine[idx].id);
            for (nid, pl) in decode_with_book(&mut mine[idx], all_ids, wire) {
                if let Payload::CarrierShare { era_id, scale, q } = pl {
                    if era_id == ehash && !entries.iter().any(|(n, _, _)| *n == nid) {
                        entries.push((nid, scale, q.clone()));
                    }
                }
            }
            if entries.len() >= all_ids.len() {
                break;
            }
            if attempt + 1 < WIRE_ATTEMPTS {
                std::thread::sleep(std::time::Duration::from_millis(WIRE_ATTEMPT_MS));
            }
        }
        // teacher: поэлементная медиана логитов участников (порядок неважен)
        let pools: Vec<Vec<Vec<f32>>> = entries
            .iter()
            .map(|(_, scale, q)| dequant_logits(*scale, q, DSL_CARRIERS))
            .collect();
        let mut teacher: Vec<Vec<f32>> = Vec::with_capacity(DSL_CARRIERS);
        for ci in 0..DSL_CARRIERS {
            let mut t = vec![0.0f32; V];
            for vi in 0..V {
                t[vi] = median_of(pools.iter().map(|p| p[ci][vi]).collect());
            }
            teacher.push(t);
        }
        // --- CamoMark-watermark: две самоограниченные фазы. (1) В общем
        //     KD-батче (carrier уже в батче) — мягкий one-hot учитель,
        //     равновесие softmax-зазора ≈ весу учителя: не даёт совместному
        //     KD стереть знак и не перезаписывает адаптер. (2) «Мягкая
        //     печать»: kd_fit ТОЛЬКО на триггере с учителем s=2 —
        //     саморегулятор: тянет отступ знака к ≈ +2 (снизу — с эры 0,
        //     сверху — если joint-эра подняла выше), градиент гаснет у
        //     равновесия, поэтому отступ стабилен и не накапливается
        //     эрами (жёсткий учитель/печать дают отступ +6 и −0.05
        //     аккуратности правила мира).
        if let Some((wm_carrier, wm_token)) = &wm {
            let joint_soft: Vec<f32> =
                watermark_onehot(*wm_token).iter().map(|x| x * 0.75).collect(); // s = 6
            teacher.push(joint_soft);
            let base = mine[idx].base.clone();
            let adapter = std::mem::replace(&mut mine[idx].adapter, LoRAAdapter::zero());
            let fitted = kd_fit(&base, &adapter, &carriers, &teacher, cfg.train_steps, cfg.lr);
            let seal_soft: Vec<f32> =
                watermark_onehot(*wm_token).iter().map(|x| x * 0.25).collect(); // s = 2
            // печать — шаг на ОДИН вход (n=1): крупный cfg.lr даёт
            // осцилляции вокруг равновесия; ограничиваем сверху рабочим
            // значением по умолчанию
            let seal_lr = cfg.lr.min(0.35);
            mine[idx].adapter =
                kd_fit(&base, &fitted, &[*wm_carrier], &[seal_soft], cfg.train_steps, seal_lr);
        } else {
            let base = mine[idx].base.clone();
            let adapter = std::mem::replace(&mut mine[idx].adapter, LoRAAdapter::zero());
            mine[idx].adapter = kd_fit(&base, &adapter, &carriers, &teacher, cfg.train_steps, cfg.lr);
        }
    }
}

/// Фазы A–E над ПОДМНОЖЕСТВОМ узлов роя (без барьеров внутри — для тестов:
/// многопроцессный драйвер зовёт фазы по одной и скрещивает их барьерами).
pub fn run_era_partition(
    mine: &mut [Node],
    all_ids: &[NodeId],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
    seed: u64,
) -> Vec<EraReport> {
    let _truths = era_publish(mine, all_ids, transport, era, cfg, seed);
    let mids = era_collect_and_vote(mine, all_ids, transport, era, cfg, None);
    era_tally(mine, all_ids, transport, era, cfg, mids)
}

/// Один шаг эпохи (полный рой в этом процессе + secure-agg инвариант).
pub fn run_era(
    nodes: &mut [Node],
    transport: &mut dyn Transport,
    era: u32,
    cfg: &SimConfig,
    seed: u64,
) -> EraReport {
    let all_ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
    // Ротация v1.3: harness-сверку masked-суммы с ЧИСТОЙ правдой ведёт
    // агрегатор эры (роль вычисляется так же детерминированно, как в рое)
    let agg_id = crate::roles::aggregator_for(&all_ids, era);
    let truths = era_publish(nodes, &all_ids, transport, era, cfg, seed);
    let mids = era_collect_and_vote(
        nodes,
        &all_ids,
        transport,
        era,
        cfg,
        Some((&truths, agg_id)),
    );
    let reports = era_tally(nodes, &all_ids, transport, era, cfg, mids);
    reports.into_iter().next().expect("рою нужен хотя бы один узел")
}

fn apply_delta(replica: LoRAAdapter, agg_delta: &[f32]) -> LoRAAdapter {
    let mut out = replica;
    for (p, d) in out.a.iter_mut().zip(agg_delta.iter()) {
        *p += d;
    }
    let skip = out.a.len();
    for (p, d) in out.b.iter_mut().zip(agg_delta.iter().skip(skip)) {
        *p += d;
    }
    out
}

/// X25519-ключи роя: sk — ТОЛЬКО свой (x_sk узла; маски пары вычисляет
/// сам создатель, чужого sk он никогда не знает), pk пары — Монтгомери-
/// конверсия Ed25519-pubkey. `NodeId` теперь САМ pubkey, поэтому книга
/// ключей для этого не нужна; собственный секрет есть у каждого Node.
fn peer_keys(
    all_ids: &[NodeId],
    reals: &[Node], // узлы с личными ключами (клиенты роя)
) -> BTreeMap<NodeId, dinet_crypto::X25519Key> {
    let mut sk_own: BTreeMap<NodeId, dinet_crypto::X25519Key> = BTreeMap::new();
    for n in reals {
        if let Some(k) = &n.x_sk {
            sk_own.insert(n.id, k.clone());
        }
    }
    all_ids
        .iter()
        .filter_map(|&id| {
            if let Some(k) = sk_own.get(&id) {
                return Some((id, k.clone()));
            }
            // маска пары требует только pk чужого: DH(мой_sk, peer_pk)
            let pk = dinet_crypto::x25519_pk_from_ed25519(&id.0)?;
            Some((id, dinet_crypto::X25519Key { sk: [0u8; 32], pk }))
        })
        .collect()
}

/// Полная симуляция N эр (in-memory mesh).
pub fn simulate(n_nodes: usize, eras: u32, cfg: SimConfig, seed: u64) -> (Vec<EraReport>, Vec<Node>) {
    let n_byz = ((n_nodes as f32) * cfg.byzantine_pct) as usize;
    let mut nodes: Vec<Node> = (0..n_nodes)
        .map(|i| Node::new(i as u16, 7, i < n_byz))
        .collect();
    let mut mesh = crate::transport::MeshTransport::new(n_nodes);
    let mut reports = Vec::with_capacity(eras as usize);
    for era in 0..eras {
        reports.push(run_era(&mut nodes, &mut mesh, era, &cfg, seed));
    }
    (reports, nodes)
}

/// Стартовая точность модели (0-е состояние мира).
pub fn start_accuracy(nodes: &[Node], size: u32, seed: u64) -> f32 {
    let eval = honesty_batch(size, seed);
    let m = ToyModel { base: nodes[0].base.clone(), adapter: nodes[0].adapter.clone() };
    accuracy(&m, &eval)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::FileSpool;
    use dinet_fl::toy_llm::{verify_watermark, watermark_margin};

    #[test]
    fn probe_one_node_debug() {
        let cfg = SimConfig {
            byzantine_pct: 0.0,
            reveal_every: 1,
            lr: 0.7,
            train_steps: 180,
            ..Default::default()
        };
        let (reps, nodes) = simulate(1, 6, cfg, 3);
        for r in &reps {
            println!("era {} acc_after {:.3} dropped {:?}", r.era, r.accuracy_after, r.dropped);
        }
        let m = ToyModel { base: nodes[0].base.clone(), adapter: nodes[0].adapter.clone() };
        let eval = honesty_batch(96, 424242);
        let acc = accuracy(&m, &eval);
        println!("FINAL probe acc: {:.3}", acc);
        assert!(acc > 0.55, "single-node должен выучить правило");
    }

    #[test]
    fn masked_era_checks_secure_aggregation_invariant() {
        let cfg = SimConfig { byzantine_pct: 0.0, reveal_every: 99, ..Default::default() };
        let (reps, _) = simulate(5, 3, cfg, 2026);
        assert!(reps.iter().all(|r| r.masked_sum_ok), "secure-agg инвариант нарушен");
        assert!(reps.iter().all(|r| r.checkpoint_id.is_none()), "candidate era без reveal");
    }

    /// РОТИРУЕМЫЕ РОЛИ v1.3: за N эр агрегатором побывает каждый; честная
    /// эра проходит кворум аудиторов (панель ≥3), byz-агрегатор ловится
    /// (аудиторы пересчитывают masked-сумму из своих share'ов).
    #[test]
    fn rotatable_roles_rotate_and_byz_aggregator_caught() {
        let cfg = SimConfig { byzantine_pct: 0.10, reveal_every: 99, ..Default::default() };
        // 10 узлов: byz миллиметровый — id 0 (первый из 10%)
        let mut nodes: Vec<Node> = (0..10).map(|i| Node::new(i, 7, i < 1)).collect();
        let all_ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
        let byz_id = nodes.iter().find(|n| n.byz).map(|n| n.id).expect("byz есть");
        let mut mesh = crate::transport::MeshTransport::with_ids(&all_ids);
        let mut byz_caught = 0u32;
        for era in 0..10u32 {
            let agg = crate::roles::aggregator_for(&all_ids, era);
            let truths = era_publish(&mut nodes, &all_ids, &mut mesh, era, &cfg, 2026);
            let mids = era_collect_and_vote(
                &mut nodes,
                &all_ids,
                &mut mesh,
                era,
                &cfg,
                Some((&truths, agg)),
            );
            let rep_before = nodes[1].rep_of(byz_id).score; // честный наблюдатель
            let reports = era_tally(&mut nodes, &all_ids, &mut mesh, era, &cfg, mids);
            assert_eq!(reports.len(), 10);
            // ротация visible в каждом отчёте
            for r in &reports {
                assert_eq!(r.aggregator, Some(agg), "ротация сбита в эре {era}");
                assert!(!r.was_reveal);
            }
            // распределение ролей: 1 агрегатор + панель из 3 аудиторов + остальные passive
            let panel = crate::roles::auditors_for(&all_ids, era, cfg.audit_pct);
            assert_eq!(panel.len(), 3);
            let roles_of = |reports: &[EraReport]| -> (usize, usize, usize) {
                let mut n = (0usize, 0usize, 0usize);
                for r in reports {
                    match r.role {
                        EraRole::Aggregator => n.0 += 1,
                        EraRole::Auditor => n.1 += 1,
                        EraRole::Passive => n.2 += 1,
                    }
                }
                n
            };
            assert_eq!(roles_of(&reports), (1, 3, 6), "роли эры {era}");
            if agg == byz_id {
                // byz-агрегатор публикует кривую сумму: КВОРУМ отвергает
                byz_caught += 1;
                // ...и локальная репутация честного наблюдателя это фиксирует
                assert!(
                    nodes[1].rep_of(byz_id).score < rep_before,
                    "эра {era}: byz-агрегатор не потерял репутацию"
                );
                for r in &reports {
                    assert!(
                        r.audits_fail > r.audits_pass && !r.masked_sum_ok,
                        "Эра {era}: byz-агрегатор не пойман: {:?}",
                        r
                    );
                }
            } else {
                // честная эра: кворум проходится (даже с одиночным byz-
                // аудитором в панели: pass 2 против fail 1)
                for r in &reports {
                    assert!(
                        r.masked_sum_ok && r.audits_pass >= 2,
                        "эра {era}: честная агрегация отвергнута: {:?}",
                        r
                    );
                }
            }
        }
        assert_eq!(byz_caught, 1, "byz узел агрегатором ровно раз за N эр");
    }

    #[test]
    fn byzantine_is_filtered_on_reveal() {
        let cfg = SimConfig::default();
        let (reps, _) = simulate(20, 8, cfg, 2026);
        let reveals: Vec<&EraReport> = reps.iter().filter(|r| r.was_reveal).collect();
        assert!(!reveals.is_empty(), "reveal-эры каждые 4 эры");
        for r in &reveals {
            assert_eq!(r.dropped.len(), 2, "10% отравителей вычислены: {:?}", r.dropped);
        }
        let last = reveals[reveals.len() - 1];
        assert!(last.checkpoint_id.is_some(), "финал принял чек-пойнт");
        assert!(last.accuracy_after >= 0.5, "аккуратность после отбраковки: {}", last.accuracy_after);
    }

    /// P1 PoT-lite: ложный `steps` не идёт в скрининг; три доказанных
    /// нарушения локально закрывают ключу reveal-вклад, даже если новый
    /// кадр формально валиден. Честный `steps == 0` — не нарушение.
    #[test]
    fn pot_lite_rejects_fake_work_and_bans_repeat_offender() {
        let cfg = SimConfig {
            byzantine_pct: 0.0,
            reveal_every: 1,
            train_steps: 3,
            eval_size: 16,
            wm_seed: 0,
            ..Default::default()
        };
        let mut nodes: Vec<Node> = (0..4).map(|i| Node::new(i, 7, false)).collect();
        let ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
        let bad_id = nodes[3].id;
        let mut mesh = crate::transport::MeshTransport::with_ids(&ids);

        for era in 0..3u32 {
            let _ = era_publish(&mut nodes[..3], &ids, &mut mesh, era, &cfg, 2026);
            // 0-дельта + заявленные шаги: работа «на бумаге», без обучения
            let frame = sign_frame(
                &nodes[3],
                MsgType::RobustInput,
                Payload::RobustInput {
                    era_id: era_hash32(era),
                    delta: vec![0.0; LoRAAdapter::num_params()],
                    norm: 1.0,
                    steps: cfg.train_steps + 1,
                },
            );
            mesh.send(CH_SHARES, bad_id, None, &frame);
            let mids = era_collect_and_vote(&mut nodes, &ids, &mut mesh, era, &cfg, None);
            for m in &mids {
                assert_eq!(m.contributors, 3, "era {era}: ложный вклад не считается");
                assert_eq!(m.pot_bad, vec![bad_id], "era {era}: PoT-нарушитель назван");
                assert!(m.dropped.contains(&bad_id));
            }
            for n in &nodes {
                if n.id == bad_id {
                    assert!(!n.reps.contains_key(&bad_id), "себе репутацию не начисляем");
                    continue;
                }
                assert_eq!(n.rep_of(bad_id).pot_faults, era + 1);
                assert!(n.rep_of(bad_id).score < 0);
            }
        }

        // 3 нарушения → локальный бан: формально валидный кадр не принимается
        let era = 3u32;
        let _ = era_publish(&mut nodes[..3], &ids, &mut mesh, era, &cfg, 2026);
        let delta = vec![0.25f32; LoRAAdapter::num_params()];
        let frame = sign_frame(
            &nodes[3],
            MsgType::RobustInput,
            Payload::RobustInput {
                era_id: era_hash32(era),
                delta: delta.clone(),
                norm: norm2(&delta),
                steps: cfg.train_steps,
            },
        );
        mesh.send(CH_SHARES, bad_id, None, &frame);
        let mids = era_collect_and_vote(&mut nodes, &ids, &mut mesh, era, &cfg, None);
        // Честные наблюдатели банят ключ; сам себя он не банит (карта — per-peer).
        for m in &mids[..3] {
            assert_eq!(m.contributors, 3, "забаненный ключ не вернулся в вклад");
            assert_eq!(m.pot_bad, vec![bad_id]);
        }
        assert!(
            !mids[3].pot_bad.contains(&bad_id),
            "self-бан не применяется: ключ не судит себя по своей же карте"
        );
        assert_eq!(nodes[0].rep_of(bad_id).pot_faults, 3, "бан не копит штрафы");
        assert!(
            !nodes[3].reps.contains_key(&bad_id),
            "сам себе ключ репутацию не начисляет"
        );
    }

    /// Карта репутации — строго per-peer: собственный PoT-вклад не попадает
    /// в неё, не повышает вес СВОЕГО голоса и не раздувает trusted/penalized.
    #[test]
    fn own_work_does_not_inflate_own_vote_weight() {
        let cfg = SimConfig {
            byzantine_pct: 0.0,
            reveal_every: 1,
            train_steps: 4,
            eval_size: 16,
            wm_seed: 0,
            ..Default::default()
        };
        let (reports, nodes) = simulate(5, 6, cfg, 2026);
        for n in &nodes {
            assert!(!n.reps.contains_key(&n.id), "self в карте репутации: {}", n.id);
            assert_eq!(n.vote_weight(n.id), 1, "свой голос всегда нейтрален");
        }
        for r in &reports {
            assert!(
                r.trusted_peers < nodes.len(),
                "доверенных не больше числа пиров: {}",
                r.trusted_peers
            );
            assert!(
                r.penalized_peers < nodes.len(),
                "наказанных не больше числа пиров: {}",
                r.penalized_peers
            );
        }
    }

    /// Новичок без материала (`steps == 0`, нулевая дельта) — честный:
    /// PoT проходит, score не падает, work-кредита и веса сверх 1 нет.
    #[test]
    fn newcomer_with_zero_work_is_valid_but_gets_no_credit() {
        let cfg = SimConfig {
            byzantine_pct: 0.0,
            reveal_every: 1,
            train_steps: 3,
            eval_size: 16,
            wm_seed: 0,
            ..Default::default()
        };
        let mut nodes: Vec<Node> = (0..4).map(|i| Node::new(i, 7, false)).collect();
        let ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
        let new_id = nodes[3].id;
        let mut mesh = crate::transport::MeshTransport::with_ids(&ids);

        let era = 0u32;
        let _ = era_publish(&mut nodes[..3], &ids, &mut mesh, era, &cfg, 2026);
        let frame = sign_frame(
            &nodes[3],
            MsgType::RobustInput,
            Payload::RobustInput {
                era_id: era_hash32(era),
                delta: vec![0.0; LoRAAdapter::num_params()],
                norm: 0.0,
                steps: 0,
            },
        );
        mesh.send(CH_SHARES, new_id, None, &frame);
        let mids = era_collect_and_vote(&mut nodes, &ids, &mut mesh, era, &cfg, None);
        for m in &mids {
            assert!(m.pot_bad.is_empty(), "честный 0-шаговый — не нарушитель");
            assert!(m.dropped.contains(&new_id), "нулевой вклад не входит в среднее");
            assert_eq!(m.contributors, 3);
        }
        for n in &nodes {
            let r = n.rep_of(new_id);
            assert_eq!(r.score, 0, "новичок не наказан и не награждён");
            assert_eq!(r.work_eras, 0);
            assert_eq!(r.pot_faults, 0);
            assert_eq!(r.vote_weight(), 1);
        }
    }

    /// Репутация растёт у проверенного работника и падает у отравителя:
    /// reveal-эры дают PoT+скрининг+голос, masked-эры — аудит/агрегатор.
    #[test]
    fn reputation_tracks_verified_work_and_byz_penalty() {
        let cfg = SimConfig {
            byzantine_pct: 0.1,
            reveal_every: 2,
            train_steps: 20,
            eval_size: 32,
            wm_seed: 0,
            ..Default::default()
        };
        let (reps, nodes) = simulate(10, 8, cfg, 2026);
        assert!(reps.iter().any(|r| r.was_reveal));
        let observer = &nodes[8]; // честный наблюдатель
        let honest = nodes[9].id;
        let byz = nodes[0].id;
        let h = observer.rep_of(honest);
        let b = observer.rep_of(byz);
        println!("rep honest {h:?} byz {b:?}");
        assert!(h.work_eras >= 3, "PoT-работа учтена: {h:?}");
        assert!(h.score > b.score, "честный выше отравителя: {h:?} vs {b:?}");
        assert!(b.score < 0, "отравитель в минусе: {b:?}");
        assert!(h.vote_weight() >= 2, "проверенный голос весомее: {h:?}");
        assert_eq!(b.vote_weight(), 1, "голос отравителя не обнулён, но и не весом");
    }

    /// Локальные карты репутации честных наблюдателей сходятся: они видят
    /// один и тот же набор подписанных кадров (свои записи не сравниваем —
    /// self-события намеренно не начисляются).
    #[test]
    fn reputation_converges_between_honest_observers() {
        let cfg = SimConfig {
            byzantine_pct: 0.0,
            reveal_every: 2,
            train_steps: 12,
            eval_size: 24,
            wm_seed: 0,
            ..Default::default()
        };
        let (_reps, nodes) = simulate(5, 6, cfg, 11);
        for i in 0..nodes.len() {
            for j in 0..nodes.len() {
                if i == j {
                    continue;
                }
                for k in 0..nodes.len() {
                    if k == i || k == j {
                        continue; // self-события не начисляются себе
                    }
                    assert_eq!(
                        nodes[i].rep_of(nodes[k].id),
                        nodes[j].rep_of(nodes[k].id),
                        "наблюдатели {i}/{j} разошлись о {k}"
                    );
                }
            }
        }
    }

    #[test]
    fn no_byz_accepts_everybody() {
        let cfg = SimConfig { byzantine_pct: 0.0, ..Default::default() };
        let (reps, _) = simulate(12, 4, cfg, 5);
        for r in &reps {
            if r.was_reveal {
                assert!(r.dropped.is_empty());
                assert_eq!(r.contributors, 12);
            }
        }
    }

    /// DP-бюджет: ε одного reveal-релиза считается гауссовым механизмом;
    /// после исчерпания бюджета узел молчит в reveal-эрах (masked идут).
    #[test]
    fn dp_budget_stops_individual_reveals() {
        use crate::transport::MeshTransport;
        let base = SimConfig { byzantine_pct: 0.0, reveal_every: 1, ..Default::default() };
        let eps = crate::dp::gaussian_epsilon(2.0 * base.max_norm, base.sigma, base.dp_delta);
        assert!(eps.is_finite() && eps > 1_000.0, "ε при σ=0.002: {eps}");
        let cfg = SimConfig { dp_budget: eps * 1.5, ..base };
        let mut nodes = vec![Node::new(0, 7, false), Node::new(1, 7, false)];
        let ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
        let mut t = MeshTransport::new(2);
        era_publish(&mut nodes, &ids, &mut t, 0, &cfg, 7);
        assert!(nodes.iter().all(|n| n.dp_releases == 1), "первый релиз прошёл");
        era_publish(&mut nodes, &ids, &mut t, 1, &cfg, 7);
        assert!(
            nodes.iter().all(|n| n.dp_releases == 1),
            "второй релиз сверх бюджета: {:?}",
            nodes.iter().map(|n| n.dp_releases).collect::<Vec<_>>()
        );
        assert!(nodes.iter().all(|n| n.dp_eps_spent <= cfg.dp_budget));
    }

    /// PeerBook: второй КЛЮЧ на занятый NodeId отвергается (иначе два
    /// узла смешали бы вклады под одним роевым адресом); тот же ключ
    /// может сменить id (PEX/повторный Hello) — старая привязка снимается.
    #[test]
    fn peer_book_rejects_duplicate_node_id() {
        use dinet_crypto::Ed25519Signer;
        let key_a = Ed25519Signer::from_seed(&[0xA1u8; 32]);
        let key_b = Ed25519Signer::from_seed(&[0xB2u8; 32]);
        let (pub_a, pub_b) = (key_a.pubkey(), key_b.pubkey());
        let mut book = PeerBook::empty();
        assert!(book.enroll(pub_a, Some(NodeId::sim(5))), "первый ключ на id 5 заносится");
        assert!(!book.enroll(pub_b, Some(NodeId::sim(5))), "второй ключ на id 5 отвергнут");
        assert_eq!(book.collisions(), 1);
        assert_eq!(book.len(), 1, "чужой ключ не попал в книгу");
        assert!(book.knows(&pub_a) && !book.knows(&pub_b));
        // тот же ключ сменил id — легально, обратная привязка обновлена
        assert!(book.enroll(pub_a, Some(NodeId::sim(6))));
        assert_eq!(book.collisions(), 1);
        assert!(book.enroll(pub_b, Some(NodeId::sim(5))), "id 5 освободился вместе со сменой");
        assert_eq!(book.len(), 2);
    }

    /// CamoMark-watermark (M4): знак вшивается KD'ом каждую эру, держится
    /// через эры (в т.ч. с византийцем — медиана пулов его не пускает),
    /// есть у ВСЕХ реплик; свежий адаптер знака не несёт.
    #[test]
    fn watermark_embeds_and_survives_eras() {
        let cfg = SimConfig { byzantine_pct: 0.0, ..Default::default() };
        let mut mesh = crate::transport::MeshTransport::new(4);
        let mut nodes: Vec<Node> =
            (0..4).map(|i| Node::new(i as u16, 7, i == 3)).collect(); // 25% byz
        // свежий адаптер (lora_init, эр не было): знак НЕ подтверждён
        let fresh = ToyModel { base: nodes[0].base.clone(), adapter: nodes[0].adapter.clone() };
        assert!(
            !verify_watermark(&fresh, cfg.wm_seed),
            "свежий адаптер не отвечает триггеру: отступ {}",
            watermark_margin(&fresh, cfg.wm_seed)
        );
        for era in 0..6u32 {
            run_era(&mut nodes, &mut mesh, era, &cfg, 5);
            let model = ToyModel { base: nodes[0].base.clone(), adapter: nodes[0].adapter.clone() };
            assert!(
                verify_watermark(&model, cfg.wm_seed),
                "эра {era}: знак обязан держаться (отступ {})",
                watermark_margin(&model, cfg.wm_seed)
            );
        }
        // общий адаптер сошёлся: знак у ВСЕХ реплик
        for n in &nodes {
            let m = ToyModel { base: n.base.clone(), adapter: n.adapter.clone() };
            assert!(verify_watermark(&m, cfg.wm_seed), "узел {}: знака нет", n.id);
        }
    }

    #[test]
    fn quality_grows_over_checkpoints() {
        let cfg = SimConfig { byzantine_pct: 0.0, reveal_every: 2, train_steps: 90, ..Default::default() };
        let (reps, _) = simulate(10, 6, cfg, 11);
        let cps: Vec<&EraReport> = reps.iter().filter(|r| r.checkpoint_id.is_some()).collect();
        assert!(cps.len() >= 2);
        let last = cps[cps.len() - 1];
        assert!(last.accuracy_after > 0.30, "выучили правило: {}", last.accuracy_after);
        let prev = cps[cps.len() - 2];
        assert!(last.accuracy_after >= prev.accuracy_after - 0.02);
    }

    #[test]
    fn network_survives_many_exits() {
        let cfg = SimConfig { byzantine_pct: 0.0, ..Default::default() };
        let mut mesh = crate::transport::MeshTransport::new(20);
        let mut nodes: Vec<Node> = (0..20).map(|i| Node::new(i as u16, 7, false)).collect();
        for era in 0..4u32 {
            let rep = run_era(&mut nodes, &mut mesh, era, &cfg, 5);
            if rep.was_reveal {
                assert!(rep.checkpoint_id.is_some());
            }
        }
        nodes.truncate(12); // «выход» 40%
        let mut mesh = crate::transport::MeshTransport::new(12);
        for era in 4..8u32 {
            let rep = run_era(&mut nodes, &mut mesh, era, &cfg, 6);
            if rep.was_reveal {
                assert!(rep.checkpoint_id.is_some(), "чек-пойнт после выхода 40% узлов");
            }
        }
    }

    #[test]
    fn wire_frames_travel_through_file_spool() {
        // Два узла обмениваются настоящими wire-кадрами через ФАЙЛЫ:
        // reveal-эры → ROBUST_INPUT кадры → чек-пойнты из транспорта.
        let dir = std::env::temp_dir().join(format!("dinet-era-spool-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = SimConfig {
            byzantine_pct: 0.0,
            reveal_every: 2,
            train_steps: 90,
            ..Default::default()
        };
        let mut spool = FileSpool::new(&dir).unwrap();
        let mut nodes: Vec<Node> = (0..2).map(|i| Node::new(i as u16, 7, false)).collect();
        let mut reps = Vec::new();
        for era in 0..4u32 {
            // Общая сетевая точка — спул-каталог (в реальном демо оба процесса
            // держат FileSpool на один и тот же каталог).
            reps.push(run_era(&mut nodes, &mut spool, era, &cfg, 9));
            spool.sweep(CH_ANNOUNCE);
        }
        spool.sweep(CH_SHARES);
        let cps: Vec<&EraReport> = reps.iter().filter(|r| r.checkpoint_id.is_some()).collect();
        assert!(!cps.is_empty(), "чек-пойнт из wire-кадров FileSpool");
        assert!(
            cps[cps.len() - 1].accuracy_after > 0.30,
            "обучение из файлов: {}",
            cps[cps.len() - 1].accuracy_after
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tampered_frame_rejected() {
        // Подделка payload → decode ОК, подпись падает, кадр отбракован,
        // подлинный кадр того же отправителя проходит.
        let mut mesh = crate::transport::MeshTransport::new(2);
        let nodes: Vec<Node> = (0..2).map(|i| Node::new(i as u16, 7, false)).collect();
        let ehash = era_hash32(0);
        let mut tampered = sign_frame(
            &nodes[1],
            MsgType::RobustInput,
            Payload::RobustInput {
                era_id: ehash,
                delta: vec![0.01; LoRAAdapter::num_params()],
                norm: 0.5,
                steps: 90,
            },
        );
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0xFF;
        mesh.send(CH_SHARES, NodeId::sim(1), Some(NodeId::sim(0)), &tampered);
        let good = sign_frame(
            &nodes[1],
            MsgType::RobustInput,
            Payload::RobustInput {
                era_id: ehash,
                delta: vec![0.01; LoRAAdapter::num_params()],
                norm: 0.5,
                steps: 90,
            },
        );
        mesh.send(CH_SHARES, NodeId::sim(1), Some(NodeId::sim(0)), &good);

        let mut me = Node::new(0, 7, false);
        let book = peer_book(&nodes);
        let wire = mesh.collect(CH_SHARES, NodeId::sim(0));
        let payloads = decode_frames(&mut me, &book, wire);
        assert_eq!(me.rejected_frames, 1, "подделка отброшена");
        assert_eq!(payloads.len(), 1, "подлинный кадр принят");
    }

    #[test]
    fn partition_full_set_matches_run_era() {
        // партиция «в этом процессе все узлы роя» обязана давать те же
        // числа, что и run_era (включая bit-точную математику той же эры)
        let cfg = SimConfig { byzantine_pct: 0.0, ..Default::default() };
        let (reps_full, nodes_full) = simulate(6, 4, cfg, 2026);
        // recreate same stream через партицию
        let mut mesh = crate::transport::MeshTransport::new(6);
        let mut nodes: Vec<Node> = (0..6).map(|i| Node::new(i as u16, 7, false)).collect();
        let ids: Vec<NodeId> = (0..6).map(|i| NodeId::sim(i as u16)).collect();
        for era in 0..4u32 {
            let rep = run_era_partition(&mut nodes, &ids, &mut mesh, era, &cfg, 2026)
                .remove(0);
            let f = &reps_full[era as usize];
            assert_eq!(rep.era, f.era);
            assert_eq!(rep.was_reveal, f.was_reveal);
            assert_eq!(rep.contributors, f.contributors, "era {era}");
            assert_eq!(rep.dropped, f.dropped);
            assert_eq!(rep.checkpoint_id, f.checkpoint_id);
            assert_eq!(rep.accuracy_after, f.accuracy_after, "era {era}");
            assert_eq!(rep.masked_sum_ok, f.masked_sum_ok);
        }
        let _ = nodes_full;
    }

    #[test]
    fn barrier_emulated_two_processes_match_run_era() {
        // Процесс A владеет узлами {0,1,2}, B — {3,4,5}: фазы скрещиваются
        // барьерами (здесь — последовательным порядком), общий один transport
        // (в бине spoolswarm — ФАЙЛЫ спула). Результат обязан бит-точно
        // совпасть с run_ера полного роя: fit детерминирован по node.id.
        let cfg = SimConfig { byzantine_pct: 0.0, reveal_every: 2, train_steps: 90, ..Default::default() };
        let (reps_full, nodes_full) = simulate(6, 4, cfg, 5);

        let mut a: Vec<Node> = (0..3).map(|i| Node::new(i as u16, 7, false)).collect();
        let mut b: Vec<Node> = (3..6).map(|i| Node::new(i as u16, 7, false)).collect();
        let ids: Vec<NodeId> = (0..6).map(|i| NodeId::sim(i as u16)).collect();
        let mut shared = crate::transport::MeshTransport::new(6);
        for era in 0..4u32 {
            era_publish(&mut a, &ids, &mut shared, era, &cfg, 5);
            era_publish(&mut b, &ids, &mut shared, era, &cfg, 5);
            let ma = era_collect_and_vote(&mut a, &ids, &mut shared, era, &cfg, None);
            let mb = era_collect_and_vote(&mut b, &ids, &mut shared, era, &cfg, None);
            let ra = era_tally(&mut a, &ids, &mut shared, era, &cfg, ma);
            let _rb = era_tally(&mut b, &ids, &mut shared, era, &cfg, mb);
            // чек-пойнты обеих сторон совпадают с полным роем
            assert_eq!(ra[0].checkpoint_id, reps_full[era as usize].checkpoint_id, "era {era}");
        }
        // финальные реплики бит-точно равны полностью одному рою
        for i in 0..3 {
            assert_eq!(a[i].adapter.as_vec(), nodes_full[i].adapter.as_vec(), "узел {i}");
            assert_eq!(b[i].adapter.as_vec(), nodes_full[i + 3].adapter.as_vec(), "узел {}", i + 3);
        }
    }

    #[test]
    fn client_data_replaces_sim_batch() {
        // batch_override — точка прикрепления dinet-client: реальный диалог
        // клиента должен ВЫТЕСНЯТЬ sim-батч честного узла
        let mut n = Node::new(0, 7, false);
        assert_eq!(n.local_batch(8).len(), 8, "sim-батч honest");
        n.batch_override = Some(vec![dinet_fl::toy_llm::Sample {
            tokens: [1, 2, 3, 4],
            chosen: 5,
            rejected: Some(0),
        }]);
        let b = n.local_batch(8);
        assert_eq!(b.len(), 1, "только данные клиента");
        assert_eq!(b[0].tokens, [1, 2, 3, 4]);
        assert_eq!(b[0].chosen, 5);
    }

    #[test]
    fn single_node_network_still_functions() {
        let cfg = SimConfig { byzantine_pct: 0.0, reveal_every: 1, ..Default::default() };
        let (reps, _) = simulate(1, 2, cfg, 42);
        assert!(
            reps.iter().all(|r| r.checkpoint_id.is_some()),
            "1-node сеть не останавливается"
        );
    }

    /// EraBar v2: эра и ПОЛНЫЙ 32-байтный минёр едут явными полями —
    /// roundtrip без хешей и без потери id.
    #[test]
    fn era_bar_payload_roundtrip() {
        let n = Node::new(1, 7, false);
        let miner = NodeId::sim(9021);
        let bytes = sign_frame(
            &n,
            MsgType::EraBar,
            Payload::EraBar { era: 7, miner: miner.0, phase: 3 },
        );
        let f = Frame::decode(&bytes).expect("кадр бара");
        assert_eq!(f.payload, Payload::EraBar { era: 7, miner: miner.0, phase: 3 });
        assert_eq!(f.sender, n.id.0, "sender кадра = полный NodeId");
    }

    /// СЕТЬ-БАРЬЕР: три in-process узла синхронизируют фазу MeshTransport'ом.
    /// В реальном рое узлы бегут параллельно (свой мост у каждого); в тесте
    /// вещание всех — прежде ожиданий (последовательность тест-раннера).
    /// Чужие эры/фазы не учитываются — счёт эры/фазы строгий.
    #[test]
    fn net_bar_full_roster_and_phase_filter() {
        use crate::transport::MeshTransport;
        let mut nodes: Vec<Node> = (0..3).map(|i| Node::new(i, 7, false)).collect();
        let ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
        let mut t = MeshTransport::new(3);
        let era = (4u32, NodeId::sim(2));
        let other = (5u32, NodeId::sim(0));

        // ЧУЖАЯ эра баров не имеет: барьер пуст
        let empty = net_wait_bar(&mut nodes[0], &ids, &mut t, other.0, other.1, 3);
        assert!(!empty, "посторонняя эра не должна проходить барьер");

        // полный состав фазы 3 эры 4: все вещают, все дожидаются
        for n in nodes.iter_mut() {
            net_bar_one(n, &mut t, era.0, era.1, 3);
        }
        let full = nodes
            .iter_mut()
            .map(|n| net_wait_bar(n, &ids, &mut t, era.0, era.1, 3))
            .collect::<Vec<_>>();
        assert_eq!(full, vec![true, true, true], "фаза не собрала состав");

        // фаза 0 ДРУГОЙ эры: приглашение тоже проходит барьер полного состава
        for n in nodes.iter_mut() {
            net_bar_one(n, &mut t, other.0, other.1, 0);
        }
        let full = nodes
            .iter_mut()
            .map(|n| net_wait_bar(n, &ids, &mut t, other.0, other.1, 0))
            .collect::<Vec<_>>();
        assert_eq!(full, vec![true, true, true], "фаза 0 не собралась");

        // фаза 1 эры 4 не приходит после сбора фазы 0 эры 5: счёт эры строгий
        for n in nodes.iter_mut() {
            net_bar_one(n, &mut t, other.0, other.1, 1);
        }
        let wrong = net_wait_bar(&mut nodes[0], &ids, &mut t, era.0, era.1, 0);
        assert!(!wrong, "бары чужой эры текут в барьер прошлой");
    }

    /// Книга-вывод работает и НА БАРЬЕРАХ: бары подписаны sim-ключами,
    /// decode_with_book выводит книгу из id (узел без книги — прежнее
    /// поведение по умолчанию).
    #[test]
    fn net_bar_works_with_derived_sim_book() {
        use crate::transport::MeshTransport;
        let mut nodes: Vec<Node> = (0..2).map(|i| Node::new(i, 7, false)).collect();
        let ids: Vec<NodeId> = nodes.iter().map(|n| n.id).collect();
        assert!(nodes.iter().all(|n| n.book.is_empty()), "sim без книги");
        let mut t = MeshTransport::new(2);
        let era = (0u32, NodeId::sim(0));
        for n in nodes.iter_mut() {
            net_bar_one(n, &mut t, era.0, era.1, 1);
        }
        let full = nodes
            .iter_mut()
            .map(|n| net_wait_bar(n, &ids, &mut t, era.0, era.1, 1))
            .collect::<Vec<_>>();
        assert_eq!(full, vec![true, true], "sim-барьер сломан");
    }
}
