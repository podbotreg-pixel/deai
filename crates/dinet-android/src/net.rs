//! Сетевой вклад телефона (M3, шаг 3): dial роя через libp2p-мост
//! (TCP+Noise+Yamux+gossipsub) и участие в эрах роя НА РЕАЛЬНОЙ СЕТИ —
//! тот же ход, что у `keeper_dynamic_join`/`netswarm`, но телефон —
//! ВНЕШНИЙ клиент: смотритель роя (`swarmkeeper`) держит порты, телефон
//! входит волной между эрами и уходит после чек-пойнта.
//!
//! Состав согласован Hello-волной (самосертификация id), вклад —
//! masked-доля своего батча, REVEAL-чек-пойнт роя применяем к реплике
//! чата так же, как локальный. Реестр сетевого вклада — append-only
//! файл `<base>.net-reg` (переживает рестарты).

use dinet_client::pairs_to_batch;
use dinet_node::join::roster_now;
use dinet_node::registry_phase::notary_min;
use dinet_node::swarm::{Node, PeerBook, SimConfig};
use dinet_p2p::swarm_net::{client_join_session, wave_until_quiet};
use dinet_registry::RegistryLog;

use crate::{P_LAST_ROSTER, P_LAST_SEEN, P_NET_REG, PhoneCore};

/// Волновой бюджет: минимум итераций (≈3.5с — mesh graft) и максимум
/// (≈6.3с); тик волны ≈70мс. Меньше минимума затихать нельзя: раньше
/// graft'а объявления состава ещё не доезжают.
const WAVE_MIN: u32 = 50;
const WAVE_MAX: u32 = 90;
/// Бюджет ожидания приглашения эры: тиков по ≈60мс (≤21с на эру; рой
/// гонит эры без нас — приглашение приходит, когда минёр начинает эру).
const WAIT_TICKS: u32 = 350;
/// Пауза на graft mesh после dial'ов (как в драйверах dinet-p2p).
const GRAFT_MS: u64 = 1600;

impl PhoneCore {
    /// СЕТЕВОЙ вклад: dial роя («рой:peers»), волна состава, серия сетевых
    /// эр на реальном TCP до чек-пойнта REVEAL (≤ `max_eras`). Чек-пойнт
    /// роя применяется к реплике чата как локальный; счётчики эр — в
    /// рой-KV каждую эру. Ошибки — человекочитаемые (GUI/лог воркера).
    ///
    /// Гейт согласия стоит ПЕРВЫМ: без `рой:consent_net=1` не поднимается
    /// мост и не отправляется ни один кадр. Это инвариант ядра, а не только
    /// UI: deep-link/воркер/чужой вызов не обойдут выключенный тумблер.
    ///
    /// Мост поднимается через `spawn_lan` (loopback + все LAN-IPv4):
    /// mDNS в libp2p не отдаёт соседу loopback-адрес, поэтому один
    /// `0.0.0.0` без реальных IP молчал. Адреса из «рой:peers» — явный
    /// bootstrap; остальных соседей в той же Wi-Fi сети мост находит сам.
    pub fn net_tick(&mut self, max_eras: u32) -> Result<String, String> {
        if !self.net_consent() {
            return Err(
                "сетевой вклад выключен: нет согласия пользователя \
                 (экран «Сеть» → «Согласие на сетевой вклад»)"
                    .into(),
            );
        }
        let addrs = self.peers();
        let mut bridge = dinet_p2p::GossipBridge::spawn_lan(self.node.id, self.node_seed)
            .map_err(|e| format!("мост не поднялся: {e}"))?;
        for a in &addrs {
            let _ = bridge.dial_str(a);
        }
        std::thread::sleep(std::time::Duration::from_millis(GRAFT_MS));

        // узел на время сессии живёт локально (PeerBook не Clone);
        // адаптер телефона продолжается эрами роя, телефон с 0-материалом
        // не отправляется домой — эра честно ждёт приглашения
        let mut node = std::mem::replace(
            &mut self.node,
            Node::with_seed(self.node_seed, crate::WORLD_SEED, false),
        );
        let batch = pairs_to_batch(&self.valid_pairs());
        let mut book = PeerBook::empty();
        // реестр сетевого вклада: append-only, переживает рестарты;
        // порог от МИНИМАЛЬНОГО состава — переживает рост роя (старые
        // записи с меньшим кворумом не бракуются при перечитывании)
        let reg_path = self.base.with_extension("net-reg");
        let mut reg = RegistryLog::open(&reg_path, notary_min(3))
            .map_err(|e| format!("реестр сети: {e}"))?;
        let cfg = SimConfig::default();
        let session = match client_join_session(
            std::slice::from_mut(&mut node),
            &mut book,
            &mut bridge,
            &mut reg,
            &cfg,
            2026,
            batch,
            max_eras,
            WAVE_MIN,
            WAVE_MAX,
            WAIT_TICKS,
        ) {
            Ok(s) => s,
            Err(e) => {
                self.node = node;
                // сессия могла успеть прокрутить эры: прокси и состояние
                // (репутация/ε) тоже персистим — частичный прогресс не теряем
                self.persist_proxy();
                self.persist_node_state();
                let _ = self
                    .kv
                    .put(P_NET_REG, &(reg.len() as u32).to_le_bytes());
                return Err(e);
            }
        };
        self.node = node;
        // реестр сети после сессии: метрика экрана «Рой» (append-only файл,
        // при входе с середины догоняется фазой H перед печатью)
        let _ = self
            .kv
            .put(P_NET_REG, &(reg.len() as u32).to_le_bytes());
        // EFFEKT-прокси телефона персистит: глубина копится сессиями
        // (рестарт процесса не сбивает — KV «рой:proxy»)
        self.persist_proxy();
        // репутация пиров и DP-счётчик: сессия могла длиться много эр
        self.persist_node_state();
        // счётчики: эры по участию, чек-пойнты по REVEAL — пишем сразу
        // (рестарт между сессиями не сбивает счёт)
        self.eras += session.notes.len() as u32;
        let _ = self.kv.put("рой:eras", &self.eras.to_le_bytes());
        let mut note = session.notes.join("; ");
        if session.reveals > 0 {
            self.cps += session.reveals;
            self.apply_checkpoint();
            note.push_str(&format!("; чек-пойнт роя {}-й применён к чату", self.cps));
        }
        if let Some(era) = session.last_era {
            let _ = self.kv.put("рой:net_done", &era.to_le_bytes());
        }
        Ok(note)
    }

    /// Лёгкий PROBE роя (экран «Рой», кнопка «Обновить состав»): поднять
    /// мост, dial адресов роя, волна состава до тишины — БЕЗ эр (это не
    /// вклад, а «кто сейчас в сети»). Состав и время контакта персистим
    /// («рой:last_roster»/«рой:last_seen») — `swarm_stats` показывает их
    /// и после выхода из сети. Состав от 1 узла (только я) — не ошибка:
    /// честный ответ «рой не отвечает».
    pub fn net_probe(&mut self) -> Result<String, String> {
        let addrs = self.peers();
        // spawn_lan, как в webchat/OpenAI API: loopback + LAN-IPv4, чтобы
        // mDNS мог вернуть соседу reachable-адрес. Без явных адресов
        // «рой:peers» probe всё равно ищет соседей в локальной сети.
        let mut bridge = dinet_p2p::GossipBridge::spawn_lan(self.node.id, self.node_seed)
            .map_err(|e| format!("мост не поднялся: {e}"))?;
        for a in &addrs {
            let _ = bridge.dial_str(a);
        }
        std::thread::sleep(std::time::Duration::from_millis(GRAFT_MS));
        // узел на время probe живёт локально (PeerBook не Clone)
        let mut node = std::mem::replace(
            &mut self.node,
            Node::with_seed(self.node_seed, crate::WORLD_SEED, false),
        );
        let mut book = PeerBook::empty();
        wave_until_quiet(
            std::slice::from_mut(&mut node),
            &mut book,
            &mut bridge,
            WAVE_MIN,
            WAVE_MAX,
        );
        let roster = roster_now(node.id, &book);
        self.node = node;
        // персист состава и времени (экран «Рой» читает после выхода)
        let mut rb = Vec::with_capacity(roster.len() * 32);
        for id in &roster {
            rb.extend_from_slice(&id.0);
        }
        let _ = self.kv.put(P_LAST_ROSTER, &rb);
        let _ = self.kv.put(P_LAST_SEEN, &crate::now_ts().to_le_bytes());
        if roster.len() < 2 {
            return Ok(format!(
                "рой не отвечает: состав {roster:?} — только я (проверь адреса/сеть)"
            ));
        }
        Ok(format!(
            "рой на связи: состав {roster:?} ({} узлов)",
            roster.len()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::tmp;
    use dinet_node::join::roster_announce;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Probe без адресов не падает, а честно ищет соседей через mDNS и
    /// возвращает «рой не отвечает» (в тестовой среде соседей нет).
    #[test]
    fn probe_without_addrs_reports_honest_offline() {
        let _net = dinet_testkit::lock_net();
        let dir = tmp("probe-noaddrs");
        let mut core = PhoneCore::open(&dir).unwrap();
        let note = core.net_probe().unwrap();
        assert!(note.contains("рой не отвечает"), "note: {note}");
    }

    /// Probe поверх РЕАЛЬНОГО TCP: два узла роя (loopback, Hello-волна)
    /// и телефон — состав [0, 1, <id телефона>] виден, эр НЕТ (probe не
    /// вклад). Состав и «видели» персистят: рестарт → экран «Рой».
    ///
    /// Взаимоисключение с другими сетевыми тестами: файловый lock
    /// dinet-testkit (mdns на loopback переливает Hello между роями).
    #[test]
    fn probe_over_real_network() {
        let _net = dinet_testkit::lock_net();
        let dir = tmp("probe");
        // мосты узлов роя: сиды 0x50+id — PeerId отличен от телефона
        // (случайный seed) и от соседних сьютов (mdns/loopback-коллизии
        // одинаковых PeerId связывали чужие рои и теряли кадры)
        let mut bridges = Vec::new();
        for id in [0u16, 1] {
            let seed = [0x50u8.wrapping_add(id as u8); 32];
            let nid = dinet_node::swarm::NodeId::from_pubkey(
                &dinet_crypto::Ed25519Signer::from_seed(&seed).pubkey(),
            );
            bridges.push(dinet_p2p::GossipBridge::spawn(nid, seed).expect("мост узла роя"));
        }
        let addrs: Vec<String> = bridges
            .iter()
            .map(|b| b.addr.clone().unwrap().to_string())
            .collect();
        // узлы роя вещают Hello в своей волне (как смотритель): СИГНЕР —
        // seed [id;32] (sim-схема самосертификации id), сам мост — 0x50+id;
        // stop-флаг — анонсеры затихают сразу после probe (не мешая
        // следующим сетевым тестам под локом)
        let stop = Arc::new(AtomicBool::new(false));
        for id in 0..2u16 {
            let seed = [0x50u8.wrapping_add(id as u8); 32];
            let mut n = Node::with_seed(seed, crate::WORLD_SEED, false);
            let mut b = bridges.remove(0);
            let st = stop.clone();
            std::thread::spawn(move || {
                // потолок ≈8с — заведомо длиннее волны probe (3.5–6.3с)
                for _ in 0..40 {
                    if st.load(Ordering::Relaxed) {
                        break;
                    }
                    roster_announce(&mut n, &mut b);
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
            });
        }
        let mut core = PhoneCore::open(&dir).unwrap();
        for a in &addrs {
            core.add_peer(a).unwrap();
        }
        let note = core.net_probe().unwrap();
        stop.store(true, Ordering::Relaxed); // волна набрана — тишина
        let mut want = vec![
            core.node.id,
            dinet_node::swarm::NodeId::from_pubkey(
                &dinet_crypto::Ed25519Signer::from_seed(&[0x50u8; 32]).pubkey(),
            ),
            dinet_node::swarm::NodeId::from_pubkey(
                &dinet_crypto::Ed25519Signer::from_seed(&[0x51u8; 32]).pubkey(),
            ),
        ];
        want.sort_unstable();
        let want_s = format!("{want:?}");
        assert!(note.contains(&format!("состав {want_s}")), "note: {note}");
        assert!(note.contains("3 узлов"), "note: {note}");
        assert_eq!(core.eras, 0, "probe не гонит эр");
        assert_eq!(core.cps, 0, "probe не трогает чек-пойнты");
        // персист: рестарт — состав и «видели» живы (экран «Рой»)
        drop(core);
        let core = PhoneCore::open(&dir).unwrap();
        let s = core.swarm_stats();
        assert!(s.contains(&want_s), "{s}");
        assert!(s.contains("видели 0 мин назад"), "{s}");
        // анонсерам — выйти (итерация ≤200мс), мостам — упасть: следующий
        // сетевой тест под локом начинает в тишине
        std::thread::sleep(std::time::Duration::from_millis(400));
    }
}
