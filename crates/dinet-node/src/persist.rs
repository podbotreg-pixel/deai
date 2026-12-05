//! Локальный персист состояния узла (P1/P2): репутация + DP-счётчик.
//!
//! Состояние НЕ летит на провод: это личный файл клиента (рой-KV, 0600).
//! Без него рестарт обнулял два разных счётчика:
//! * `Node.reps` — локальное доверие к пирам (Sybil-цена): после
//!   перезапуска бан PoT-нарушителя и вес голоса терялись;
//! * `Node.dp_eps_spent` — последовательная композиция ε: рестарт
//!   позволял бесконечно «дозаряжать» бюджет приватности.
//!
//! Формат — versioned text (локальный, не wire): первая строка-магия,
//! дальше строки `dp/rel/rep`. Битые/чужие строки пропускаются, счёт и
//! счётчики клампятся в допустимые границы; число пиров ограничено
//! [`MAX_STATE_PEERS`], чтобы раздутый файл не съел память.
//!
//! ЧЕСТНО: запись best-effort после эры. Падение ровно между релизом
//! reveal и записью может повторить расход ε одной эры; для строгого
//! write-ahead нужен журнал на провод/диск (v2).

use crate::reputation::{PeerRep, SCORE_MAX, SCORE_MIN};
use crate::swarm::{Node, NodeId};

/// Магия/версия локального состояния.
pub const STATE_MAGIC: &str = "dinet-node-state v1";
/// Потолок числа пиров в файле: защита от раздутого/повреждённого KV.
pub const MAX_STATE_PEERS: usize = 4096;

impl Node {
    /// Сериализовать локальное состояние (репутация пиров + DP-счётчики).
    /// Своя запись не пишется: карта per-peer (см. `reputation`).
    pub fn state_text(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(64 + self.reps.len().min(MAX_STATE_PEERS) * 96);
        out.push_str(STATE_MAGIC);
        out.push('\n');
        let _ = writeln!(out, "dp {:08x}", self.dp_eps_spent.to_bits());
        let _ = writeln!(out, "rel {}", self.dp_releases);
        let mut peers = 0usize;
        for (id, r) in &self.reps {
            if *id == self.id {
                continue; // per-peer: себя не сохраняем
            }
            if peers >= MAX_STATE_PEERS {
                break;
            }
            peers += 1;
            let _ = writeln!(
                out,
                "rep {} {} {} {} {} {}",
                id.hex(),
                r.score,
                r.work_eras,
                r.pot_faults,
                r.audit_faults,
                r.last_era
            );
        }
        out
    }

    /// Загрузить локальное состояние поверх текущего. Возвращает число
    /// принятых пиров. Чужая версия/мусор — no-op (0), файл не доверяем
    /// слепо: счёт ограничен, дубликаты перезаписываются последними.
    pub fn load_state_text(&mut self, text: &str) -> usize {
        let mut lines = text.lines();
        if lines.next().map(str::trim) != Some(STATE_MAGIC) {
            return 0;
        }
        let mut loaded = 0usize;
        for line in lines {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.as_slice() {
                ["dp", bits] => {
                    let Ok(bits) = u32::from_str_radix(bits, 16) else {
                        continue;
                    };
                    let eps = f32::from_bits(bits);
                    if eps.is_finite() && eps >= 0.0 {
                        self.dp_eps_spent = eps;
                    }
                }
                ["rel", n] => {
                    if let Ok(n) = n.parse::<u32>() {
                        self.dp_releases = n;
                    }
                }
                ["rep", hex, score, work, pot, audit, last] => {
                    if loaded >= MAX_STATE_PEERS {
                        break;
                    }
                    let Some(id) = parse_hex32(hex) else {
                        continue;
                    };
                    // Себе репутацию не восстанавливаем: карта per-peer.
                    if id == self.id {
                        continue;
                    }
                    let (Ok(score), Ok(work), Ok(pot), Ok(audit), Ok(last)) = (
                        score.parse::<i32>(),
                        work.parse::<u32>(),
                        pot.parse::<u32>(),
                        audit.parse::<u32>(),
                        last.parse::<u32>(),
                    ) else {
                        continue;
                    };
                    self.reps.insert(
                        id,
                        PeerRep {
                            score: score.clamp(SCORE_MIN, SCORE_MAX),
                            work_eras: work,
                            pot_faults: pot,
                            audit_faults: audit,
                            last_era: last,
                        },
                    );
                    loaded += 1;
                }
                _ => {}
            }
        }
        loaded
    }
}

/// 64 hex-символа → полный адрес. Никаких коротких префиксов.
fn parse_hex32(s: &str) -> Option<NodeId> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, chunk) in s.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(NodeId(out))
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peer(n: u16) -> NodeId {
        NodeId::sim(n)
    }

    #[test]
    fn state_roundtrip_restores_reputation_and_dp() {
        let mut a = Node::new(1, 7, false);
        a.dp_eps_spent = 12.5;
        a.dp_releases = 3;
        a.reps.insert(
            peer(2),
            PeerRep {
                score: 7,
                work_eras: 4,
                pot_faults: 1,
                audit_faults: 2,
                last_era: 9,
            },
        );
        a.reps.insert(peer(3), PeerRep { score: -4, pot_faults: 3, last_era: 5, ..Default::default() });
        let text = a.state_text();
        assert!(text.starts_with(STATE_MAGIC));

        let mut b = Node::new(1, 7, false);
        assert_eq!(b.load_state_text(&text), 2);
        assert_eq!(b.reps, a.reps, "карта пиров не сошлась");
        assert_eq!(b.dp_eps_spent.to_bits(), a.dp_eps_spent.to_bits(), "ε потерян");
        assert_eq!(b.dp_releases, 3);
        // повторная загрузка не дублирует и не ломает карту
        assert_eq!(b.load_state_text(&text), 2);
        assert_eq!(b.reps.len(), 2);
    }

    #[test]
    fn state_is_per_peer_and_survives_self_entry() {
        let mut a = Node::new(1, 7, false);
        a.reps.insert(a.id, PeerRep { score: 24, work_eras: 99, last_era: 1, ..Default::default() });
        let text = a.state_text();
        assert!(!text.contains(&a.id.hex()), "себя в state писать нельзя");
        let mut b = Node::new(1, 7, false);
        assert_eq!(b.load_state_text(&text), 0);
        assert!(b.reps.is_empty(), "self не восстанавливается");
    }

    #[test]
    fn corrupt_and_foreign_state_is_ignored_or_clamped() {
        let mut n = Node::new(1, 7, false);
        n.dp_eps_spent = 1.0;
        assert_eq!(n.load_state_text("мусор\nrep ..."), 0);
        assert_eq!(n.dp_eps_spent, 1.0, "чужой формат не трогает счётчик");
        let foreign = "dinet-node-state v2\ndp 00000000\n";
        assert_eq!(n.load_state_text(foreign), 0);
        assert_eq!(n.dp_eps_spent, 1.0);

        let id = peer(2).hex();
        let text = format!(
            "{STATE_MAGIC}\n\
             dp 7fc00000\n\
             dp 41100000\n\
             rel 4\n\
             rep {id} 999 4294967295 0 0 4294967295\n\
             rep {id} not-a-number 1 2 3 4\n\
             rep короткий 1 2 3 4 5\n"
        );
        assert_eq!(n.load_state_text(&text), 1);
        assert_eq!(n.dp_eps_spent, 9.0);
        assert_eq!(n.dp_releases, 4);
        let r = n.reps[&peer(2)];
        assert_eq!(r.score, SCORE_MAX, "счёт кламплен");
        assert_eq!(r.work_eras, u32::MAX);
        assert_eq!(r.last_era, u32::MAX);
    }

    #[test]
    fn state_peer_cap_holds() {
        let mut n = Node::new(1, 7, false);
        let mut text = String::from(STATE_MAGIC);
        text.push('\n');
        for i in 0..(MAX_STATE_PEERS + 8) {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&(i as u32).to_le_bytes());
            let id = NodeId(raw).hex();
            text.push_str(&format!("rep {id} 1 0 0 0 0\n"));
        }
        assert_eq!(n.load_state_text(&text), MAX_STATE_PEERS);
        assert_eq!(n.reps.len(), MAX_STATE_PEERS);
    }

    #[test]
    fn state_peer_cap_holds_on_save() {
        let mut n = Node::new(1, 7, false);
        for i in 0..(MAX_STATE_PEERS + 8) {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&(i as u32).to_le_bytes());
            n.reps.insert(NodeId(raw), PeerRep::default());
        }
        let text = n.state_text();
        assert_eq!(
            text.lines().filter(|l| l.starts_with("rep ")).count(),
            MAX_STATE_PEERS,
            "файл состояния не должен расти сверх потолка"
        );
        let mut m = Node::new(1, 7, false);
        assert_eq!(m.load_state_text(&text), MAX_STATE_PEERS);
    }
}
