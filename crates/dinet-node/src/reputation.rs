//! Локальная per-peer репутация (P1): PoT-lite + аудиторские вердикты.
//!
//! Репутация НЕ консенсус и не заменяет подписи: каждый узел обновляет её
//! только из тех подписанных кадров, которые собрал сам. Поэтому здесь нет
//! глобального голосования за «плохих» — есть локальный счётчик доверия,
//! который влияет на ЛОКАЛЬНЫЕ решения:
//!
//! * PoT-lite (`RobustInput.steps`) отбраковывает кадры с ложным объёмом
//!   работы: `steps == 0` ⇔ нулевая дельта/норма, `steps ≤ train_steps`,
//!   все числа конечны. Доказанно невалидный вклад не идёт в скрининг.
//! * Вес голоса EvalVote ограничен 1..=3 и растёт только за проверенную
//!   работу/совпадение с кворумом. Новичок нейтрален (вес 1), ферма
//!   свежих ключей не получает мгновенного перевеса.
//! * После [`POT_BAN_FAULTS`] доказанных PoT-нарушений ключ локально
//!   перестаёт допускаться к reveal-вкладу (даже если новый кадр формально
//!   валиден) — цена сибил-ключа повышается, но не абсолютизируется.
//! * Карта строго per-peer: собственный вклад в неё не пишется, поэтому
//!   вес СВОЕГО голоса всегда 1. PoT-lite не доказывает работу, и
//!   самооценка не должна усиливать собственный кворум.
//!
//! Выбор агрегатора/аудиторов остаётся равномерной ротацией `roles`: гейт
//! ролей по репутации требует ОДИНАКОВОГО у всех подписанного снапшота
//! истории (v2), иначе потеря кадра разводит узлы по разным агрегаторам.
//! Здесь сознательно нет глобального «забанить навсегда»: счёт затухает,
//! а порог бана снимается только вместе с ключом.

/// Границы локального счёта: не даём одному пиру навсегда задавить или
/// выкупить доверие, даже если он долго был единственным активным.
pub const SCORE_MIN: i32 = -24;
pub const SCORE_MAX: i32 = 24;
/// Максимальный вес голоса доверенного пира (нейтральный — 1).
pub const MAX_VOTE_WEIGHT: u32 = 3;
/// Счёт, с которого пир считается проверенным (вес голоса ≥2).
pub const TRUSTED_SCORE: i32 = 4;
/// Счёт максимального веса голоса.
pub const MAX_WEIGHT_SCORE: i32 = 12;
/// После стольких доказанных PoT-нарушений вклад ключа локально не
/// принимается: PoT-проверка дешёвая, но повторная ложь о работе — сигнал.
pub const POT_BAN_FAULTS: u32 = 3;

/// Наблюдаемая локально репутация одного ключа (`NodeId`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PeerRep {
    /// Счёт доверия: + за проверенную работу/совпадение с кворумом,
    /// − за доказанное зло. Затухает к нулю по эрам (см. `tick`).
    pub score: i32,
    /// Сколько эр пир предъявил PoT-валидный вклад с `steps > 0`.
    pub work_eras: u32,
    /// Доказанные нарушения PoT (`steps`/дельта/норма не сходятся).
    pub pot_faults: u32,
    /// Расхождения с аудиторским кворумом (byz-аудитор/агрегатор).
    pub audit_faults: u32,
    /// Последняя эра, в которой пир наблюдался (для затухания).
    pub last_era: u32,
}

impl PeerRep {
    /// Вес голоса: 1 — нейтральный/подозрительный, 2 — проверенный,
    /// 3 — давно проверенный. Отрицательный счёт НЕ обнуляет голос:
    /// иначе кворум можно было бы сорвать штормом свежих ключей.
    #[must_use]
    pub fn vote_weight(&self) -> u32 {
        if self.score >= MAX_WEIGHT_SCORE {
            MAX_VOTE_WEIGHT
        } else if self.score >= TRUSTED_SCORE {
            2
        } else {
            1
        }
    }

    /// Валидный PoT-вклад. `worked == false` — узел честно признал
    /// `steps == 0` (пустой батч); это не работа и не нарушение.
    pub fn pot_valid(&mut self, era: u32, worked: bool) {
        self.tick(era);
        if worked {
            self.work_eras = self.work_eras.saturating_add(1);
            self.bump(2);
        }
    }

    /// Доказанно невалидный PoT: кадр не идёт в скрининг.
    pub fn pot_invalid(&mut self, era: u32) {
        self.tick(era);
        self.pot_faults = self.pot_faults.saturating_add(1);
        self.bump(-6);
    }

    /// Вклад прошёл robust-скрининг (norm-band + Krum).
    pub fn screen_accepted(&mut self, era: u32) {
        self.tick(era);
        self.bump(1);
    }

    /// Вклад отброшен robust-скринингом (норма/выброс). Не применяется к
    /// честному `steps == 0`: у новичка без материала нет вины.
    pub fn screen_dropped(&mut self, era: u32) {
        self.tick(era);
        self.bump(-2);
    }

    /// Голос EvalVote совпал (или нет) с локальным кворумом эры.
    pub fn vote(&mut self, era: u32, matched: bool) {
        self.tick(era);
        self.bump(if matched { 1 } else { -2 });
    }

    /// LazyAudit-вердикт аудитора совпал (или нет) с кворумом панели.
    pub fn audit(&mut self, era: u32, matched: bool) {
        self.tick(era);
        if matched {
            self.bump(1);
        } else {
            self.audit_faults = self.audit_faults.saturating_add(1);
            self.bump(-3);
        }
    }

    /// Агрегатор эры опубликовал сумму, которую принял аудиторский кворум.
    pub fn aggregator_honest(&mut self, era: u32) {
        self.tick(era);
        self.bump(1);
    }

    /// Агрегатор эры опубликовал сумму, отвергнутую кворумом.
    pub fn aggregator_failed(&mut self, era: u32) {
        self.tick(era);
        self.bump(-4);
    }

    /// Агрегатор эры вообще не опубликовал AggCommit (пропуск роли).
    pub fn aggregator_missing(&mut self, era: u32) {
        self.tick(era);
        self.bump(-1);
    }

    /// Затухание: раз в эру счёт приближается к нулю на 1/8. Старое
    /// доверие и старые обиды не вечны; пропуск эр не обнуляет мгновенно.
    fn tick(&mut self, era: u32) {
        if era <= self.last_era {
            return;
        }
        // Ограничиваем «долг» затухания: за 32 пропущенные эры счёт уже
        // практически обнулён, дальше цикл не нужен.
        let gap = (era - self.last_era).min(32);
        for _ in 0..gap {
            self.score = self.score * 7 / 8;
        }
        self.last_era = era;
    }

    fn bump(&mut self, pts: i32) {
        self.score = self.score.saturating_add(pts).clamp(SCORE_MIN, SCORE_MAX);
    }
}

/// Ошибка PoT-lite; строка — для логов/диагностики, на wire не уходит.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PotError {
    /// `steps` больше, чем разрешено конфигом эры.
    StepsOverCap,
    /// NaN/∞/отрицательная норма или нечисловая дельта.
    NonFinite,
    /// `steps`, норма и дельта противоречат друг другу.
    WorkMismatch,
}

impl PotError {
    #[must_use]
    pub fn reason(self) -> &'static str {
        match self {
            PotError::StepsOverCap => "steps > train_steps",
            PotError::NonFinite => "non-finite norm/delta",
            PotError::WorkMismatch => "steps/norm/delta mismatch",
        }
    }
}

/// PoT-lite: проверка заявленного объёма работы БЕЗ доверия к счётчику.
///
/// Инвариант честного `local_fit`: пустой батч → `steps == 0`, норма 0,
/// дельта целиком нулевая; непустой → `steps > 0`, норма > 0, дельта
/// ненулевая (DP-шум входит в дельту). Поэтому три «нулевости» обязаны
/// совпадать. Верхняя граница `steps ≤ max_steps` не даёт заявить работу
/// сверх конфига эры и используется как грубый Sybil-демпфер.
pub fn check_pot(steps: u32, norm: f32, delta: &[f32], max_steps: u32) -> Result<(), PotError> {
    if steps > max_steps {
        return Err(PotError::StepsOverCap);
    }
    if !norm.is_finite() || norm < 0.0 || delta.iter().any(|v| !v.is_finite()) {
        return Err(PotError::NonFinite);
    }
    let zero_delta = delta.iter().all(|v| *v == 0.0);
    let zero_norm = norm == 0.0;
    let zero_steps = steps == 0;
    if zero_delta == zero_norm && zero_norm == zero_steps {
        Ok(())
    } else {
        Err(PotError::WorkMismatch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta(n: usize, v: f32) -> Vec<f32> {
        vec![v; n]
    }

    #[test]
    fn pot_accepts_honest_work_and_idle_newcomer() {
        // непустой батч: шаги, норма и дельта ненулевые
        assert_eq!(check_pot(150, 1.25, &delta(8, 0.5), 150), Ok(()));
        // пустой батч: все три нулевые — честный newcomer
        assert_eq!(check_pot(0, 0.0, &delta(8, 0.0), 150), Ok(()));
        // меньше шагов, чем конфиг, — тоже валидная работа
        assert_eq!(check_pot(7, 0.3, &delta(8, 0.1), 150), Ok(()));
    }

    #[test]
    fn pot_rejects_overclaim_and_inconsistent_work() {
        assert_eq!(check_pot(151, 1.0, &delta(8, 0.5), 150), Err(PotError::StepsOverCap));
        // 0 шагов, но ненулевая дельта
        assert_eq!(check_pot(0, 1.0, &delta(8, 0.5), 150), Err(PotError::WorkMismatch));
        // шаги есть, а дельта/норма нулевые
        assert_eq!(check_pot(150, 0.0, &delta(8, 0.0), 150), Err(PotError::WorkMismatch));
        // норма ненулевая, дельта нулевая
        assert_eq!(check_pot(150, 1.0, &delta(8, 0.0), 150), Err(PotError::WorkMismatch));
        assert_eq!(check_pot(150, 1.0, &delta(8, 0.5), 150), Ok(()));
    }

    #[test]
    fn pot_rejects_nonfinite_values() {
        assert_eq!(check_pot(1, f32::NAN, &delta(4, 0.1), 10), Err(PotError::NonFinite));
        assert_eq!(check_pot(1, -0.1, &delta(4, 0.1), 10), Err(PotError::NonFinite));
        assert_eq!(check_pot(1, 0.1, &[0.0, f32::INFINITY], 10), Err(PotError::NonFinite));
    }

    #[test]
    fn newcomer_is_neutral_and_verified_work_raises_weight() {
        let mut r = PeerRep::default();
        assert_eq!(r.vote_weight(), 1, "новичок нейтрален, не забанен");
        // несколько эр проверенной работы: +2 за работу, +1 за скрининг
        for era in 0..6 {
            r.pot_valid(era, true);
            r.screen_accepted(era);
        }
        assert!(r.score >= TRUSTED_SCORE);
        assert_eq!(r.vote_weight(), 2);
        for era in 6..30 {
            r.pot_valid(era, true);
            r.screen_accepted(era);
        }
        assert_eq!(r.vote_weight(), MAX_VOTE_WEIGHT, "вес ограничен сверху");
        assert!(r.score <= SCORE_MAX);
    }

    #[test]
    fn proven_faults_lower_score_but_never_silence_vote() {
        let mut r = PeerRep::default();
        for era in 0..20 {
            r.pot_invalid(era);
            r.audit(era, false);
        }
        assert_eq!(r.pot_faults, 20);
        assert_eq!(r.audit_faults, 20);
        assert_eq!(r.score, SCORE_MIN);
        assert_eq!(r.vote_weight(), 1, "голос не обнуляется — кворум не сломать");
        assert!(r.pot_faults >= POT_BAN_FAULTS);
    }

    #[test]
    fn idle_eras_decay_score_toward_neutral() {
        let mut r = PeerRep::default();
        for era in 0..6 {
            r.pot_valid(era, true);
            r.screen_accepted(era);
        }
        let trained = r.score;
        assert!(trained > 0);
        // 32 эры молчания — счёт почти обнулён
        r.pot_valid(100, false);
        assert!(r.score.abs() < trained / 8, "затухание: {trained} → {}", r.score);
        assert!(r.last_era == 100);
    }
}
