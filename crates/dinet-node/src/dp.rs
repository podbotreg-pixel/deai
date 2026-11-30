//! Учёт бюджета дифференциальной приватности (Gaussian mechanism).
//!
//! Каждый reveal-релиз `RobustInput` — это вектор дельты с L2-чувствительностью
//! `2·max_norm` (замена одного сэмпла) и гауссовым шумом `sigma` на компоненту.
//! Верхняя оценка ε одного релиза:
//!
//! ```text
//! ε = Δ · sqrt(2·ln(1.25/δ)) / σ
//! ```
//!
//! Композиция — базовая последовательная (ε складываются). Узел хранит
//! израсходованный ε и перестаёт публиковать индивидуальные reveal-дельты,
//! когда бюджет исчерпан; masked-эры продолжают идти через secure-agg.
//!
//! ВАЖНО: при `sigma = 0.002` и `Δ = 4` ε одного релиза ≈ 9.7e3 — это
//! номинальная, а не практическая приватность. Для реального ε порядка
//! единиц нужен σ порядка единиц, что заметно снижает пользу дельты.
//! Бюджет делает компромисс явным и настраиваемым, а не скрытым.

/// ε одного гауссова релиза. `INFINITY` — механизм без гарантий
/// (σ ≤ 0 или δ вне (0,1)).
pub fn gaussian_epsilon(sensitivity: f32, sigma: f32, delta: f32) -> f32 {
    if !sigma.is_finite() || sigma <= 0.0 {
        return f32::INFINITY;
    }
    if !delta.is_finite() || delta <= 0.0 || delta >= 1.0 {
        return f32::INFINITY;
    }
    if !sensitivity.is_finite() || sensitivity < 0.0 {
        return f32::INFINITY;
    }
    sensitivity * (2.0 * (1.25 / delta).ln()).sqrt() / sigma
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epsilon_grows_as_sigma_falls() {
        let a = gaussian_epsilon(4.0, 1.0, 1e-5);
        let b = gaussian_epsilon(4.0, 0.002, 1e-5);
        assert!(a.is_finite() && b.is_finite());
        assert!(b > a * 100.0, "σ в 500 раз меньше → ε в 500 раз больше: {a} vs {b}");
        assert!(gaussian_epsilon(4.0, 0.0, 1e-5).is_infinite());
        assert!(gaussian_epsilon(4.0, 1.0, 0.0).is_infinite());
    }

    #[test]
    fn sequential_composition_is_additive() {
        let eps = gaussian_epsilon(4.0, 1.0, 1e-5);
        let budget = 2.0 * eps;
        let mut spent = 0.0;
        let mut releases = 0;
        for _ in 0..3 {
            if spent + eps <= budget {
                spent += eps;
                releases += 1;
            }
        }
        assert_eq!(releases, 2);
        assert!(spent <= budget);
    }
}
