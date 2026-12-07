//! Публичный eval baseline v0: воспроизводимые цифры для `toy-v0`.
//!
//! Это НЕ бенчмарк общей LLM. Toy-модель — детерминированный полигон
//! федеративного обучения: словарь 8 токенов, контекст 4 токена, правило
//! `next = (t3 + 1) % 8`, обучаемый LoRA-адаптер 448 параметров. Baseline
//! нужен, чтобы любой мог повторить замеры одной командой и увидеть, что
//! именно проверяет проект, а что пока не проверяет.
//!
//! Три независимых замера:
//! - `toy`: точность next-token на фиксированном held-out наборе до и после
//!   локального обучения (без DP-шума: σ=0, чтобы измерять обучение, а не
//!   приватность);
//! - `rag`: hit@1 / hit@3 / MRR локального поиска по фиксированному набору
//!   документов и вопросов (hash-эмбеддинг, без сети и без облака);
//! - `swarm`: 6 узлов / 4 эры / 20% Byzantine на in-memory mesh — проверка
//!   masked-агрегации, reveal-скрининга и чек-пойнтов (σ=0, DP-бюджет снят).
//!
//! Всё детерминировано сидами; сеть не используется; персональных данных нет.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use dinet_fl::toy_llm::toy_world::honesty_batch;
use dinet_fl::toy_llm::{local_fit, LoRAAdapter, ToyBase, ToyModel};
use dinet_fl::Lcg;
use dinet_memory::kv::KvStore;
use dinet_memory::rag::{search_store, store_doc};
use dinet_node::swarm::{accuracy, simulate, SimConfig};

pub const SCHEMA: &str = "dinet-eval-baseline/v0";
pub const MODEL: &str = "toy-v0";
pub const WORLD_SEED: u64 = 7;
pub const TRAIN_SEED: u64 = 2_026;
pub const EVAL_SEED: u64 = 424_242;
pub const TRAIN_SIZE: u32 = 128;
pub const EVAL_SIZE: u32 = 256;
pub const LOCAL_STEPS: u32 = 150;
pub const LOCAL_LR: f32 = 0.7;
pub const LOCAL_LAMBDA: f32 = 2.0;
pub const LOCAL_MAX_NORM: f32 = 100.0;
pub const SWARM_NODES: usize = 6;
pub const SWARM_ERAS: u32 = 4;
pub const SWARM_BYZANTINE_PCT: f32 = 0.20;
pub const SWARM_REVEAL_EVERY: u32 = 2;
pub const SWARM_TRAIN_STEPS: u32 = 40;
pub const SWARM_SEED: u64 = 2_026;

/// Фиксированные документы RAG-памяти. Тексты короткие и синтетические:
/// в них нет персональных данных, только маркеры для проверки поиска.
pub const RAG_DOCS: &[&str] = &[
    "Кодовое имя прототипа — «Полярная сова». Публичный запуск 14 марта. \
     Ответственная за релиз — Ника, бюджет пилота — 3 млн рублей.",
    "Хлеб на закваске «Мянни»: 500 г муки, 350 мл воды, 12 г соли, 4 г дрожжей. \
     Тесто подходит 40 минут при 24 °C, печь 45 минут при 230 °C.",
    "Отель «Мянни» в Тарту: бронь на имя Алексея, даты 7–9 февраля. \
     Поезд из Риги в 07:40, обратно в 18:10.",
    "Файловый picker на Android проверили на документе про сапфировую сову: \
     текст прочитан один раз и остался на телефоне.",
    "Deep-link dinet://cmd/doc добавляет текст в RAG-память Android. \
     Проверка шла на фразе «янтарный кит».",
    "Сетевой вклад по умолчанию выключен. Включить его можно только явным \
     согласием в настройках роя; без согласия кадры не уходят.",
    "Инфосфера хранит единицы опыта и инструкции; сырые диалоги и личные \
     документы в неё не публикуются.",
    "Локальная память режет документы на фрагменты до 900 символов и ищет \
     по ним hash-эмбеддингом без облака.",
];

/// Вопросы к `RAG_DOCS`: `(вопрос, индекс ожидаемого документа)`.
pub const RAG_QUERIES: &[(&str, usize)] = &[
    ("Когда публичный запуск Полярной совы?", 0),
    ("Сколько муки и воды нужно для хлеба Мянни?", 1),
    ("На чьё имя бронь в отеле Мянни?", 2),
    ("Что проверяли файловым picker на Android?", 3),
    ("Какая фраза использовалась в deep-link doc на Android?", 4),
    ("Как включить сетевой вклад?", 5),
    ("Что хранит инфосфера?", 6),
    ("На сколько символов режется документ в локальной памяти?", 7),
];

#[derive(Debug, Clone, PartialEq)]
pub struct ToyEval {
    pub base_accuracy: f32,
    pub trained_accuracy: f32,
    pub delta_l2: f32,
    pub train_size: u32,
    pub eval_size: u32,
    pub steps: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RagEval {
    pub docs: usize,
    pub queries: usize,
    pub hit_at_1: f32,
    pub hit_at_3: f32,
    pub mrr: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SwarmEval {
    pub nodes: usize,
    pub eras: u32,
    pub byzantine_pct: f32,
    pub train_steps: u32,
    pub checkpoints: u32,
    pub start_accuracy: f32,
    pub final_accuracy: f32,
    pub mean_contributors: f32,
    pub dropped_total: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Baseline {
    pub toy: ToyEval,
    pub rag: RagEval,
    pub swarm: SwarmEval,
}

/// Полный прогон baseline. Детерминирован: повторный вызов даёт те же числа.
#[must_use]
pub fn run() -> Baseline {
    Baseline {
        toy: run_toy_eval(),
        rag: run_rag_eval(),
        swarm: run_swarm_eval(),
    }
}

/// Точность next-token до/после локального обучения на held-out наборе.
#[must_use]
pub fn run_toy_eval() -> ToyEval {
    let base = ToyBase::from_seed(WORLD_SEED);
    let init = LoRAAdapter::lora_init(42);
    let train = honesty_batch(TRAIN_SIZE, TRAIN_SEED);
    let eval = honesty_batch(EVAL_SIZE, EVAL_SEED);

    let base_model = ToyModel { base: base.clone(), adapter: init.clone() };
    let base_accuracy = accuracy(&base_model, &eval);

    // σ=0: baseline измеряет обучение, а не DP-приватность.
    let mut rng = Lcg::new(99);
    let fit = local_fit(
        &base,
        &init,
        &train,
        LOCAL_STEPS,
        LOCAL_LR,
        LOCAL_LAMBDA,
        LOCAL_MAX_NORM,
        0.0,
        &mut rng,
    );
    let trained = apply_delta(&init, &fit.delta);
    let trained_model = ToyModel { base, adapter: trained };
    let trained_accuracy = accuracy(&trained_model, &eval);
    let delta_l2 = fit.delta.iter().map(|x| x * x).sum::<f32>().sqrt();

    ToyEval {
        base_accuracy,
        trained_accuracy,
        delta_l2,
        train_size: TRAIN_SIZE,
        eval_size: EVAL_SIZE,
        steps: fit.steps,
    }
}

/// Локальный RAG: hit@1, hit@3 и MRR на фиксированных документах/вопросах.
#[must_use]
pub fn run_rag_eval() -> RagEval {
    let dir = temp_dir("rag");
    let mut store = KvStore::open(&dir.join("mem.dlog")).expect("eval: открыть KV памяти");
    for doc in RAG_DOCS {
        store_doc(&mut store, doc, 1).expect("eval: записать документ");
    }

    let mut hit1 = 0usize;
    let mut hit3 = 0usize;
    let mut rr = 0.0f32;
    for (query, expected) in RAG_QUERIES {
        let hits = search_store(&store, query, 3);
        let rank = hits
            .iter()
            .position(|(doc, _)| doc.text == RAG_DOCS[*expected]);
        if rank == Some(0) {
            hit1 += 1;
        }
        if let Some(i) = rank {
            hit3 += 1;
            rr += 1.0 / (i + 1) as f32;
        }
    }
    let n = RAG_QUERIES.len() as f32;
    let out = RagEval {
        docs: RAG_DOCS.len(),
        queries: RAG_QUERIES.len(),
        hit_at_1: hit1 as f32 / n,
        hit_at_3: hit3 as f32 / n,
        mrr: rr / n,
    };
    let _ = std::fs::remove_dir_all(&dir);
    out
}

/// Сетевой baseline: 6 узлов, 4 эры, 20% Byzantine, σ=0 (агрегация, не DP).
/// Финальную точность читаем с честного узла, а не с первого (он Byzantine).
#[must_use]
pub fn run_swarm_eval() -> SwarmEval {
    let cfg = SimConfig {
        byzantine_pct: SWARM_BYZANTINE_PCT,
        reveal_every: SWARM_REVEAL_EVERY,
        train_steps: SWARM_TRAIN_STEPS,
        sigma: 0.0,
        // σ=0 ⇒ ε=∞, и дефолтный DP-бюджет молча пропускал бы
        // индивидуальные reveal-релизы. Для замера агрегации бюджет
        // снят явно: baseline не оценивает DP.
        dp_budget: f32::INFINITY,
        ..SimConfig::default()
    };
    let (reports, nodes) = simulate(SWARM_NODES, SWARM_ERAS, cfg, SWARM_SEED);
    let n_byz = ((SWARM_NODES as f32 * SWARM_BYZANTINE_PCT) as usize)
        .min(nodes.len().saturating_sub(1));
    let eval = honesty_batch(EVAL_SIZE, EVAL_SEED);
    let start = ToyModel {
        base: ToyBase::from_seed(WORLD_SEED),
        adapter: LoRAAdapter::lora_init(42),
    };
    let final_model = ToyModel {
        base: nodes[n_byz].base.clone(),
        adapter: nodes[n_byz].adapter.clone(),
    };
    let checkpoints = reports.iter().filter(|r| r.checkpoint_id.is_some()).count() as u32;
    let mean_contributors = reports.iter().map(|r| r.contributors).sum::<usize>() as f32
        / reports.len() as f32;
    SwarmEval {
        nodes: SWARM_NODES,
        eras: SWARM_ERAS,
        byzantine_pct: SWARM_BYZANTINE_PCT,
        train_steps: SWARM_TRAIN_STEPS,
        checkpoints,
        start_accuracy: accuracy(&start, &eval),
        final_accuracy: accuracy(&final_model, &eval),
        mean_contributors,
        dropped_total: reports.iter().map(|r| r.dropped.len()).sum(),
    }
}

/// JSON-представление baseline (стабильный порядок полей, без зависимостей).
#[must_use]
pub fn to_json(b: &Baseline) -> String {
    format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{schema}\",\n",
            "  \"model\": \"{model}\",\n",
            "  \"world_seed\": {world_seed},\n",
            "  \"train_seed\": {train_seed},\n",
            "  \"eval_seed\": {eval_seed},\n",
            "  \"toy\": {{\n",
            "    \"train_size\": {train_size},\n",
            "    \"eval_size\": {eval_size},\n",
            "    \"steps\": {steps},\n",
            "    \"base_accuracy\": {base_acc:.6},\n",
            "    \"trained_accuracy\": {trained_acc:.6},\n",
            "    \"delta_l2\": {delta_l2:.6}\n",
            "  }},\n",
            "  \"rag\": {{\n",
            "    \"docs\": {docs},\n",
            "    \"queries\": {queries},\n",
            "    \"hit_at_1\": {hit1:.6},\n",
            "    \"hit_at_3\": {hit3:.6},\n",
            "    \"mrr\": {mrr:.6}\n",
            "  }},\n",
            "  \"swarm\": {{\n",
            "    \"nodes\": {swarm_nodes},\n",
            "    \"eras\": {swarm_eras},\n",
            "    \"byzantine_pct\": {swarm_byz:.6},\n",
            "    \"train_steps\": {swarm_steps},\n",
            "    \"checkpoints\": {swarm_cps},\n",
            "    \"start_accuracy\": {swarm_start:.6},\n",
            "    \"final_accuracy\": {swarm_final:.6},\n",
            "    \"mean_contributors\": {swarm_contrib:.6},\n",
            "    \"dropped_total\": {swarm_dropped}\n",
            "  }},\n",
            "  \"privacy\": \"no network, no telemetry, no personal data; toy/swarm evals use sigma=0\"\n",
            "}}\n"
        ),
        schema = SCHEMA,
        model = MODEL,
        world_seed = WORLD_SEED,
        train_seed = TRAIN_SEED,
        eval_seed = EVAL_SEED,
        train_size = b.toy.train_size,
        eval_size = b.toy.eval_size,
        steps = b.toy.steps,
        base_acc = b.toy.base_accuracy,
        trained_acc = b.toy.trained_accuracy,
        delta_l2 = b.toy.delta_l2,
        docs = b.rag.docs,
        queries = b.rag.queries,
        hit1 = b.rag.hit_at_1,
        hit3 = b.rag.hit_at_3,
        mrr = b.rag.mrr,
        swarm_nodes = b.swarm.nodes,
        swarm_eras = b.swarm.eras,
        swarm_byz = b.swarm.byzantine_pct,
        swarm_steps = b.swarm.train_steps,
        swarm_cps = b.swarm.checkpoints,
        swarm_start = b.swarm.start_accuracy,
        swarm_final = b.swarm.final_accuracy,
        swarm_contrib = b.swarm.mean_contributors,
        swarm_dropped = b.swarm.dropped_total,
    )
}

/// Человекочитаемая сводка (без JSON).
#[must_use]
pub fn to_text(b: &Baseline) -> String {
    format!(
        "DI-NET eval baseline v0 ({MODEL})\n\
         toy: base {:.3} → trained {:.3} (Δ {:+.3}), delta L2 {:.3}, \
         train {} / eval {} / steps {}\n\
         rag: hit@1 {:.3}, hit@3 {:.3}, MRR {:.3} ({} документов, {} вопросов)\n\
         swarm: {} узлов / {} эры ({:.0}% Byzantine, {} шагов, σ=0): start {:.3} → final {:.3}, \
         checkpoints {}, средний вклад {:.1}, отброшено {}\n\
         сеть: не используется; персональных данных нет; toy/swarm eval σ=0",
        b.toy.base_accuracy,
        b.toy.trained_accuracy,
        b.toy.trained_accuracy - b.toy.base_accuracy,
        b.toy.delta_l2,
        b.toy.train_size,
        b.toy.eval_size,
        b.toy.steps,
        b.rag.hit_at_1,
        b.rag.hit_at_3,
        b.rag.mrr,
        b.rag.docs,
        b.rag.queries,
        b.swarm.nodes,
        b.swarm.eras,
        b.swarm.byzantine_pct * 100.0,
        b.swarm.train_steps,
        b.swarm.start_accuracy,
        b.swarm.final_accuracy,
        b.swarm.checkpoints,
        b.swarm.mean_contributors,
        b.swarm.dropped_total,
    )
}

fn apply_delta(adapter: &LoRAAdapter, delta: &[f32]) -> LoRAAdapter {
    let mut v = adapter.as_vec();
    assert_eq!(v.len(), delta.len(), "eval: размер дельты не совпал");
    for (p, d) in v.iter_mut().zip(delta) {
        *p += d;
    }
    LoRAAdapter::from_vec(&v)
}

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "dinet-eval-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("eval: создать временный каталог");
    dir
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toy_eval_is_deterministic_and_learns() {
        let a = run_toy_eval();
        let b = run_toy_eval();
        assert_eq!(a, b, "toy eval недетерминирован");
        assert_eq!(a.steps, LOCAL_STEPS);
        assert_eq!(a.train_size, TRAIN_SIZE);
        assert_eq!(a.eval_size, EVAL_SIZE);
        assert!(
            a.trained_accuracy > a.base_accuracy + 0.3,
            "локальное обучение не дало прироста: base {:.3} → trained {:.3}",
            a.base_accuracy,
            a.trained_accuracy
        );
        assert!(a.delta_l2 > 0.0, "дельта обучения нулевая");
    }

    #[test]
    fn rag_eval_is_deterministic_and_finds_docs() {
        let a = run_rag_eval();
        let b = run_rag_eval();
        assert_eq!(a, b, "rag eval недетерминирован");
        assert_eq!(a.docs, RAG_DOCS.len());
        assert_eq!(a.queries, RAG_QUERIES.len());
        assert!(a.hit_at_1 >= 0.75, "hit@1 слишком низкий: {:.3}", a.hit_at_1);
        assert!(a.hit_at_3 >= 0.9, "hit@3 слишком низкий: {:.3}", a.hit_at_3);
        assert!(a.mrr >= 0.8, "MRR слишком низкий: {:.3}", a.mrr);
    }

    #[test]
    fn swarm_eval_is_deterministic_and_improves() {
        let a = run_swarm_eval();
        let b = run_swarm_eval();
        assert_eq!(a, b, "swarm eval недетерминирован");
        assert_eq!(a.nodes, SWARM_NODES);
        assert_eq!(a.eras, SWARM_ERAS);
        assert!(a.checkpoints >= 1, "сетевые эры не дали чек-пойнтов");
        assert!(
            a.final_accuracy > a.start_accuracy + 0.3,
            "сетевые эры не дали прироста: start {:.3} → final {:.3}",
            a.start_accuracy,
            a.final_accuracy
        );
        assert!(a.mean_contributors > 0.0);
    }

    #[test]
    fn json_has_schema_and_metrics() {
        let b = run();
        let j = to_json(&b);
        assert!(j.starts_with('{') && j.ends_with("}\n"), "JSON-форма: {j}");
        assert!(j.contains(SCHEMA));
        assert!(j.contains("\"trained_accuracy\""));
        assert!(j.contains("\"hit_at_1\""));
        assert!(j.contains("\"swarm\""));
        assert!(j.contains("\"final_accuracy\""));
        assert!(j.contains("\"privacy\""));
    }
}
