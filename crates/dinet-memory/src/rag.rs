//! RAG-поиск по локальной памяти (v0: hash-embedding на SHA-256).
//!
//! Эмбеддинг v0 — «bag of hashed tokens»: токен → индекс через SHA-256,
//! L2-норма. Сходство — скалярное произведение (векторы нормированы).
//! Это игрушка, НО: локальная, бесплатная, детерминированная, без зависимостей.
//! Точка прикрепления v1: `embed()` заменяется на выход llama.cpp
//! (то же пространство, поиска по dot-product) — поиск/хранилище не меняются.

use super::kv::KvStore;
use dinet_crypto::sha256;

/// Размерность hash-эмбеддинга v0.
pub const EMBED_DIM: usize = 256;

/// Целевой размер фрагмента при импорте документа (символы UTF-8).
/// Три фрагмента RAG-контекста остаются в пределах ~2.7k символов — это
/// помещается в контекст лёгкой модели и не размывает hash-эмбеддинг.
pub const DOC_CHUNK_CHARS: usize = 900;

const P_DOC: &str = "rag:doc:";
const P_NEXT: &str = "rag:next";

/// Токенизация: lowercase, разбивать по не-буквенно-цифровым, буквы/цифры Юникод.
pub fn tokens(text: &str) -> Vec<String> {
    let mut t = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_alphanumeric() {
            t.extend(c.to_lowercase());
        } else {
            t.push(' ');
        }
    }
    t.split(' ')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Нарезать локальный документ на фрагменты ≤ `max_chars` символов.
///
/// Границы выбираются по абзацу, затем по строке, затем по пробелу —
/// посреди слова не режем, если окно позволяет. Возвращает непустые
/// фрагменты в исходном порядке; при склейке через пробел текст
/// сохраняется (кроме пробелов/переводов строк на стыках).
#[must_use]
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let max = max_chars.max(1);
    let mut rest = text.trim();
    let mut chunks = Vec::new();
    while !rest.is_empty() {
        // байтовый конец окна ровно из `max` символов (или весь остаток)
        let end = rest.char_indices().nth(max).map_or(rest.len(), |(i, _)| i);
        if end == rest.len() {
            chunks.push(rest.trim().to_string());
            break;
        }
        let window = &rest[..end];
        // не отрезаем меньше трети окна: лучше жёсткий рез по max
        let split = window
            .rfind("\n\n")
            .map(|i| i + 2)
            .or_else(|| window.rfind('\n').map(|i| i + 1))
            .or_else(|| window.rfind(char::is_whitespace).map(|i| i + 1))
            .filter(|&i| i >= end / 3)
            .unwrap_or(end);
        let part = rest[..split].trim();
        if !part.is_empty() {
            chunks.push(part.to_string());
        }
        rest = rest[split..].trim_start();
    }
    chunks
}

/// Hash-эмбеддинг текста (bag-of-tokens + 5-граммные префиксы, L2-норма).
///
/// Точный токен весит 1.0; префикс первых 5 букв (если длина ≥ 5) — 0.5.
/// Префиксы дают сходство словоформ («фотография» ~ «фотографию») — до
/// замены `embed()` на llama.cpp-эмбеддинги в v1.
#[must_use]
pub fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; EMBED_DIM];
    fn add(v: &mut [f32], t: &str, w: f32) {
        let h = sha256(t.as_bytes());
        let idx = (u32::from_le_bytes([h[0], h[1], h[2], h[3]]) as usize) % EMBED_DIM;
        v[idx] += w; // TF: каждый повтор добавляет
    }
    for tok in tokens(text) {
        add(&mut v, &tok, 1.0);
        // префикс первых 5 букв (Юникодные чары) — сходство словоформ
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 5 {
            let prefix: String = chars[..5].iter().collect();
            add(&mut v, &prefix, 0.5);
        }
    }
    let n = (v.iter().map(|x| x * x).sum::<f32>()).sqrt().max(1e-9);
    for x in &mut v {
        *x /= n;
    }
    v
}

/// Скалярное произведение (на нормированных векторах = cosine similarity).
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Документ памяти.
#[derive(Debug, Clone, PartialEq)]
pub struct Doc {
    pub id: u64,
    pub ts: u64,
    pub text: String,
}

fn doc_key(id: u64) -> String {
    format!("{P_DOC}{id:020}")
}

fn read_doc(store: &KvStore, key: &str) -> Option<Doc> {
    let raw = store.get(key)?;
    if raw.len() < 8 {
        return None;
    }
    let mut ts_b = [0u8; 8];
    ts_b.copy_from_slice(&raw[..8]);
    let id_str = key.trim_start_matches(P_DOC);
    Some(Doc {
        id: id_str.parse().ok()?,
        ts: u64::from_be_bytes(ts_b),
        text: String::from_utf8_lossy(&raw[8..]).into_owned(),
    })
}

fn write_doc_enc(doc: &Doc) -> Vec<u8> {
    let mut enc = Vec::with_capacity(8 + doc.text.len());
    enc.extend_from_slice(&doc.ts.to_be_bytes());
    enc.extend_from_slice(doc.text.as_bytes());
    enc
}

// ---------------------------------------------------------------------------
// Свободные функции над переданным хранилищем: несколько подсистем (чат,
// память) живут в ОДНОМ файле, каждая в своём префиксе ключей.
// ---------------------------------------------------------------------------

/// Записать документ в память (им_FOLLOW свободной функции Retriever::add).
pub fn store_doc(store: &mut KvStore, text: &str, ts: u64) -> std::io::Result<u64> {
    let id = next_id(store)?;
    store.put(&doc_key(id), &write_doc_enc(&Doc { id, ts, text: text.to_string() }))?;
    Ok(id)
}

/// Убрать документ.
pub fn remove_doc(store: &mut KvStore, id: u64) -> std::io::Result<bool> {
    store.delete(&doc_key(id))
}

/// Сколько документов в памяти.
pub fn doc_count(store: &KvStore) -> usize {
    store.scan(P_DOC).len()
}

/// Есть ли в памяти фрагмент, содержащий `needle` (демо-наборы: повторная
/// загрузка не должна дублировать документы). Линейный скан по памяти —
/// вызывается только по явной команде пользователя, не на каждом ходе.
#[must_use]
pub fn contains_text(store: &KvStore, needle: &str) -> bool {
    store
        .scan(P_DOC)
        .into_iter()
        .filter_map(|key| read_doc(store, &key))
        .any(|doc| doc.text.contains(needle))
}

/// Поиск top-k по cosine над переданным хранилищем.
pub fn search_store(store: &KvStore, query: &str, k: usize) -> Vec<(Doc, f32)> {
    if k == 0 {
        return Vec::new();
    }
    let q = embed(query);
    let mut scored: Vec<(Doc, f32)> = Vec::new();
    for key in store.scan(P_DOC) {
        if let Some(doc) = read_doc(store, &key) {
            let s = dot(&q, &embed(&doc.text));
            scored.push((doc, s));
        }
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(k);
    scored
}

fn next_id(store: &mut KvStore) -> std::io::Result<u64> {
    let next: u64 = store
        .get(P_NEXT)
        .and_then(|b| <[u8; 8]>::try_from(b[..8].to_vec()).ok())
        .map(u64::from_le_bytes)
        .unwrap_or(1);
    store.put(P_NEXT, &next.wrapping_add(1).to_le_bytes())?;
    Ok(next)
}

/// Открытый ретривер над KV-логом (удобная обёртка одиночной памяти).
/// Для файла с несколькими подсистемами (чат + память) — free-функции выше.
#[derive(Debug)]
pub struct Retriever {
    store: KvStore,
}

impl Retriever {
    pub fn open(path: &std::path::Path) -> std::io::Result<Retriever> {
        Ok(Retriever { store: KvStore::open(path)? })
    }

    pub fn count(&self) -> usize {
        self.store.scan(P_DOC).len()
    }

    /// Добавить документ; возвращает id.
    pub fn add(&mut self, text: &str, ts: u64) -> std::io::Result<u64> {
        store_doc(&mut self.store, text, ts)
    }

    /// Убрать документ из памяти.
    pub fn remove(&mut self, id: u64) -> std::io::Result<bool> {
        remove_doc(&mut self.store, id)
    }

    /// Поиск top-k по cosine: `(doc, score)`, убывание score.
    pub fn search(&self, query: &str, k: usize) -> Vec<(Doc, f32)> {
        search_store(&self.store, query, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::KvStore;
    use std::fs;
    use std::path::PathBuf;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir()
            .join(format!("dinet-rag-{}-{}", tag, std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn open_rag(tag: &str) -> Retriever {
        let dir = tmpdir(tag);
        Retriever::open(&dir.join("mem.dlog")).unwrap()
    }

    #[test]
    fn embed_is_normalized_and_deterministic() {
        let a = embed("борщ со сметаной");
        let b = embed("борщ со сметаной");
        assert_eq!(a, b, "детерминизм");
        let n = (a.iter().map(|x| x * x).sum::<f32>()).sqrt();
        assert!((n - 1.0).abs() < 1e-4, "L2-норма ≈ 1: {n}");
        let empty = embed(" ");
        assert!(empty.iter().all(|x| *x == 0.0), "пустой текст → нулевой вектор");
        assert_eq!(dot(&empty, &a), 0.0);
    }

    #[test]
    fn chunk_text_respects_limit_and_keeps_words() {
        let text = "Первый абзац про спиновые волны и магноны.\n\n\
                    Второй абзац: кодовая фраза проекта — янтарный кит.\n\n"
            .repeat(12);
        let chunks = chunk_text(&text, 140);
        assert!(chunks.len() > 1, "длинный документ должен делиться");
        assert!(
            chunks.iter().all(|c| c.chars().count() <= 140),
            "фрагмент больше лимита: {:?}",
            chunks.iter().map(|c| c.chars().count()).collect::<Vec<_>>()
        );
        let joined = chunks.join(" ");
        let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(norm(&joined), norm(&text), "текст не потерялся при нарезке");
        assert!(
            chunks.iter().any(|c| c.contains("янтарный кит")),
            "ключевая фраза осталась в одном фрагменте"
        );
    }

    #[test]
    fn chunk_text_unicode_and_edges() {
        assert!(chunk_text("   \n\t ", 100).is_empty());
        assert_eq!(chunk_text("  заметка  ", 100), vec!["заметка".to_string()]);
        // без пробелов режем ровно по лимиту, не рвя UTF-8
        let solid = "ж".repeat(205);
        let chunks = chunk_text(&solid, 50);
        assert_eq!(chunks.len(), 5);
        assert!(chunks.iter().all(|c| c.chars().count() <= 50));
        assert_eq!(chunks.concat(), solid);
        // граница абзаца предпочтительнее жёсткого реза
        let two = format!("{}\n\n{}", "а".repeat(80), "б".repeat(80));
        let chunks = chunk_text(&two, 100);
        assert_eq!(chunks, vec!["а".repeat(80), "б".repeat(80)]);
    }

    #[test]
    fn contains_text_finds_and_forgets() {
        let dir = tmpdir("contains");
        let path = dir.join("mem.dlog");
        let mut store = KvStore::open(&path).unwrap();
        let id = store_doc(&mut store, "кодовая фраза проекта — янтарный кит", 1).unwrap();
        assert!(contains_text(&store, "янтарный кит"));
        assert!(!contains_text(&store, "сапфировая сова"));
        assert!(remove_doc(&mut store, id).unwrap());
        assert!(!contains_text(&store, "янтарный кит"), "удалённый документ не находится");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn topk_relevance_over_distractors() {
        let mut r = open_rag("topk");
        r.add("пользователь любит борщ со сметаной", 1).unwrap();
        for _ in 0..8 {
            r.add("сеть DI-NET работает децентрализованно без владельцев", 2).unwrap();
        }
        r.add("сегодня в Саратове тёплая погода", 3).unwrap();

        let top = r.search("как приготовить борщ со сметаной", 1);
        assert_eq!(top.len(), 1);
        assert!(top[0].0.text.contains("борщ"), "top1 — про борщ: {}", top[0].0.text);

        let top = r.search("какая погода", 2);
        assert!(top[0].0.text.contains("погода"), "top1 погода: {}", top[0].0.text);
        // док про DI-NET не в тройке
        assert!(!top.iter().any(|(d, _)| d.text.contains("децентрализованно")));

        let top = r.search("децентрализованная сеть", 2);
        assert!(top[0].0.text.contains("децентрализованно"), "top1: {}", top[0].0.text);
    }

    #[test]
    fn add_remove_persist_reopen() {
        let dir = tmpdir("persist");
        let path = dir.join("mem.dlog");
        let mut r = Retriever::open(&path).unwrap();
        let id1 = r.add("факт один: хобби — фотография", 10).unwrap();
        r.add("факт два: город — Саратов", 11).unwrap();
        assert_eq!(r.count(), 2);
        assert!(r.remove(id1).unwrap());
        assert_eq!(r.count(), 1);
        drop(r);
        let r = Retriever::open(&path).unwrap();
        assert_eq!(r.count(), 1, "удаление пережило reopen");
        let ids = r.search("фотография", 5);
        assert!(ids.iter().all(|(d, _)| d.id != id1));
        let top = r.search("какой город", 1);
        assert!(top[0].0.text.contains("Саратов"), "{}", top[0].0.text);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ids_are_monotonic_across_reopen() {
        let dir = tmpdir("ids");
        let path = dir.join("mem.dlog");
        let mut r = Retriever::open(&path).unwrap();
        let a = r.add("x", 1).unwrap();
        let b = r.add("y", 1).unwrap();
        drop(r);
        let mut r = Retriever::open(&path).unwrap();
        let c = r.add("z", 1).unwrap();
        assert!(b > a && c > b, "id растут даже после перезапуска: {a},{b},{c}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_k_zero_and_empty_query() {
        let mut r = open_rag("edge");
        r.add("что-то есть", 1).unwrap();
        assert!(r.search("любой запрос", 0).is_empty());
        let top = r.search("", 3);
        // пустой запрос → нулевой вектор → все score 0, но ответы валидны
        assert!(top.len() <= 1);
        assert!(top.iter().all(|(_, s)| s.abs() < 1e-9));
    }

    #[test]
    fn embed_matches_word_forms_via_prefix() {
        // «фотография» и «фотографию» — разные токены, но общий 5-граммный
        // префикс «фотог» даёт ненулевое сходство (до llama.cpp-эмбеддингов v1)
        let s = dot(&embed("фотография"), &embed("любишь фотографию"));
        assert!(s > 0.05, "сходство словоформ: {s}");
        // полный непересекающийся контент — ноль
        assert!(dot(&embed("погода"), &embed("борщ")).abs() < 1e-6);
    }

    #[test]
    fn free_functions_share_one_file() {
        // несколько подсистем в одном файле: RAG + своя н_strcmp пространства
        let dir = tmpdir("shared");
        let path = dir.join("multi.dlog");
        let mut store = KvStore::open(&path).unwrap();
        let id = store_doc(&mut store, "факт для rag", 5).unwrap();
        store.put("chat:turn:1", "не rag данные".as_bytes()).unwrap();
        assert_eq!(doc_count(&store), 1);
        let top = search_store(&store, "факт", 3);
        assert!(top.iter().any(|(d, _)| d.id == id));
        // добавление чужой подсистемы не сломало rag next-счётчик
        assert!(remove_doc(&mut store, id).unwrap());
        store_doc(&mut store, "новый факт", 6).unwrap();
        assert_eq!(doc_count(&store), 1);
        // reopen: всё живо
        let store = KvStore::open(&path).unwrap();
        assert_eq!(doc_count(&store), 1);
        assert_eq!(store.get("chat:turn:1"), Some("не rag данные".as_bytes().to_vec()));
        let _ = fs::remove_dir_all(&dir);
    }
}
