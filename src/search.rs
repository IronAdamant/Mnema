//! Hybrid Retrieval Engine for `mnema`:
//! - [`Bm25Index`]: field-weighted BM25F (`title/room: 2.0`, `tags: 1.5`, `content: 1.0`),
//!   CJK bigrams, identifier splitting, exact phrase bonus, and true BM25 rank scoring.
//! - [`SearchEngine`]: unified `Vector` / `Bm25` / `Hybrid` (`k=60`) / `Fusion`
//!   (`1.7/(60+rank_vec) + 1.0/(60+rank_hyb)`) engine with:
//!   * Multi-source recall (`memory`, `docs`, `all_tools`, or specific Mem-Harness tools).
//!   * Honest bitemporal filtering (`--at T` Option C and `--valid-at V`).
//!   * Gated Fuzzy Rescue (`0.6 / (60 + rank_fuzzy)`, `match_mode = "fuzzy"`).
//!   * 256-entry pre-boost LRU `RecallCache`.
//!   * Post-cache scale-normalized salience/recency boosts (Patch 6 fix).
//!   * Saturating log Graph Rerank, min-max normalized MMR (`--diverse`), raw-cosine
//!     `--strict`, `--pack --budget` packing, and side-effect-free `--explain` / `--enrich`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;

use crate::config::MnemaConfig;
use crate::embedder::{build_embedder, build_embedder_readonly, is_cjk_char, Embedder};
use crate::fuzzy::{
    fuzzy_score_document, is_query_stopword, split_identifier, MinHashLsh, TrigramIndex,
};
use crate::recall_live::{
    detect_available_project_stores, LiveTandemCache, DEFAULT_LIVE_SCAN_BUDGET,
};
use crate::synonyms::{normalize_phrase as normalize_syn_phrase, SynonymConfig, SynonymExpander};
use crate::transformer::truncate_utf8_chars;
use crate::types::{
    now_ms, DocumentRecord, FederatedRef, MemoryRecord, RecallHit, RecallQuery, RecallStrategy,
    StoreSnapshot,
};
use crate::vec_index::{cosine_similarity, l2_normalize, VectorEngine};
use crate::velum::crypto::Sha256;

const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;
const FIELD_WEIGHT_TITLE: f64 = 2.0;
const FIELD_WEIGHT_TAGS: f64 = 1.5;
const FIELD_WEIGHT_CONTENT: f64 = 1.0;
const RRF_K: f64 = 60.0;
const RECALL_CACHE_CAP: usize = 256;

// ============================================================================
// Bm25Index: Field-Weighted BM25 with CJK Bigrams & Exact Phrase Bonus
// ============================================================================

#[derive(Debug, Clone)]
struct Bm25Doc {
    weighted_tf: HashMap<String, f64>,
    weighted_len: f64,
    lower_searchable: String,
}

/// Field-weighted pure-`std` BM25 index (`title/room: 2.0`, `tags: 1.5`, `content: 1.0`).
#[derive(Debug, Clone, Default)]
pub struct Bm25Index {
    docs: HashMap<String, Bm25Doc>,
    postings: HashMap<String, HashSet<String>>,
    total_weighted_len: f64,
}

impl Bm25Index {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    pub fn clear(&mut self) {
        self.docs.clear();
        self.postings.clear();
        self.total_weighted_len = 0.0;
    }

    /// Upsert a document with weighted `title_room` (2.0), `tags` (1.5), and `content` (1.0).
    pub fn upsert(&mut self, doc_id: String, title_room: &str, tags: &[String], content: &str) {
        if self.docs.contains_key(&doc_id) {
            self.remove(&doc_id);
        }

        let mut weighted_tf: HashMap<String, f64> = HashMap::new();
        let mut weighted_len = 0.0_f64;

        for tok in tokenize_bm25(title_room) {
            *weighted_tf.entry(tok).or_insert(0.0) += FIELD_WEIGHT_TITLE;
            weighted_len += FIELD_WEIGHT_TITLE;
        }
        for tag in tags {
            for tok in tokenize_bm25(tag) {
                *weighted_tf.entry(tok).or_insert(0.0) += FIELD_WEIGHT_TAGS;
                weighted_len += FIELD_WEIGHT_TAGS;
            }
        }
        for tok in tokenize_bm25(content) {
            *weighted_tf.entry(tok).or_insert(0.0) += FIELD_WEIGHT_CONTENT;
            weighted_len += FIELD_WEIGHT_CONTENT;
        }

        for term in weighted_tf.keys() {
            self.postings
                .entry(term.clone())
                .or_default()
                .insert(doc_id.clone());
        }

        let lower_searchable = normalize_phrase(&format!("{title_room} {content}"));
        self.total_weighted_len += weighted_len;
        self.docs.insert(
            doc_id,
            Bm25Doc {
                weighted_tf,
                weighted_len,
                lower_searchable,
            },
        );
    }

    pub fn remove(&mut self, doc_id: &str) -> bool {
        let Some(doc) = self.docs.remove(doc_id) else {
            return false;
        };
        self.total_weighted_len = (self.total_weighted_len - doc.weighted_len).max(0.0);
        for term in doc.weighted_tf.keys() {
            if let Some(set) = self.postings.get_mut(term) {
                set.remove(doc_id);
                if set.is_empty() {
                    self.postings.remove(term);
                }
            }
        }
        true
    }

    /// Search for top-`k` documents using true BM25 + exact phrase bonus.
    pub fn search(&self, query: &str, k: usize) -> Vec<(String, f64)> {
        if k == 0 || self.docs.is_empty() {
            return Vec::new();
        }
        let q_terms = tokenize_bm25(query);
        if q_terms.is_empty() {
            return Vec::new();
        }

        let n_docs = self.docs.len() as f64;
        let avg_dl = (self.total_weighted_len / n_docs).max(1.0);
        let norm_phrase = normalize_phrase(query);
        let check_phrase = q_terms.len() >= 2 && norm_phrase.len() >= 4;

        // Deduplicate query terms; drop common stopwords whenever meaningful terms exist
        // so unrelated queries do not score high solely on "the", "is", "on", etc.
        let non_stop: Vec<&str> = q_terms
            .iter()
            .map(String::as_str)
            .filter(|t| !crate::fuzzy::is_query_stopword(t))
            .collect();
        let active_terms: Vec<&str> = if non_stop.is_empty() {
            q_terms.iter().map(String::as_str).collect()
        } else {
            non_stop
        };
        let mut unique_terms: Vec<String> = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        for t in active_terms {
            if seen.insert(t) {
                unique_terms.push(t.to_string());
            }
        }

        let mut scores: HashMap<&str, f64> = HashMap::new();
        for term in &unique_terms {
            let Some(posting) = self.postings.get(term) else {
                continue;
            };
            let df = posting.len() as f64;
            let idf = (((n_docs - df + 0.5) / (df + 0.5)) + 1.0).ln();
            for doc_id in posting {
                let Some(doc) = self.docs.get(doc_id) else {
                    continue;
                };
                let tf = doc.weighted_tf.get(term).copied().unwrap_or(0.0);
                if tf <= 0.0 {
                    continue;
                }
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (doc.weighted_len / avg_dl));
                let term_score = idf * ((tf * (BM25_K1 + 1.0)) / denom);
                *scores.entry(doc_id.as_str()).or_insert(0.0) += term_score;
            }
        }

        let mut ranked: Vec<(String, f64)> = scores
            .into_iter()
            .map(|(doc_id, mut score)| {
                if check_phrase {
                    if let Some(doc) = self.docs.get(doc_id) {
                        if doc.lower_searchable.contains(&norm_phrase) {
                            score *= 1.25;
                        }
                    }
                }
                (doc_id.to_string(), score)
            })
            .collect();

        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(k);
        ranked
    }
}

/// Tokenize text for BM25: identifier-split Latin/Unicode words + CJK character bigrams.
pub fn tokenize_bm25(text: &str) -> Vec<String> {
    let mut out = Vec::new();

    // Non-CJK identifier-split tokens.
    let mut non_cjk_buf = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    for ch in text.chars() {
        if is_cjk_char(ch) {
            if !non_cjk_buf.is_empty() {
                emit_latin_tokens(&non_cjk_buf, &mut out);
                non_cjk_buf.clear();
            }
            cjk_run.push(ch);
        } else {
            if !cjk_run.is_empty() {
                emit_cjk_bigrams(&cjk_run, &mut out);
                cjk_run.clear();
            }
            non_cjk_buf.push(ch);
        }
    }
    if !non_cjk_buf.is_empty() {
        emit_latin_tokens(&non_cjk_buf, &mut out);
    }
    if !cjk_run.is_empty() {
        emit_cjk_bigrams(&cjk_run, &mut out);
    }

    out
}

fn emit_latin_tokens(segment: &str, out: &mut Vec<String>) {
    // Emit both identifier-split subtokens and whole raw alphanumeric words (when different)
    // so both `CamelCase` and `camel` match cleanly.
    for raw in segment.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        if raw.is_empty() {
            continue;
        }
        let subs = split_identifier(raw);
        let joined: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if subs.len() > 1 && !joined.is_empty() {
            out.push(joined);
        }
        for s in subs {
            out.push(s);
        }
    }
}

fn emit_cjk_bigrams(run: &[char], out: &mut Vec<String>) {
    if run.len() == 1 {
        out.push(run[0].to_string());
        return;
    }
    for win in run.windows(2) {
        let mut s = String::with_capacity(6);
        s.push(win[0]);
        s.push(win[1]);
        out.push(s);
    }
}

fn normalize_phrase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_ws = false;
        }
    }
    out.trim().to_string()
}

// ============================================================================
// 256-Entry Pre-Boost LRU RecallCache
// ============================================================================

#[derive(Debug, Clone)]
struct PreBoostCandidate {
    ns_key: String,
    id: String,
    content: String,
    base_score: f64,
    raw_vector_sim: f64,
    bm25_score: f64,
    fuzzy_score: f64,
    match_mode: String,
    source_store: String,
    project: Option<String>,
    canonical_ref: Option<String>,
    authoritative_tool: Option<String>,
    room: Option<String>,
    memory_type: Option<String>,
    created_at_ms: i64,
    deprecated: bool,
    salience: f64,
    recency_tau_days: f64,
    is_memory: bool,
}

#[derive(Debug, Clone)]
struct RecallCache {
    capacity: usize,
    entries: HashMap<String, Vec<PreBoostCandidate>>,
    order: VecDeque<String>,
}

impl RecallCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn get(&mut self, key: &str) -> Option<Vec<PreBoostCandidate>> {
        let val = self.entries.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.to_string());
        Some(val)
    }

    fn put(&mut self, key: String, value: Vec<PreBoostCandidate>) {
        if self.entries.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
        } else if self.entries.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

// ============================================================================
// SearchEngine
// ============================================================================

/// Result of a recall query, pairing hits with a single-sentence `why_empty` explanation
/// whenever `hits` is empty.
#[derive(Debug, Clone)]
pub struct RecallOutcome {
    pub hits: Vec<RecallHit>,
    pub why_empty: Option<String>,
}

/// Complete multi-source bitemporal keyword, vector, and gated-fuzzy retrieval engine.
pub struct SearchEngine {
    pub bm25: Bm25Index,
    pub vec_index: VectorEngine,
    pub trigram: TrigramIndex,
    pub lsh: MinHashLsh,
    pub embedder: Arc<dyn Embedder>,
    cache: RecallCache,
    indexed_fingerprint: String,
    synonyms_fingerprint: String,
    synonym_expander: SynonymExpander,
    exact_vecs: HashMap<String, Vec<f32>>,
    live_cache: LiveTandemCache,
}

impl SearchEngine {
    pub fn new(embedder: Arc<dyn Embedder>, hnsw_threshold: usize) -> Self {
        let dims = embedder.dims();
        Self {
            bm25: Bm25Index::new(),
            vec_index: VectorEngine::new(dims, hnsw_threshold),
            trigram: TrigramIndex::new(),
            lsh: MinHashLsh::new(),
            embedder,
            cache: RecallCache::new(RECALL_CACHE_CAP),
            indexed_fingerprint: String::new(),
            synonyms_fingerprint: String::new(),
            synonym_expander: SynonymExpander::from_config(&SynonymConfig::default()),
            exact_vecs: HashMap::new(),
            live_cache: LiveTandemCache::new(),
        }
    }

    pub fn from_config(cfg: &MnemaConfig) -> Self {
        let emb = build_embedder(cfg);
        Self::new(emb, cfg.hnsw_threshold)
    }

    pub fn from_config_readonly(cfg: &MnemaConfig) -> Self {
        let emb = build_embedder_readonly(cfg);
        Self::new(emb, cfg.hnsw_threshold)
    }

    pub fn invalidate_cache(&mut self) {
        self.cache.clear();
    }

    pub fn save_keys_sidecar(&self, path: &Path) -> Result<(), String> {
        self.vec_index.save_keys_sidecar(path)
    }

    /// Verify `vectors.keys` sidecar against the in-memory vector index and heal/rebuild
    /// when missing or tampered. In `readonly` mode, checks integrity without writing disk.
    pub fn verify_or_rebuild_keys_sidecar(
        &mut self,
        home_dir: &Path,
        store: &StoreSnapshot,
        readonly: bool,
    ) -> Result<bool, String> {
        self.ensure_synced(store);
        let keys_path = home_dir.join("vectors.keys");
        if readonly {
            if !keys_path.is_file() {
                return Ok(false);
            }
            return Ok(self.vec_index.verify_keys_sidecar(&keys_path).is_err());
        }
        if !home_dir.is_dir() {
            return Ok(false);
        }
        let mut corpus: Vec<(String, Vec<f32>)> = self
            .exact_vecs
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        corpus.sort_by(|a, b| a.0.cmp(&b.0));
        self.vec_index.verify_or_rebuild(&keys_path, || corpus)
    }

    /// Force a full re-index from `store`.
    pub fn reindex(&mut self, store: &StoreSnapshot) {
        self.reindex_with_live(store, None);
    }

    fn reindex_with_live(
        &mut self,
        store: &StoreSnapshot,
        live_refs: Option<&BTreeMap<String, FederatedRef>>,
    ) {
        self.bm25.clear();
        self.vec_index.clear();
        self.trigram.clear();
        self.lsh.clear();
        self.exact_vecs.clear();
        self.cache.clear();

        let expected_dims = self.embedder.dims();

        for mem in store.memories.values() {
            let ns_key = mem_ns_key(&mem.id);
            let title_room = mem.room.as_deref().unwrap_or("");
            self.bm25
                .upsert(ns_key.clone(), title_room, &mem.tags, &mem.content);
            let fuzzy_text = build_fuzzy_text(title_room, &mem.content, &mem.tags);
            self.trigram.upsert(ns_key.clone(), &fuzzy_text);
            self.lsh.upsert(ns_key.clone(), &fuzzy_text);

            let vec = match &mem.embedding {
                Some(v) if v.len() == expected_dims => l2_normalize(v),
                _ => self
                    .embedder
                    .embed(&mem.content)
                    .map(|v| l2_normalize(&v))
                    .unwrap_or_else(|_| vec![0.0_f32; expected_dims]),
            };
            let _ = self.vec_index.upsert(ns_key.clone(), &vec);
            self.exact_vecs.insert(ns_key, vec);
        }

        for doc in store.documents.values() {
            let ns_key = doc_ns_key(&doc.id);
            let title_room = format!("{} {}", doc.title, doc.room.as_deref().unwrap_or(""));
            self.bm25
                .upsert(ns_key.clone(), &title_room, &doc.tags, &doc.content);
            let fuzzy_text = build_fuzzy_text(&doc.title, &doc.content, &doc.tags);
            self.trigram.upsert(ns_key.clone(), &fuzzy_text);
            self.lsh.upsert(ns_key.clone(), &fuzzy_text);

            let vec = doc_embedding(doc, self.embedder.as_ref(), expected_dims);
            let _ = self.vec_index.upsert(ns_key.clone(), &vec);
            self.exact_vecs.insert(ns_key, vec);
        }

        let mut indexed_canon: HashSet<&str> = HashSet::new();
        if let Some(live) = live_refs {
            for fref in live.values() {
                indexed_canon.insert(fref.canonical_ref.as_str());
                self.index_federated_ref(fref, expected_dims);
            }
        }
        for fref in store.federated_refs.values() {
            if !indexed_canon.contains(fref.canonical_ref.as_str()) {
                self.index_federated_ref(fref, expected_dims);
            }
        }

        self.indexed_fingerprint =
            compute_store_fingerprint_with_live(store, live_refs, self.embedder.identity());
    }

    fn index_federated_ref(&mut self, fref: &FederatedRef, expected_dims: usize) {
        let ns_key = fed_ns_key(&fref.id);
        let title_proj = format!("{} {}", fref.title, fref.project);
        self.bm25
            .upsert(ns_key.clone(), &title_proj, &fref.tags, &fref.content);
        let fuzzy_text = build_fuzzy_text(&fref.title, &fref.content, &fref.tags);
        self.trigram.upsert(ns_key.clone(), &fuzzy_text);
        self.lsh.upsert(ns_key.clone(), &fuzzy_text);

        let vec = match &fref.embedding {
            Some(v) if v.len() == expected_dims => l2_normalize(v),
            _ => self
                .embedder
                .embed(&format!("{} {}", fref.title, fref.content))
                .map(|v| l2_normalize(&v))
                .unwrap_or_else(|_| vec![0.0_f32; expected_dims]),
        };
        let _ = self.vec_index.upsert(ns_key.clone(), &vec);
        self.exact_vecs.insert(ns_key, vec);
    }

    fn ensure_synced(&mut self, store: &StoreSnapshot) {
        self.ensure_synced_with_live(store, None);
    }

    fn ensure_synced_with_live(
        &mut self,
        store: &StoreSnapshot,
        live_refs: Option<&BTreeMap<String, FederatedRef>>,
    ) {
        let fp = compute_store_fingerprint_with_live(store, live_refs, self.embedder.identity());
        if fp != self.indexed_fingerprint {
            self.reindex_with_live(store, live_refs);
        }
    }

    fn ensure_synonyms_synced(&mut self, store: &StoreSnapshot, syn_cfg: &SynonymConfig) {
        let fp = format!("{}:{}", self.indexed_fingerprint, syn_cfg.fingerprint());
        if fp != self.synonyms_fingerprint {
            self.synonym_expander = SynonymExpander::build(syn_cfg, store);
            self.synonyms_fingerprint = fp;
            self.cache.clear();
        }
    }

    /// Execute recall with on-demand read-only live sibling store reading (zero sync step)
    /// and a single-sentence `why_empty` diagnostic whenever no hits are returned.
    pub fn recall_with_live(
        &mut self,
        store: &StoreSnapshot,
        cfg: &MnemaConfig,
        query: &RecallQuery,
        active_dir: Option<&Path>,
        explicit_sources: bool,
    ) -> RecallOutcome {
        let mut effective_query = query.clone();
        let available_stores = detect_available_project_stores(active_dir);

        if !explicit_sources
            && effective_query.room.is_none()
            && effective_query.at_ms.is_none()
            && effective_query.valid_at_ms.is_none()
            && !available_stores.is_empty()
        {
            let mut srcs = vec!["memory".to_string()];
            for s in &available_stores {
                srcs.push(s.clone());
            }
            effective_query.sources = srcs;
        }

        let norm_sources: Vec<String> = if effective_query.sources.is_empty() {
            vec!["memory".to_string()]
        } else {
            effective_query
                .sources
                .iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .collect()
        };
        let want_all_tools = norm_sources.iter().any(|s| s == "all" || s == "all_tools");
        let specific_tools: BTreeSet<String> = norm_sources
            .iter()
            .filter(|s| !matches!(s.as_str(), "memory" | "docs" | "doc" | "all_tools" | "all"))
            .cloned()
            .collect();

        let live_refs = if want_all_tools || !specific_tools.is_empty() {
            let summary = self.live_cache.refresh_for_sources(
                self.embedder.as_ref(),
                &specific_tools,
                want_all_tools,
                active_dir,
                explicit_sources,
                DEFAULT_LIVE_SCAN_BUDGET,
            );
            Some(summary.refs)
        } else {
            None
        };

        self.recall_internal(
            store,
            cfg,
            &effective_query,
            live_refs.as_ref(),
            &available_stores,
        )
    }

    /// Execute hybrid / vector / BM25 / fusion recall with gated fuzzy rescue,
    /// bitemporal filtering, post-cache Patch-6 scale-normalized boosts, graph rerank,
    /// MMR diversity, exact-word strict mode, budget packing, and side-effect-free explain.
    pub fn recall(
        &mut self,
        store: &StoreSnapshot,
        cfg: &MnemaConfig,
        query: &RecallQuery,
    ) -> Vec<RecallHit> {
        self.recall_internal(store, cfg, query, None, &[]).hits
    }

    fn recall_internal(
        &mut self,
        store: &StoreSnapshot,
        cfg: &MnemaConfig,
        query: &RecallQuery,
        live_refs: Option<&BTreeMap<String, FederatedRef>>,
        available_stores: &[String],
    ) -> RecallOutcome {
        if query.limit == 0 {
            return RecallOutcome {
                hits: Vec::new(),
                why_empty: Some("Limit was 0; retry with limit >= 1.".to_string()),
            };
        }
        self.ensure_synced_with_live(store, live_refs);
        self.ensure_synonyms_synced(store, &cfg.synonyms);

        let strategy = query.strategy.unwrap_or(cfg.default_strategy);
        let effective_floor = if query.strict_floor > 0.0 {
            query.strict_floor
        } else {
            cfg.strict_floor
        };
        let candidate_window = (query.limit.saturating_mul(4) + 16).max(64);
        let cache_key = build_pre_boost_cache_key(
            &self.synonyms_fingerprint,
            query,
            strategy,
            effective_floor,
            candidate_window,
        );

        let mut candidates = match self.cache.get(&cache_key) {
            Some(cached) => cached,
            None => {
                let computed = self.compute_pre_boost_candidates(
                    store,
                    live_refs,
                    query,
                    strategy,
                    effective_floor,
                    candidate_window,
                );
                self.cache.put(cache_key, computed.clone());
                computed
            }
        };

        if candidates.is_empty() {
            let why = build_why_empty(
                store,
                live_refs,
                query,
                available_stores,
                self.embedder.as_ref(),
            );
            return RecallOutcome {
                hits: Vec::new(),
                why_empty: Some(why),
            };
        }

        // ---- Post-Cache Scale-Normalized Salience & Recency Boosts (Patch 6 fix!) ----
        let salience_w = query
            .salience_override
            .unwrap_or(cfg.recall_boost.salience)
            .max(0.0);
        let recency_w = query
            .recency_override
            .unwrap_or(cfg.recall_boost.recency)
            .max(0.0);
        let boosts_active = salience_w > 0.0 || recency_w > 0.0;
        let ref_now_ms = query.at_ms.unwrap_or_else(now_ms);

        let max_base = candidates
            .iter()
            .map(|c| c.base_score.max(0.0))
            .fold(0.0_f64, f64::max);
        let max_vec = candidates
            .iter()
            .map(|c| c.raw_vector_sim.max(0.0))
            .fold(0.0_f64, f64::max);
        let max_bm25 = candidates
            .iter()
            .map(|c| c.bm25_score.max(0.0))
            .fold(0.0_f64, f64::max);
        let max_fuzzy = candidates
            .iter()
            .map(|c| c.fuzzy_score.max(0.0))
            .fold(0.0_f64, f64::max);

        // Precompute graph degree map only if requested.
        let graph_degrees = if query.graph_rerank {
            Some(compute_graph_degrees(store))
        } else {
            None
        };

        let mut scored_hits: Vec<(String, RecallHit)> = Vec::with_capacity(candidates.len());
        for cand in candidates.drain(..) {
            // Strict exact-word filtering is already enforced during candidate generation.
            let mut score = if boosts_active {
                let base_ratio = if max_base > 1e-12 {
                    (cand.base_score.max(0.0) / max_base).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let v_ratio = if max_vec > 1e-12 {
                    (cand.raw_vector_sim.max(0.0) / max_vec).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let b_ratio = if max_bm25 > 1e-12 {
                    (cand.bm25_score.max(0.0) / max_bm25).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let f_ratio = if max_fuzzy > 1e-12 {
                    (cand.fuzzy_score.max(0.0) / max_fuzzy).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                // Anchor RRF strategies (`Hybrid`/`Fusion`) on continuous relevance ratios so
                // flat RRF rank spacing cannot let low-relevance high-salience spam overtake
                // relevance-dominant hits when corpus size grows (Patch 6 scale safety).
                let base_norm = match strategy {
                    RecallStrategy::Vector => {
                        if max_vec > 1e-12 {
                            base_ratio.min(v_ratio.max(f_ratio * 0.85))
                        } else {
                            base_ratio
                        }
                    }
                    RecallStrategy::Bm25 => {
                        if max_bm25 > 1e-12 {
                            base_ratio.min(b_ratio.max(f_ratio * 0.85))
                        } else {
                            base_ratio
                        }
                    }
                    RecallStrategy::Hybrid => {
                        let rel = match (max_vec > 1e-12, max_bm25 > 1e-12) {
                            (true, true) => (0.55 * v_ratio + 0.45 * b_ratio).max(f_ratio * 0.85),
                            (true, false) => v_ratio.max(f_ratio * 0.85),
                            (false, true) => b_ratio.max(f_ratio * 0.85),
                            (false, false) => 1.0,
                        };
                        base_ratio * rel
                    }
                    RecallStrategy::Fusion => {
                        let rel = match (max_vec > 1e-12, max_bm25 > 1e-12) {
                            (true, true) => (0.75 * v_ratio + 0.25 * b_ratio).max(f_ratio * 0.85),
                            (true, false) => v_ratio.max(f_ratio * 0.85),
                            (false, true) => b_ratio.max(f_ratio * 0.85),
                            (false, false) => 1.0,
                        };
                        base_ratio * rel
                    }
                };
                let recency = if cand.is_memory && cand.recency_tau_days > 0.0 {
                    let age_days = ((ref_now_ms - cand.created_at_ms).max(0) as f64) / 86_400_000.0;
                    (-age_days / cand.recency_tau_days).exp().clamp(0.0, 1.0)
                } else {
                    0.0
                };
                base_norm * (1.0 + salience_w * cand.salience + recency_w * recency)
            } else {
                // Verbatim default (0.0 / 0.0): relevance score & order are 100% untouched!
                cand.base_score
            };

            let mut graph_mult = 1.0_f64;
            if let Some(ref degs) = graph_degrees {
                if let Some(&(out_deg, in_deg)) = degs.get(&cand.id) {
                    graph_mult =
                        1.0 + (1.0 + out_deg as f64).ln() * 0.1 + (1.0 + in_deg as f64).ln() * 0.1;
                    score *= graph_mult;
                }
            }

            let explanation = if query.explain {
                Some(format!(
                    "strategy={} mode={} base={:.4} raw_vec={:.4} bm25={:.4} fuzzy={:.4} boosts=(sal:{:.2},rec:{:.2}) graph_mult={:.3} final={:.4}",
                    strategy.as_str(),
                    cand.match_mode,
                    cand.base_score,
                    cand.raw_vector_sim,
                    cand.bm25_score,
                    cand.fuzzy_score,
                    salience_w,
                    recency_w,
                    graph_mult,
                    score,
                ))
            } else {
                None
            };

            let enrichment = if query.enrich {
                build_enrichment(store, &cand.id, &cand.source_store)
            } else {
                None
            };

            scored_hits.push((
                cand.ns_key,
                RecallHit {
                    id: cand.id,
                    content: cand.content,
                    score,
                    raw_vector_sim: cand.raw_vector_sim,
                    bm25_score: cand.bm25_score,
                    fuzzy_score: cand.fuzzy_score,
                    match_mode: cand.match_mode,
                    source_store: cand.source_store,
                    project: cand.project,
                    canonical_ref: cand.canonical_ref,
                    authoritative_tool: cand.authoritative_tool,
                    room: cand.room,
                    memory_type: cand.memory_type,
                    created_at_ms: cand.created_at_ms,
                    deprecated: cand.deprecated,
                    explanation,
                    enrichment,
                },
            ));
        }

        // Deterministic descending sort by final score, tie-breaking by ID.
        scored_hits.sort_by(|a, b| {
            b.1.score
                .partial_cmp(&a.1.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.id.cmp(&b.1.id))
        });

        // Optional min-max normalized MMR diversity selection (`--diverse`).
        let mut results: Vec<RecallHit> = if query.diverse && scored_hits.len() > 1 {
            apply_mmr_diverse(&scored_hits, &self.exact_vecs, query.limit)
        } else {
            scored_hits
                .into_iter()
                .take(query.limit)
                .map(|(_, h)| h)
                .collect()
        };

        // Optional character budget packing (`--pack --budget`).
        if let Some(budget) = query.pack_budget {
            results = pack_hits_by_budget(results, budget);
        }

        let why_empty = if results.is_empty() {
            Some(build_why_empty(
                store,
                live_refs,
                query,
                available_stores,
                self.embedder.as_ref(),
            ))
        } else {
            None
        };
        RecallOutcome {
            hits: results,
            why_empty,
        }
    }

    fn compute_pre_boost_candidates(
        &self,
        store: &StoreSnapshot,
        live_refs: Option<&BTreeMap<String, FederatedRef>>,
        query: &RecallQuery,
        strategy: RecallStrategy,
        effective_floor: f64,
        candidate_window: usize,
    ) -> Vec<PreBoostCandidate> {
        let eligible = collect_eligible_items(store, live_refs, query);
        if eligible.is_empty() {
            return Vec::new();
        }
        let eligible_map: HashMap<&str, &EligibleItem<'_>> = eligible
            .iter()
            .map(|item| (item.ns_key.as_str(), item))
            .collect();

        // 1. Vector scores & ranks across eligible items.
        let q_vec = self
            .embedder
            .embed(&query.query)
            .map(|v| l2_normalize(&v))
            .unwrap_or_else(|_| vec![0.0_f32; self.embedder.dims()]);
        let q_has_signal = q_vec.iter().any(|&x| x.abs() > 1e-12);

        let mut vec_scores: HashMap<&str, f64> = HashMap::new();
        if q_has_signal {
            // Pull top candidates from VectorEngine, then ensure any filtered eligible item
            // also gets accurate cosine similarity when corpus is selective.
            let pull_k = self
                .vec_index
                .len()
                .min(candidate_window.saturating_mul(8).max(512));
            for (ns_key, sim) in self.vec_index.search(&q_vec, pull_k) {
                if let Some((&k_ref, _)) = eligible_map.get_key_value(ns_key.as_str()) {
                    // Use exact stored vector when available for exact raw_vector_sim.
                    let exact = self
                        .exact_vecs
                        .get(k_ref)
                        .map_or(f64::from(sim), |v| f64::from(cosine_similarity(&q_vec, v)));
                    vec_scores.insert(k_ref, exact);
                }
            }
            if vec_scores.len() < eligible.len() && eligible.len() <= 2048 {
                for item in &eligible {
                    let k_ref = item.ns_key.as_str();
                    if !vec_scores.contains_key(k_ref) {
                        if let Some(v) = self.exact_vecs.get(k_ref) {
                            let sim = f64::from(cosine_similarity(&q_vec, v));
                            vec_scores.insert(k_ref, sim);
                        }
                    }
                }
            }
        }

        let mut vec_ranked: Vec<(&str, f64)> = vec_scores.iter().map(|(&k, &s)| (k, s)).collect();
        vec_ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        let vec_rank_map: HashMap<&str, usize> = vec_ranked
            .iter()
            .enumerate()
            .map(|(idx, &(k, _))| (k, idx + 1))
            .collect();
        let top_raw_vec_sim = vec_ranked.first().map(|&(_, s)| s).unwrap_or(0.0);

        // 2. BM25 scores & ranks across eligible items.
        let bm25_pull = self.bm25.len().max(candidate_window * 4);
        let mut bm25_ranked: Vec<(&str, f64)> = Vec::new();
        for (ns_key, score) in self.bm25.search(&query.query, bm25_pull) {
            if score > 0.0 {
                if let Some((&k_ref, _)) = eligible_map.get_key_value(ns_key.as_str()) {
                    bm25_ranked.push((k_ref, score));
                }
            }
        }
        let bm25_exact_hits = bm25_ranked.len();
        let bm25_score_map: HashMap<&str, f64> = bm25_ranked.iter().copied().collect();
        let bm25_rank_map: HashMap<&str, usize> = bm25_ranked
            .iter()
            .enumerate()
            .map(|(idx, &(k, _))| (k, idx + 1))
            .collect();

        // 2b. Conceptual synonym & tag/room co-occurrence expansion (strictly disabled under --strict).
        let expansion = if !query.strict && !query.query.trim().is_empty() {
            self.synonym_expander.expand(&query.query)
        } else {
            crate::synonyms::QueryExpansion::default()
        };
        let mut syn_scores: HashMap<&str, f64> = HashMap::new();
        if !expansion.is_empty() {
            for (ns_key, score) in self.bm25.search(&expansion.expanded_query, bm25_pull) {
                if score > 0.0 {
                    if let Some((&k_ref, _)) = eligible_map.get_key_value(ns_key.as_str()) {
                        syn_scores.insert(k_ref, score);
                    }
                }
            }
            // Boost exact matches on expanded multi-word conceptual phrases (e.g. "palpebral fissure").
            if !expansion.phrases.is_empty() {
                for item in &eligible {
                    let norm_item = normalize_syn_phrase(&item.fuzzy_text);
                    let phrase_hits = expansion
                        .phrases
                        .iter()
                        .filter(|p| norm_item.contains(p.as_str()))
                        .count();
                    if phrase_hits > 0 {
                        let k = item.ns_key.as_str();
                        let e = syn_scores.entry(k).or_insert(0.0);
                        *e = (*e + 2.5 * phrase_hits as f64).max(2.5 * phrase_hits as f64);
                    }
                }
            }
        }
        let mut syn_ranked: Vec<(&str, f64)> = syn_scores.iter().map(|(&k, &s)| (k, s)).collect();
        syn_ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        let syn_rank_map: HashMap<&str, usize> = syn_ranked
            .iter()
            .enumerate()
            .map(|(idx, &(k, _))| (k, idx + 1))
            .collect();

        // 2c. Direct char-trigram RRF signal for Hybrid strategy (field-weighted BM25 + char trigrams + vector RRF).
        let mut trigram_rank_map: HashMap<&str, usize> = HashMap::new();
        if !query.strict && matches!(strategy, RecallStrategy::Hybrid | RecallStrategy::Fusion) {
            let mut tri_rank = 0usize;
            for (k, count) in self.trigram.candidates(&query.query, candidate_window * 2) {
                if count >= 2 {
                    if let Some((&k_ref, _)) = eligible_map.get_key_value(k.as_str()) {
                        tri_rank += 1;
                        trigram_rank_map.insert(k_ref, tri_rank);
                    }
                }
            }
        }

        // 3. Hybrid RRF ranking (BM25 + char trigrams + vector + conceptual synonyms).
        let mut hyb_scores: HashMap<&str, f64> = HashMap::new();
        for item in &eligible {
            let k = item.ns_key.as_str();
            let v_rrf = match (vec_rank_map.get(k), vec_scores.get(k)) {
                (Some(&r), Some(&sim)) if sim > 0.0 => 1.0 / (RRF_K + r as f64),
                _ => 0.0,
            };
            let b_rrf = match bm25_rank_map.get(k) {
                Some(&r) => 1.0 / (RRF_K + r as f64),
                None => 0.0,
            };
            let t_rrf = match trigram_rank_map.get(k) {
                Some(&r) => 0.5 / (RRF_K + r as f64),
                None => 0.0,
            };
            let s_rrf = match syn_rank_map.get(k) {
                Some(&r) => 0.85 / (RRF_K + r as f64),
                None => 0.0,
            };
            let sum = v_rrf + b_rrf + t_rrf + s_rrf;
            if sum > 0.0 {
                hyb_scores.insert(k, sum);
            }
        }
        let mut hyb_ranked: Vec<(&str, f64)> = hyb_scores.iter().map(|(&k, &s)| (k, s)).collect();
        hyb_ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        let hyb_rank_map: HashMap<&str, usize> = hyb_ranked
            .iter()
            .enumerate()
            .map(|(idx, &(k, _))| (k, idx + 1))
            .collect();

        // 4. Later / Gated Fuzzy Rescue (disabled when --strict exact-word mode is requested).
        let trigger_fuzzy = if query.strict {
            false
        } else {
            match query.fuzzy {
                Some(true) => true,
                Some(false) => false,
                None => bm25_exact_hits < 3 || top_raw_vec_sim < effective_floor,
            }
        };

        let mut fuzzy_score_map: HashMap<&str, f64> = HashMap::new();
        let mut fuzzy_rank_map: HashMap<&str, usize> = HashMap::new();
        if trigger_fuzzy && !query.query.trim().is_empty() {
            let mut fuzzy_pool: HashSet<&str> = HashSet::new();
            for (k, _) in self.trigram.candidates(&query.query, candidate_window * 2) {
                if let Some((&k_ref, _)) = eligible_map.get_key_value(k.as_str()) {
                    fuzzy_pool.insert(k_ref);
                }
            }
            for (k, _) in self.lsh.query(&query.query, candidate_window) {
                if let Some((&k_ref, _)) = eligible_map.get_key_value(k.as_str()) {
                    fuzzy_pool.insert(k_ref);
                }
            }
            // For small/medium filtered pools, also scan directly so single-token typos
            // with few surviving 3-grams are never dropped.
            if eligible.len() <= 512 {
                for item in &eligible {
                    fuzzy_pool.insert(item.ns_key.as_str());
                }
            }

            let mut fuzzy_ranked: Vec<(&str, f64)> = Vec::new();
            for k in fuzzy_pool {
                if let Some(item) = eligible_map.get(k) {
                    let f_score = fuzzy_score_document(&query.query, &item.fuzzy_text, item.tags);
                    if f_score > 0.0 {
                        fuzzy_ranked.push((k, f_score));
                    }
                }
            }
            fuzzy_ranked.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(b.0))
            });
            for (idx, &(k, sc)) in fuzzy_ranked.iter().enumerate() {
                fuzzy_score_map.insert(k, sc);
                fuzzy_rank_map.insert(k, idx + 1);
            }
        }
        let has_fuzzy_hits = !fuzzy_rank_map.is_empty();

        // 5. Assemble calibrated scores per strategy & fuse gated fuzzy hits with relevance floor.
        let meaningful_terms = extract_meaningful_query_terms(&query.query);
        let is_lexical_embedder = self.embedder.identity().starts_with("lexical-hash");
        let query_nonempty = !query.query.trim().is_empty();

        let mut out: Vec<PreBoostCandidate> = Vec::new();
        for item in &eligible {
            let k = item.ns_key.as_str();
            let raw_vec = vec_scores.get(k).copied().unwrap_or(0.0);
            let bm25_s = bm25_score_map.get(k).copied().unwrap_or(0.0);
            let syn_s = syn_scores.get(k).copied().unwrap_or(0.0);
            let syn_rrf = syn_rank_map
                .get(k)
                .map_or(0.0, |&r| 0.85 / (RRF_K + r as f64));
            let fuzzy_s = fuzzy_score_map.get(k).copied().unwrap_or(0.0);
            let fuzzy_rrf = fuzzy_rank_map
                .get(k)
                .map_or(0.0, |&r| 0.6 / (RRF_K + r as f64));

            if query_nonempty {
                if query.strict {
                    // `--strict`: every meaningful query word must appear verbatim in the item.
                    if !contains_all_exact_terms(&item.fuzzy_text, &meaningful_terms) {
                        continue;
                    }
                } else {
                    let any_term_hit =
                        contains_any_meaningful_term(&item.fuzzy_text, &meaningful_terms);
                    let syn_hit = syn_s > 0.0;
                    let passes_floor = if is_lexical_embedder {
                        any_term_hit || syn_hit || fuzzy_s >= 0.55 || raw_vec >= 0.35
                    } else {
                        any_term_hit || syn_hit || fuzzy_s >= 0.55 || raw_vec >= 0.25
                    };
                    if !passes_floor {
                        continue;
                    }
                }
            }

            let (base_score, primary_mode, had_primary_hit) = match strategy {
                RecallStrategy::Vector => {
                    if has_fuzzy_hits {
                        // Fuse in RRF-calibrated space when fuzzy rescue triggers so strong
                        // primary hits (>= effective_floor) are never overridden while
                        // fuzzy/synonym rescues cleanly beat low-cosine noise.
                        let vec_part = match vec_rank_map.get(k) {
                            Some(&r) if raw_vec > 0.0 => {
                                let scaled = raw_vec.clamp(0.0, 1.0) * (1.7 / (RRF_K + r as f64));
                                if raw_vec >= effective_floor {
                                    scaled + 0.015
                                } else {
                                    scaled
                                }
                            }
                            _ => 0.0,
                        };
                        (
                            vec_part + fuzzy_rrf + syn_rrf,
                            "vector",
                            raw_vec >= effective_floor,
                        )
                    } else {
                        // Stay strictly in cosine scale for all items so synonym expansion
                        // never demotes an item into lower-magnitude RRF space.
                        let syn_bonus = (syn_rrf * 10.0).min(0.20);
                        (raw_vec.max(0.0) + syn_bonus, "vector", raw_vec > 0.0)
                    }
                }
                RecallStrategy::Bm25 => {
                    let s = if bm25_s > 0.0 {
                        // Scale-normalized fuzzy tie-breaker on BM25 so a 1-edit identifier
                        // rescue isn't drowned by ~0.01 RRF vs unbounded BM25 length variance.
                        bm25_s * (1.0 + 0.75 * fuzzy_s) + fuzzy_rrf + syn_rrf
                    } else if syn_s > 0.0 {
                        syn_s * 0.65 + syn_rrf + fuzzy_rrf
                    } else {
                        fuzzy_rrf
                    };
                    (s, "bm25", bm25_s > 0.0)
                }
                RecallStrategy::Hybrid => {
                    let base = hyb_scores.get(k).copied().unwrap_or(0.0);
                    let had = bm25_s > 0.0 || raw_vec >= effective_floor;
                    (base + fuzzy_rrf, "hybrid", had)
                }
                RecallStrategy::Fusion => {
                    let v_part = match vec_rank_map.get(k) {
                        Some(&r) if raw_vec > 0.0 => 1.7 / (RRF_K + r as f64),
                        _ => 0.0,
                    };
                    let h_part = match hyb_rank_map.get(k) {
                        Some(&r) => 1.0 / (RRF_K + r as f64),
                        None => 0.0,
                    };
                    let had = bm25_s > 0.0 || raw_vec >= effective_floor;
                    (v_part + h_part + fuzzy_rrf, "fusion", had)
                }
            };

            if base_score <= 0.0 && !query.query.trim().is_empty() {
                continue;
            }

            let match_mode = if !had_primary_hit && syn_s > 0.0 && fuzzy_s == 0.0 {
                "synonym".to_string()
            } else if fuzzy_s > 0.0 && !had_primary_hit {
                "fuzzy".to_string()
            } else {
                primary_mode.to_string()
            };

            out.push(PreBoostCandidate {
                ns_key: item.ns_key.clone(),
                id: item.id.to_string(),
                content: item.content.to_string(),
                base_score,
                raw_vector_sim: raw_vec,
                bm25_score: bm25_s,
                fuzzy_score: fuzzy_s,
                match_mode,
                source_store: item.source_store.to_string(),
                project: item.project.clone(),
                canonical_ref: item.canonical_ref.clone(),
                authoritative_tool: item.authoritative_tool.clone(),
                room: item.room.clone(),
                memory_type: item.memory_type.clone(),
                created_at_ms: item.created_at_ms,
                deprecated: item.deprecated,
                salience: item.salience,
                recency_tau_days: item.recency_tau_days,
                is_memory: item.is_memory,
            });
        }

        out.sort_by(|a, b| {
            b.base_score
                .partial_cmp(&a.base_score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });
        out.truncate(candidate_window);
        out
    }
}

// ============================================================================
// Eligibility Filtering, Bitemporal Semantics, Graph Rerank, MMR & Packing
// ============================================================================

struct EligibleItem<'a> {
    ns_key: String,
    id: &'a str,
    content: &'a str,
    fuzzy_text: String,
    tags: &'a [String],
    source_store: &'a str,
    project: Option<String>,
    canonical_ref: Option<String>,
    authoritative_tool: Option<String>,
    room: Option<String>,
    memory_type: Option<String>,
    created_at_ms: i64,
    deprecated: bool,
    salience: f64,
    recency_tau_days: f64,
    is_memory: bool,
}

fn collect_eligible_items<'a>(
    store: &'a StoreSnapshot,
    live_refs: Option<&'a BTreeMap<String, FederatedRef>>,
    query: &RecallQuery,
) -> Vec<EligibleItem<'a>> {
    let sources: Vec<String> = if query.sources.is_empty() {
        vec!["memory".to_string()]
    } else {
        query
            .sources
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .collect()
    };

    let want_all = sources.iter().any(|s| s == "all");
    let want_memory = want_all || sources.iter().any(|s| s == "memory");
    let want_docs = want_all || sources.iter().any(|s| s == "docs" || s == "doc");
    let want_all_tools = want_all || sources.iter().any(|s| s == "all_tools");
    let specific_tools: HashSet<&str> = sources
        .iter()
        .map(String::as_str)
        .filter(|&s| s != "memory" && s != "docs" && s != "doc" && s != "all_tools" && s != "all")
        .collect();

    let exclude_set: HashSet<&str> = query.exclude_ids.iter().map(String::as_str).collect();
    let req_room = query.room.as_deref().map(|r| resolve_room_alias(store, r));
    let req_project = query
        .project
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != "*");

    let mut items = Vec::new();

    if want_memory {
        for mem in store.memories.values() {
            if exclude_set.contains(mem.id.as_str()) {
                continue;
            }
            if !passes_bitemporal(mem, query.at_ms, query.valid_at_ms) {
                continue;
            }
            if let Some(ref target_room) = req_room {
                let mem_room = mem.room.as_deref().map(|r| resolve_room_alias(store, r));
                if mem_room.as_deref() != Some(target_room.as_str()) {
                    continue;
                }
            }
            if !tags_match(&mem.tags, &query.tags) {
                continue;
            }
            if let Some(proj) = req_project {
                if !memory_matches_project(mem, proj) {
                    continue;
                }
            }
            let salience = compute_memory_salience(mem);
            items.push(EligibleItem {
                ns_key: mem_ns_key(&mem.id),
                id: mem.id.as_str(),
                content: mem.content.as_str(),
                fuzzy_text: build_fuzzy_text(
                    mem.room.as_deref().unwrap_or(""),
                    &mem.content,
                    &mem.tags,
                ),
                tags: &mem.tags,
                source_store: "memory",
                project: mem.metadata.get("project").cloned(),
                canonical_ref: mem.external_ref.clone(),
                authoritative_tool: None,
                room: mem.room.clone(),
                memory_type: Some(mem.memory_type.as_str().to_string()),
                created_at_ms: mem.created_at_ms,
                deprecated: mem.deprecated,
                salience,
                recency_tau_days: mem.memory_type.recency_tau_days(),
                is_memory: true,
            });
        }
    }

    if want_docs {
        for doc in store.documents.values() {
            if exclude_set.contains(doc.id.as_str()) {
                continue;
            }
            if let Some(at) = query.at_ms {
                if doc.created_at_ms > at {
                    continue;
                }
            }
            if let Some(ref target_room) = req_room {
                let doc_room = doc.room.as_deref().map(|r| resolve_room_alias(store, r));
                if doc_room.as_deref() != Some(target_room.as_str()) {
                    continue;
                }
            }
            if !tags_match(&doc.tags, &query.tags) {
                continue;
            }
            if let Some(proj) = req_project {
                let ok = doc
                    .room
                    .as_deref()
                    .is_some_and(|r| r.eq_ignore_ascii_case(proj))
                    || doc.path.starts_with(&format!("{proj}/"))
                    || doc.tags.iter().any(|t| t.eq_ignore_ascii_case(proj));
                if !ok {
                    continue;
                }
            }
            items.push(EligibleItem {
                ns_key: doc_ns_key(&doc.id),
                id: doc.id.as_str(),
                content: doc.content.as_str(),
                fuzzy_text: build_fuzzy_text(&doc.title, &doc.content, &doc.tags),
                tags: &doc.tags,
                source_store: "docs",
                project: None,
                canonical_ref: Some(format!("doc:{}", doc.slug)),
                authoritative_tool: Some("mnema_doc_get".to_string()),
                room: doc.room.clone(),
                memory_type: Some(doc.content_type.clone()),
                created_at_ms: doc.created_at_ms,
                deprecated: false,
                salience: 0.5,
                recency_tau_days: 180.0,
                is_memory: false,
            });
        }
    }

    if want_all_tools || !specific_tools.is_empty() {
        let mut seen_canon: HashSet<&str> = HashSet::new();
        let all_frefs = live_refs
            .into_iter()
            .flat_map(|m| m.values())
            .chain(store.federated_refs.values());
        for fref in all_frefs {
            if !seen_canon.insert(fref.canonical_ref.as_str()) {
                continue;
            }
            if exclude_set.contains(fref.id.as_str()) {
                continue;
            }
            let src_lc = fref.source_store.to_ascii_lowercase();
            if !want_all_tools && !specific_tools.contains(src_lc.as_str()) {
                continue;
            }
            if let Some(proj) = req_project {
                if !fref.project.eq_ignore_ascii_case(proj) {
                    continue;
                }
            }
            if !tags_match(&fref.tags, &query.tags) {
                continue;
            }
            items.push(EligibleItem {
                ns_key: fed_ns_key(&fref.id),
                id: fref.id.as_str(),
                content: fref.content.as_str(),
                fuzzy_text: build_fuzzy_text(&fref.title, &fref.content, &fref.tags),
                tags: &fref.tags,
                source_store: fref.source_store.as_str(),
                project: Some(fref.project.clone()),
                canonical_ref: Some(fref.canonical_ref.clone()),
                authoritative_tool: Some(fref.authoritative_tool.clone()),
                room: None,
                memory_type: None,
                created_at_ms: (fref.mtime_ns / 1_000_000) as i64,
                deprecated: false,
                salience: 0.5,
                recency_tau_days: 180.0,
                is_memory: false,
            });
        }
    }

    items
}

/// Honest bitemporal filter:
/// - `--at T` (Option C): includes memories created <= T that were either never deprecated
///   OR deprecated strictly AFTER T.
/// - Without `--at`: excludes currently deprecated memories.
/// - `--valid-at V`: `valid_from_ms <= V` and `valid_until_ms.map_or(true, |u| V <= u)`.
pub fn passes_bitemporal(mem: &MemoryRecord, at_ms: Option<i64>, valid_at_ms: Option<i64>) -> bool {
    match at_ms {
        Some(t) => {
            if mem.created_at_ms > t {
                return false;
            }
            if mem.deprecated {
                let Some(dep_t) = mem.deprecated_at_ms else {
                    return false;
                };
                if dep_t <= t {
                    return false;
                }
            }
        }
        None => {
            if valid_at_ms.is_none() && mem.deprecated {
                return false;
            }
        }
    }

    if let Some(v) = valid_at_ms {
        if mem.valid_from_ms > v {
            return false;
        }
        if let Some(until) = mem.valid_until_ms {
            if v > until {
                return false;
            }
        }
    }

    true
}

fn compute_memory_salience(mem: &MemoryRecord) -> f64 {
    let imp = mem.importance.clamp(0.0, 1.0) * 0.7;
    let pin = if mem.pinned { 0.2 } else { 0.0 };
    let interactions = mem.recall_count.max(mem.access_count) as f64;
    let recall_term = ((1.0 + interactions).ln() / 5.0).min(0.1);
    (imp + pin + recall_term).clamp(0.0, 1.0)
}

fn resolve_room_alias(store: &StoreSnapshot, room: &str) -> String {
    let trimmed = room.trim();
    if let Some(target) = store.room_aliases.get(trimmed) {
        target.to_ascii_lowercase()
    } else {
        trimmed.to_ascii_lowercase()
    }
}

fn tags_match(item_tags: &[String], req_tags: &[String]) -> bool {
    if req_tags.is_empty() {
        return true;
    }
    req_tags
        .iter()
        .all(|req| item_tags.iter().any(|t| t.eq_ignore_ascii_case(req.trim())))
}

fn memory_matches_project(mem: &MemoryRecord, proj: &str) -> bool {
    if let Some(p) = mem.metadata.get("project") {
        if p.eq_ignore_ascii_case(proj) {
            return true;
        }
    }
    if let Some(ref room) = mem.room {
        let r_lc = room.to_ascii_lowercase();
        let p_lc = proj.to_ascii_lowercase();
        if r_lc == p_lc || r_lc.starts_with(&format!("{p_lc}:")) {
            return true;
        }
    }
    let proj_tag = format!("project:{proj}");
    mem.tags
        .iter()
        .any(|t| t.eq_ignore_ascii_case(proj) || t.eq_ignore_ascii_case(&proj_tag))
}

fn compute_graph_degrees(store: &StoreSnapshot) -> HashMap<String, (usize, usize)> {
    let mut degs: HashMap<String, (usize, usize)> = HashMap::new();
    for e in &store.memory_edges {
        degs.entry(e.source_id.clone()).or_insert((0, 0)).0 += 1;
        degs.entry(e.target_id.clone()).or_insert((0, 0)).1 += 1;
    }
    for e in &store.memory_doc_edges {
        degs.entry(e.memory_id.clone()).or_insert((0, 0)).0 += 1;
    }
    for e in &store.memory_graph_edges {
        degs.entry(e.memory_id.clone()).or_insert((0, 0)).0 += 1;
    }
    degs
}

fn apply_mmr_diverse(
    candidates: &[(String, RecallHit)],
    exact_vecs: &HashMap<String, Vec<f32>>,
    limit: usize,
) -> Vec<RecallHit> {
    const LAMBDA: f64 = 0.5;
    let take_n = limit.min(candidates.len());
    if take_n == 0 {
        return Vec::new();
    }

    // Min-max normalize relevance scores to [0.0, 1.0] BEFORE combining with cosine penalty.
    let min_s = candidates
        .iter()
        .map(|(_, h)| h.score)
        .fold(f64::INFINITY, f64::min);
    let max_s = candidates
        .iter()
        .map(|(_, h)| h.score)
        .fold(f64::NEG_INFINITY, f64::max);
    let span = max_s - min_s;

    let norm_rel: Vec<f64> = candidates
        .iter()
        .map(|(_, h)| {
            if span > 1e-12 {
                ((h.score - min_s) / span).clamp(0.0, 1.0)
            } else {
                1.0
            }
        })
        .collect();

    let mut chosen: Vec<usize> = Vec::with_capacity(take_n);
    let mut used = vec![false; candidates.len()];

    // First pick is always highest-ranked item.
    chosen.push(0);
    used[0] = true;

    while chosen.len() < take_n {
        let mut best_idx: Option<usize> = None;
        let mut best_mmr = f64::NEG_INFINITY;

        for i in 0..candidates.len() {
            if used[i] {
                continue;
            }
            let mut max_sim = 0.0_f64;
            if let Some(vi) = exact_vecs.get(&candidates[i].0) {
                for &c_idx in &chosen {
                    if let Some(vc) = exact_vecs.get(&candidates[c_idx].0) {
                        let sim = f64::from(cosine_similarity(vi, vc)).max(0.0);
                        if sim > max_sim {
                            max_sim = sim;
                        }
                    }
                }
            }
            let mmr = LAMBDA * norm_rel[i] - (1.0 - LAMBDA) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = Some(i);
            }
        }

        let Some(next) = best_idx else {
            break;
        };
        used[next] = true;
        chosen.push(next);
    }

    chosen
        .into_iter()
        .map(|i| candidates[i].1.clone())
        .collect()
}

fn pack_hits_by_budget(hits: Vec<RecallHit>, budget: usize) -> Vec<RecallHit> {
    if budget == 0 {
        return Vec::new();
    }
    let mut packed = Vec::new();
    let mut used = 0usize;
    for mut hit in hits {
        let cost = hit.content.len();
        if used.saturating_add(cost) <= budget {
            used += cost;
            packed.push(hit);
        } else if packed.is_empty() {
            hit.content = truncate_utf8_chars(&hit.content, budget).to_string();
            packed.push(hit);
            break;
        }
    }
    packed
}

fn build_enrichment(store: &StoreSnapshot, id: &str, source_store: &str) -> Option<String> {
    if source_store != "memory" {
        return None;
    }
    let mut parts = Vec::new();
    for e in &store.memory_edges {
        if e.source_id == id {
            parts.push(format!("{}->{}", e.edge_type.as_str(), e.target_id));
        } else if e.target_id == id {
            parts.push(format!("{}<-{}", e.edge_type.as_str(), e.source_id));
        }
    }
    for e in &store.memory_doc_edges {
        if e.memory_id == id {
            parts.push(format!("doc({}):{}", e.relation, e.doc_id));
        }
    }
    for e in &store.memory_graph_edges {
        if e.memory_id == id {
            parts.push(format!("atlas({}):{}", e.relation, e.atlas_ref));
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(", "))
    }
}

fn doc_embedding(doc: &DocumentRecord, embedder: &dyn Embedder, dims: usize) -> Vec<f32> {
    let mut sum = vec![0.0_f32; dims];
    let mut count = 0usize;
    for chunk in &doc.chunks {
        if let Some(ref e) = chunk.embedding {
            if e.len() == dims {
                for (dst, &val) in sum.iter_mut().zip(e.iter()) {
                    *dst += val;
                }
                count += 1;
            }
        }
    }
    if count > 0 {
        return l2_normalize(&sum);
    }
    embedder
        .embed(&format!("{} {}", doc.title, doc.content))
        .map(|v| l2_normalize(&v))
        .unwrap_or_else(|_| vec![0.0_f32; dims])
}

fn build_fuzzy_text(title_or_room: &str, content: &str, tags: &[String]) -> String {
    let mut buf = String::with_capacity(title_or_room.len() + content.len() + 32);
    if !title_or_room.is_empty() {
        buf.push_str(title_or_room);
        buf.push(' ');
    }
    buf.push_str(content);
    for t in tags {
        buf.push(' ');
        buf.push_str(t);
    }
    buf
}

fn mem_ns_key(id: &str) -> String {
    format!("mem:{id}")
}

fn doc_ns_key(id: &str) -> String {
    format!("doc:{id}")
}

fn fed_ns_key(id: &str) -> String {
    format!("fed:{id}")
}

fn compute_store_fingerprint_with_live(
    store: &StoreSnapshot,
    live_refs: Option<&BTreeMap<String, FederatedRef>>,
    embedder_id: &str,
) -> String {
    let mut h = Sha256::new();
    h.update(embedder_id.as_bytes());
    h.update(&store.next_seq.to_le_bytes());
    h.update(&(store.memories.len() as u64).to_le_bytes());
    for (id, m) in &store.memories {
        h.update(id.as_bytes());
        h.update(&m.updated_at_ms.to_le_bytes());
        h.update(&[u8::from(m.deprecated)]);
        h.update(m.source_hash.as_bytes());
        h.update(&[u8::from(m.embedding.is_some())]);
    }
    h.update(&(store.documents.len() as u64).to_le_bytes());
    for (id, d) in &store.documents {
        h.update(id.as_bytes());
        h.update(&d.updated_at_ms.to_le_bytes());
    }
    h.update(&(store.federated_refs.len() as u64).to_le_bytes());
    for (id, f) in &store.federated_refs {
        h.update(id.as_bytes());
        h.update(f.sha256.as_bytes());
    }
    if let Some(live) = live_refs {
        h.update(&(live.len() as u64).to_le_bytes());
        for (id, f) in live {
            h.update(id.as_bytes());
            h.update(f.sha256.as_bytes());
        }
    }
    crate::velum::crypto::hex_encode(&h.finalize())
}

fn extract_meaningful_query_terms(query: &str) -> Vec<String> {
    let all: Vec<String> = tokenize_bm25(query);
    let meaningful: Vec<String> = all
        .iter()
        .filter(|t| !is_query_stopword(t.as_str()))
        .cloned()
        .collect();
    if meaningful.is_empty() {
        all
    } else {
        meaningful
    }
}

fn doc_token_set(text: &str) -> HashSet<String> {
    let mut set: HashSet<String> = tokenize_bm25(text).into_iter().collect();
    for tok in split_identifier(text) {
        set.insert(tok);
    }
    set
}

fn contains_any_meaningful_term(doc_text: &str, terms: &[String]) -> bool {
    if terms.is_empty() {
        return true;
    }
    let tokens = doc_token_set(doc_text);
    terms.iter().any(|t| tokens.contains(t))
}

fn contains_all_exact_terms(doc_text: &str, terms: &[String]) -> bool {
    if terms.is_empty() {
        return true;
    }
    let tokens = doc_token_set(doc_text);
    terms.iter().all(|t| tokens.contains(t))
}

/// Build a one-sentence `why_empty` explanation naming which sources were read, how many
/// records each held, how many matched before filters, which filter removed them, and the
/// follow-up call that would return an answer.
fn build_why_empty(
    store: &StoreSnapshot,
    live_refs: Option<&BTreeMap<String, FederatedRef>>,
    query: &RecallQuery,
    available_stores: &[String],
    embedder: &dyn Embedder,
) -> String {
    let sources: Vec<String> = if query.sources.is_empty() {
        vec!["memory".to_string()]
    } else {
        query
            .sources
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .collect()
    };
    let want_all = sources.iter().any(|s| s == "all");
    let want_memory = want_all || sources.iter().any(|s| s == "memory");
    let want_docs = want_all || sources.iter().any(|s| s == "docs" || s == "doc");
    let want_all_tools = want_all || sources.iter().any(|s| s == "all_tools");
    let specific_tools: BTreeSet<&str> = sources
        .iter()
        .map(String::as_str)
        .filter(|&s| s != "memory" && s != "docs" && s != "doc" && s != "all_tools" && s != "all")
        .collect();

    let mut source_counts: BTreeMap<String, usize> = BTreeMap::new();
    if want_memory {
        source_counts.insert("memory".to_string(), store.memories.len());
    }
    if want_docs {
        source_counts.insert("docs".to_string(), store.documents.len());
    }
    let mut seen_canon: HashSet<&str> = HashSet::new();
    let mut active_frefs: Vec<&FederatedRef> = Vec::new();
    if want_all_tools || !specific_tools.is_empty() {
        if want_all_tools {
            for s in available_stores {
                source_counts.entry(s.clone()).or_insert(0);
            }
        }
        for s in &specific_tools {
            source_counts.entry((*s).to_string()).or_insert(0);
        }
        for fref in live_refs
            .into_iter()
            .flat_map(|m| m.values())
            .chain(store.federated_refs.values())
        {
            if !seen_canon.insert(fref.canonical_ref.as_str()) {
                continue;
            }
            let src = fref.source_store.to_ascii_lowercase();
            if want_all_tools || specific_tools.contains(src.as_str()) {
                *source_counts.entry(src).or_insert(0) += 1;
                active_frefs.push(fref);
            }
        }
        if want_all_tools && source_counts.is_empty() {
            source_counts.insert("all_tools".to_string(), 0);
        }
    }

    let total_records: usize = source_counts.values().sum();
    let read_list: String = source_counts
        .iter()
        .map(|(k, v)| format!("{k} ({v})"))
        .collect::<Vec<_>>()
        .join(", ");

    if total_records == 0 {
        let hint = if !want_all_tools && specific_tools.is_empty() && !available_stores.is_empty() {
            format!(
                "retry with sources=[\"all_tools\"] to read project stores ({})",
                available_stores.join(", ")
            )
        } else {
            "store a memory with mnema_remember or check the project directory".to_string()
        };
        return format!("Read {read_list}; 0 matched before filters (0 records found) — {hint}.");
    }

    // Count how many records across the read sources match the query before filters, and
    // which filters removed them.
    let terms = extract_meaningful_query_terms(&query.query);
    let q_nonempty = !query.query.trim().is_empty();
    let req_room = query.room.as_deref().map(|r| resolve_room_alias(store, r));
    let req_project = query
        .project
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != "*");
    let exclude_set: HashSet<&str> = query.exclude_ids.iter().map(String::as_str).collect();
    let is_lexical = embedder.identity().starts_with("lexical-hash");

    let mut matched_before_filters = 0usize;
    let mut rm_deprecated = 0usize;
    let mut rm_bitemporal = 0usize;
    let mut rm_room = 0usize;
    let mut rm_tags = 0usize;
    let mut rm_project = 0usize;
    let mut rm_exclude = 0usize;
    let mut rm_strict = 0usize;

    let matches_query_loose = |text: &str, tags: &[String]| -> bool {
        if !q_nonempty {
            return true;
        }
        if contains_any_meaningful_term(text, &terms) {
            return true;
        }
        let f = fuzzy_score_document(&query.query, text, tags);
        if f >= 0.25 {
            return true;
        }
        if !is_lexical {
            return true;
        }
        false
    };

    if want_memory {
        for mem in store.memories.values() {
            let ftext =
                build_fuzzy_text(mem.room.as_deref().unwrap_or(""), &mem.content, &mem.tags);
            if !matches_query_loose(&ftext, &mem.tags) {
                continue;
            }
            matched_before_filters += 1;
            if exclude_set.contains(mem.id.as_str()) {
                rm_exclude += 1;
            } else if !passes_bitemporal(mem, query.at_ms, query.valid_at_ms) {
                if query.at_ms.is_none() && query.valid_at_ms.is_none() && mem.deprecated {
                    rm_deprecated += 1;
                } else {
                    rm_bitemporal += 1;
                }
            } else if let Some(ref target_room) = req_room {
                let mr = mem.room.as_deref().map(|r| resolve_room_alias(store, r));
                if mr.as_deref() != Some(target_room.as_str()) {
                    rm_room += 1;
                } else if !tags_match(&mem.tags, &query.tags) {
                    rm_tags += 1;
                } else if req_project.is_some_and(|p| !memory_matches_project(mem, p)) {
                    rm_project += 1;
                } else if query.strict && !contains_all_exact_terms(&ftext, &terms) {
                    rm_strict += 1;
                }
            } else if !tags_match(&mem.tags, &query.tags) {
                rm_tags += 1;
            } else if req_project.is_some_and(|p| !memory_matches_project(mem, p)) {
                rm_project += 1;
            } else if query.strict && !contains_all_exact_terms(&ftext, &terms) {
                rm_strict += 1;
            }
        }
    }

    if want_docs {
        for doc in store.documents.values() {
            let ftext = build_fuzzy_text(&doc.title, &doc.content, &doc.tags);
            if !matches_query_loose(&ftext, &doc.tags) {
                continue;
            }
            matched_before_filters += 1;
            if exclude_set.contains(doc.id.as_str()) {
                rm_exclude += 1;
            } else if query.at_ms.is_some_and(|at| doc.created_at_ms > at) {
                rm_bitemporal += 1;
            } else if req_room.as_ref().is_some_and(|r| {
                doc.room
                    .as_deref()
                    .map(|dr| resolve_room_alias(store, dr))
                    .as_deref()
                    != Some(r.as_str())
            }) {
                rm_room += 1;
            } else if !tags_match(&doc.tags, &query.tags) {
                rm_tags += 1;
            } else if query.strict && !contains_all_exact_terms(&ftext, &terms) {
                rm_strict += 1;
            }
        }
    }

    for fref in active_frefs {
        let ftext = build_fuzzy_text(&fref.title, &fref.content, &fref.tags);
        if !matches_query_loose(&ftext, &fref.tags) {
            continue;
        }
        matched_before_filters += 1;
        if exclude_set.contains(fref.id.as_str()) {
            rm_exclude += 1;
        } else if req_project.is_some_and(|p| !fref.project.eq_ignore_ascii_case(p)) {
            rm_project += 1;
        } else if !tags_match(&fref.tags, &query.tags) {
            rm_tags += 1;
        } else if query.strict && !contains_all_exact_terms(&ftext, &terms) {
            rm_strict += 1;
        }
    }

    let mut reasons: Vec<String> = Vec::new();
    let mut hint: Option<String> = None;
    if rm_room > 0 {
        reasons.push(format!("room ({rm_room})"));
        hint.get_or_insert_with(|| "retry without room or call mnema_list".to_string());
    }
    if rm_tags > 0 {
        reasons.push(format!("tags ({rm_tags})"));
        hint.get_or_insert_with(|| "retry without tags filter".to_string());
    }
    if rm_project > 0 {
        reasons.push(format!("project ({rm_project})"));
        hint.get_or_insert_with(|| "retry with project=\"*\"".to_string());
    }
    if rm_bitemporal > 0 {
        reasons.push(format!("at/valid_at ({rm_bitemporal})"));
        hint.get_or_insert_with(|| "retry without at/valid_at to view current records".to_string());
    }
    if rm_deprecated > 0 {
        reasons.push(format!("deprecated ({rm_deprecated})"));
        hint.get_or_insert_with(|| {
            "call mnema_list with include_deprecated=true or pass at".to_string()
        });
    }
    if rm_strict > 0 {
        reasons.push(format!("strict exact-word filter ({rm_strict})"));
        hint.get_or_insert_with(|| {
            "retry with strict=false or use exact words from the record".to_string()
        });
    }
    if rm_exclude > 0 {
        reasons.push(format!("exclude_ids ({rm_exclude})"));
        hint.get_or_insert_with(|| "retry without exclude_ids".to_string());
    }

    if matched_before_filters > 0 && !reasons.is_empty() {
        let next = hint.unwrap_or_else(|| "retry with broader filters".to_string());
        format!(
            "Read {read_list}; {matched_before_filters} matched before filters, removed by {} — {next}.",
            reasons.join(", ")
        )
    } else if !want_all_tools && specific_tools.is_empty() && !available_stores.is_empty() {
        format!(
            "Read {read_list}; 0 matched before filters (all {total_records} records fell below the relevance floor) — retry with sources=[\"all_tools\"] to include project stores ({}) or call mnema_list.",
            available_stores.join(", ")
        )
    } else {
        format!(
            "Read {read_list}; 0 matched before filters (all {total_records} records fell below the relevance floor) — try keywords from the record text or call mnema_list."
        )
    }
}

fn build_pre_boost_cache_key(
    store_fp: &str,
    query: &RecallQuery,
    strategy: RecallStrategy,
    effective_floor: f64,
    window: usize,
) -> String {
    let mut h = Sha256::new();
    h.update(store_fp.as_bytes());
    h.update(b"\0");
    h.update(query.query.as_bytes());
    h.update(b"\0");
    h.update(strategy.as_str().as_bytes());
    h.update(b"\0");
    for s in &query.sources {
        h.update(s.as_bytes());
        h.update(b",");
    }
    h.update(b"\0");
    if let Some(ref p) = query.project {
        h.update(p.as_bytes());
    }
    h.update(b"\0");
    if let Some(ref r) = query.room {
        h.update(r.as_bytes());
    }
    h.update(b"\0");
    for t in &query.tags {
        h.update(t.as_bytes());
        h.update(b",");
    }
    h.update(b"\0");
    h.update(&[
        match query.fuzzy {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        u8::from(query.strict),
    ]);
    h.update(&effective_floor.to_bits().to_le_bytes());
    h.update(&query.at_ms.unwrap_or(i64::MIN).to_le_bytes());
    h.update(&query.valid_at_ms.unwrap_or(i64::MIN).to_le_bytes());
    for ex in &query.exclude_ids {
        h.update(ex.as_bytes());
        h.update(b",");
    }
    h.update(&(window as u64).to_le_bytes());
    crate::velum::crypto::hex_encode(&h.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::LexicalHashEmbedder;
    use crate::types::{
        AuthorType, EdgeType, FederatedRef, MemoryEdge, MemoryType, SourceType, TrustTier,
    };
    use crate::velum::crypto::sha256_hex;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn make_mem(
        id: &str,
        content: &str,
        room: Option<&str>,
        tags: &[&str],
        created_at_ms: i64,
        importance: f64,
    ) -> MemoryRecord {
        MemoryRecord {
            id: id.to_string(),
            content: content.to_string(),
            tags: tags.iter().map(|s| s.to_string()).collect(),
            metadata: BTreeMap::new(),
            created_at_ms,
            updated_at_ms: created_at_ms,
            access_count: 0,
            recall_count: 0,
            last_accessed_ms: created_at_ms,
            deprecated: false,
            deprecate_reason: None,
            deprecated_at_ms: None,
            valid_from_ms: created_at_ms,
            valid_until_ms: None,
            caller_valid_until_set: false,
            memory_type: MemoryType::Decision,
            importance,
            pinned: false,
            room: room.map(ToString::to_string),
            slug: None,
            source: Some("test".to_string()),
            source_type: SourceType::Manual,
            author: Some("alice".to_string()),
            author_type: AuthorType::Human,
            trust_tier: TrustTier::Direct,
            source_hash: sha256_hex(content.as_bytes()),
            external_ref: None,
            embedding: None,
        }
    }

    #[test]
    fn bm25_field_weighting_cjk_bigrams_and_phrase_bonus() {
        let mut bm = Bm25Index::new();
        bm.upsert(
            "d1".into(),
            "architecture",
            &["database".into()],
            "PostgreSQL connection pool tuning guide",
        );
        bm.upsert(
            "d2".into(),
            "postgresql",
            &["postgresql".into()],
            "Notes about databases",
        );
        bm.upsert("d3".into(), "notes", &[], "日本語の全文検索エンジン設計");

        let hits = bm.search("postgresql", 5);
        assert_eq!(hits[0].0, "d2", "title+tag weights must rank d2 above d1");

        let cjk_hits = bm.search("全文検索", 5);
        assert_eq!(cjk_hits.len(), 1);
        assert_eq!(cjk_hits[0].0, "d3");
    }

    #[test]
    fn bitemporal_at_option_c_and_valid_at() {
        let mut snap = StoreSnapshot::default();
        let mut old_mem = make_mem("m-old", "Legacy Redis session cache", None, &[], 1_000, 0.5);
        old_mem.deprecated = true;
        old_mem.deprecated_at_ms = Some(5_000);
        old_mem.valid_from_ms = 1_000;
        old_mem.valid_until_ms = Some(4_000);
        snap.memories.insert(old_mem.id.clone(), old_mem);

        let new_mem = make_mem("m-new", "Modern Redis session cache", None, &[], 6_000, 0.5);
        snap.memories.insert(new_mem.id.clone(), new_mem);

        let cfg = MnemaConfig::verbatim_default(PathBuf::from("/tmp/m"));
        let mut engine = SearchEngine::new(Arc::new(LexicalHashEmbedder::new()), 25_000);

        // Current recall excludes deprecated m-old.
        let now_hits = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "Redis session cache".into(),
                ..RecallQuery::default()
            },
        );
        assert_eq!(now_hits.len(), 1);
        assert_eq!(now_hits[0].id, "m-new");

        // `--at 3000` (Option C): m-old was created <= 3000 and deprecated AFTER 3000 -> INCLUDED!
        // m-new was created at 6000 > 3000 -> EXCLUDED!
        let hist_hits = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "Redis session cache".into(),
                at_ms: Some(3_000),
                ..RecallQuery::default()
            },
        );
        assert_eq!(hist_hits.len(), 1);
        assert_eq!(hist_hits[0].id, "m-old");

        // `--at 3000 --valid-at 4500`: m-old expired at valid_until 4000 -> EXCLUDED!
        let expired_hits = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "Redis session cache".into(),
                at_ms: Some(3_000),
                valid_at_ms: Some(4_500),
                ..RecallQuery::default()
            },
        );
        assert!(expired_hits.is_empty());
    }

    #[test]
    fn patch6_scale_normalized_boost_and_verbatim_zero_default() {
        let mut snap = StoreSnapshot::default();
        // m-rel is highly relevant with low salience; m-noise is weakly relevant with max salience + pinned.
        let m_rel = make_mem(
            "m-rel",
            "PostgreSQL VACUUM freeze transaction wraparound mitigation procedure",
            Some("db"),
            &["postgres"],
            1_000_000,
            0.05,
        );
        let mut m_noise = make_mem(
            "m-noise",
            "PostgreSQL weekly coffee chat notes about team snacks",
            Some("social"),
            &["chat"],
            1_700_000_000_000,
            1.0,
        );
        m_noise.pinned = true;
        m_noise.recall_count = 100;

        snap.memories.insert(m_rel.id.clone(), m_rel);
        snap.memories.insert(m_noise.id.clone(), m_noise);

        let cfg = MnemaConfig::verbatim_default(PathBuf::from("/tmp/m"));
        let mut engine = SearchEngine::new(Arc::new(LexicalHashEmbedder::new()), 25_000);

        // Verbatim (0.0 / 0.0) keeps relevance winner #1.
        let q_verb = RecallQuery {
            query: "PostgreSQL VACUUM freeze transaction wraparound".into(),
            strategy: Some(RecallStrategy::Fusion),
            ..RecallQuery::default()
        };
        let r1 = engine.recall(&snap, &cfg, &q_verb);
        assert_eq!(r1[0].id, "m-rel");

        // Post-cache Patch-6 boost (salience = 0.20, recency = 0.15): because base relevance
        // is scale-normalized to [0, 1] FIRST and boosted proportionally, m-noise CANNOT
        // hijack m-rel (unlike the upstream raw +0.20 vs 0.044 RRF bug!).
        let q_boosted = RecallQuery {
            salience_override: Some(0.20),
            recency_override: Some(0.15),
            ..q_verb.clone()
        };
        let r2 = engine.recall(&snap, &cfg, &q_boosted);
        assert_eq!(r2[0].id, "m-rel");
        assert_eq!(
            engine.cache.len(),
            1,
            "boost override must reuse pre-boost RecallCache entry"
        );
    }

    #[test]
    fn gated_fuzzy_rescue_recovers_typos_and_federated_sources() {
        let mut snap = StoreSnapshot::default();
        snap.memories.insert(
            "m1".into(),
            make_mem(
                "m1",
                "PostgreSQL migration runbook for AuthTokenRefresher service",
                Some("ops"),
                &["database"],
                1000,
                0.5,
            ),
        );
        snap.memories.insert(
            "m2".into(),
            make_mem(
                "m2",
                "Sourdough bread baking instructions at 250C",
                Some("kitchen"),
                &["food"],
                1000,
                0.5,
            ),
        );
        snap.federated_refs.insert(
            "relatum:mnema:n1".into(),
            FederatedRef {
                id: "relatum:mnema:n1".into(),
                source_store: "relatum".into(),
                project: "mnema".into(),
                canonical_ref: "relatum:mnema:n1".into(),
                authoritative_tool: "relatum_get".into(),
                title: "WAL Recovery Note".into(),
                content: "CRC32C WAL tail truncation recovery design".into(),
                tags: vec!["wal".into()],
                mtime_ns: 2_000_000_000,
                size: 64,
                sha256: "abc".into(),
                embedding: None,
            },
        );

        let cfg = MnemaConfig::verbatim_default(PathBuf::from("/tmp/m"));
        let mut engine = SearchEngine::new(Arc::new(LexicalHashEmbedder::new()), 25_000);

        // Typo query triggers gated fuzzy rescue and surfaces m1 tagged match_mode="fuzzy".
        let hits = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "postgrsql migraton".into(),
                strategy: Some(RecallStrategy::Bm25),
                ..RecallQuery::default()
            },
        );
        assert!(!hits.is_empty());
        assert_eq!(hits[0].id, "m1");
        assert_eq!(hits[0].match_mode, "fuzzy");

        // Federated recall over `all_tools` + `project = "mnema"`.
        let fed_hits = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "CRC32C WAL tail recovery".into(),
                sources: vec!["all_tools".into()],
                project: Some("mnema".into()),
                ..RecallQuery::default()
            },
        );
        assert_eq!(fed_hits.len(), 1);
        assert_eq!(fed_hits[0].source_store, "relatum");
        assert_eq!(
            fed_hits[0].authoritative_tool.as_deref(),
            Some("relatum_get")
        );
    }

    #[test]
    fn graph_rerank_mmr_strict_pack_and_explain() {
        let mut snap = StoreSnapshot::default();
        snap.memories.insert(
            "hub".into(),
            make_mem(
                "hub",
                "Rust zero dependency architecture",
                None,
                &[],
                1000,
                0.5,
            ),
        );
        snap.memories.insert(
            "leaf".into(),
            make_mem(
                "leaf",
                "Rust zero dependency architecture",
                None,
                &[],
                1000,
                0.5,
            ),
        );
        snap.memories.insert(
            "other".into(),
            make_mem(
                "other",
                "Rust zero dependency memory safety guarantees and ownership",
                None,
                &[],
                1000,
                0.5,
            ),
        );
        snap.memories.insert(
            "tail".into(),
            make_mem(
                "tail",
                "Rust weekly lunch meeting notes about office coffee",
                None,
                &[],
                1000,
                0.5,
            ),
        );
        snap.memory_edges.push(MemoryEdge {
            id: "e1".into(),
            source_id: "hub".into(),
            target_id: "other".into(),
            edge_type: EdgeType::Supports,
            weight: 1.0,
            created_at_ms: 1000,
            context: None,
        });

        let cfg = MnemaConfig::verbatim_default(PathBuf::from("/tmp/m"));
        let mut engine = SearchEngine::new(Arc::new(LexicalHashEmbedder::new()), 25_000);

        // Graph rerank promotes connected `hub` above identical-text `leaf`.
        let g_hits = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "Rust zero dependency architecture".into(),
                graph_rerank: true,
                explain: true,
                enrich: true,
                ..RecallQuery::default()
            },
        );
        assert_eq!(g_hits[0].id, "hub");
        assert!(g_hits[0]
            .explanation
            .as_deref()
            .unwrap()
            .contains("graph_mult="));
        assert!(g_hits[0]
            .enrichment
            .as_deref()
            .unwrap()
            .contains("supports->other"));

        // MMR diversity picks `other` ahead of duplicate `leaf` for slot #2.
        let mmr_hits = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "Rust zero dependency architecture".into(),
                graph_rerank: true,
                diverse: true,
                limit: 2,
                ..RecallQuery::default()
            },
        );
        assert_eq!(mmr_hits.len(), 2);
        assert_eq!(mmr_hits[0].id, "hub");
        assert_eq!(mmr_hits[1].id, "other");

        // Budget packing caps total content length.
        let packed = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "Rust zero dependency architecture".into(),
                pack_budget: Some(40),
                ..RecallQuery::default()
            },
        );
        assert_eq!(packed.len(), 1);
        assert!(packed[0].content.len() <= 40);
    }

    #[test]
    fn valid_at_alone_returns_superseded_memory_active_at_time() {
        let mut snap = StoreSnapshot::default();
        let mut old_policy = make_mem(
            "policy-v1",
            "Retry policy cap at most 3 times",
            None,
            &[],
            1_000,
            0.5,
        );
        old_policy.valid_from_ms = 1_000;
        old_policy.deprecated = true;
        old_policy.deprecated_at_ms = Some(5_000);
        old_policy.valid_until_ms = Some(5_000);

        let mut new_policy = make_mem(
            "policy-v2",
            "Retry policy cap at most 9 times",
            None,
            &[],
            5_000,
            0.5,
        );
        new_policy.valid_from_ms = 5_000;

        snap.memories.insert("policy-v1".into(), old_policy);
        snap.memories.insert("policy-v2".into(), new_policy);

        let cfg = MnemaConfig::verbatim_default(PathBuf::from("/tmp/m"));
        let mut engine = SearchEngine::new(Arc::new(LexicalHashEmbedder::new()), 25_000);

        // valid_at alone at T1=3000 returns superseded v1!
        let at_t1 = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "Retry policy cap".into(),
                valid_at_ms: Some(3_000),
                ..RecallQuery::default()
            },
        );
        assert_eq!(at_t1.len(), 1);
        assert_eq!(at_t1[0].id, "policy-v1");

        // valid_at alone at T2=7000 returns v2!
        let at_t2 = engine.recall(
            &snap,
            &cfg,
            &RecallQuery {
                query: "Retry policy cap".into(),
                valid_at_ms: Some(7_000),
                ..RecallQuery::default()
            },
        );
        assert_eq!(at_t2.len(), 1);
        assert_eq!(at_t2[0].id, "policy-v2");
    }
}
