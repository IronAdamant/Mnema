//! Pure-`std` conceptual synonym/alias expansion and automatic tag/room co-occurrence
//! query expansion for offline hybrid recall.
//!
//! First-principles rationale:
//! Pure lexical hashing (`lexical-hash-v1-256`) and raw BM25 fail when a query and a
//! stored memory describe the same concept with different vocabulary (for example,
//! `"eyelid gap"` vs `"palpebral fissure"`, or `"request smuggling"` vs
//! `"chunked u64 overflow"`). This module bridges conceptual vocabulary offline via
//! built-in + user-configured synonym groups ([`crate::synonyms_data`]) plus a bounded
//! tag/room co-occurrence graph built strictly over live (non-deprecated) records.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::fuzzy::{is_query_stopword, split_identifier};
use crate::types::StoreSnapshot;

pub use crate::synonyms_data::{normalize_phrase, SynonymConfig, BUILTIN_SYNONYM_GROUPS};

const MAX_EXPANDED_TERMS: usize = 16;
const MAX_EXPANDED_PHRASES: usize = 8;
const MAX_COOCCURRENCE_TERMS: usize = 4;

/// Output of expanding a natural-language or identifier query conceptually.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryExpansion {
    /// Additional multi-word conceptual synonym phrases matched by the query.
    pub phrases: Vec<String>,
    /// Additional deduplicated conceptual & co-occurring tokens NOT in the original query.
    pub terms: Vec<String>,
    /// Combined expansion query string ready to feed into BM25 / lexical lookup.
    pub expanded_query: String,
    /// Human-readable tags of matched synonym groups / tag-graph edges (for `--explain`).
    pub matched_sources: Vec<String>,
}

impl QueryExpansion {
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty() && self.phrases.is_empty()
    }
}

/// Compiled offline synonym & tag/room co-occurrence query expander.
#[derive(Debug, Clone, Default)]
pub struct SynonymExpander {
    groups: Vec<Vec<String>>,
    phrase_index: HashMap<String, Vec<usize>>,
    cooccurrence: HashMap<String, Vec<(String, f64)>>,
}

impl SynonymExpander {
    /// Build an expander combining built-ins (unless disabled), user config, and live
    /// store tag/room co-occurrence edges.
    pub fn build(cfg: &SynonymConfig, store: &StoreSnapshot) -> Self {
        let mut expander = Self::from_config(cfg);
        expander.index_store_cooccurrence(store);
        expander
    }

    /// Build an expander strictly from built-ins + user [`SynonymConfig`] (no store graph).
    pub fn from_config(cfg: &SynonymConfig) -> Self {
        let mut expander = Self::default();
        if !cfg.disable_builtins {
            for group in BUILTIN_SYNONYM_GROUPS {
                let items: Vec<String> = group.iter().map(|s| normalize_phrase(s)).collect();
                expander.add_group(items);
            }
        }
        for group in &cfg.groups {
            let items: Vec<String> = group.iter().map(|s| normalize_phrase(s)).collect();
            expander.add_group(items);
        }
        for (k, vals) in &cfg.aliases {
            let mut items = Vec::with_capacity(vals.len() + 1);
            items.push(normalize_phrase(k));
            for v in vals {
                items.push(normalize_phrase(v));
            }
            expander.add_group(items);
        }
        expander
    }

    fn add_group(&mut self, raw_items: Vec<String>) {
        let mut clean: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for item in raw_items {
            if !item.is_empty() && seen.insert(item.clone()) {
                clean.push(item);
            }
        }
        if clean.len() < 2 {
            return;
        }
        let idx = self.groups.len();
        for phrase in &clean {
            self.phrase_index
                .entry(phrase.clone())
                .or_default()
                .push(idx);
        }
        self.groups.push(clean);
    }

    /// Build a bounded tag + room co-occurrence graph across live (non-deprecated) records.
    fn index_store_cooccurrence(&mut self, store: &StoreSnapshot) {
        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        let mut pair_freq: HashMap<(String, String), usize> = HashMap::new();

        let mut record_bag = |tags: &[String], room: Option<&str>| {
            let mut bag: BTreeSet<String> = BTreeSet::new();
            for tag in tags {
                for tok in extract_graph_tokens(tag) {
                    bag.insert(tok);
                }
            }
            if let Some(r) = room {
                for tok in extract_graph_tokens(r) {
                    bag.insert(tok);
                }
            }
            let items: Vec<String> = bag.into_iter().collect();
            if items.len() < 2 || items.len() > 24 {
                return;
            }
            for t in &items {
                *doc_freq.entry(t.clone()).or_insert(0) += 1;
            }
            for i in 0..items.len() {
                for j in (i + 1)..items.len() {
                    *pair_freq
                        .entry((items[i].clone(), items[j].clone()))
                        .or_insert(0) += 1;
                }
            }
        };

        for mem in store.memories.values() {
            if !mem.deprecated {
                record_bag(&mem.tags, mem.room.as_deref());
            }
        }
        for doc in store.documents.values() {
            record_bag(&doc.tags, doc.room.as_deref());
        }
        for fref in store.federated_refs.values() {
            record_bag(&fref.tags, None);
        }

        let mut adj: HashMap<String, Vec<(String, f64)>> = HashMap::new();
        for ((a, b), count) in pair_freq {
            let fa = doc_freq.get(&a).copied().unwrap_or(1) as f64;
            let fb = doc_freq.get(&b).copied().unwrap_or(1) as f64;
            let dice = (2.0 * count as f64) / (fa + fb);
            if count >= 2 || dice >= 0.66 {
                let score = dice * (1.0 + (count as f64).ln());
                adj.entry(a.clone()).or_default().push((b.clone(), score));
                adj.entry(b).or_default().push((a, score));
            }
        }
        for neighbors in adj.values_mut() {
            neighbors.sort_by(|x, y| {
                y.1.partial_cmp(&x.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| x.0.cmp(&y.0))
            });
            neighbors.truncate(6);
        }
        self.cooccurrence = adj;
    }

    /// Expand `query` into conceptual synonym phrases, synonym tokens, and co-occurring
    /// tag/room tokens while omitting tokens already present in `query`.
    pub fn expand(&self, query: &str) -> QueryExpansion {
        let norm_query = normalize_phrase(query);
        if norm_query.is_empty() {
            return QueryExpansion::default();
        }

        let query_words: Vec<String> = norm_query
            .split_whitespace()
            .map(ToString::to_string)
            .collect();
        let mut orig_tokens: HashSet<String> = split_identifier(query).into_iter().collect();
        for w in &query_words {
            orig_tokens.insert(w.clone());
        }

        let mut matched_group_ids: BTreeSet<usize> = BTreeSet::new();
        let mut matched_sources: Vec<String> = Vec::new();
        let n = query_words.len();
        for span in (1..=4.min(n)).rev() {
            for start in 0..=(n - span) {
                let cand = query_words[start..start + span].join(" ");
                if span == 1 && (cand.len() < 3 || is_query_stopword(&cand)) {
                    continue;
                }
                if let Some(ids) = self.phrase_index.get(&cand) {
                    for &gid in ids {
                        if matched_group_ids.insert(gid) {
                            matched_sources.push(format!("syn:{cand}"));
                        }
                    }
                }
            }
        }

        for tok in &orig_tokens {
            if tok.len() < 3 || is_query_stopword(tok) {
                continue;
            }
            if let Some(ids) = self.phrase_index.get(tok) {
                for &gid in ids {
                    if matched_group_ids.insert(gid) {
                        matched_sources.push(format!("syn:{tok}"));
                    }
                }
            }
        }

        let mut phrases: Vec<String> = Vec::new();
        let mut seen_phrases: HashSet<String> = HashSet::new();
        let mut terms: Vec<String> = Vec::new();
        let mut seen_terms: HashSet<String> = HashSet::new();

        for gid in matched_group_ids {
            if let Some(grp) = self.groups.get(gid) {
                for phrase in grp {
                    if norm_query.contains(phrase.as_str()) {
                        continue;
                    }
                    if phrase.contains(' ')
                        && phrases.len() < MAX_EXPANDED_PHRASES
                        && seen_phrases.insert(phrase.clone())
                    {
                        phrases.push(phrase.clone());
                    }
                    for tok in split_identifier(phrase) {
                        if tok.len() >= 2
                            && !is_query_stopword(&tok)
                            && !orig_tokens.contains(&tok)
                            && seen_terms.insert(tok.clone())
                            && terms.len() < MAX_EXPANDED_TERMS
                        {
                            terms.push(tok);
                        }
                    }
                }
            }
        }

        let mut co_scores: HashMap<String, f64> = HashMap::new();
        for tok in &orig_tokens {
            if tok.len() < 3 || is_query_stopword(tok) {
                continue;
            }
            if let Some(neighbors) = self.cooccurrence.get(tok) {
                for (nb, sc) in neighbors {
                    if !orig_tokens.contains(nb) && !seen_terms.contains(nb) {
                        *co_scores.entry(nb.clone()).or_insert(0.0) += *sc;
                    }
                }
            }
        }
        let mut co_ranked: Vec<(String, f64)> = co_scores.into_iter().collect();
        co_ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        for (nb, _) in co_ranked.into_iter().take(MAX_COOCCURRENCE_TERMS) {
            if terms.len() >= MAX_EXPANDED_TERMS {
                break;
            }
            if seen_terms.insert(nb.clone()) {
                matched_sources.push(format!("co:{nb}"));
                terms.push(nb);
            }
        }

        let mut parts: Vec<String> = Vec::with_capacity(phrases.len() + terms.len());
        parts.extend(phrases.iter().cloned());
        parts.extend(terms.iter().cloned());
        let expanded_query = parts.join(" ");

        QueryExpansion {
            phrases,
            terms,
            expanded_query,
            matched_sources,
        }
    }
}

fn extract_graph_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for tok in split_identifier(raw) {
        if tok.len() >= 3
            && !is_query_stopword(&tok)
            && !matches!(tok.as_str(), "project" | "eng" | "ops" | "general" | "misc")
        {
            out.push(tok);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AuthorType, MemoryRecord, MemoryType, SourceType, TrustTier};
    use crate::velum::crypto::sha256_hex;
    use crate::velum::toml::parse as parse_toml;
    use std::collections::BTreeMap;

    fn sample_mem(id: &str, room: Option<&str>, tags: &[&str], deprecated: bool) -> MemoryRecord {
        MemoryRecord {
            id: id.to_string(),
            content: format!("memory {id}"),
            tags: tags.iter().map(|s| s.to_string()).collect(),
            metadata: BTreeMap::new(),
            created_at_ms: 1000,
            updated_at_ms: 1000,
            access_count: 0,
            recall_count: 0,
            last_accessed_ms: 1000,
            deprecated,
            deprecate_reason: None,
            deprecated_at_ms: None,
            valid_from_ms: 1000,
            valid_until_ms: None,
            caller_valid_until_set: false,
            memory_type: MemoryType::Fact,
            importance: 0.5,
            pinned: false,
            room: room.map(ToString::to_string),
            slug: None,
            source: None,
            source_type: SourceType::Manual,
            author: None,
            author_type: AuthorType::Human,
            trust_tier: TrustTier::Direct,
            source_hash: sha256_hex(id.as_bytes()),
            external_ref: None,
            embedding: None,
        }
    }

    #[test]
    fn builtin_synonyms_bridge_field_review_conceptual_pairs_bidirectionally() {
        let exp = SynonymExpander::from_config(&SynonymConfig::default());
        let e1 = exp.expand("measuring eyelid gap in portrait rig");
        assert!(e1.phrases.iter().any(|p| p == "palpebral fissure"));
        assert!(e1.terms.contains(&"palpebral".to_string()));

        let e2 = exp.expand("palpebral fissure width calibration");
        assert!(e2.phrases.iter().any(|p| p == "eyelid gap"));

        let s1 = exp.expand("HTTP request smuggling parser bug");
        assert!(s1.phrases.iter().any(|p| p == "chunked u64 overflow"));

        let s2 = exp.expand("chunked u64 overflow in transfer decoder");
        assert!(s2.phrases.iter().any(|p| p == "request smuggling"));

        assert!(exp.expand("what colour is the sky on Mars").is_empty());
    }

    #[test]
    fn user_configured_toml_groups_and_tag_cooccurrence_expand_cleanly() {
        let raw = r#"
[synonyms]
groups = [["render graph", "frame dag", "pass scheduler"]]

[synonyms.aliases]
"ecs" = ["entity component system", "archetype store"]
"#;
        let parsed = parse_toml(raw).unwrap();
        let cfg = SynonymConfig::parse_from_toml(&parsed).unwrap();

        let mut snap = StoreSnapshot::default();
        snap.memories.insert(
            "m1".into(),
            sample_mem("m1", Some("specula:sight"), &["eyelid", "blink"], false),
        );
        snap.memories.insert(
            "m2".into(),
            sample_mem("m2", Some("specula:sight"), &["eyelid", "blink"], false),
        );
        snap.memories.insert(
            "m3".into(),
            sample_mem("m3", None, &["eyelid", "poisoned_legacy_tag"], true),
        );

        let exp = SynonymExpander::build(&cfg, &snap);
        assert!(exp
            .expand("frame dag barrier")
            .phrases
            .iter()
            .any(|p| p == "render graph"));
        assert!(exp
            .expand("ecs iteration order")
            .phrases
            .iter()
            .any(|p| p == "entity component system"));
        let r3 = exp.expand("eyelid tracking");
        assert!(r3.terms.contains(&"blink".to_string()));
        assert!(!r3.terms.contains(&"poisoned_legacy_tag".to_string()));
    }
}
