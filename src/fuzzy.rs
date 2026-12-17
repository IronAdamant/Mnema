//! Pure-`std` Gated Fuzzy Rescue Engine:
//! - [`split_identifier`]: splits `CamelCase`, `snake_case`, `kebab-case`,
//!   `COBOL-DASH-NAMES`, `dot.paths`, `::` paths, and alpha/digit boundaries.
//! - [`TrigramIndex`]: 3-gram inverted index with 10% selectivity guard for corpora >= 30.
//! - [`damerau_levenshtein`]: true Damerau-Levenshtein (Lowrance-Wagner) with length-gated matching.
//! - [`jaro_winkler`]: Jaro-Winkler similarity (`>= 0.84` threshold).
//! - [`MinHashLsh`]: 128-permutation Mersenne-prime (`2^61 - 1`) character 3-gram MinHash + band LSH.
//! - [`fuzzy_score_document`]: calibrated fuzzy document scorer for gated recall rescue.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

pub const JARO_WINKLER_THRESHOLD: f64 = 0.84;
pub const MINHASH_PERMS: usize = 128;
const MERSENNE_61: u128 = (1u128 << 61) - 1;

/// Split identifiers across `CamelCase`, `XMLHttpRequest`, `snake_case`, `kebab-case`,
/// `COBOL-DASH-NAMES`, `dot.paths`, `::` paths, slashes, and alpha/digit transitions.
/// Returns lowercase non-empty tokens.
pub fn split_identifier(s: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        if !chars[i].is_alphanumeric() {
            i += 1;
            continue;
        }
        let run_start = i;
        while i < n && chars[i].is_alphanumeric() {
            i += 1;
        }
        let run = &chars[run_start..i];
        split_alnum_run(run, &mut tokens);
    }

    tokens
}

fn split_alnum_run(run: &[char], out: &mut Vec<String>) {
    if run.is_empty() {
        return;
    }
    let mut seg_start = 0usize;
    for idx in 1..run.len() {
        let prev = run[idx - 1];
        let cur = run[idx];
        let next = run.get(idx + 1).copied();

        let alpha_digit_boundary = (prev.is_alphabetic() && cur.is_numeric())
            || (prev.is_numeric() && cur.is_alphabetic());
        let lower_to_upper = prev.is_lowercase() && cur.is_uppercase();
        let acronym_to_title =
            prev.is_uppercase() && cur.is_uppercase() && next.is_some_and(char::is_lowercase);

        if alpha_digit_boundary || lower_to_upper || acronym_to_title {
            push_lower_slice(&run[seg_start..idx], out);
            seg_start = idx;
        }
    }
    push_lower_slice(&run[seg_start..], out);
}

fn push_lower_slice(slice: &[char], out: &mut Vec<String>) {
    if slice.is_empty() {
        return;
    }
    let mut s = String::with_capacity(slice.len());
    for &c in slice {
        for lc in c.to_lowercase() {
            s.push(lc);
        }
    }
    if !s.is_empty() {
        out.push(s);
    }
}

/// Extract normalized unique character 3-grams from `s`.
pub fn char_trigrams(s: &str) -> Vec<String> {
    let mut norm = String::with_capacity(s.len() + 2);
    let mut prev_ws = true;
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                norm.push(lc);
            }
            prev_ws = false;
        } else if !prev_ws {
            norm.push(' ');
            prev_ws = true;
        }
    }
    let trimmed = norm.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() < 3 {
        return vec![trimmed.to_string()];
    }

    let mut seen: HashSet<String> = HashSet::with_capacity(chars.len());
    let mut out = Vec::with_capacity(chars.len());
    for win in chars.windows(3) {
        let g: String = win.iter().collect();
        if seen.insert(g.clone()) {
            out.push(g);
        }
    }
    out
}

/// Character 3-gram inverted index with 10% selectivity guard when corpus >= 30.
#[derive(Debug, Clone, Default)]
pub struct TrigramIndex {
    postings: HashMap<String, Vec<String>>,
    doc_trigrams: HashMap<String, Vec<String>>,
}

impl TrigramIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.doc_trigrams.len()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_trigrams.is_empty()
    }

    pub fn clear(&mut self) {
        self.postings.clear();
        self.doc_trigrams.clear();
    }

    pub fn upsert(&mut self, doc_id: String, text: &str) {
        if self.doc_trigrams.contains_key(&doc_id) {
            self.remove(&doc_id);
        }
        let grams = char_trigrams(text);
        for g in &grams {
            self.postings
                .entry(g.clone())
                .or_default()
                .push(doc_id.clone());
        }
        self.doc_trigrams.insert(doc_id, grams);
    }

    pub fn remove(&mut self, doc_id: &str) -> bool {
        let Some(grams) = self.doc_trigrams.remove(doc_id) else {
            return false;
        };
        for g in grams {
            if let Some(list) = self.postings.get_mut(&g) {
                list.retain(|id| id != doc_id);
                if list.is_empty() {
                    self.postings.remove(&g);
                }
            }
        }
        true
    }

    /// Return top candidate `(doc_id, matching_trigram_count)` pairs.
    ///
    /// Enforces the 10% selectivity guard: when `self.len() >= 30`, any trigram
    /// present in `> 10%` of indexed documents is ignored.
    pub fn candidates(&self, query: &str, max_candidates: usize) -> Vec<(String, usize)> {
        if max_candidates == 0 || self.doc_trigrams.is_empty() {
            return Vec::new();
        }
        let total_docs = self.doc_trigrams.len();
        let enforce_selectivity = total_docs >= 30;
        let query_grams = char_trigrams(query);
        if query_grams.is_empty() {
            return Vec::new();
        }

        let mut counts: HashMap<&str, usize> = HashMap::new();
        for g in &query_grams {
            let Some(list) = self.postings.get(g) else {
                continue;
            };
            if enforce_selectivity && list.len().saturating_mul(10) > total_docs {
                continue;
            }
            for doc_id in list {
                *counts.entry(doc_id.as_str()).or_insert(0) += 1;
            }
        }

        let mut ranked: Vec<(String, usize)> = counts
            .into_iter()
            .map(|(id, c)| (id.to_string(), c))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_candidates);
        ranked
    }
}

/// True Damerau-Levenshtein edit distance (Lowrance-Wagner, supports adjacent transpositions
/// and subsequent edits over full Unicode scalar sequences).
pub fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let sa: Vec<char> = a.chars().collect();
    let sb: Vec<char> = b.chars().collect();
    let m = sa.len();
    let n = sb.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let max_dist = m + n;
    let width = n + 2;
    let mut d = vec![0usize; (m + 2) * width];
    d[0] = max_dist;
    for i in 0..=m {
        d[(i + 1) * width] = max_dist;
        d[(i + 1) * width + 1] = i;
    }
    for j in 0..=n {
        d[j + 1] = max_dist;
        d[width + j + 1] = j;
    }

    let mut da: HashMap<char, usize> = HashMap::new();
    for i in 1..=m {
        let mut db = 0usize;
        for j in 1..=n {
            let i1 = *da.get(&sb[j - 1]).unwrap_or(&0);
            let j1 = db;
            let cost = if sa[i - 1] == sb[j - 1] {
                db = j;
                0
            } else {
                1
            };
            let sub = d[i * width + j] + cost;
            let ins = d[(i + 1) * width + j] + 1;
            let del = d[i * width + (j + 1)] + 1;
            let trans = d[i1 * width + j1] + (i - i1 - 1) + 1 + (j - j1 - 1);
            d[(i + 1) * width + (j + 1)] = sub.min(ins).min(del).min(trans);
        }
        da.insert(sa[i - 1], i);
    }

    d[(m + 1) * width + (n + 1)]
}

/// Length-gated Damerau-Levenshtein similarity score:
/// - `min_len < 4`: exact match only (`dist == 0` -> `1.0`).
/// - `4..=6`: max edit distance 1.
/// - `>= 7`: max edit distance 2.
pub fn damerau_length_gated_match(a: &str, b: &str) -> Option<f64> {
    let la = a.chars().count();
    let lb = b.chars().count();
    let min_len = la.min(lb);
    let max_len = la.max(lb);
    if max_len == 0 {
        return None;
    }
    if a == b {
        return Some(1.0);
    }
    if min_len < 4 {
        return None;
    }
    let max_edits = if min_len <= 6 { 1 } else { 2 };
    if max_len.saturating_sub(min_len) > max_edits {
        return None;
    }
    let dist = damerau_levenshtein(a, b);
    if dist <= max_edits {
        let score = 1.0 - (dist as f64) / (max_len as f64 + 1.0);
        Some(score.clamp(0.5, 1.0))
    } else {
        None
    }
}

/// Jaro-Winkler string similarity in `[0.0, 1.0]` (standard `p = 0.1`, max prefix 4).
pub fn jaro_winkler(a: &str, b: &str) -> f64 {
    let sa: Vec<char> = a.chars().collect();
    let sb: Vec<char> = b.chars().collect();
    let la = sa.len();
    let lb = sb.len();
    if la == 0 && lb == 0 {
        return 1.0;
    }
    if la == 0 || lb == 0 {
        return 0.0;
    }
    if sa == sb {
        return 1.0;
    }

    let match_window = (la.max(lb) / 2).saturating_sub(1);
    let mut a_matched = vec![false; la];
    let mut b_matched = vec![false; lb];
    let mut matches = 0usize;

    for i in 0..la {
        let start = i.saturating_sub(match_window);
        let end = (i + match_window + 1).min(lb);
        for j in start..end {
            if !b_matched[j] && sa[i] == sb[j] {
                a_matched[i] = true;
                b_matched[j] = true;
                matches += 1;
                break;
            }
        }
    }

    if matches == 0 {
        return 0.0;
    }

    let mut k = 0usize;
    let mut transpositions = 0usize;
    for i in 0..la {
        if !a_matched[i] {
            continue;
        }
        while !b_matched[k] {
            k += 1;
        }
        if sa[i] != sb[k] {
            transpositions += 1;
        }
        k += 1;
    }

    let m = matches as f64;
    let jaro = (m / (la as f64) + m / (lb as f64) + (m - (transpositions as f64) / 2.0) / m) / 3.0;

    let prefix_len = sa
        .iter()
        .zip(sb.iter())
        .take(4)
        .take_while(|(ca, cb)| ca == cb)
        .count();

    (jaro + (prefix_len as f64) * 0.1 * (1.0 - jaro)).clamp(0.0, 1.0)
}

// ============================================================================
// MinHashLsh: 128-Perm Mersenne Prime (2^61 - 1) Band LSH
// ============================================================================

/// 128-permutation character 3-gram MinHash + Band LSH index for half-remembered fragments.
#[derive(Debug, Clone)]
pub struct MinHashLsh {
    coeffs_a: [u64; MINHASH_PERMS],
    coeffs_b: [u64; MINHASH_PERMS],
    bands: usize,
    rows_per_band: usize,
    buckets: HashMap<(usize, u64), Vec<String>>,
    signatures: HashMap<String, [u64; MINHASH_PERMS]>,
}

impl Default for MinHashLsh {
    fn default() -> Self {
        Self::new()
    }
}

impl MinHashLsh {
    /// Default 128-perm LSH configured with 32 bands x 4 rows for high fragment recall.
    pub fn new() -> Self {
        Self::with_bands(32, 4)
    }

    pub fn with_bands(bands: usize, rows_per_band: usize) -> Self {
        let (bands, rows_per_band) =
            if bands > 0 && rows_per_band > 0 && bands * rows_per_band == MINHASH_PERMS {
                (bands, rows_per_band)
            } else {
                (32, 4)
            };
        let mut state = 0x517C_C1B7_2722_0A95u64;
        let mut coeffs_a = [1u64; MINHASH_PERMS];
        let mut coeffs_b = [0u64; MINHASH_PERMS];
        for i in 0..MINHASH_PERMS {
            let a = (splitmix64(&mut state) & ((1u64 << 61) - 1)).max(1);
            let b = splitmix64(&mut state) & ((1u64 << 61) - 1);
            coeffs_a[i] = a;
            coeffs_b[i] = b;
        }
        Self {
            coeffs_a,
            coeffs_b,
            bands,
            rows_per_band,
            buckets: HashMap::new(),
            signatures: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.signatures.len()
    }

    pub fn is_empty(&self) -> bool {
        self.signatures.is_empty()
    }

    pub fn clear(&mut self) {
        self.buckets.clear();
        self.signatures.clear();
    }

    /// Compute the deterministic 128-perm Mersenne-prime (`2^61 - 1`) MinHash signature
    /// of character 3-grams from `text`.
    pub fn signature(&self, text: &str) -> [u64; MINHASH_PERMS] {
        let grams = char_trigrams(text);
        let mut sig = [u64::MAX; MINHASH_PERMS];
        if grams.is_empty() {
            return sig;
        }
        for g in &grams {
            let h = (fnv1a_64(g.as_bytes()) as u128) % MERSENNE_61;
            for (i, slot) in sig.iter_mut().enumerate() {
                let perm = ((u128::from(self.coeffs_a[i]) * h + u128::from(self.coeffs_b[i]))
                    % MERSENNE_61) as u64;
                if perm < *slot {
                    *slot = perm;
                }
            }
        }
        sig
    }

    /// Estimate Jaccard similarity between two 128-perm MinHash signatures.
    pub fn estimate_jaccard(a: &[u64; MINHASH_PERMS], b: &[u64; MINHASH_PERMS]) -> f64 {
        let mut matches = 0usize;
        for i in 0..MINHASH_PERMS {
            if a[i] == b[i] && a[i] != u64::MAX {
                matches += 1;
            }
        }
        (matches as f64) / (MINHASH_PERMS as f64)
    }

    fn band_hash(&self, sig: &[u64; MINHASH_PERMS], band: usize) -> u64 {
        let start = band * self.rows_per_band;
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (band as u64);
        for &val in &sig[start..start + self.rows_per_band] {
            for b in val.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    pub fn upsert(&mut self, doc_id: String, text: &str) {
        if self.signatures.contains_key(&doc_id) {
            self.remove(&doc_id);
        }
        let sig = self.signature(text);
        for band in 0..self.bands {
            let bh = self.band_hash(&sig, band);
            self.buckets
                .entry((band, bh))
                .or_default()
                .push(doc_id.clone());
        }
        self.signatures.insert(doc_id, sig);
    }

    pub fn remove(&mut self, doc_id: &str) -> bool {
        let Some(sig) = self.signatures.remove(doc_id) else {
            return false;
        };
        for band in 0..self.bands {
            let bh = self.band_hash(&sig, band);
            if let Some(list) = self.buckets.get_mut(&(band, bh)) {
                list.retain(|id| id != doc_id);
                if list.is_empty() {
                    self.buckets.remove(&(band, bh));
                }
            }
        }
        true
    }

    /// Retrieve candidate `(doc_id, estimated_jaccard)` pairs matching any LSH band.
    pub fn query(&self, text: &str, max_results: usize) -> Vec<(String, f64)> {
        if max_results == 0 || self.signatures.is_empty() {
            return Vec::new();
        }
        let q_sig = self.signature(text);
        let mut cands: HashSet<&str> = HashSet::new();
        for band in 0..self.bands {
            let bh = self.band_hash(&q_sig, band);
            if let Some(list) = self.buckets.get(&(band, bh)) {
                for id in list {
                    cands.insert(id.as_str());
                }
            }
        }

        let mut scored: Vec<(String, f64)> = cands
            .into_iter()
            .filter_map(|id| {
                let sig = self.signatures.get(id)?;
                let j = Self::estimate_jaccard(&q_sig, sig);
                if j > 0.0 {
                    Some((id.to_string(), j))
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(max_results);
        scored
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Common English function words ignored during relevance-floor and fuzzy scoring when
/// the query also contains meaningful content words.
pub fn is_query_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "by"
            | "do"
            | "does"
            | "for"
            | "from"
            | "has"
            | "have"
            | "how"
            | "in"
            | "is"
            | "it"
            | "its"
            | "of"
            | "on"
            | "or"
            | "that"
            | "the"
            | "their"
            | "there"
            | "this"
            | "to"
            | "was"
            | "were"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "why"
            | "will"
            | "with"
    )
}

/// Calibrated fuzzy score in `[0.0, 1.0]` combining identifier-split tokens,
/// length-gated Damerau-Levenshtein, Jaro-Winkler (`>= 0.84`), tag matching,
/// and character 3-gram containment for half-remembered fragments.
pub fn fuzzy_score_document(query: &str, doc_text: &str, doc_tags: &[String]) -> f64 {
    let all_q_tokens = split_identifier(query);
    if all_q_tokens.is_empty() {
        return 0.0;
    }
    let meaningful: Vec<String> = all_q_tokens
        .iter()
        .filter(|t| !is_query_stopword(t.as_str()))
        .cloned()
        .collect();
    let q_tokens = if meaningful.is_empty() {
        all_q_tokens
    } else {
        meaningful
    };

    // Deduplicate document & tag tokens in O(N) via HashSet (avoids O(N^2) Vec::contains on large docs).
    let mut doc_token_set: HashSet<String> = HashSet::new();
    for tok in split_identifier(doc_text) {
        doc_token_set.insert(tok);
    }
    // Also add raw lowercased whitespace tokens so joined identifiers match typos cleanly.
    for raw in doc_text.split_whitespace() {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if cleaned.len() >= 4 {
            doc_token_set.insert(cleaned);
        }
    }

    let mut tag_token_set: HashSet<String> = HashSet::new();
    for tag in doc_tags {
        for t in split_identifier(tag) {
            tag_token_set.insert(t);
        }
    }

    let mut matched_weight = 0.0_f64;
    let mut total_weight = 0.0_f64;
    let mut matched_count = 0usize;

    for qt in &q_tokens {
        let q_len = qt.chars().count();
        let w = if q_len >= 4 { 1.0 } else { 0.4 };
        total_weight += w;

        let mut best = if doc_token_set.contains(qt) || tag_token_set.contains(qt) {
            1.0_f64
        } else {
            0.0_f64
        };
        if best < 0.999 {
            for dt in &doc_token_set {
                let s = token_fuzzy_sim(qt, dt);
                if s > best {
                    best = s;
                    if best >= 0.999 {
                        break;
                    }
                }
            }
            if best < 0.999 {
                for tt in &tag_token_set {
                    let s = (token_fuzzy_sim(qt, tt) * 1.10).min(1.0);
                    if s > best {
                        best = s;
                    }
                }
            }
        }
        if best > 0.0 {
            matched_weight += w * best;
            matched_count += 1;
        }
    }

    let token_score = if total_weight > 0.0 && matched_count > 0 {
        matched_weight / total_weight
    } else {
        0.0
    };

    // Also match whole joined alphanumeric query identifiers (e.g. `CBACT40C` -> `CBACT04C`,
    // `CustActRec` -> `CUST-ACCT-REC`) against joined doc/tag tokens so short numeric or
    // alpha-digit transpositions resolve accurately without diluting spaced prose queries
    // or over-scoring a single CamelCase word inside a multi-word query.
    let raw_words: Vec<&str> = query.split_whitespace().collect();
    let total_query_words = raw_words.len().max(1);
    let mut joined_sum = 0.0_f64;
    let mut joined_hits = 0usize;
    for raw in raw_words {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if cleaned.chars().count() < 4 || split_identifier(raw).len() <= 1 {
            continue;
        }
        let mut best = if doc_token_set.contains(&cleaned) || tag_token_set.contains(&cleaned) {
            1.0_f64
        } else {
            0.0_f64
        };
        if best < 0.999 {
            for dt in &doc_token_set {
                let s = token_fuzzy_sim(&cleaned, dt);
                if s > best {
                    best = s;
                    if best >= 0.999 {
                        break;
                    }
                }
            }
            if best < 0.999 {
                for tt in &tag_token_set {
                    let s = (token_fuzzy_sim(&cleaned, tt) * 1.10).min(1.0);
                    if s > best {
                        best = s;
                    }
                }
            }
        }
        if best > 0.0 {
            joined_sum += best;
            joined_hits += 1;
        }
    }
    let joined_score = if joined_hits > 0 {
        joined_sum / (total_query_words as f64)
    } else {
        0.0
    };

    // Character 3-gram containment handles missing-space / concatenated queries and fragments.
    let q_grams = char_trigrams(query);
    let trigram_score = if q_grams.len() >= 3 {
        let mut doc_buf = String::with_capacity(doc_text.len() + 32);
        doc_buf.push_str(doc_text);
        for t in doc_tags {
            doc_buf.push(' ');
            doc_buf.push_str(t);
        }
        let doc_gram_set: HashSet<String> = char_trigrams(&doc_buf).into_iter().collect();
        let hits = q_grams.iter().filter(|g| doc_gram_set.contains(*g)).count();
        let containment = (hits as f64) / (q_grams.len() as f64);
        if containment >= 0.30 {
            containment
        } else {
            0.0
        }
    } else {
        0.0
    };

    if token_score == 0.0 && trigram_score == 0.0 && joined_score == 0.0 {
        0.0
    } else {
        let primary = (token_score * 0.75 + trigram_score * 0.25)
            .max(token_score * 0.9)
            .max(trigram_score * 0.8);
        if joined_score > 0.0 {
            (primary * 0.55 + joined_score * 0.45)
                .max(joined_score)
                .clamp(0.0, 1.0)
        } else {
            primary.clamp(0.0, 1.0)
        }
    }
}

fn token_fuzzy_sim(qt: &str, dt: &str) -> f64 {
    if qt == dt {
        return 1.0;
    }
    let q_len = qt.chars().count();
    let d_len = dt.chars().count();
    if q_len.min(d_len) < 4 {
        return 0.0;
    }
    let dl = damerau_length_gated_match(qt, dt).unwrap_or(0.0);
    let jw_raw = jaro_winkler(qt, dt);
    let jw = if jw_raw >= JARO_WINKLER_THRESHOLD && q_len.abs_diff(d_len) <= 3 {
        // Monotonic ceiling below 1-edit Damerau-Levenshtein so exact 1-edit transpositions
        // cleanly outrank 2+ edit prefix-sharing siblings.
        jw_raw * 0.80
    } else {
        0.0
    };
    dl.max(jw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_identifier_handles_all_naming_conventions() {
        assert_eq!(
            split_identifier("XMLHttpRequestHandler"),
            vec!["xml", "http", "request", "handler"]
        );
        assert_eq!(
            split_identifier("COBOL-DASH-NAMES"),
            vec!["cobol", "dash", "names"]
        );
        assert_eq!(
            split_identifier("snake_case::dot.path/v2Beta3"),
            vec!["snake", "case", "dot", "path", "v", "2", "beta", "3"]
        );
    }

    #[test]
    fn damerau_levenshtein_and_length_gating() {
        // Adjacent transposition has distance 1.
        assert_eq!(damerau_levenshtein("postgres", "psotgres"), 1);
        assert_eq!(damerau_levenshtein("ca", "abc"), 2);
        assert_eq!(damerau_levenshtein("kitten", "sitting"), 3);

        // Short tokens (<4) reject edits; len 4..=6 allows 1; len >=7 allows 2.
        assert!(damerau_length_gated_match("cat", "bat").is_none());
        assert!(damerau_length_gated_match("rust", "rsut").is_some());
        assert!(damerau_length_gated_match("rust", "xxxx").is_none());
        assert!(damerau_length_gated_match("postgresql", "postgrsql").is_some());
        assert!(damerau_length_gated_match("postgresql", "pstgrsql").is_some());
        assert!(damerau_length_gated_match("postgresql", "pstgrsq").is_none());
    }

    #[test]
    fn jaro_winkler_standard_vectors() {
        let jw = jaro_winkler("martha", "marhta");
        assert!((jw - 0.9611).abs() < 0.01, "got {jw}");
        assert!(jaro_winkler("postgresql", "postgrsql") >= JARO_WINKLER_THRESHOLD);
        assert!(jaro_winkler("kubernetes", "banana") < 0.6);
    }

    #[test]
    fn trigram_index_enforces_10_percent_selectivity_guard() {
        let mut idx = TrigramIndex::new();
        // 40 docs all share "commonprefix", only doc-7 has "xylophone".
        for i in 0..40 {
            let text = if i == 7 {
                "commonprefix xylophone architecture"
            } else {
                "commonprefix boilerplate text"
            };
            idx.upsert(format!("doc-{i}"), text);
        }
        // Querying solely for the >10% ubiquitous term returns empty due to selectivity guard.
        assert!(idx.candidates("commonprefix", 10).is_empty());

        // Querying for rare term finds doc-7 cleanly.
        let hits = idx.candidates("xylophone", 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, "doc-7");
    }

    #[test]
    fn minhash_lsh_recovers_near_duplicate_fragments() {
        let mut lsh = MinHashLsh::new();
        lsh.upsert(
            "d1".to_string(),
            "PostgreSQL connection pool timeout fix using pgbouncer transaction mode",
        );
        lsh.upsert(
            "d2".to_string(),
            "Completely unrelated recipe for sourdough bread baking in cast iron",
        );
        let hits = lsh.query("PostgreSQL connection pool timeout fix pgbouncer", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, "d1");
        assert!(hits[0].1 > 0.4);
    }

    #[test]
    fn fuzzy_score_document_rescues_typos_and_rejects_noise() {
        let s_match = fuzzy_score_document(
            "postgrsql migraton",
            "PostgreSQL migration runbook for schema v2",
            &["database".to_string()],
        );
        let s_camel = fuzzy_score_document(
            "AuthTokenRefresher",
            "Implemented auth_token_refresher with exponential backoff",
            &[],
        );
        let s_noise = fuzzy_score_document(
            "postgrsql migraton",
            "Banana smoothie recipe with almonds",
            &["cooking".to_string()],
        );
        assert!(s_match > 0.7, "expected high typo score, got {s_match}");
        assert!(
            s_camel > 0.8,
            "expected high camel/snake match, got {s_camel}"
        );
        assert_eq!(s_noise, 0.0);
    }
}
