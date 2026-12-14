//! Dual pure-`std` zero-unsafe vector index engines:
//! - [`QVecIndex`]: L2-normalized `i8` + residual scale/offset quantization with 8-wide
//!   unrolled auto-vectorizable inner dot-product loop and tombstone auto-compaction.
//! - [`HnswIndex`]: Deterministic pure-`std` HNSW (`M=16`, `M0=32`, `ef_construction=200`,
//!   SplitMix64 level generator, cosine distance + exact `f32` top-`ef` rerank).
//! - [`VectorEngine`]: Facade selecting `QVecIndex` by default and automatically promoting
//!   to `HnswIndex` above `hnsw_threshold`, plus `#mnema-keys\t<sha256>\t<rows>` sidecar
//!   persistence and integrity verification.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use crate::velum::crypto::{random_hex, sha256_hex};

pub const DEFAULT_HNSW_THRESHOLD: usize = 25_000;
const KEYS_HEADER_PREFIX: &str = "#mnema-keys";

/// Compute L2-normalized unit vector (`||out||_2 == 1.0`, or zero vector if input norm is 0).
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let mut sum_sq = 0.0_f64;
    for &x in v {
        if x.is_finite() {
            sum_sq += f64::from(x) * f64::from(x);
        }
    }
    let norm = sum_sq.sqrt();
    if norm <= 1e-12 {
        return vec![0.0_f32; v.len()];
    }
    let inv = (1.0 / norm) as f32;
    v.iter()
        .map(|&x| if x.is_finite() { x * inv } else { 0.0 })
        .collect()
}

/// 8-wide unrolled inner dot-product for `f32` slices (auto-vectorizable, zero unsafe).
pub fn dot_f32_8wide(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];

    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let a_chunks = a.chunks_exact(8);
    let b_chunks = b.chunks_exact(8);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();

    for (ac, bc) in a_chunks.zip(b_chunks) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }

    let mut tail = 0.0_f32;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        tail += x * y;
    }

    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// 8-wide unrolled `f32 x i8` inner dot-product (LLVM auto-vectorizable, zero unsafe).
pub fn dot_f32_i8_8wide(query: &[f32], quant: &[i8]) -> f32 {
    let n = query.len().min(quant.len());
    let query = &query[..n];
    let quant = &quant[..n];

    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let q_chunks = query.chunks_exact(8);
    let k_chunks = quant.chunks_exact(8);
    let q_rem = q_chunks.remainder();
    let k_rem = k_chunks.remainder();

    for (qc, kc) in q_chunks.zip(k_chunks) {
        s0 += qc[0] * f32::from(kc[0]);
        s1 += qc[1] * f32::from(kc[1]);
        s2 += qc[2] * f32::from(kc[2]);
        s3 += qc[3] * f32::from(kc[3]);
        s4 += qc[4] * f32::from(kc[4]);
        s5 += qc[5] * f32::from(kc[5]);
        s6 += qc[6] * f32::from(kc[6]);
        s7 += qc[7] * f32::from(kc[7]);
    }

    let mut tail = 0.0_f32;
    for (&qf, &ki) in q_rem.iter().zip(k_rem.iter()) {
        tail += qf * f32::from(ki);
    }

    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + tail
}

/// Exact cosine similarity between two `f32` vectors in `[-1.0, 1.0]`.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot = dot_f32_8wide(a, b);
    let na = dot_f32_8wide(a, a);
    let nb = dot_f32_8wide(b, b);
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

// ============================================================================
// QVecIndex: Quantized i8 + Scale/Offset Linear Vector Engine
// ============================================================================

#[derive(Debug, Clone)]
struct QVecRow {
    id: String,
    deleted: bool,
    scale: f32,
    offset: f32,
    quant: Vec<i8>,
}

/// Pure-`std` quantized `i8` + residual scale/offset vector index.
#[derive(Debug, Clone)]
pub struct QVecIndex {
    dims: usize,
    rows: Vec<QVecRow>,
    id_to_slot: HashMap<String, usize>,
    dead: usize,
}

impl QVecIndex {
    pub fn new(dims: usize) -> Self {
        Self {
            dims,
            rows: Vec::new(),
            id_to_slot: HashMap::new(),
            dead: 0,
        }
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn len(&self) -> usize {
        self.id_to_slot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.id_to_slot.is_empty()
    }

    pub fn total_slots(&self) -> usize {
        self.rows.len()
    }

    pub fn dead_count(&self) -> usize {
        self.dead
    }

    pub fn clear(&mut self) {
        self.rows.clear();
        self.id_to_slot.clear();
        self.dead = 0;
    }

    /// Insert or update a vector (L2-normalized and quantized to `i8` + scale/offset).
    pub fn insert(&mut self, id: String, vec: &[f32]) -> Result<(), String> {
        if vec.len() != self.dims {
            return Err(format!(
                "QVecIndex dimension mismatch: expected {}, got {}",
                self.dims,
                vec.len()
            ));
        }
        let unit = l2_normalize(vec);
        let (quant, scale, offset) = quantize_i8_affine(&unit);

        if let Some(&old_slot) = self.id_to_slot.get(&id) {
            self.rows[old_slot].deleted = true;
            self.dead += 1;
        }

        let slot = self.rows.len();
        self.rows.push(QVecRow {
            id: id.clone(),
            deleted: false,
            scale,
            offset,
            quant,
        });
        self.id_to_slot.insert(id, slot);
        self.maybe_auto_compact();
        Ok(())
    }

    /// Soft-delete a vector by ID, auto-compacting when `total >= 128 && dead * 4 > total`.
    pub fn remove(&mut self, id: &str) -> bool {
        let Some(slot) = self.id_to_slot.remove(id) else {
            return false;
        };
        if !self.rows[slot].deleted {
            self.rows[slot].deleted = true;
            self.dead += 1;
        }
        self.maybe_auto_compact();
        true
    }

    fn maybe_auto_compact(&mut self) {
        let total = self.rows.len();
        if total >= 128 && self.dead.saturating_mul(4) > total {
            self.compact();
        }
    }

    /// Remove all soft-deleted tombstone rows and rebuild slot offsets.
    pub fn compact(&mut self) {
        if self.dead == 0 {
            return;
        }
        let mut new_rows = Vec::with_capacity(self.id_to_slot.len());
        let mut new_map = HashMap::with_capacity(self.id_to_slot.len());
        for row in self.rows.drain(..) {
            if !row.deleted {
                let slot = new_rows.len();
                new_map.insert(row.id.clone(), slot);
                new_rows.push(row);
            }
        }
        self.rows = new_rows;
        self.id_to_slot = new_map;
        self.dead = 0;
    }

    /// Search for top-`k` cosine-similar live vectors using 8-wide unrolled `f32 x i8` dot.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(String, f32)> {
        if k == 0 || self.id_to_slot.is_empty() || query.len() != self.dims {
            return Vec::new();
        }
        let q_unit = l2_normalize(query);
        let q_sum: f32 = q_unit.iter().copied().sum();

        let mut scored: Vec<(String, f32)> = Vec::with_capacity(self.id_to_slot.len());
        for row in &self.rows {
            if row.deleted {
                continue;
            }
            let dot = row.offset * q_sum + row.scale * dot_f32_i8_8wide(&q_unit, &row.quant);
            scored.push((row.id.clone(), dot.clamp(-1.0, 1.0)));
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(k);
        scored
    }

    /// Reconstruct dequantized unit vector for `id`.
    pub fn get_vector(&self, id: &str) -> Option<Vec<f32>> {
        let &slot = self.id_to_slot.get(id)?;
        let row = &self.rows[slot];
        if row.deleted {
            return None;
        }
        Some(dequantize_i8_affine(&row.quant, row.scale, row.offset))
    }

    /// Return all active keys in deterministic sorted order.
    pub fn keys_ordered(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.id_to_slot.keys().cloned().collect();
        keys.sort();
        keys
    }
}

fn quantize_i8_affine(unit: &[f32]) -> (Vec<i8>, f32, f32) {
    if unit.is_empty() {
        return (Vec::new(), 0.0, 0.0);
    }
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &x in unit {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    let offset = 0.5 * (max_v + min_v);
    let half_range = 0.5 * (max_v - min_v);
    if !half_range.is_finite() || half_range <= 1e-12 {
        return (vec![0i8; unit.len()], 0.0, offset);
    }
    let scale = half_range / 127.0;
    let inv_scale = 1.0 / scale;
    let quant: Vec<i8> = unit
        .iter()
        .map(|&x| ((x - offset) * inv_scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (quant, scale, offset)
}

fn dequantize_i8_affine(quant: &[i8], scale: f32, offset: f32) -> Vec<f32> {
    quant
        .iter()
        .map(|&q| offset + scale * f32::from(q))
        .collect()
}

// ============================================================================
// HnswIndex: Pure-std Deterministic HNSW with Exact f32 Rerank
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_unit(&mut self) -> f64 {
        // Uniform in (0, 1] for `-ln(u)` level sampling.
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.max(1e-12)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MinCandidate {
    dist: f32,
    node: usize,
}

impl Eq for MinCandidate {}

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap behavior in Rust's max `BinaryHeap`.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MaxCandidate {
    dist: f32,
    node: usize,
}

impl Eq for MaxCandidate {}

impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
struct HnswNode {
    id: String,
    vec: Vec<f32>,
    deleted: bool,
    neighbors: Vec<Vec<usize>>,
}

/// Pure-`std` Hierarchical Navigable Small World graph index.
#[derive(Debug, Clone)]
pub struct HnswIndex {
    dims: usize,
    m: usize,
    m0: usize,
    ef_construction: usize,
    ef_search: usize,
    m_l: f64,
    rng: SplitMix64,
    nodes: Vec<HnswNode>,
    id_to_node: HashMap<String, usize>,
    entry_point: Option<usize>,
    max_level: usize,
    dead: usize,
}

impl HnswIndex {
    /// Create an HNSW index with standard parameters (`M=16`, `M0=32`, `ef_construction=200`).
    pub fn new(dims: usize) -> Self {
        Self::with_params(dims, 16, 32, 200)
    }

    pub fn with_params(dims: usize, m: usize, m0: usize, ef_construction: usize) -> Self {
        let m = m.max(2);
        let m0 = m0.max(m * 2);
        let ef_construction = ef_construction.max(m0);
        let m_l = 1.0 / (m as f64).ln();
        Self {
            dims,
            m,
            m0,
            ef_construction,
            ef_search: 64,
            m_l,
            rng: SplitMix64::new(0x4D4E_454D_415F_484E),
            nodes: Vec::new(),
            id_to_node: HashMap::new(),
            entry_point: None,
            max_level: 0,
            dead: 0,
        }
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn len(&self) -> usize {
        self.id_to_node.len()
    }

    pub fn is_empty(&self) -> bool {
        self.id_to_node.is_empty()
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.id_to_node.clear();
        self.entry_point = None;
        self.max_level = 0;
        self.dead = 0;
        self.rng = SplitMix64::new(0x4D4E_454D_415F_484E);
    }

    fn sample_level(&mut self) -> usize {
        let u = self.rng.next_f64_unit();
        ((-u.ln()) * self.m_l).floor().clamp(0.0, 16.0) as usize
    }

    #[inline]
    fn cosine_dist(a: &[f32], b: &[f32]) -> f32 {
        (1.0 - dot_f32_8wide(a, b)).clamp(0.0, 2.0)
    }

    /// Insert or replace a vector into the HNSW graph.
    pub fn insert(&mut self, id: String, vec: &[f32]) -> Result<(), String> {
        if vec.len() != self.dims {
            return Err(format!(
                "HnswIndex dimension mismatch: expected {}, got {}",
                self.dims,
                vec.len()
            ));
        }
        let unit = l2_normalize(vec);

        if let Some(&old_idx) = self.id_to_node.get(&id) {
            if !self.nodes[old_idx].deleted {
                self.nodes[old_idx].deleted = true;
                self.dead += 1;
            }
        }

        let level = self.sample_level();
        let new_idx = self.nodes.len();
        self.nodes.push(HnswNode {
            id: id.clone(),
            vec: unit,
            deleted: false,
            neighbors: vec![Vec::new(); level + 1],
        });
        self.id_to_node.insert(id, new_idx);

        let Some(mut ep) = self.entry_point else {
            self.entry_point = Some(new_idx);
            self.max_level = level;
            return Ok(());
        };

        let query = self.nodes[new_idx].vec.clone();
        let mut ep_dist = Self::cosine_dist(&query, &self.nodes[ep].vec);

        // Phase 1: greedy descent on upper layers > level.
        if self.max_level > level {
            for lc in (level + 1..=self.max_level).rev() {
                let (next_ep, next_dist) = self.greedy_search_layer(&query, ep, ep_dist, lc);
                ep = next_ep;
                ep_dist = next_dist;
            }
        }

        // Phase 2: beam search & bidirectional linking from min(level, max_level) down to 0.
        let top_connect = level.min(self.max_level);
        for lc in (0..=top_connect).rev() {
            let candidates = self.search_layer(&query, ep, self.ef_construction, lc);
            if let Some(&(best_idx, best_dist)) = candidates.first() {
                ep = best_idx;
                ep_dist = best_dist;
            }

            let max_conn = if lc == 0 { self.m0 } else { self.m };
            let chosen: Vec<usize> = candidates
                .iter()
                .map(|&(idx, _)| idx)
                .filter(|&idx| idx != new_idx)
                .take(max_conn)
                .collect();

            self.nodes[new_idx].neighbors[lc] = chosen.clone();

            for &nb in &chosen {
                if lc < self.nodes[nb].neighbors.len() {
                    let nb_list = &mut self.nodes[nb].neighbors[lc];
                    if !nb_list.contains(&new_idx) {
                        nb_list.push(new_idx);
                    }
                    if nb_list.len() > max_conn {
                        let nb_vec = self.nodes[nb].vec.clone();
                        let mut scored: Vec<(usize, f32)> = self.nodes[nb].neighbors[lc]
                            .iter()
                            .map(|&other| {
                                (other, Self::cosine_dist(&nb_vec, &self.nodes[other].vec))
                            })
                            .collect();
                        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                        scored.truncate(max_conn);
                        self.nodes[nb].neighbors[lc] =
                            scored.into_iter().map(|(idx, _)| idx).collect();
                    }
                }
            }
        }

        let _ = ep_dist;
        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(new_idx);
        }

        self.maybe_auto_rebuild();
        Ok(())
    }

    /// Soft-delete a node; auto-rebuilds when tombstones exceed 25% on >= 128 nodes.
    pub fn remove(&mut self, id: &str) -> bool {
        let Some(idx) = self.id_to_node.remove(id) else {
            return false;
        };
        if !self.nodes[idx].deleted {
            self.nodes[idx].deleted = true;
            self.dead += 1;
        }
        self.maybe_auto_rebuild();
        true
    }

    fn maybe_auto_rebuild(&mut self) {
        let total = self.nodes.len();
        if total >= 128 && self.dead.saturating_mul(4) > total {
            self.rebuild();
        }
    }

    /// Deterministically rebuild the HNSW graph excluding all soft-deleted nodes.
    pub fn rebuild(&mut self) {
        let mut live: Vec<(String, Vec<f32>)> = self
            .nodes
            .iter()
            .filter(|n| !n.deleted)
            .map(|n| (n.id.clone(), n.vec.clone()))
            .collect();
        live.sort_by(|a, b| a.0.cmp(&b.0));

        self.clear();
        for (id, vec) in live {
            let _ = self.insert(id, &vec);
        }
    }

    fn greedy_search_layer(
        &self,
        query: &[f32],
        mut cur: usize,
        mut cur_dist: f32,
        layer: usize,
    ) -> (usize, f32) {
        loop {
            let mut improved = false;
            if layer < self.nodes[cur].neighbors.len() {
                for &nb in &self.nodes[cur].neighbors[layer] {
                    let d = Self::cosine_dist(query, &self.nodes[nb].vec);
                    if d < cur_dist {
                        cur = nb;
                        cur_dist = d;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        (cur, cur_dist)
    }

    fn search_layer(&self, query: &[f32], ep: usize, ef: usize, layer: usize) -> Vec<(usize, f32)> {
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef * 2);
        let mut candidates: BinaryHeap<MinCandidate> = BinaryHeap::new();
        let mut results: BinaryHeap<MaxCandidate> = BinaryHeap::new();

        let d0 = Self::cosine_dist(query, &self.nodes[ep].vec);
        visited.insert(ep);
        candidates.push(MinCandidate { dist: d0, node: ep });
        results.push(MaxCandidate { dist: d0, node: ep });

        while let Some(cur) = candidates.pop() {
            let worst_dist = results.peek().map_or(f32::INFINITY, |w| w.dist);
            if cur.dist > worst_dist && results.len() >= ef {
                break;
            }
            if layer < self.nodes[cur.node].neighbors.len() {
                for &nb in &self.nodes[cur.node].neighbors[layer] {
                    if !visited.insert(nb) {
                        continue;
                    }
                    let d = Self::cosine_dist(query, &self.nodes[nb].vec);
                    let current_worst = results.peek().map_or(f32::INFINITY, |w| w.dist);
                    if d < current_worst || results.len() < ef {
                        candidates.push(MinCandidate { dist: d, node: nb });
                        results.push(MaxCandidate { dist: d, node: nb });
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }

        let mut out: Vec<(usize, f32)> = results.into_iter().map(|c| (c.node, c.dist)).collect();
        out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Search for top-`k` live vectors using HNSW traversal followed by exact `f32` cosine rerank.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(String, f32)> {
        if k == 0 || self.id_to_node.is_empty() || query.len() != self.dims {
            return Vec::new();
        }
        let Some(mut ep) = self.entry_point else {
            return Vec::new();
        };

        let q_unit = l2_normalize(query);
        let mut ep_dist = Self::cosine_dist(&q_unit, &self.nodes[ep].vec);

        for lc in (1..=self.max_level).rev() {
            let (next_ep, next_dist) = self.greedy_search_layer(&q_unit, ep, ep_dist, lc);
            ep = next_ep;
            ep_dist = next_dist;
        }

        let ef = self.ef_search.max(k.saturating_mul(2)).max(32);
        let raw_cands = self.search_layer(&q_unit, ep, ef, 0);

        // Exact f32 cosine rerank on live candidates.
        let mut scored: Vec<(String, f32)> = Vec::with_capacity(raw_cands.len());
        for (idx, _) in raw_cands {
            let node = &self.nodes[idx];
            if node.deleted {
                continue;
            }
            let sim = dot_f32_8wide(&q_unit, &node.vec).clamp(-1.0, 1.0);
            scored.push((node.id.clone(), sim));
        }

        // If heavy deletions left fewer than k live hits in beam, sweep remaining live nodes.
        if scored.len() < k && scored.len() < self.id_to_node.len() {
            let seen: HashSet<String> = scored.iter().map(|(id, _)| id.clone()).collect();
            for node in &self.nodes {
                if !node.deleted && !seen.contains(&node.id) {
                    let sim = dot_f32_8wide(&q_unit, &node.vec).clamp(-1.0, 1.0);
                    scored.push((node.id.clone(), sim));
                }
            }
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(k);
        scored
    }

    pub fn get_vector(&self, id: &str) -> Option<Vec<f32>> {
        let &idx = self.id_to_node.get(id)?;
        let node = &self.nodes[idx];
        if node.deleted {
            None
        } else {
            Some(node.vec.clone())
        }
    }

    pub fn keys_ordered(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.id_to_node.keys().cloned().collect();
        keys.sort();
        keys
    }
}

// ============================================================================
// VectorEngine Facade + `.keys` Sidecar Integrity
// ============================================================================

/// Unified vector search engine selecting [`QVecIndex`] by default and automatically
/// enabling [`HnswIndex`] above `hnsw_threshold` (default 25,000).
#[derive(Debug, Clone)]
pub struct VectorEngine {
    dims: usize,
    hnsw_threshold: usize,
    qvec: QVecIndex,
    hnsw: Option<HnswIndex>,
}

impl VectorEngine {
    pub fn new(dims: usize, hnsw_threshold: usize) -> Self {
        Self {
            dims,
            hnsw_threshold: hnsw_threshold.max(1),
            qvec: QVecIndex::new(dims),
            hnsw: None,
        }
    }

    pub fn with_default_threshold(dims: usize) -> Self {
        Self::new(dims, DEFAULT_HNSW_THRESHOLD)
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn len(&self) -> usize {
        self.qvec.len()
    }

    pub fn is_empty(&self) -> bool {
        self.qvec.is_empty()
    }

    pub fn is_hnsw_active(&self) -> bool {
        self.hnsw.is_some()
    }

    pub fn clear(&mut self) {
        self.qvec.clear();
        self.hnsw = None;
    }

    pub fn upsert(&mut self, id: String, vec: &[f32]) -> Result<(), String> {
        self.qvec.insert(id.clone(), vec)?;
        if let Some(ref mut hnsw) = self.hnsw {
            hnsw.insert(id, vec)?;
        } else if self.qvec.len() >= self.hnsw_threshold {
            self.promote_to_hnsw()?;
        }
        Ok(())
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let removed = self.qvec.remove(id);
        if let Some(ref mut hnsw) = self.hnsw {
            hnsw.remove(id);
        }
        removed
    }

    fn promote_to_hnsw(&mut self) -> Result<(), String> {
        let mut hnsw = HnswIndex::new(self.dims);
        let keys = self.qvec.keys_ordered();
        for key in keys {
            if let Some(v) = self.qvec.get_vector(&key) {
                hnsw.insert(key, &v)?;
            }
        }
        self.hnsw = Some(hnsw);
        Ok(())
    }

    pub fn compact(&mut self) {
        self.qvec.compact();
        if let Some(ref mut hnsw) = self.hnsw {
            hnsw.rebuild();
        }
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<(String, f32)> {
        if let Some(ref hnsw) = self.hnsw {
            hnsw.search(query, k)
        } else {
            self.qvec.search(query, k)
        }
    }

    pub fn get_vector(&self, id: &str) -> Option<Vec<f32>> {
        if let Some(ref hnsw) = self.hnsw {
            hnsw.get_vector(id)
        } else {
            self.qvec.get_vector(id)
        }
    }

    pub fn keys_ordered(&self) -> Vec<String> {
        self.qvec.keys_ordered()
    }

    /// Persist the `#mnema-keys\t<sha256>\t<rows>` integrity sidecar atomically.
    pub fn save_keys_sidecar(&self, path: &Path) -> Result<(), String> {
        let keys = self.keys_ordered();
        let mut body = String::new();
        for k in &keys {
            body.push_str(k);
            body.push('\n');
        }
        let digest = sha256_hex(body.as_bytes());
        let mut full = format!("{KEYS_HEADER_PREFIX}\t{digest}\t{}\n", keys.len());
        full.push_str(&body);

        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create dir for keys sidecar: {e}"))?;
        let tmp = parent.join(format!("index.keys.{}.tmp", random_hex(8)));
        {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts
                .open(&tmp)
                .map_err(|e| format!("failed to create temp keys sidecar: {e}"))?;
            f.write_all(full.as_bytes())
                .and_then(|()| f.sync_all())
                .map_err(|e| {
                    let _ = fs::remove_file(&tmp);
                    format!("failed to write temp keys sidecar: {e}")
                })?;
        }
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("failed to install keys sidecar: {e}")
        })?;
        Ok(())
    }

    /// Verify `.keys` sidecar integrity AND exact key set match with live index.
    pub fn verify_keys_sidecar(&self, path: &Path) -> Result<bool, String> {
        let Ok(disk_keys) = parse_and_verify_keys_file(path) else {
            return Ok(false);
        };
        Ok(disk_keys == self.keys_ordered())
    }

    /// Verify `.keys` sidecar against live index; if missing, corrupted, or mismatched,
    /// rebuild the vector index from `rebuild_iter` and write a fresh `.keys` sidecar.
    ///
    /// Returns `Ok(true)` if rebuilt, `Ok(false)` if already verified intact.
    pub fn verify_or_rebuild<F>(&mut self, path: &Path, rebuild_iter: F) -> Result<bool, String>
    where
        F: FnOnce() -> Vec<(String, Vec<f32>)>,
    {
        if self.verify_keys_sidecar(path)? {
            return Ok(false);
        }
        self.clear();
        for (id, vec) in rebuild_iter() {
            if vec.len() == self.dims {
                self.upsert(id, &vec)?;
            }
        }
        self.save_keys_sidecar(path)?;
        Ok(true)
    }
}

/// Standalone `.keys` sidecar integrity check (returns verified row count on success).
pub fn check_keys_file_integrity(path: &Path) -> Result<usize, String> {
    let keys = parse_and_verify_keys_file(path)?;
    Ok(keys.len())
}

fn parse_and_verify_keys_file(path: &Path) -> Result<Vec<String>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read keys sidecar '{}': {e}", path.display()))?;
    let Some((header, body)) = raw.split_once('\n') else {
        return Err("corrupt .keys sidecar: missing header newline".to_string());
    };
    let parts: Vec<&str> = header.split('\t').collect();
    if parts.len() != 3 || parts[0] != KEYS_HEADER_PREFIX {
        return Err("corrupt .keys sidecar: invalid header format".to_string());
    }
    let expected_sha = parts[1];
    let expected_rows: usize = parts[2]
        .parse()
        .map_err(|_| "corrupt .keys sidecar: invalid row count".to_string())?;

    let actual_sha = sha256_hex(body.as_bytes());
    if actual_sha != expected_sha {
        return Err(format!(
            "corrupt .keys sidecar: SHA-256 mismatch (expected {expected_sha}, got {actual_sha})"
        ));
    }

    let keys: Vec<String> = body
        .lines()
        .filter(|l| !l.is_empty())
        .map(ToString::to_string)
        .collect();
    if keys.len() != expected_rows {
        return Err(format!(
            "corrupt .keys sidecar: row count mismatch (header {expected_rows}, body {})",
            keys.len()
        ));
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_vec(seed: u64, dims: usize) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let mut out = Vec::with_capacity(dims);
        for _ in 0..dims {
            let u = (rng.next_u64() as i64) as f64 / (i64::MAX as f64);
            out.push(u as f32);
        }
        l2_normalize(&out)
    }

    #[test]
    fn qvec_quantization_accuracy_and_auto_compaction() {
        let dims = 64;
        let mut idx = QVecIndex::new(dims);
        let target = pseudo_vec(42, dims);
        idx.insert("target".to_string(), &target).unwrap();

        for i in 1..=140u64 {
            idx.insert(format!("doc-{i}"), &pseudo_vec(100 + i, dims))
                .unwrap();
        }
        assert_eq!(idx.len(), 141);

        // Search must rank target #1 with near-exact cosine (~1.0).
        let hits = idx.search(&target, 3);
        assert_eq!(hits[0].0, "target");
        assert!(hits[0].1 > 0.995, "got sim {}", hits[0].1);

        // Verify dequantized correlation > 0.999.
        let deq = idx.get_vector("target").unwrap();
        assert!(cosine_similarity(&target, &deq) > 0.999);

        // Delete > 25% of >= 128 slots -> automatic compaction triggers!
        for i in 1..=45u64 {
            assert!(idx.remove(&format!("doc-{i}")));
        }
        assert_eq!(idx.len(), 96);
        assert!(
            idx.dead_count() < 10 && idx.total_slots() <= 110,
            "expected auto-compaction: total={}, dead={}",
            idx.total_slots(),
            idx.dead_count()
        );
    }

    #[test]
    fn hnsw_recall_determinism_and_rebuild() {
        let dims = 32;
        let mut hnsw = HnswIndex::with_params(dims, 16, 32, 100);
        let mut exact = QVecIndex::new(dims);

        for i in 0..200u64 {
            let v = pseudo_vec(1000 + i, dims);
            hnsw.insert(format!("n-{i:03}"), &v).unwrap();
            exact.insert(format!("n-{i:03}"), &v).unwrap();
        }

        let mut top1_matches = 0usize;
        for q_seed in 5000..5020u64 {
            let q = pseudo_vec(q_seed, dims);
            let h_hits = hnsw.search(&q, 5);
            let e_hits = exact.search(&q, 5);
            if h_hits[0].0 == e_hits[0].0 {
                top1_matches += 1;
            }
        }
        assert!(
            top1_matches >= 18,
            "expected HNSW top-1 recall >= 90%, got {top1_matches}/20"
        );

        assert!(hnsw.remove("n-000"));
        hnsw.rebuild();
        assert_eq!(hnsw.len(), 199);
        assert!(hnsw.get_vector("n-000").is_none());
    }

    #[test]
    fn vector_engine_auto_hnsw_promotion_and_keys_sidecar() {
        let dims = 16;
        let mut engine = VectorEngine::new(dims, 20);
        assert!(!engine.is_hnsw_active());

        let mut corpus = Vec::new();
        for i in 0..25u64 {
            let id = format!("k-{i:02}");
            let v = pseudo_vec(700 + i, dims);
            engine.upsert(id.clone(), &v).unwrap();
            corpus.push((id, v));
        }
        assert!(engine.is_hnsw_active());

        let dir = std::env::temp_dir().join(format!("mnema-keys-{}", random_hex(8)));
        let keys_path = dir.join("vec.keys");
        engine.save_keys_sidecar(&keys_path).unwrap();
        assert_eq!(check_keys_file_integrity(&keys_path).unwrap(), 25);
        assert!(engine.verify_keys_sidecar(&keys_path).unwrap());

        // Not tampered -> verify_or_rebuild returns false (no rebuild).
        assert!(!engine.verify_or_rebuild(&keys_path, Vec::new).unwrap());

        // Tamper sidecar -> check fails, verify_or_rebuild heals & returns true.
        fs::write(&keys_path, "#mnema-keys\tbadhash\t25\nk-00\n").unwrap();
        assert!(check_keys_file_integrity(&keys_path).is_err());
        assert!(engine
            .verify_or_rebuild(&keys_path, || corpus.clone())
            .unwrap());
        assert!(engine.verify_keys_sidecar(&keys_path).unwrap());
        assert_eq!(engine.len(), 25);

        let _ = fs::remove_dir_all(&dir);
    }
}
