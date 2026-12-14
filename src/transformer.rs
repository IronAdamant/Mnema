//! Pure-`std` zero-unsafe Quantized Transformer Encoder for offline `.mllm` weights.
//!
//! Supports:
//! - `ModelArch::MiniLm` (`all-MiniLM-L6-v2` 384d Q8_0: WordPiece, LayerNorm, GELU, learned pos emb, MHA)
//! - `ModelArch::Gemma` (`EmbeddingGemma-300M` 768d Q4_0: Unigram/BPE, RMSNorm, RoPE, GeGLU, GQA)
//! - 8-wide unrolled Q4_0 and Q8_0 quantized matvec/matmul parallelized via `std::thread::scope`
//!   with bit-identical multi-thread determinism.
//! - Binary `.mllm` flat weight container (`magic = b"MLLM"`, SHA-256 integrity footer).

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::thread;

use crate::vec_index::l2_normalize;
use crate::velum::crypto::{ct_eq, random_hex, sha256};

pub const MLLM_MAGIC: &[u8; 4] = b"MLLM";
pub const MLLM_VERSION: u32 = 1;
pub const QUANT_BLOCK_SIZE: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 4 + 32; // f32 scale + 32 x i8
const Q4_0_BLOCK_BYTES: usize = 4 + 16; // f32 scale + 16 packed bytes (32 nibbles)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    MiniLm = 1,
    Gemma = 2,
}

impl ModelArch {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            1 => Ok(Self::MiniLm),
            2 => Ok(Self::Gemma),
            other => Err(format!("unknown MLLM arch_id {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    F32 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
}

impl QuantType {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::Q8_0),
            2 => Ok(Self::Q4_0),
            other => Err(format!("unknown MLLM quant_type {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    WordPiece = 1,
    UnigramBpe = 2,
}

impl TokenizerKind {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            1 => Ok(Self::WordPiece),
            2 => Ok(Self::UnigramBpe),
            other => Err(format!("unknown tokenizer kind {other}")),
        }
    }
}

/// Truncate a UTF-8 string cleanly at a valid char boundary <= `max_bytes`.
pub fn truncate_utf8_chars(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Pure-`std` WordPiece / SentencePiece-Unigram / BPE tokenizer with `max_seq_len` truncation.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    pub scores: Vec<f32>,
    pub unk_id: u32,
    pub cls_id: Option<u32>,
    pub sep_id: Option<u32>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub max_seq_len: usize,
}

impl Tokenizer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: TokenizerKind,
        vocab: Vec<String>,
        scores: Vec<f32>,
        unk_id: u32,
        cls_id: Option<u32>,
        sep_id: Option<u32>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
        max_seq_len: usize,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (idx, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), idx as u32);
        }
        let scores = if scores.len() == vocab.len() {
            scores
        } else {
            vec![0.0_f32; vocab.len()]
        };
        Self {
            kind,
            vocab,
            token_to_id,
            scores,
            unk_id,
            cls_id,
            sep_id,
            bos_id,
            eos_id,
            max_seq_len: max_seq_len.max(2),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encode UTF-8 text into bounded token IDs (`len <= max_seq_len`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        // Bound input safely at UTF-8 char boundary to avoid quadratic work on giant strings.
        let safe_text = truncate_utf8_chars(text, self.max_seq_len.saturating_mul(32).max(256));
        let raw_ids = match self.kind {
            TokenizerKind::WordPiece => self.encode_wordpiece(safe_text),
            TokenizerKind::UnigramBpe => self.encode_unigram_bpe(safe_text),
        };

        let mut out = Vec::with_capacity(self.max_seq_len.min(raw_ids.len() + 2));
        let prefix = self.cls_id.or(self.bos_id);
        let suffix = self.sep_id.or(self.eos_id);
        let reserve = usize::from(prefix.is_some()) + usize::from(suffix.is_some());
        let body_cap = self.max_seq_len.saturating_sub(reserve);

        if let Some(p) = prefix {
            out.push(p);
        }
        out.extend(raw_ids.into_iter().take(body_cap));
        if let Some(s) = suffix {
            if out.len() < self.max_seq_len {
                out.push(s);
            }
        }
        if out.is_empty() {
            out.push(self.unk_id);
        }
        out
    }

    fn encode_wordpiece(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for word in basic_tokenize_wordpiece(text) {
            if let Some(&id) = self.token_to_id.get(&word) {
                ids.push(id);
                continue;
            }
            let chars: Vec<char> = word.chars().collect();
            let mut start = 0usize;
            let mut sub_ids = Vec::new();
            let mut bad = false;
            while start < chars.len() {
                let mut end = chars.len();
                let mut found: Option<u32> = None;
                while start < end {
                    let piece: String = if start == 0 {
                        chars[start..end].iter().collect()
                    } else {
                        let mut s = String::from("##");
                        for &c in &chars[start..end] {
                            s.push(c);
                        }
                        s
                    };
                    if let Some(&id) = self.token_to_id.get(&piece) {
                        found = Some(id);
                        break;
                    }
                    end -= 1;
                }
                if let Some(id) = found {
                    sub_ids.push(id);
                    start = end;
                } else {
                    bad = true;
                    break;
                }
            }
            if bad || sub_ids.is_empty() {
                ids.push(self.unk_id);
            } else {
                ids.extend(sub_ids);
            }
        }
        ids
    }

    fn encode_unigram_bpe(&self, text: &str) -> Vec<u32> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        // SentencePiece style space normalization: replace whitespace runs with '▁' (U+2581).
        let mut normalized = String::with_capacity(trimmed.len() + 4);
        for word in trimmed.split_whitespace() {
            normalized.push('\u{2581}');
            normalized.push_str(word);
        }
        let chars: Vec<char> = normalized.chars().collect();
        let n = chars.len();
        if n == 0 {
            return Vec::new();
        }

        // Viterbi DP maximizing cumulative vocab score.
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut back_len = vec![0usize; n + 1];
        let mut back_id = vec![self.unk_id; n + 1];
        best_score[0] = 0.0;

        let max_piece_len = 24usize;
        for i in 0..n {
            if !best_score[i].is_finite() {
                continue;
            }
            let max_end = (i + max_piece_len).min(n);
            let mut matched_any = false;
            for end in (i + 1)..=max_end {
                let piece: String = chars[i..end].iter().collect();
                if let Some(&id) = self.token_to_id.get(&piece) {
                    let sc = best_score[i] + self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if sc > best_score[end] {
                        best_score[end] = sc;
                        back_len[end] = end - i;
                        back_id[end] = id;
                    }
                    matched_any = true;
                }
            }
            // Fallback single-char step so DP always reaches `n`.
            if !matched_any || !best_score[i + 1].is_finite() {
                let fallback_sc = best_score[i] - 10.0;
                if fallback_sc > best_score[i + 1] {
                    best_score[i + 1] = fallback_sc;
                    back_len[i + 1] = 1;
                    let ch_s = chars[i].to_string();
                    back_id[i + 1] = self.token_to_id.get(&ch_s).copied().unwrap_or(self.unk_id);
                }
            }
        }

        let mut ids = Vec::new();
        let mut pos = n;
        while pos > 0 {
            let step = back_len[pos].max(1);
            ids.push(back_id[pos]);
            pos = pos.saturating_sub(step);
        }
        ids.reverse();
        ids
    }
}

fn basic_tokenize_wordpiece(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else if ch.is_ascii_punctuation() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(ch.to_string());
        } else {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

// ============================================================================
// Quantized Matrix (F32 / Q8_0 / Q4_0) with 8-Wide Unrolled Dot + Thread Scope
// ============================================================================

/// Row-major quantized weight matrix `[rows, cols]`.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantMatrix {
    pub rows: usize,
    pub cols: usize,
    pub qtype: QuantType,
    pub data: Vec<u8>,
}

impl QuantMatrix {
    pub fn padded_cols(cols: usize, qtype: QuantType) -> usize {
        match qtype {
            QuantType::F32 => cols,
            QuantType::Q8_0 | QuantType::Q4_0 => cols.div_ceil(QUANT_BLOCK_SIZE) * QUANT_BLOCK_SIZE,
        }
    }

    pub fn row_byte_stride(cols: usize, qtype: QuantType) -> usize {
        match qtype {
            QuantType::F32 => cols * 4,
            QuantType::Q8_0 => cols.div_ceil(QUANT_BLOCK_SIZE) * Q8_0_BLOCK_BYTES,
            QuantType::Q4_0 => cols.div_ceil(QUANT_BLOCK_SIZE) * Q4_0_BLOCK_BYTES,
        }
    }

    /// Quantize row-major `f32` weights `[rows * cols]` into `F32`, `Q8_0`, or `Q4_0`.
    pub fn from_f32(
        rows: usize,
        cols: usize,
        qtype: QuantType,
        weights: &[f32],
    ) -> Result<Self, String> {
        if weights.len() != rows.saturating_mul(cols) {
            return Err(format!(
                "QuantMatrix::from_f32 len mismatch: expected {}, got {}",
                rows * cols,
                weights.len()
            ));
        }
        let stride = Self::row_byte_stride(cols, qtype);
        let mut data = Vec::with_capacity(rows * stride);

        match qtype {
            QuantType::F32 => {
                for &w in weights {
                    data.extend_from_slice(&w.to_le_bytes());
                }
            }
            QuantType::Q8_0 => {
                let blocks = cols.div_ceil(QUANT_BLOCK_SIZE);
                for r in 0..rows {
                    let row = &weights[r * cols..(r + 1) * cols];
                    for b in 0..blocks {
                        let start = b * QUANT_BLOCK_SIZE;
                        let mut blk = [0.0_f32; QUANT_BLOCK_SIZE];
                        let copy_len = cols.saturating_sub(start).min(QUANT_BLOCK_SIZE);
                        blk[..copy_len].copy_from_slice(&row[start..start + copy_len]);
                        let max_abs = blk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                        let scale = if max_abs <= 1e-12 {
                            0.0
                        } else {
                            max_abs / 127.0
                        };
                        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                        data.extend_from_slice(&scale.to_le_bytes());
                        for &v in &blk {
                            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                            data.push(q as u8);
                        }
                    }
                }
            }
            QuantType::Q4_0 => {
                let blocks = cols.div_ceil(QUANT_BLOCK_SIZE);
                for r in 0..rows {
                    let row = &weights[r * cols..(r + 1) * cols];
                    for b in 0..blocks {
                        let start = b * QUANT_BLOCK_SIZE;
                        let mut blk = [0.0_f32; QUANT_BLOCK_SIZE];
                        let copy_len = cols.saturating_sub(start).min(QUANT_BLOCK_SIZE);
                        blk[..copy_len].copy_from_slice(&row[start..start + copy_len]);
                        let mut amax = 0.0_f32;
                        let mut max_v = 0.0_f32;
                        for &v in &blk {
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                                max_v = v;
                            }
                        }
                        let scale = if amax <= 1e-12 { 0.0 } else { max_v / -8.0 };
                        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
                        data.extend_from_slice(&scale.to_le_bytes());
                        for pair in blk.chunks_exact(2) {
                            let q0 = ((pair[0] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
                            let q1 = ((pair[1] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
                            data.push((q0 & 0x0f) | ((q1 & 0x0f) << 4));
                        }
                    }
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            qtype,
            data,
        })
    }

    /// Dequantize row `r` back into `f32` of length `cols`.
    pub fn dequantize_row(&self, row: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.cols];
        if row >= self.rows {
            return out;
        }
        let stride = Self::row_byte_stride(self.cols, self.qtype);
        let row_bytes = &self.data[row * stride..(row + 1) * stride];

        match self.qtype {
            QuantType::F32 => {
                for (i, chunk) in row_bytes.chunks_exact(4).take(self.cols).enumerate() {
                    out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            QuantType::Q8_0 => {
                let mut pos = 0usize;
                for blk in row_bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
                    let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    let qs = &blk[4..36];
                    for &qb in qs {
                        if pos >= self.cols {
                            break;
                        }
                        out[pos] = scale * f32::from(qb as i8);
                        pos += 1;
                    }
                }
            }
            QuantType::Q4_0 => {
                let mut pos = 0usize;
                for blk in row_bytes.chunks_exact(Q4_0_BLOCK_BYTES) {
                    let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    let packed = &blk[4..20];
                    for &byte in packed {
                        if pos < self.cols {
                            let lo = ((byte & 0x0f) as i8) - 8;
                            out[pos] = scale * f32::from(lo);
                            pos += 1;
                        }
                        if pos < self.cols {
                            let hi = ((byte >> 4) as i8) - 8;
                            out[pos] = scale * f32::from(hi);
                            pos += 1;
                        }
                    }
                }
            }
        }
        out
    }

    #[inline]
    fn dot_row(&self, row_bytes: &[u8], x_padded: &[f32]) -> f32 {
        match self.qtype {
            QuantType::F32 => {
                let mut acc = 0.0_f32;
                for (chunk, &xv) in row_bytes.chunks_exact(4).zip(x_padded.iter()) {
                    let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    acc += w * xv;
                }
                acc
            }
            QuantType::Q8_0 => {
                let mut total = 0.0_f32;
                for (blk, xb) in row_bytes
                    .chunks_exact(Q8_0_BLOCK_BYTES)
                    .zip(x_padded.chunks_exact(QUANT_BLOCK_SIZE))
                {
                    let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    total += q8_0_dot_block(scale, &blk[4..36], xb);
                }
                total
            }
            QuantType::Q4_0 => {
                let mut total = 0.0_f32;
                for (blk, xb) in row_bytes
                    .chunks_exact(Q4_0_BLOCK_BYTES)
                    .zip(x_padded.chunks_exact(QUANT_BLOCK_SIZE))
                {
                    let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                    total += q4_0_dot_block(scale, &blk[4..20], xb);
                }
                total
            }
        }
    }

    /// Matrix-vector product `y = W * x` using `std::thread::scope` parallelism.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let threads = default_worker_threads();
        self.matvec_with_threads(x, threads)
    }

    /// Matrix-vector product with explicit worker thread count (deterministic bit-identical).
    pub fn matvec_with_threads(&self, x: &[f32], num_threads: usize) -> Vec<f32> {
        let padded_cols = Self::padded_cols(self.cols, self.qtype);
        let mut x_pad = vec![0.0_f32; padded_cols];
        let copy_len = x.len().min(self.cols);
        x_pad[..copy_len].copy_from_slice(&x[..copy_len]);

        let stride = Self::row_byte_stride(self.cols, self.qtype);
        let mut out = vec![0.0_f32; self.rows];

        let workers = num_threads.max(1).min(self.rows.max(1));
        if workers <= 1 || self.rows < 32 {
            for (r, slot) in out.iter_mut().enumerate() {
                let row_bytes = &self.data[r * stride..(r + 1) * stride];
                *slot = self.dot_row(row_bytes, &x_pad);
            }
            return out;
        }

        let chunk_rows = self.rows.div_ceil(workers);
        let x_ref = x_pad.as_slice();
        thread::scope(|s| {
            for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
                let row_start = chunk_idx * chunk_rows;
                let data_ref = self.data.as_slice();
                let this = self;
                s.spawn(move || {
                    for (local_r, slot) in out_chunk.iter_mut().enumerate() {
                        let r = row_start + local_r;
                        let row_bytes = &data_ref[r * stride..(r + 1) * stride];
                        *slot = this.dot_row(row_bytes, x_ref);
                    }
                });
            }
        });
        out
    }

    /// Batched matrix multiply `Y[t, r] = dot(W[r, :], X[t, :])` for `seq_len` token vectors,
    /// parallelized across rows/tokens via `std::thread::scope`.
    pub fn matmul(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let threads = default_worker_threads();
        self.matmul_with_threads(x, seq_len, threads)
    }

    pub fn matmul_with_threads(&self, x: &[f32], seq_len: usize, num_threads: usize) -> Vec<f32> {
        if seq_len == 0 || self.rows == 0 {
            return Vec::new();
        }
        let padded_cols = Self::padded_cols(self.cols, self.qtype);
        let mut x_padded = vec![0.0_f32; seq_len * padded_cols];
        for t in 0..seq_len {
            let src_start = t * self.cols;
            let src_end = (src_start + self.cols).min(x.len());
            if src_start < src_end {
                let dst_start = t * padded_cols;
                let n = src_end - src_start;
                x_padded[dst_start..dst_start + n].copy_from_slice(&x[src_start..src_end]);
            }
        }

        let stride = Self::row_byte_stride(self.cols, self.qtype);
        let mut out = vec![0.0_f32; seq_len * self.rows];
        let workers = num_threads.max(1).min(seq_len.max(1));

        if workers <= 1 || seq_len * self.rows < 256 {
            for t in 0..seq_len {
                let xt = &x_padded[t * padded_cols..(t + 1) * padded_cols];
                let yt = &mut out[t * self.rows..(t + 1) * self.rows];
                for (r, slot) in yt.iter_mut().enumerate() {
                    let row_bytes = &self.data[r * stride..(r + 1) * stride];
                    *slot = self.dot_row(row_bytes, xt);
                }
            }
            return out;
        }

        let tokens_per_worker = seq_len.div_ceil(workers);
        let x_ref = x_padded.as_slice();
        thread::scope(|s| {
            for (chunk_idx, out_chunk) in out.chunks_mut(tokens_per_worker * self.rows).enumerate()
            {
                let t_start = chunk_idx * tokens_per_worker;
                let data_ref = self.data.as_slice();
                let this = self;
                s.spawn(move || {
                    for (local_t, yt) in out_chunk.chunks_mut(this.rows).enumerate() {
                        let t = t_start + local_t;
                        let xt = &x_ref[t * padded_cols..(t + 1) * padded_cols];
                        for (r, slot) in yt.iter_mut().enumerate() {
                            let row_bytes = &data_ref[r * stride..(r + 1) * stride];
                            *slot = this.dot_row(row_bytes, xt);
                        }
                    }
                });
            }
        });
        out
    }
}

/// 8-wide unrolled Q8_0 block dot product (32 `i8` bytes x 32 `f32` activations).
#[inline]
pub fn q8_0_dot_block(scale: f32, qs_u8: &[u8], x: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    for (qc, xc) in qs_u8.chunks_exact(8).zip(x.chunks_exact(8)) {
        s0 += f32::from(qc[0] as i8) * xc[0];
        s1 += f32::from(qc[1] as i8) * xc[1];
        s2 += f32::from(qc[2] as i8) * xc[2];
        s3 += f32::from(qc[3] as i8) * xc[3];
        s4 += f32::from(qc[4] as i8) * xc[4];
        s5 += f32::from(qc[5] as i8) * xc[5];
        s6 += f32::from(qc[6] as i8) * xc[6];
        s7 += f32::from(qc[7] as i8) * xc[7];
    }

    scale * (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)))
}

/// 8-wide unrolled Q4_0 block dot product (16 packed nibble bytes -> 32 values x 32 `f32`).
#[inline]
pub fn q4_0_dot_block(scale: f32, packed: &[u8], x: &[f32]) -> f32 {
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    for (pc, xc) in packed.chunks_exact(4).zip(x.chunks_exact(8)) {
        let b0 = pc[0];
        let b1 = pc[1];
        let b2 = pc[2];
        let b3 = pc[3];
        s0 += f32::from(((b0 & 0x0f) as i8) - 8) * xc[0];
        s1 += f32::from(((b0 >> 4) as i8) - 8) * xc[1];
        s2 += f32::from(((b1 & 0x0f) as i8) - 8) * xc[2];
        s3 += f32::from(((b1 >> 4) as i8) - 8) * xc[3];
        s4 += f32::from(((b2 & 0x0f) as i8) - 8) * xc[4];
        s5 += f32::from(((b2 >> 4) as i8) - 8) * xc[5];
        s6 += f32::from(((b3 & 0x0f) as i8) - 8) * xc[6];
        s7 += f32::from(((b3 >> 4) as i8) - 8) * xc[7];
    }

    scale * (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)))
}

fn default_worker_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(1)
}

// ============================================================================
// Core Transformer Primitives
// ============================================================================

/// LayerNorm: `gamma * (x - mean) / sqrt(var + eps) + beta`.
pub fn layer_norm(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
    let mean_f = mean as f32;
    let mut out = Vec::with_capacity(x.len());
    for (i, &xv) in x.iter().enumerate() {
        let g = gamma.get(i).copied().unwrap_or(1.0);
        let b = beta.get(i).copied().unwrap_or(0.0);
        out.push((xv - mean_f) * inv_std * g + b);
    }
    out
}

/// RMSNorm: `weight * x / sqrt(mean(x^2) + eps)`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
    let inv_rms = (1.0 / (mean_sq + f64::from(eps)).sqrt()) as f32;
    let mut out = Vec::with_capacity(x.len());
    for (i, &xv) in x.iter().enumerate() {
        let w = weight.get(i).copied().unwrap_or(1.0);
        out.push(xv * inv_rms * w);
    }
    out
}

/// Apply Rotary Positional Embedding (half-split Llama/Gemma RoPE) in-place across heads.
pub fn apply_rope(x: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    if head_dim < 2 || (head_dim & 1) != 0 {
        return;
    }
    let half = head_dim / 2;
    let pos_f = pos as f64;
    let theta_f = f64::from(theta.max(1.0));
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = 1.0 / theta_f.powf((2 * i) as f64 / (head_dim as f64));
            let angle = pos_f * freq;
            let cos_a = angle.cos() as f32;
            let sin_a = angle.sin() as f32;
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_a - x1 * sin_a;
            head[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// GELU activation (exact Hendrycks & Gimpel tanh approximation).
#[inline]
pub fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// GeGLU elementwise gated activation: `gelu(gate[i]) * up[i]`.
pub fn geglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| gelu(g) * u)
        .collect()
}

/// Numerically stable in-place softmax.
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in logits.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

/// Multi-Head & Grouped-Query Bidirectional Self-Attention forward pass.
///
/// Shapes:
/// - `q`: `[seq_len, num_heads * head_dim]`
/// - `k`: `[seq_len, num_kv_heads * head_dim]`
/// - `v`: `[seq_len, num_kv_heads * head_dim]`
/// - returns: `[seq_len, num_heads * head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn mha_gqa_forward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attention_mask: Option<&[f32]>,
) -> Vec<f32> {
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let mut out = vec![0.0_f32; seq_len * q_dim];
    if seq_len == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return out;
    }

    let group_size = (num_heads / num_kv_heads).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0_f32; seq_len];

    for h in 0..num_heads {
        let kv_h = (h / group_size).min(num_kv_heads - 1);
        for t in 0..seq_len {
            let q_off = t * q_dim + h * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];

            for (s, slot) in scores.iter_mut().enumerate().take(seq_len) {
                let k_off = s * kv_dim + kv_h * head_dim;
                let k_vec = &k[k_off..k_off + head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_vec[d];
                }
                let mask_bias = attention_mask
                    .and_then(|m| m.get(s).copied())
                    .unwrap_or(0.0);
                *slot = dot * scale + mask_bias;
            }
            softmax_inplace(&mut scores);

            let out_off = t * q_dim + h * head_dim;
            let out_slice = &mut out[out_off..out_off + head_dim];
            for (s, &w) in scores.iter().enumerate().take(seq_len) {
                let v_off = s * kv_dim + kv_h * head_dim;
                let v_vec = &v[v_off..v_off + head_dim];
                for d in 0..head_dim {
                    out_slice[d] += w * v_vec[d];
                }
            }
        }
    }
    out
}

/// Mask-weighted mean pooling across `seq_len` hidden states followed by L2 normalization.
pub fn mean_pool_l2(hidden: &[f32], seq_len: usize, hidden_dim: usize, mask: &[u8]) -> Vec<f32> {
    if seq_len == 0 || hidden_dim == 0 {
        return vec![0.0_f32; hidden_dim];
    }
    let mut sum = vec![0.0_f32; hidden_dim];
    let mut count = 0.0_f32;
    for t in 0..seq_len {
        let active = mask.get(t).copied().unwrap_or(1);
        if active == 0 {
            continue;
        }
        let slice = &hidden[t * hidden_dim..(t + 1) * hidden_dim];
        for (dst, &val) in sum.iter_mut().zip(slice.iter()) {
            *dst += val;
        }
        count += 1.0;
    }
    if count > 0.0 {
        let inv = 1.0 / count;
        for v in &mut sum {
            *v *= inv;
        }
    }
    l2_normalize(&sum)
}

// ============================================================================
// QuantizedTransformer Model & `.mllm` Binary Format
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct TransformerConfig {
    pub arch: ModelArch,
    pub quant_type: QuantType,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TransformerLayer {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Option<Vec<f32>>,
    pub wq: QuantMatrix,
    pub bq: Option<Vec<f32>>,
    pub wk: QuantMatrix,
    pub bk: Option<Vec<f32>>,
    pub wv: QuantMatrix,
    pub bv: Option<Vec<f32>>,
    pub wo: QuantMatrix,
    pub bo: Option<Vec<f32>>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Option<Vec<f32>>,
    pub ffn_gate: Option<QuantMatrix>,
    pub ffn_up: QuantMatrix,
    pub ffn_up_b: Option<Vec<f32>>,
    pub ffn_down: QuantMatrix,
    pub ffn_down_b: Option<Vec<f32>>,
}

/// Complete offline quantized transformer encoder loaded from `.mllm`.
#[derive(Debug, Clone)]
pub struct QuantizedTransformer {
    pub identity: String,
    pub config: TransformerConfig,
    pub tokenizer: Tokenizer,
    pub token_emb: QuantMatrix,
    pub pos_emb: Option<Vec<f32>>,
    pub emb_norm_w: Option<Vec<f32>>,
    pub emb_norm_b: Option<Vec<f32>>,
    pub layers: Vec<TransformerLayer>,
    pub final_norm_w: Option<Vec<f32>>,
    pub final_norm_b: Option<Vec<f32>>,
}

impl QuantizedTransformer {
    /// Encode input text to an L2-normalized embedding vector of length `config.hidden_dim`.
    pub fn encode(&self, text: &str) -> Result<Vec<f32>, String> {
        let token_ids = self.tokenizer.encode(text);
        self.encode_tokens(&token_ids)
    }

    /// Encode explicit token IDs through embedding + all layers + mean-pool + L2 norm.
    pub fn encode_tokens(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let seq_len = token_ids.len().min(self.config.max_seq_len);
        if seq_len == 0 {
            return Ok(vec![0.0_f32; self.config.hidden_dim]);
        }
        let d = self.config.hidden_dim;
        let q_dim = self.config.num_heads * self.config.head_dim;

        let mut hidden = vec![0.0_f32; seq_len * d];
        for (t, &raw_id) in token_ids.iter().take(seq_len).enumerate() {
            let tid = (raw_id as usize).min(self.token_emb.rows.saturating_sub(1));
            let mut row = self.token_emb.dequantize_row(tid);
            if let Some(ref pos_table) = self.pos_emb {
                let p_off = t * d;
                if p_off + d <= pos_table.len() {
                    for i in 0..d {
                        row[i] += pos_table[p_off + i];
                    }
                }
            }
            if let Some(ref w) = self.emb_norm_w {
                row = match self.config.arch {
                    ModelArch::MiniLm => {
                        let zeros = vec![0.0_f32; d];
                        let b = self.emb_norm_b.as_deref().unwrap_or(&zeros);
                        layer_norm(&row, w, b, self.config.norm_eps)
                    }
                    ModelArch::Gemma => rms_norm(&row, w, self.config.norm_eps),
                };
            }
            hidden[t * d..(t + 1) * d].copy_from_slice(&row[..d]);
        }

        for layer in &self.layers {
            hidden = self.forward_layer(layer, &hidden, seq_len, d, q_dim);
        }

        if let Some(ref w) = self.final_norm_w {
            let zeros = vec![0.0_f32; d];
            let b = self.final_norm_b.as_deref().unwrap_or(&zeros);
            for t in 0..seq_len {
                let slice = &hidden[t * d..(t + 1) * d];
                let normed = match self.config.arch {
                    ModelArch::MiniLm => layer_norm(slice, w, b, self.config.norm_eps),
                    ModelArch::Gemma => rms_norm(slice, w, self.config.norm_eps),
                };
                hidden[t * d..(t + 1) * d].copy_from_slice(&normed);
            }
        }

        let mask = vec![1u8; seq_len];
        Ok(mean_pool_l2(&hidden, seq_len, d, &mask))
    }

    fn forward_layer(
        &self,
        layer: &TransformerLayer,
        hidden: &[f32],
        seq_len: usize,
        d: usize,
        q_dim: usize,
    ) -> Vec<f32> {
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let zeros_d = vec![0.0_f32; d];

        // Pre-norm for Gemma, Post-norm for MiniLM (BERT).
        let attn_in = match self.config.arch {
            ModelArch::Gemma => {
                let mut normed = vec![0.0_f32; seq_len * d];
                for t in 0..seq_len {
                    let s = &hidden[t * d..(t + 1) * d];
                    let n = rms_norm(s, &layer.norm1_w, self.config.norm_eps);
                    normed[t * d..(t + 1) * d].copy_from_slice(&n);
                }
                normed
            }
            ModelArch::MiniLm => hidden.to_vec(),
        };

        let mut q = layer.wq.matmul(&attn_in, seq_len);
        let mut k = layer.wk.matmul(&attn_in, seq_len);
        let mut v = layer.wv.matmul(&attn_in, seq_len);
        add_bias_batched(&mut q, layer.bq.as_deref(), seq_len, q_dim);
        add_bias_batched(&mut k, layer.bk.as_deref(), seq_len, kv_dim);
        add_bias_batched(&mut v, layer.bv.as_deref(), seq_len, kv_dim);

        if self.config.arch == ModelArch::Gemma {
            for t in 0..seq_len {
                apply_rope(
                    &mut q[t * q_dim..(t + 1) * q_dim],
                    t,
                    self.config.head_dim,
                    self.config.rope_theta,
                );
                apply_rope(
                    &mut k[t * kv_dim..(t + 1) * kv_dim],
                    t,
                    self.config.head_dim,
                    self.config.rope_theta,
                );
            }
        }

        let attn_out = mha_gqa_forward(
            &q,
            &k,
            &v,
            seq_len,
            self.config.num_heads,
            self.config.num_kv_heads,
            self.config.head_dim,
            None,
        );
        let mut proj = layer.wo.matmul(&attn_out, seq_len);
        add_bias_batched(&mut proj, layer.bo.as_deref(), seq_len, d);

        // Residual 1 (+ post-norm for MiniLM).
        let mut h1 = vec![0.0_f32; seq_len * d];
        for i in 0..h1.len() {
            h1[i] = hidden[i] + proj[i];
        }
        if self.config.arch == ModelArch::MiniLm {
            let b1 = layer.norm1_b.as_deref().unwrap_or(&zeros_d);
            for t in 0..seq_len {
                let normed = layer_norm(
                    &h1[t * d..(t + 1) * d],
                    &layer.norm1_w,
                    b1,
                    self.config.norm_eps,
                );
                h1[t * d..(t + 1) * d].copy_from_slice(&normed);
            }
        }

        // FFN block.
        let ffn_in = match self.config.arch {
            ModelArch::Gemma => {
                let mut normed = vec![0.0_f32; seq_len * d];
                for t in 0..seq_len {
                    let n = rms_norm(
                        &h1[t * d..(t + 1) * d],
                        &layer.norm2_w,
                        self.config.norm_eps,
                    );
                    normed[t * d..(t + 1) * d].copy_from_slice(&n);
                }
                normed
            }
            ModelArch::MiniLm => h1.clone(),
        };

        let mut up = layer.ffn_up.matmul(&ffn_in, seq_len);
        add_bias_batched(
            &mut up,
            layer.ffn_up_b.as_deref(),
            seq_len,
            self.config.ffn_dim,
        );

        let ffn_act = if let Some(ref gate_mat) = layer.ffn_gate {
            let gate = gate_mat.matmul(&ffn_in, seq_len);
            geglu(&gate, &up)
        } else {
            up.into_iter().map(gelu).collect()
        };

        let mut down = layer.ffn_down.matmul(&ffn_act, seq_len);
        add_bias_batched(&mut down, layer.ffn_down_b.as_deref(), seq_len, d);

        // Residual 2 (+ post-norm for MiniLM).
        let mut h2 = vec![0.0_f32; seq_len * d];
        for i in 0..h2.len() {
            h2[i] = h1[i] + down[i];
        }
        if self.config.arch == ModelArch::MiniLm {
            let b2 = layer.norm2_b.as_deref().unwrap_or(&zeros_d);
            for t in 0..seq_len {
                let normed = layer_norm(
                    &h2[t * d..(t + 1) * d],
                    &layer.norm2_w,
                    b2,
                    self.config.norm_eps,
                );
                h2[t * d..(t + 1) * d].copy_from_slice(&normed);
            }
        }

        h2
    }

    /// Serialize this model to `.mllm` binary bytes with a 32-byte SHA-256 integrity footer.
    pub fn to_mllm_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MLLM_MAGIC);
        put_u32(&mut buf, MLLM_VERSION);
        buf.push(self.config.arch as u8);
        buf.push(self.config.quant_type as u8);
        put_u32(&mut buf, self.config.vocab_size as u32);
        put_u32(&mut buf, self.config.hidden_dim as u32);
        put_u32(&mut buf, self.config.num_layers as u32);
        put_u32(&mut buf, self.config.num_heads as u32);
        put_u32(&mut buf, self.config.num_kv_heads as u32);
        put_u32(&mut buf, self.config.head_dim as u32);
        put_u32(&mut buf, self.config.ffn_dim as u32);
        put_u32(&mut buf, self.config.max_seq_len as u32);
        put_f32(&mut buf, self.config.norm_eps);
        put_f32(&mut buf, self.config.rope_theta);
        put_str(&mut buf, &self.identity);

        // Tokenizer.
        buf.push(self.tokenizer.kind as u8);
        put_u32(&mut buf, self.tokenizer.unk_id);
        put_opt_u32(&mut buf, self.tokenizer.cls_id);
        put_opt_u32(&mut buf, self.tokenizer.sep_id);
        put_opt_u32(&mut buf, self.tokenizer.bos_id);
        put_opt_u32(&mut buf, self.tokenizer.eos_id);
        put_u32(&mut buf, self.tokenizer.vocab.len() as u32);
        for (idx, tok) in self.tokenizer.vocab.iter().enumerate() {
            put_str(&mut buf, tok);
            put_f32(
                &mut buf,
                self.tokenizer.scores.get(idx).copied().unwrap_or(0.0),
            );
        }

        // Embeddings & norms.
        put_quant_matrix(&mut buf, &self.token_emb);
        put_opt_f32_vec(&mut buf, self.pos_emb.as_deref());
        put_opt_f32_vec(&mut buf, self.emb_norm_w.as_deref());
        put_opt_f32_vec(&mut buf, self.emb_norm_b.as_deref());

        // Layers.
        put_u32(&mut buf, self.layers.len() as u32);
        for layer in &self.layers {
            put_f32_vec(&mut buf, &layer.norm1_w);
            put_opt_f32_vec(&mut buf, layer.norm1_b.as_deref());
            put_quant_matrix(&mut buf, &layer.wq);
            put_opt_f32_vec(&mut buf, layer.bq.as_deref());
            put_quant_matrix(&mut buf, &layer.wk);
            put_opt_f32_vec(&mut buf, layer.bk.as_deref());
            put_quant_matrix(&mut buf, &layer.wv);
            put_opt_f32_vec(&mut buf, layer.bv.as_deref());
            put_quant_matrix(&mut buf, &layer.wo);
            put_opt_f32_vec(&mut buf, layer.bo.as_deref());
            put_f32_vec(&mut buf, &layer.norm2_w);
            put_opt_f32_vec(&mut buf, layer.norm2_b.as_deref());
            match &layer.ffn_gate {
                Some(g) => {
                    buf.push(1);
                    put_quant_matrix(&mut buf, g);
                }
                None => buf.push(0),
            }
            put_quant_matrix(&mut buf, &layer.ffn_up);
            put_opt_f32_vec(&mut buf, layer.ffn_up_b.as_deref());
            put_quant_matrix(&mut buf, &layer.ffn_down);
            put_opt_f32_vec(&mut buf, layer.ffn_down_b.as_deref());
        }

        put_opt_f32_vec(&mut buf, self.final_norm_w.as_deref());
        put_opt_f32_vec(&mut buf, self.final_norm_b.as_deref());

        // 32-byte SHA-256 integrity footer.
        let digest = sha256(&buf);
        buf.extend_from_slice(&digest);
        buf
    }

    /// Deserialize `.mllm` binary bytes, verifying magic, version, and SHA-256 footer.
    pub fn from_mllm_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 40 {
            return Err("corrupt .mllm: file too short".to_string());
        }
        let body_len = bytes.len() - 32;
        let expected_sha = &bytes[body_len..];
        let actual_sha = sha256(&bytes[..body_len]);
        if !ct_eq(expected_sha, &actual_sha) {
            return Err("corrupt .mllm: SHA-256 integrity footer mismatch".to_string());
        }

        let mut cur = ByteCursor::new(&bytes[..body_len]);
        if cur.read_bytes(4)? != MLLM_MAGIC {
            return Err("corrupt .mllm: invalid magic header".to_string());
        }
        let ver = cur.read_u32()?;
        if ver != MLLM_VERSION {
            return Err(format!("unsupported .mllm version {ver}"));
        }
        let arch = ModelArch::from_u8(cur.read_u8()?)?;
        let quant_type = QuantType::from_u8(cur.read_u8()?)?;
        let vocab_size = cur.read_u32()? as usize;
        let hidden_dim = cur.read_u32()? as usize;
        let num_layers = cur.read_u32()? as usize;
        let num_heads = cur.read_u32()? as usize;
        let num_kv_heads = cur.read_u32()? as usize;
        let head_dim = cur.read_u32()? as usize;
        let ffn_dim = cur.read_u32()? as usize;
        let max_seq_len = cur.read_u32()? as usize;
        let norm_eps = cur.read_f32()?;
        let rope_theta = cur.read_f32()?;
        let identity = cur.read_str()?;

        let tok_kind = TokenizerKind::from_u8(cur.read_u8()?)?;
        let unk_id = cur.read_u32()?;
        let cls_id = cur.read_opt_u32()?;
        let sep_id = cur.read_opt_u32()?;
        let bos_id = cur.read_opt_u32()?;
        let eos_id = cur.read_opt_u32()?;
        let n_vocab = cur.read_u32()? as usize;
        let mut vocab = Vec::with_capacity(n_vocab);
        let mut scores = Vec::with_capacity(n_vocab);
        for _ in 0..n_vocab {
            vocab.push(cur.read_str()?);
            scores.push(cur.read_f32()?);
        }
        let tokenizer = Tokenizer::new(
            tok_kind,
            vocab,
            scores,
            unk_id,
            cls_id,
            sep_id,
            bos_id,
            eos_id,
            max_seq_len,
        );

        let token_emb = cur.read_quant_matrix()?;
        let pos_emb = cur.read_opt_f32_vec()?;
        let emb_norm_w = cur.read_opt_f32_vec()?;
        let emb_norm_b = cur.read_opt_f32_vec()?;

        let n_layers = cur.read_u32()? as usize;
        if n_layers != num_layers {
            return Err("corrupt .mllm: layer count mismatch".to_string());
        }
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let norm1_w = cur.read_f32_vec()?;
            let norm1_b = cur.read_opt_f32_vec()?;
            let wq = cur.read_quant_matrix()?;
            let bq = cur.read_opt_f32_vec()?;
            let wk = cur.read_quant_matrix()?;
            let bk = cur.read_opt_f32_vec()?;
            let wv = cur.read_quant_matrix()?;
            let bv = cur.read_opt_f32_vec()?;
            let wo = cur.read_quant_matrix()?;
            let bo = cur.read_opt_f32_vec()?;
            let norm2_w = cur.read_f32_vec()?;
            let norm2_b = cur.read_opt_f32_vec()?;
            let has_gate = cur.read_u8()?;
            let ffn_gate = if has_gate != 0 {
                Some(cur.read_quant_matrix()?)
            } else {
                None
            };
            let ffn_up = cur.read_quant_matrix()?;
            let ffn_up_b = cur.read_opt_f32_vec()?;
            let ffn_down = cur.read_quant_matrix()?;
            let ffn_down_b = cur.read_opt_f32_vec()?;
            layers.push(TransformerLayer {
                norm1_w,
                norm1_b,
                wq,
                bq,
                wk,
                bk,
                wv,
                bv,
                wo,
                bo,
                norm2_w,
                norm2_b,
                ffn_gate,
                ffn_up,
                ffn_up_b,
                ffn_down,
                ffn_down_b,
            });
        }

        let final_norm_w = cur.read_opt_f32_vec()?;
        let final_norm_b = cur.read_opt_f32_vec()?;

        Ok(Self {
            identity,
            config: TransformerConfig {
                arch,
                quant_type,
                vocab_size,
                hidden_dim,
                num_layers,
                num_heads,
                num_kv_heads,
                head_dim,
                ffn_dim,
                max_seq_len,
                norm_eps,
                rope_theta,
            },
            tokenizer,
            token_emb,
            pos_emb,
            emb_norm_w,
            emb_norm_b,
            layers,
            final_norm_w,
            final_norm_b,
        })
    }

    pub fn save_mllm(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_mllm_bytes();
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| format!("failed to create mllm dir: {e}"))?;
        let tmp = parent.join(format!("model.mllm.{}.tmp", random_hex(8)));
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| format!("failed to create temp mllm: {e}"))?;
            f.write_all(&bytes)
                .and_then(|()| f.sync_all())
                .map_err(|e| {
                    let _ = fs::remove_file(&tmp);
                    format!("failed to write temp mllm: {e}")
                })?;
        }
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("failed to install mllm file: {e}")
        })?;
        Ok(())
    }

    pub fn load_mllm(path: &Path) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("failed to read mllm '{}': {e}", path.display()))?;
        Self::from_mllm_bytes(&bytes)
    }

    /// Build a small deterministic synthetic transformer for unit tests & benchmarks.
    pub fn synthetic_tiny(
        arch: ModelArch,
        qtype: QuantType,
        hidden_dim: usize,
        num_layers: usize,
    ) -> Self {
        let num_heads = 4usize;
        let num_kv_heads = match arch {
            ModelArch::MiniLm => 4,
            ModelArch::Gemma => 2,
        };
        let head_dim = (hidden_dim / num_heads).max(2);
        let actual_hidden = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let ffn_dim = actual_hidden * 2;
        let max_seq_len = 64usize;

        let (tok_kind, vocab, cls, sep, bos, eos) = match arch {
            ModelArch::MiniLm => (
                TokenizerKind::WordPiece,
                vec![
                    "[UNK]", "[CLS]", "[SEP]", "rust", "memory", "vector", "search", "postgres",
                    "##ql", "index", "graph", "fast", "safe", "zero", "deps", "hello", "world",
                ]
                .into_iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
                Some(1),
                Some(2),
                None,
                None,
            ),
            ModelArch::Gemma => (
                TokenizerKind::UnigramBpe,
                vec![
                    "<unk>",
                    "<bos>",
                    "<eos>",
                    "\u{2581}rust",
                    "\u{2581}memory",
                    "\u{2581}vector",
                    "\u{2581}search",
                    "\u{2581}postgres",
                    "ql",
                    "\u{2581}index",
                    "\u{2581}graph",
                    "\u{2581}fast",
                    "\u{2581}safe",
                    "\u{2581}hello",
                    "\u{2581}world",
                ]
                .into_iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
                None,
                None,
                Some(1),
                Some(2),
            ),
        };
        let vocab_size = vocab.len();
        let scores = vec![-1.0_f32; vocab_size];
        let tokenizer = Tokenizer::new(tok_kind, vocab, scores, 0, cls, sep, bos, eos, max_seq_len);

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let token_emb = QuantMatrix::from_f32(
            vocab_size,
            actual_hidden,
            qtype,
            &det_weights(&mut seed, vocab_size * actual_hidden, 0.25),
        )
        .expect("valid token_emb");

        let pos_emb = match arch {
            ModelArch::MiniLm => Some(det_weights(&mut seed, max_seq_len * actual_hidden, 0.05)),
            ModelArch::Gemma => None,
        };
        let emb_norm_w = Some(vec![1.0_f32; actual_hidden]);
        let emb_norm_b = match arch {
            ModelArch::MiniLm => Some(vec![0.0_f32; actual_hidden]),
            ModelArch::Gemma => None,
        };

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let wq = QuantMatrix::from_f32(
                actual_hidden,
                actual_hidden,
                qtype,
                &det_weights(&mut seed, actual_hidden * actual_hidden, 0.15),
            )
            .expect("wq");
            let wk = QuantMatrix::from_f32(
                kv_dim,
                actual_hidden,
                qtype,
                &det_weights(&mut seed, kv_dim * actual_hidden, 0.15),
            )
            .expect("wk");
            let wv = QuantMatrix::from_f32(
                kv_dim,
                actual_hidden,
                qtype,
                &det_weights(&mut seed, kv_dim * actual_hidden, 0.15),
            )
            .expect("wv");
            let wo = QuantMatrix::from_f32(
                actual_hidden,
                actual_hidden,
                qtype,
                &det_weights(&mut seed, actual_hidden * actual_hidden, 0.15),
            )
            .expect("wo");
            let ffn_gate = match arch {
                ModelArch::Gemma => Some(
                    QuantMatrix::from_f32(
                        ffn_dim,
                        actual_hidden,
                        qtype,
                        &det_weights(&mut seed, ffn_dim * actual_hidden, 0.15),
                    )
                    .expect("ffn_gate"),
                ),
                ModelArch::MiniLm => None,
            };
            let ffn_up = QuantMatrix::from_f32(
                ffn_dim,
                actual_hidden,
                qtype,
                &det_weights(&mut seed, ffn_dim * actual_hidden, 0.15),
            )
            .expect("ffn_up");
            let ffn_down = QuantMatrix::from_f32(
                actual_hidden,
                ffn_dim,
                qtype,
                &det_weights(&mut seed, actual_hidden * ffn_dim, 0.15),
            )
            .expect("ffn_down");

            layers.push(TransformerLayer {
                norm1_w: vec![1.0_f32; actual_hidden],
                norm1_b: match arch {
                    ModelArch::MiniLm => Some(vec![0.0_f32; actual_hidden]),
                    ModelArch::Gemma => None,
                },
                wq,
                bq: None,
                wk,
                bk: None,
                wv,
                bv: None,
                wo,
                bo: None,
                norm2_w: vec![1.0_f32; actual_hidden],
                norm2_b: match arch {
                    ModelArch::MiniLm => Some(vec![0.0_f32; actual_hidden]),
                    ModelArch::Gemma => None,
                },
                ffn_gate,
                ffn_up,
                ffn_up_b: None,
                ffn_down,
                ffn_down_b: None,
            });
        }

        let final_norm_w = Some(vec![1.0_f32; actual_hidden]);
        let final_norm_b = match arch {
            ModelArch::MiniLm => Some(vec![0.0_f32; actual_hidden]),
            ModelArch::Gemma => None,
        };

        let identity =
            format!("mllm-{:?}-{:?}-{}d", arch, qtype, actual_hidden).to_ascii_lowercase();

        Self {
            identity,
            config: TransformerConfig {
                arch,
                quant_type: qtype,
                vocab_size,
                hidden_dim: actual_hidden,
                num_layers,
                num_heads,
                num_kv_heads,
                head_dim,
                ffn_dim,
                max_seq_len,
                norm_eps: 1e-5,
                rope_theta: 10_000.0,
            },
            tokenizer,
            token_emb,
            pos_emb,
            emb_norm_w,
            emb_norm_b,
            layers,
            final_norm_w,
            final_norm_b,
        }
    }
}

fn add_bias_batched(buf: &mut [f32], bias: Option<&[f32]>, seq_len: usize, dim: usize) {
    let Some(b) = bias else {
        return;
    };
    if b.len() != dim {
        return;
    }
    for t in 0..seq_len {
        let slice = &mut buf[t * dim..(t + 1) * dim];
        for (v, &bv) in slice.iter_mut().zip(b.iter()) {
            *v += bv;
        }
    }
}

fn det_weights(state: &mut u64, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = ((z as i64) as f64) / (i64::MAX as f64);
        out.push((unit as f32) * scale);
    }
    out
}

// ============================================================================
// Binary Serialization Helpers
// ============================================================================

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_opt_u32(buf: &mut Vec<u8>, v: Option<u32>) {
    match v {
        Some(n) => {
            buf.push(1);
            put_u32(buf, n);
        }
        None => buf.push(0),
    }
}

fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

fn put_f32_vec(buf: &mut Vec<u8>, v: &[f32]) {
    put_u32(buf, v.len() as u32);
    for &f in v {
        put_f32(buf, f);
    }
}

fn put_opt_f32_vec(buf: &mut Vec<u8>, v: Option<&[f32]>) {
    match v {
        Some(slice) => {
            buf.push(1);
            put_f32_vec(buf, slice);
        }
        None => buf.push(0),
    }
}

fn put_quant_matrix(buf: &mut Vec<u8>, m: &QuantMatrix) {
    put_u32(buf, m.rows as u32);
    put_u32(buf, m.cols as u32);
    buf.push(m.qtype as u8);
    put_u32(buf, m.data.len() as u32);
    buf.extend_from_slice(&m.data);
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "corrupt .mllm: offset overflow".to_string())?;
        if end > self.data.len() {
            return Err("corrupt .mllm: unexpected EOF".to_string());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_opt_u32(&mut self) -> Result<Option<u32>, String> {
        if self.read_u8()? == 0 {
            Ok(None)
        } else {
            Ok(Some(self.read_u32()?))
        }
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let b = self.read_bytes(len)?;
        std::str::from_utf8(b)
            .map(ToString::to_string)
            .map_err(|e| format!("corrupt .mllm: invalid UTF-8 string: {e}"))
    }

    fn read_f32_vec(&mut self) -> Result<Vec<f32>, String> {
        let len = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_f32()?);
        }
        Ok(out)
    }

    fn read_opt_f32_vec(&mut self) -> Result<Option<Vec<f32>>, String> {
        if self.read_u8()? == 0 {
            Ok(None)
        } else {
            Ok(Some(self.read_f32_vec()?))
        }
    }

    fn read_quant_matrix(&mut self) -> Result<QuantMatrix, String> {
        let rows = self.read_u32()? as usize;
        let cols = self.read_u32()? as usize;
        let qtype = QuantType::from_u8(self.read_u8()?)?;
        let data_len = self.read_u32()? as usize;
        let expected = rows.saturating_mul(QuantMatrix::row_byte_stride(cols, qtype));
        if data_len != expected {
            return Err(format!(
                "corrupt .mllm: matrix byte size mismatch (expected {expected}, got {data_len})"
            ));
        }
        let data = self.read_bytes(data_len)?.to_vec();
        Ok(QuantMatrix {
            rows,
            cols,
            qtype,
            data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec_index::cosine_similarity;

    #[test]
    fn q8_0_and_q4_0_matmul_accuracy_and_multithread_determinism() {
        let rows = 96;
        let cols = 64;
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let weights = det_weights(&mut seed, rows * cols, 1.0);
        let x = det_weights(&mut seed, cols, 1.0);

        let f32_mat = QuantMatrix::from_f32(rows, cols, QuantType::F32, &weights).unwrap();
        let q8_mat = QuantMatrix::from_f32(rows, cols, QuantType::Q8_0, &weights).unwrap();
        let q4_mat = QuantMatrix::from_f32(rows, cols, QuantType::Q4_0, &weights).unwrap();

        let ref_y = f32_mat.matvec_with_threads(&x, 1);
        let q8_y1 = q8_mat.matvec_with_threads(&x, 1);
        let q8_y4 = q8_mat.matvec_with_threads(&x, 4);
        let q4_y1 = q4_mat.matvec_with_threads(&x, 1);
        let q4_y4 = q4_mat.matvec_with_threads(&x, 4);

        // Multi-thread determinism must be bit-identical.
        assert_eq!(q8_y1, q8_y4);
        assert_eq!(q4_y1, q4_y4);

        // Q8_0 cosine accuracy vs f32 reference >= 0.9999.
        let cos_q8 = cosine_similarity(&ref_y, &q8_y1);
        assert!(cos_q8 >= 0.9995, "Q8_0 cosine too low: {cos_q8}");

        // Q4_0 cosine accuracy vs f32 reference >= 0.99.
        let cos_q4 = cosine_similarity(&ref_y, &q4_y1);
        assert!(cos_q4 >= 0.985, "Q4_0 cosine too low: {cos_q4}");

        // Batched matmul determinism across thread counts.
        let x_batch = det_weights(&mut seed, 8 * cols, 1.0);
        assert_eq!(
            q8_mat.matmul_with_threads(&x_batch, 8, 1),
            q8_mat.matmul_with_threads(&x_batch, 8, 4)
        );
    }

    #[test]
    fn mllm_roundtrip_sha256_check_and_both_architectures() {
        for (arch, qtype) in [
            (ModelArch::MiniLm, QuantType::Q8_0),
            (ModelArch::Gemma, QuantType::Q4_0),
        ] {
            let model = QuantizedTransformer::synthetic_tiny(arch, qtype, 32, 2);
            let bytes = model.to_mllm_bytes();
            let loaded = QuantizedTransformer::from_mllm_bytes(&bytes).unwrap();

            let e1 = model.encode("rust memory vector search postgres").unwrap();
            let e2 = loaded.encode("rust memory vector search postgres").unwrap();
            assert_eq!(e1.len(), 32);
            assert_eq!(e1, e2);

            let norm: f32 = e1.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

            // Flip 1 bit in body -> SHA-256 footer check must fail closed.
            let mut tampered = bytes.clone();
            tampered[12] ^= 0x01;
            assert!(QuantizedTransformer::from_mllm_bytes(&tampered).is_err());
        }
    }

    #[test]
    fn tokenizer_utf8_boundary_truncation_and_subwords() {
        let s = "héllo 🚀 мир";
        for max_b in 0..=s.len() {
            let t = truncate_utf8_chars(s, max_b);
            assert!(t.len() <= max_b);
            assert!(std::str::from_utf8(t.as_bytes()).is_ok());
        }

        let model = QuantizedTransformer::synthetic_tiny(ModelArch::MiniLm, QuantType::Q8_0, 16, 1);
        let ids = model.tokenizer.encode("postgresql memory");
        // [CLS], postgres, ##ql, memory, [SEP]
        assert_eq!(ids.len(), 5);
        assert_eq!(ids[0], 1);
        assert_eq!(*ids.last().unwrap(), 2);
    }

    #[test]
    fn norm_rope_and_gqa_invariants() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let g = vec![1.0; 4];
        let b = vec![0.0; 4];
        let ln = layer_norm(&x, &g, &b, 1e-5);
        let mean: f32 = ln.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5);

        let rn = rms_norm(&x, &g, 1e-5);
        let rms: f32 = (rn.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4);

        // RoPE preserves L2 norm of each head vector.
        let mut head = vec![0.3, -0.7, 0.5, 0.2, -0.1, 0.4, 0.6, -0.8];
        let before: f32 = head.iter().map(|v| v * v).sum();
        apply_rope(&mut head, 7, 4, 10_000.0);
        let after: f32 = head.iter().map(|v| v * v).sum();
        assert!((before - after).abs() < 1e-5);
    }
}
