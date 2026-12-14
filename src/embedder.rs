//! 4-Tier Zero-Dependency Embedder Cascade + Safety & Caching Decorators:
//! - Tier 0: [`LexicalHashEmbedder`] — 0 MB deterministic char-trigram + word-token signed
//!   feature-hashing dense projector (`256d`, L2-normalized).
//! - Tier 1: [`Model2VecEmbedder`] — flat `.mvec` static `vocab -> i8[dims]` lookup table
//!   with `<0.05ms` mean-pool L2 embedding.
//! - Tier 2: [`TransformerEmbedder`] — wraps [`crate::transformer::QuantizedTransformer`].
//! - Tier 3: [`OllamaEmbedder`] (pure-`std` `TcpStream` HTTP POST to loopback `/api/embed`,
//!   SSRF-validated via `velum::ssrf`) & [`OpenAiEmbedder`] (via `velum::os_tools::curl_request`
//!   passing auth exclusively over stdin `-K -`).
//! - Decorators: [`DimensionCheckEmbedder`], [`CachedEmbedder`] (persistent CRC32C
//!   `embed_cache.wal` keyed by `SHA256(identity \0 text)`), and [`FallbackEmbedder`]
//!   (NEVER caches fallback vectors under the primary key!).

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::config::MnemaConfig;
use crate::fuzzy::{char_trigrams, split_identifier};
use crate::transformer::QuantizedTransformer;
use crate::vec_index::l2_normalize;
use crate::velum::crypto::{crc32c, ct_eq, random_hex, sha256, sha256_hex};
use crate::velum::json::JsonValue;
use crate::velum::os_tools::curl_request;
use crate::velum::ssrf::{validate_and_resolve, ResolvedTarget};

pub const MVEC_MAGIC: &[u8; 4] = b"MVEC";
pub const MVEC_VERSION: u32 = 1;
const CACHE_WAL_MAGIC: &[u8; 4] = b"ECAC";
pub const DEFAULT_LEXICAL_DIMS: usize = 256;

/// Unified embedding backend trait across all 4 tiers and decorators.
pub trait Embedder: Send + Sync {
    fn identity(&self) -> &str;
    fn dims(&self) -> usize;
    fn embed(&self, text: &str) -> Result<Vec<f32>, String>;
}

// ============================================================================
// Tier 0: LexicalHashEmbedder (0 MB, Deterministic, Always Available Offline)
// ============================================================================

/// Deterministic signed feature-hashing dense projector (char trigrams + word/identifier tokens).
#[derive(Debug, Clone)]
pub struct LexicalHashEmbedder {
    dims: usize,
    identity: String,
}

impl Default for LexicalHashEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl LexicalHashEmbedder {
    pub fn new() -> Self {
        Self::with_dims(DEFAULT_LEXICAL_DIMS)
    }

    pub fn with_dims(dims: usize) -> Self {
        let dims = dims.max(8);
        Self {
            dims,
            identity: format!("lexical-hash-v1-{dims}"),
        }
    }
}

impl Embedder for LexicalHashEmbedder {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let mut acc = vec![0.0_f32; self.dims];
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(acc);
        }

        // 1. Word & identifier subtokens (weight 2.0).
        let tokens = split_identifier(trimmed);
        for tok in &tokens {
            hash_project(&mut acc, b"w:", tok.as_bytes(), 2.0);
        }

        // 2. Adjacent word bigrams (weight 1.5).
        for win in tokens.windows(2) {
            let bigram = format!("{}_{}", win[0], win[1]);
            hash_project(&mut acc, b"b:", bigram.as_bytes(), 1.5);
        }

        // 3. Character 3-grams (weight 1.0) — provides typo & morphological smoothness.
        for g in char_trigrams(trimmed) {
            hash_project(&mut acc, b"g:", g.as_bytes(), 1.0);
        }

        // 4. CJK character unigrams & bigrams (weight 2.0).
        let cjk: Vec<char> = trimmed.chars().filter(|&c| is_cjk_char(c)).collect();
        for &c in &cjk {
            let mut b = [0u8; 4];
            let s = c.encode_utf8(&mut b);
            hash_project(&mut acc, b"c1:", s.as_bytes(), 1.5);
        }
        for win in cjk.windows(2) {
            let pair: String = win.iter().collect();
            hash_project(&mut acc, b"c2:", pair.as_bytes(), 2.0);
        }

        Ok(l2_normalize(&acc))
    }
}

#[inline]
fn hash_project(acc: &mut [f32], prefix: &[u8], token: &[u8], weight: f32) {
    let h = fnv1a_hash2(prefix, token);
    let idx = (h as usize) % acc.len();
    let sign = if ((h >> 63) & 1) == 0 {
        1.0_f32
    } else {
        -1.0_f32
    };
    acc[idx] += sign * weight;
}

fn fnv1a_hash2(prefix: &[u8], data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in prefix.iter().chain(data.iter()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    // SplitMix finalizer for strong avalanche across bucket & sign bits.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

pub(crate) fn is_cjk_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
}

// ============================================================================
// Tier 1: Model2VecEmbedder (Static Quantized .mvec Lookup Table)
// ============================================================================

#[derive(Debug, Clone)]
struct MvecEntry {
    scale: f32,
    quant: Vec<i8>,
}

/// Static quantized vocabulary embedding table (`.mvec`) for sub-50µs mean-pool embedding.
#[derive(Debug, Clone)]
pub struct Model2VecEmbedder {
    identity: String,
    dims: usize,
    vocab: HashMap<String, MvecEntry>,
}

impl Model2VecEmbedder {
    /// Construct from `(token, f32_vector)` pairs, quantizing each row to symmetric `i8`.
    pub fn from_entries(
        identity: String,
        dims: usize,
        entries: &[(String, Vec<f32>)],
    ) -> Result<Self, String> {
        if dims == 0 {
            return Err("Model2Vec dims must be > 0".to_string());
        }
        let mut vocab = HashMap::with_capacity(entries.len());
        for (tok, vec) in entries {
            if vec.len() != dims {
                return Err(format!(
                    "Model2Vec entry '{tok}' dim mismatch: expected {dims}, got {}",
                    vec.len()
                ));
            }
            let max_abs = vec.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs <= 1e-12 {
                0.0
            } else {
                max_abs / 127.0
            };
            let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            let quant: Vec<i8> = vec
                .iter()
                .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
                .collect();
            vocab.insert(tok.to_ascii_lowercase(), MvecEntry { scale, quant });
        }
        Ok(Self {
            identity,
            dims,
            vocab,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encode into deterministic `.mvec` binary bytes with SHA-256 footer.
    pub fn to_mvec_bytes(&self) -> Vec<u8> {
        let mut keys: Vec<&String> = self.vocab.keys().collect();
        keys.sort();

        let mut buf = Vec::new();
        buf.extend_from_slice(MVEC_MAGIC);
        buf.extend_from_slice(&MVEC_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.dims as u32).to_le_bytes());
        buf.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.identity.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.identity.as_bytes());

        for k in keys {
            let entry = &self.vocab[k];
            let k_bytes = k.as_bytes();
            let k_len = (k_bytes.len().min(u16::MAX as usize)) as u16;
            buf.extend_from_slice(&k_len.to_le_bytes());
            buf.extend_from_slice(&k_bytes[..k_len as usize]);
            buf.extend_from_slice(&entry.scale.to_le_bytes());
            for &q in &entry.quant {
                buf.push(q as u8);
            }
        }

        let digest = sha256(&buf);
        buf.extend_from_slice(&digest);
        buf
    }

    /// Decode `.mvec` binary bytes, verifying magic, version, and SHA-256 footer.
    pub fn from_mvec_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 52 {
            return Err("corrupt .mvec: file too short".to_string());
        }
        let body_len = bytes.len() - 32;
        let expected_sha = &bytes[body_len..];
        let actual_sha = sha256(&bytes[..body_len]);
        if !ct_eq(expected_sha, &actual_sha) {
            return Err("corrupt .mvec: SHA-256 footer mismatch".to_string());
        }
        let body = &bytes[..body_len];
        if &body[0..4] != MVEC_MAGIC {
            return Err("corrupt .mvec: invalid magic header".to_string());
        }
        let ver = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
        if ver != MVEC_VERSION {
            return Err(format!("unsupported .mvec version {ver}"));
        }
        let dims = u32::from_le_bytes([body[8], body[9], body[10], body[11]]) as usize;
        let vocab_size = u32::from_le_bytes([body[12], body[13], body[14], body[15]]) as usize;
        let id_len = u32::from_le_bytes([body[16], body[17], body[18], body[19]]) as usize;
        let mut pos = 20usize;
        if pos.saturating_add(id_len) > body.len() {
            return Err("corrupt .mvec: truncated identity".to_string());
        }
        let identity = std::str::from_utf8(&body[pos..pos + id_len])
            .map_err(|e| format!("corrupt .mvec: invalid identity UTF-8: {e}"))?
            .to_string();
        pos += id_len;

        let mut vocab = HashMap::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            if pos + 2 > body.len() {
                return Err("corrupt .mvec: unexpected EOF reading token length".to_string());
            }
            let k_len = u16::from_le_bytes([body[pos], body[pos + 1]]) as usize;
            pos += 2;
            if pos
                .saturating_add(k_len)
                .saturating_add(4)
                .saturating_add(dims)
                > body.len()
            {
                return Err("corrupt .mvec: unexpected EOF reading vocab row".to_string());
            }
            let tok = std::str::from_utf8(&body[pos..pos + k_len])
                .map_err(|e| format!("corrupt .mvec: invalid token UTF-8: {e}"))?
                .to_string();
            pos += k_len;
            let scale =
                f32::from_le_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]);
            pos += 4;
            let quant: Vec<i8> = body[pos..pos + dims].iter().map(|&b| b as i8).collect();
            pos += dims;
            vocab.insert(tok, MvecEntry { scale, quant });
        }

        Ok(Self {
            identity,
            dims,
            vocab,
        })
    }

    pub fn save_mvec(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_mvec_bytes();
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| format!("failed to create mvec dir: {e}"))?;
        let tmp = parent.join(format!("model.mvec.{}.tmp", random_hex(8)));
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
                .map_err(|e| format!("failed to create temp mvec: {e}"))?;
            f.write_all(&bytes)
                .and_then(|()| f.sync_all())
                .map_err(|e| {
                    let _ = fs::remove_file(&tmp);
                    format!("failed to write temp mvec: {e}")
                })?;
        }
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("failed to install mvec file: {e}")
        })?;
        Ok(())
    }

    pub fn load_mvec(path: &Path) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("failed to read mvec '{}': {e}", path.display()))?;
        Self::from_mvec_bytes(&bytes)
    }
}

impl Embedder for Model2VecEmbedder {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let mut acc = vec![0.0_f32; self.dims];
        let mut hits = 0usize;
        for tok in split_identifier(text) {
            if let Some(entry) = self.vocab.get(&tok) {
                for (dst, &q) in acc.iter_mut().zip(entry.quant.iter()) {
                    *dst += entry.scale * f32::from(q);
                }
                hits += 1;
            }
        }
        if hits == 0 {
            // Deterministic OOV fallback via character trigrams in vocab or hashed projection.
            for g in char_trigrams(text) {
                if let Some(entry) = self.vocab.get(&g) {
                    for (dst, &q) in acc.iter_mut().zip(entry.quant.iter()) {
                        *dst += entry.scale * f32::from(q);
                    }
                    hits += 1;
                }
            }
        }
        if hits == 0 {
            return Ok(acc);
        }
        let inv = 1.0 / (hits as f32);
        for v in &mut acc {
            *v *= inv;
        }
        Ok(l2_normalize(&acc))
    }
}

// ============================================================================
// Tier 2: TransformerEmbedder (Offline Pure-std Quantized Transformer)
// ============================================================================

/// Wraps [`QuantizedTransformer`] as an [`Embedder`].
#[derive(Debug, Clone)]
pub struct TransformerEmbedder {
    model: QuantizedTransformer,
}

impl TransformerEmbedder {
    pub fn new(model: QuantizedTransformer) -> Self {
        Self { model }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let model = QuantizedTransformer::load_mllm(path)?;
        Ok(Self { model })
    }
}

impl Embedder for TransformerEmbedder {
    fn identity(&self) -> &str {
        &self.model.identity
    }

    fn dims(&self) -> usize {
        self.model.config.hidden_dim
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        self.model.encode(text)
    }
}

// ============================================================================
// Tier 3: OllamaEmbedder (Loopback Pure-std TcpStream) & OpenAiEmbedder (curl -K -)
// ============================================================================

/// Pure-`std` `TcpStream` HTTP/1.1 client for local loopback Ollama `/api/embed`.
#[derive(Debug, Clone)]
pub struct OllamaEmbedder {
    target: ResolvedTarget,
    model: String,
    dims: usize,
    identity: String,
    timeout: Duration,
}

impl OllamaEmbedder {
    /// Validate `url` via `velum::ssrf` and enforce strictly loopback IP targeting.
    pub fn new(url: &str, model: String, dims: usize) -> Result<Self, String> {
        let target = validate_and_resolve(url, true)
            .map_err(|e| format!("Ollama URL failed SSRF validation: {e}"))?;
        if !target.addr.ip().is_loopback() {
            return Err(format!(
                "OllamaEmbedder requires a loopback address, refused '{}'",
                target.addr.ip()
            ));
        }
        if target.scheme != "http" {
            return Err("OllamaEmbedder pure-std TcpStream transport requires http://".to_string());
        }
        let identity = format!("ollama:{model}:{dims}");
        Ok(Self {
            target,
            model,
            dims: dims.max(1),
            identity,
            timeout: Duration::from_secs(15),
        })
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn endpoint_path(&self) -> String {
        if self.target.path_and_query == "/" || self.target.path_and_query.is_empty() {
            "/api/embed".to_string()
        } else {
            self.target.path_and_query.clone()
        }
    }
}

impl Embedder for OllamaEmbedder {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let payload = JsonValue::object(vec![
            ("model", JsonValue::Str(self.model.clone())),
            ("input", JsonValue::Str(text.to_string())),
        ])
        .to_json_string();
        let body_bytes = payload.as_bytes();
        let path = self.endpoint_path();
        let host_hdr = format!("{}:{}", self.target.host, self.target.port);

        let mut stream = TcpStream::connect_timeout(&self.target.addr, self.timeout)
            .map_err(|e| format!("failed to connect to Ollama {}: {e}", self.target.addr))?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {host_hdr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        );
        stream
            .write_all(req.as_bytes())
            .and_then(|()| stream.write_all(body_bytes))
            .and_then(|()| stream.flush())
            .map_err(|e| format!("failed sending Ollama HTTP request: {e}"))?;

        let (status, resp_body) = read_http_response(&mut stream, 16 * 1024 * 1024)?;
        if !(200..300).contains(&status) {
            return Err(format!("Ollama returned HTTP status {status}"));
        }
        let resp_str = std::str::from_utf8(&resp_body)
            .map_err(|e| format!("Ollama response is not valid UTF-8: {e}"))?;
        let json = JsonValue::parse(resp_str)
            .map_err(|e| format!("Ollama response JSON parse error: {e}"))?;

        // Support both `/api/embed` (`{"embeddings": [[...]]}`) and legacy `{"embedding": [...]}`.
        let arr = json
            .get("embeddings")
            .and_then(JsonValue::as_array)
            .and_then(|outer| outer.first())
            .and_then(JsonValue::as_array)
            .or_else(|| json.get("embedding").and_then(JsonValue::as_array))
            .ok_or_else(|| "Ollama response missing 'embeddings' array".to_string())?;

        let mut vec = Vec::with_capacity(arr.len());
        for item in arr {
            let f = item
                .as_f64()
                .ok_or_else(|| "Ollama embedding element is not numeric".to_string())?;
            vec.push(f as f32);
        }
        Ok(l2_normalize(&vec))
    }
}

/// Optional remote OpenAI-compatible embeddings using `velum::os_tools::curl_request`
/// (passes `Authorization: Bearer ...` strictly via stdin `-K -`, never on `argv`).
#[derive(Debug, Clone)]
pub struct OpenAiEmbedder {
    url: String,
    model: String,
    api_key: String,
    dims: usize,
    identity: String,
}

impl OpenAiEmbedder {
    pub fn new(url: String, model: String, api_key: String, dims: usize) -> Self {
        let identity = format!("openai:{model}:{dims}");
        Self {
            url,
            model,
            api_key,
            dims: dims.max(1),
            identity,
        }
    }
}

impl Embedder for OpenAiEmbedder {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let auth = format!("Bearer {}", self.api_key);
        let payload = JsonValue::object(vec![
            ("model", JsonValue::Str(self.model.clone())),
            ("input", JsonValue::Str(text.to_string())),
        ])
        .to_json_string();
        let out = curl_request(
            "POST",
            &self.url,
            &[
                ("Authorization", auth.as_str()),
                ("Content-Type", "application/json"),
            ],
            Some(payload.as_bytes()),
            false,
            Duration::from_secs(30),
            16 * 1024 * 1024,
        )
        .map_err(|e| format!("OpenAI embedder curl error: {e}"))?;

        if out.timed_out || out.exit_code != 0 {
            return Err(format!(
                "OpenAI embedder request failed (exit={}, timed_out={})",
                out.exit_code, out.timed_out
            ));
        }
        let body_str = std::str::from_utf8(&out.stdout)
            .map_err(|e| format!("OpenAI embedder non-UTF8 response: {e}"))?;
        let json = JsonValue::parse(body_str)
            .map_err(|e| format!("OpenAI embedder JSON parse error: {e}"))?;
        let arr = json
            .get("data")
            .and_then(JsonValue::as_array)
            .and_then(|d| d.first())
            .and_then(|item| item.get("embedding"))
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "OpenAI embedder response missing data[0].embedding".to_string())?;
        let mut vec = Vec::with_capacity(arr.len());
        for item in arr {
            let f = item
                .as_f64()
                .ok_or_else(|| "OpenAI embedding element is not numeric".to_string())?;
            vec.push(f as f32);
        }
        Ok(l2_normalize(&vec))
    }
}

fn read_http_response<R: Read>(reader: &mut R, max_body: usize) -> Result<(u16, Vec<u8>), String> {
    let mut br = BufReader::new(reader);
    let mut status_line = String::new();
    br.read_line(&mut status_line)
        .map_err(|e| format!("failed reading HTTP status line: {e}"))?;
    let mut parts = status_line.split_whitespace();
    let _proto = parts
        .next()
        .ok_or_else(|| "empty HTTP response".to_string())?;
    let status: u16 = parts
        .next()
        .ok_or_else(|| "missing HTTP status code".to_string())?
        .parse()
        .map_err(|_| "invalid HTTP status code".to_string())?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let n = br
            .read_line(&mut line)
            .map_err(|e| format!("failed reading HTTP headers: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                if let Ok(cl) = v.trim().parse::<usize>() {
                    content_length = Some(cl);
                }
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }

    let body = if chunked {
        let mut out = Vec::new();
        loop {
            let mut size_line = String::new();
            br.read_line(&mut size_line)
                .map_err(|e| format!("failed reading chunk size: {e}"))?;
            let hex_part = size_line
                .split_once(';')
                .map_or(size_line.trim(), |(h, _)| h.trim());
            let sz = usize::from_str_radix(hex_part, 16)
                .map_err(|_| "invalid chunked hex size".to_string())?;
            if sz == 0 {
                break;
            }
            if out.len().saturating_add(sz) > max_body {
                return Err("HTTP chunked response exceeded max_body".to_string());
            }
            let start = out.len();
            out.resize(start + sz, 0u8);
            br.read_exact(&mut out[start..])
                .map_err(|e| format!("truncated chunk data: {e}"))?;
            let mut crlf = String::new();
            let _ = br.read_line(&mut crlf);
        }
        out
    } else if let Some(cl) = content_length {
        if cl > max_body {
            return Err("HTTP response exceeded max_body".to_string());
        }
        let mut out = vec![0u8; cl];
        br.read_exact(&mut out)
            .map_err(|e| format!("truncated HTTP body: {e}"))?;
        out
    } else {
        let mut out = Vec::new();
        br.take((max_body + 1) as u64)
            .read_to_end(&mut out)
            .map_err(|e| format!("failed reading HTTP body: {e}"))?;
        if out.len() > max_body {
            return Err("HTTP response exceeded max_body".to_string());
        }
        out
    };

    Ok((status, body))
}

// ============================================================================
// Decorators: DimensionCheckEmbedder, CachedEmbedder, FallbackEmbedder
// ============================================================================

/// Enforces exact embedding dimension and finite float invariants.
pub struct DimensionCheckEmbedder {
    inner: Arc<dyn Embedder>,
}

impl DimensionCheckEmbedder {
    pub fn new(inner: Arc<dyn Embedder>) -> Self {
        Self { inner }
    }
}

impl Embedder for DimensionCheckEmbedder {
    fn identity(&self) -> &str {
        self.inner.identity()
    }

    fn dims(&self) -> usize {
        self.inner.dims()
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let vec = self.inner.embed(text)?;
        if vec.len() != self.inner.dims() {
            return Err(format!(
                "embedder '{}' returned {} dims, expected {}",
                self.inner.identity(),
                vec.len(),
                self.inner.dims()
            ));
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "embedder '{}' returned non-finite float values",
                self.inner.identity()
            ));
        }
        Ok(vec)
    }
}

/// Persistent CRC32C WAL-backed embedding cache keyed by `SHA256(identity \0 text)`.
pub struct CachedEmbedder {
    inner: Arc<dyn Embedder>,
    cache_path: Option<PathBuf>,
    entries: Mutex<HashMap<String, Vec<f32>>>,
}

impl CachedEmbedder {
    /// Open or create a persistent `embed_cache.wal` cache wrapping `inner`.
    pub fn open(inner: Arc<dyn Embedder>, cache_path: PathBuf) -> Self {
        let loaded = load_embed_cache_wal(&cache_path, inner.dims());
        Self {
            inner,
            cache_path: Some(cache_path),
            entries: Mutex::new(loaded),
        }
    }

    /// Memory-only cache (zero disk writes, safe for read-only mode).
    pub fn new_memory_only(inner: Arc<dyn Embedder>) -> Self {
        Self {
            inner,
            cache_path: None,
            entries: Mutex::new(HashMap::new()),
        }
    }

    pub fn cache_key(&self, text: &str) -> String {
        let mut raw = Vec::with_capacity(self.inner.identity().len() + 1 + text.len());
        raw.extend_from_slice(self.inner.identity().as_bytes());
        raw.push(0);
        raw.extend_from_slice(text.as_bytes());
        sha256_hex(&raw)
    }

    pub fn cached_count(&self) -> usize {
        self.entries.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn contains_key_for(&self, text: &str) -> bool {
        let key = self.cache_key(text);
        self.entries
            .lock()
            .map(|g| g.contains_key(&key))
            .unwrap_or(false)
    }
}

impl Embedder for CachedEmbedder {
    fn identity(&self) -> &str {
        self.inner.identity()
    }

    fn dims(&self) -> usize {
        self.inner.dims()
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let key = self.cache_key(text);
        {
            let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = guard.get(&key) {
                return Ok(cached.clone());
            }
        }

        // Only cache on primary success; errors are never cached.
        let vec = self.inner.embed(text)?;
        if vec.len() != self.inner.dims() {
            return Err("CachedEmbedder: inner dimension mismatch".to_string());
        }

        if let Some(ref path) = self.cache_path {
            let _ = append_embed_cache_wal(path, &key, &vec);
        }
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(key, vec.clone());
        Ok(vec)
    }
}

fn append_embed_cache_wal(path: &Path, key_hex: &str, vec: &[f32]) -> Result<(), String> {
    if key_hex.len() != 64 {
        return Err("cache key must be 64-byte hex".to_string());
    }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let payload_len = 64 + 4 + vec.len() * 4;
    let mut frame = Vec::with_capacity(12 + payload_len);
    frame.extend_from_slice(CACHE_WAL_MAGIC);
    frame.extend_from_slice(&(payload_len as u32).to_le_bytes());
    frame.extend_from_slice(key_hex.as_bytes());
    frame.extend_from_slice(&(vec.len() as u32).to_le_bytes());
    for &f in vec {
        frame.extend_from_slice(&f.to_le_bytes());
    }
    let crc = crc32c(&frame);
    frame.extend_from_slice(&crc.to_le_bytes());

    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(path)
        .map_err(|e| format!("failed to open embed_cache.wal: {e}"))?;
    f.write_all(&frame)
        .and_then(|()| f.sync_data())
        .map_err(|e| format!("failed to write embed_cache.wal: {e}"))?;
    Ok(())
}

fn load_embed_cache_wal(path: &Path, expected_dims: usize) -> HashMap<String, Vec<f32>> {
    let mut map = HashMap::new();
    let Ok(bytes) = fs::read(path) else {
        return map;
    };
    let mut offset = 0usize;
    while offset + 12 <= bytes.len() {
        if &bytes[offset..offset + 4] != CACHE_WAL_MAGIC {
            break;
        }
        let len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let Some(frame_end) = offset.checked_add(12).and_then(|v| v.checked_add(len)) else {
            break;
        };
        if frame_end > bytes.len() || len < 68 {
            break;
        }
        let payload_end = offset + 8 + len;
        let stored_crc = u32::from_le_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]);
        if stored_crc != crc32c(&bytes[offset..payload_end]) {
            break;
        }
        let payload = &bytes[offset + 8..payload_end];
        if let Ok(key) = std::str::from_utf8(&payload[..64]) {
            let dims =
                u32::from_le_bytes([payload[64], payload[65], payload[66], payload[67]]) as usize;
            if dims == expected_dims && 68 + dims * 4 == payload.len() {
                let mut vec = Vec::with_capacity(dims);
                for chunk in payload[68..].chunks_exact(4) {
                    vec.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                map.insert(key.to_string(), vec);
            }
        }
        offset = frame_end;
    }
    map
}

/// Primary + fallback embedder that NEVER caches fallback vectors under the primary's key.
///
/// Always wrap `CachedEmbedder` *inside* `primary` (never outside `FallbackEmbedder`).
pub struct FallbackEmbedder {
    primary: Arc<dyn Embedder>,
    fallback: Arc<dyn Embedder>,
}

impl FallbackEmbedder {
    pub fn new(primary: Arc<dyn Embedder>, fallback: Arc<dyn Embedder>) -> Self {
        Self { primary, fallback }
    }

    /// Create a fallback cascade whose Tier 0 lexical fallback matches `primary.dims()`.
    pub fn with_lexical_fallback(primary: Arc<dyn Embedder>) -> Self {
        let dims = primary.dims();
        let fallback: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::with_dims(dims));
        Self { primary, fallback }
    }

    /// Embed and return `(vector, used_fallback)`.
    pub fn embed_with_fallback_flag(&self, text: &str) -> Result<(Vec<f32>, bool), String> {
        match self.primary.embed(text) {
            Ok(v) if v.len() == self.primary.dims() => Ok((v, false)),
            _ => {
                let fb = self.fallback.embed(text)?;
                Ok((fb, true))
            }
        }
    }
}

impl Embedder for FallbackEmbedder {
    fn identity(&self) -> &str {
        self.primary.identity()
    }

    fn dims(&self) -> usize {
        self.primary.dims()
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        let (vec, _) = self.embed_with_fallback_flag(text)?;
        Ok(vec)
    }
}

// ============================================================================
// Configuration-Driven Embedder Factory
// ============================================================================

/// Build the configured 4-tier embedder with persistent `embed_cache.wal` and fallback.
pub fn build_embedder(cfg: &MnemaConfig) -> Arc<dyn Embedder> {
    build_embedder_inner(cfg, false)
}

/// Build the configured 4-tier embedder in strictly read-only mode (zero disk writes).
pub fn build_embedder_readonly(cfg: &MnemaConfig) -> Arc<dyn Embedder> {
    build_embedder_inner(cfg, true)
}

fn build_embedder_inner(cfg: &MnemaConfig, readonly: bool) -> Arc<dyn Embedder> {
    let tier = cfg.embedder_tier.trim().to_ascii_lowercase();
    let cache_path = cfg.home_dir.join("embed_cache.wal");

    let wrap_primary = |raw: Arc<dyn Embedder>| -> Arc<dyn Embedder> {
        let checked: Arc<dyn Embedder> = Arc::new(DimensionCheckEmbedder::new(raw));
        if readonly {
            Arc::new(CachedEmbedder::new_memory_only(checked))
        } else {
            Arc::new(CachedEmbedder::open(checked, cache_path.clone()))
        }
    };

    if tier == "lexical" {
        return wrap_primary(Arc::new(LexicalHashEmbedder::new()));
    }

    // Try Tier 2 (.mllm)
    if tier == "transformer" || tier == "auto" {
        if let Some(path) = find_model_file(cfg, "mllm") {
            if let Ok(emb) = TransformerEmbedder::load(&path) {
                let primary = wrap_primary(Arc::new(emb));
                return Arc::new(FallbackEmbedder::with_lexical_fallback(primary));
            }
        }
    }

    // Try Tier 1 (.mvec)
    if tier == "model2vec" || tier == "auto" {
        if let Some(path) = find_model_file(cfg, "mvec") {
            if let Ok(emb) = Model2VecEmbedder::load_mvec(&path) {
                let primary = wrap_primary(Arc::new(emb));
                return Arc::new(FallbackEmbedder::with_lexical_fallback(primary));
            }
        }
    }

    // Try Tier 3 (Ollama loopback)
    if tier == "ollama" || (tier == "auto" && cfg.ollama_url.is_some()) {
        if let Some(ref url) = cfg.ollama_url {
            let model = cfg
                .ollama_model
                .clone()
                .unwrap_or_else(|| "nomic-embed-text".to_string());
            if let Ok(emb) = OllamaEmbedder::new(url, model, DEFAULT_LEXICAL_DIMS) {
                let primary = wrap_primary(Arc::new(emb));
                return Arc::new(FallbackEmbedder::with_lexical_fallback(primary));
            }
        }
    }

    // Default Tier 0: always-available offline LexicalHashEmbedder.
    wrap_primary(Arc::new(LexicalHashEmbedder::new()))
}

fn find_model_file(cfg: &MnemaConfig, ext: &str) -> Option<PathBuf> {
    if let Some(ref p) = cfg.model_path {
        if p.exists()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
        {
            return Some(p.clone());
        }
    }
    let models_dir = cfg.home_dir.join("models");
    let entries = fs::read_dir(&models_dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case(ext))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transformer::{ModelArch, QuantType};
    use crate::vec_index::cosine_similarity;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn lexical_hash_embedder_is_deterministic_and_semantically_ordered() {
        let emb = LexicalHashEmbedder::new();
        assert_eq!(emb.dims(), 256);

        let a = emb.embed("PostgreSQL WAL durability checkpoint").unwrap();
        let a2 = emb.embed("PostgreSQL WAL durability checkpoint").unwrap();
        let b = emb.embed("Postgres WAL checkpoint recovery").unwrap();
        let c = emb.embed("Sourdough bread fermentation recipe").unwrap();

        assert_eq!(a, a2);
        let sim_ab = cosine_similarity(&a, &b);
        let sim_ac = cosine_similarity(&a, &c);
        assert!(
            sim_ab > sim_ac + 0.2,
            "expected related sim ({sim_ab}) > unrelated ({sim_ac})"
        );
    }

    #[test]
    fn model2vec_binary_roundtrip_and_tamper_detection() {
        let entries = vec![
            ("rust".to_string(), vec![1.0, 0.0, 0.0, 0.0]),
            ("memory".to_string(), vec![0.0, 1.0, 0.0, 0.0]),
            ("vector".to_string(), vec![0.0, 0.0, 1.0, 0.0]),
        ];
        let mvec = Model2VecEmbedder::from_entries("mvec-test-4d".into(), 4, &entries).unwrap();
        let bytes = mvec.to_mvec_bytes();
        let loaded = Model2VecEmbedder::from_mvec_bytes(&bytes).unwrap();

        let e1 = mvec.embed("rust memory").unwrap();
        let e2 = loaded.embed("rust memory").unwrap();
        assert_eq!(e1, e2);
        assert!(e1[0] > 0.6 && e1[1] > 0.6);

        let mut tampered = bytes.clone();
        tampered[25] ^= 0xff;
        assert!(Model2VecEmbedder::from_mvec_bytes(&tampered).is_err());
    }

    #[test]
    fn transformer_embedder_wraps_mllm() {
        let model = QuantizedTransformer::synthetic_tiny(ModelArch::MiniLm, QuantType::Q8_0, 32, 1);
        let emb = TransformerEmbedder::new(model);
        assert_eq!(emb.dims(), 32);
        let v = emb.embed("rust memory search").unwrap();
        assert_eq!(v.len(), 32);
    }

    #[test]
    fn ollama_enforces_loopback_ssrf_and_parses_http_response() {
        // Non-loopback and metadata IPs MUST be blocked.
        assert!(OllamaEmbedder::new("http://169.254.169.254/latest", "m".into(), 4).is_err());
        assert!(OllamaEmbedder::new("http://10.0.0.1:11434/api/embed", "m".into(), 4).is_err());
        assert!(
            OllamaEmbedder::new("http://93.184.216.34:11434/api/embed", "m".into(), 4).is_err()
        );

        // Mock local loopback HTTP Ollama server.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let body = r#"{"embeddings":[[3.0,4.0,0.0,0.0]]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let url = format!("http://127.0.0.1:{}/api/embed", addr.port());
        let emb = OllamaEmbedder::new(&url, "nomic".into(), 4).unwrap();
        let v = emb.embed("hello").unwrap();
        handle.join().unwrap();

        assert_eq!(v.len(), 4);
        assert!((v[0] - 0.6).abs() < 1e-5);
        assert!((v[1] - 0.8).abs() < 1e-5);
    }

    struct FlakyEmbedder {
        fail: AtomicBool,
        calls: AtomicUsize,
        bad_dims: bool,
    }

    impl Embedder for FlakyEmbedder {
        fn identity(&self) -> &str {
            "flaky-primary-8d"
        }

        fn dims(&self) -> usize {
            8
        }

        fn embed(&self, _text: &str) -> Result<Vec<f32>, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err("primary unavailable".to_string());
            }
            if self.bad_dims {
                return Ok(vec![1.0; 4]);
            }
            Ok(l2_normalize(&[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]))
        }
    }

    #[test]
    fn dimension_check_cached_and_fallback_never_pollute_primary_cache() {
        let dir = std::env::temp_dir().join(format!("mnema-ecache-{}", random_hex(8)));
        let cache_path = dir.join("embed_cache.wal");

        // Dimension check rejects mismatched vector lengths.
        let bad = Arc::new(FlakyEmbedder {
            fail: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            bad_dims: true,
        });
        let checked_bad = DimensionCheckEmbedder::new(bad);
        assert!(checked_bad.embed("x").is_err());

        // Primary fails initially -> fallback succeeds, and primary cache MUST remain empty!
        let flaky = Arc::new(FlakyEmbedder {
            fail: AtomicBool::new(true),
            calls: AtomicUsize::new(0),
            bad_dims: false,
        });
        let cached_primary = Arc::new(CachedEmbedder::open(flaky.clone(), cache_path.clone()));
        let cascade = FallbackEmbedder::with_lexical_fallback(cached_primary.clone());

        let (fb_vec, used_fb) = cascade.embed_with_fallback_flag("alpha").unwrap();
        assert!(used_fb);
        assert_eq!(fb_vec.len(), 8);
        assert!(!cached_primary.contains_key_for("alpha"));
        assert_eq!(cached_primary.cached_count(), 0);

        // Now primary recovers -> real primary vector computed & cached!
        flaky.fail.store(false, Ordering::SeqCst);
        let (p_vec, used_fb2) = cascade.embed_with_fallback_flag("alpha").unwrap();
        assert!(!used_fb2);
        assert!(cached_primary.contains_key_for("alpha"));
        let calls_after_first = flaky.calls.load(Ordering::SeqCst);

        // Second call hits cache without calling primary again!
        let (p_vec2, _) = cascade.embed_with_fallback_flag("alpha").unwrap();
        assert_eq!(p_vec, p_vec2);
        assert_eq!(flaky.calls.load(Ordering::SeqCst), calls_after_first);

        // Reopen cache from disk and confirm persistence.
        let reopened = CachedEmbedder::open(flaky.clone(), cache_path.clone());
        assert!(reopened.contains_key_for("alpha"));

        let _ = fs::remove_dir_all(&dir);
    }
}
