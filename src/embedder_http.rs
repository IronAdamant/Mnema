//! Strictly opt-in pure-`std` HTTP embedding client for local or operator-allowlisted
//! `/v1/embeddings` (and `/api/embed`) endpoints.
//!
//! Security & fail-closed invariants:
//! - Disabled and completely offline by default (`enabled = false`); zero outbound
//!   sockets are opened unless explicitly configured in global `mnema.toml`.
//! - Never configurable from untrusted project-local TOML files.
//! - Uses strictly pure-`std` `TcpStream` + `crate::velum::ssrf` single-resolution
//!   DNS pinning (zero external crates, zero subprocesses).
//! - Blocks all non-public/RFC1918/link-local/metadata/CGNAT/NAT64/IPv4-mapped ranges
//!   via `velum::ssrf::validate_and_resolve`, and permits non-loopback hosts ONLY when
//!   explicitly listed in `allowed_hosts`.
//! - Always wrapped *inside* `CachedEmbedder` and *inside* `FallbackEmbedder` so any
//!   network/server failure gracefully falls back to the local embedder without ever
//!   caching fallback vectors under the primary HTTP embedder key.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::embedder::{Embedder, DEFAULT_LEXICAL_DIMS};
use crate::vec_index::l2_normalize;
use crate::velum::json::JsonValue;
use crate::velum::ssrf::{validate_and_resolve, validate_url_syntax};

/// Default request timeout in milliseconds for opt-in HTTP embeddings.
pub const DEFAULT_HTTP_TIMEOUT_MS: u64 = 3_000;
/// Maximum response bytes accepted from an embedding endpoint (4 MiB).
const MAX_HTTP_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Strictly opt-in configuration for [`HttpEmbedder`] (global `mnema.toml` only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpEmbedderConfig {
    /// Explicit opt-in switch; `false` by default (completely offline).
    pub enabled: bool,
    /// Full HTTP endpoint URL (e.g. `http://127.0.0.1:11434/v1/embeddings`).
    pub endpoint_url: Option<String>,
    /// Model identifier sent in the JSON request body.
    pub model: Option<String>,
    /// Expected output vector dimensionality (default `256`).
    pub dims: usize,
    /// Explicit operator allowlist of non-loopback hostnames permitted for HTTP calls.
    pub allowed_hosts: Vec<String>,
    /// Optional environment variable name storing a Bearer API key.
    pub api_key_env: Option<String>,
    /// Bounded connect/read/write timeout in milliseconds.
    pub timeout_ms: u64,
}

impl Default for HttpEmbedderConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            endpoint_url: None,
            model: None,
            dims: DEFAULT_LEXICAL_DIMS,
            allowed_hosts: Vec::new(),
            api_key_env: None,
            timeout_ms: DEFAULT_HTTP_TIMEOUT_MS,
        }
    }
}

impl HttpEmbedderConfig {
    /// Returns `true` only when explicitly enabled (either `enabled = true` or `tier == "http"`)
    /// AND a non-empty `endpoint_url` is configured.
    pub fn is_active(&self, tier: &str) -> bool {
        let opt_in = self.enabled || tier.eq_ignore_ascii_case("http");
        opt_in
            && self
                .endpoint_url
                .as_deref()
                .is_some_and(|u| !u.trim().is_empty())
    }
}

/// Pure-`std` HTTP/1.1 embedding client pinned against SSRF and DNS rebinding.
#[derive(Debug, Clone)]
pub struct HttpEmbedder {
    endpoint_url: String,
    model: String,
    dims: usize,
    allowed_hosts: Vec<String>,
    allow_loopback: bool,
    api_key_env: Option<String>,
    timeout: Duration,
    identity: String,
}

impl HttpEmbedder {
    /// Validate configuration and build an [`HttpEmbedder`].
    ///
    /// Rejects non-`http://` schemes, malformed URLs, zero dims, and non-loopback hosts
    /// absent from `cfg.allowed_hosts` immediately at construction time.
    pub fn from_config(cfg: &HttpEmbedderConfig) -> Result<Self, String> {
        let raw_url = cfg
            .endpoint_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "http embedder requires a non-empty endpoint_url".to_string())?;
        let endpoint_url = normalize_endpoint_url(raw_url)?;
        let (scheme, host, _port, _path) =
            validate_url_syntax(&endpoint_url).map_err(|e| format!("invalid embedder URL: {e}"))?;
        if scheme != "http" {
            return Err(format!(
                "pure-std http embedder requires 'http://' transport (got '{scheme}://'); use a loopback endpoint or local TLS proxy"
            ));
        }
        if cfg.dims < 8 {
            return Err("http embedder dims must be >= 8".to_string());
        }

        let allowed_hosts: Vec<String> = cfg
            .allowed_hosts
            .iter()
            .map(|h| normalize_host_entry(h))
            .filter(|h| !h.is_empty())
            .collect();

        // Fail fast if host is neither loopback-shaped nor explicitly allowlisted.
        let allow_loopback = is_loopback_host_name(&host);
        if !allow_loopback && !host_is_allowlisted(&host, &allowed_hosts) {
            return Err(format!(
                "refusing non-loopback embedder host '{host}': add '{host}' to global [embedder].allowed_hosts to opt in"
            ));
        }

        let model = cfg
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();
        let timeout_ms = cfg.timeout_ms.clamp(100, 30_000);
        let identity = format!("http-embed:{model}:{}", cfg.dims);

        Ok(Self {
            endpoint_url,
            model,
            dims: cfg.dims,
            allowed_hosts,
            allow_loopback,
            api_key_env: cfg.api_key_env.clone(),
            timeout: Duration::from_millis(timeout_ms),
            identity,
        })
    }

    /// Perform SSRF-checked, DNS-pinned HTTP POST to the configured embedding endpoint.
    fn fetch_embedding(&self, text: &str) -> Result<Vec<f32>, String> {
        let target = validate_and_resolve(&self.endpoint_url, self.allow_loopback)
            .map_err(|e| format!("SSRF guard rejected embedder URL: {e}"))?;
        validate_resolved_target(self.allow_loopback, &self.allowed_hosts, &target)?;

        let payload = JsonValue::object(vec![
            ("model", JsonValue::Str(self.model.clone())),
            ("input", JsonValue::Str(text.to_string())),
        ])
        .to_json_string();
        let body_bytes = payload.as_bytes();

        let host_header = format_host_header(&target.host, target.port);
        let mut req = format!(
            "POST {} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            target.path_and_query,
            body_bytes.len()
        );
        if let Some(ref env_name) = self.api_key_env {
            if let Ok(token) = std::env::var(env_name) {
                let clean: String = token
                    .trim()
                    .chars()
                    .filter(|&c| c != '\r' && c != '\n' && c != '\0')
                    .collect();
                if !clean.is_empty() {
                    req.push_str(&format!("Authorization: Bearer {clean}\r\n"));
                }
            }
        }
        req.push_str("\r\n");

        let mut stream = TcpStream::connect_timeout(&target.addr, self.timeout)
            .map_err(|e| format!("connect to embedder {} failed: {e}", target.addr))?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        stream
            .write_all(req.as_bytes())
            .and_then(|()| stream.write_all(body_bytes))
            .and_then(|()| stream.flush())
            .map_err(|e| format!("write to embedder failed: {e}"))?;

        let raw = read_bounded_response(&mut stream, MAX_HTTP_RESPONSE_BYTES)?;
        let (status, is_chunked, body) = parse_http_response(&raw)?;
        if !(200..300).contains(&status) {
            return Err(format!("embedder endpoint returned HTTP {status}"));
        }
        let decoded = if is_chunked {
            decode_chunked_body(body)?
        } else {
            body.to_vec()
        };
        let json_text = std::str::from_utf8(&decoded)
            .map_err(|e| format!("embedder response was not UTF-8: {e}"))?;
        let parsed = JsonValue::parse(json_text)
            .map_err(|e| format!("embedder response was not valid JSON: {e}"))?;

        let vec = extract_embedding_vector(&parsed)?;
        if vec.len() != self.dims {
            return Err(format!(
                "embedder '{}' returned {} dims, expected {}",
                self.identity,
                vec.len(),
                self.dims
            ));
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err("embedder returned non-finite float values".to_string());
        }
        Ok(l2_normalize(&vec))
    }
}

impl Embedder for HttpEmbedder {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        if text.trim().is_empty() {
            return Ok(vec![0.0_f32; self.dims]);
        }
        self.fetch_embedding(text)
    }
}

fn normalize_endpoint_url(raw: &str) -> Result<String, String> {
    let (scheme, host, port, path_and_query) =
        validate_url_syntax(raw).map_err(|e| format!("invalid embedder URL: {e}"))?;
    let path = if path_and_query == "/" {
        "/v1/embeddings"
    } else {
        &path_and_query
    };
    let host_part = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };
    Ok(format!("{scheme}://{host_part}:{port}{path}"))
}

fn normalize_host_entry(raw: &str) -> String {
    let t = raw.trim().trim_end_matches('.');
    let u = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(t);
    u.to_ascii_lowercase()
}

fn validate_resolved_target(
    allow_loopback: bool,
    allowed_hosts: &[String],
    target: &crate::velum::ssrf::ResolvedTarget,
) -> Result<(), String> {
    if target.scheme != "http" {
        return Err(format!("unsupported scheme '{}'", target.scheme));
    }
    if target.addr.ip().is_loopback() && !allow_loopback {
        return Err(format!(
            "SSRF guard rejected loopback resolution '{}' for remote host '{}'",
            target.addr.ip(),
            target.host
        ));
    }
    if !target.addr.ip().is_loopback() && !host_is_allowlisted(&target.host, allowed_hosts) {
        return Err(format!(
            "resolved address '{}' for '{}' is non-loopback and not in operator allowlist",
            target.addr.ip(),
            target.host
        ));
    }
    Ok(())
}

fn is_loopback_host_name(host: &str) -> bool {
    let norm = normalize_host_entry(host);
    if norm == "localhost" || norm == "ip6-localhost" || norm == "ip6-loopback" {
        return true;
    }
    norm.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn host_is_allowlisted(host: &str, allowed: &[String]) -> bool {
    let norm = normalize_host_entry(host);
    allowed.iter().any(|entry| entry == &norm)
}

fn format_host_header(host: &str, port: u16) -> String {
    let h = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    if port == 80 {
        h
    } else {
        format!("{h}:{port}")
    }
}

fn read_bounded_response(stream: &mut TcpStream, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len().saturating_add(n) > max_bytes {
                    return Err(format!("embedder response exceeded {max_bytes} byte cap"));
                }
                raw.extend_from_slice(&buf[..n]);
            }
            Err(e) => return Err(format!("read from embedder failed: {e}")),
        }
    }
    Ok(raw)
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, bool, &[u8]), String> {
    let split_pos = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response from embedder".to_string())?;
    let head = std::str::from_utf8(&raw[..split_pos])
        .map_err(|_| "non-UTF-8 HTTP headers from embedder".to_string())?;
    let mut lines = head.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "empty HTTP status line from embedder".to_string())?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("invalid HTTP status line '{status_line}'"))?;
    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }
    Ok((status, is_chunked, &raw[split_pos + 4..]))
}

fn decode_chunked_body(mut rest: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let line_end = rest
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "malformed chunked HTTP body".to_string())?;
        let size_str = std::str::from_utf8(&rest[..line_end])
            .map_err(|_| "invalid chunk size header".to_string())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("invalid chunk size '{size_str}'"))?;
        rest = &rest[line_end + 2..];
        if chunk_len == 0 {
            break;
        }
        let Some(needed) = chunk_len.checked_add(2) else {
            return Err(format!("chunk size overflow '{size_str}'"));
        };
        if rest.len() < needed || &rest[chunk_len..needed] != b"\r\n" {
            return Err("truncated chunked HTTP body".to_string());
        }
        if out.len().saturating_add(chunk_len) > MAX_HTTP_RESPONSE_BYTES {
            return Err(format!(
                "decoded chunked embedder response exceeded {MAX_HTTP_RESPONSE_BYTES} byte cap"
            ));
        }
        out.extend_from_slice(&rest[..chunk_len]);
        rest = &rest[needed..];
    }
    Ok(out)
}

/// Extract the embedding float vector from standard `/v1/embeddings` (`data[0].embedding`),
/// `/api/embed` (`embeddings[0]`), or `/api/embeddings` (`embedding`) JSON envelopes.
fn extract_embedding_vector(val: &JsonValue) -> Result<Vec<f32>, String> {
    let arr = val
        .get("data")
        .and_then(JsonValue::as_array)
        .and_then(|items| items.first())
        .and_then(|first| first.get("embedding"))
        .and_then(JsonValue::as_array)
        .or_else(|| {
            val.get("embeddings")
                .and_then(JsonValue::as_array)
                .and_then(|items| items.first())
                .and_then(JsonValue::as_array)
        })
        .or_else(|| val.get("embedding").and_then(JsonValue::as_array))
        .ok_or_else(|| "embedder JSON missing data[0].embedding / embeddings[0]".to_string())?;

    let mut vec = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item
            .as_f64()
            .ok_or_else(|| "embedder vector contained non-numeric element".to_string())?;
        vec.push(f as f32);
    }
    Ok(vec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_disabled_and_rejects_ssrf_or_unlisted_hosts() {
        let def = HttpEmbedderConfig::default();
        assert!(!def.enabled);
        assert!(!def.is_active("auto"));

        // Non-loopback host rejected unless explicitly allowlisted.
        let unlisted = HttpEmbedderConfig {
            enabled: true,
            endpoint_url: Some("http://embed.example.com/v1/embeddings".into()),
            model: Some("test-model".into()),
            dims: 4,
            ..Default::default()
        };
        assert!(HttpEmbedder::from_config(&unlisted).is_err());

        let allow: Vec<String> = [
            "169.254.169.254",
            "10.0.0.5",
            "64:ff9b:1::1",
            "::ffff:169.254.169.254",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        for blocked in [
            "http://169.254.169.254/v1/embeddings",
            "http://10.0.0.5:8080/v1/embeddings",
            "http://[64:ff9b:1::1]:8080/v1/embeddings",
            "http://[::ffff:169.254.169.254]/v1/embeddings",
        ] {
            let cfg = HttpEmbedderConfig {
                enabled: true,
                endpoint_url: Some(blocked.into()),
                model: Some("m".into()),
                dims: 8,
                allowed_hosts: allow.clone(),
                timeout_ms: 500,
                ..Default::default()
            };
            let err = HttpEmbedder::from_config(&cfg)
                .unwrap()
                .embed("hello")
                .unwrap_err();
            assert!(
                err.contains("SSRF"),
                "expected SSRF block for {blocked}: {err}"
            );
        }
    }

    #[test]
    fn decode_chunked_and_rebind_guards() {
        for bad in [
            b"ffffffffffffffff\r\nAAAA\r\n0\r\n\r\n".as_slice(),
            b"fffffffffffffffe\r\nAAAA\r\n0\r\n\r\n".as_slice(),
        ] {
            let err = decode_chunked_body(bad).expect_err("must reject overflow chunk size");
            assert!(
                err.contains("overflow") || err.contains("truncated"),
                "{err}"
            );
        }
        let cfg = HttpEmbedderConfig {
            enabled: true,
            endpoint_url: Some("http://embed.example.com/v1/embeddings".into()),
            model: Some("m".into()),
            dims: 8,
            allowed_hosts: vec!["embed.example.com".into()],
            ..Default::default()
        };
        let emb = HttpEmbedder::from_config(&cfg).expect("valid allowlisted remote config");
        assert!(!emb.allow_loopback);
        for addr in ["127.0.0.1:8080", "[::1]:8080"] {
            let forged = crate::velum::ssrf::ResolvedTarget {
                scheme: "http".into(),
                host: "embed.example.com".into(),
                port: 8080,
                path_and_query: "/v1/embeddings".into(),
                addr: addr.parse().unwrap(),
            };
            let err = validate_resolved_target(emb.allow_loopback, &emb.allowed_hosts, &forged)
                .expect_err("must block DNS rebind to loopback");
            assert!(err.contains("SSRF"), "{err}");
        }
    }
}
