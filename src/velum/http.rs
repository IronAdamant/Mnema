//! Minimal pure-std HTTP/1.1 parser, response writer, HostGuard, CSP nonce
//! generator, dual-level Bearer SHA-256 authenticator, and bounded-thread server.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use super::crypto::{ct_eq, random_hex, sha256_hex};
use super::json::JsonValue;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_COUNT: usize = 128;
const MAX_LINE_BYTES: usize = 8 * 1024;

/// Parsed HTTP/1.1 request.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// Looks up the first header matching `name` (ASCII case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// HTTP/1.1 response ready to be serialized on the wire.
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Returns a standard HTTP reason phrase for `status`.
    pub fn reason_for_status(status: u16) -> &'static str {
        match status {
            200 => "OK",
            201 => "Created",
            204 => "No Content",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            409 => "Conflict",
            413 => "Payload Too Large",
            429 => "Too Many Requests",
            500 => "Internal Server Error",
            502 => "Bad Gateway",
            503 => "Service Unavailable",
            _ => "OK",
        }
    }

    /// Creates a JSON response with `nosniff` and `no-store` headers.
    pub fn json(status: u16, value: &JsonValue) -> Self {
        Self {
            status,
            reason: Self::reason_for_status(status),
            headers: vec![
                (
                    "Content-Type".to_string(),
                    "application/json; charset=utf-8".to_string(),
                ),
                ("X-Content-Type-Options".to_string(), "nosniff".to_string()),
                ("Cache-Control".to_string(), "no-store".to_string()),
            ],
            body: value.to_json_string().into_bytes(),
        }
    }

    /// Creates a plain-text UTF-8 response.
    pub fn text(status: u16, body: &str) -> Self {
        Self {
            status,
            reason: Self::reason_for_status(status),
            headers: vec![
                (
                    "Content-Type".to_string(),
                    "text/plain; charset=utf-8".to_string(),
                ),
                ("X-Content-Type-Options".to_string(), "nosniff".to_string()),
            ],
            body: body.as_bytes().to_vec(),
        }
    }

    /// Creates an HTML response with a strict nonce-based Content-Security-Policy.
    pub fn html_with_nonce(status: u16, body: &str, nonce: &str) -> Self {
        let safe_nonce: String = nonce
            .chars()
            .filter(|c| {
                c.is_ascii_alphanumeric() || *c == '-' || *c == '_' || *c == '+' || *c == '='
            })
            .collect();
        let csp = format!(
            "default-src 'none'; script-src 'nonce-{safe_nonce}'; style-src 'nonce-{safe_nonce}'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"
        );
        Self {
            status,
            reason: Self::reason_for_status(status),
            headers: vec![
                (
                    "Content-Type".to_string(),
                    "text/html; charset=utf-8".to_string(),
                ),
                ("Content-Security-Policy".to_string(), csp),
                ("X-Content-Type-Options".to_string(), "nosniff".to_string()),
                ("X-Frame-Options".to_string(), "DENY".to_string()),
                ("Referrer-Policy".to_string(), "no-referrer".to_string()),
            ],
            body: body.as_bytes().to_vec(),
        }
    }

    /// Creates a standardized JSON error envelope: `{"error":{"code":...,"message":...}}`.
    pub fn error_json(status: u16, code: &str, msg: &str) -> Self {
        let payload = JsonValue::object(vec![(
            "error",
            JsonValue::object(vec![
                ("code", JsonValue::Str(code.to_string())),
                ("message", JsonValue::Str(msg.to_string())),
            ]),
        )]);
        Self::json(status, &payload)
    }
}

/// Authenticated access level derived from a Bearer token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthLevel {
    Public,
    ReadOnly,
    Admin,
}

/// Dual-level SHA-256 Bearer token configuration.
#[derive(Debug, Clone, Default)]
pub struct AuthConfig {
    pub admin_token_sha256: Option<String>,
    pub readonly_token_sha256: Option<String>,
}

impl AuthConfig {
    /// Verifies an `Authorization: Bearer <token>` header in constant time against
    /// configured SHA-256 hex digests.
    pub fn verify_bearer(&self, auth_header: Option<&str>) -> AuthLevel {
        let header = match auth_header {
            Some(h) => h.trim(),
            None => return AuthLevel::Public,
        };
        if header.len() <= 7 {
            return AuthLevel::Public;
        }
        let (scheme, rest) = header.split_at(7);
        if !scheme.eq_ignore_ascii_case("bearer ") {
            return AuthLevel::Public;
        }
        let token = rest.trim();
        if token.is_empty() {
            return AuthLevel::Public;
        }

        let digest = sha256_hex(token.as_bytes());
        let digest_bytes = digest.as_bytes();

        let is_admin = match &self.admin_token_sha256 {
            Some(expected) => {
                let norm = expected.trim().to_ascii_lowercase();
                !norm.is_empty() && ct_eq(digest_bytes, norm.as_bytes())
            }
            None => false,
        };

        let is_readonly = match &self.readonly_token_sha256 {
            Some(expected) => {
                let norm = expected.trim().to_ascii_lowercase();
                !norm.is_empty() && ct_eq(digest_bytes, norm.as_bytes())
            }
            None => false,
        };

        if is_admin {
            AuthLevel::Admin
        } else if is_readonly {
            AuthLevel::ReadOnly
        } else {
            AuthLevel::Public
        }
    }
}

/// Configuration for [`HttpServer`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub max_threads: usize,
    pub max_body_bytes: usize,
    pub host_guard: bool,
    pub cors_origins: Vec<String>,
    pub auth: AuthConfig,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:0".to_string(),
            max_threads: 32,
            max_body_bytes: 1024 * 1024,
            host_guard: true,
            cors_origins: Vec::new(),
            auth: AuthConfig::default(),
        }
    }
}

/// Loopback DNS-rebinding `HostGuard`.
///
/// Permits only `localhost`, `127.0.0.1`, or `[::1]` with an optional valid `:port`.
pub fn check_host_header(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() || trimmed != host {
        return false;
    }

    if let Some(rest) = trimmed.strip_prefix("[::1]") {
        if rest.is_empty() {
            return true;
        }
        if let Some(port_str) = rest.strip_prefix(':') {
            return is_valid_port(port_str);
        }
        return false;
    }

    let (hostname, port_opt) = match trimmed.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed, None),
    };

    let host_ok = hostname.eq_ignore_ascii_case("localhost") || hostname == "127.0.0.1";
    if !host_ok {
        return false;
    }

    match port_opt {
        None => true,
        Some(p) => is_valid_port(p),
    }
}

fn is_valid_port(port_str: &str) -> bool {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    match port_str.parse::<u16>() {
        Ok(p) => p > 0,
        Err(_) => false,
    }
}

/// Generates a 16-byte (32 lowercase hex char) cryptographic CSP nonce.
pub fn generate_csp_nonce() -> String {
    random_hex(16)
}

/// Reads a single LF-terminated line bounded to `max_len` bytes, stripping trailing `\r\n` or `\n`.
fn read_line_capped<R: BufRead>(reader: &mut R, max_len: usize) -> Result<Option<String>, String> {
    let mut buf = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| format!("I/O error reading HTTP line: {e}"))?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            if buf.len() + nl_pos + 1 > max_len {
                return Err("HTTP header line exceeds maximum length".to_string());
            }
            buf.extend_from_slice(&available[..nl_pos]);
            reader.consume(nl_pos + 1);
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            break;
        } else {
            let take = available.len();
            if buf.len() + take > max_len {
                return Err("HTTP header line exceeds maximum length".to_string());
            }
            buf.extend_from_slice(available);
            reader.consume(take);
        }
    }
    if buf.contains(&0) || buf.contains(&b'\r') {
        return Err("HTTP header contains disallowed control byte".to_string());
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| "HTTP header is not valid UTF-8".to_string())
}

/// Parses an HTTP/1.1 request from `reader` with strict header and body limits.
///
/// Supports both `Content-Length` and `Transfer-Encoding: chunked` and rejects
/// conflicting framing headers to prevent HTTP request smuggling.
pub fn parse_http_request<R: Read>(reader: &mut R, max_body: usize) -> Result<HttpRequest, String> {
    let mut br = BufReader::new(reader);

    let request_line = read_line_capped(&mut br, MAX_LINE_BYTES)?
        .ok_or_else(|| "empty HTTP request".to_string())?;
    let mut parts = request_line.split(' ');
    let method = parts
        .next()
        .filter(|m| !m.is_empty() && m.bytes().all(is_tchar))
        .ok_or_else(|| "invalid HTTP method".to_string())?
        .to_string();
    let target = parts
        .next()
        .filter(|t| !t.is_empty())
        .ok_or_else(|| "missing HTTP request target".to_string())?;
    let version = parts
        .next()
        .ok_or_else(|| "missing HTTP version".to_string())?;
    if parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return Err("unsupported or malformed HTTP version".to_string());
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.to_string(), String::new()),
    };

    let mut headers: Vec<(String, String)> = Vec::new();
    let mut header_bytes = request_line.len();
    loop {
        let line = read_line_capped(&mut br, MAX_LINE_BYTES)?
            .ok_or_else(|| "unexpected EOF while reading HTTP headers".to_string())?;
        if line.is_empty() {
            break;
        }
        header_bytes = header_bytes.saturating_add(line.len() + 2);
        if header_bytes > MAX_HEADER_BYTES {
            return Err("HTTP headers exceed maximum allowed size".to_string());
        }
        if headers.len() >= MAX_HEADER_COUNT {
            return Err("too many HTTP headers".to_string());
        }
        let (name, val) = line
            .split_once(':')
            .ok_or_else(|| "malformed HTTP header line".to_string())?;
        if name.is_empty() || !name.bytes().all(is_tchar) {
            return Err("invalid HTTP header name".to_string());
        }
        headers.push((name.to_string(), val.trim().to_string()));
    }

    // Framing validation (smuggling prevention).
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding_chunked = false;
    let mut host_count: usize = 0;
    for (k, v) in &headers {
        if k.eq_ignore_ascii_case("host") {
            host_count += 1;
            if host_count > 1 {
                return Err("duplicate Host headers".to_string());
            }
        } else if k.eq_ignore_ascii_case("transfer-encoding") {
            if v.eq_ignore_ascii_case("chunked") {
                transfer_encoding_chunked = true;
            } else {
                return Err(format!("unsupported Transfer-Encoding '{v}'"));
            }
        } else if k.eq_ignore_ascii_case("content-length") {
            if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                return Err("invalid Content-Length header".to_string());
            }
            let parsed: usize = v
                .parse()
                .map_err(|_| "Content-Length overflow".to_string())?;
            match content_length {
                Some(prev) if prev != parsed => {
                    return Err("conflicting Content-Length headers".to_string());
                }
                _ => content_length = Some(parsed),
            }
        }
    }

    if transfer_encoding_chunked && content_length.is_some() {
        return Err("conflicting Transfer-Encoding and Content-Length headers".to_string());
    }

    let body = if transfer_encoding_chunked {
        read_chunked_body(&mut br, max_body)?
    } else if let Some(len) = content_length {
        if len > max_body {
            return Err(format!(
                "PAYLOAD_TOO_LARGE: Content-Length {len} exceeds limit {max_body}"
            ));
        }
        let mut out = Vec::with_capacity(len.min(64 * 1024));
        let mut limited = br.take(len as u64);
        limited
            .read_to_end(&mut out)
            .map_err(|e| format!("failed reading HTTP body: {e}"))?;
        if out.len() != len {
            return Err("truncated HTTP request body".to_string());
        }
        out
    } else {
        Vec::new()
    };

    Ok(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    })
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_body: usize) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    loop {
        let size_line = read_line_capped(reader, MAX_LINE_BYTES)?
            .ok_or_else(|| "unexpected EOF in chunked body".to_string())?;
        let hex_part = match size_line.split_once(';') {
            Some((h, _)) => h.trim(),
            None => size_line.trim(),
        };
        if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid chunk size".to_string());
        }
        let chunk_len =
            usize::from_str_radix(hex_part, 16).map_err(|_| "chunk size overflow".to_string())?;

        if chunk_len == 0 {
            // Consume optional trailer lines until empty line.
            let mut trailer_count = 0usize;
            loop {
                let trailer = read_line_capped(reader, MAX_LINE_BYTES)?;
                match trailer {
                    None => break,
                    Some(t) if t.is_empty() => break,
                    Some(_) => {
                        trailer_count += 1;
                        if trailer_count > MAX_HEADER_COUNT {
                            return Err("too many chunked trailers".to_string());
                        }
                    }
                }
            }
            break;
        }

        let new_len = body
            .len()
            .checked_add(chunk_len)
            .ok_or_else(|| "PAYLOAD_TOO_LARGE: chunked body overflow".to_string())?;
        if new_len > max_body {
            return Err(format!(
                "PAYLOAD_TOO_LARGE: chunked body exceeds limit {max_body}"
            ));
        }

        let mut remaining = chunk_len;
        let mut scratch = [0u8; 8192];
        while remaining > 0 {
            let want = remaining.min(scratch.len());
            reader
                .read_exact(&mut scratch[..want])
                .map_err(|e| format!("truncated chunk data: {e}"))?;
            body.extend_from_slice(&scratch[..want]);
            remaining -= want;
        }

        // Consume mandatory trailing CRLF (or LF) after chunk data.
        let mut crlf = [0u8; 1];
        reader
            .read_exact(&mut crlf)
            .map_err(|_| "missing chunk terminator".to_string())?;
        if crlf[0] == b'\r' {
            reader
                .read_exact(&mut crlf)
                .map_err(|_| "incomplete CRLF chunk terminator".to_string())?;
            if crlf[0] != b'\n' {
                return Err("malformed CRLF chunk terminator".to_string());
            }
        } else if crlf[0] != b'\n' {
            return Err("malformed chunk terminator".to_string());
        }
    }
    Ok(body)
}

fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn sanitize_header_field(s: &str) -> String {
    s.chars()
        .filter(|&c| c != '\r' && c != '\n' && c != '\0')
        .collect()
}

/// Serializes an [`HttpResponse`] onto `writer` using HTTP/1.1 framing.
pub fn write_http_response<W: Write>(writer: &mut W, resp: &HttpResponse) -> io::Result<()> {
    write!(writer, "HTTP/1.1 {} {}\r\n", resp.status, resp.reason)?;

    let mut has_content_length = false;
    let mut has_connection = false;
    for (k, v) in &resp.headers {
        if k.eq_ignore_ascii_case("content-length") {
            has_content_length = true;
        }
        if k.eq_ignore_ascii_case("connection") {
            has_connection = true;
        }
        let clean_k = sanitize_header_field(k);
        let clean_v = sanitize_header_field(v);
        write!(writer, "{clean_k}: {clean_v}\r\n")?;
    }

    if !has_content_length {
        write!(writer, "Content-Length: {}\r\n", resp.body.len())?;
    }
    if !has_connection {
        writer.write_all(b"Connection: close\r\n")?;
    }
    writer.write_all(b"\r\n")?;
    writer.write_all(&resp.body)?;
    writer.flush()
}

struct WorkerSemaphore {
    active: Mutex<usize>,
    condvar: Condvar,
    max: usize,
}

impl WorkerSemaphore {
    fn new(max: usize) -> Self {
        Self {
            active: Mutex::new(0),
            condvar: Condvar::new(),
            max: max.max(1),
        }
    }

    fn acquire(self: &Arc<Self>) -> WorkerPermit {
        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        while *guard >= self.max {
            guard = self.condvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        *guard += 1;
        WorkerPermit {
            sem: Arc::clone(self),
        }
    }

    fn wait_all_idle(&self) {
        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        while *guard > 0 {
            guard = self.condvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct WorkerPermit {
    sem: Arc<WorkerSemaphore>,
}

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        let mut guard = self.sem.active.lock().unwrap_or_else(|e| e.into_inner());
        *guard = guard.saturating_sub(1);
        self.sem.condvar.notify_all();
    }
}

/// Bounded-concurrency pure-std HTTP/1.1 server.
pub struct HttpServer {
    listener: TcpListener,
    config: ServerConfig,
}

impl HttpServer {
    /// Binds to `config.bind_addr` (supports port `0` for ephemeral test ports).
    pub fn bind(config: ServerConfig) -> io::Result<Self> {
        let listener = TcpListener::bind(&config.bind_addr)?;
        Ok(Self { listener, config })
    }

    /// Returns the actual bound local socket address.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Serves incoming HTTP/1.1 requests until `shutdown` becomes `true`, enforcing
    /// bounded worker concurrency via a `Mutex + Condvar` semaphore.
    pub fn serve<F>(self, shutdown: Arc<AtomicBool>, handler: Arc<F>) -> io::Result<()>
    where
        F: Fn(&HttpRequest, AuthLevel) -> HttpResponse + Send + Sync + 'static,
    {
        self.listener.set_nonblocking(true)?;
        let config = Arc::new(self.config);
        let sem = Arc::new(WorkerSemaphore::new(config.max_threads));

        while !shutdown.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    let permit = sem.acquire();
                    let cfg = Arc::clone(&config);
                    let h = Arc::clone(&handler);
                    let _ =
                        thread::Builder::new()
                            .name("velum-http".to_string())
                            .spawn(move || {
                                let _permit = permit;
                                handle_connection(stream, &cfg, h.as_ref());
                            });
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => {
                    if shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
            }
        }

        sem.wait_all_idle();
        Ok(())
    }
}

fn handle_connection<F>(mut stream: TcpStream, config: &ServerConfig, handler: &F)
where
    F: Fn(&HttpRequest, AuthLevel) -> HttpResponse + Send + Sync,
{
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let req = match parse_http_request(&mut stream, config.max_body_bytes) {
        Ok(r) => r,
        Err(msg) => {
            let resp = if msg.starts_with("PAYLOAD_TOO_LARGE:") {
                HttpResponse::error_json(413, "payload_too_large", &msg)
            } else {
                HttpResponse::error_json(400, "bad_request", &msg)
            };
            let _ = write_http_response(&mut stream, &resp);
            return;
        }
    };

    if config.host_guard {
        let mut host_headers = req
            .headers
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case("host"))
            .map(|(_, v)| v.as_str());
        let host_ok = match (host_headers.next(), host_headers.next()) {
            (Some(h), None) => check_host_header(h),
            _ => false,
        };
        if !host_ok {
            let resp = HttpResponse::error_json(
                403,
                "forbidden_host",
                "Host header failed loopback HostGuard check",
            );
            let _ = write_http_response(&mut stream, &resp);
            return;
        }
    }

    let allowed_origin = req.header("origin").and_then(|orig| {
        config
            .cors_origins
            .iter()
            .find(|allowed| allowed.as_str() == orig)
            .cloned()
    });

    if let ("OPTIONS", Some(orig)) = (req.method.as_str(), allowed_origin.as_ref()) {
        let resp = HttpResponse {
            status: 204,
            reason: "No Content",
            headers: vec![
                ("Access-Control-Allow-Origin".to_string(), orig.clone()),
                (
                    "Access-Control-Allow-Methods".to_string(),
                    "GET, POST, PUT, DELETE, OPTIONS".to_string(),
                ),
                (
                    "Access-Control-Allow-Headers".to_string(),
                    "Authorization, Content-Type".to_string(),
                ),
                ("Access-Control-Max-Age".to_string(), "600".to_string()),
                ("Vary".to_string(), "Origin".to_string()),
            ],
            body: Vec::new(),
        };
        let _ = write_http_response(&mut stream, &resp);
        return;
    }

    let auth_level = config.auth.verify_bearer(req.header("authorization"));
    let mut resp = match catch_unwind(AssertUnwindSafe(|| handler(&req, auth_level))) {
        Ok(r) => r,
        Err(_) => HttpResponse::error_json(500, "internal_error", "request handler panicked"),
    };

    if let Some(orig) = allowed_origin {
        resp.headers
            .push(("Access-Control-Allow-Origin".to_string(), orig));
        resp.headers
            .push(("Vary".to_string(), "Origin".to_string()));
    }

    let _ = write_http_response(&mut stream, &resp);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_guard_checks_loopback_only() {
        assert!(check_host_header("localhost"));
        assert!(check_host_header("LOCALHOST:8080"));
        assert!(check_host_header("127.0.0.1"));
        assert!(check_host_header("127.0.0.1:9000"));
        assert!(check_host_header("[::1]"));
        assert!(check_host_header("[::1]:3000"));

        assert!(!check_host_header(""));
        assert!(!check_host_header("evil.com"));
        assert!(!check_host_header("localhost.evil.com"));
        assert!(!check_host_header("127.0.0.1:0"));
        assert!(!check_host_header("127.0.0.1:abc"));
        assert!(!check_host_header("[::1]:99999"));
        assert!(!check_host_header("0.0.0.0:8080"));
    }

    #[test]
    fn parse_chunked_and_reject_smuggling() {
        let raw = b"POST /upload?a=1 HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let mut cursor = &raw[..];
        let req = parse_http_request(&mut cursor, 1024).unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/upload");
        assert_eq!(req.query, "a=1");
        assert_eq!(req.body, b"hello world");

        let smuggle = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        let mut cursor2 = &smuggle[..];
        assert!(parse_http_request(&mut cursor2, 1024).is_err());
    }

    #[test]
    fn bearer_auth_levels() {
        let cfg = AuthConfig {
            admin_token_sha256: Some(sha256_hex(b"super-admin")),
            readonly_token_sha256: Some(sha256_hex(b"read-only-tok")),
        };
        assert_eq!(cfg.verify_bearer(None), AuthLevel::Public);
        assert_eq!(cfg.verify_bearer(Some("Bearer wrong")), AuthLevel::Public);
        assert_eq!(
            cfg.verify_bearer(Some("Bearer read-only-tok")),
            AuthLevel::ReadOnly
        );
        assert_eq!(
            cfg.verify_bearer(Some("bearer super-admin")),
            AuthLevel::Admin
        );
    }

    #[test]
    fn csp_nonce_response_contains_nonce() {
        let nonce = generate_csp_nonce();
        assert_eq!(nonce.len(), 32);
        let resp = HttpResponse::html_with_nonce(200, "<h1>ok</h1>", &nonce);
        let csp = resp
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-security-policy"))
            .map(|(_, v)| v.as_str())
            .unwrap();
        assert!(csp.contains(&format!("'nonce-{nonce}'")));
    }
}
