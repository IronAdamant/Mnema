//! Minimal pure-std HTTP/1.1 response writer, CSP nonce generator,
//! dual-level Bearer SHA-256 authenticator, and bounded-thread server.

use std::io::{self, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use super::crypto::{ct_eq, id_hex, sha256_hex};
pub use super::http_parse::{check_host_header, parse_http_request, HttpRequest};
use super::json::JsonValue;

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
            414 => "URI Too Long",
            415 => "Unsupported Media Type",
            422 => "Unprocessable Content",
            429 => "Too Many Requests",
            431 => "Request Header Fields Too Large",
            500 => "Internal Server Error",
            502 => "Bad Gateway",
            503 => "Service Unavailable",
            504 => "Gateway Timeout",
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
        let bytes = header.as_bytes();
        if bytes.len() <= 7 || !bytes[..7].eq_ignore_ascii_case(b"bearer ") {
            return AuthLevel::Public;
        }
        // First 7 bytes are ASCII ("bearer "), so byte index 7 is a UTF-8 char boundary.
        let token = header[7..].trim();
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

/// Generates a 16-byte (32 lowercase hex char) per-response CSP nonce backed by
/// [`super::crypto::id_hex`] (unique per response; not an OS cryptographic secret on
/// platforms without `/dev/urandom`).
pub fn generate_csp_nonce() -> String {
    id_hex(16)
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

    let mut resp = match catch_unwind(AssertUnwindSafe(|| {
        let auth_level = config.auth.verify_bearer(req.header("authorization"));
        handler(&req, auth_level)
    })) {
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
    fn non_ascii_and_short_authorization_headers_do_not_panic() {
        let cfg = AuthConfig {
            admin_token_sha256: Some(sha256_hex(b"super-admin")),
            readonly_token_sha256: Some(sha256_hex(b"read-only-tok")),
        };
        assert_eq!(
            cfg.verify_bearer(Some("Bearer\u{00e9}x")),
            AuthLevel::Public
        );
        assert_eq!(
            cfg.verify_bearer(Some("\u{00e9}\u{00e9}\u{00e9}\u{00e9}")),
            AuthLevel::Public
        );
        assert_eq!(cfg.verify_bearer(Some("Bearer")), AuthLevel::Public);
        assert_eq!(cfg.verify_bearer(Some("Bearer ")), AuthLevel::Public);
        assert_eq!(
            cfg.verify_bearer(Some("Bearer \u{00e9}x")),
            AuthLevel::Public
        );

        let raw = "GET /whoami HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nAuthorization: Bearer\u{00e9}x\r\n\r\n";
        let mut cursor = raw.as_bytes();
        assert!(
            parse_http_request(&mut cursor, 1024).is_err(),
            "non-ASCII Authorization header must be rejected by parser"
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
