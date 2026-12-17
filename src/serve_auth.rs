//! Mandatory authentication, loopback/non-loopback bind guards, and CSRF checks for `mnema-serve`.
//!
//! Security invariants:
//! - No HTTP request is ever served without a configured Bearer token.
//! - Non-loopback binds (`0.0.0.0`, LAN IPs, etc.) are refused unless an owner-supplied token
//!   is configured in `mnema.toml` or via `MNEMA_ADMIN_TOKEN` / `MNEMA_TOKEN`.
//! - On Unix, a loopback bind without a configured token reads 32 bytes from `/dev/urandom` on
//!   first start, persists the token to `<MNEMA_HOME>/serve.token` (mode `0600`), and stores its
//!   SHA-256 digest in memory.
//! - On Windows, where `std` has no CSPRNG file handle, starting without an owner-supplied token
//!   is refused with a single-line instruction explaining how to supply one.
//! - Cross-site browser requests are refused by checking `Host`, `Origin`, `Sec-Fetch-Site`,
//!   and requiring `Content-Type: application/json` for all write endpoints.

use std::net::{IpAddr, SocketAddr};
use std::path::Path;

use crate::config::MnemaConfig;
use crate::velum::crypto::sha256_hex;
use crate::velum::http::{check_host_header, HttpRequest, HttpResponse};

/// Result of resolving or provisioning `mnema-serve` authentication credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedServeAuth {
    pub admin_token_sha256: Option<String>,
    pub readonly_token_sha256: Option<String>,
    /// Set when a new token file was generated on first start (Unix loopback only).
    pub generated_token_path: Option<std::path::PathBuf>,
}

/// Returns `true` if `bind_addr` targets a loopback interface (`127.0.0.1`, `::1`, or `localhost`).
pub fn is_loopback_bind(bind_addr: &str) -> bool {
    let trimmed = bind_addr.trim();
    if trimmed.is_empty() {
        return false;
    }
    if let Ok(sock) = trimmed.parse::<SocketAddr>() {
        return sock.ip().is_loopback();
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return ip.is_loopback();
    }
    if let Some(rest) = trimmed.strip_prefix("[::1]") {
        return rest.is_empty() || rest.starts_with(':');
    }
    let host = match trimmed.rsplit_once(':') {
        Some((h, _)) => h,
        None => trimmed,
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1"
}

fn read_nonempty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Populate `config.admin_token_sha256` / `readonly_token_sha256` from environment variables
/// when not already set in `mnema.toml`.
pub fn apply_env_tokens(cfg: &mut MnemaConfig) {
    if cfg.admin_token_sha256.is_none() {
        if let Some(raw) =
            read_nonempty_env("MNEMA_ADMIN_TOKEN").or_else(|| read_nonempty_env("MNEMA_TOKEN"))
        {
            cfg.admin_token_sha256 = Some(sha256_hex(raw.as_bytes()));
        } else if let Some(hash) = read_nonempty_env("MNEMA_ADMIN_TOKEN_SHA256") {
            cfg.admin_token_sha256 = Some(hash.to_ascii_lowercase());
        }
    }
    if cfg.readonly_token_sha256.is_none() {
        if let Some(raw) = read_nonempty_env("MNEMA_READONLY_TOKEN") {
            cfg.readonly_token_sha256 = Some(sha256_hex(raw.as_bytes()));
        } else if let Some(hash) = read_nonempty_env("MNEMA_READONLY_TOKEN_SHA256") {
            cfg.readonly_token_sha256 = Some(hash.to_ascii_lowercase());
        }
    }
}

/// Ensure `mnema-serve` has mandatory auth configured before serving any request.
///
/// - Refuses non-loopback binds without an owner-supplied token on every platform.
/// - On Unix loopback binds, generates or reuses `<home_dir>/serve.token` (`0600`) from
///   `/dev/urandom` if no token was configured.
/// - On Windows, refuses to start without an owner-supplied token with a 1-line how-to.
pub fn ensure_serve_auth(
    cfg: &mut MnemaConfig,
    bind_addr: &str,
) -> Result<ResolvedServeAuth, String> {
    apply_env_tokens(cfg);

    let has_owner_token = cfg
        .admin_token_sha256
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || cfg
            .readonly_token_sha256
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());

    let loopback = is_loopback_bind(bind_addr);

    if !loopback && !has_owner_token {
        return Err(format!(
            "refusing non-loopback bind '{bind_addr}' without an auth token; set MNEMA_ADMIN_TOKEN or [auth] admin_token_sha256 in mnema.toml"
        ));
    }

    if has_owner_token {
        return Ok(ResolvedServeAuth {
            admin_token_sha256: cfg.admin_token_sha256.clone(),
            readonly_token_sha256: cfg.readonly_token_sha256.clone(),
            generated_token_path: None,
        });
    }

    // No owner-supplied token on loopback: use OS CSPRNG on Unix, refuse cleanly on Windows.
    #[cfg(unix)]
    {
        let token_path = cfg.home_dir.join("serve.token");
        let token = load_or_create_unix_token(&token_path)?;
        let digest = sha256_hex(token.as_bytes());
        cfg.admin_token_sha256 = Some(digest.clone());
        Ok(ResolvedServeAuth {
            admin_token_sha256: Some(digest),
            readonly_token_sha256: cfg.readonly_token_sha256.clone(),
            generated_token_path: Some(token_path),
        })
    }

    #[cfg(not(unix))]
    {
        let _ = &cfg.home_dir;
        Err(
            "mnema-serve requires an auth token on Windows; set MNEMA_ADMIN_TOKEN (or [auth] admin_token_sha256 in mnema.toml) and retry"
                .to_string(),
        )
    }
}

#[cfg(unix)]
fn load_or_create_unix_token(token_path: &Path) -> Result<String, String> {
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::os::unix::fs::OpenOptionsExt;

    if token_path.exists() {
        let existing = fs::read_to_string(token_path)
            .map_err(|e| format!("failed to read auth token '{}': {e}", token_path.display()))?;
        let trimmed = existing.trim().to_string();
        if trimmed.len() >= 32 {
            return Ok(trimmed);
        }
    }

    if let Some(parent) = token_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed to create directory '{}' for serve.token: {e}",
                parent.display()
            )
        })?;
    }

    let mut raw = [0u8; 32];
    let mut urandom = File::open("/dev/urandom")
        .map_err(|e| format!("cannot open /dev/urandom to generate auth token: {e}"))?;
    urandom
        .read_exact(&mut raw)
        .map_err(|e| format!("cannot read 32 bytes from /dev/urandom: {e}"))?;
    let hex_token = crate::velum::crypto::hex_encode(&raw);

    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(token_path)
        .map_err(|e| format!("failed to write '{}': {e}", token_path.display()))?;
    file.write_all(format!("{hex_token}\n").as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("failed to flush '{}': {e}", token_path.display()))?;
    Ok(hex_token)
}

/// Validates `Host`, `Origin`, and `Sec-Fetch-Site` headers against cross-site request forgery.
pub fn check_csrf_and_host(req: &HttpRequest, loopback_only: bool) -> Option<HttpResponse> {
    let mut host_headers = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("host"))
        .map(|(_, v)| v.as_str());
    let host = match (host_headers.next(), host_headers.next()) {
        (Some(h), None) if !h.trim().is_empty() => h.trim(),
        _ => {
            return Some(HttpResponse::error_json(
                403,
                "forbidden_host",
                "missing or duplicate Host header",
            ));
        }
    };

    if loopback_only && !check_host_header(host) {
        return Some(HttpResponse::error_json(
            403,
            "forbidden_host",
            "Host header failed loopback HostGuard check",
        ));
    }
    if host.bytes().any(|b| b <= 0x20 || b == b'/' || b == b'@') {
        return Some(HttpResponse::error_json(
            403,
            "forbidden_host",
            "malformed Host header",
        ));
    }

    let mut fetch_sites = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("sec-fetch-site"))
        .map(|(_, v)| v.trim());
    if let Some(first_site) = fetch_sites.next() {
        if fetch_sites.next().is_some() {
            return Some(HttpResponse::error_json(
                403,
                "forbidden_origin",
                "duplicate Sec-Fetch-Site header rejected",
            ));
        }
        if first_site.eq_ignore_ascii_case("cross-site") {
            return Some(HttpResponse::error_json(
                403,
                "forbidden_origin",
                "cross-site Sec-Fetch-Site request rejected",
            ));
        }
    }

    let mut origins = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("origin"))
        .map(|(_, v)| v.trim());
    if let Some(first_origin) = origins.next() {
        if origins.next().is_some() {
            return Some(HttpResponse::error_json(
                403,
                "forbidden_origin",
                "duplicate Origin header rejected",
            ));
        }
        if !origin_matches_host(first_origin, host) {
            return Some(HttpResponse::error_json(
                403,
                "forbidden_origin",
                "cross-site Origin header rejected",
            ));
        }
    }

    None
}

/// Returns `true` only when `origin` has scheme `http://` or `https://` and its authority
/// matches `host` exactly (case-insensitive on hostname, exact on port).
pub fn origin_matches_host(origin: &str, host: &str) -> bool {
    if origin.is_empty() || origin.eq_ignore_ascii_case("null") {
        return false;
    }
    let rest = if let Some(r) = origin.strip_prefix("http://") {
        r
    } else if let Some(r) = origin.strip_prefix("https://") {
        r
    } else {
        return false;
    };
    if rest.contains('/') || rest.contains('?') || rest.contains('#') || rest.contains('@') {
        return false;
    }
    rest.eq_ignore_ascii_case(host)
}

/// Require `Content-Type: application/json` (with optional parameters like `; charset=utf-8`)
/// for mutating HTTP requests so browser simple requests (`text/plain`, form posts) are refused.
pub fn check_json_content_type(req: &HttpRequest) -> Option<HttpResponse> {
    let mut cts = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        .map(|(_, v)| v.as_str());
    let ct = match (cts.next(), cts.next()) {
        (Some(v), None) => v,
        (Some(_), Some(_)) => {
            return Some(HttpResponse::error_json(
                415,
                "unsupported_media_type",
                "duplicate Content-Type header rejected",
            ));
        }
        _ => {
            return Some(HttpResponse::error_json(
                415,
                "unsupported_media_type",
                "Content-Type must be application/json for write endpoints",
            ));
        }
    };
    let media_type = ct.split(';').next().unwrap_or("").trim();
    if !media_type.eq_ignore_ascii_case("application/json") {
        return Some(HttpResponse::error_json(
            415,
            "unsupported_media_type",
            "Content-Type must be application/json for write endpoints",
        ));
    }
    None
}

/// Read an optional local token saved by Unix loopback auto-provisioning.
pub fn read_local_serve_token(home_dir: &Path) -> Option<String> {
    std::fs::read_to_string(home_dir.join("serve.token"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::velum::crypto::random_hex;

    fn req_with_headers(method: &str, path: &str, headers: Vec<(&str, &str)>) -> HttpRequest {
        HttpRequest {
            method: method.to_string(),
            path: path.to_string(),
            query: String::new(),
            headers: headers
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            body: Vec::new(),
        }
    }

    #[test]
    fn loopback_detection_and_non_loopback_refusal_without_token() {
        assert!(is_loopback_bind("127.0.0.1:4190"));
        assert!(is_loopback_bind("127.0.0.1:0"));
        assert!(is_loopback_bind("localhost:4190"));
        assert!(is_loopback_bind("[::1]:4190"));
        assert!(!is_loopback_bind("0.0.0.0:4190"));
        assert!(!is_loopback_bind("[::]:4190"));
        assert!(!is_loopback_bind("192.168.1.10:4190"));

        let dir = std::env::temp_dir().join(format!("mnema-auth-test-{}", random_hex(6)));
        let mut cfg = MnemaConfig::verbatim_default(dir);
        let err = ensure_serve_auth(&mut cfg, "0.0.0.0:4190").unwrap_err();
        assert!(err.contains("non-loopback"));
        assert!(err.contains("MNEMA_ADMIN_TOKEN"));
    }

    #[test]
    fn default_bind_without_token_behaves_safely_per_platform() {
        let dir = std::env::temp_dir().join(format!("mnema-auth-plat-{}", random_hex(6)));
        let _ = std::fs::create_dir_all(&dir);
        let mut cfg = MnemaConfig::verbatim_default(dir.clone());
        let res = ensure_serve_auth(&mut cfg, "127.0.0.1:4190");
        #[cfg(unix)]
        {
            let resolved =
                res.expect("unix loopback should auto-provision token from /dev/urandom");
            assert!(resolved.admin_token_sha256.is_some());
            assert!(dir.join("serve.token").is_file());
        }
        #[cfg(not(unix))]
        {
            let err = res.expect_err("windows must refuse without owner-supplied token");
            assert!(err.contains("MNEMA_ADMIN_TOKEN"));
            assert!(!err.contains('\n'), "error must be a single line: {err}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn csrf_origin_host_and_json_content_type_guards() {
        let evil_origin = req_with_headers(
            "POST",
            "/remember",
            vec![
                ("Host", "127.0.0.1:4190"),
                ("Origin", "https://evil.example"),
                ("Content-Type", "application/json"),
            ],
        );
        assert_eq!(check_csrf_and_host(&evil_origin, true).unwrap().status, 403);

        let null_origin = req_with_headers(
            "POST",
            "/remember",
            vec![("Host", "127.0.0.1:4190"), ("Origin", "null")],
        );
        assert_eq!(check_csrf_and_host(&null_origin, true).unwrap().status, 403);

        let cross_site = req_with_headers(
            "POST",
            "/remember",
            vec![("Host", "127.0.0.1:4190"), ("Sec-Fetch-Site", "cross-site")],
        );
        assert_eq!(check_csrf_and_host(&cross_site, true).unwrap().status, 403);

        let same_origin = req_with_headers(
            "POST",
            "/remember",
            vec![
                ("Host", "127.0.0.1:4190"),
                ("Origin", "http://127.0.0.1:4190"),
                ("Content-Type", "application/json; charset=utf-8"),
            ],
        );
        assert!(check_csrf_and_host(&same_origin, true).is_none());
        assert!(check_json_content_type(&same_origin).is_none());

        let text_plain = req_with_headers(
            "POST",
            "/remember",
            vec![("Host", "127.0.0.1:4190"), ("Content-Type", "text/plain")],
        );
        assert_eq!(check_json_content_type(&text_plain).unwrap().status, 415);

        let missing_ct = req_with_headers("POST", "/remember", vec![("Host", "127.0.0.1:4190")]);
        assert_eq!(check_json_content_type(&missing_ct).unwrap().status, 415);
    }
}
