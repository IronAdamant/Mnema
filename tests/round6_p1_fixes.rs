//! Regression tests for Pass 1 adversarial review findings on Mnema.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mnema::config::MnemaConfig;
use mnema::mcp::MnemaMcpServer;
use mnema::mcp_format::{opt_timestamp_ms, parse_timestamp_str};
use mnema::mcp_groups::ToolSurface;
use mnema::serve_auth::{check_csrf_and_host, check_json_content_type};
use mnema::server::MnemaDaemon;
use mnema::velum::crypto::sha256_hex;
use mnema::velum::http::HttpRequest;
use mnema::velum::json::JsonValue;
use mnema::velum::mcp::Access;

static SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "mnema_r6p1_{tag}_{}_{}_{}",
        std::process::id(),
        nanos,
        seq
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn raw_http_request(addr: std::net::SocketAddr, raw: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream.write_all(raw.as_bytes()).unwrap();
    let mut buf = String::new();
    let _ = stream.read_to_string(&mut buf);
    buf
}

#[test]
fn p1_non_ascii_timestamps_and_at_ms_null_never_panic_or_bypass() {
    for bad in [
        "2026-12-😀",
        "2026-12-01T12:34:😀",
        "2026-12-01T12:34:56+0😀:00",
        "😀😀😀😀-12-01",
    ] {
        let err = parse_timestamp_str(bad, "at").expect_err("must reject non-ASCII timestamp");
        assert!(err.contains("at"), "error should name param: {err}");
    }

    // `at_ms: null` alongside invalid `at` must still reject invalid `at`.
    let args = JsonValue::parse(r#"{"at_ms":null,"at":"not-a-time"}"#).unwrap();
    let err = opt_timestamp_ms(&args, "at_ms", Some("at"))
        .expect_err("invalid alias `at` must not be ignored when primary `at_ms` is null");
    assert!(err.contains("at"), "error should name 'at': {err}");
}

#[test]
fn p1_duplicate_csrf_and_content_type_headers_rejected() {
    let dup_origin = HttpRequest {
        method: "POST".into(),
        path: "/remember".into(),
        query: String::new(),
        headers: vec![
            ("Host".into(), "127.0.0.1:4190".into()),
            ("Origin".into(), "http://127.0.0.1:4190".into()),
            ("Origin".into(), "https://evil.example".into()),
        ],
        body: Vec::new(),
    };
    let resp = check_csrf_and_host(&dup_origin, true).expect("duplicate Origin must fail");
    assert_eq!(resp.status, 403);

    let dup_fetch = HttpRequest {
        method: "POST".into(),
        path: "/remember".into(),
        query: String::new(),
        headers: vec![
            ("Host".into(), "127.0.0.1:4190".into()),
            ("Sec-Fetch-Site".into(), "same-origin".into()),
            ("Sec-Fetch-Site".into(), "cross-site".into()),
        ],
        body: Vec::new(),
    };
    let resp2 = check_csrf_and_host(&dup_fetch, true).expect("duplicate Sec-Fetch-Site must fail");
    assert_eq!(resp2.status, 403);

    let dup_ct = HttpRequest {
        method: "POST".into(),
        path: "/remember".into(),
        query: String::new(),
        headers: vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Type".into(), "text/plain".into()),
        ],
        body: Vec::new(),
    };
    let resp3 = check_json_content_type(&dup_ct).expect("duplicate Content-Type must fail");
    assert_eq!(resp3.status, 415);
}

#[test]
fn p1_mcp_strict_validation_across_non_core_tools_and_clean_descriptions() {
    let home = temp_dir("mcp_strict");
    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let surface = ToolSurface::parse(Some("all,aliases"), None).unwrap();
    let mcp = MnemaMcpServer::open_with_surface(cfg, Access::ReadWrite, surface).unwrap();

    // Verify `tools/list` (all 42 incl. aliases) has zero "semantic" claims and zero P1-P5/Patch- labels.
    let list_resp = mcp
        .dispatch_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#)
        .unwrap();
    let list_lower = list_resp.to_lowercase();
    assert!(
        !list_lower.contains("semantic"),
        "tools/list must not claim semantic search: {list_resp}"
    );
    for forbidden in ["P1 ", "P2 ", "P3 ", "P4 ", "P5 ", "Patch-"] {
        assert!(
            !list_resp.contains(forbidden),
            "tools/list must not contain private label '{forbidden}'"
        );
    }

    // Non-ASCII `at` and `at_ms: null` + invalid `at` must return isError without panicking.
    for (id, call) in [
        (
            2,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"hello","at":"2026-12-😀"}}}"#,
        ),
        (
            3,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"hello","at_ms":null,"at":"not-a-time"}}}"#,
        ),
        (
            4,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mnema_timeline","arguments":{"bogus":1}}}"#,
        ),
        (
            5,
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mnema_provenance","arguments":{"id":"abc","bogus":true}}}"#,
        ),
        (
            6,
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mnema_link","arguments":{"source":"a","target":"b","extra":1}}}"#,
        ),
        (
            7,
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mnema_doc_search","arguments":{"query":"abc","limit":"ten"}}}"#,
        ),
        (
            8,
            r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"mnema_stats","arguments":{"bogus":1}}}"#,
        ),
        (
            9,
            r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"mnema_tags","arguments":{"bogus":1}}}"#,
        ),
        (
            10,
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"mnema_conflict_candidates","arguments":{"threshold":5.0}}}"#,
        ),
    ] {
        let resp = mcp.dispatch_line(call).unwrap();
        assert!(
            resp.contains("\"isError\":true"),
            "call {id} must fail validation with isError:true, got: {resp}"
        );
    }
}

#[test]
fn p1_http_dream_validates_params_and_reports_pruned_ids_and_rejects_dup_origin() {
    let home = temp_dir("http_dream");
    let mut cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let tok = "p1-test-token-1234567890abcdef";
    cfg.server_bind = "127.0.0.1:0".to_string();
    cfg.admin_token_sha256 = Some(sha256_hex(tok.as_bytes()));
    let daemon = MnemaDaemon::bind(cfg).unwrap();
    let addr = daemon.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bg = Arc::clone(&shutdown);
    let handle = std::thread::spawn(move || {
        let _ = daemon.serve(shutdown_bg);
    });

    // Duplicate Origin header must return 403.
    let body_mem = r#"{"content":"dream test note"}"#;
    let dup_req = format!(
        "POST /remember HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {tok}\r\nOrigin: http://127.0.0.1:{}\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_mem}",
        addr.port(),
        addr.port(),
        body_mem.len()
    );
    let dup_resp = raw_http_request(addr, &dup_req);
    assert!(
        dup_resp.starts_with("HTTP/1.1 403"),
        "duplicate Origin must be rejected with 403, got: {dup_resp}"
    );

    // Non-ASCII `at` on POST /recall returns 400 (never 500 panic!).
    let bad_at = r#"{"query":"dream","at":"2026-12-😀"}"#;
    let bad_at_req = format!(
        "POST /recall HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_at}",
        addr.port(),
        bad_at.len()
    );
    let bad_at_resp = raw_http_request(addr, &bad_at_req);
    assert!(
        bad_at_resp.starts_with("HTTP/1.1 400"),
        "non-ASCII `at` must return 400, got: {bad_at_resp}"
    );

    // POST /dream with mistyped dry_run returns 400.
    let bad_dream = r#"{"dry_run":"no"}"#;
    let bad_dream_req = format!(
        "POST /dream HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_dream}",
        addr.port(),
        bad_dream.len()
    );
    let bad_dream_resp = raw_http_request(addr, &bad_dream_req);
    assert!(
        bad_dream_resp.starts_with("HTTP/1.1 400"),
        "mistyped POST /dream dry_run must return 400, got: {bad_dream_resp}"
    );

    // POST /dream with valid params returns min_age_days and pruned_ids.
    let ok_dream = r#"{"dry_run":false,"min_age_days":15}"#;
    let ok_dream_req = format!(
        "POST /dream HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ok_dream}",
        addr.port(),
        ok_dream.len()
    );
    let ok_dream_resp = raw_http_request(addr, &ok_dream_req);
    assert!(
        ok_dream_resp.starts_with("HTTP/1.1 200"),
        "valid POST /dream must return 200, got: {ok_dream_resp}"
    );
    assert!(
        ok_dream_resp.contains("\"min_age_days\":15") && ok_dream_resp.contains("\"pruned_ids\""),
        "POST /dream must report min_age_days and pruned_ids: {ok_dream_resp}"
    );

    // Wave 2 Velum fix (rev-mnema-p1 Finding 2): non-ASCII Authorization headers where byte 7
    // falls inside a UTF-8 char must return HTTP 400/401 cleanly without panicking or dropping TCP!
    for bad_auth in ["😀😀", "Beare😀x", "Bearer 😀token"] {
        let req = format!(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: {bad_auth}\r\nConnection: close\r\n\r\n",
            addr.port()
        );
        let resp = raw_http_request(addr, &req);
        assert!(
            resp.starts_with("HTTP/1.1 400") || resp.starts_with("HTTP/1.1 401"),
            "non-ASCII Authorization '{bad_auth}' must return 400/401 cleanly (no panic), got: {resp}"
        );
        let auth_cfg = mnema::velum::http::AuthConfig {
            admin_token_sha256: Some(sha256_hex(tok.as_bytes())),
            readonly_token_sha256: None,
        };
        assert_eq!(
            auth_cfg.verify_bearer(Some(bad_auth)),
            mnema::velum::http::AuthLevel::Public
        );
    }

    // Viewer refuses short tokens and non-loopback binds (and never silently falls back to weak RNG).
    let short_err = mnema::viewer::ViewerServer::bind_with_token(
        home.clone(),
        "127.0.0.1:0",
        Some("short".into()),
    )
    .err()
    .expect("short viewer token must be refused");
    assert!(short_err.contains("at least 16"));

    let remote_err = mnema::viewer::ViewerServer::bind_with_token(
        home.clone(),
        "0.0.0.0:0",
        Some("valid-viewer-token-1234567890".into()),
    )
    .err()
    .expect("non-loopback viewer bind must be refused");
    assert!(remote_err.contains("localhost-only"));

    shutdown.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(addr);
    let _ = handle.join();
}

#[test]
fn p2_fixes_viewer_token_charset_null_aliases_links_search_sources_and_http_routes() {
    let home = temp_dir("p2_fixes");
    let mut cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let tok = "p2-test-token-1234567890abcdef";
    cfg.server_bind = "127.0.0.1:0".to_string();
    cfg.admin_token_sha256 = Some(sha256_hex(tok.as_bytes()));

    // 1. Viewer token rejects non-ASCII (even >=16 UTF-8 bytes) and Set-Cookie delimiters.
    for bad_tok in [
        "😀😀😀😀",
        "0123456789abcdef; Path=/evil",
        "0123456789abcdef,evil",
        "0123456789abcdef\"evil",
        "0123456789abcdef\\evil",
        "0123456789abcdef evil",
    ] {
        let err = mnema::viewer::ViewerServer::bind_with_token(
            home.clone(),
            "127.0.0.1:0",
            Some(bad_tok.into()),
        )
        .err()
        .unwrap_or_else(|| panic!("viewer token '{bad_tok}' must be refused"));
        assert!(
            err.contains("printable ASCII"),
            "unexpected error for '{bad_tok}': {err}"
        );
    }

    // 2. MCP null-primary aliases, links[] strictness, and mnema_search sources validation.
    let surface = ToolSurface::parse(Some("all,aliases"), None).unwrap();
    let mcp = MnemaMcpServer::open_with_surface(cfg.clone(), Access::ReadWrite, surface).unwrap();
    let r1 = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"anchor record for links"}}}"#,
        )
        .unwrap();
    let r1_parsed = JsonValue::parse(&r1).unwrap();
    let r1_text = r1_parsed
        .get("result")
        .and_then(|v| v.get("content"))
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(|v| v.get("text"))
        .and_then(JsonValue::as_str)
        .unwrap();
    let r1_body = r1_text
        .strip_prefix("<stored-data>\n")
        .and_then(|s| s.strip_suffix("\n</stored-data>"))
        .unwrap_or(r1_text);
    let anchor_id = JsonValue::parse(r1_body)
        .unwrap()
        .get("id")
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_string();

    for (id, call) in [
        (
            2,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"anchor","salience_override":null,"salience":"bad"}}}"#.to_string(),
        ),
        (
            3,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"anchor","recency_override":null,"recency":"bad"}}}"#.to_string(),
        ),
        (
            4,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"anchor","pack_budget":null,"pack":"bad"}}}"#.to_string(),
        ),
        (
            5,
            format!(
                r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"mnema_remember","arguments":{{"content":"bad link type","links":[{{"target":"{anchor_id}","edge_type":123}}]}}}}}}"#
            ),
        ),
        (
            6,
            format!(
                r#"{{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{{"name":"mnema_remember","arguments":{{"content":"bad link key","links":[{{"target":"{anchor_id}","bogus":true}}]}}}}}}"#
            ),
        ),
        (
            7,
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mnema_search","arguments":{"query":"anchor","sources":["bogus_source"]}}}"#.to_string(),
        ),
    ] {
        let resp = mcp.dispatch_line(&call).unwrap();
        assert!(
            resp.contains("\"isError\":true"),
            "call {id} must fail strict validation, got: {resp}"
        );
    }

    // 3. HTTP POST /link and POST /tandem/sync reject unknown/mistyped params with 400.
    drop(mcp);
    let daemon = MnemaDaemon::bind(cfg).unwrap();
    let addr = daemon.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bg = Arc::clone(&shutdown);
    let handle = std::thread::spawn(move || {
        let _ = daemon.serve(shutdown_bg);
    });

    for (path, body) in [
        (
            "/link",
            format!(r#"{{"source":"{anchor_id}","target":"{anchor_id}","edge_type":123}}"#),
        ),
        (
            "/link",
            format!(r#"{{"source":"{anchor_id}","target":"{anchor_id}","bogus":true}}"#),
        ),
        ("/tandem/sync", r#"{"bogus":1}"#.to_string()),
        ("/tandem/sync", r#"{"roots":123}"#.to_string()),
    ] {
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {tok}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            addr.port(),
            body.len()
        );
        let resp = raw_http_request(addr, &req);
        assert!(
            resp.starts_with("HTTP/1.1 400"),
            "POST {path} with {body} must return 400, got: {resp}"
        );
    }

    shutdown.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(addr);
    let _ = handle.join();
}
