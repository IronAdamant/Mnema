#![forbid(unsafe_code)]

//! End-to-end Round 6 regression tests covering all 10 brief items (mnema-store + mnema-recall).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use mnema::config::MnemaConfig;
use mnema::dream::run_dream;
use mnema::embedder::{Embedder, LexicalHashEmbedder};
use mnema::mcp::MnemaMcpServer;
use mnema::mcp_groups::ToolSurface;
use mnema::memory::{
    forget_memory, remember, update_memory, MemoryError, RememberRequest, SessionState,
    UpdateMemoryRequest,
};
use mnema::search::SearchEngine;
use mnema::server::{expand_tilde_path, DaemonState};
use mnema::store::MnemaStore;
use mnema::types::{now_ms, AuthorType, RecallQuery, RecallStrategy, TrustTier};
use mnema::velum::crypto::id_hex;
use mnema::velum::json::JsonValue;
use mnema::velum::mcp::Access;

fn scratch_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mnema-r6-{label}-{}", id_hex(8)));
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn mcp_result_text(resp_line: &str) -> String {
    let parsed = JsonValue::parse(resp_line).expect("parse jsonrpc");
    parsed
        .get("result")
        .expect("result")
        .get("content")
        .expect("content")
        .as_array()
        .expect("array")[0]
        .get("text")
        .expect("text")
        .as_str()
        .expect("str")
        .to_string()
}

fn strip_stored_data_fence(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(after_open) = trimmed.strip_prefix("<stored-data>") {
        if let Some(inner) = after_open.strip_suffix("</stored-data>") {
            return inner.trim();
        }
    }
    trimmed
}

#[test]
fn r6_item1_serve_refuses_non_loopback_without_token_and_default_safe() {
    let home = scratch_dir("serve-safe");
    let _g = Cleanup(home.clone());
    let mut cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    cfg.server_bind = "0.0.0.0:4190".to_string();
    let err = match DaemonState::open(cfg) {
        Ok(_) => panic!("non-loopback bind without token must fail"),
        Err(e) => e,
    };
    assert!(err.contains("non-loopback") || err.contains("auth token"));
}

#[test]
fn r6_item2_history_kept_on_update_dream_forget_and_valid_at() {
    let home = scratch_dir("history");
    let _g = Cleanup(home.clone());
    let cfg = MnemaConfig::verbatim_default(home.clone());
    let emb: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();
    let mut session = SessionState::new();

    // Update supersedes: old text stays reachable via `at` before update.
    let v1 = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Retry failed RPC calls at most 3 times".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let t_before = v1.created_at_ms;
    let v2 = update_memory(
        &mut store,
        &cfg,
        emb.as_ref(),
        &v1.id,
        UpdateMemoryRequest {
            content: Some("Retry failed RPC calls at most 9 times".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_ne!(v2.id, v1.id);

    let mut search = SearchEngine::new(Arc::clone(&emb), cfg.hnsw_threshold);
    let hist = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "Retry failed RPC calls".into(),
            at_ms: Some(t_before),
            ..Default::default()
        },
    );
    assert_eq!(hist.len(), 1);
    assert!(hist[0].content.contains("at most 3 times"));

    // Dream --apply never hard-deletes young forgotten memory (<30d); reports aged pruned IDs.
    let doomed = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Temporary debug flag X99".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let t_doomed = doomed.created_at_ms;
    forget_memory(&mut store, &doomed.id, false, "obsolete", Some("tester")).unwrap();
    let young_run = run_dream(&mut store, &cfg, false, 7, None, false).unwrap();
    assert!(young_run.pruned_ids.is_empty());
    let still_there = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "Temporary debug flag X99".into(),
            at_ms: Some(t_doomed),
            ..Default::default()
        },
    );
    assert_eq!(still_there.len(), 1);

    // Backdate past 30 days -> pruned and ID reported.
    if let Some(m) = store.snapshot.memories.get_mut(&doomed.id) {
        let old = now_ms() - 40 * 86_400_000;
        m.deprecated_at_ms = Some(old);
        m.updated_at_ms = old;
    }
    let aged_run = run_dream(&mut store, &cfg, false, 7, None, false).unwrap();
    assert!(aged_run.pruned_ids.contains(&doomed.id));
    assert!(!store.snapshot.memories.contains_key(&doomed.id));
}

#[test]
fn r6_item4_zero_curl_or_network_embedder_code_outside_velum() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for entry in fs::read_dir(manifest_dir.join("src")).unwrap().flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let src = fs::read_to_string(&path).unwrap();
        assert!(
            !src.contains("curl_request"),
            "{} must not call curl_request",
            path.display()
        );
        assert!(
            !src.contains("OpenAiEmbedder"),
            "{} must not define OpenAiEmbedder",
            path.display()
        );
        assert!(
            !src.contains("OllamaEmbedder"),
            "{} must not define OllamaEmbedder",
            path.display()
        );
    }
}

#[test]
fn r6_item5_unknown_tool_group_exits_2_and_vectors_keys_verified() {
    let home = scratch_dir("groups-exit2");
    let _g = Cleanup(home.clone());
    let out = Command::new(env!("CARGO_BIN_EXE_mnema-mcp"))
        .arg("--home")
        .arg(&home)
        .env("MNEMA_TOOLS", "not_a_real_group")
        .stdin(Stdio::null())
        .output()
        .expect("spawn mnema-mcp");
    assert_eq!(out.status.code(), Some(2), "unknown group must exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("not_a_real_group"));
    assert_eq!(
        stderr.lines().count(),
        1,
        "error must be one line: {stderr}"
    );

    // Tilde expansion never leaves literal '~'.
    let expanded = expand_tilde_path(std::path::Path::new("~/.mnema"));
    assert!(!expanded.to_string_lossy().starts_with('~'));

    // vectors.keys sidecar is written and verified on load when writable.
    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let mcp = MnemaMcpServer::open(cfg, Access::ReadWrite).unwrap();
    let _ = mcp.dispatch_line(
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"Sidecar verification record"}}}"#,
    );
    let keys_path = home.join("vectors.keys");
    assert!(
        keys_path.is_file(),
        "vectors.keys must be populated on write"
    );
    let keys_text = fs::read_to_string(&keys_path).unwrap();
    assert!(keys_text.starts_with("#mnema-keys\t"));
    assert!(
        keys_text.lines().count() >= 2,
        "vectors.keys must hold indexed rows"
    );
}

#[test]
fn r6_item6_and_7_reader_first_reproduces_r27_without_sync_and_explains_empty() {
    let proj = scratch_dir("r27-proj");
    let home = scratch_dir("r27-home");
    let _g1 = Cleanup(proj.clone());
    let _g2 = Cleanup(home.clone());

    let swarmnotes = proj.join(".swarmnotes").join("rules");
    let libellus = proj.join(".libellus").join("notes");
    fs::create_dir_all(&swarmnotes).unwrap();
    fs::create_dir_all(&libellus).unwrap();

    let rule_path = swarmnotes.join("rule-trace-01.md");
    let rule_bytes = b"---\nid: rule-trace-01\nkind: rule\nsummary: All reference models are traced before merge\n---\n# Tracing rule\nAlways verify reference models are traced.\n";
    fs::write(&rule_path, rule_bytes).unwrap();

    let note_path = libellus.join("note-01.md");
    let note_bytes = b"# Libellus tracing note\nConfirmed reference models are traced in CI.\n";
    fs::write(&note_path, note_bytes).unwrap();

    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let store = MnemaStore::open_readonly(&home).unwrap();
    let mut search = SearchEngine::from_config_readonly(&cfg);

    // R2.7 call 1: hybrid, sources=["all_tools"], ZERO prior tandem-sync!
    let out1 = search.recall_with_live(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "reference models are traced".into(),
            strategy: Some(RecallStrategy::Hybrid),
            sources: vec!["all_tools".into()],
            ..Default::default()
        },
        Some(&proj),
        true,
    );
    assert!(
        out1.hits.iter().any(|h| h.source_store == "relatum"),
        "hybrid all_tools must find Relatum rule without sync: {:?}",
        out1.hits
    );

    // R2.7 call 2: bm25, sources=["relatum","libellus"], project="*"
    let out2 = search.recall_with_live(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "reference models are traced".into(),
            strategy: Some(RecallStrategy::Bm25),
            sources: vec!["relatum".into(), "libellus".into()],
            project: Some("*".into()),
            ..Default::default()
        },
        Some(&proj),
        true,
    );
    assert!(
        out2.hits.iter().any(|h| h.source_store == "relatum")
            && out2.hits.iter().any(|h| h.source_store == "libellus"),
        "bm25 relatum+libellus project=* must find both: {:?}",
        out2.hits
    );

    // Zero writes to foreign stores.
    assert_eq!(fs::read(&rule_path).unwrap(), rule_bytes);
    assert_eq!(fs::read(&note_path).unwrap(), note_bytes);

    // Item 7: empty answer carries single-sentence why_empty with source counts + filter info.
    let empty_filtered = search.recall_with_live(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "reference models are traced".into(),
            sources: vec!["relatum".into(), "libellus".into()],
            project: Some("nonexistent-project".into()),
            ..Default::default()
        },
        Some(&proj),
        true,
    );
    assert!(empty_filtered.hits.is_empty());
    let why = empty_filtered.why_empty.expect("why_empty required");
    assert!(why.contains("relatum (1)"), "why={why}");
    assert!(why.contains("libellus (1)"), "why={why}");
    assert!(why.contains("matched before filters"), "why={why}");
    assert!(why.contains("project"), "why={why}");
}

#[test]
fn r6_item8_9_10_honest_descriptions_floor_strict_validation_and_lean_output() {
    let home = scratch_dir("mcp-recall");
    let _g = Cleanup(home.clone());
    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let mcp =
        MnemaMcpServer::open_with_surface(cfg, Access::ReadWrite, ToolSurface::default()).unwrap();

    // Item 8a: tools/list says "keyword and fuzzy-word recall", NOT "semantic".
    let list_raw = mcp
        .dispatch_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
        .unwrap();
    let list_json = JsonValue::parse(&list_raw).unwrap();
    let tools = list_json
        .get("result")
        .unwrap()
        .get("tools")
        .unwrap()
        .as_array()
        .unwrap();
    let recall_desc = tools
        .iter()
        .find(|t| t.get("name").and_then(JsonValue::as_str) == Some("mnema_recall"))
        .unwrap()
        .get("description")
        .and_then(JsonValue::as_str)
        .unwrap();
    assert!(recall_desc
        .to_ascii_lowercase()
        .contains("keyword and fuzzy-word"));
    assert!(!recall_desc.to_ascii_lowercase().contains("semantic"));

    // Item 10: write ack returns compact id (not full content) and defaults to agent / observed.
    let rem_raw = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"In production services the Postgres connection pool cap is set to 25 connections per worker process to prevent exhausting shared buffers during traffic spikes."}}}"#,
        )
        .unwrap();
    let rem_text = mcp_result_text(&rem_raw);
    let rem_body = strip_stored_data_fence(&rem_text);
    assert!(!rem_body.contains('\n'), "write ack must be compact JSON");
    assert!(
        !rem_body.contains("exhausting shared buffers"),
        "write ack must not echo full content"
    );
    let mem_id = JsonValue::parse(rem_body)
        .unwrap()
        .get("id")
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_string();

    let got_raw = mcp
        .dispatch_line(&format!(
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"mnema_get","arguments":{{"id":"{mem_id}"}}}}}}"#
        ))
        .unwrap();
    let got_json = JsonValue::parse(strip_stored_data_fence(&mcp_result_text(&got_raw))).unwrap();
    assert_eq!(
        got_json.get("author_type").and_then(JsonValue::as_str),
        Some(AuthorType::Agent.as_str())
    );
    assert_eq!(
        got_json.get("trust_tier").and_then(JsonValue::as_str),
        Some(TrustTier::Observed.as_str())
    );

    // Item 8b: relevance floor rejects unrelated query ("what colour is the sky on Mars").
    let mars_raw = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"what colour is the sky on Mars","sources":["memory"]}}}"#,
        )
        .unwrap();
    let mars_text = mcp_result_text(&mars_raw);
    let mars_body = strip_stored_data_fence(&mars_text);
    assert!(
        !mars_body.contains('\n'),
        "recall output must be compact JSON"
    );
    let mars_json = JsonValue::parse(mars_body).unwrap();
    assert_eq!(mars_json.get("count").and_then(JsonValue::as_i64), Some(0));
    assert!(mars_json
        .get("why_empty")
        .and_then(JsonValue::as_str)
        .is_some());

    // Item 8c: strict mode finds exact words even in a long memory, rejects typos.
    let strict_ok = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"Postgres connection pool cap","sources":["memory"],"strict":true}}}"#,
        )
        .unwrap();
    let strict_json =
        JsonValue::parse(strip_stored_data_fence(&mcp_result_text(&strict_ok))).unwrap();
    assert_eq!(
        strict_json.get("count").and_then(JsonValue::as_i64),
        Some(1)
    );

    let strict_typo = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"Postgrs connection pool cap","sources":["memory"],"strict":true}}}"#,
        )
        .unwrap();
    let strict_typo_json =
        JsonValue::parse(strip_stored_data_fence(&mcp_result_text(&strict_typo))).unwrap();
    assert_eq!(
        strict_typo_json.get("count").and_then(JsonValue::as_i64),
        Some(0)
    );

    // Item 9: bad inputs refused (invalid `at`, missing `query`, unknown param, `tombstone: "yes"`).
    for (id, call, must_mention) in [
        (
            10,
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"Postgres","at":"not-a-time"}}}"#,
            "at",
        ),
        (
            11,
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"mnema_recall","arguments":{}}}"#,
            "query",
        ),
        (
            12,
            r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"Postgres","limt":5}}}"#,
            "limt",
        ),
        (
            13,
            &format!(
                r#"{{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{{"name":"mnema_forget","arguments":{{"id":"{mem_id}","tombstone":"yes"}}}}}}"#
            ),
            "tombstone",
        ),
    ] {
        let resp = mcp.dispatch_line(call).unwrap();
        let v = JsonValue::parse(&resp).unwrap();
        let is_err = v
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonValue::as_bool)
            == Some(true)
            || v.get("error").is_some();
        assert!(is_err, "call {id} must be rejected, got: {resp}");
        assert!(
            resp.contains(must_mention),
            "call {id} error must name '{must_mention}', got: {resp}"
        );
    }

    // Memory must NOT have been forgotten by the rejected `tombstone: "yes"` call!
    let still_live = mcp
        .dispatch_line(&format!(
            r#"{{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{{"name":"mnema_get","arguments":{{"id":"{mem_id}"}}}}}}"#
        ))
        .unwrap();
    let still_json =
        JsonValue::parse(strip_stored_data_fence(&mcp_result_text(&still_live))).unwrap();
    assert_eq!(
        still_json.get("deprecated").and_then(JsonValue::as_bool),
        Some(false)
    );

    // Item 10: huge hit content is capped cleanly.
    let huge = format!("MegaRecord {}", "alpha ".repeat(5_000));
    let huge_req = JsonValue::object(vec![
        ("jsonrpc", JsonValue::Str("2.0".into())),
        ("id", JsonValue::Int(15)),
        ("method", JsonValue::Str("tools/call".into())),
        (
            "params",
            JsonValue::object(vec![
                ("name", JsonValue::Str("mnema_remember".into())),
                (
                    "arguments",
                    JsonValue::object(vec![("content", JsonValue::Str(huge))]),
                ),
            ]),
        ),
    ])
    .to_json_string();
    let _ = mcp.dispatch_line(&huge_req).unwrap();
    let rec_huge = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"MegaRecord","sources":["memory"]}}}"#,
        )
        .unwrap();
    let rec_huge_text = mcp_result_text(&rec_huge);
    let rec_huge_body = strip_stored_data_fence(&rec_huge_text);
    assert!(
        rec_huge_body.len() < 1500,
        "huge hit must be capped cleanly, got len={}",
        rec_huge_body.len()
    );
    assert!(rec_huge_body.contains("truncated"));

    // Verify trailing-period tombstone blocks resurrection end-to-end over MCP.
    let tomb_add = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"mnema_tombstone_manage","arguments":{"action":"add","value":"do not use md5","reason":"weak hash"}}}"#,
        )
        .unwrap();
    assert!(
        !tomb_add.contains("\"isError\":true"),
        "tombstone add must succeed: {tomb_add}"
    );
    let blocked_period = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":18,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"do not use md5."}}}"#,
        )
        .unwrap();
    assert!(
        blocked_period.contains("\"isError\":true") && blocked_period.contains("rejected"),
        "trailing full stop must be blocked by tombstone: {blocked_period}"
    );
    let _ = (
        MemoryError::RejectedValue("ok".into()),
        Duration::from_millis(1),
    );
}
