use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use mnema::cli::run_cli_captured;
use mnema::config::MnemaConfig;
use mnema::dream::run_dream;
use mnema::embedder::{Embedder, LexicalHashEmbedder};
use mnema::mcp::MnemaMcpServer;
use mnema::memory::{forget_memory, remember, MemoryError, RememberRequest, SessionState};
use mnema::search::SearchEngine;
use mnema::server::{http_request, DaemonState, MnemaDaemon};
use mnema::store::MnemaStore;
use mnema::tandem::sync_tandem;
use mnema::types::{EdgeType, LinkInput, MemoryType, RecallQuery, RecallStrategy, WriteSafety};
use mnema::velum::crypto::{id_hex, sha256_hex};
use mnema::velum::http::HttpRequest;
use mnema::velum::json::JsonValue;
use mnema::velum::mcp::Access;
use mnema::viewer::{handle_viewer_request, render_viewer_html, ViewerServer};

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mnema-it-{label}-{}", id_hex(8)));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn dir_fingerprint(root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    fn walk(base: &Path, cur: &Path, acc: &mut Vec<(String, String)>) {
        if let Ok(rd) = fs::read_dir(cur) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk(base, &p, acc);
                } else if p.is_file() {
                    let rel = p.strip_prefix(base).unwrap().to_string_lossy().into_owned();
                    let hash = sha256_hex(&fs::read(&p).unwrap());
                    acc.push((rel, hash));
                }
            }
        }
    }
    walk(root, root, &mut out);
    out.sort();
    out
}

/// (a) Fail-closed missing `[write]`/`[recall_boost]` refusal + untrusted project key stripping.
#[test]
fn a_fail_closed_config_and_untrusted_project_stripping() {
    let home = temp_dir("cfg");
    let _guard = Cleanup(home.clone());

    let missing_write =
        "[import]\ndedup_content = false\n[recall_boost]\nsalience = 0.0\nrecency = 0.0\n";
    assert!(MnemaConfig::load_strict(missing_write, None, home.clone()).is_err());

    let missing_boost =
        "[write]\nauto_link = false\ndedup = false\ncontent_edges = false\n[import]\ndedup_content = false\n";
    assert!(MnemaConfig::load_strict(missing_boost, None, home.clone()).is_err());

    let global = MnemaConfig::default_toml_string();
    let hostile_project = r#"
[recall]
default_strategy = "hybrid"

[write]
auto_link = true
dedup = true
content_edges = true

[recall_boost]
salience = 5.0
recency = 5.0

[admin_policy]
allow_mcp_dream_apply = true
allow_mcp_bulk_delete = true
allow_mcp_skill_approve = true

[server]
bind = "0.0.0.0:9999"
"#;
    let (cfg, stripped) =
        MnemaConfig::load_strict(&global, Some(hostile_project), home).expect("load_strict");
    assert_eq!(cfg.default_strategy, RecallStrategy::Hybrid);
    assert_eq!(cfg.write_safety, WriteSafety::VERBATIM);
    assert_eq!(cfg.recall_boost.salience, 0.0);
    assert_eq!(cfg.recall_boost.recency, 0.0);
    assert!(!cfg.admin_policy.allow_mcp_dream_apply);
    assert!(!cfg.admin_policy.allow_mcp_bulk_delete);
    assert!(!cfg.admin_policy.allow_mcp_skill_approve);
    assert_eq!(cfg.server_bind, "127.0.0.1:4190");
    assert!(stripped.contains(&"write".to_string()));
    assert!(stripped.contains(&"recall_boost".to_string()));
    assert!(stripped.contains(&"admin_policy".to_string()));
    assert!(stripped.contains(&"server".to_string()));
}

/// (b) Patch 6 salience/recency scale-normalization + verbatim `0.0` default.
#[test]
fn b_patch6_scale_normalized_boost_and_verbatim_zero_default() {
    let home = temp_dir("patch6");
    let _guard = Cleanup(home.clone());

    let cfg = MnemaConfig::verbatim_default(home.clone());
    assert_eq!(cfg.recall_boost.salience, 0.0);
    assert_eq!(cfg.recall_boost.recency, 0.0);

    let embedder: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();
    let mut session = SessionState::new();

    // High-relevance memory with low importance/access.
    let relevant = remember(
        &mut store,
        &cfg,
        embedder.as_ref(),
        &mut session,
        RememberRequest {
            content: "Rust bitemporal WAL CRC32C compaction design".into(),
            importance: Some(0.1),
            ..RememberRequest::default()
        },
    )
    .unwrap();

    // Unrelated memory with huge importance, pinned, high access count (would win under raw +0.20 bug!).
    let irrelevant = remember(
        &mut store,
        &cfg,
        embedder.as_ref(),
        &mut session,
        RememberRequest {
            content: "Banana smoothie recipe with cinnamon and oats".into(),
            importance: Some(1.0),
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .unwrap();
    if let Some(m) = store.snapshot.memories.get_mut(&irrelevant.id) {
        m.access_count = 500;
        m.recall_count = 500;
    }

    let mut search = SearchEngine::new(Arc::clone(&embedder), cfg.hnsw_threshold);
    search.reindex(&store.snapshot);

    // 1. Verbatim 0.0 default: relevant memory ranks #1 cleanly.
    let q_zero = RecallQuery {
        query: "Rust bitemporal WAL CRC32C compaction".into(),
        strategy: Some(RecallStrategy::Hybrid),
        limit: 5,
        ..RecallQuery::default()
    };
    let hits_zero = search.recall(&store.snapshot, &cfg, &q_zero);
    assert!(!hits_zero.is_empty());
    assert_eq!(hits_zero[0].id, relevant.id);

    // 2. Per-request salience/recency overrides (scale-normalized multiplicative boost):
    // relevant memory STILL beats the unrelated high-salience memory!
    let q_boost = RecallQuery {
        query: "Rust bitemporal WAL CRC32C compaction".into(),
        strategy: Some(RecallStrategy::Hybrid),
        salience_override: Some(0.25),
        recency_override: Some(0.25),
        limit: 5,
        explain: true,
        ..RecallQuery::default()
    };
    let hits_boost = search.recall(&store.snapshot, &cfg, &q_boost);
    assert!(!hits_boost.is_empty());
    assert_eq!(
        hits_boost[0].id, relevant.id,
        "scale-normalized boost must NOT let unrelated high-salience item overtake exact relevance match"
    );
}

/// (c) Patch 1-5 verbatim write safety (`^<uuid>` does NOT supersede, near-dup NOT dropped).
#[test]
fn c_patch1_5_verbatim_write_safety() {
    let home = temp_dir("verbatim");
    let _guard = Cleanup(home.clone());

    let cfg = MnemaConfig::verbatim_default(home.clone());
    let embedder: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();
    let mut session = SessionState::new();

    let first = remember(
        &mut store,
        &cfg,
        embedder.as_ref(),
        &mut session,
        RememberRequest {
            content: "Primary architecture decision: zero external crates".into(),
            ..RememberRequest::default()
        },
    )
    .unwrap();

    // Near-duplicate write MUST NOT be dropped in VERBATIM mode (dedup == false).
    let near_dup = remember(
        &mut store,
        &cfg,
        embedder.as_ref(),
        &mut session,
        RememberRequest {
            content: "Primary architecture decision: zero external crates".into(),
            ..RememberRequest::default()
        },
    )
    .unwrap();
    assert_ne!(first.id, near_dup.id);
    assert_eq!(store.snapshot.memories.len(), 2);

    // Writing prose mentioning `^<uuid>` MUST NOT supersede or create hidden content edges!
    let prose = remember(
        &mut store,
        &cfg,
        embedder.as_ref(),
        &mut session,
        RememberRequest {
            content: format!(
                "Discussing ^{} in meeting notes without superseding it",
                first.id
            ),
            ..RememberRequest::default()
        },
    )
    .unwrap();
    assert_ne!(prose.id, first.id);
    assert!(
        !store.snapshot.memories.get(&first.id).unwrap().deprecated,
        "^<uuid> in verbatim mode must NEVER deprecate target"
    );
    assert!(
        store.snapshot.memory_edges.is_empty(),
        "verbatim mode must NEVER auto-link or create inline content edges"
    );
}

/// (d) P1 atomic `links` + `mnema_link` + `mnema_related`.
/// (e) P3 `conflict_candidates` (strictly read-only, zero store mutation).
#[test]
fn d_e_p1_atomic_links_related_and_p3_conflict_candidates() {
    let home = temp_dir("p1-p3");
    let _guard = Cleanup(home.clone());

    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let mcp = MnemaMcpServer::open(cfg, Access::ReadWrite).unwrap();

    // Store base memory A in room eng:core.
    let r1 = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"Deploy gateway on port 8080 with TLS enabled","room":"eng:core","tags":["net"]}}}"#,
        )
        .unwrap();
    let r1_json = JsonValue::parse(&r1).unwrap();
    let id_a = JsonValue::parse(
        r1_json
            .get("result")
            .unwrap()
            .get("content")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("text")
            .unwrap()
            .as_str()
            .unwrap(),
    )
    .unwrap()
    .get("id")
    .unwrap()
    .as_str()
    .unwrap()
    .to_string();

    // Store memory B with atomic P1 link to A (using unique prefix!).
    let prefix_a = &id_a[..12];
    let req_b = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"mnema_remember","arguments":{{"content":"Deploy gateway on port 8080 with TLS disabled for local dev","room":"eng:core","tags":["net"],"links":[{{"target":"{prefix_a}","edge_type":"refines"}}]}} }}}}"#
    );
    let r2 = mcp.dispatch_line(&req_b).unwrap();
    let id_b = JsonValue::parse(
        JsonValue::parse(&r2)
            .unwrap()
            .get("result")
            .unwrap()
            .get("content")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("text")
            .unwrap()
            .as_str()
            .unwrap(),
    )
    .unwrap()
    .get("id")
    .unwrap()
    .as_str()
    .unwrap()
    .to_string();

    // Store memory C and link explicitly via `mnema_link`.
    let r3 = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"Gateway TLS certificates rotate every 30 days","room":"eng:core"}}}"#,
        )
        .unwrap();
    let id_c = JsonValue::parse(
        JsonValue::parse(&r3)
            .unwrap()
            .get("result")
            .unwrap()
            .get("content")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("text")
            .unwrap()
            .as_str()
            .unwrap(),
    )
    .unwrap()
    .get("id")
    .unwrap()
    .as_str()
    .unwrap()
    .to_string();

    let link_req = format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"mnema_link","arguments":{{"source":"{id_c}","target":"{id_b}","edge_type":"supports"}}}}}}"#
    );
    let link_resp = mcp.dispatch_line(&link_req).unwrap();
    assert!(link_resp.contains("supports"));

    // Walk neighborhood via `mnema_related` (depth 2 reaches A, B, C) and verify `<stored-data>` fencing!
    let rel_req = format!(
        r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"mnema_related","arguments":{{"id":"{id_c}","depth":2}}}}}}"#
    );
    let rel_resp = mcp.dispatch_line(&rel_req).unwrap();
    let rel_text = JsonValue::parse(&rel_resp)
        .unwrap()
        .get("result")
        .unwrap()
        .get("content")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .get("text")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    assert!(rel_text.starts_with("<stored-data>\n"));
    assert!(rel_text.contains(&id_a));
    assert!(rel_text.contains(&id_b));

    // P3 conflict_candidates: strictly read-only, finds high-similarity pair (A, B) in eng:core.
    let before = dir_fingerprint(&home);
    let cc_resp = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mnema_conflict_candidates","arguments":{"room":"eng:core","threshold":0.5,"limit":10}}}"#,
        )
        .unwrap();
    let after = dir_fingerprint(&home);
    assert_eq!(
        before, after,
        "conflict_candidates must perform ZERO disk mutation"
    );
    assert!(cc_resp.contains(&id_a));
    assert!(cc_resp.contains(&id_b));

    // P1 atomic link validation: broken link target rejects BEFORE committing memory!
    let bad_link = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"Should roll back","links":[{"target":"nonexistent-uuid-999","edge_type":"refines"}]}}}"#,
        )
        .unwrap();
    assert!(bad_link.contains("\"isError\":true"));
}

/// (f) P2 `skill_propose` + admin-gated approve.
/// (g) P4 quarantined `capture:inbox` + `unreviewed`.
#[test]
fn f_g_p2_skill_propose_admin_gate_and_p4_capture_quarantine() {
    let home = temp_dir("p2-p4");
    let _guard = Cleanup(home.clone());

    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let mcp = MnemaMcpServer::open(cfg, Access::ReadWrite).unwrap();

    // P2: propose draft skill over MCP -> succeeds with status "draft".
    let propose_resp = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mnema_skill_propose","arguments":{"content":"---\nname: rust-audit\ndescription: Audit Rust crates for unsafe and deps\n---\n\n# Steps\n1. Check Cargo.toml\n","author":"agent"}}}"#,
        )
        .unwrap();
    assert!(propose_resp.contains("\"isError\":false"));
    assert!(propose_resp.contains("draft"));

    // P2: approve over MCP while allow_mcp_skill_approve == false -> MUST fail closed (policy_denied)!
    let denied_approve = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mnema_skill_propose","arguments":{"action":"approve","name":"rust-audit","version":1,"author":"agent"}}}"#,
        )
        .unwrap();
    assert!(denied_approve.contains("\"isError\":true"));
    assert!(denied_approve.contains("policy_denied"));

    // Drop MCP server lock before CLI admin approval.
    drop(mcp);

    // CLI admin approve succeeds!
    let (code, stdout, stderr) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "skill".into(),
        "approve".into(),
        "rust-audit".into(),
        "1".into(),
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("\"status\": \"approved\""));
    assert!(stdout.contains("\"is_current\": true"));

    // P4: Quarantined capture queue -> enqueue + process routes ONLY into capture:inbox with tag "unreviewed"!
    let cfg2 = MnemaConfig::load_or_init_home(&home).unwrap();
    let mcp2 = MnemaMcpServer::open(cfg2, Access::ReadWrite).unwrap();

    let enq = mcp2
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"mnema_capture","arguments":{"action":"enqueue","session_id":"sess-42","role":"user","content":"Decision: always run cargo clippy with -D warnings before merging."}}}"#,
        )
        .unwrap();
    assert!(enq.contains("\"isError\":false"));

    let proc_resp = mcp2
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"mnema_capture","arguments":{"action":"process","max_items":10}}}"#,
        )
        .unwrap();
    let proc_text = JsonValue::parse(&proc_resp)
        .unwrap()
        .get("result")
        .unwrap()
        .get("content")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .get("text")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    let proc_json = JsonValue::parse(&proc_text).unwrap();
    assert_eq!(
        proc_json.get("staging_room").and_then(JsonValue::as_str),
        Some("capture:inbox")
    );
    let batch_id = proc_json
        .get("batch_id")
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_string();
    let created = proc_json
        .get("memories_created")
        .and_then(JsonValue::as_array)
        .unwrap();
    assert_eq!(created.len(), 1);
    let cap_mem_id = created[0].as_str().unwrap();

    // Verify captured memory sits in capture:inbox with tag "unreviewed", author_type "agent", trust_tier "observed".
    let get_resp = mcp2
        .dispatch_line(&format!(
            r#"{{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{{"name":"mnema_get","arguments":{{"id":"{cap_mem_id}"}}}}}}"#
        ))
        .unwrap();
    assert!(get_resp.contains("capture:inbox"));
    assert!(get_resp.contains("unreviewed"));
    assert!(get_resp.contains("observed"));

    // Idempotent batch withdraw: first call withdraws 1, second withdraws 0.
    let w1 = mcp2
        .dispatch_line(&format!(
            r#"{{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{{"name":"mnema_capture","arguments":{{"action":"withdraw","batch_id":"{batch_id}"}}}}}}"#
        ))
        .unwrap();
    assert!(w1.contains("\\\"withdrawn\\\":1") || w1.contains("\"withdrawn\":1"));
    let w2 = mcp2
        .dispatch_line(&format!(
            r#"{{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{{"name":"mnema_capture","arguments":{{"action":"withdraw","batch_id":"{batch_id}"}}}}}}"#
        ))
        .unwrap();
    assert!(w2.contains("\\\"withdrawn\\\":0") || w2.contains("\"withdrawn\":0"));
}

/// (h) Patch 8 dynamic `tools/list` strategy default + ReadOnly filtering + MCP admin policies + 4 resources.
#[test]
fn h_patch8_dynamic_tools_list_and_mcp_policies() {
    let home = temp_dir("mcp-dyn");
    let _guard = Cleanup(home.clone());

    // Configure default_strategy = "fusion" via project overlay.
    let global = MnemaConfig::default_toml_string();
    let proj = "[recall]\ndefault_strategy = \"fusion\"\n";
    let (cfg, _) = MnemaConfig::load_strict(&global, Some(proj), home.clone()).unwrap();
    assert_eq!(cfg.default_strategy, RecallStrategy::Fusion);

    let mcp_rw = MnemaMcpServer::open(cfg.clone(), Access::ReadWrite).unwrap();

    // tools/list returns all 38 primary tools (4 aliases off by default) and dynamically sets strategy default = "fusion".
    let list_raw = mcp_rw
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
    assert_eq!(
        tools.len(),
        38,
        "expected 38 primary Mnema tools with aliases off by default"
    );

    let recall_tool = tools
        .iter()
        .find(|t| t.get("name").and_then(JsonValue::as_str) == Some("mnema_recall"))
        .unwrap();
    let default_val = recall_tool
        .get("inputSchema")
        .unwrap()
        .get("properties")
        .unwrap()
        .get("strategy")
        .unwrap()
        .get("default")
        .and_then(JsonValue::as_str);
    assert_eq!(
        default_val,
        Some("fusion"),
        "mnema_recall must dynamically embed cfg.default_strategy"
    );

    // Calling folded alias when aliases group is off is refused; surface refusal names replacement.
    let alias_denied = mcp_rw
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"mnema_search","arguments":{"query":"x"}}}"#,
        )
        .unwrap();
    assert!(
        alias_denied.contains("\"error\"") || alias_denied.contains("\"isError\":true"),
        "expected alias refusal, got: {alias_denied}"
    );
    assert!(mcp_rw
        .surface
        .refusal("mnema_search")
        .unwrap()
        .contains("mnema_recall"));

    // Enabling `all,aliases` exposes all 42 tools including `mnema_room_recall`.
    let alias_surface = mnema::mcp_groups::ToolSurface::parse(Some("all,aliases"), None).unwrap();
    let mcp_aliases =
        MnemaMcpServer::open_with_surface(cfg.clone(), Access::ReadWrite, alias_surface).unwrap();
    let alias_list_raw = mcp_aliases
        .dispatch_line(r#"{"jsonrpc":"2.0","id":102,"method":"tools/list"}"#)
        .unwrap();
    let alias_tools = JsonValue::parse(&alias_list_raw)
        .unwrap()
        .get("result")
        .unwrap()
        .get("tools")
        .unwrap()
        .as_array()
        .unwrap()
        .len();
    assert_eq!(alias_tools, 42);

    // resources/list returns all 4 resources.
    let res_raw = mcp_rw
        .dispatch_line(r#"{"jsonrpc":"2.0","id":2,"method":"resources/list"}"#)
        .unwrap();
    let res_parsed = JsonValue::parse(&res_raw).unwrap();
    let res_arr = res_parsed
        .get("result")
        .unwrap()
        .get("resources")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(res_arr.len(), 4);

    // mnema_dream(dry_run: false) refused over MCP by default!
    let dream_denied = mcp_rw
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mnema_dream","arguments":{"dry_run":false}}}"#,
        )
        .unwrap();
    assert!(dream_denied.contains("\"isError\":true"));
    assert!(dream_denied.contains("policy_denied"));

    // Bulk mnema_forget refused over MCP by default!
    let bulk_denied = mcp_rw
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mnema_forget","arguments":{"ids":["id1","id2"]}}}"#,
        )
        .unwrap();
    assert!(bulk_denied.contains("\"isError\":true"));
    assert!(bulk_denied.contains("policy_denied"));

    drop(mcp_rw);

    // Access::ReadOnly hides all mutating tools and rejects calling them with -32003.
    let mcp_ro = MnemaMcpServer::open(cfg, Access::ReadOnly).unwrap();
    let ro_list = mcp_ro
        .dispatch_line(r#"{"jsonrpc":"2.0","id":5,"method":"tools/list"}"#)
        .unwrap();
    assert!(ro_list.contains("mnema_recall"));
    assert!(!ro_list.contains("mnema_remember"));
    assert!(!ro_list.contains("mnema_dream"));

    let ro_denied = mcp_ro
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"blocked"}}}"#,
        )
        .unwrap();
    assert!(ro_denied.contains("-32003"));
}

/// (i) Bitemporal `--at` / `--valid-at` + NFKC invisible tombstone survival across Dream Phase 6 prune.
#[test]
fn i_bitemporal_and_nfkc_tombstone_survives_prune() {
    let home = temp_dir("bitemp");
    let _guard = Cleanup(home.clone());

    let cfg = MnemaConfig::verbatim_default(home.clone());
    let embedder: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();
    let mut session = SessionState::new();

    // Store a memory with explicit valid window [1000, 5000] and created_at = 2000.
    let rec = remember(
        &mut store,
        &cfg,
        embedder.as_ref(),
        &mut session,
        RememberRequest {
            content: "Legacy API key rotation runs every Tuesday".into(),
            valid_from_ms: Some(1_000),
            valid_until_ms: Some(5_000),
            ..RememberRequest::default()
        },
    )
    .unwrap();
    if let Some(m) = store.snapshot.memories.get_mut(&rec.id) {
        m.created_at_ms = 2_000;
        m.updated_at_ms = 2_000;
        m.last_accessed_ms = 2_000;
    }

    // Forget with permanent tombstone, setting deprecated_at_ms = 4000.
    forget_memory(&mut store, &rec.id, true, "obsolete policy", Some("admin")).unwrap();
    if let Some(m) = store.snapshot.memories.get_mut(&rec.id) {
        m.deprecated_at_ms = Some(4_000);
        m.importance = 0.05;
    }

    let mut search = SearchEngine::new(Arc::clone(&embedder), cfg.hnsw_threshold);
    search.reindex(&store.snapshot);

    // Current recall excludes deprecated memory.
    let live_hits = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "Legacy API key rotation".into(),
            ..RecallQuery::default()
        },
    );
    assert!(live_hits.is_empty());

    // Bitemporal --at 3000 (created 2000 <= 3000 < deprecated 4000) + --valid-at 3000 finds it!
    let hist_hits = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "Legacy API key rotation".into(),
            at_ms: Some(3_000),
            valid_at_ms: Some(3_000),
            ..RecallQuery::default()
        },
    );
    assert_eq!(hist_hits.len(), 1);
    assert_eq!(hist_hits[0].id, rec.id);

    // Outside valid window (--valid-at 6000) excludes it!
    let expired_hits = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "Legacy API key rotation".into(),
            at_ms: Some(3_000),
            valid_at_ms: Some(6_000),
            ..RecallQuery::default()
        },
    );
    assert!(expired_hits.is_empty());

    // Run Dream Phase 6 pruning (CLI/admin apply) -> tombstone MUST survive!
    let run = run_dream(&mut store, &cfg, false, 7, None, false).unwrap();
    assert_eq!(run.current_phase, 7);
    assert!(
        !store.snapshot.tombstones.is_empty(),
        "tombstone MUST survive Dream Phase 6 pruning"
    );

    // Re-inserting NFKC fullwidth + zero-width-space obfuscated variant MUST be rejected (409)!
    let obfuscated = "Ｌｅｇａｃｙ\u{200B} API key\u{FEFF} rotation runs every Tuesday";
    let err = remember(
        &mut store,
        &cfg,
        embedder.as_ref(),
        &mut session,
        RememberRequest {
            content: obfuscated.into(),
            ..RememberRequest::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, MemoryError::RejectedValue(_)),
        "NFKC + invisible variant must be blocked by permanent tombstone, got: {err:?}"
    );
}

/// (j) Gated fuzzy rescue on typos / CamelCase identifiers.
#[test]
fn j_gated_fuzzy_rescue_on_typos_and_camelcase() {
    let home = temp_dir("fuzzy");
    let _guard = Cleanup(home.clone());

    let cfg = MnemaConfig::verbatim_default(home.clone());
    let embedder: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();
    let mut session = SessionState::new();

    let rec = remember(
        &mut store,
        &cfg,
        embedder.as_ref(),
        &mut session,
        RememberRequest {
            content:
                "RateLimiterMiddleware handles token bucket replenishment in QuantizedTransformer"
                    .into(),
            tags: vec!["middleware".into()],
            ..RememberRequest::default()
        },
    )
    .unwrap();

    let mut search = SearchEngine::new(embedder, cfg.hnsw_threshold);
    search.reindex(&store.snapshot);

    // Typo query (`QuantizdTransfomer` + `RateLimter`) triggers gated fuzzy rescue!
    let hits = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "QuantizdTransfomer RateLimter".into(),
            strategy: Some(RecallStrategy::Bm25),
            fuzzy: None, // auto-gated!
            limit: 5,
            ..RecallQuery::default()
        },
    );
    assert!(
        hits.iter().any(|h| h.id == rec.id),
        "gated fuzzy rescue should recover typo/CamelCase query, got: {hits:?}"
    );
}

/// (k) Read-only `mnema-tandem` sync across synthetic `.swarmnotes`/`.libellus`/`.wikifier`/`.trammel`/`.adsertio`/`.atlas`
/// stores with ZERO foreign writes!
#[test]
fn k_readonly_tandem_sync_zero_foreign_writes() {
    let home = temp_dir("tandem-home");
    let project = temp_dir("tandem-proj");
    let _g1 = Cleanup(home.clone());
    let _g2 = Cleanup(project.clone());

    // Populate synthetic sibling Mem-Harness stores.
    fs::create_dir_all(project.join(".swarmnotes")).unwrap();
    fs::write(
        project.join(".swarmnotes/note-1.md"),
        "# Swarm Note\nRelatum tracks distributed consensus invariants.",
    )
    .unwrap();

    fs::create_dir_all(project.join(".libellus")).unwrap();
    fs::write(
        project.join(".libellus/guide.md"),
        "# Libellus Guide\nKnowledge base indexing architecture.",
    )
    .unwrap();

    fs::create_dir_all(project.join(".wikifier/journal")).unwrap();
    fs::write(
        project.join(".wikifier/journal/auth.md"),
        "# Auth Journal\nWhy JWT tokens are short-lived.",
    )
    .unwrap();

    fs::create_dir_all(project.join(".trammel")).unwrap();
    fs::write(
        project.join(".trammel/plan-1.json"),
        r#"{"title":"Release Plan","summary":"Roll out pure-std vector engine"}"#,
    )
    .unwrap();

    fs::create_dir_all(project.join(".adsertio")).unwrap();
    fs::write(
        project.join(".adsertio/claim-1.json"),
        r#"{"title":"Zero Deps Claim","statement":"Cargo.lock has exactly one package"}"#,
    )
    .unwrap();

    fs::create_dir_all(project.join(".atlas")).unwrap();
    fs::write(
        project.join(".atlas/graph.json"),
        r#"{"nodes":[{"id":"fn::embed","label":"QuantizedTransformer","file":"src/transformer.rs"}]}"#,
    )
    .unwrap();

    let foreign_before = dir_fingerprint(&project);

    let cfg = MnemaConfig::verbatim_default(home.clone());
    let embedder: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();

    let report = sync_tandem(
        &mut store,
        embedder.as_ref(),
        std::slice::from_ref(&project),
    )
    .unwrap();
    assert_eq!(
        report.added, 6,
        "expected 6 tandem refs across all 6 stores"
    );
    assert_eq!(store.snapshot.federated_refs.len(), 6);

    let foreign_after = dir_fingerprint(&project);
    assert_eq!(
        foreign_before, foreign_after,
        "mnema-tandem MUST NEVER write or modify any byte in foreign Mem-Harness stores"
    );

    // Second sync is incremental and skips unchanged files.
    let report2 = sync_tandem(
        &mut store,
        embedder.as_ref(),
        std::slice::from_ref(&project),
    )
    .unwrap();
    assert_eq!(report2.added, 0);
    assert_eq!(report2.unchanged, 6);

    // Recall with `sources: ["all_tools"]` finds federated refs with canonical_ref + authoritative_tool!
    let mut search = SearchEngine::new(embedder, cfg.hnsw_threshold);
    search.reindex(&store.snapshot);
    let hits = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "distributed consensus invariants".into(),
            sources: vec!["all_tools".into()],
            limit: 5,
            ..RecallQuery::default()
        },
    );
    assert!(
        hits.iter().any(|h| h.source_store == "relatum"
            && h.authoritative_tool.as_deref() == Some("relatum_get")),
        "expected relatum federated hit, got: {hits:?}"
    );
}

/// (l) HTTP daemon (`mnema-serve` auth + HostGuard + 2-permit EmbedGate 429 + routes)
/// + Read-Only Web Viewer (`mnema view` zero lockfile + 64-hex token + nonce CSP + zero innerHTML)
/// + CLI `init`/`backup`/`doctor`/`ready --json`/`export`/`import`.
#[test]
fn l_http_daemon_web_viewer_and_cli_e2e() {
    let home = temp_dir("surface-e2e");
    let _guard = Cleanup(home.clone());

    // 1. CLI init + backup + doctor + ready --json.
    let (code, _, err) =
        run_cli_captured(&["--home".into(), home.display().to_string(), "init".into()]);
    assert_eq!(code, 0, "init stderr: {err}");

    let (code, _, err) =
        run_cli_captured(&["--home".into(), home.display().to_string(), "backup".into()]);
    assert_eq!(code, 0, "backup stderr: {err}");

    let (code, doctor_out, err) =
        run_cli_captured(&["--home".into(), home.display().to_string(), "doctor".into()]);
    assert_eq!(code, 0, "doctor stderr: {err}");
    let doctor_json = JsonValue::parse(&doctor_out).unwrap();
    assert_eq!(
        doctor_json.get("healthy").and_then(JsonValue::as_bool),
        Some(true)
    );
    assert!(doctor_json
        .get("tool_ledger")
        .and_then(JsonValue::as_array)
        .is_some());

    let (code, ready_out, err) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "ready".into(),
        "--json".into(),
    ]);
    assert_eq!(code, 0, "ready stderr: {err}");
    let ready_json = JsonValue::parse(&ready_out).unwrap();
    assert_eq!(
        ready_json.get("ready").and_then(JsonValue::as_bool),
        Some(true)
    );

    // 2. HTTP Daemon (`mnema-serve`) with dual Admin + ReadOnly Bearer SHA-256 auth!
    let admin_tok = "mnema-admin-secret-token";
    let ro_tok = "mnema-readonly-secret-token";
    let mut cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    cfg.server_bind = "127.0.0.1:0".to_string();
    cfg.admin_token_sha256 = Some(sha256_hex(admin_tok.as_bytes()));
    cfg.readonly_token_sha256 = Some(sha256_hex(ro_tok.as_bytes()));

    let state = DaemonState::open_with_embedder(
        cfg,
        Arc::new(LexicalHashEmbedder::new()),
        Duration::from_millis(10),
    )
    .unwrap();
    let gate = Arc::clone(&state.embed_gate);

    let daemon = MnemaDaemon::bind_with_state(state, "127.0.0.1:0").unwrap();
    let addr = daemon.local_addr().unwrap().to_string();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bg = Arc::clone(&shutdown);
    let srv_thread = thread::spawn(move || {
        let _ = daemon.serve(shutdown_bg);
    });

    // HostGuard blocks non-loopback Host header with 403!
    let (st, _, _) = http_request(
        &addr,
        "GET",
        "/health",
        &[("Host", "evil.example.com")],
        None,
    )
    .unwrap();
    assert_eq!(st, 403);

    // Unauthenticated GET /health and GET /store and GET /export -> 401 (no endpoint is open).
    let (st, _, _) = http_request(&addr, "GET", "/health", &[], None).unwrap();
    assert_eq!(st, 401);
    let (st, _, _) = http_request(&addr, "GET", "/store", &[], None).unwrap();
    assert_eq!(st, 401);
    let (st, _, _) = http_request(&addr, "GET", "/export", &[], None).unwrap();
    assert_eq!(st, 401);

    let ro_auth = format!("Bearer {ro_tok}");
    let admin_auth = format!("Bearer {admin_tok}");

    // Authenticated GET /health succeeds on loopback.
    let (st, _, _) = http_request(
        &addr,
        "GET",
        "/health",
        &[("Authorization", ro_auth.as_str())],
        None,
    )
    .unwrap();
    assert_eq!(st, 200);

    // Cross-site Origin and non-JSON Content-Type are refused even with an admin token!
    let (st, _, _) = http_request(
        &addr,
        "POST",
        "/remember",
        &[
            ("Authorization", admin_auth.as_str()),
            ("Origin", "https://evil.example"),
            ("Content-Type", "application/json"),
        ],
        Some(br#"{"content":"csrf attempt"}"#),
    )
    .unwrap();
    assert_eq!(st, 403);
    let (st, _, _) = http_request(
        &addr,
        "POST",
        "/remember",
        &[
            ("Authorization", admin_auth.as_str()),
            ("Content-Type", "text/plain"),
        ],
        Some(br#"{"content":"plain text attempt"}"#),
    )
    .unwrap();
    assert_eq!(st, 415);

    // ReadOnly token can read /store and /stats, but gets 403 on POST /remember!
    let (st, _, store_body) = http_request(
        &addr,
        "GET",
        "/store",
        &[("Authorization", ro_auth.as_str())],
        None,
    )
    .unwrap();
    assert_eq!(st, 200);
    assert!(String::from_utf8_lossy(&store_body).contains("identity_hash"));

    let (st, _, _) = http_request(
        &addr,
        "POST",
        "/remember",
        &[
            ("Authorization", ro_auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        Some(br#"{"content":"denied"}"#),
    )
    .unwrap();
    assert_eq!(st, 403);

    // Admin token can POST /remember (201) and POST /recall (200) with salience/recency overrides!
    let (st, _, mem_body) = http_request(
        &addr,
        "POST",
        "/remember",
        &[
            ("Authorization", admin_auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        Some(br#"{"content":"Warm daemon serves pre-warmed semantic recall","room":"ops:daemon","tags":["http"]}"#),
    )
    .unwrap();
    assert_eq!(st, 201);
    let mem_id = JsonValue::parse(&String::from_utf8_lossy(&mem_body))
        .unwrap()
        .get("id")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    let (st, _, recall_body) = http_request(
        &addr,
        "POST",
        "/recall",
        &[
            ("Authorization", ro_auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        Some(br#"{"query":"pre-warmed semantic recall","salience":0.15,"recency":0.1}"#),
    )
    .unwrap();
    assert_eq!(st, 200);
    assert!(String::from_utf8_lossy(&recall_body).contains(&mem_id));

    // Saturate the 2-permit EmbedGate -> POST /recall MUST return 429 Too Many Requests!
    let _p1 = gate.try_acquire().expect("permit 1");
    let _p2 = gate.try_acquire().expect("permit 2");
    let (st, _, _) = http_request(
        &addr,
        "POST",
        "/recall",
        &[
            ("Authorization", ro_auth.as_str()),
            ("Content-Type", "application/json"),
        ],
        Some(br#"{"query":"burst overload"}"#),
    )
    .unwrap();
    assert_eq!(st, 429, "saturated 2-permit EmbedGate must return HTTP 429");
    drop(_p1);
    drop(_p2);

    // Export route returns NDJSON containing our memory.
    let (st, _, exp_body) = http_request(
        &addr,
        "GET",
        "/export",
        &[("Authorization", ro_auth.as_str())],
        None,
    )
    .unwrap();
    assert_eq!(st, 200);
    assert!(String::from_utf8_lossy(&exp_body).contains(&mem_id));

    shutdown.store(true, Ordering::Relaxed);
    srv_thread.join().unwrap();

    // 3. Read-Only Web Viewer (`mnema view`): zero lockfile, zero writes, 64-hex token, CSP nonce, ZERO innerHTML!
    assert!(
        !home.join("store.lock").exists(),
        "daemon lockfile should be released before viewer test"
    );
    let before_viewer = dir_fingerprint(&home);

    let viewer = ViewerServer::bind_with_token(
        home.clone(),
        "127.0.0.1:0",
        Some("fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".into()),
    )
    .unwrap();
    let token = viewer.launch_token().to_string();
    assert_eq!(token.len(), 64, "launch token must be 64 hex chars");

    let v_addr = viewer.local_addr().unwrap().to_string();
    let v_shutdown = Arc::new(AtomicBool::new(false));
    let v_shutdown_bg = Arc::clone(&v_shutdown);
    let v_thread = thread::spawn(move || {
        let _ = viewer.serve(v_shutdown_bg);
    });

    // Unauthenticated GET / -> 401.
    let (st, _, _) = http_request(&v_addr, "GET", "/", &[], None).unwrap();
    assert_eq!(st, 401);

    // Exchange 64-hex token at /auth?token=... -> 302 + HttpOnly; SameSite=Strict cookie!
    let (st, hdrs, _) =
        http_request(&v_addr, "GET", &format!("/auth?token={token}"), &[], None).unwrap();
    assert_eq!(st, 302);
    let set_cookie = hdrs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("set-cookie"))
        .map(|(_, v)| v.clone())
        .expect("Set-Cookie header");
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains("SameSite=Strict"));
    let cookie_pair = set_cookie.split(';').next().unwrap();

    // GET / with cookie -> 200 with per-request CSP nonce and ZERO innerHTML!
    let (st, hdrs1, body1) =
        http_request(&v_addr, "GET", "/", &[("Cookie", cookie_pair)], None).unwrap();
    assert_eq!(st, 200);
    let csp1 = hdrs1
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-security-policy"))
        .map(|(_, v)| v.clone())
        .expect("CSP header");
    assert!(csp1.contains("script-src 'nonce-"));
    let html1 = String::from_utf8_lossy(&body1);
    assert!(
        !html1.contains("innerHTML"),
        "viewer MUST contain zero innerHTML"
    );
    assert!(!html1.contains("outerHTML"));
    assert!(html1.contains("textContent"));
    assert!(html1.contains("Memories"));
    assert!(html1.contains("Rooms"));
    assert!(html1.contains("Docs & Skills"));
    assert!(html1.contains("Sessions & Tandem Sources"));
    assert!(html1.contains("Health"));

    // Second GET / gets a DIFFERENT per-request CSP nonce!
    let (st, hdrs2, _) =
        http_request(&v_addr, "GET", "/", &[("Cookie", cookie_pair)], None).unwrap();
    assert_eq!(st, 200);
    let csp2 = hdrs2
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-security-policy"))
        .map(|(_, v)| v.clone())
        .expect("CSP header 2");
    assert_ne!(csp1, csp2, "CSP nonce MUST rotate per request");

    // All 5 viewer API endpoints work and return valid JSON.
    for path in [
        "/api/memories",
        "/api/rooms",
        "/api/docs",
        "/api/sessions",
        "/api/health",
    ] {
        let (st, _, api_body) =
            http_request(&v_addr, "GET", path, &[("Cookie", cookie_pair)], None).unwrap();
        assert_eq!(st, 200, "viewer {path} failed");
        assert!(JsonValue::parse(&String::from_utf8_lossy(&api_body)).is_ok());
    }

    // Mutating POST to viewer is rejected with 405!
    let post_req = HttpRequest {
        method: "POST".into(),
        path: "/api/memories".into(),
        query: String::new(),
        headers: vec![("Cookie".into(), cookie_pair.to_string())],
        body: Vec::new(),
    };
    let post_resp = handle_viewer_request(&home, &token, &post_req);
    assert_eq!(post_resp.status, 405);

    v_shutdown.store(true, Ordering::Relaxed);
    v_thread.join().unwrap();

    // Viewer wrote ZERO bytes and left ZERO store.lock!
    assert!(!home.join("store.lock").exists());
    let after_viewer = dir_fingerprint(&home);
    assert_eq!(
        before_viewer, after_viewer,
        "mnema view MUST be strictly read-only with zero disk writes"
    );

    // Double-check render_viewer_html directly.
    let rendered = render_viewer_html("deadbeef");
    assert!(!rendered.contains("innerHTML"));
    assert!(rendered.contains("nonce=\"deadbeef\""));

    // 4. Full NDJSON export -> fresh home import roundtrip via CLI!
    let export_file = home.join("full.ndjson");
    let (code, _, err) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "export".into(),
        "--full".into(),
        "--out".into(),
        export_file.display().to_string(),
    ]);
    assert_eq!(code, 0, "export stderr: {err}");

    let home2 = temp_dir("surface-import");
    let _g_imp = Cleanup(home2.clone());
    let (code, _, err) = run_cli_captured(&[
        "--home".into(),
        home2.display().to_string(),
        "import".into(),
        "--full".into(),
        "--file".into(),
        export_file.display().to_string(),
    ]);
    assert_eq!(code, 0, "import stderr: {err}");
    let store2 = MnemaStore::open_readonly(&home2).unwrap();
    assert!(store2.snapshot.memories.contains_key(&mem_id));

    // Also verify `connect` outputs valid MCP JSON config.
    let (code, conn_out, err) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "connect".into(),
        "--read-only".into(),
    ]);
    assert_eq!(code, 0, "connect stderr: {err}");
    assert!(JsonValue::parse(&conn_out).is_ok());
    assert!(conn_out.contains("mnema-mcp"));
    assert!(conn_out.contains("--read-only"));
}

/// Ensure LinkInput & MemoryType work end-to-end via CLI remember + link + related.
#[test]
fn cli_remember_link_related_smoke() {
    let home = temp_dir("cli-smoke");
    let _guard = Cleanup(home.clone());

    let (c1, out1, err1) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "remember".into(),
        "--room".into(),
        "eng:cli".into(),
        "--type".into(),
        MemoryType::Decision.as_str().into(),
        "--json".into(),
        "Use pure std for Mnema CLI".into(),
    ]);
    assert_eq!(c1, 0, "stderr: {err1}");
    let id1 = JsonValue::parse(&out1)
        .unwrap()
        .get("id")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    let (c2, out2, err2) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "remember".into(),
        "--room".into(),
        "eng:cli".into(),
        "--link".into(),
        format!("{}:{}", EdgeType::Supports.as_str(), id1),
        "--json".into(),
        "Zero external crates means instant offline builds".into(),
    ]);
    assert_eq!(c2, 0, "stderr: {err2}");
    let id2 = JsonValue::parse(&out2)
        .unwrap()
        .get("id")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();

    let (c3, out3, err3) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "related".into(),
        id2,
    ]);
    assert_eq!(c3, 0, "stderr: {err3}");
    assert!(out3.contains(&id1));

    // Confirm LinkInput helper type compiles cleanly.
    let _li = LinkInput {
        target: id1,
        edge_type: EdgeType::RelatedTo,
    };
}

/// Concurrent read-write `MnemaMcpServer` instances and live `mnema-mcp` subprocesses
/// share `MNEMA_HOME` cleanly via per-operation `store.lock` acquisition, without blocking
/// `mnema ready` or sibling sessions, and `mnema-mcp --version` prints its version.
#[test]
fn concurrent_mcp_servers_and_cli_share_home_without_lock_collision() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};

    let home = temp_dir("mcp-concurrent");
    let _guard = Cleanup(home.clone());

    let cfg_a = MnemaConfig::verbatim_default(home.clone());
    let cfg_b = MnemaConfig::verbatim_default(home.clone());

    let srv_a = MnemaMcpServer::open_with_embedder(
        cfg_a,
        Access::ReadWrite,
        Arc::new(LexicalHashEmbedder::new()),
    )
    .expect("open srv_a");
    let srv_b = MnemaMcpServer::open_with_embedder(
        cfg_b,
        Access::ReadWrite,
        Arc::new(LexicalHashEmbedder::new()),
    )
    .expect("open srv_b simultaneously");
    assert!(
        !home.join("store.lock").exists(),
        "opening mnema-mcp must not hold a process-lifetime store.lock"
    );

    // Server A writes memory A -> lock released immediately -> Server B recalls it.
    let rem_a = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"Quantum annealing calibration note alpha","room":"lab:a"}}}"#;
    let resp_a = srv_a.dispatch_line(rem_a).expect("remember A response");
    assert!(
        resp_a.contains("\\\"id\\\":") && resp_a.contains("lab:a"),
        "unexpected remember A response: {resp_a}"
    );
    assert!(
        !home.join("store.lock").exists(),
        "store.lock must be released after remember A"
    );

    let rec_b = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"Quantum annealing calibration"}}}"#;
    let resp_rec_b = srv_b.dispatch_line(rec_b).expect("recall B response");
    assert!(
        resp_rec_b.contains("Quantum annealing calibration note alpha"),
        "Server B must observe Server A's commit: {resp_rec_b}"
    );

    // Server B writes memory B -> Server A observes count=2 via recall and mnema://stats.
    let rem_b = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mnema_remember","arguments":{"content":"Superconducting flux calibration note beta","room":"lab:b"}}}"#;
    let resp_b = srv_b.dispatch_line(rem_b).expect("remember B response");
    assert!(resp_b.contains("\\\"id\\\":") && resp_b.contains("lab:b"));
    assert!(!home.join("store.lock").exists());

    let stats_a =
        r#"{"jsonrpc":"2.0","id":4,"method":"resources/read","params":{"uri":"mnema://stats"}}"#;
    let resp_stats_a = srv_a.dispatch_line(stats_a).expect("stats A response");
    assert!(
        resp_stats_a.contains("\\\"memories\\\":2") || resp_stats_a.contains("\"memories\":2"),
        "Server A mnema://stats must refresh to 2 memories: {resp_stats_a}"
    );

    // Verify `mnema-mcp --version`.
    let bin = env!("CARGO_BIN_EXE_mnema-mcp");
    let ver_out = Command::new(bin)
        .arg("--version")
        .output()
        .expect("run mnema-mcp --version");
    assert!(ver_out.status.success());
    let ver_str = String::from_utf8_lossy(&ver_out.stdout);
    assert!(
        ver_str.trim().starts_with("mnema-mcp "),
        "unexpected --version output: {ver_str}"
    );

    // Spawn TWO live `mnema-mcp` subprocesses concurrently against the same `home`.
    let mut p1 = Command::new(bin)
        .args(["--home", &home.display().to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mnema-mcp #1");
    let mut p2 = Command::new(bin)
        .args(["--home", &home.display().to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn mnema-mcp #2");

    let mut in1 = p1.stdin.take().unwrap();
    let mut out1 = BufReader::new(p1.stdout.take().unwrap());
    let mut in2 = p2.stdin.take().unwrap();
    let mut out2 = BufReader::new(p2.stdout.take().unwrap());

    let init_line = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#;
    writeln!(in1, "{init_line}").unwrap();
    in1.flush().unwrap();
    writeln!(in2, "{init_line}").unwrap();
    in2.flush().unwrap();

    let mut line1 = String::new();
    let mut line2 = String::new();
    out1.read_line(&mut line1).unwrap();
    out2.read_line(&mut line2).unwrap();
    assert!(line1.contains("mnema-mcp"), "p1 init failed: {line1}");
    assert!(line2.contains("mnema-mcp"), "p2 init failed: {line2}");

    // While BOTH `mnema-mcp` processes remain alive, `mnema ready --json` succeeds cleanly!
    let (code, ready_out, err) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "ready".into(),
        "--json".into(),
    ]);
    assert_eq!(code, 0, "mnema ready failed while mnema-mcp alive: {err}");
    assert!(
        ready_out.contains("\"ready\": true") || ready_out.contains("\"ready\":true"),
        "unexpected ready output: {ready_out}"
    );

    // Subprocess #1 writes; subprocess #2 reads it immediately.
    writeln!(
        in1,
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"mnema_remember","arguments":{{"content":"Subprocess one durable handoff memory"}}}}}}"#
    )
    .unwrap();
    in1.flush().unwrap();
    line1.clear();
    out1.read_line(&mut line1).unwrap();
    assert!(
        line1.contains("\\\"id\\\":") && !line1.contains("\"isError\":true"),
        "p1 remember failed: {line1}"
    );

    writeln!(
        in2,
        r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"mnema_recall","arguments":{{"query":"Subprocess one durable handoff"}}}}}}"#
    )
    .unwrap();
    in2.flush().unwrap();
    line2.clear();
    out2.read_line(&mut line2).unwrap();
    assert!(
        line2.contains("Subprocess one durable handoff memory"),
        "p2 recall missed p1 write: {line2}"
    );

    drop(in1);
    drop(in2);
    assert!(p1.wait().unwrap().success());
    assert!(p2.wait().unwrap().success());
    assert!(!home.join("store.lock").exists());
}
