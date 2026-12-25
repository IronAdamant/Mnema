#![forbid(unsafe_code)]

//! Integration tests for Idea 1.14 (`mnema recall-sync` / `mnema_recall_sync`) and
//! the 4 Shared Standalone Conventions (`project_root` + `$HOME` refusal, compact <= 3 KiB
//! default with `verbose: true`, and 5-state `health` in `mnema ready --json`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use mnema::cli::run_cli_captured;
use mnema::config::MnemaConfig;
use mnema::embedder::{Embedder, LexicalHashEmbedder};
use mnema::mcp::MnemaMcpServer;
use mnema::memory::{
    forget_memory, remember, supersede_memory, tombstone_add, RememberRequest, SessionState,
};
use mnema::store::MnemaStore;
use mnema::velum::crypto::id_hex;
use mnema::velum::json::JsonValue;
use mnema::velum::mcp::Access;

fn scratch_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mnema-sync-{label}-{}", id_hex(8)));
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn mcp_text(resp_line: &str) -> String {
    let parsed = JsonValue::parse(resp_line).expect("jsonrpc response");
    let raw = parsed
        .get("result")
        .expect("result")
        .get("content")
        .expect("content")
        .as_array()
        .expect("array")[0]
        .get("text")
        .expect("text")
        .as_str()
        .expect("str");
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("<stored-data>") {
        if let Some(inner) = rest.strip_suffix("</stored-data>") {
            return inner.trim().to_string();
        }
    }
    trimmed.to_string()
}

fn init_temp_git_repo(dir: &Path) {
    fs::create_dir_all(dir.join("src")).unwrap();
    let run_git = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_AUTHOR_NAME", "tester")
            .env("GIT_AUTHOR_EMAIL", "tester@example.com")
            .env("GIT_COMMITTER_NAME", "tester")
            .env("GIT_COMMITTER_EMAIL", "tester@example.com")
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run_git(&["init"]);
    fs::write(dir.join("src/arena_lock.rs"), "pub fn lock() {}\n").unwrap();
    run_git(&["add", "."]);
    run_git(&["commit", "-m", "init"]);
    fs::write(
        dir.join("src/arena_lock.rs"),
        "pub fn lock() { /* acquire arena_mu first */ }\n",
    )
    .unwrap();
}

#[test]
fn recall_sync_presence_gated_zero_autocreate_dedup_inactive_filter_and_signal_floor() {
    let nonexistent_home = std::env::temp_dir().join(format!("mnema-no-create-{}", id_hex(8)));
    assert!(!nonexistent_home.exists());

    let repo = scratch_dir("sync-repo");
    let _g_repo = Cleanup(repo.clone());
    init_temp_git_repo(&repo);

    // 1. Read-only probes on missing MNEMA_HOME MUST NOT auto-create dirs or DB files.
    let (c_ready, ready_out, e_ready) = run_cli_captured(&[
        "--home".into(),
        nonexistent_home.display().to_string(),
        "ready".into(),
        "--json".into(),
    ]);
    assert_eq!(c_ready, 0, "stderr: {e_ready}");
    assert!(!nonexistent_home.exists());
    let ready_json = JsonValue::parse(&ready_out).unwrap();
    assert_eq!(
        ready_json.get("health").and_then(JsonValue::as_str),
        Some("UNINDEXED")
    );
    assert_eq!(
        ready_json.get("ready").and_then(JsonValue::as_bool),
        Some(false)
    );

    let (c_sync0, sync0_out, e_sync0) = run_cli_captured(&[
        "--home".into(),
        nonexistent_home.display().to_string(),
        "recall-sync".into(),
        "--workspace".into(),
        repo.display().to_string(),
        "--text".into(),
        "Fix arena deadlock ordering".into(),
        "--json".into(),
    ]);
    assert_eq!(c_sync0, 0, "stderr: {e_sync0}");
    assert!(!nonexistent_home.exists());
    let sync0_json = JsonValue::parse(&sync0_out).unwrap();
    assert_eq!(
        sync0_json.get("active_tier").and_then(JsonValue::as_str),
        Some("none")
    );
    assert_eq!(
        sync0_json.get("store_present").and_then(JsonValue::as_bool),
        Some(false)
    );

    // 2. Populate store with live, superseded, forgotten, tombstoned, and other-project records.
    let home = scratch_dir("sync-home");
    let _g_home = Cleanup(home.clone());
    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();
    let mut session = SessionState::new();

    let live = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content:
                "Acquire arena_mu before lease_table_mu in arena_lock to prevent tsan deadlock"
                    .into(),
            tags: vec!["tsan".into(), "lock".into()],
            ..Default::default()
        },
    )
    .unwrap();

    let old_sup = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Old arena_lock ordering rule: acquire lease_table_mu first".into(),
            ..Default::default()
        },
    )
    .unwrap();
    supersede_memory(&mut store, &live.id, &old_sup.id, "fixed lock order").unwrap();

    let forgotten = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Forgotten arena_lock trylock workaround".into(),
            ..Default::default()
        },
    )
    .unwrap();
    forget_memory(&mut store, &forgotten.id, false, "bad idea", Some("test")).unwrap();

    // Trailing-period prose tombstone (`tombstone_add` strips trailing punctuation).
    let tomb_target = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Banned arena_lock global spinlock hack.".into(),
            ..Default::default()
        },
    )
    .unwrap();
    tombstone_add(
        &mut store,
        "Banned arena_lock global spinlock hack",
        "forbidden pattern",
        "test",
    )
    .unwrap();

    let other_proj = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Unrelated repo arena_lock tsan note".into(),
            room: Some("project:some_completely_different_repo".into()),
            ..Default::default()
        },
    )
    .unwrap();
    drop(store);

    let ctx_file = repo.join("handoff.md");
    fs::write(
        &ctx_file,
        "# Arena Lock Wave\nAlways verify `lease_table_mu` ordering.\n",
    )
    .unwrap();

    // 3. CLI `mnema recall-sync`: 3 orthogonal queries merged & deduped by ULID.
    let (c_ok, ok_out, ok_err) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "recall-sync".into(),
        "--workspace".into(),
        repo.display().to_string(),
        "--text".into(),
        "Fix arena deadlock ordering".into(),
        "--context".into(),
        ctx_file.display().to_string(),
        "--keywords".into(),
        "tsan,lock".into(),
        "--top-k".into(),
        "4".into(),
        "--json".into(),
    ]);
    assert_eq!(c_ok, 0, "stderr: {ok_err}");
    let ok_json = JsonValue::parse(&ok_out).unwrap();
    let sub_terms = ok_json
        .get("queries_executed")
        .unwrap()
        .get("subsystem_terms")
        .unwrap()
        .as_array()
        .unwrap();
    assert!(sub_terms.iter().any(|v| v.as_str() == Some("arena_lock")));
    assert!(sub_terms
        .iter()
        .any(|v| v.as_str() == Some("lease_table_mu")));
    assert!(
        ok_json
            .get("filtered_inactive_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            >= 3
    );

    let hits = ok_json.get("hits").unwrap().as_array().unwrap();
    assert_eq!(hits.len(), 1, "expected 1 live hit: {ok_out}");
    assert_eq!(
        hits[0].get("id").and_then(JsonValue::as_str),
        Some(live.id.as_str())
    );
    assert!(!ok_out.contains(&old_sup.id));
    assert!(!ok_out.contains(&forgotten.id));
    assert!(!ok_out.contains(&tomb_target.id));
    assert!(!ok_out.contains(&other_proj.id));
    let matched_by = hits[0].get("matched_by").unwrap().as_array().unwrap();
    assert!(matched_by.len() >= 2, "matched_by={matched_by:?}");

    // 4. Bare ticket IDs fail >= 2 non-ID term floor with warning (in a clean workspace).
    let clean_ws = scratch_dir("clean-ws");
    let _g_clean = Cleanup(clean_ws.clone());
    let (c_floor, floor_out, _) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "recall-sync".into(),
        "--workspace".into(),
        clean_ws.display().to_string(),
        "--text".into(),
        "bd-123 task-12".into(),
        "--keywords".into(),
        "gh-42".into(),
        "--json".into(),
    ]);
    assert_eq!(c_floor, 0);
    let floor_json = JsonValue::parse(&floor_out).unwrap();
    assert_eq!(
        floor_json
            .get("distinct_non_id_terms")
            .and_then(JsonValue::as_u64),
        Some(0)
    );
    assert!(floor_json
        .get("warning")
        .and_then(JsonValue::as_str)
        .is_some());
    assert!(floor_json
        .get("hits")
        .unwrap()
        .as_array()
        .unwrap()
        .is_empty());

    // 5. Read-only MCP `mnema_recall_sync` works under Access::ReadOnly and refuses `$HOME`.
    let mcp_ro = MnemaMcpServer::open(cfg, Access::ReadOnly).unwrap();
    let sync_mcp = mcp_ro
        .dispatch_line(&format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"mnema_recall_sync","arguments":{{"workspace":"{}","text":"arena deadlock","keywords":["tsan","lock"]}}}}}}"#,
            repo.display().to_string().replace('\\', "\\\\")
        ))
        .unwrap();
    assert!(!sync_mcp.contains("\"isError\":true"), "got: {sync_mcp}");
    let sync_mcp_json = JsonValue::parse(&mcp_text(&sync_mcp)).unwrap();
    assert_eq!(
        sync_mcp_json.get("hits").unwrap().as_array().unwrap().len(),
        1
    );

    let home_refused = mcp_ro
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mnema_recall_sync","arguments":{"workspace":"C:\\Users\\alice","text":"arena deadlock"}}}"#,
        )
        .unwrap();
    assert!(home_refused.contains("\"isError\":true") && home_refused.contains("home directory"));

    // Empty workspace alongside `$HOME` project_root must be refused, not silently dropped.
    let empty_ws_bypass = mcp_ro
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mnema_recall_sync","arguments":{"workspace":"","project_root":"C:\\Users\\alice","text":"arena deadlock"}}}"#,
        )
        .unwrap();
    assert!(empty_ws_bypass.contains("\"isError\":true"));
}

#[test]
fn standalone_conventions_ready_health_states_home_refusal_and_compact_vs_verbose() {
    let home = scratch_dir("conventions");
    let _g = Cleanup(home.clone());

    let (c_init, _, e_init) =
        run_cli_captured(&["--home".into(), home.display().to_string(), "init".into()]);
    assert_eq!(c_init, 0, "stderr: {e_init}");

    let (c_r1, out_r1, _) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "ready".into(),
        "--json".into(),
    ]);
    assert_eq!(c_r1, 0);
    let j_r1 = JsonValue::parse(&out_r1).unwrap();
    assert_eq!(
        j_r1.get("health").and_then(JsonValue::as_str),
        Some("READY_EMPTY")
    );
    assert_eq!(j_r1.get("ready").and_then(JsonValue::as_bool), Some(true));

    let (c_home, _, e_home) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "ready".into(),
        "--project-root".into(),
        r"C:\Users\alice".into(),
        "--json".into(),
    ]);
    assert_ne!(c_home, 0);
    assert!(e_home.contains("home directory"));

    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let mcp = MnemaMcpServer::open(cfg, Access::ReadWrite).unwrap();
    for idx in 0..20 {
        let content = format!(
            "Compact budget stress entry #{idx} with detailed text: {}",
            "checkpoint_verification_payload ".repeat(15)
        );
        let call = JsonValue::object(vec![
            ("jsonrpc", JsonValue::Str("2.0".into())),
            ("id", JsonValue::Int(idx + 1)),
            ("method", JsonValue::Str("tools/call".into())),
            (
                "params",
                JsonValue::object(vec![
                    ("name", JsonValue::Str("mnema_remember".into())),
                    (
                        "arguments",
                        JsonValue::object(vec![("content", JsonValue::Str(content))]),
                    ),
                ]),
            ),
        ])
        .to_json_string();
        let _ = mcp.dispatch_line(&call).unwrap();
    }

    let (c_r2, out_r2, _) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "ready".into(),
        "--json".into(),
    ]);
    assert_eq!(c_r2, 0);
    let j_r2 = JsonValue::parse(&out_r2).unwrap();
    assert_eq!(
        j_r2.get("health").and_then(JsonValue::as_str),
        Some("READY")
    );
    assert_eq!(j_r2.get("ready").and_then(JsonValue::as_bool), Some(true));

    let compact_resp = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":100,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"checkpoint_verification_payload","limit":20}}}"#,
        )
        .unwrap();
    let compact_body = mcp_text(&compact_resp);
    assert!(compact_body.len() <= 3072, "len={}", compact_body.len());
    let compact_json = JsonValue::parse(&compact_body).unwrap();
    let kept_hits = compact_json
        .get("hits")
        .and_then(JsonValue::as_array)
        .map(<[_]>::len)
        .unwrap();
    assert_eq!(
        compact_json.get("count").and_then(JsonValue::as_u64),
        Some(kept_hits as u64),
        "compact recall `count` must match returned `hits.len()`: {compact_body}"
    );
    assert!(
        compact_json
            .get("truncated_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            > 0
    );
    assert!(compact_json
        .get("verbose_hint")
        .and_then(JsonValue::as_str)
        .is_some());

    // Compact `mnema_list` also keeps `count == memories.len()` within <= 3072 bytes.
    let list_resp = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":103,"method":"tools/call","params":{"name":"mnema_list","arguments":{"limit":20}}}"#,
        )
        .unwrap();
    let list_body = mcp_text(&list_resp);
    assert!(list_body.len() <= 3072, "list len={}", list_body.len());
    let list_json = JsonValue::parse(&list_body).unwrap();
    let kept_mems = list_json
        .get("memories")
        .and_then(JsonValue::as_array)
        .map(<[_]>::len)
        .unwrap();
    assert_eq!(
        list_json.get("count").and_then(JsonValue::as_u64),
        Some(kept_mems as u64),
        "compact list `count` must match returned `memories.len()`: {list_body}"
    );

    // `mnema_tandem_sync` & CLI `tandem-sync` refuse `$HOME` in `roots` / `--root`.
    let tandem_mcp_bad = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":104,"method":"tools/call","params":{"name":"mnema_tandem_sync","arguments":{"roots":["C:\\Users\\alice"]}}}"#,
        )
        .unwrap();
    assert!(
        tandem_mcp_bad.contains("\"isError\":true") && tandem_mcp_bad.contains("home directory"),
        "expected $HOME refusal on mnema_tandem_sync: {tandem_mcp_bad}"
    );
    let (c_ts_bad, _, e_ts_bad) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "tandem-sync".into(),
        "--root".into(),
        r"C:\Users\alice".into(),
    ]);
    assert_ne!(c_ts_bad, 0);
    assert!(e_ts_bad.contains("home directory"), "err={e_ts_bad}");

    let verbose_resp = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"checkpoint_verification_payload","limit":20,"verbose":true}}}"#,
        )
        .unwrap();
    let verbose_body = mcp_text(&verbose_resp);
    assert!(verbose_body.len() > 3072, "len={}", verbose_body.len());
    let verbose_json = JsonValue::parse(&verbose_body).unwrap();
    assert_eq!(
        verbose_json
            .get("hits")
            .and_then(JsonValue::as_array)
            .map(<[_]>::len),
        Some(20)
    );

    let bad_root = mcp
        .dispatch_line(
            r#"{"jsonrpc":"2.0","id":102,"method":"tools/call","params":{"name":"mnema_recall","arguments":{"query":"checkpoint","project_root":"/home/bob"}}}"#,
        )
        .unwrap();
    assert!(bad_root.contains("\"isError\":true") && bad_root.contains("home directory"));
}
