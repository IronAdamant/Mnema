#![forbid(unsafe_code)]

//! Targeted regression suite reproducing Pass #1 Adversarial QA defects M6–M10.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use mnema::cli::run_cli_captured;
use mnema::config::MnemaConfig;
use mnema::embedder::{Embedder, LexicalHashEmbedder};
use mnema::embedder_http::{HttpEmbedder, HttpEmbedderConfig};
use mnema::memory::{forget_memory, remember, MemoryError, RememberRequest, SessionState};
use mnema::recall_sync_query::{build_orthogonal_queries, derive_hit_title, is_bare_tracking_id};
use mnema::store::MnemaStore;
use mnema::velum::crypto::id_hex;
use mnema::velum::json::JsonValue;

struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mnema-p1-{label}-{}", id_hex(8)));
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

#[test]
fn m6_superseded_relatum_excluded_and_frontmatter_title_extracted() {
    let home = std::env::temp_dir().join(format!("mnema-p1-m6-home-{}", id_hex(8)));
    let ws = scratch("m6-ws");
    let _g_ws = Cleanup(ws.clone());
    let dec_dir = ws.join(".swarmnotes").join("decisions");
    fs::create_dir_all(&dec_dir).unwrap();

    fs::write(
        dec_dir.join("old-dec.md"),
        "---\nid: dec-old-1\nkind: decision\nstatus: superseded\nsuperseded_by: dec-new-2\nsummary: Legacy quantum_flux protocol valve\n---\nOld quantum_flux protocol valve details.\n",
    )
    .unwrap();
    fs::write(
        dec_dir.join("new-dec.md"),
        "---\nid: dec-new-2\nkind: decision\nstatus: active\nsummary: Active quantum_flux protocol valve design\n---\n# Active Valve\nModern quantum_flux protocol valve.\n",
    )
    .unwrap();

    let (code, stdout, stderr) = run_cli_captured(&[
        "--home".into(),
        home.display().to_string(),
        "recall-sync".into(),
        "--json".into(),
        "--workspace".into(),
        ws.display().to_string(),
        "--text".into(),
        "quantum_flux protocol valve".into(),
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(!home.exists());
    let val = JsonValue::parse(&stdout).unwrap();
    let hits = val.get("hits").unwrap().as_array().unwrap();
    assert_eq!(hits.len(), 1, "superseded note must be excluded: {stdout}");
    assert!(hits[0]
        .get("canonical_ref")
        .and_then(JsonValue::as_str)
        .unwrap()
        .contains("dec-new-2"));
    let title = hits[0].get("title").and_then(JsonValue::as_str).unwrap();
    assert_ne!(title, "---");
    assert!(title.contains("Active quantum_flux protocol valve design"));

    assert_eq!(
        derive_hit_title("---\nid: x\n---\n# Real Heading\nBody"),
        "Real Heading"
    );
}

#[test]
fn m7_tombstone_edge_punctuation_and_composite_ticket_id_floor() {
    let home = scratch("m7-tomb");
    let _g = Cleanup(home.clone());
    let cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();
    let mut session = SessionState::new();

    let rec = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "quantum_flux forbidden legacy secret valve".into(),
            ..Default::default()
        },
    )
    .unwrap();
    forget_memory(&mut store, &rec.id, true, "banned", Some("qa")).unwrap();

    for variant in [
        "quantum_flux forbidden legacy secret valve,",
        "quantum_flux forbidden legacy secret valve\"",
        "\"quantum_flux forbidden legacy secret valve\"",
        "quantum_flux forbidden legacy secret valve)",
    ] {
        let err = remember(
            &mut store,
            &cfg,
            emb.as_ref(),
            &mut session,
            RememberRequest {
                content: variant.into(),
                ..Default::default()
            },
        )
        .expect_err("punctuation variant must be blocked by tombstone");
        assert!(
            matches!(err, MemoryError::RejectedValue(_)),
            "variant={variant}"
        );
    }

    for id_text in [
        "bd-123.1 gh-456.2",
        "bd-123/gh-456",
        "bd-123:pr-99",
        "gh#456",
    ] {
        let built = build_orthogonal_queries(id_text, None, &[], None);
        assert_eq!(
            built.distinct_non_id_terms, 0,
            "ticket IDs bypassed signal floor for '{id_text}': {:?}",
            built.all_signal_terms
        );
    }
    assert!(is_bare_tracking_id("bd-123.1"));
    assert!(is_bare_tracking_id("bd-123/gh-456"));
    assert!(is_bare_tracking_id("bd-123:pr-99"));
}

#[test]
fn m8_corrupt_wal_and_snap_report_error_in_doctor_and_ready_json() {
    // Part A: Corrupt state.wal
    let home_wal = scratch("m8-wal");
    let _g1 = Cleanup(home_wal.clone());
    let _ = MnemaConfig::load_or_init_home(&home_wal).unwrap();
    fs::write(home_wal.join("state.wal"), [0xDEu8; 50]).unwrap();

    let (c_doc, doc_out, _) = run_cli_captured(&[
        "--home".into(),
        home_wal.display().to_string(),
        "doctor".into(),
    ]);
    assert_eq!(c_doc, 0);
    let doc_j = JsonValue::parse(&doc_out).unwrap();
    assert_eq!(
        doc_j
            .get("wal")
            .unwrap()
            .get("ok")
            .and_then(JsonValue::as_bool),
        Some(false),
        "doctor must flag corrupt WAL: {doc_out}"
    );
    assert_eq!(
        doc_j.get("healthy").and_then(JsonValue::as_bool),
        Some(false)
    );

    let (c_r1, r1_out, _) = run_cli_captured(&[
        "--home".into(),
        home_wal.display().to_string(),
        "ready".into(),
        "--json".into(),
    ]);
    assert_eq!(c_r1, 1);
    let r1_j = JsonValue::parse(&r1_out).expect("ready --json must emit JSON on corrupt WAL");
    assert_eq!(r1_j.get("ready").and_then(JsonValue::as_bool), Some(false));
    assert_eq!(
        r1_j.get("health").and_then(JsonValue::as_str),
        Some("ERROR")
    );

    // Part B: Corrupt state.snap
    let home_snap = scratch("m8-snap");
    let _g2 = Cleanup(home_snap.clone());
    {
        let mut s = MnemaStore::open(&home_snap).unwrap();
        s.compact().unwrap();
    }
    let snap_path = home_snap.join("state.snap");
    let mut snap_bytes = fs::read(&snap_path).unwrap();
    let mid = snap_bytes.len() / 2;
    snap_bytes[mid] ^= 0xFF;
    fs::write(&snap_path, &snap_bytes).unwrap();

    let (c_r2, r2_out, r2_err) = run_cli_captured(&[
        "--home".into(),
        home_snap.display().to_string(),
        "ready".into(),
        "--json".into(),
    ]);
    assert_eq!(c_r2, 1);
    assert!(
        r2_err.is_empty(),
        "expected JSON on stdout, not stderr: {r2_err}"
    );
    let r2_j = JsonValue::parse(&r2_out).expect("ready --json must emit JSON on corrupt snap");
    assert_eq!(r2_j.get("ready").and_then(JsonValue::as_bool), Some(false));
    assert_eq!(
        r2_j.get("health").and_then(JsonValue::as_str),
        Some("ERROR")
    );
}

#[test]
fn m9_allowlisted_remote_host_does_not_allow_loopback_rebind() {
    let cfg = HttpEmbedderConfig {
        enabled: true,
        endpoint_url: Some("http://[::ffff:127.0.0.1]:8080/v1/embeddings".into()),
        model: Some("m".into()),
        dims: 8,
        allowed_hosts: vec!["::ffff:127.0.0.1".into()],
        timeout_ms: 500,
        ..Default::default()
    };
    let emb = HttpEmbedder::from_config(&cfg).expect("constructed with allowlist");
    let err = emb
        .embed("secret")
        .expect_err("must block IPv4-mapped loopback");
    assert!(err.contains("SSRF"), "err={err}");
}

#[test]
fn m10_concurrent_cli_remember_processes_all_succeed() {
    let home = scratch("m10-concurrent");
    let _g = Cleanup(home.clone());
    let bin = env!("CARGO_BIN_EXE_mnema");
    let mut children = Vec::new();
    for i in 0..8 {
        let child = Command::new(bin)
            .args([
                "--home",
                &home.display().to_string(),
                "remember",
                &format!("concurrent cli write item #{i}"),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn mnema remember");
        children.push((i, child));
    }
    for (i, child) in children {
        let out = child.wait_with_output().expect("wait child");
        assert!(
            out.status.success(),
            "child {i} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let store = MnemaStore::open_readonly(&home).expect("open store");
    assert_eq!(store.snapshot.memories.len(), 8);
}
