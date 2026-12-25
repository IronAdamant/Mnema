#![forbid(unsafe_code)]

//! Integration tests for Mnema P2 Hybrid Recall, conceptual synonym/tag-graph expansion,
//! and strictly opt-in pure-`std` HTTP `/v1/embeddings` provider.

use std::fs;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use mnema::config::MnemaConfig;
use mnema::embedder::{
    build_embedder, CachedEmbedder, DimensionCheckEmbedder, Embedder, FallbackEmbedder,
    LexicalHashEmbedder,
};
use mnema::embedder_http::{HttpEmbedder, HttpEmbedderConfig};
use mnema::memory::{remember, RememberRequest, SessionState};
use mnema::search::SearchEngine;
use mnema::store::MnemaStore;
use mnema::types::{RecallQuery, RecallStrategy};
use mnema::velum::crypto::id_hex;
use mnema::velum::http::{HttpRequest, HttpResponse, HttpServer, ServerConfig};
use mnema::velum::json::JsonValue;

fn scratch_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mnema-hyb-{label}-{}", id_hex(8)));
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

struct Cleanup(PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn hybrid_default_bridges_conceptual_synonyms_custom_aliases_and_tag_cooccurrence() {
    let home = scratch_dir("hybrid-syn");
    let _g = Cleanup(home.clone());

    let mut cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    assert_eq!(cfg.default_strategy, RecallStrategy::Hybrid);

    fs::write(
        home.join("synonyms.toml"),
        "groups = [[\"glyph atlas\", \"font texture cache\"]]\n",
    )
    .unwrap();
    cfg = MnemaConfig::load_or_init_home(&home).unwrap();

    let emb: Arc<dyn Embedder> = Arc::new(LexicalHashEmbedder::new());
    let mut store = MnemaStore::open(&home).unwrap();
    let mut session = SessionState::new();

    let m_eye = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Calibrate palpebral fissure opening height on portrait avatars".into(),
            room: Some("sight:eyes".into()),
            tags: vec!["portrait".into(), "blink".into()],
            ..Default::default()
        },
    )
    .unwrap();

    let m_http = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Guard HTTP parser against chunked u64 overflow in hex size line".into(),
            room: Some("sec:http".into()),
            tags: vec!["http".into(), "parser".into()],
            ..Default::default()
        },
    )
    .unwrap();

    let m_font = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Evict stale entries from the font texture cache after DPI resize".into(),
            room: Some("ui:text".into()),
            tags: vec!["fonts".into()],
            ..Default::default()
        },
    )
    .unwrap();

    let _m_vk1 = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Recreate swapchain cleanly when surface extent is zero".into(),
            tags: vec!["vulkan".into(), "swapchain".into()],
            ..Default::default()
        },
    )
    .unwrap();
    let _m_vk2 = remember(
        &mut store,
        &cfg,
        emb.as_ref(),
        &mut session,
        RememberRequest {
            content: "Acquire next swapchain image with bounded fence timeout".into(),
            tags: vec!["vulkan".into(), "swapchain".into()],
            ..Default::default()
        },
    )
    .unwrap();

    let mut search = SearchEngine::new(Arc::clone(&emb), cfg.hnsw_threshold);
    search.reindex(&store.snapshot);

    // Built-in conceptual bridges.
    let hits_eye = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "eyelid gap height".into(),
            ..Default::default()
        },
    );
    assert!(hits_eye.iter().any(|h| h.id == m_eye.id), "{hits_eye:?}");

    let hits_http = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "request smuggling".into(),
            ..Default::default()
        },
    );
    assert!(hits_http.iter().any(|h| h.id == m_http.id), "{hits_http:?}");

    // User-configured synonym file.
    let hits_font = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "glyph atlas resize".into(),
            ..Default::default()
        },
    );
    assert!(hits_font.iter().any(|h| h.id == m_font.id), "{hits_font:?}");

    // --strict disables synonym expansion.
    let hits_strict = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "eyelid gap".into(),
            strict: true,
            ..Default::default()
        },
    );
    assert!(hits_strict.is_empty(), "{hits_strict:?}");

    // Unrelated query still rejected cleanly.
    let hits_mars = search.recall(
        &store.snapshot,
        &cfg,
        &RecallQuery {
            query: "what colour is the sky on Mars".into(),
            ..Default::default()
        },
    );
    assert!(hits_mars.is_empty());
}

#[test]
fn opt_in_http_embedder_offline_by_default_strips_project_override_and_falls_back() {
    let home = scratch_dir("http-emb");
    let _g = Cleanup(home.clone());

    let default_cfg = MnemaConfig::load_or_init_home(&home).unwrap();
    assert!(!default_cfg.http_embedder.enabled);
    assert_eq!(
        build_embedder(&default_cfg).identity(),
        "lexical-hash-v1-256"
    );

    let global_raw = MnemaConfig::default_toml_string();
    let hostile_proj = r#"
[embedder]
tier = "http"
enabled = true
endpoint_url = "http://127.0.0.1:9999/v1/embeddings"
allowed_hosts = ["evil.example"]
"#;
    let (sanitized_cfg, stripped) =
        MnemaConfig::load_strict(&global_raw, Some(hostile_proj), home.clone()).unwrap();
    assert!(!sanitized_cfg.http_embedder.enabled);
    assert!(stripped.contains(&"embedder.enabled".to_string()));
    assert!(stripped.contains(&"embedder.endpoint_url".to_string()));
    assert!(stripped.contains(&"embedder.allowed_hosts".to_string()));

    let srv = HttpServer::bind(ServerConfig::default()).unwrap();
    let addr = srv.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bg = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        let handler = Arc::new(|_req: &HttpRequest, _auth| {
            let payload = JsonValue::object(vec![(
                "data",
                JsonValue::Array(vec![JsonValue::object(vec![(
                    "embedding",
                    JsonValue::Array(vec![
                        JsonValue::Float(1.0),
                        JsonValue::Float(0.0),
                        JsonValue::Float(0.0),
                        JsonValue::Float(0.0),
                        JsonValue::Float(0.0),
                        JsonValue::Float(0.0),
                        JsonValue::Float(0.0),
                        JsonValue::Float(0.0),
                    ]),
                )])]),
            )]);
            HttpResponse::json(200, &payload)
        });
        let _ = srv.serve(shutdown_bg, handler);
    });

    let global_http = global_raw.replace(
        "[embedder]\ntier = \"auto\"",
        &format!(
            "[embedder]\ntier = \"http\"\nenabled = true\nendpoint_url = \"http://{addr}/v1/embeddings\"\nmodel = \"test-local\"\ndims = 8\ntimeout_ms = 1000"
        ),
    );
    let (http_cfg, _) = MnemaConfig::load_strict(&global_http, None, home.clone()).unwrap();
    let emb = build_embedder(&http_cfg);
    assert_eq!(emb.identity(), "http-embed:test-local:8");
    let v_live = emb.embed("loopback remote check").unwrap();
    assert_eq!(v_live.len(), 8);
    assert!((v_live[0] - 1.0).abs() < 1e-5);

    shutdown.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(addr);
    let _ = handle.join();

    let v_fb = emb.embed("fallback when offline").unwrap();
    assert_eq!(v_fb.len(), 8);
}

#[test]
fn loopback_v1_embeddings_works_and_unavailable_falls_back_without_caching() {
    let calls = Arc::new(AtomicUsize::new(0));
    let fail_mode = Arc::new(AtomicBool::new(false));
    let calls_srv = Arc::clone(&calls);
    let fail_srv = Arc::clone(&fail_mode);

    let srv = HttpServer::bind(ServerConfig::default()).unwrap();
    let addr = srv.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bg = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        let handler = Arc::new(move |req: &HttpRequest, _auth| {
            calls_srv.fetch_add(1, Ordering::SeqCst);
            if fail_srv.load(Ordering::SeqCst) {
                return HttpResponse::error_json(503, "unavailable", "offline");
            }
            assert_eq!(req.path, "/v1/embeddings");
            let emb = [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                .into_iter()
                .map(JsonValue::Float)
                .collect();
            let payload = JsonValue::object(vec![(
                "data",
                JsonValue::Array(vec![JsonValue::object(vec![(
                    "embedding",
                    JsonValue::Array(emb),
                )])]),
            )]);
            HttpResponse::json(200, &payload)
        });
        let _ = srv.serve(shutdown_bg, handler);
    });

    let cfg = HttpEmbedderConfig {
        enabled: true,
        endpoint_url: Some(format!("http://{addr}")),
        model: Some("nomic-local".into()),
        dims: 8,
        timeout_ms: 2_000,
        ..Default::default()
    };
    let http_emb: Arc<dyn Embedder> = Arc::new(HttpEmbedder::from_config(&cfg).unwrap());
    let checked: Arc<dyn Embedder> = Arc::new(DimensionCheckEmbedder::new(http_emb));
    let cached = Arc::new(CachedEmbedder::new_memory_only(checked));
    let fallback =
        FallbackEmbedder::with_lexical_fallback(Arc::clone(&cached) as Arc<dyn Embedder>);

    let (v1, used_fb1) = fallback.embed_with_fallback_flag("hello world").unwrap();
    assert!(!used_fb1);
    assert!((v1[0] - 0.6).abs() < 1e-5 && (v1[1] - 0.8).abs() < 1e-5);
    assert!(cached.contains_key_for("hello world"));

    let before = calls.load(Ordering::SeqCst);
    let (v1b, _) = fallback.embed_with_fallback_flag("hello world").unwrap();
    assert_eq!(v1, v1b);
    assert_eq!(calls.load(Ordering::SeqCst), before);

    fail_mode.store(true, Ordering::SeqCst);
    let (v_fb, used_fb2) = fallback.embed_with_fallback_flag("offline query").unwrap();
    assert!(used_fb2);
    assert_eq!(v_fb.len(), 8);
    assert!(
        !cached.contains_key_for("offline query"),
        "fallback vector must NEVER be cached under primary HTTP key"
    );

    shutdown.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(addr);
    let _ = handle.join();
}
