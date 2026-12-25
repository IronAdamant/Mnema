//! Warm HTTP daemon (`mnema-serve`) backed by `velum::http::HttpServer`.
//!
//! Architecture highlights:
//! - Loopback `HostGuard` enabled and CORS disabled by default.
//! - Dual-level Admin / Read-Only SHA-256 Bearer authentication via `velum::http::AuthConfig`.
//! - Startup pre-lock embedder warmup + lock-free 2-permit [`EmbedGate`] counting semaphore
//!   (`Mutex + Condvar`) returning `429 Too Many Requests` under burst overload rather than
//!   starving the server or holding the store mutex during embedding computation.
//! - Store identity endpoint (`GET /store`) enabling CLI auto-proxy verification.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::config::MnemaConfig;
use crate::dream::run_dream_with_min_age;
use crate::embedder::{build_embedder, Embedder};
use crate::graph::{
    link_atlas_with_privacy, link_doc_with_privacy, link_memories_with_privacy, related_walk,
};
use crate::memory::{list_memories, remember, MemoryError, SessionState};
use crate::project_root::{parse_mcp_project_root, resolve_project_root, validate_home_path};
use crate::search::SearchEngine;
use crate::serve_auth::{
    check_csrf_and_host, check_json_content_type, ensure_serve_auth, is_loopback_bind,
};
use crate::store::MnemaStore;
use crate::tandem::{default_scan_roots, sync_tandem};
use crate::types::EdgeType;
use crate::velum::http::{
    AuthConfig, AuthLevel, HttpRequest, HttpResponse, HttpServer, ServerConfig,
};
use crate::velum::json::JsonValue;
use crate::viewer::parse_query_params;

/// Default maximum concurrent embedding operations before returning HTTP 429.
pub const DEFAULT_EMBED_PERMITS: usize = 2;

/// Counting semaphore (`Mutex + Condvar`) gating concurrent embedding work outside the
/// store mutex. Returns `None` (mapped to HTTP `429 Too Many Requests`) under burst overload.
pub struct EmbedGate {
    in_flight: Mutex<usize>,
    condvar: Condvar,
    max_permits: usize,
}

impl EmbedGate {
    pub fn new(max_permits: usize) -> Arc<Self> {
        Arc::new(Self {
            in_flight: Mutex::new(0),
            condvar: Condvar::new(),
            max_permits: max_permits.max(1),
        })
    }

    /// Non-blocking immediate permit acquisition (returns `None` when saturated).
    pub fn try_acquire(self: &Arc<Self>) -> Option<EmbedPermit> {
        let mut guard = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if *guard >= self.max_permits {
            return None;
        }
        *guard += 1;
        Some(EmbedPermit {
            gate: Arc::clone(self),
        })
    }

    /// Bounded-wait permit acquisition returning `None` after `timeout` under burst overload.
    pub fn try_acquire_timeout(self: &Arc<Self>, timeout: Duration) -> Option<EmbedPermit> {
        if timeout.is_zero() {
            return self.try_acquire();
        }
        let deadline = Instant::now() + timeout;
        let mut guard = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        while *guard >= self.max_permits {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next_guard, wait_res) = self
                .condvar
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() && *guard >= self.max_permits {
                return None;
            }
        }
        *guard += 1;
        Some(EmbedPermit {
            gate: Arc::clone(self),
        })
    }

    pub fn in_flight(&self) -> usize {
        *self.in_flight.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn max_permits(&self) -> usize {
        self.max_permits
    }
}

/// RAII permit released back to [`EmbedGate`] on drop.
pub struct EmbedPermit {
    gate: Arc<EmbedGate>,
}

impl Drop for EmbedPermit {
    fn drop(&mut self) {
        let mut guard = self
            .gate
            .in_flight
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = guard.saturating_sub(1);
        self.gate.condvar.notify_one();
    }
}

/// Mutable store + search + session state protected by a single daemon mutex
/// (never held during pre-lock embedding calls).
struct LockedEngine {
    store: MnemaStore,
    search: SearchEngine,
    session: SessionState,
}

/// Shared runtime state for `mnema-serve`.
pub struct DaemonState {
    pub config: MnemaConfig,
    pub embedder: Arc<dyn Embedder>,
    pub embed_gate: Arc<EmbedGate>,
    pub embed_acquire_timeout: Duration,
    loopback_only: bool,
    engine: Mutex<LockedEngine>,
}

impl DaemonState {
    /// Initializes daemon state, enforces mandatory auth configuration, performs pre-lock
    /// embedder warmup BEFORE opening/locking the store, and constructs the 2-permit [`EmbedGate`].
    pub fn open(mut config: MnemaConfig) -> Result<Arc<Self>, String> {
        let bind_addr = config.server_bind.clone();
        let resolved_auth = ensure_serve_auth(&mut config, &bind_addr)?;
        if let Some(ref path) = resolved_auth.generated_token_path {
            eprintln!(
                "mnema-serve: using auth token stored at {} (pass as Authorization: Bearer <token>)",
                path.display()
            );
        }
        let loopback_only = is_loopback_bind(&bind_addr);

        let embedder = build_embedder(&config);
        // Pre-lock embedding warmup (never holds the store mutex).
        let _ = embedder.embed("mnema daemon warmup");

        let store = MnemaStore::open_with_role(&config.home_dir, "mnema-serve")?;
        let mut search = SearchEngine::new(Arc::clone(&embedder), config.hnsw_threshold);
        search.reindex(&store.snapshot);
        let _ = search.verify_or_rebuild_keys_sidecar(&config.home_dir, &store.snapshot, false);

        Ok(Arc::new(Self {
            config,
            embedder,
            embed_gate: EmbedGate::new(DEFAULT_EMBED_PERMITS),
            embed_acquire_timeout: Duration::from_millis(50),
            loopback_only,
            engine: Mutex::new(LockedEngine {
                store,
                search,
                session: SessionState::new(),
            }),
        }))
    }

    /// Initializes daemon state with a custom embedder and gate timeout (useful for tests).
    pub fn open_with_embedder(
        mut config: MnemaConfig,
        embedder: Arc<dyn Embedder>,
        embed_acquire_timeout: Duration,
    ) -> Result<Arc<Self>, String> {
        let bind_addr = config.server_bind.clone();
        ensure_serve_auth(&mut config, &bind_addr)?;
        let loopback_only = is_loopback_bind(&bind_addr);

        // Pre-lock embedding warmup.
        let _ = embedder.embed("mnema daemon warmup");

        let store = MnemaStore::open_with_role(&config.home_dir, "mnema-serve")?;
        let mut search = SearchEngine::new(Arc::clone(&embedder), config.hnsw_threshold);
        search.reindex(&store.snapshot);
        let _ = search.verify_or_rebuild_keys_sidecar(&config.home_dir, &store.snapshot, false);

        Ok(Arc::new(Self {
            config,
            embedder,
            embed_gate: EmbedGate::new(DEFAULT_EMBED_PERMITS),
            embed_acquire_timeout,
            loopback_only,
            engine: Mutex::new(LockedEngine {
                store,
                search,
                session: SessionState::new(),
            }),
        }))
    }

    /// Dispatch a single HTTP request against the daemon state.
    pub fn handle_request(&self, req: &HttpRequest, auth: AuthLevel) -> HttpResponse {
        if let Some(resp) = check_csrf_and_host(req, self.loopback_only) {
            return resp;
        }
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                self.handle_health()
            }
            ("GET", "/store") => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                self.handle_store()
            }
            ("GET", "/stats") => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                self.handle_stats()
            }
            ("POST", "/remember") => {
                if let Some(resp) = self.require_write(auth) {
                    return resp;
                }
                if let Some(resp) = check_json_content_type(req) {
                    return resp;
                }
                self.handle_remember(req)
            }
            ("POST", "/recall") => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                self.handle_recall(req)
            }
            ("POST", "/link") => {
                if let Some(resp) = self.require_write(auth) {
                    return resp;
                }
                if let Some(resp) = check_json_content_type(req) {
                    return resp;
                }
                self.handle_link(req)
            }
            ("GET", "/related") => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                self.handle_related(req)
            }
            ("GET", "/memories") => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                self.handle_memories(req)
            }
            ("GET", "/rooms") => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                self.handle_rooms()
            }
            ("POST", "/tandem/sync") => {
                if let Some(resp) = self.require_write(auth) {
                    return resp;
                }
                if let Some(resp) = check_json_content_type(req) {
                    return resp;
                }
                self.handle_tandem_sync(req)
            }
            ("POST", "/dream") => {
                if let Some(resp) = self.require_write(auth) {
                    return resp;
                }
                if let Some(resp) = check_json_content_type(req) {
                    return resp;
                }
                self.handle_dream(req, auth)
            }
            ("GET", "/export") => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                self.handle_export()
            }
            _ => {
                if let Some(resp) = self.require_read(auth) {
                    return resp;
                }
                HttpResponse::error_json(404, "not_found", "unknown mnema-serve endpoint")
            }
        }
    }

    fn require_read(&self, auth: AuthLevel) -> Option<HttpResponse> {
        match auth {
            AuthLevel::Admin | AuthLevel::ReadOnly => None,
            AuthLevel::Public => Some(HttpResponse::error_json(
                401,
                "unauthorized",
                "valid Bearer token required",
            )),
        }
    }

    fn require_write(&self, auth: AuthLevel) -> Option<HttpResponse> {
        match auth {
            AuthLevel::Admin => None,
            AuthLevel::ReadOnly => Some(HttpResponse::error_json(
                403,
                "forbidden",
                "admin Bearer token required for mutating endpoint",
            )),
            AuthLevel::Public => Some(HttpResponse::error_json(
                401,
                "unauthorized",
                "valid admin Bearer token required",
            )),
        }
    }

    fn handle_health(&self) -> HttpResponse {
        let store_id = {
            let eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
            eng.store.snapshot.store_id.clone()
        };
        let payload = JsonValue::object(vec![
            ("status", JsonValue::Str("ok".to_string())),
            ("store_id", JsonValue::Str(store_id)),
            (
                "embedder",
                JsonValue::Str(self.embedder.identity().to_string()),
            ),
            ("embedder_dims", JsonValue::Int(self.embedder.dims() as i64)),
            (
                "embed_gate_in_flight",
                JsonValue::Int(self.embed_gate.in_flight() as i64),
            ),
            (
                "embed_gate_max_permits",
                JsonValue::Int(self.embed_gate.max_permits() as i64),
            ),
        ]);
        HttpResponse::json(200, &payload)
    }

    fn handle_store(&self) -> HttpResponse {
        let eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let payload = JsonValue::object(vec![
            (
                "store_id",
                JsonValue::Str(eng.store.snapshot.store_id.clone()),
            ),
            (
                "identity_hash",
                JsonValue::Str(eng.store.store_identity_hash()),
            ),
            (
                "schema_version",
                JsonValue::Int(i64::from(eng.store.snapshot.schema_version)),
            ),
            (
                "home_dir",
                JsonValue::Str(eng.store.home_dir.display().to_string()),
            ),
            (
                "default_strategy",
                JsonValue::Str(self.config.default_strategy.as_str().to_string()),
            ),
        ]);
        HttpResponse::json(200, &payload)
    }

    fn handle_stats(&self) -> HttpResponse {
        let eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let snap = &eng.store.snapshot;
        let live_memories = snap.memories.values().filter(|m| !m.deprecated).count();
        let deprecated_memories = snap.memories.len().saturating_sub(live_memories);
        let payload = JsonValue::object(vec![
            ("store_id", JsonValue::Str(snap.store_id.clone())),
            (
                "identity_hash",
                JsonValue::Str(eng.store.store_identity_hash()),
            ),
            (
                "schema_version",
                JsonValue::Int(i64::from(snap.schema_version)),
            ),
            ("memories", JsonValue::Int(snap.memories.len() as i64)),
            ("live_memories", JsonValue::Int(live_memories as i64)),
            (
                "deprecated_memories",
                JsonValue::Int(deprecated_memories as i64),
            ),
            (
                "memory_edges",
                JsonValue::Int(snap.memory_edges.len() as i64),
            ),
            (
                "memory_doc_edges",
                JsonValue::Int(snap.memory_doc_edges.len() as i64),
            ),
            (
                "memory_graph_edges",
                JsonValue::Int(snap.memory_graph_edges.len() as i64),
            ),
            ("rooms", JsonValue::Int(snap.rooms.len() as i64)),
            ("tombstones", JsonValue::Int(snap.tombstones.len() as i64)),
            ("documents", JsonValue::Int(snap.documents.len() as i64)),
            ("skills", JsonValue::Int(snap.skills.len() as i64)),
            (
                "observations",
                JsonValue::Int(snap.observations.len() as i64),
            ),
            (
                "federated_refs",
                JsonValue::Int(snap.federated_refs.len() as i64),
            ),
            ("timeline", JsonValue::Int(snap.timeline.len() as i64)),
            (
                "maintenance_runs",
                JsonValue::Int(snap.maintenance_runs.len() as i64),
            ),
            (
                "last_backup_at_ms",
                match snap.last_backup_at_ms {
                    Some(v) => JsonValue::Int(v),
                    None => JsonValue::Null,
                },
            ),
            (
                "embedder_identity",
                JsonValue::Str(self.embedder.identity().to_string()),
            ),
            ("embedder_dims", JsonValue::Int(self.embedder.dims() as i64)),
        ]);
        HttpResponse::json(200, &payload)
    }

    fn handle_remember(&self, req: &HttpRequest) -> HttpResponse {
        let body = match parse_json_body(req) {
            Ok(v) => v,
            Err(resp) => return resp,
        };
        let rem_req = match crate::mcp_validate::parse_remember_request_strict(&body, false) {
            Ok(r) => r,
            Err(msg) => return HttpResponse::error_json(400, "invalid_input", &msg),
        };

        let Some(_permit) = self
            .embed_gate
            .try_acquire_timeout(self.embed_acquire_timeout)
        else {
            return HttpResponse::error_json(
                429,
                "too_many_requests",
                "embed gate saturated (2 permits in flight); retry later",
            );
        };

        // Pre-lock embedding warmup outside the store mutex (cached by CachedEmbedder).
        let _ = self.embedder.embed(&rem_req.content);

        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let LockedEngine {
            store,
            search,
            session,
        } = &mut *eng;

        match remember(
            store,
            &self.config,
            self.embedder.as_ref(),
            session,
            rem_req,
        ) {
            Ok(rec) => {
                search.reindex(&store.snapshot);
                let _ = search.verify_or_rebuild_keys_sidecar(
                    &self.config.home_dir,
                    &store.snapshot,
                    false,
                );
                HttpResponse::json(201, &rec.to_json())
            }
            Err(err) => memory_error_response(&err),
        }
    }

    fn handle_recall(&self, req: &HttpRequest) -> HttpResponse {
        let body = match parse_json_body(req) {
            Ok(v) => v,
            Err(resp) => return resp,
        };
        let (query, explicit_sources) = match crate::mcp_validate::parse_recall_query_strict(
            &body,
            &self.config,
            "POST /recall",
        ) {
            Ok(parsed) => parsed,
            Err(msg) => return HttpResponse::error_json(400, "invalid_input", &msg),
        };

        let Some(_permit) = self
            .embed_gate
            .try_acquire_timeout(self.embed_acquire_timeout)
        else {
            return HttpResponse::error_json(
                429,
                "too_many_requests",
                "embed gate saturated (2 permits in flight); retry later",
            );
        };

        // Pre-lock query embedding outside the store mutex.
        if !query.query.trim().is_empty() {
            let _ = self.embedder.embed(&query.query);
        }

        let effective_strategy = query.strategy.unwrap_or(self.config.default_strategy);

        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let LockedEngine {
            store,
            search,
            session,
        } = &mut *eng;

        if let Some(ref sid) = query.session_id {
            session.record_recall(sid);
        }
        let outcome = search.recall_with_live(
            &store.snapshot,
            &self.config,
            &query,
            None,
            explicit_sources,
        );
        let hits_json: Vec<JsonValue> = outcome.hits.iter().map(|h| h.to_json()).collect();

        let mut fields = vec![
            (
                "strategy",
                JsonValue::Str(effective_strategy.as_str().to_string()),
            ),
            ("count", JsonValue::Int(hits_json.len() as i64)),
            ("hits", JsonValue::Array(hits_json)),
        ];
        if outcome.hits.is_empty() {
            if let Some(why) = outcome.why_empty {
                fields.push(("why_empty", JsonValue::Str(why)));
            }
        }
        let payload = JsonValue::object(fields);
        HttpResponse::json(200, &payload)
    }

    fn handle_link(&self, req: &HttpRequest) -> HttpResponse {
        let body = match parse_json_body(req) {
            Ok(v) => v,
            Err(resp) => return resp,
        };
        if let Err(e) = crate::mcp_validate::reject_unknown_params(
            &body,
            "POST /link",
            &[
                "source",
                "source_id",
                "memory_id",
                "target",
                "target_id",
                "edge_type",
                "type",
                "context",
                "doc_id",
                "atlas_ref",
                "relation",
            ],
        ) {
            return HttpResponse::error_json(400, "invalid_params", &e);
        }
        let s1 = match crate::mcp_validate::opt_str(&body, "source") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let s2 = match crate::mcp_validate::opt_str(&body, "source_id") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let s3 = match crate::mcp_validate::opt_str(&body, "memory_id") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let Some(source) = s1.or(s2).or(s3).filter(|s| !s.trim().is_empty()) else {
            return HttpResponse::error_json(400, "invalid_input", "missing source id");
        };
        let doc_id = match crate::mcp_validate::opt_str(&body, "doc_id") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let atlas_ref = match crate::mcp_validate::opt_str(&body, "atlas_ref") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let relation = match crate::mcp_validate::opt_str(&body, "relation") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let t1 = match crate::mcp_validate::opt_str(&body, "target") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let t2 = match crate::mcp_validate::opt_str(&body, "target_id") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let et1 = match crate::mcp_validate::opt_str(&body, "edge_type") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let et2 = match crate::mcp_validate::opt_str(&body, "type") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let context = match crate::mcp_validate::opt_str(&body, "context") {
            Ok(v) => v.map(ToString::to_string),
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };

        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());

        if let Some(doc_id) = doc_id {
            let rel = relation.unwrap_or("references_doc");
            return match link_doc_with_privacy(
                &mut eng.store,
                source,
                doc_id,
                rel,
                self.config.privacy_mode,
            ) {
                Ok(e) => HttpResponse::json(
                    200,
                    &JsonValue::object(vec![
                        ("kind", JsonValue::Str("doc".to_string())),
                        ("memory_id", JsonValue::Str(e.memory_id)),
                        ("doc_id", JsonValue::Str(e.doc_id)),
                        ("relation", JsonValue::Str(e.relation)),
                        ("created_at_ms", JsonValue::Int(e.created_at_ms)),
                    ]),
                ),
                Err(err) => memory_error_response(&err),
            };
        }

        if let Some(atlas_ref) = atlas_ref {
            let rel = relation.unwrap_or("references_graph");
            return match link_atlas_with_privacy(
                &mut eng.store,
                source,
                atlas_ref,
                rel,
                self.config.privacy_mode,
            ) {
                Ok(e) => HttpResponse::json(
                    200,
                    &JsonValue::object(vec![
                        ("kind", JsonValue::Str("graph".to_string())),
                        ("memory_id", JsonValue::Str(e.memory_id)),
                        ("atlas_ref", JsonValue::Str(e.atlas_ref)),
                        ("relation", JsonValue::Str(e.relation)),
                        ("created_at_ms", JsonValue::Int(e.created_at_ms)),
                    ]),
                ),
                Err(err) => memory_error_response(&err),
            };
        }

        let Some(target) = t1.or(t2).filter(|s| !s.trim().is_empty()) else {
            return HttpResponse::error_json(400, "invalid_input", "missing target id");
        };
        let edge_str = et1.or(et2).unwrap_or("related_to");
        let Some(edge_type) = EdgeType::parse(edge_str) else {
            return HttpResponse::error_json(
                400,
                "invalid_input",
                &format!("unknown edge_type '{edge_str}'"),
            );
        };

        match link_memories_with_privacy(
            &mut eng.store,
            source,
            target,
            edge_type,
            context,
            self.config.privacy_mode,
        ) {
            Ok(edge) => {
                eng.search.invalidate_cache();
                HttpResponse::json(
                    200,
                    &JsonValue::object(vec![
                        ("id", JsonValue::Str(edge.id)),
                        ("source_id", JsonValue::Str(edge.source_id)),
                        ("target_id", JsonValue::Str(edge.target_id)),
                        (
                            "edge_type",
                            JsonValue::Str(edge.edge_type.as_str().to_string()),
                        ),
                        ("weight", JsonValue::Float(edge.weight)),
                        ("created_at_ms", JsonValue::Int(edge.created_at_ms)),
                    ]),
                )
            }
            Err(err) => memory_error_response(&err),
        }
    }

    fn handle_related(&self, req: &HttpRequest) -> HttpResponse {
        let params = parse_query_params(&req.query);
        let Some(id) = params.get("id").filter(|s| !s.trim().is_empty()) else {
            return HttpResponse::error_json(400, "invalid_input", "missing 'id' query parameter");
        };
        let depth = params
            .get("depth")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2);
        let limit = params
            .get("limit")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(50);

        let eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        match related_walk(&eng.store.snapshot, id, depth, limit) {
            Ok(val) => HttpResponse::json(200, &val),
            Err(err) => memory_error_response(&err),
        }
    }

    fn handle_memories(&self, req: &HttpRequest) -> HttpResponse {
        let params = parse_query_params(&req.query);
        let room = params.get("room").map(String::as_str);
        let tag = params.get("tag").map(String::as_str);
        let include_deprecated = params
            .get("include_deprecated")
            .map(|v| v == "true" || v == "1")
            .unwrap_or(false);
        let limit = params
            .get("limit")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(100);

        let eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let mems = list_memories(&eng.store.snapshot, room, tag, include_deprecated, limit);
        let arr: Vec<JsonValue> = mems.iter().map(|m| m.to_json()).collect();
        HttpResponse::json(
            200,
            &JsonValue::object(vec![
                ("count", JsonValue::Int(arr.len() as i64)),
                ("memories", JsonValue::Array(arr)),
            ]),
        )
    }

    fn handle_rooms(&self) -> HttpResponse {
        let eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let snap = &eng.store.snapshot;
        let rooms: Vec<JsonValue> = snap
            .rooms
            .values()
            .map(|r| {
                let count = snap
                    .memories
                    .values()
                    .filter(|m| !m.deprecated && m.room.as_deref() == Some(r.name.as_str()))
                    .count();
                JsonValue::object(vec![
                    ("id", JsonValue::Str(r.id.clone())),
                    ("name", JsonValue::Str(r.name.clone())),
                    ("category", JsonValue::Str(r.category.clone())),
                    ("title", JsonValue::Str(r.title.clone())),
                    ("description", JsonValue::Str(r.description.clone())),
                    (
                        "aliases",
                        JsonValue::Array(r.aliases.iter().cloned().map(JsonValue::Str).collect()),
                    ),
                    ("live_memories", JsonValue::Int(count as i64)),
                ])
            })
            .collect();
        HttpResponse::json(
            200,
            &JsonValue::object(vec![
                ("count", JsonValue::Int(rooms.len() as i64)),
                ("rooms", JsonValue::Array(rooms)),
            ]),
        )
    }

    fn handle_tandem_sync(&self, req: &HttpRequest) -> HttpResponse {
        let roots = if req.body.is_empty() {
            default_scan_roots()
        } else {
            let body = match parse_json_body(req) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            if let Err(e) = crate::mcp_validate::reject_unknown_params(
                &body,
                "POST /tandem/sync",
                &["roots", "project_root", "allow_home_root"],
            ) {
                return HttpResponse::error_json(400, "invalid_params", &e);
            }
            let (project_root, allow_home_root) = match parse_mcp_project_root(&body) {
                Ok(v) => v,
                Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
            };
            let list = match crate::mcp_validate::opt_string_list(&body, "roots") {
                Ok(v) => v,
                Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
            };
            let mut validated_roots: Vec<PathBuf> = Vec::with_capacity(list.len() + 1);
            for raw in list {
                let p = PathBuf::from(&raw);
                match resolve_project_root(Some(&p), allow_home_root) {
                    Ok(Some(clean)) => {
                        if !validated_roots.contains(&clean) {
                            validated_roots.push(clean);
                        }
                    }
                    Ok(None) => {}
                    Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
                }
            }
            if let Some(root) = project_root {
                if !validated_roots.contains(&root) {
                    validated_roots.push(root);
                }
            }
            if validated_roots.is_empty() {
                default_scan_roots()
            } else {
                validated_roots
            }
        };

        let Some(_permit) = self
            .embed_gate
            .try_acquire_timeout(self.embed_acquire_timeout)
        else {
            return HttpResponse::error_json(
                429,
                "too_many_requests",
                "embed gate saturated (2 permits in flight); retry later",
            );
        };

        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let LockedEngine { store, search, .. } = &mut *eng;
        match sync_tandem(store, self.embedder.as_ref(), &roots) {
            Ok(report) => {
                search.reindex(&store.snapshot);
                HttpResponse::json(200, &report.to_json())
            }
            Err(e) => HttpResponse::error_json(500, "tandem_sync_failed", &e),
        }
    }

    fn handle_dream(&self, req: &HttpRequest, auth: AuthLevel) -> HttpResponse {
        let body = if req.body.is_empty() {
            JsonValue::Object(Vec::new())
        } else {
            match parse_json_body(req) {
                Ok(v) => v,
                Err(resp) => return resp,
            }
        };

        if let Err(e) = crate::mcp_validate::reject_unknown_params(
            &body,
            "POST /dream",
            &["dry_run", "max_slices", "min_age_days", "resume_run_id"],
        ) {
            return HttpResponse::error_json(400, "invalid_params", &e);
        }
        let dry_run = match crate::mcp_validate::opt_bool(&body, "dry_run") {
            Ok(v) => v.unwrap_or(true),
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let max_slices = match crate::mcp_validate::opt_usize_range(&body, "max_slices", 1, 7) {
            Ok(v) => v.unwrap_or(7),
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };
        let min_age_days =
            match crate::mcp_validate::opt_usize_range(&body, "min_age_days", 0, 36_500) {
                Ok(Some(v)) => v as u64,
                Ok(None) => self.config.admin_policy.prune_min_age_days,
                Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
            };
        let resume_run_id = match crate::mcp_validate::opt_str(&body, "resume_run_id") {
            Ok(v) => v,
            Err(e) => return HttpResponse::error_json(400, "invalid_params", &e),
        };

        // Enforce admin policy on non-dry-run dream cycles unless explicitly authorized.
        let enforce_admin_policy = auth != AuthLevel::Admin;

        let mut eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let LockedEngine { store, search, .. } = &mut *eng;
        match run_dream_with_min_age(
            store,
            &self.config,
            dry_run,
            max_slices,
            resume_run_id,
            enforce_admin_policy,
            min_age_days,
        ) {
            Ok(run) => {
                if !dry_run {
                    search.reindex(&store.snapshot);
                }
                let payload = JsonValue::object(vec![
                    ("run_id", JsonValue::Str(run.run_id)),
                    ("dry_run", JsonValue::Bool(run.dry_run)),
                    ("min_age_days", JsonValue::Int(min_age_days as i64)),
                    (
                        "current_phase",
                        JsonValue::Int(i64::from(run.current_phase)),
                    ),
                    (
                        "slices_completed",
                        JsonValue::Int(i64::from(run.slices_completed)),
                    ),
                    ("started_at_ms", JsonValue::Int(run.started_at_ms)),
                    (
                        "completed_at_ms",
                        match run.completed_at_ms {
                            Some(v) => JsonValue::Int(v),
                            None => JsonValue::Null,
                        },
                    ),
                    (
                        "pruned_ids",
                        JsonValue::Array(run.pruned_ids.into_iter().map(JsonValue::Str).collect()),
                    ),
                    (
                        "notes",
                        JsonValue::Array(run.notes.into_iter().map(JsonValue::Str).collect()),
                    ),
                ]);
                HttpResponse::json(200, &payload)
            }
            Err(err) => memory_error_response(&err),
        }
    }

    fn handle_export(&self) -> HttpResponse {
        let eng = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let ndjson = eng.store.export_ndjson();
        HttpResponse {
            status: 200,
            reason: "OK",
            headers: vec![
                (
                    "Content-Type".to_string(),
                    "application/x-ndjson; charset=utf-8".to_string(),
                ),
                ("X-Content-Type-Options".to_string(), "nosniff".to_string()),
                ("Cache-Control".to_string(), "no-store".to_string()),
            ],
            body: ndjson.into_bytes(),
        }
    }
}

/// Bound `mnema-serve` HTTP daemon ready to run its accept loop.
pub struct MnemaDaemon {
    server: HttpServer,
    pub state: Arc<DaemonState>,
}

impl MnemaDaemon {
    pub fn bind(config: MnemaConfig) -> Result<Self, String> {
        let state = DaemonState::open(config)?;
        let bind_addr = state.config.server_bind.clone();
        Self::bind_with_state(state, &bind_addr)
    }

    pub fn bind_with_state(state: Arc<DaemonState>, bind_addr: &str) -> Result<Self, String> {
        let loopback = is_loopback_bind(bind_addr);
        let has_token = state
            .config
            .admin_token_sha256
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || state
                .config
                .readonly_token_sha256
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
        if !has_token {
            return Err("mnema-serve refuses to bind without an auth token configured".to_string());
        }
        let server_cfg = ServerConfig {
            bind_addr: bind_addr.to_string(),
            max_threads: 32,
            max_body_bytes: 2 * 1024 * 1024,
            host_guard: loopback,
            cors_origins: Vec::new(),
            auth: AuthConfig {
                admin_token_sha256: state.config.admin_token_sha256.clone(),
                readonly_token_sha256: state.config.readonly_token_sha256.clone(),
            },
        };
        let server = HttpServer::bind(server_cfg)
            .map_err(|e| format!("failed to bind mnema-serve on {bind_addr}: {e}"))?;
        Ok(Self { server, state })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.server.local_addr()
    }

    pub fn serve(self, shutdown: Arc<AtomicBool>) -> io::Result<()> {
        let state = Arc::clone(&self.state);
        let handler =
            Arc::new(move |req: &HttpRequest, auth: AuthLevel| state.handle_request(req, auth));
        self.server.serve(shutdown, handler)
    }
}

/// Entrypoint for the standalone `mnema-serve` binary and `mnema serve` CLI subcommand.
pub fn run_serve_binary(args: &[String]) -> i32 {
    let mut home_dir: Option<PathBuf> = None;
    let mut bind_override: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--home" => {
                if let Some(v) = args.get(i + 1) {
                    home_dir = Some(PathBuf::from(v));
                    i += 2;
                    continue;
                }
                eprintln!("error: --home requires a directory path");
                return 2;
            }
            "--bind" => {
                if let Some(v) = args.get(i + 1) {
                    bind_override = Some(v.clone());
                    i += 2;
                    continue;
                }
                eprintln!("error: --bind requires an address (e.g. 127.0.0.1:4190)");
                return 2;
            }
            "-V" | "--version" => {
                println!("mnema-serve {}", env!("CARGO_PKG_VERSION"));
                return 0;
            }
            "-h" | "--help" => {
                println!("Usage: mnema-serve [--home <dir>] [--bind <addr>] [--version]");
                return 0;
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                return 2;
            }
        }
    }

    let resolved_home = match resolve_default_home(home_dir.as_deref()) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("error: invalid mnema home: {e}");
            return 2;
        }
    };
    let mut cfg = match MnemaConfig::load_or_init_home(&resolved_home) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to load mnema config: {e}");
            return 1;
        }
    };
    if let Some(addr) = bind_override {
        cfg.server_bind = addr;
    }

    let daemon = match MnemaDaemon::bind(cfg) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let addr = match daemon.local_addr() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: failed to resolve bound address: {e}");
            return 1;
        }
    };
    println!("mnema-serve listening on http://{addr}");
    let shutdown = Arc::new(AtomicBool::new(false));
    if let Err(e) = daemon.serve(shutdown) {
        eprintln!("error: server exited with error: {e}");
        return 1;
    }
    0
}

pub(crate) fn user_home_dir() -> Option<PathBuf> {
    for key in ["HOME", "USERPROFILE"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    if let (Ok(drive), Ok(path)) = (std::env::var("HOMEDRIVE"), std::env::var("HOMEPATH")) {
        let combined = format!("{}{}", drive.trim(), path.trim());
        if !combined.is_empty() {
            return Some(PathBuf::from(combined));
        }
    }
    None
}

/// Expand a leading `~` or `~/` (or `~\` on Windows) using [`user_home_dir`].
pub fn expand_tilde_path(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if raw == "~" {
        if let Some(home) = user_home_dir() {
            return home;
        }
    } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Some(home) = user_home_dir() {
            return home.join(rest);
        }
    }
    path.to_path_buf()
}

pub(crate) fn resolve_default_home(override_home: Option<&Path>) -> Result<PathBuf, String> {
    let raw = if let Some(p) = override_home {
        expand_tilde_path(p)
    } else if let Ok(env_home) = std::env::var("MNEMA_HOME") {
        let trimmed = env_home.trim();
        if !trimmed.is_empty() {
            expand_tilde_path(Path::new(trimmed))
        } else if let Some(home) = user_home_dir() {
            home.join(".mnema")
        } else {
            PathBuf::from(".mnema")
        }
    } else if let Some(home) = user_home_dir() {
        home.join(".mnema")
    } else {
        PathBuf::from(".mnema")
    };
    validate_home_path(&raw)
}

/// HTTP response tuple `(status, headers, body)` returned by [`http_request`].
pub type RawHttpResponse = (u16, Vec<(String, String)>, Vec<u8>);

/// Minimal pure-`std` loopback HTTP/1.1 client used by CLI auto-proxy (`MNEMA_SERVER_URL`)
/// and daemon tests.
pub fn http_request(
    addr: &str,
    method: &str,
    path_and_query: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> Result<RawHttpResponse, String> {
    let clean_addr = addr
        .trim()
        .strip_prefix("http://")
        .unwrap_or_else(|| addr.trim())
        .trim_end_matches('/');
    let mut stream = TcpStream::connect(clean_addr)
        .map_err(|e| format!("failed to connect to {clean_addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let payload = body.unwrap_or(&[]);
    let mut req = format!("{method} {path_and_query} HTTP/1.1\r\n");
    let has_host = headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("host"));
    if !has_host {
        req.push_str(&format!("Host: {clean_addr}\r\n"));
    }
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !payload.is_empty() {
        req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    req.push_str("Connection: close\r\n\r\n");

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write headers failed: {e}"))?;
    if !payload.is_empty() {
        stream
            .write_all(payload)
            .map_err(|e| format!("write body failed: {e}"))?;
    }
    stream.flush().map_err(|e| format!("flush failed: {e}"))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read response failed: {e}"))?;

    let split_pos = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing header terminator)".to_string())?;
    let head_str = String::from_utf8_lossy(&raw[..split_pos]);
    let resp_body = raw[split_pos + 4..].to_vec();

    let mut lines = head_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "empty HTTP response status line".to_string())?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("invalid HTTP status line: {status_line}"))?;

    let mut resp_headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            resp_headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    Ok((status, resp_headers, resp_body))
}

fn parse_json_body(req: &HttpRequest) -> Result<JsonValue, HttpResponse> {
    let text = std::str::from_utf8(&req.body)
        .map_err(|_| HttpResponse::error_json(400, "invalid_utf8", "body must be valid UTF-8"))?;
    JsonValue::parse(text)
        .map_err(|e| HttpResponse::error_json(400, "invalid_json", &format!("invalid JSON: {e}")))
}

fn memory_error_response(err: &MemoryError) -> HttpResponse {
    let code = match err {
        MemoryError::RejectedValue(_) => "rejected_value",
        MemoryError::PolicyDenied(_) => "policy_denied",
        MemoryError::NotFound(_) => "not_found",
        MemoryError::InvalidInput(_) => "invalid_input",
        MemoryError::Storage(_) => "storage_error",
    };
    HttpResponse::error_json(err.http_status(), code, &err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_tilde_expands_home_and_never_leaves_literal_tilde() {
        let Some(home) = user_home_dir() else {
            return;
        };
        assert_eq!(expand_tilde_path(Path::new("~")), home);
        assert_eq!(
            expand_tilde_path(Path::new("~/.mnema")),
            home.join(".mnema")
        );
        assert_eq!(
            expand_tilde_path(Path::new("~\\.mnema")),
            home.join(".mnema")
        );
        assert_eq!(
            expand_tilde_path(Path::new("/abs/path")),
            PathBuf::from("/abs/path")
        );
    }
}
