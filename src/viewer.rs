//! Read-only localhost web viewer (`mnema view`).
//!
//! Security & isolation invariants:
//! - Strictly read-only: opens `MNEMA_HOME` via `MnemaStore::open_readonly` (zero writes,
//!   zero `store.lock`, zero embedder loading).
//! - 64-hex cryptographic launch token exchanged at `/auth?token=...` for an
//!   `HttpOnly; SameSite=Strict; Path=/` session cookie verified in constant time.
//! - Loopback `HostGuard` enabled and CORS disabled by default.
//! - Fresh per-request CSP nonce (`script-src 'nonce-<nonce>'`) on every HTML response.
//! - Strictly DOM `createElement` / `textContent` rendering — zero unsafe HTML injection sinks.

use std::collections::BTreeMap;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use crate::store::MnemaStore;
use crate::types::StoreSnapshot;
use crate::velum::crypto::{ct_eq, random_hex};
use crate::velum::http::{
    generate_csp_nonce, AuthConfig, HttpRequest, HttpResponse, HttpServer, ServerConfig,
};
use crate::velum::json::JsonValue;

const SESSION_COOKIE_NAME: &str = "mnema_view_session";

/// Read-only localhost web viewer server backed by `velum::http::HttpServer`.
pub struct ViewerServer {
    server: HttpServer,
    home_dir: PathBuf,
    launch_token: String,
}

impl ViewerServer {
    /// Verifies the store can be opened strictly read-only and binds the HTTP listener.
    /// Uses `MNEMA_VIEW_TOKEN` when set, otherwise generates a 32-byte OS-CSPRNG token
    /// (refusing on platforms without a pure-std OS CSPRNG rather than using weak RNG).
    pub fn bind(home_dir: PathBuf, bind_addr: &str) -> Result<Self, String> {
        let env_token = std::env::var("MNEMA_VIEW_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self::bind_with_token(home_dir, bind_addr, env_token)
    }

    /// Binds the read-only localhost viewer with an explicit launch token (or OS CSPRNG when `None`).
    pub fn bind_with_token(
        home_dir: PathBuf,
        bind_addr: &str,
        explicit_token: Option<String>,
    ) -> Result<Self, String> {
        if !crate::serve_auth::is_loopback_bind(bind_addr) {
            return Err(format!(
                "mnema view is localhost-only and refuses non-loopback bind '{bind_addr}'"
            ));
        }
        // Validate strictly read-only access without creating lockfile or writing any bytes.
        let _probe = MnemaStore::open_readonly(&home_dir)?;

        let launch_token = match explicit_token {
            Some(tok) => {
                let trimmed = tok.trim();
                let valid_chars = trimmed.bytes().all(|b| {
                    b.is_ascii_graphic() && !matches!(b, b';' | b',' | b'"' | b'\\')
                });
                if trimmed.len() < 16 || !valid_chars {
                    return Err(
                        "mnema view launch token must be at least 16 printable ASCII characters without whitespace, ';', ',', '\"', or '\\'; set MNEMA_VIEW_TOKEN and retry"
                            .to_string(),
                    );
                }
                trimmed.to_string()
            }
            None => random_hex(32).map_err(|_| {
                "mnema view requires a launch token on this platform; set MNEMA_VIEW_TOKEN (at least 16 characters) and retry"
                    .to_string()
            })?,
        };

        let cfg = ServerConfig {
            bind_addr: bind_addr.to_string(),
            max_threads: 16,
            max_body_bytes: 64 * 1024,
            host_guard: true,
            cors_origins: Vec::new(),
            auth: AuthConfig::default(),
        };
        let server = HttpServer::bind(cfg)
            .map_err(|e| format!("failed to bind viewer on {bind_addr}: {e}"))?;

        Ok(Self {
            server,
            home_dir,
            launch_token,
        })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.server.local_addr()
    }

    pub fn launch_token(&self) -> &str {
        &self.launch_token
    }

    pub fn launch_url(&self) -> io::Result<String> {
        let addr = self.local_addr()?;
        Ok(format!("http://{addr}/auth?token={}", self.launch_token))
    }

    pub fn serve(self, shutdown: Arc<AtomicBool>) -> io::Result<()> {
        let home_dir = Arc::new(self.home_dir);
        let token = Arc::new(self.launch_token);
        let handler = Arc::new(move |req: &HttpRequest, _auth| {
            handle_viewer_request(home_dir.as_path(), token.as_str(), req)
        });
        self.server.serve(shutdown, handler)
    }
}

/// Pure request router for the read-only viewer (also directly testable without TCP).
pub fn handle_viewer_request(
    home_dir: &Path,
    launch_token: &str,
    req: &HttpRequest,
) -> HttpResponse {
    if req.method != "GET" && req.method != "HEAD" {
        return HttpResponse::error_json(
            405,
            "method_not_allowed",
            "mnema view is strictly read-only; only GET and HEAD are allowed",
        );
    }

    if req.path == "/auth" {
        return handle_auth_exchange(launch_token, &req.query);
    }

    if !has_valid_session_cookie(req, launch_token) {
        return HttpResponse::error_json(
            401,
            "unauthorized",
            "missing or invalid viewer session cookie; open the /auth?token=... launch URL",
        );
    }

    match req.path.as_str() {
        "/" | "/index.html" => {
            let nonce = generate_csp_nonce();
            let html = render_viewer_html(&nonce);
            let mut resp = HttpResponse::html_with_nonce(200, &html, &nonce);
            resp.headers
                .push(("Cache-Control".to_string(), "no-store".to_string()));
            resp
        }
        "/api/memories" => with_readonly_snapshot(home_dir, |snap| {
            let params = parse_query_params(&req.query);
            HttpResponse::json(200, &build_memories_json(snap, &params))
        }),
        "/api/rooms" => with_readonly_snapshot(home_dir, |snap| {
            HttpResponse::json(200, &build_rooms_json(snap))
        }),
        "/api/docs" => with_readonly_snapshot(home_dir, |snap| {
            HttpResponse::json(200, &build_docs_and_skills_json(snap))
        }),
        "/api/skills" => with_readonly_snapshot(home_dir, |snap| {
            HttpResponse::json(200, &build_skills_json(snap))
        }),
        "/api/sessions" => with_readonly_snapshot(home_dir, |snap| {
            HttpResponse::json(200, &build_sessions_and_tandem_json(snap))
        }),
        "/api/tandem" => with_readonly_snapshot(home_dir, |snap| {
            HttpResponse::json(200, &build_tandem_json(snap))
        }),
        "/api/health" => with_readonly_snapshot(home_dir, |snap| {
            HttpResponse::json(200, &build_health_json(home_dir, snap))
        }),
        _ => HttpResponse::error_json(404, "not_found", "viewer route not found"),
    }
}

fn with_readonly_snapshot<F>(home_dir: &Path, f: F) -> HttpResponse
where
    F: FnOnce(&StoreSnapshot) -> HttpResponse,
{
    match MnemaStore::open_readonly(home_dir) {
        Ok(store) => f(&store.snapshot),
        Err(e) => HttpResponse::error_json(500, "readonly_open_failed", &e),
    }
}

fn handle_auth_exchange(launch_token: &str, query: &str) -> HttpResponse {
    let params = parse_query_params(query);
    let provided = match params.get("token") {
        Some(t) if !t.is_empty() => t.as_str(),
        _ => {
            return HttpResponse::error_json(401, "missing_token", "missing launch token");
        }
    };

    if !ct_eq(provided.as_bytes(), launch_token.as_bytes()) {
        return HttpResponse::error_json(401, "invalid_token", "invalid launch token");
    }

    let cookie = format!("{SESSION_COOKIE_NAME}={launch_token}; HttpOnly; SameSite=Strict; Path=/");
    HttpResponse {
        status: 302,
        reason: "Found",
        headers: vec![
            ("Location".to_string(), "/".to_string()),
            ("Set-Cookie".to_string(), cookie),
            ("Cache-Control".to_string(), "no-store".to_string()),
            ("X-Content-Type-Options".to_string(), "nosniff".to_string()),
        ],
        body: Vec::new(),
    }
}

fn has_valid_session_cookie(req: &HttpRequest, launch_token: &str) -> bool {
    for (k, v) in &req.headers {
        if !k.eq_ignore_ascii_case("cookie") {
            continue;
        }
        for pair in v.split(';') {
            if let Some((name, val)) = pair.trim().split_once('=') {
                if name.trim() == SESSION_COOKIE_NAME
                    && ct_eq(val.trim().as_bytes(), launch_token.as_bytes())
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) fn parse_query_params(query: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        map.insert(percent_decode(raw_k), percent_decode(raw_v));
    }
    map
}

pub(crate) fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn build_memories_json(snap: &StoreSnapshot, params: &BTreeMap<String, String>) -> JsonValue {
    let filter_q = params
        .get("q")
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let filter_room = params
        .get("room")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let include_deprecated = params
        .get("include_deprecated")
        .map(|v| v == "true" || v == "1")
        .unwrap_or(true);
    let limit = params
        .get("limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(200)
        .clamp(1, 2000);

    let mut records: Vec<_> = snap
        .memories
        .values()
        .filter(|m| include_deprecated || !m.deprecated)
        .filter(|m| match &filter_room {
            Some(r) => m.room.as_deref() == Some(r.as_str()),
            None => true,
        })
        .filter(|m| match &filter_q {
            Some(q) => {
                m.content.to_ascii_lowercase().contains(q)
                    || m.id.to_ascii_lowercase().contains(q)
                    || m.tags.iter().any(|t| t.to_ascii_lowercase().contains(q))
                    || m.room
                        .as_deref()
                        .map(|r| r.to_ascii_lowercase().contains(q))
                        .unwrap_or(false)
            }
            None => true,
        })
        .collect();

    records.sort_by_key(|b| std::cmp::Reverse(b.created_at_ms));
    let total_matched = records.len();
    let items: Vec<JsonValue> = records
        .into_iter()
        .take(limit)
        .map(|m| m.to_json())
        .collect();

    JsonValue::object(vec![
        ("total", JsonValue::Int(snap.memories.len() as i64)),
        ("matched", JsonValue::Int(total_matched as i64)),
        ("memories", JsonValue::Array(items)),
    ])
}

fn build_rooms_json(snap: &StoreSnapshot) -> JsonValue {
    let mut live_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dep_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for m in snap.memories.values() {
        if let Some(ref room) = m.room {
            if m.deprecated {
                *dep_counts.entry(room.as_str()).or_insert(0) += 1;
            } else {
                *live_counts.entry(room.as_str()).or_insert(0) += 1;
            }
        }
    }

    let rooms: Vec<JsonValue> = snap
        .rooms
        .values()
        .map(|r| {
            let live = live_counts.get(r.name.as_str()).copied().unwrap_or(0);
            let deprecated = dep_counts.get(r.name.as_str()).copied().unwrap_or(0);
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
                (
                    "summary_doc_id",
                    match &r.summary_doc_id {
                        Some(s) => JsonValue::Str(s.clone()),
                        None => JsonValue::Null,
                    },
                ),
                ("created_at_ms", JsonValue::Int(r.created_at_ms)),
                ("live_memories", JsonValue::Int(live as i64)),
                ("deprecated_memories", JsonValue::Int(deprecated as i64)),
            ])
        })
        .collect();

    let aliases: Vec<(String, JsonValue)> = snap
        .room_aliases
        .iter()
        .map(|(k, v)| (k.clone(), JsonValue::Str(v.clone())))
        .collect();

    JsonValue::object(vec![
        ("count", JsonValue::Int(rooms.len() as i64)),
        ("rooms", JsonValue::Array(rooms)),
        ("aliases", JsonValue::Object(aliases)),
    ])
}

fn build_docs_and_skills_json(snap: &StoreSnapshot) -> JsonValue {
    let docs: Vec<JsonValue> = snap
        .documents
        .values()
        .map(|d| {
            JsonValue::object(vec![
                ("id", JsonValue::Str(d.id.clone())),
                ("slug", JsonValue::Str(d.slug.clone())),
                ("path", JsonValue::Str(d.path.clone())),
                ("title", JsonValue::Str(d.title.clone())),
                ("content_type", JsonValue::Str(d.content_type.clone())),
                (
                    "room",
                    match &d.room {
                        Some(r) => JsonValue::Str(r.clone()),
                        None => JsonValue::Null,
                    },
                ),
                (
                    "tags",
                    JsonValue::Array(d.tags.iter().cloned().map(JsonValue::Str).collect()),
                ),
                ("depth", JsonValue::Int(d.depth as i64)),
                ("chunk_count", JsonValue::Int(d.chunks.len() as i64)),
                ("updated_at_ms", JsonValue::Int(d.updated_at_ms)),
                ("content", JsonValue::Str(d.content.clone())),
            ])
        })
        .collect();

    JsonValue::object(vec![
        ("doc_count", JsonValue::Int(docs.len() as i64)),
        ("documents", JsonValue::Array(docs)),
        ("skills", build_skills_json(snap)),
    ])
}

fn build_skills_json(snap: &StoreSnapshot) -> JsonValue {
    let skills: Vec<JsonValue> = snap
        .skills
        .values()
        .map(|s| {
            let versions: Vec<JsonValue> = s
                .versions
                .iter()
                .map(|v| {
                    JsonValue::object(vec![
                        ("version", JsonValue::Int(i64::from(v.version))),
                        ("status", JsonValue::Str(v.status.clone())),
                        ("is_current", JsonValue::Bool(v.is_current)),
                        ("author", JsonValue::Str(v.author.clone())),
                        ("created_at_ms", JsonValue::Int(v.created_at_ms)),
                        ("package_hash", JsonValue::Str(v.package_hash.clone())),
                        (
                            "lint_warnings",
                            JsonValue::Array(
                                v.lint_warnings
                                    .iter()
                                    .cloned()
                                    .map(JsonValue::Str)
                                    .collect(),
                            ),
                        ),
                    ])
                })
                .collect();
            JsonValue::object(vec![
                ("id", JsonValue::Str(s.id.clone())),
                ("name", JsonValue::Str(s.name.clone())),
                ("description", JsonValue::Str(s.description.clone())),
                ("package_hash", JsonValue::Str(s.package_hash.clone())),
                ("usage_count", JsonValue::Int(s.usage_count as i64)),
                ("versions", JsonValue::Array(versions)),
            ])
        })
        .collect();

    let ledger: Vec<JsonValue> = snap
        .skill_ledger
        .iter()
        .rev()
        .take(100)
        .map(|e| {
            JsonValue::object(vec![
                ("seq", JsonValue::Int(e.seq as i64)),
                ("ts_ms", JsonValue::Int(e.ts_ms)),
                ("skill_id", JsonValue::Str(e.skill_id.clone())),
                ("version", JsonValue::Int(i64::from(e.version))),
                ("action", JsonValue::Str(e.action.clone())),
                ("actor", JsonValue::Str(e.actor.clone())),
                ("package_hash", JsonValue::Str(e.package_hash.clone())),
            ])
        })
        .collect();

    JsonValue::object(vec![
        ("count", JsonValue::Int(skills.len() as i64)),
        ("items", JsonValue::Array(skills)),
        ("ledger", JsonValue::Array(ledger)),
    ])
}

fn build_tandem_json(snap: &StoreSnapshot) -> JsonValue {
    let mut by_source: BTreeMap<&str, usize> = BTreeMap::new();
    let refs: Vec<JsonValue> = snap
        .federated_refs
        .values()
        .map(|f| {
            *by_source.entry(f.source_store.as_str()).or_insert(0) += 1;
            JsonValue::object(vec![
                ("id", JsonValue::Str(f.id.clone())),
                ("source_store", JsonValue::Str(f.source_store.clone())),
                ("project", JsonValue::Str(f.project.clone())),
                ("canonical_ref", JsonValue::Str(f.canonical_ref.clone())),
                (
                    "authoritative_tool",
                    JsonValue::Str(f.authoritative_tool.clone()),
                ),
                ("title", JsonValue::Str(f.title.clone())),
                (
                    "tags",
                    JsonValue::Array(f.tags.iter().cloned().map(JsonValue::Str).collect()),
                ),
                ("sha256", JsonValue::Str(f.sha256.clone())),
                ("size", JsonValue::Int(f.size as i64)),
            ])
        })
        .collect();

    let source_counts: Vec<(String, JsonValue)> = by_source
        .into_iter()
        .map(|(k, v)| (k.to_string(), JsonValue::Int(v as i64)))
        .collect();

    JsonValue::object(vec![
        ("count", JsonValue::Int(refs.len() as i64)),
        ("by_source", JsonValue::Object(source_counts)),
        ("federated_refs", JsonValue::Array(refs)),
    ])
}

fn build_sessions_and_tandem_json(snap: &StoreSnapshot) -> JsonValue {
    let observations: Vec<JsonValue> = snap
        .observations
        .values()
        .take(200)
        .map(|o| {
            JsonValue::object(vec![
                ("id", JsonValue::Str(o.id.clone())),
                ("session_id", JsonValue::Str(o.session_id.clone())),
                ("role", JsonValue::Str(o.role.clone())),
                ("content", JsonValue::Str(o.content.clone())),
                ("created_at_ms", JsonValue::Int(o.created_at_ms)),
                ("processed", JsonValue::Bool(o.processed)),
                (
                    "batch_id",
                    match &o.batch_id {
                        Some(b) => JsonValue::Str(b.clone()),
                        None => JsonValue::Null,
                    },
                ),
            ])
        })
        .collect();

    let runs: Vec<JsonValue> = snap
        .maintenance_runs
        .iter()
        .rev()
        .take(50)
        .map(|r| {
            JsonValue::object(vec![
                ("run_id", JsonValue::Str(r.run_id.clone())),
                ("started_at_ms", JsonValue::Int(r.started_at_ms)),
                (
                    "completed_at_ms",
                    match r.completed_at_ms {
                        Some(v) => JsonValue::Int(v),
                        None => JsonValue::Null,
                    },
                ),
                ("dry_run", JsonValue::Bool(r.dry_run)),
                ("current_phase", JsonValue::Int(i64::from(r.current_phase))),
                (
                    "slices_completed",
                    JsonValue::Int(i64::from(r.slices_completed)),
                ),
                (
                    "notes",
                    JsonValue::Array(r.notes.iter().cloned().map(JsonValue::Str).collect()),
                ),
            ])
        })
        .collect();

    let timeline: Vec<JsonValue> = snap
        .timeline
        .iter()
        .rev()
        .take(200)
        .map(|t| {
            JsonValue::object(vec![
                ("seq", JsonValue::Int(t.seq as i64)),
                ("ts_ms", JsonValue::Int(t.ts_ms)),
                ("kind", JsonValue::Str(t.kind.clone())),
                ("target_id", JsonValue::Str(t.target_id.clone())),
                ("actor", JsonValue::Str(t.actor.clone())),
                ("detail", JsonValue::Str(t.detail.clone())),
            ])
        })
        .collect();

    JsonValue::object(vec![
        ("observations", JsonValue::Array(observations)),
        ("maintenance_runs", JsonValue::Array(runs)),
        ("timeline", JsonValue::Array(timeline)),
        ("tandem", build_tandem_json(snap)),
    ])
}

fn build_health_json(home_dir: &Path, snap: &StoreSnapshot) -> JsonValue {
    let live_memories = snap.memories.values().filter(|m| !m.deprecated).count();
    let deprecated_memories = snap.memories.len().saturating_sub(live_memories);

    JsonValue::object(vec![
        ("status", JsonValue::Str("ok".to_string())),
        ("readonly", JsonValue::Bool(true)),
        ("embedder_loaded", JsonValue::Bool(false)),
        (
            "schema_version",
            JsonValue::Int(i64::from(snap.schema_version)),
        ),
        ("store_id", JsonValue::Str(snap.store_id.clone())),
        ("home_dir", JsonValue::Str(home_dir.display().to_string())),
        (
            "last_backup_at_ms",
            match snap.last_backup_at_ms {
                Some(v) => JsonValue::Int(v),
                None => JsonValue::Null,
            },
        ),
        (
            "wal_exists",
            JsonValue::Bool(home_dir.join("state.wal").exists()),
        ),
        (
            "snap_exists",
            JsonValue::Bool(home_dir.join("state.snap").exists()),
        ),
        (
            "lockfile_present",
            JsonValue::Bool(home_dir.join("store.lock").exists()),
        ),
        (
            "counts",
            JsonValue::object(vec![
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
            ]),
        ),
    ])
}

/// Renders the read-only viewer SPA HTML using strictly nonce-gated inline blocks
/// and safe DOM `createElement` / `textContent` construction (zero unsafe HTML sinks).
pub fn render_viewer_html(nonce: &str) -> String {
    let safe_nonce: String = nonce
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();

    let mut html = String::with_capacity(8192);
    html.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    html.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    html.push_str("<title>Mnema Read-Only Viewer</title>\n");
    html.push_str("<style nonce=\"");
    html.push_str(&safe_nonce);
    html.push_str("\">\n");
    html.push_str(
        r#"body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;line-height:1.5}
header{background:#1e293b;border-bottom:1px solid #334155;padding:12px 20px;display:flex;align-items:center;justify-content:space-between}
h1{margin:0;font-size:1.1rem;font-weight:600;color:#f8fafc}
.badge{background:#065f46;color:#a7f3d0;padding:2px 8px;border-radius:999px;font-size:0.75rem}
nav{display:flex;gap:8px;padding:12px 20px;background:#111827;border-bottom:1px solid #1f2937;flex-wrap:wrap}
button.tab{background:#1e293b;color:#cbd5e1;border:1px solid #334155;padding:6px 14px;border-radius:6px;cursor:pointer;font-size:0.875rem}
button.tab.active{background:#2563eb;border-color:#3b82f6;color:#ffffff}
main{padding:20px;max-width:1200px;margin:0 auto}
.toolbar{display:flex;gap:10px;margin-bottom:16px;flex-wrap:wrap}
input.search{background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:6px 10px;min-width:260px}
.card{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:12px 14px;margin-bottom:10px}
.card.deprecated{opacity:0.65;border-style:dashed}
.meta{font-size:0.78rem;color:#94a3b8;margin-bottom:6px;display:flex;gap:10px;flex-wrap:wrap}
.content{white-space:pre-wrap;word-break:break-word;font-size:0.9rem;color:#f1f5f9}
.pill{background:#334155;color:#e2e8f0;padding:1px 6px;border-radius:4px;font-size:0.72rem}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px;margin-bottom:16px}
.stat{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:12px}
.stat-label{font-size:0.75rem;color:#94a3b8;text-transform:uppercase}
.stat-value{font-size:1.35rem;font-weight:700;color:#f8fafc;margin-top:4px}
h2{font-size:1rem;color:#93c5fd;margin:18px 0 10px}
.empty{color:#94a3b8;font-style:italic}
"#,
    );
    html.push_str("</style>\n</head>\n<body>\n");
    html.push_str(
        "<header><h1>Mnema Store Inspector</h1><span class=\"badge\">READ-ONLY</span></header>\n",
    );
    html.push_str("<nav id=\"tabs\"></nav>\n<main id=\"view\"></main>\n");
    html.push_str("<script nonce=\"");
    html.push_str(&safe_nonce);
    html.push_str("\">\n");
    html.push_str(
        r##"(function(){
"use strict";
const TABS = [
  { id: "memories", label: "Memories" },
  { id: "rooms", label: "Rooms" },
  { id: "docs", label: "Docs & Skills" },
  { id: "sessions", label: "Sessions & Tandem Sources" },
  { id: "health", label: "Health" }
];
let currentTab = "memories";
let memoryQuery = "";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) { node.className = className; }
  if (text !== undefined && text !== null) { node.textContent = String(text); }
  return node;
}

function clearNode(node) {
  while (node.firstChild) { node.removeChild(node.firstChild); }
}

async function fetchJson(url) {
  const res = await fetch(url, { credentials: "same-origin" });
  if (!res.ok) {
    throw new Error("HTTP " + res.status);
  }
  return res.json();
}

function renderTabs() {
  const nav = document.getElementById("tabs");
  clearNode(nav);
  for (const t of TABS) {
    const btn = el("button", t.id === currentTab ? "tab active" : "tab", t.label);
    btn.type = "button";
    btn.addEventListener("click", function() {
      currentTab = t.id;
      renderTabs();
      loadCurrentTab();
    });
    nav.appendChild(btn);
  }
}

async function renderMemories(root) {
  const bar = el("div", "toolbar", null);
  const input = el("input", "search", null);
  input.type = "search";
  input.placeholder = "Filter memories by text, tag, room, or id...";
  input.value = memoryQuery;
  const btn = el("button", "tab", "Filter");
  btn.type = "button";
  btn.addEventListener("click", function() {
    memoryQuery = input.value;
    loadCurrentTab();
  });
  input.addEventListener("keydown", function(ev) {
    if (ev.key === "Enter") {
      memoryQuery = input.value;
      loadCurrentTab();
    }
  });
  bar.appendChild(input);
  bar.appendChild(btn);
  root.appendChild(bar);

  const q = memoryQuery ? "?q=" + encodeURIComponent(memoryQuery) : "";
  const data = await fetchJson("/api/memories" + q);
  root.appendChild(el("div", "meta", "Showing " + data.memories.length + " of " + data.matched + " matched (" + data.total + " total)"));
  if (!data.memories.length) {
    root.appendChild(el("p", "empty", "No memories found."));
    return;
  }
  for (const m of data.memories) {
    const card = el("div", m.deprecated ? "card deprecated" : "card", null);
    const meta = el("div", "meta", null);
    meta.appendChild(el("span", "pill", m.memory_type));
    meta.appendChild(el("span", "pill", m.trust_tier));
    if (m.room) { meta.appendChild(el("span", "pill", "room:" + m.room)); }
    if (m.deprecated) { meta.appendChild(el("span", "pill", "deprecated")); }
    meta.appendChild(el("span", null, m.id));
    card.appendChild(meta);
    card.appendChild(el("div", "content", m.content));
    if (Array.isArray(m.tags) && m.tags.length) {
      const tagRow = el("div", "meta", null);
      for (const tg of m.tags) { tagRow.appendChild(el("span", "pill", "#" + tg)); }
      card.appendChild(tagRow);
    }
    root.appendChild(card);
  }
}

async function renderRooms(root) {
  const data = await fetchJson("/api/rooms");
  root.appendChild(el("h2", null, "Rooms (" + data.count + ")"));
  if (!data.rooms.length) {
    root.appendChild(el("p", "empty", "No rooms created."));
  }
  for (const r of data.rooms) {
    const card = el("div", "card", null);
    const meta = el("div", "meta", null);
    meta.appendChild(el("span", "pill", r.name));
    meta.appendChild(el("span", null, "live: " + r.live_memories + ", deprecated: " + r.deprecated_memories));
    card.appendChild(meta);
    card.appendChild(el("div", "content", r.description || "(no description)"));
    root.appendChild(card);
  }
}

async function renderDocsAndSkills(root) {
  const data = await fetchJson("/api/docs");
  root.appendChild(el("h2", null, "Documents (" + data.doc_count + ")"));
  if (!data.documents.length) {
    root.appendChild(el("p", "empty", "No documents stored."));
  }
  for (const d of data.documents) {
    const card = el("div", "card", null);
    const meta = el("div", "meta", null);
    meta.appendChild(el("span", "pill", d.slug));
    meta.appendChild(el("span", "pill", d.path));
    meta.appendChild(el("span", null, "chunks: " + d.chunk_count));
    card.appendChild(meta);
    card.appendChild(el("div", "content", d.title + "\n" + d.content));
    root.appendChild(card);
  }
  const skills = data.skills || { count: 0, items: [] };
  root.appendChild(el("h2", null, "Skills (" + skills.count + ")"));
  if (!skills.items.length) {
    root.appendChild(el("p", "empty", "No skills registered."));
  }
  for (const s of skills.items) {
    const card = el("div", "card", null);
    const meta = el("div", "meta", null);
    meta.appendChild(el("span", "pill", s.name));
    meta.appendChild(el("span", null, "versions: " + s.versions.length + ", uses: " + s.usage_count));
    card.appendChild(meta);
    card.appendChild(el("div", "content", s.description));
    root.appendChild(card);
  }
}

async function renderSessionsAndTandem(root) {
  const data = await fetchJson("/api/sessions");
  const tandem = data.tandem || { count: 0, federated_refs: [] };
  root.appendChild(el("h2", null, "Tandem Sources (" + tandem.count + ")"));
  if (!tandem.federated_refs.length) {
    root.appendChild(el("p", "empty", "No tandem federated refs indexed."));
  }
  for (const f of tandem.federated_refs) {
    const card = el("div", "card", null);
    const meta = el("div", "meta", null);
    meta.appendChild(el("span", "pill", f.source_store));
    meta.appendChild(el("span", "pill", f.project));
    meta.appendChild(el("span", null, f.canonical_ref));
    card.appendChild(meta);
    card.appendChild(el("div", "content", f.title + " (" + f.authoritative_tool + ")"));
    root.appendChild(card);
  }

  root.appendChild(el("h2", null, "Capture Observations (" + data.observations.length + ")"));
  for (const o of data.observations) {
    const card = el("div", "card", null);
    card.appendChild(el("div", "meta", o.session_id + " | " + o.role + " | processed=" + o.processed));
    card.appendChild(el("div", "content", o.content));
    root.appendChild(card);
  }

  root.appendChild(el("h2", null, "Timeline Events (" + data.timeline.length + ")"));
  for (const t of data.timeline) {
    const card = el("div", "card", null);
    card.appendChild(el("div", "meta", "#" + t.seq + " | " + t.kind + " | " + t.actor + " | " + t.target_id));
    card.appendChild(el("div", "content", t.detail));
    root.appendChild(card);
  }
}

async function renderHealth(root) {
  const data = await fetchJson("/api/health");
  const grid = el("div", "grid", null);
  const pairs = [
    ["Status", data.status],
    ["Read-Only", String(data.readonly)],
    ["Embedder Loaded", String(data.embedder_loaded)],
    ["Schema Version", String(data.schema_version)],
    ["Live Memories", String(data.counts.live_memories)],
    ["Deprecated", String(data.counts.deprecated_memories)],
    ["Rooms", String(data.counts.rooms)],
    ["Tombstones", String(data.counts.tombstones)],
    ["Documents", String(data.counts.documents)],
    ["Skills", String(data.counts.skills)],
    ["Tandem Refs", String(data.counts.federated_refs)],
    ["Memory Edges", String(data.counts.memory_edges)]
  ];
  for (const pair of pairs) {
    const box = el("div", "stat", null);
    box.appendChild(el("div", "stat-label", pair[0]));
    box.appendChild(el("div", "stat-value", pair[1]));
    grid.appendChild(box);
  }
  root.appendChild(grid);
  const info = el("div", "card", null);
  info.appendChild(el("div", "content", "Store ID: " + data.store_id + "\nHome: " + data.home_dir + "\nWAL: " + data.wal_exists + " | Snap: " + data.snap_exists + " | Lockfile: " + data.lockfile_present));
  root.appendChild(info);
}

async function loadCurrentTab() {
  const root = document.getElementById("view");
  clearNode(root);
  root.appendChild(el("p", "empty", "Loading..."));
  try {
    clearNode(root);
    if (currentTab === "memories") { await renderMemories(root); }
    else if (currentTab === "rooms") { await renderRooms(root); }
    else if (currentTab === "docs") { await renderDocsAndSkills(root); }
    else if (currentTab === "sessions") { await renderSessionsAndTandem(root); }
    else { await renderHealth(root); }
  } catch (err) {
    clearNode(root);
    root.appendChild(el("div", "card", "Error loading view: " + err.message));
  }
}

renderTabs();
loadCurrentTab();
})();
"##,
    );
    html.push_str("</script>\n</body>\n</html>\n");
    html
}
