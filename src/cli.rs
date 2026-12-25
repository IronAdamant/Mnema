//! Pure-std CLI (`mnema`) covering all 27 subcommands, diagnostics (`doctor`, `ready --json`),
//! full NDJSON export/import/backup, MCP client config generation (`connect`), and optional
//! warm-daemon auto-proxy verification (`MNEMA_SERVER_URL` + `GET /store` identity hash check).

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use crate::capture::{enqueue_observation, process_capture_batch, withdraw_batch_with_privacy};
use crate::cli_help::{has_help_flag, subcommand_usage, usage_text};
use crate::config::MnemaConfig;
use crate::docs::{
    doc_delete, doc_duplicates, doc_get, doc_list, doc_search, doc_similar, doc_upsert,
    export_obsidian_markdown, DocUpsertRequest,
};
use crate::dream::run_dream_with_min_age;
use crate::embedder::{build_embedder, build_embedder_readonly};
use crate::graph::{
    link_atlas_with_privacy, link_doc_with_privacy, link_memories_with_privacy, related_walk,
};
use crate::mcp::{compute_store_health, doc_to_json, run_mcp_binary, skill_to_json};
use crate::mcp_format::{
    format_compact_recall_json_with_verbose, DEFAULT_COMPACT_MAX_BYTES, MAX_HIT_CONTENT_CHARS,
};
use crate::memory::{
    conflict_candidates, forget_bulk, forget_memory_with_privacy, list_contradictions,
    redact_field, redact_tags, remember, supersede_memory_with_privacy, undo_contradiction,
    RememberRequest, SessionState,
};
use crate::project_root::resolve_project_root;
use crate::recall_sync::{mnema_store_exists_on_disk, run_recall_sync_readonly, RecallSyncRequest};
use crate::rooms::{
    consolidate_room, create_room, link_memory_to_room, list_tags, manage_room, room_memories,
    room_segments, room_summary, RoomAction,
};
use crate::search::SearchEngine;
use crate::server::{http_request, resolve_default_home, run_serve_binary};
use crate::skills::{
    skill_approve, skill_list, skill_propose, skill_revert, skill_search, skill_show, skill_similar,
};
use crate::store::MnemaStore;
use crate::tandem::{default_scan_roots, sync_tandem};
use crate::types::{
    now_ms, AuthorType, EdgeType, LinkInput, MemoryType, RecallQuery, RecallStrategy, SourceType,
    TrustTier, SCHEMA_VERSION,
};
use crate::vec_index::check_keys_file_integrity;
use crate::velum::health::{HealthState, ReadyEnvelope};
use crate::velum::json::JsonValue;
use crate::velum::os_tools::{probe_binary, ToolLedgerEntry, ToolLedgerState};
use crate::viewer::ViewerServer;

/// Execute the `mnema` CLI, printing stdout/stderr and returning the process exit code.
pub fn run_cli(args: &[String]) -> i32 {
    let (code, stdout, stderr) = run_cli_captured(args);
    if !stdout.is_empty() {
        print!("{stdout}");
    }
    if !stderr.is_empty() {
        eprint!("{stderr}");
    }
    code
}

/// Execute the `mnema` CLI capturing stdout and stderr for deterministic in-process testing.
pub fn run_cli_captured(args: &[String]) -> (i32, String, String) {
    let mut home_override: Option<PathBuf> = None;
    let mut project_cfg: Option<PathBuf> = None;
    let mut rest: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--" => {
                rest.extend_from_slice(&args[i..]);
                break;
            }
            "--home" => {
                if let Some(v) = args.get(i + 1) {
                    home_override = Some(PathBuf::from(v));
                    i += 2;
                    continue;
                }
                return (
                    2,
                    String::new(),
                    "error: --home requires a path\n".to_string(),
                );
            }
            "--project-config" => {
                if let Some(v) = args.get(i + 1) {
                    project_cfg = Some(PathBuf::from(v));
                    i += 2;
                    continue;
                }
                return (
                    2,
                    String::new(),
                    "error: --project-config requires a path\n".to_string(),
                );
            }
            _ => {
                rest.push(args[i].clone());
                i += 1;
            }
        }
    }

    let Some(cmd) = rest.first().map(String::as_str) else {
        return (0, format!("{}\n", usage_text()), String::new());
    };
    let sub_args = &rest[1..];
    match cmd {
        "help" | "-h" | "--help" => {
            if cmd == "help" {
                if let Some(target) = sub_args.first().and_then(|s| subcommand_usage(s.as_str())) {
                    return (0, format!("{target}\n"), String::new());
                }
            }
            return (0, format!("{}\n", usage_text()), String::new());
        }
        "version" | "-V" | "--version" => {
            return (
                0,
                format!(
                    "mnema {} (schema v{})\n",
                    env!("CARGO_PKG_VERSION"),
                    SCHEMA_VERSION
                ),
                String::new(),
            );
        }
        _ => {}
    }
    if let Some(usage) = subcommand_usage(cmd) {
        if has_help_flag(sub_args) {
            return (0, format!("{usage}\n"), String::new());
        }
    }
    let home = match resolve_default_home(home_override.as_deref()) {
        Ok(h) => h,
        Err(e) => {
            return (
                2,
                String::new(),
                format!("error: invalid mnema home: {e}\n"),
            )
        }
    };

    match cmd {
        "serve" => {
            let mut forward = vec!["--home".to_string(), home.display().to_string()];
            forward.extend_from_slice(sub_args);
            let code = run_serve_binary(&forward);
            (code, String::new(), String::new())
        }
        "mcp" => {
            let mut forward = vec!["--home".to_string(), home.display().to_string()];
            if let Some(ref pc) = project_cfg {
                forward.push("--project-config".to_string());
                forward.push(pc.display().to_string());
            }
            forward.extend_from_slice(sub_args);
            let code = run_mcp_binary(&forward);
            (code, String::new(), String::new())
        }
        "view" => match cmd_view(&home, sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "init" => match cmd_init(&home, sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "remember" => match cmd_remember(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "recall" => match cmd_recall(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "recall-sync" => match cmd_recall_sync(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "search" => match cmd_search(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "link" => match cmd_link(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "related" => match cmd_related(&home, sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "forget" => match cmd_forget(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "supersede" => match cmd_supersede(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "contradictions" => match cmd_contradictions(&home, sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "conflicts" => match cmd_conflicts(&home, sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "room" => match cmd_room(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "doc" => match cmd_doc(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "skill" => match cmd_skill(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "capture" => match cmd_capture(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "dream" => match cmd_dream(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "tandem-sync" => match cmd_tandem_sync(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "export" => match cmd_export(&home, sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "import" => match cmd_import(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "backup" => match cmd_backup(&home, sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "doctor" => match cmd_doctor(&home, project_cfg.as_deref(), sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        "ready" => cmd_ready(&home, project_cfg.as_deref(), sub_args),
        "connect" => match cmd_connect(&home, sub_args) {
            Ok(out) => (0, out, String::new()),
            Err((code, err)) => (code, String::new(), format!("error: {err}\n")),
        },
        other => (
            2,
            String::new(),
            format!("error: unknown subcommand '{other}'. Run `mnema help`.\n"),
        ),
    }
}

fn load_cfg(home: &Path, project_cfg: Option<&Path>) -> Result<MnemaConfig, (i32, String)> {
    MnemaConfig::load_home_with_project(home, project_cfg)
        .map(|(cfg, _)| cfg)
        .map_err(|e| (1, format!("config error: {e}")))
}

/// Checks if `MNEMA_SERVER_URL` is configured and its `GET /store` identity hash matches the
/// local store before proxying CLI commands.
fn try_proxy_daemon(
    home: &Path,
    method: &str,
    path: &str,
    body: Option<&JsonValue>,
) -> Option<Result<String, (i32, String)>> {
    let url = std::env::var("MNEMA_SERVER_URL").ok()?;
    let url = url.trim();
    if url.is_empty() {
        return None;
    }
    let local_store = MnemaStore::open_readonly(home).ok()?;
    let local_hash = local_store.store_identity_hash();

    let token_header = std::env::var("MNEMA_ADMIN_TOKEN")
        .ok()
        .filter(|t| !t.trim().is_empty())
        .or_else(|| {
            std::env::var("MNEMA_TOKEN")
                .ok()
                .filter(|t| !t.trim().is_empty())
        })
        .or_else(|| crate::serve_auth::read_local_serve_token(home))
        .map(|t| format!("Bearer {}", t.trim()));
    let mut headers: Vec<(&str, &str)> = Vec::new();
    if let Some(ref auth) = token_header {
        headers.push(("Authorization", auth.as_str()));
    }

    // Verify daemon store identity matches local MNEMA_HOME before proxying.
    let (st, _, store_bytes) = http_request(url, "GET", "/store", &headers, None).ok()?;
    if st != 200 {
        return None;
    }
    let store_json = JsonValue::parse(&String::from_utf8_lossy(&store_bytes)).ok()?;
    let remote_hash = store_json
        .get("identity_hash")
        .and_then(JsonValue::as_str)?;
    if remote_hash != local_hash {
        return None;
    }

    let body_bytes = body.map(|v| v.to_json_string().into_bytes());
    if body_bytes.is_some() {
        headers.push(("Content-Type", "application/json"));
    }
    match http_request(url, method, path, &headers, body_bytes.as_deref()) {
        Ok((code, _, resp_body)) if (200..300).contains(&code) => {
            Some(Ok(format!("{}\n", String::from_utf8_lossy(&resp_body))))
        }
        Ok((code, _, resp_body)) => Some(Err((
            1,
            format!(
                "daemon returned HTTP {code}: {}",
                String::from_utf8_lossy(&resp_body)
            ),
        ))),
        Err(_) => None,
    }
}

fn cmd_init(home: &Path, args: &[String]) -> Result<String, (i32, String)> {
    for arg in args {
        match arg.as_str() {
            "--json" => {}
            other => return Err((2, format!("unknown init arg '{other}'"))),
        }
    }
    let cfg = MnemaConfig::load_or_init_home(home).map_err(|e| (1, e.to_string()))?;
    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
    store.compact().map_err(|e| (1, e))?;
    let search = SearchEngine::from_config(&cfg);
    let _ = search.save_keys_sidecar(&home.join("vectors.keys"));
    let out = JsonValue::object(vec![
        ("initialized", JsonValue::Bool(true)),
        ("home_dir", JsonValue::Str(home.display().to_string())),
        ("store_id", JsonValue::Str(store.snapshot.store_id.clone())),
        ("identity_hash", JsonValue::Str(store.store_identity_hash())),
        (
            "default_strategy",
            JsonValue::Str(cfg.default_strategy.as_str().to_string()),
        ),
    ]);
    Ok(format!("{}\n", out.to_json_pretty()))
}

fn cmd_remember(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut req = RememberRequest::default();
    let mut content_parts: Vec<String> = Vec::new();
    let mut as_json = false;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        if after_dd {
            content_parts.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--room" => {
                req.room = Some(next_arg(args, &mut i, "--room")?);
            }
            "--tag" | "--tags" => {
                let raw = next_arg(args, &mut i, "--tag")?;
                for t in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    req.tags.push(t.to_string());
                }
            }
            "--type" | "--memory-type" => {
                let s = next_arg(args, &mut i, "--type")?;
                req.memory_type = Some(
                    MemoryType::parse(&s)
                        .ok_or_else(|| (2, format!("invalid memory type '{s}'")))?,
                );
            }
            "--importance" => {
                let s = next_arg(args, &mut i, "--importance")?;
                let f: f64 = s
                    .parse()
                    .map_err(|_| (2, format!("invalid importance '{s}'")))?;
                req.importance = Some(f);
            }
            "--pinned" => {
                req.pinned = true;
                i += 1;
            }
            "--author" => {
                req.author = Some(next_arg(args, &mut i, "--author")?);
            }
            "--author-type" => {
                let s = next_arg(args, &mut i, "--author-type")?;
                req.author_type = Some(
                    AuthorType::parse(&s)
                        .ok_or_else(|| (2, format!("invalid author-type '{s}'")))?,
                );
            }
            "--source" => {
                req.source = Some(next_arg(args, &mut i, "--source")?);
            }
            "--source-type" => {
                let s = next_arg(args, &mut i, "--source-type")?;
                req.source_type = Some(
                    SourceType::parse(&s)
                        .ok_or_else(|| (2, format!("invalid source-type '{s}'")))?,
                );
            }
            "--trust-tier" => {
                let s = next_arg(args, &mut i, "--trust-tier")?;
                req.trust_tier = Some(
                    TrustTier::parse(&s).ok_or_else(|| (2, format!("invalid trust-tier '{s}'")))?,
                );
            }
            "--valid-from" => {
                let s = next_arg(args, &mut i, "--valid-from")?;
                req.valid_from_ms = Some(
                    s.parse::<i64>()
                        .map_err(|_| (2, format!("invalid valid-from '{s}'")))?,
                );
            }
            "--valid-until" => {
                let s = next_arg(args, &mut i, "--valid-until")?;
                req.valid_until_ms = Some(
                    s.parse::<i64>()
                        .map_err(|_| (2, format!("invalid valid-until '{s}'")))?,
                );
            }
            "--external-ref" => {
                req.external_ref = Some(next_arg(args, &mut i, "--external-ref")?);
            }
            "--link" => {
                let spec = next_arg(args, &mut i, "--link")?;
                let (et, target) = match spec.split_once(':') {
                    Some((e, t)) => (
                        EdgeType::parse(e)
                            .ok_or_else(|| (2, format!("invalid edge type '{e}'")))?,
                        t.to_string(),
                    ),
                    None => (EdgeType::RelatedTo, spec),
                };
                req.links.push(LinkInput {
                    target,
                    edge_type: et,
                });
            }
            "--session" => {
                req.session_id = Some(next_arg(args, &mut i, "--session")?);
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err((
                    2,
                    format!(
                        "unknown remember flag '{other}' (pass `--` before text starting with `--`)"
                    ),
                ));
            }
            other => {
                content_parts.push(other.to_string());
                i += 1;
            }
        }
    }

    req.content = content_parts.join(" ");
    if req.content.trim().is_empty() {
        return Err((2, "remember requires content text".to_string()));
    }

    if as_json {
        let mut fields = vec![("content", JsonValue::Str(req.content.clone()))];
        if let Some(ref r) = req.room {
            fields.push(("room", JsonValue::Str(r.clone())));
        }
        if !req.tags.is_empty() {
            fields.push((
                "tags",
                JsonValue::Array(req.tags.iter().cloned().map(JsonValue::Str).collect()),
            ));
        }
        if let Some(res) =
            try_proxy_daemon(home, "POST", "/remember", Some(&JsonValue::object(fields)))
        {
            return res;
        }
    }

    let cfg = load_cfg(home, project_cfg)?;
    let embedder = build_embedder(&cfg);
    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
    let mut session = SessionState::new();
    let rec = remember(&mut store, &cfg, embedder.as_ref(), &mut session, req)
        .map_err(|e| (1, e.to_string()))?;

    let mut search = SearchEngine::new(embedder, cfg.hnsw_threshold);
    search.reindex(&store.snapshot);
    let _ = search.save_keys_sidecar(&home.join("vectors.keys"));

    if as_json {
        Ok(format!("{}\n", rec.to_json().to_json_pretty()))
    } else {
        Ok(format!("remembered {}\n", rec.id))
    }
}

fn cmd_recall(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut q = RecallQuery::default();
    let mut strict_floor_override: Option<f64> = None;
    let mut query_parts: Vec<String> = Vec::new();
    let mut as_json = false;
    let mut verbose = false;
    let mut project_root_raw: Option<PathBuf> = None;
    let mut allow_home_root = false;
    let mut explicit_sources = false;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        if after_dd {
            query_parts.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--project-root" => {
                project_root_raw = Some(PathBuf::from(next_arg(args, &mut i, "--project-root")?));
            }
            "--allow-home-root" => {
                allow_home_root = true;
                i += 1;
            }
            "--verbose" => {
                verbose = true;
                i += 1;
            }
            "--strategy" => {
                let s = next_arg(args, &mut i, "--strategy")?;
                q.strategy = Some(
                    RecallStrategy::parse(&s)
                        .ok_or_else(|| (2, format!("invalid strategy '{s}'")))?,
                );
            }
            "--sources" => {
                let s = next_arg(args, &mut i, "--sources")?;
                q.sources = s
                    .split(',')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(ToString::to_string)
                    .collect();
                for src in &q.sources {
                    let lc = src.to_ascii_lowercase();
                    if !crate::mcp_validate::VALID_SOURCES.contains(&lc.as_str()) {
                        return Err((
                            2,
                            format!(
                                "invalid --sources '{src}' (expected one of {})",
                                crate::mcp_validate::VALID_SOURCES.join(", ")
                            ),
                        ));
                    }
                }
                explicit_sources = !q.sources.is_empty();
            }
            "--project" => {
                q.project = Some(next_arg(args, &mut i, "--project")?);
            }
            "--room" => {
                q.room = Some(next_arg(args, &mut i, "--room")?);
            }
            "--tag" | "--tags" => {
                let raw = next_arg(args, &mut i, "--tag")?;
                for t in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    q.tags.push(t.to_string());
                }
            }
            "--limit" => {
                let s = next_arg(args, &mut i, "--limit")?;
                q.limit = s
                    .parse::<usize>()
                    .map_err(|_| (2, format!("invalid limit '{s}'")))?;
            }
            "--fuzzy" => {
                q.fuzzy = Some(true);
                i += 1;
            }
            "--no-fuzzy" => {
                q.fuzzy = Some(false);
                i += 1;
            }
            "--strict" => {
                q.strict = true;
                i += 1;
            }
            "--strict-floor" => {
                let s = next_arg(args, &mut i, "--strict-floor")?;
                strict_floor_override = Some(
                    s.parse::<f64>()
                        .map_err(|_| (2, format!("invalid strict-floor '{s}'")))?,
                );
            }
            "--at" => {
                let s = next_arg(args, &mut i, "--at")?;
                let ms =
                    crate::mcp_validate::parse_timestamp_str(&s, "--at").map_err(|e| (2, e))?;
                q.at_ms = Some(ms);
            }
            "--valid-at" => {
                let s = next_arg(args, &mut i, "--valid-at")?;
                let ms = crate::mcp_validate::parse_timestamp_str(&s, "--valid-at")
                    .map_err(|e| (2, e))?;
                q.valid_at_ms = Some(ms);
            }
            "--diverse" => {
                q.diverse = true;
                i += 1;
            }
            "--salience" => {
                let s = next_arg(args, &mut i, "--salience")?;
                q.salience_override = Some(
                    s.parse::<f64>()
                        .map_err(|_| (2, format!("invalid --salience '{s}'")))?,
                );
            }
            "--recency" => {
                let s = next_arg(args, &mut i, "--recency")?;
                q.recency_override = Some(
                    s.parse::<f64>()
                        .map_err(|_| (2, format!("invalid --recency '{s}'")))?,
                );
            }
            "--graph-rerank" => {
                q.graph_rerank = true;
                i += 1;
            }
            "--pack" | "--budget" => {
                let s = next_arg(args, &mut i, "--pack")?;
                q.pack_budget = Some(
                    s.parse::<usize>()
                        .map_err(|_| (2, format!("invalid --pack budget '{s}'")))?,
                );
            }
            "--explain" => {
                q.explain = true;
                i += 1;
            }
            "--enrich" => {
                q.enrich = true;
                i += 1;
            }
            "--session" => {
                q.session_id = Some(next_arg(args, &mut i, "--session")?);
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err((2, format!("unknown recall flag '{other}'")));
            }
            other => {
                query_parts.push(other.to_string());
                i += 1;
            }
        }
    }

    let project_root =
        resolve_project_root(project_root_raw.as_deref(), allow_home_root).map_err(|e| (2, e))?;
    q.query = query_parts.join(" ");
    if q.query.trim().is_empty() {
        return Err((2, "missing recall query (pass search terms)".to_string()));
    }
    let (cfg, _) = MnemaConfig::load_home_readonly(home, project_cfg)
        .map_err(|e| (1, format!("config error: {e}")))?;
    q.strict_floor = strict_floor_override.unwrap_or(cfg.strict_floor);
    let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
    let mut search = SearchEngine::from_config_readonly(&cfg);
    search.reindex(&store.snapshot);
    let outcome = search.recall_with_live(
        &store.snapshot,
        &cfg,
        &q,
        project_root.as_deref(),
        explicit_sources,
    );
    let hits = outcome.hits;

    if as_json {
        let eff = q.strategy.unwrap_or(cfg.default_strategy);
        let max_total = q.pack_budget.unwrap_or(DEFAULT_COMPACT_MAX_BYTES);
        let body = format_compact_recall_json_with_verbose(
            eff.as_str(),
            &hits,
            outcome.why_empty.as_deref(),
            MAX_HIT_CONTENT_CHARS,
            max_total,
            verbose,
        );
        Ok(format!("{body}\n"))
    } else if hits.is_empty() {
        Ok(format!(
            "{}\n",
            outcome
                .why_empty
                .unwrap_or_else(|| "No hits found.".to_string())
        ))
    } else {
        let mut out = String::new();
        for (idx, hit) in hits.iter().enumerate() {
            out.push_str(&format!(
                "{}. [{} | score={:.4} | {}] {}\n",
                idx + 1,
                hit.id,
                hit.score,
                hit.match_mode,
                hit.content
            ));
        }
        Ok(out)
    }
}

fn cmd_recall_sync(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut req = RecallSyncRequest::default();
    let mut as_json = false;
    let mut positional: Vec<String> = Vec::new();
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        if after_dd {
            positional.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--workspace" | "--project-root" => {
                req.workspace = Some(PathBuf::from(next_arg(args, &mut i, "--workspace")?));
            }
            "--allow-home-root" => {
                req.allow_home_root = true;
                i += 1;
            }
            "--text" => {
                req.text = next_arg(args, &mut i, "--text")?;
            }
            "--context" => {
                req.context_file = Some(PathBuf::from(next_arg(args, &mut i, "--context")?));
            }
            "--keywords" | "--keyword" => {
                let raw = next_arg(args, &mut i, "--keywords")?;
                for piece in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    req.keywords.push(piece.to_string());
                }
            }
            "--room" => {
                req.room = Some(next_arg(args, &mut i, "--room")?);
            }
            "--top-k" => {
                let s = next_arg(args, &mut i, "--top-k")?;
                req.top_k = s
                    .parse::<usize>()
                    .map_err(|_| (2, format!("invalid --top-k '{s}'")))?;
            }
            "--verbose" => {
                req.verbose = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err((2, format!("unknown recall-sync flag '{other}'")));
            }
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    if req.text.trim().is_empty() && !positional.is_empty() {
        req.text = positional.join(" ");
    }

    let result = run_recall_sync_readonly(home, project_cfg, &req).map_err(|e| (2, e))?;

    if as_json {
        Ok(format!("{}\n", result.to_json_string(req.verbose)))
    } else if let Some(ref warn) = result.warning {
        Ok(format!("warning: {warn}\n"))
    } else if result.hits.is_empty() {
        Ok("No recall-sync hits found.\n".to_string())
    } else {
        let mut out = String::new();
        for (idx, h) in result.hits.iter().enumerate() {
            out.push_str(&format!(
                "{}. [{} | score={:.4} | matched_by={}] {}\n",
                idx + 1,
                h.id,
                h.score,
                h.matched_by.join("+"),
                h.title
            ));
        }
        Ok(out)
    }
}

fn cmd_search(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut forwarded = vec!["--strategy".to_string(), "bm25".to_string()];
    forwarded.extend_from_slice(args);
    cmd_recall(home, project_cfg, &forwarded)
}

fn cmd_link(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut positionals: Vec<String> = Vec::new();
    let mut edge_type_str = "related_to".to_string();
    let mut context: Option<String> = None;
    let mut doc_id: Option<String> = None;
    let mut atlas_ref: Option<String> = None;
    let mut relation: Option<String> = None;
    let mut as_json = false;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--type" | "--edge-type" => {
                edge_type_str = next_arg(args, &mut i, "--type")?;
            }
            "--context" => {
                context = Some(next_arg(args, &mut i, "--context")?);
            }
            "--doc" => {
                doc_id = Some(next_arg(args, &mut i, "--doc")?);
            }
            "--atlas" => {
                atlas_ref = Some(next_arg(args, &mut i, "--atlas")?);
            }
            "--relation" => {
                relation = Some(next_arg(args, &mut i, "--relation")?);
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err((2, format!("unknown link flag '{other}'")));
            }
            other => {
                positionals.push(other.to_string());
                i += 1;
            }
        }
    }

    let Some(source) = positionals.first() else {
        return Err((
            2,
            "link requires <source> <target> (or --doc / --atlas)".to_string(),
        ));
    };
    let cfg = load_cfg(home, project_cfg)?;
    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;

    if let Some(doc) = doc_id {
        let rel = relation.as_deref().unwrap_or("references_doc");
        let e = link_doc_with_privacy(&mut store, source, &doc, rel, cfg.privacy_mode)
            .map_err(|e| (1, e.to_string()))?;
        let val = JsonValue::object(vec![
            ("memory_id", JsonValue::Str(e.memory_id)),
            ("doc_id", JsonValue::Str(e.doc_id)),
            ("relation", JsonValue::Str(e.relation)),
        ]);
        return Ok(format!("{}\n", val.to_json_pretty()));
    }

    if let Some(aref) = atlas_ref {
        let rel = relation.as_deref().unwrap_or("references_graph");
        let e = link_atlas_with_privacy(&mut store, source, &aref, rel, cfg.privacy_mode)
            .map_err(|e| (1, e.to_string()))?;
        let val = JsonValue::object(vec![
            ("memory_id", JsonValue::Str(e.memory_id)),
            ("atlas_ref", JsonValue::Str(e.atlas_ref)),
            ("relation", JsonValue::Str(e.relation)),
        ]);
        return Ok(format!("{}\n", val.to_json_pretty()));
    }

    let Some(target) = positionals.get(1) else {
        return Err((2, "link requires <target>".to_string()));
    };
    let et = EdgeType::parse(&edge_type_str)
        .ok_or_else(|| (2, format!("invalid edge type '{edge_type_str}'")))?;
    let edge =
        link_memories_with_privacy(&mut store, source, target, et, context, cfg.privacy_mode)
            .map_err(|e| (1, e.to_string()))?;
    if as_json {
        let val = JsonValue::object(vec![
            ("id", JsonValue::Str(edge.id)),
            ("source_id", JsonValue::Str(edge.source_id)),
            ("target_id", JsonValue::Str(edge.target_id)),
            (
                "edge_type",
                JsonValue::Str(edge.edge_type.as_str().to_string()),
            ),
        ]);
        Ok(format!("{}\n", val.to_json_pretty()))
    } else {
        Ok(format!(
            "linked {} -[{}]-> {}\n",
            edge.source_id,
            edge.edge_type.as_str(),
            edge.target_id
        ))
    }
}

fn cmd_related(home: &Path, args: &[String]) -> Result<String, (i32, String)> {
    let mut id: Option<String> = None;
    let mut depth = 2usize;
    let mut limit = 50usize;
    let mut after_dd = false;
    let mut i = 0;
    while i < args.len() {
        if after_dd {
            id = Some(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--depth" => {
                let s = next_arg(args, &mut i, "--depth")?;
                depth = s.parse().map_err(|_| (2, format!("invalid depth '{s}'")))?;
            }
            "--limit" => {
                let s = next_arg(args, &mut i, "--limit")?;
                limit = s.parse().map_err(|_| (2, format!("invalid limit '{s}'")))?;
            }
            "--json" => {
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err((2, format!("unknown related flag '{other}'")));
            }
            other => {
                id = Some(other.to_string());
                i += 1;
            }
        }
    }
    let Some(seed) = id else {
        return Err((2, "related requires <memory_id>".to_string()));
    };
    let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
    let val = related_walk(&store.snapshot, &seed, depth, limit).map_err(|e| (1, e.to_string()))?;
    Ok(format!("{}\n", val.to_json_pretty()))
}

fn cmd_forget(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut ids: Vec<String> = Vec::new();
    let mut tombstone = false;
    let mut reason = "forgotten via cli".to_string();
    let mut actor: Option<String> = None;
    let mut as_json = false;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        if after_dd {
            ids.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--tombstone" => {
                tombstone = true;
                i += 1;
            }
            "--reason" => {
                reason = next_arg(args, &mut i, "--reason")?;
            }
            "--actor" => {
                actor = Some(next_arg(args, &mut i, "--actor")?);
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err((2, format!("unknown forget flag '{other}'")));
            }
            other => {
                ids.push(other.to_string());
                i += 1;
            }
        }
    }
    if ids.is_empty() {
        return Err((2, "forget requires one or more memory IDs".to_string()));
    }
    let cfg = load_cfg(home, project_cfg)?;
    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;

    let recs = if ids.len() == 1 {
        vec![forget_memory_with_privacy(
            &mut store,
            &ids[0],
            tombstone,
            &reason,
            actor.as_deref(),
            cfg.privacy_mode,
        )
        .map_err(|e| (1, e.to_string()))?]
    } else {
        forget_bulk(
            &mut store,
            &cfg,
            &ids,
            tombstone,
            &reason,
            actor.as_deref(),
            false,
        )
        .map_err(|e| (1, e.to_string()))?
    };

    if as_json {
        let arr: Vec<JsonValue> = recs.iter().map(|r| r.to_json()).collect();
        Ok(format!(
            "{}\n",
            JsonValue::object(vec![
                ("forgotten", JsonValue::Int(arr.len() as i64)),
                ("records", JsonValue::Array(arr)),
            ])
            .to_json_pretty()
        ))
    } else {
        Ok(format!("forgotten {} memor(y/ies)\n", recs.len()))
    }
}

fn cmd_supersede(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut positionals: Vec<String> = Vec::new();
    let mut reason = String::new();
    let mut after_dd = false;
    let mut i = 0;
    while i < args.len() {
        if after_dd {
            positionals.push(args[i].clone());
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--reason" => {
                reason = next_arg(args, &mut i, "--reason")?;
            }
            "--json" => {
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err((2, format!("unknown supersede flag '{other}'")));
            }
            other => {
                positionals.push(other.to_string());
                i += 1;
            }
        }
    }
    if positionals.len() < 2 {
        return Err((2, "supersede requires <new_id> <old_id>".to_string()));
    }
    let cfg = load_cfg(home, project_cfg)?;
    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
    let edge = supersede_memory_with_privacy(
        &mut store,
        &positionals[0],
        &positionals[1],
        &reason,
        cfg.privacy_mode,
    )
    .map_err(|e| (1, e.to_string()))?;
    let val = JsonValue::object(vec![
        ("edge_id", JsonValue::Str(edge.id)),
        ("new_id", JsonValue::Str(edge.source_id)),
        ("old_id", JsonValue::Str(edge.target_id)),
    ]);
    Ok(format!("{}\n", val.to_json_pretty()))
}

fn cmd_contradictions(home: &Path, args: &[String]) -> Result<String, (i32, String)> {
    let mut since_seq: Option<u64> = None;
    let mut undo_edge: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--since-seq" => {
                let s = next_arg(args, &mut i, "--since-seq")?;
                since_seq = Some(s.parse().map_err(|_| (2, format!("invalid seq '{s}'")))?);
            }
            "--undo" => {
                undo_edge = Some(next_arg(args, &mut i, "--undo")?);
            }
            "--json" => {
                i += 1;
            }
            other => return Err((2, format!("unknown argument '{other}'"))),
        }
    }
    if let Some(edge_id) = undo_edge {
        let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
        undo_contradiction(&mut store, &edge_id).map_err(|e| (1, e.to_string()))?;
        return Ok(format!("undone contradiction edge {edge_id}\n"));
    }
    let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
    let items = list_contradictions(&store.snapshot, since_seq);
    Ok(format!(
        "{}\n",
        JsonValue::object(vec![
            ("count", JsonValue::Int(items.len() as i64)),
            ("contradictions", JsonValue::Array(items)),
        ])
        .to_json_pretty()
    ))
}

fn cmd_conflicts(home: &Path, args: &[String]) -> Result<String, (i32, String)> {
    let mut room: Option<String> = None;
    let mut threshold = 0.75_f64;
    let mut limit = 20usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--room" => room = Some(next_arg(args, &mut i, "--room")?),
            "--threshold" => {
                let s = next_arg(args, &mut i, "--threshold")?;
                threshold = s
                    .parse()
                    .map_err(|_| (2, format!("invalid threshold '{s}'")))?;
            }
            "--limit" => {
                let s = next_arg(args, &mut i, "--limit")?;
                limit = s.parse().map_err(|_| (2, format!("invalid limit '{s}'")))?;
            }
            "--json" => i += 1,
            other => return Err((2, format!("unknown argument '{other}'"))),
        }
    }
    let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
    let items = conflict_candidates(&store.snapshot, room.as_deref(), threshold, limit);
    Ok(format!(
        "{}\n",
        JsonValue::object(vec![
            ("count", JsonValue::Int(items.len() as i64)),
            ("candidates", JsonValue::Array(items)),
        ])
        .to_json_pretty()
    ))
}

fn cmd_room(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err((
            2,
            "room requires subcommand: create|list|rename|alias|unalias|describe|delete|link|memories|segments|summary|consolidate|tags".to_string(),
        ));
    };
    let rest = &args[1..];
    match sub {
        "help" => Ok(format!("{}\n", subcommand_usage("room").unwrap_or(""))),
        "create" => {
            let mut name: Option<String> = None;
            let mut desc = String::new();
            let mut aliases = Vec::new();
            let mut after_dd = false;
            let mut i = 0;
            while i < rest.len() {
                if after_dd {
                    name = Some(rest[i].clone());
                    i += 1;
                    continue;
                }
                match rest[i].as_str() {
                    "--" => {
                        after_dd = true;
                        i += 1;
                    }
                    "--description" | "--desc" => desc = next_arg(rest, &mut i, "--description")?,
                    "--alias" => aliases.push(next_arg(rest, &mut i, "--alias")?),
                    "--json" => i += 1,
                    other if other.starts_with("--") => {
                        return Err((2, format!("unknown room create flag '{other}'")));
                    }
                    other => {
                        name = Some(other.to_string());
                        i += 1;
                    }
                }
            }
            let Some(n) = name else {
                return Err((2, "room create requires <name>".to_string()));
            };
            let cfg = load_cfg(home, None)?;
            let n =
                redact_field(&n, cfg.privacy_mode, "room name").map_err(|e| (1, e.to_string()))?;
            let desc = redact_field(&desc, cfg.privacy_mode, "room description")
                .map_err(|e| (1, e.to_string()))?;
            let aliases =
                redact_tags(&aliases, cfg.privacy_mode).map_err(|e| (1, e.to_string()))?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let r = create_room(&mut store, &n, &desc, aliases).map_err(|e| (1, e.to_string()))?;
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("id", JsonValue::Str(r.id)),
                    ("name", JsonValue::Str(r.name)),
                    ("description", JsonValue::Str(r.description)),
                ])
                .to_json_pretty()
            ))
        }
        "list" => {
            reject_flag_only_extras(rest, "room list")?;
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let items: Vec<JsonValue> = store
                .snapshot
                .rooms
                .values()
                .map(|r| {
                    JsonValue::object(vec![
                        ("name", JsonValue::Str(r.name.clone())),
                        ("description", JsonValue::Str(r.description.clone())),
                        (
                            "aliases",
                            JsonValue::Array(
                                r.aliases.iter().cloned().map(JsonValue::Str).collect(),
                            ),
                        ),
                    ])
                })
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("count", JsonValue::Int(items.len() as i64)),
                    ("rooms", JsonValue::Array(items)),
                ])
                .to_json_pretty()
            ))
        }
        "rename" => {
            let pos = collect_positionals(rest, "room rename")?;
            if pos.len() < 2 {
                return Err((2, "room rename requires <room> <new_name>".to_string()));
            }
            let cfg = load_cfg(home, None)?;
            let new_name = redact_field(&pos[1], cfg.privacy_mode, "room new_name")
                .map_err(|e| (1, e.to_string()))?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let v = manage_room(&mut store, &pos[0], RoomAction::Rename { new_name })
                .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", v.to_json_pretty()))
        }
        "alias" => {
            let pos = collect_positionals(rest, "room alias")?;
            if pos.len() < 2 {
                return Err((2, "room alias requires <room> <alias>".to_string()));
            }
            let cfg = load_cfg(home, None)?;
            let alias = redact_field(&pos[1], cfg.privacy_mode, "room alias")
                .map_err(|e| (1, e.to_string()))?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let v = manage_room(&mut store, &pos[0], RoomAction::AddAlias { alias })
                .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", v.to_json_pretty()))
        }
        "unalias" => {
            let pos = collect_positionals(rest, "room unalias")?;
            if pos.len() < 2 {
                return Err((2, "room unalias requires <room> <alias>".to_string()));
            }
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let v = manage_room(
                &mut store,
                &pos[0],
                RoomAction::RemoveAlias {
                    alias: pos[1].clone(),
                },
            )
            .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", v.to_json_pretty()))
        }
        "describe" => {
            let pos = collect_positionals(rest, "room describe")?;
            if pos.len() < 2 {
                return Err((2, "room describe requires <room> <description>".to_string()));
            }
            let cfg = load_cfg(home, None)?;
            let description =
                redact_field(&pos[1..].join(" "), cfg.privacy_mode, "room description")
                    .map_err(|e| (1, e.to_string()))?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let v = manage_room(&mut store, &pos[0], RoomAction::Describe { description })
                .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", v.to_json_pretty()))
        }
        "delete" => {
            let mut pos = Vec::new();
            let mut reassign_to: Option<String> = None;
            let mut after_dd = false;
            let mut i = 0;
            while i < rest.len() {
                if after_dd {
                    pos.push(rest[i].clone());
                    i += 1;
                    continue;
                }
                match rest[i].as_str() {
                    "--" => {
                        after_dd = true;
                        i += 1;
                    }
                    "--reassign-to" => reassign_to = Some(next_arg(rest, &mut i, "--reassign-to")?),
                    "--json" => i += 1,
                    other if other.starts_with("--") => {
                        return Err((2, format!("unknown room delete flag '{other}'")));
                    }
                    other => {
                        pos.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let Some(room) = pos.first() else {
                return Err((2, "room delete requires <room>".to_string()));
            };
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let v = manage_room(&mut store, room, RoomAction::Delete { reassign_to })
                .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", v.to_json_pretty()))
        }
        "link" => {
            let pos = collect_positionals(rest, "room link")?;
            if pos.len() < 2 {
                return Err((2, "room link requires <memory_id> <room>".to_string()));
            }
            let cfg = load_cfg(home, None)?;
            let room_clean =
                redact_field(&pos[1], cfg.privacy_mode, "room").map_err(|e| (1, e.to_string()))?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let rec = link_memory_to_room(&mut store, &pos[0], &room_clean)
                .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", rec.to_json().to_json_pretty()))
        }
        "memories" => {
            let pos = collect_positionals(rest, "room memories")?;
            let Some(room) = pos.first() else {
                return Err((2, "room memories requires <room>".to_string()));
            };
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let mems: Vec<JsonValue> = room_memories(&store.snapshot, room, false, 100)
                .iter()
                .map(|m| m.to_json())
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("count", JsonValue::Int(mems.len() as i64)),
                    ("memories", JsonValue::Array(mems)),
                ])
                .to_json_pretty()
            ))
        }
        "segments" => {
            let pos = collect_positionals(rest, "room segments")?;
            let Some(room) = pos.first() else {
                return Err((2, "room segments requires <room>".to_string()));
            };
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let segs: Vec<JsonValue> = room_segments(&store.snapshot, room, None)
                .into_iter()
                .map(|s| s.to_json())
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("count", JsonValue::Int(segs.len() as i64)),
                    ("segments", JsonValue::Array(segs)),
                ])
                .to_json_pretty()
            ))
        }
        "summary" => {
            let mut pos = Vec::new();
            let mut persist = false;
            let mut after_dd = false;
            let mut i = 0;
            while i < rest.len() {
                if after_dd {
                    pos.push(rest[i].clone());
                    i += 1;
                    continue;
                }
                match rest[i].as_str() {
                    "--" => {
                        after_dd = true;
                        i += 1;
                    }
                    "--persist" => {
                        persist = true;
                        i += 1;
                    }
                    "--json" => i += 1,
                    other if other.starts_with("--") => {
                        return Err((2, format!("unknown room summary flag '{other}'")));
                    }
                    other => {
                        pos.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let Some(room) = pos.first() else {
                return Err((2, "room summary requires <room>".to_string()));
            };
            let cfg = load_cfg(home, project_cfg)?;
            let emb = build_embedder(&cfg);
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let v = room_summary(&mut store, emb.as_ref(), room, persist)
                .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", v.to_json_pretty()))
        }
        "consolidate" => {
            let pos = collect_positionals(rest, "room consolidate")?;
            let Some(room) = pos.first() else {
                return Err((2, "room consolidate requires <room>".to_string()));
            };
            let cfg = load_cfg(home, project_cfg)?;
            let emb = build_embedder(&cfg);
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let recs = consolidate_room(&mut store, emb.as_ref(), room, Some("cli"))
                .map_err(|e| (1, e.to_string()))?;
            let arr: Vec<JsonValue> = recs.iter().map(|r| r.to_json()).collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("consolidated", JsonValue::Int(arr.len() as i64)),
                    ("records", JsonValue::Array(arr)),
                ])
                .to_json_pretty()
            ))
        }
        "tags" => {
            reject_flag_only_extras(rest, "room tags")?;
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let arr: Vec<JsonValue> = list_tags(&store.snapshot)
                .into_iter()
                .map(|(t, c)| {
                    JsonValue::object(vec![
                        ("tag", JsonValue::Str(t)),
                        ("count", JsonValue::Int(c as i64)),
                    ])
                })
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![("tags", JsonValue::Array(arr))]).to_json_pretty()
            ))
        }
        other => Err((2, format!("unknown room subcommand '{other}'"))),
    }
}

fn cmd_doc(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err((
            2,
            "doc requires subcommand: upsert|get|list|search|similar|duplicates|delete|export-obsidian".to_string(),
        ));
    };
    let rest = &args[1..];
    match sub {
        "help" => Ok(format!("{}\n", subcommand_usage("doc").unwrap_or(""))),
        "upsert" => {
            let mut req = DocUpsertRequest::default();
            let mut file_path: Option<PathBuf> = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--id" => req.id = Some(next_arg(rest, &mut i, "--id")?),
                    "--slug" => req.slug = next_arg(rest, &mut i, "--slug")?,
                    "--path" => req.path = next_arg(rest, &mut i, "--path")?,
                    "--title" => req.title = next_arg(rest, &mut i, "--title")?,
                    "--content" => req.content = next_arg(rest, &mut i, "--content")?,
                    "--file" => file_path = Some(PathBuf::from(next_arg(rest, &mut i, "--file")?)),
                    "--content-type" => {
                        req.content_type = Some(next_arg(rest, &mut i, "--content-type")?)
                    }
                    "--room" => req.room = Some(next_arg(rest, &mut i, "--room")?),
                    "--tag" => req.tags.push(next_arg(rest, &mut i, "--tag")?),
                    "--json" => i += 1,
                    other => return Err((2, format!("unknown doc upsert arg '{other}'"))),
                }
            }
            if let Some(fp) = file_path {
                req.content = fs::read_to_string(&fp)
                    .map_err(|e| (1, format!("failed reading '{}': {e}", fp.display())))?;
            }
            let cfg = load_cfg(home, project_cfg)?;
            let emb = build_embedder(&cfg);
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let doc =
                doc_upsert(&mut store, &cfg, emb.as_ref(), req).map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", doc_to_json(&doc).to_json_pretty()))
        }
        "get" => {
            let pos = collect_positionals(rest, "doc get")?;
            let Some(key) = pos.first() else {
                return Err((2, "doc get requires <id_or_slug>".to_string()));
            };
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let doc = doc_get(&store.snapshot, key).map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", doc_to_json(&doc).to_json_pretty()))
        }
        "list" => {
            let mut prefix: Option<String> = None;
            let mut room: Option<String> = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--prefix" => prefix = Some(next_arg(rest, &mut i, "--prefix")?),
                    "--room" => room = Some(next_arg(rest, &mut i, "--room")?),
                    "--json" => i += 1,
                    other => return Err((2, format!("unknown doc list arg '{other}'"))),
                }
            }
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let docs: Vec<JsonValue> =
                doc_list(&store.snapshot, prefix.as_deref(), room.as_deref(), None)
                    .iter()
                    .map(doc_to_json)
                    .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("count", JsonValue::Int(docs.len() as i64)),
                    ("documents", JsonValue::Array(docs)),
                ])
                .to_json_pretty()
            ))
        }
        "search" => {
            let pos = collect_positionals(rest, "doc search")?;
            let q = pos.join(" ");
            let cfg = load_cfg(home, project_cfg)?;
            let emb = build_embedder_readonly(&cfg);
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let items: Vec<JsonValue> = doc_search(&store.snapshot, emb.as_ref(), &q, 10)
                .into_iter()
                .map(|(d, s)| {
                    JsonValue::object(vec![
                        ("score", JsonValue::Float(s)),
                        ("document", doc_to_json(&d)),
                    ])
                })
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![("results", JsonValue::Array(items))]).to_json_pretty()
            ))
        }
        "similar" => {
            let pos = collect_positionals(rest, "doc similar")?;
            let Some(key) = pos.first() else {
                return Err((2, "doc similar requires <id_or_slug>".to_string()));
            };
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let items: Vec<JsonValue> = doc_similar(&store.snapshot, key, 10)
                .map_err(|e| (1, e.to_string()))?
                .into_iter()
                .map(|(d, s)| {
                    JsonValue::object(vec![
                        ("similarity", JsonValue::Float(s)),
                        ("document", doc_to_json(&d)),
                    ])
                })
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![("similar", JsonValue::Array(items))]).to_json_pretty()
            ))
        }
        "duplicates" => {
            let mut threshold = 0.92_f64;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--threshold" => {
                        let s = next_arg(rest, &mut i, "--threshold")?;
                        threshold = s
                            .parse::<f64>()
                            .map_err(|_| (2, format!("invalid threshold '{s}'")))?;
                    }
                    "--json" => i += 1,
                    other => return Err((2, format!("unknown doc duplicates arg '{other}'"))),
                }
            }
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let groups: Vec<JsonValue> = doc_duplicates(&store.snapshot, threshold)
                .into_iter()
                .map(|g| JsonValue::Array(g.into_iter().map(JsonValue::Str).collect()))
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![("duplicate_groups", JsonValue::Array(groups))])
                    .to_json_pretty()
            ))
        }
        "delete" => {
            let pos = collect_positionals(rest, "doc delete")?;
            let Some(key) = pos.first() else {
                return Err((2, "doc delete requires <id_or_slug>".to_string()));
            };
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let doc = doc_delete(&mut store, key).map_err(|e| (1, e.to_string()))?;
            Ok(format!("deleted document {} ({})\n", doc.slug, doc.id))
        }
        "export-obsidian" => {
            let pos = collect_positionals(rest, "doc export-obsidian")?;
            let Some(key) = pos.first() else {
                return Err((2, "doc export-obsidian requires <id_or_slug>".to_string()));
            };
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let doc = doc_get(&store.snapshot, key).map_err(|e| (1, e.to_string()))?;
            Ok(export_obsidian_markdown(&doc))
        }
        other => Err((2, format!("unknown doc subcommand '{other}'"))),
    }
}

fn cmd_skill(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err((
            2,
            "skill requires subcommand: list|show|search|similar|propose|approve|revert"
                .to_string(),
        ));
    };
    let rest = &args[1..];
    match sub {
        "help" => Ok(format!("{}\n", subcommand_usage("skill").unwrap_or(""))),
        "list" => {
            let mut status: Option<String> = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--status" => status = Some(next_arg(rest, &mut i, "--status")?),
                    "--json" => i += 1,
                    other => return Err((2, format!("unknown skill list arg '{other}'"))),
                }
            }
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let items: Vec<JsonValue> = skill_list(&store.snapshot, status.as_deref())
                .iter()
                .map(skill_to_json)
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![("skills", JsonValue::Array(items))]).to_json_pretty()
            ))
        }
        "show" => {
            let pos = collect_positionals(rest, "skill show")?;
            let Some(key) = pos.first() else {
                return Err((2, "skill show requires <id_or_name>".to_string()));
            };
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let s = skill_show(&store.snapshot, key).map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", skill_to_json(&s).to_json_pretty()))
        }
        "search" => {
            let pos = collect_positionals(rest, "skill search")?;
            let q = pos.join(" ");
            let cfg = load_cfg(home, project_cfg)?;
            let emb = build_embedder_readonly(&cfg);
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let items: Vec<JsonValue> = skill_search(&store.snapshot, emb.as_ref(), &q, 10)
                .into_iter()
                .map(|(s, score)| {
                    JsonValue::object(vec![
                        ("score", JsonValue::Float(score)),
                        ("skill", skill_to_json(&s)),
                    ])
                })
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![("results", JsonValue::Array(items))]).to_json_pretty()
            ))
        }
        "similar" => {
            let pos = collect_positionals(rest, "skill similar")?;
            let Some(key) = pos.first() else {
                return Err((2, "skill similar requires <id_or_name>".to_string()));
            };
            let cfg = load_cfg(home, project_cfg)?;
            let emb = build_embedder_readonly(&cfg);
            let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
            let items: Vec<JsonValue> = skill_similar(&store.snapshot, emb.as_ref(), key, 10)
                .map_err(|e| (1, e.to_string()))?
                .into_iter()
                .map(|(s, sim)| {
                    JsonValue::object(vec![
                        ("similarity", JsonValue::Float(sim)),
                        ("skill", skill_to_json(&s)),
                    ])
                })
                .collect();
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![("similar", JsonValue::Array(items))]).to_json_pretty()
            ))
        }
        "propose" => {
            let mut content: Option<String> = None;
            let mut name: Option<String> = None;
            let mut author = "cli".to_string();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--file" => {
                        let p = next_arg(rest, &mut i, "--file")?;
                        content = Some(
                            fs::read_to_string(&p)
                                .map_err(|e| (1, format!("failed reading '{p}': {e}")))?,
                        );
                    }
                    "--content" => content = Some(next_arg(rest, &mut i, "--content")?),
                    "--name" => name = Some(next_arg(rest, &mut i, "--name")?),
                    "--author" => author = next_arg(rest, &mut i, "--author")?,
                    "--json" => i += 1,
                    other => return Err((2, format!("unknown skill propose arg '{other}'"))),
                }
            }
            let Some(body) = content else {
                return Err((2, "skill propose requires --file or --content".to_string()));
            };
            let cfg = load_cfg(home, project_cfg)?;
            let emb = build_embedder(&cfg);
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let (skill, ver) = skill_propose(
                &mut store,
                &cfg,
                emb.as_ref(),
                name.as_deref(),
                &body,
                &author,
            )
            .map_err(|e| (1, e.to_string()))?;
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("skill", skill_to_json(&skill)),
                    ("proposed_version", JsonValue::Int(i64::from(ver.version))),
                    ("status", JsonValue::Str(ver.status)),
                ])
                .to_json_pretty()
            ))
        }
        "approve" | "revert" => {
            let mut pos = Vec::new();
            let mut actor = "cli-admin".to_string();
            let mut after_dd = false;
            let mut i = 0;
            while i < rest.len() {
                if after_dd {
                    pos.push(rest[i].clone());
                    i += 1;
                    continue;
                }
                match rest[i].as_str() {
                    "--" => {
                        after_dd = true;
                        i += 1;
                    }
                    "--actor" => actor = next_arg(rest, &mut i, "--actor")?,
                    "--json" => i += 1,
                    other if other.starts_with("--") => {
                        return Err((2, format!("unknown skill {sub} flag '{other}'")));
                    }
                    other => {
                        pos.push(other.to_string());
                        i += 1;
                    }
                }
            }
            if pos.len() < 2 {
                return Err((2, format!("skill {sub} requires <id_or_name> <version>")));
            }
            let ver: u32 = pos[1]
                .parse()
                .map_err(|_| (2, format!("invalid version '{}'", pos[1])))?;
            let cfg = load_cfg(home, project_cfg)?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let skill = if sub == "approve" {
                skill_approve(&mut store, &cfg, &pos[0], ver, &actor, false)
            } else {
                skill_revert(&mut store, &cfg, &pos[0], ver, &actor, false)
            }
            .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", skill_to_json(&skill).to_json_pretty()))
        }
        other => Err((2, format!("unknown skill subcommand '{other}'"))),
    }
}

fn cmd_capture(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err((
            2,
            "capture requires subcommand: enqueue|process|withdraw".to_string(),
        ));
    };
    let rest = &args[1..];
    match sub {
        "help" => Ok(format!("{}\n", subcommand_usage("capture").unwrap_or(""))),
        "enqueue" => {
            let mut session_id = "cli".to_string();
            let mut role = "user".to_string();
            let mut parts = Vec::new();
            let mut after_dd = false;
            let mut i = 0;
            while i < rest.len() {
                if after_dd {
                    parts.push(rest[i].clone());
                    i += 1;
                    continue;
                }
                match rest[i].as_str() {
                    "--" => {
                        after_dd = true;
                        i += 1;
                    }
                    "--session" => session_id = next_arg(rest, &mut i, "--session")?,
                    "--role" => role = next_arg(rest, &mut i, "--role")?,
                    "--json" => i += 1,
                    other if other.starts_with("--") => {
                        return Err((2, format!("unknown capture enqueue flag '{other}'")));
                    }
                    other => {
                        parts.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let content = parts.join(" ");
            let cfg = load_cfg(home, project_cfg)?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let (obs, is_new) =
                enqueue_observation(&mut store, &cfg, &session_id, &role, &content, None)
                    .map_err(|e| (1, e.to_string()))?;
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("id", JsonValue::Str(obs.id)),
                    ("inserted_new", JsonValue::Bool(is_new)),
                ])
                .to_json_pretty()
            ))
        }
        "process" => {
            let mut max_items = 50usize;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--max" => {
                        let s = next_arg(rest, &mut i, "--max")?;
                        max_items = s
                            .parse::<usize>()
                            .map_err(|_| (2, format!("invalid --max '{s}'")))?;
                    }
                    "--json" => i += 1,
                    other => return Err((2, format!("unknown capture process arg '{other}'"))),
                }
            }
            let cfg = load_cfg(home, project_cfg)?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let emb = build_embedder(&cfg);
            let report = process_capture_batch(&mut store, &cfg, emb.as_ref(), max_items, None)
                .map_err(|e| (1, e.to_string()))?;
            Ok(format!("{}\n", report.to_json().to_json_pretty()))
        }
        "withdraw" => {
            let mut pos = Vec::new();
            let mut actor: Option<String> = None;
            let mut after_dd = false;
            let mut i = 0;
            while i < rest.len() {
                if after_dd {
                    pos.push(rest[i].clone());
                    i += 1;
                    continue;
                }
                match rest[i].as_str() {
                    "--" => {
                        after_dd = true;
                        i += 1;
                    }
                    "--actor" => actor = Some(next_arg(rest, &mut i, "--actor")?),
                    "--json" => i += 1,
                    other if other.starts_with("--") => {
                        return Err((2, format!("unknown capture withdraw flag '{other}'")));
                    }
                    other => {
                        pos.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let Some(batch_id) = pos.first() else {
                return Err((2, "capture withdraw requires <batch_id>".to_string()));
            };
            let cfg = load_cfg(home, project_cfg)?;
            let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
            let count = withdraw_batch_with_privacy(
                &mut store,
                batch_id,
                actor.as_deref(),
                cfg.privacy_mode,
            )
            .map_err(|e| (1, e.to_string()))?;
            Ok(format!(
                "{}\n",
                JsonValue::object(vec![
                    ("batch_id", JsonValue::Str(batch_id.clone())),
                    ("withdrawn", JsonValue::Int(count as i64)),
                ])
                .to_json_pretty()
            ))
        }
        other => Err((2, format!("unknown capture subcommand '{other}'"))),
    }
}

fn cmd_dream(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut dry_run = true;
    let mut max_slices = 7usize;
    let mut resume_run_id: Option<String> = None;
    let mut min_age_days_override: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--apply" => {
                dry_run = false;
                i += 1;
            }
            "--dry-run" => {
                dry_run = true;
                i += 1;
            }
            "--max-slices" => {
                let s = next_arg(args, &mut i, "--max-slices")?;
                max_slices = s
                    .parse()
                    .map_err(|_| (2, format!("invalid --max-slices '{s}'")))?;
            }
            "--min-age-days" => {
                let s = next_arg(args, &mut i, "--min-age-days")?;
                let d: u64 = s
                    .parse()
                    .map_err(|_| (2, format!("invalid --min-age-days '{s}'")))?;
                min_age_days_override = Some(d);
            }
            "--resume" => {
                resume_run_id = Some(next_arg(args, &mut i, "--resume")?);
            }
            "--json" => i += 1,
            other => return Err((2, format!("unknown dream arg '{other}'"))),
        }
    }

    let cfg = load_cfg(home, project_cfg)?;
    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
    let min_age_days = min_age_days_override.unwrap_or(cfg.admin_policy.prune_min_age_days);
    // CLI is local admin (`is_mcp_call = false`).
    let run = run_dream_with_min_age(
        &mut store,
        &cfg,
        dry_run,
        max_slices,
        resume_run_id.as_deref(),
        false,
        min_age_days,
    )
    .map_err(|e| (1, e.to_string()))?;

    let val = JsonValue::object(vec![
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
    Ok(format!("{}\n", val.to_json_pretty()))
}

fn cmd_tandem_sync(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut raw_roots: Vec<PathBuf> = Vec::new();
    let mut project_root_raw: Option<PathBuf> = None;
    let mut allow_home_root = false;
    let mut after_dd = false;
    let mut i = 0;
    while i < args.len() {
        if after_dd {
            raw_roots.push(PathBuf::from(&args[i]));
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--root" => raw_roots.push(PathBuf::from(next_arg(args, &mut i, "--root")?)),
            "--project-root" => {
                project_root_raw = Some(PathBuf::from(next_arg(args, &mut i, "--project-root")?));
            }
            "--allow-home-root" => {
                allow_home_root = true;
                i += 1;
            }
            "--json" => i += 1,
            other if other.starts_with("--") => {
                return Err((2, format!("unknown tandem-sync flag '{other}'")));
            }
            other => {
                raw_roots.push(PathBuf::from(other));
                i += 1;
            }
        }
    }
    let mut roots: Vec<PathBuf> = Vec::with_capacity(raw_roots.len() + 1);
    for raw in &raw_roots {
        if let Some(clean) =
            resolve_project_root(Some(raw.as_path()), allow_home_root).map_err(|e| (2, e))?
        {
            if !roots.contains(&clean) {
                roots.push(clean);
            }
        }
    }
    if let Some(root) =
        resolve_project_root(project_root_raw.as_deref(), allow_home_root).map_err(|e| (2, e))?
    {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    if roots.is_empty() {
        roots = default_scan_roots();
    }
    let cfg = load_cfg(home, project_cfg)?;
    let emb = build_embedder(&cfg);
    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
    let report = sync_tandem(&mut store, emb.as_ref(), &roots).map_err(|e| (1, e))?;
    Ok(format!("{}\n", report.to_json().to_json_pretty()))
}

fn cmd_export(home: &Path, args: &[String]) -> Result<String, (i32, String)> {
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--full" => i += 1,
            "--out" | "-o" => out_path = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            other => return Err((2, format!("unknown export arg '{other}'"))),
        }
    }
    let store = MnemaStore::open_readonly(home).map_err(|e| (1, e))?;
    let ndjson = store.export_ndjson();
    if let Some(p) = out_path {
        fs::write(&p, &ndjson)
            .map_err(|e| (1, format!("failed writing export '{}': {e}", p.display())))?;
        Ok(format!("exported store to {}\n", p.display()))
    } else {
        Ok(ndjson)
    }
}

fn cmd_import(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    let mut file_path: Option<PathBuf> = None;
    let mut dedup_override: Option<bool> = None;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        if after_dd {
            file_path = Some(PathBuf::from(&args[i]));
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--" => {
                after_dd = true;
                i += 1;
            }
            "--full" => i += 1,
            "--file" | "-f" => file_path = Some(PathBuf::from(next_arg(args, &mut i, "--file")?)),
            "--dedup-content" => {
                dedup_override = Some(true);
                i += 1;
            }
            "--no-dedup-content" => {
                dedup_override = Some(false);
                i += 1;
            }
            other if other.starts_with("--") => {
                return Err((2, format!("unknown import flag '{other}'")));
            }
            other => {
                file_path = Some(PathBuf::from(other));
                i += 1;
            }
        }
    }
    let cfg = load_cfg(home, project_cfg)?;
    let dedup_content = dedup_override.unwrap_or(cfg.write_safety.import_dedup_content);

    let ndjson = match file_path {
        Some(p) => fs::read_to_string(&p)
            .map_err(|e| (1, format!("failed reading import '{}': {e}", p.display())))?,
        None => {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| (1, format!("failed reading stdin: {e}")))?;
            buf
        }
    };

    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
    let imported = store
        .import_ndjson(&ndjson, dedup_content)
        .map_err(|e| (1, e))?;
    Ok(format!(
        "{}\n",
        JsonValue::object(vec![
            ("imported_records", JsonValue::Int(imported as i64)),
            ("dedup_content", JsonValue::Bool(dedup_content)),
        ])
        .to_json_pretty()
    ))
}

fn cmd_backup(home: &Path, args: &[String]) -> Result<String, (i32, String)> {
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" => out_path = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--json" => i += 1,
            other => return Err((2, format!("unknown backup arg '{other}'"))),
        }
    }
    let mut store = MnemaStore::open(home).map_err(|e| (1, e))?;
    let ndjson = store.export_ndjson();

    let target = out_path.unwrap_or_else(|| {
        let backups_dir = home.join("backups");
        let _ = fs::create_dir_all(&backups_dir);
        backups_dir.join(format!("mnema-backup-{}.ndjson", now_ms()))
    });
    if let Some(parent) = target.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(&target, ndjson.as_bytes()).map_err(|e| {
        (
            1,
            format!("failed writing backup '{}': {e}", target.display()),
        )
    })?;
    store.record_backup().map_err(|e| (1, e))?;

    let val = JsonValue::object(vec![
        ("backup_path", JsonValue::Str(target.display().to_string())),
        ("bytes", JsonValue::Int(ndjson.len() as i64)),
        (
            "last_backup_at_ms",
            match store.snapshot.last_backup_at_ms {
                Some(v) => JsonValue::Int(v),
                None => JsonValue::Null,
            },
        ),
    ]);
    Ok(format!("{}\n", val.to_json_pretty()))
}

fn collect_tool_ledger() -> Vec<ToolLedgerEntry> {
    let bin = "git";
    let purpose = "optional repo discovery";
    let state = probe_binary(bin);
    let detail = match state {
        ToolLedgerState::Pass => format!("{bin} available on PATH ({purpose})"),
        _ => format!("{bin} not installed ({purpose}; pure-std fallback active)"),
    };
    vec![ToolLedgerEntry {
        tool: bin.to_string(),
        state,
        detail,
    }]
}

fn cmd_doctor(
    home: &Path,
    project_cfg: Option<&Path>,
    args: &[String],
) -> Result<String, (i32, String)> {
    for arg in args {
        match arg.as_str() {
            "--json" => {}
            other => return Err((2, format!("unknown doctor arg '{other}'"))),
        }
    }
    let mut issues: Vec<String> = Vec::new();
    let cfg_res = MnemaConfig::load_home_readonly(home, project_cfg);
    let (cfg_ok, backup_max_age_days) = match &cfg_res {
        Ok((cfg, _)) => (true, cfg.admin_policy.backup_max_age_days),
        Err(e) => {
            issues.push(format!("config invalid: {e}"));
            (false, 7)
        }
    };

    let wal_status = match MnemaStore::verify_wal_recovery(home) {
        Ok(frames) => JsonValue::object(vec![
            ("ok", JsonValue::Bool(true)),
            ("valid_frames", JsonValue::Int(frames as i64)),
        ]),
        Err(e) => {
            issues.push(format!("WAL check failed: {e}"));
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(false)),
                ("error", JsonValue::Str(e)),
            ])
        }
    };

    let keys_path = home.join("vectors.keys");
    let keys_status = if keys_path.exists() {
        match check_keys_file_integrity(&keys_path) {
            Ok(rows) => JsonValue::object(vec![
                ("ok", JsonValue::Bool(true)),
                ("present", JsonValue::Bool(true)),
                ("rows", JsonValue::Int(rows as i64)),
            ]),
            Err(e) => {
                issues.push(format!("vector .keys integrity failed: {e}"));
                JsonValue::object(vec![
                    ("ok", JsonValue::Bool(false)),
                    ("present", JsonValue::Bool(true)),
                    ("error", JsonValue::Str(e)),
                ])
            }
        }
    } else {
        JsonValue::object(vec![
            ("ok", JsonValue::Bool(true)),
            ("present", JsonValue::Bool(false)),
            ("rows", JsonValue::Int(0)),
        ])
    };

    let (backup_age_days, backup_ok) = match MnemaStore::open_readonly(home) {
        Ok(store) => {
            let age = store.backup_age_days(now_ms());
            let ok = match age {
                Some(d) => d <= backup_max_age_days,
                None => false,
            };
            if !ok {
                issues.push(format!(
                    "backup overdue or never recorded (age={age:?} days, max={backup_max_age_days})"
                ));
            }
            (age, ok)
        }
        Err(e) => {
            issues.push(format!("store open_readonly failed: {e}"));
            (None, false)
        }
    };

    let tool_ledger: Vec<JsonValue> = collect_tool_ledger()
        .into_iter()
        .map(|e| e.to_json())
        .collect();

    let report = JsonValue::object(vec![
        ("healthy", JsonValue::Bool(issues.is_empty())),
        ("config_ok", JsonValue::Bool(cfg_ok)),
        ("wal", wal_status),
        ("vector_keys", keys_status),
        (
            "backup",
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(backup_ok)),
                (
                    "age_days",
                    match backup_age_days {
                        Some(d) => JsonValue::Int(d as i64),
                        None => JsonValue::Null,
                    },
                ),
                ("max_age_days", JsonValue::Int(backup_max_age_days as i64)),
            ]),
        ),
        ("tool_ledger", JsonValue::Array(tool_ledger)),
        (
            "issues",
            JsonValue::Array(issues.into_iter().map(JsonValue::Str).collect()),
        ),
    ]);
    Ok(format!("{}\n", report.to_json_pretty()))
}

fn ready_error_envelope(
    home: &Path,
    project_root: Option<&Path>,
    summary: String,
    fix: &str,
) -> String {
    let tool_ledger: Vec<JsonValue> = collect_tool_ledger()
        .into_iter()
        .map(|e| e.to_json())
        .collect();
    let env = ReadyEnvelope::new(
        "mnema",
        env!("CARGO_PKG_VERSION"),
        HealthState::Error,
        summary,
    )
    .with_fix(fix);
    let mut val = env.to_json();
    val.set_key("schema_version", JsonValue::Int(i64::from(SCHEMA_VERSION)));
    val.set_key("home_dir", JsonValue::Str(home.display().to_string()));
    val.set_key("tool_ledger", JsonValue::Array(tool_ledger));
    if let Some(root) = project_root {
        val.set_key("project_root", JsonValue::Str(root.display().to_string()));
    }
    format!("{}\n", val.to_json_string())
}

fn cmd_ready(home: &Path, project_cfg: Option<&Path>, args: &[String]) -> (i32, String, String) {
    let mut project_root_raw: Option<PathBuf> = None;
    let mut allow_home_root = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" | "--verbose" => {
                i += 1;
            }
            "--project-root" => match next_arg(args, &mut i, "--project-root") {
                Ok(v) => project_root_raw = Some(PathBuf::from(v)),
                Err((code, e)) => return (code, String::new(), format!("error: {e}\n")),
            },
            "--allow-home-root" => {
                allow_home_root = true;
                i += 1;
            }
            other => {
                return (
                    2,
                    String::new(),
                    format!("error: unknown ready arg '{other}'\n"),
                );
            }
        }
    }

    let project_root = match resolve_project_root(project_root_raw.as_deref(), allow_home_root) {
        Ok(r) => r,
        Err(e) => return (2, String::new(), format!("error: {e}\n")),
    };

    let (cfg, _) = match MnemaConfig::load_home_readonly(home, project_cfg) {
        Ok(v) => v,
        Err(e) => {
            let out = ready_error_envelope(
                home,
                project_root.as_deref(),
                format!("config error: {e}"),
                "Fix or regenerate mnema.toml (run `mnema doctor` for details).",
            );
            return (1, out, String::new());
        }
    };
    if let Err(e) = MnemaStore::verify_wal_recovery(home) {
        let out = ready_error_envelope(
            home,
            project_root.as_deref(),
            e,
            "Run `mnema doctor` to inspect store corruption or restore from backup.",
        );
        return (1, out, String::new());
    }
    let keys_path = home.join("vectors.keys");
    if keys_path.symlink_metadata().is_ok() {
        if let Err(e) = check_keys_file_integrity(&keys_path) {
            let out = ready_error_envelope(
                home,
                project_root.as_deref(),
                format!("corrupt vectors.keys: {e}"),
                "Run `mnema doctor` to inspect vector sidecar corruption or rebuild vectors.",
            );
            return (1, out, String::new());
        }
    }
    let store = match MnemaStore::open_readonly(home) {
        Ok(s) => s,
        Err(e) => {
            let out = ready_error_envelope(
                home,
                project_root.as_deref(),
                e,
                "Run `mnema doctor` to inspect store corruption or restore from backup.",
            );
            return (1, out, String::new());
        }
    };
    let emb = build_embedder_readonly(&cfg);
    let age = store.backup_age_days(now_ms());
    let tool_ledger: Vec<JsonValue> = collect_tool_ledger()
        .into_iter()
        .map(|e| e.to_json())
        .collect();
    let initialized = mnema_store_exists_on_disk(home);
    let health = compute_store_health(home, &store.snapshot);
    let mem_count = store.snapshot.memories.len();
    let summary = match health {
        HealthState::Unindexed => format!(
            "no store yet at {}; first write or `mnema init` creates it",
            home.display()
        ),
        HealthState::ReadyEmpty => format!(
            "0 live memories in {} (embedder={}, strategy={})",
            home.display(),
            emb.identity(),
            cfg.default_strategy.as_str()
        ),
        HealthState::Ready | HealthState::Indexing | HealthState::Error => format!(
            "{mem_count} memories in {} (embedder={}, strategy={})",
            home.display(),
            emb.identity(),
            cfg.default_strategy.as_str()
        ),
    };

    let mut env = ReadyEnvelope::new("mnema", env!("CARGO_PKG_VERSION"), health, summary);
    if !initialized {
        env = env.with_fix("Run `mnema init` or write a first memory with `mnema remember`.");
    }
    let mut val = env.to_json();
    val.set_key("schema_version", JsonValue::Int(i64::from(SCHEMA_VERSION)));
    val.set_key("home_dir", JsonValue::Str(home.display().to_string()));
    val.set_key("store_id", JsonValue::Str(store.snapshot.store_id.clone()));
    val.set_key("identity_hash", JsonValue::Str(store.store_identity_hash()));
    val.set_key(
        "default_strategy",
        JsonValue::Str(cfg.default_strategy.as_str().to_string()),
    );
    val.set_key("embedder", JsonValue::Str(emb.identity().to_string()));
    val.set_key("embedder_dims", JsonValue::Int(emb.dims() as i64));
    val.set_key(
        "backup_age_days",
        match age {
            Some(d) => JsonValue::Int(d as i64),
            None => JsonValue::Null,
        },
    );
    val.set_key("tool_ledger", JsonValue::Array(tool_ledger));
    if let Some(root) = project_root {
        val.set_key("project_root", JsonValue::Str(root.display().to_string()));
    }
    (0, format!("{}\n", val.to_json_string()), String::new())
}

fn cmd_view(home: &Path, args: &[String]) -> Result<String, (i32, String)> {
    let mut bind_addr = "127.0.0.1:4191".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" => bind_addr = next_arg(args, &mut i, "--bind")?,
            other => return Err((2, format!("unknown view arg '{other}'"))),
        }
    }
    let viewer = ViewerServer::bind(home.to_path_buf(), &bind_addr).map_err(|e| (1, e))?;
    let url = viewer.launch_url().map_err(|e| (1, e.to_string()))?;
    println!("mnema read-only viewer: {url}");
    let shutdown = Arc::new(AtomicBool::new(false));
    viewer.serve(shutdown).map_err(|e| (1, e.to_string()))?;
    Ok(String::new())
}

fn cmd_connect(home: &Path, args: &[String]) -> Result<String, (i32, String)> {
    let mut client = "claude".to_string();
    let mut read_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--client" => client = next_arg(args, &mut i, "--client")?,
            "--read-only" | "--readonly" => {
                read_only = true;
                i += 1;
            }
            other => return Err((2, format!("unknown connect arg '{other}'"))),
        }
    }
    let mut mcp_args = vec![
        JsonValue::Str("--home".to_string()),
        JsonValue::Str(home.display().to_string()),
    ];
    if read_only {
        mcp_args.push(JsonValue::Str("--read-only".to_string()));
    }
    let env_map: BTreeMap<String, JsonValue> = BTreeMap::from([(
        "MNEMA_HOME".to_string(),
        JsonValue::Str(home.display().to_string()),
    )]);
    let server_entry = JsonValue::object(vec![
        ("command", JsonValue::Str("mnema-mcp".to_string())),
        ("args", JsonValue::Array(mcp_args)),
        ("env", JsonValue::Object(env_map.into_iter().collect())),
    ]);
    let snippet = JsonValue::object(vec![
        ("client", JsonValue::Str(client)),
        (
            "mcpServers",
            JsonValue::object(vec![("mnema", server_entry)]),
        ),
    ]);
    Ok(format!("{}\n", snippet.to_json_pretty()))
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<String, (i32, String)> {
    let Some(val) = args.get(*idx + 1) else {
        return Err((2, format!("{flag} requires a value")));
    };
    *idx += 2;
    Ok(val.clone())
}

fn collect_positionals(args: &[String], cmd: &str) -> Result<Vec<String>, (i32, String)> {
    let mut pos = Vec::new();
    let mut after_dd = false;
    for arg in args {
        if after_dd {
            pos.push(arg.clone());
            continue;
        }
        match arg.as_str() {
            "--" => after_dd = true,
            "--json" => {}
            other if other.starts_with("--") => {
                return Err((2, format!("unknown {cmd} flag '{other}'")));
            }
            other => pos.push(other.to_string()),
        }
    }
    Ok(pos)
}

fn reject_flag_only_extras(args: &[String], cmd: &str) -> Result<(), (i32, String)> {
    for arg in args {
        match arg.as_str() {
            "--json" => {}
            other => return Err((2, format!("unknown {cmd} arg '{other}'"))),
        }
    }
    Ok(())
}
