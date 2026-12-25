//! Presence-gated 3-query deduplicated recall sync (`mnema recall-sync` / `mnema_recall_sync`).
//!
//! Implements Idea 1.14 with strict fail-closed invariants:
//! 1. **Zero auto-creation on read probes:** checks store file existence before opening
//!    anything; never creates `MNEMA_HOME`, `mnema.toml`, `state.snap`, `state.wal`,
//!    `store.lock`, or `embed_cache.wal` on read probes.
//! 2. **Three orthogonal queries:** intent text + headings, git-diff file stems + backtick
//!    code identifiers, and domain keywords (built by [`crate::recall_sync_query`]).
//! 3. **Signal floor (`>= 2` distinct non-ID terms):** strips stopwords and bare ticket IDs
//!    returning an explicit warning rather than noisy random hits when `< 2`.
//! 4. **Strict inactive filtering & workspace scoping:** excludes superseded, forgotten,
//!    expired, and tombstoned entries, prevents cross-project drowning, deduplicates by ULID
//!    merging `matched_by[]`, and bounds compact JSON to `<= 3 KiB` unless `verbose: true`.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::config::MnemaConfig;
use crate::mcp_format::{cap_chars, DEFAULT_COMPACT_MAX_BYTES};
use crate::project_root::{resolve_project_root, safe_cwd_project_root};
use crate::recall_live::detect_available_project_stores;
use crate::recall_sync_query::{
    build_orthogonal_queries_checked, collect_inactive_memory_ids, count_matching_inactive,
    derive_hit_title, memory_belongs_to_other_project, memory_matches_workspace, BuiltQueries,
};
use crate::search::SearchEngine;
use crate::store::MnemaStore;
use crate::tandem::project_slug;
use crate::types::{now_ms, RecallHit, RecallQuery, RecallStrategy, StoreSnapshot};
use crate::velum::compact::{shape_json_items, CompactConfig};
use crate::velum::json::JsonValue;
use crate::velum::privacy::PrivacyMode;

pub use crate::recall_sync_query::is_bare_tracking_id;

const RRF_K: f64 = 60.0;
const DEFAULT_TOP_K: usize = 4;

/// Parameters for executing a presence-gated 3-query recall sync.
#[derive(Debug, Clone)]
pub struct RecallSyncRequest {
    pub workspace: Option<PathBuf>,
    pub allow_home_root: bool,
    pub text: String,
    pub context_file: Option<PathBuf>,
    pub confine_context_to_workspace: bool,
    pub keywords: Vec<String>,
    pub room: Option<String>,
    pub top_k: usize,
    pub verbose: bool,
}

impl Default for RecallSyncRequest {
    fn default() -> Self {
        Self {
            workspace: None,
            allow_home_root: false,
            text: String::new(),
            context_file: None,
            confine_context_to_workspace: false,
            keywords: Vec::new(),
            room: None,
            top_k: DEFAULT_TOP_K,
            verbose: false,
        }
    }
}

/// Deduplicated hit merged across up to 3 orthogonal queries.
#[derive(Debug, Clone, PartialEq)]
pub struct RecallSyncHit {
    pub id: String,
    pub title: String,
    pub content: String,
    pub source_store: String,
    pub room: Option<String>,
    pub canonical_ref: Option<String>,
    pub matched_by: Vec<String>,
    pub score: f64,
}

impl RecallSyncHit {
    pub fn to_json(&self, max_content_chars: Option<usize>) -> JsonValue {
        let (content, clipped) = match max_content_chars {
            Some(cap) => cap_chars(&self.content, cap),
            None => (self.content.clone(), false),
        };
        let rounded = (self.score * 10_000.0).round() / 10_000.0;
        let mut fields = vec![
            ("id", JsonValue::Str(self.id.clone())),
            ("title", JsonValue::Str(self.title.clone())),
            ("content", JsonValue::Str(content)),
            ("source_store", JsonValue::Str(self.source_store.clone())),
            (
                "matched_by",
                JsonValue::Array(
                    self.matched_by
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            ),
            ("score", JsonValue::Float(rounded)),
        ];
        if clipped {
            fields.push(("truncated", JsonValue::Bool(true)));
        }
        if let Some(ref r) = self.room {
            fields.push(("room", JsonValue::Str(r.clone())));
        }
        if let Some(ref c) = self.canonical_ref {
            fields.push(("canonical_ref", JsonValue::Str(c.clone())));
        }
        JsonValue::object(fields)
    }
}

/// Structured envelope returned by `mnema recall-sync` and `mnema_recall_sync`.
#[derive(Debug, Clone)]
pub struct RecallSyncResult {
    pub active_tier: String,
    pub store_present: bool,
    pub workspace: Option<String>,
    pub semantic_query: String,
    pub subsystem_terms: Vec<String>,
    pub keywords: Vec<String>,
    pub distinct_non_id_terms: usize,
    pub filtered_inactive_count: usize,
    pub warning: Option<String>,
    pub hits: Vec<RecallSyncHit>,
}

impl RecallSyncResult {
    /// Serialize to compact JSON (`<= 3072` bytes when `verbose == false`, unclipped when `true`).
    pub fn to_json_string(&self, verbose: bool) -> String {
        let content_cap = if verbose { None } else { Some(260) };
        let items: Vec<JsonValue> = self.hits.iter().map(|h| h.to_json(content_cap)).collect();
        let queries_obj = JsonValue::object(vec![
            ("semantic", JsonValue::Str(self.semantic_query.clone())),
            (
                "subsystem_terms",
                JsonValue::Array(
                    self.subsystem_terms
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            ),
            (
                "keywords",
                JsonValue::Array(self.keywords.iter().cloned().map(JsonValue::Str).collect()),
            ),
        ]);
        let mut base = vec![
            ("schema_version", JsonValue::Int(1)),
            ("active_tier", JsonValue::Str(self.active_tier.clone())),
            ("store_present", JsonValue::Bool(self.store_present)),
            ("queries_executed", queries_obj),
            (
                "distinct_non_id_terms",
                JsonValue::Int(self.distinct_non_id_terms as i64),
            ),
            (
                "filtered_inactive_count",
                JsonValue::Int(self.filtered_inactive_count as i64),
            ),
        ];
        if let Some(ref ws) = self.workspace {
            base.push(("workspace", JsonValue::Str(ws.clone())));
        }
        if let Some(ref warn) = self.warning {
            base.push(("warning", JsonValue::Str(warn.clone())));
        }
        let cfg = if verbose {
            CompactConfig::verbose()
        } else {
            CompactConfig::compact(DEFAULT_COMPACT_MAX_BYTES)
        };
        shape_json_items(base, "hits", items, &cfg).serialized
    }
}

/// Returns `true` strictly if `home_dir` already holds a Mnema store or config on disk.
/// Never creates directories or files.
pub fn mnema_store_exists_on_disk(home_dir: &Path) -> bool {
    home_dir.is_dir()
        && (home_dir.join("state.snap").is_file()
            || home_dir.join("state.wal").is_file()
            || home_dir.join("mnema.toml").is_file())
}

/// Presence-gated standalone entrypoint for CLI `mnema recall-sync`.
/// Never creates `home_dir`, `mnema.toml`, `state.snap`, `state.wal`, or `embed_cache.wal`.
pub fn run_recall_sync_readonly(
    home_dir: &Path,
    project_cfg: Option<&Path>,
    req: &RecallSyncRequest,
) -> Result<RecallSyncResult, String> {
    let workspace = match req.workspace.as_deref() {
        Some(p) => resolve_project_root(Some(p), req.allow_home_root)?,
        None => safe_cwd_project_root(),
    };
    let store_present = mnema_store_exists_on_disk(home_dir);
    let sibling_stores = detect_available_project_stores(workspace.as_deref());
    let privacy_mode = MnemaConfig::load_home_readonly(home_dir, project_cfg)
        .map(|(c, _)| c.privacy_mode)
        .unwrap_or(PrivacyMode::Redact);
    let built = build_orthogonal_queries_checked(
        &req.text,
        req.context_file.as_deref(),
        &req.keywords,
        workspace.as_deref(),
        req.confine_context_to_workspace,
        privacy_mode,
    )?;

    if let Some(early) = check_presence_and_signal_floor(
        store_present,
        &sibling_stores,
        workspace.as_deref(),
        &built,
    ) {
        return Ok(early);
    }

    let (cfg, _) = MnemaConfig::load_home_readonly(home_dir, project_cfg)
        .map_err(|e| format!("config error: {e}"))?;
    let store = MnemaStore::open_readonly(home_dir)?;
    let mut search = SearchEngine::from_config_readonly(&cfg);
    execute_recall_sync_with_engine(
        &store.snapshot,
        &mut search,
        &cfg,
        req,
        workspace.as_deref(),
        store_present,
        &sibling_stores,
        built,
    )
}

/// Execute 3-query deduplicated recall sync against an already-loaded read-only or MCP
/// `StoreSnapshot` + `SearchEngine` (zero disk writes).
pub fn run_recall_sync_in_memory(
    snapshot: &StoreSnapshot,
    search: &mut SearchEngine,
    cfg: &MnemaConfig,
    req: &RecallSyncRequest,
) -> Result<RecallSyncResult, String> {
    let workspace = match req.workspace.as_deref() {
        Some(p) => resolve_project_root(Some(p), req.allow_home_root)?,
        None => safe_cwd_project_root(),
    };
    let store_present = mnema_store_exists_on_disk(&cfg.home_dir) || !snapshot.memories.is_empty();
    let sibling_stores = detect_available_project_stores(workspace.as_deref());
    let built = build_orthogonal_queries_checked(
        &req.text,
        req.context_file.as_deref(),
        &req.keywords,
        workspace.as_deref(),
        req.confine_context_to_workspace,
        cfg.privacy_mode,
    )?;

    if let Some(early) = check_presence_and_signal_floor(
        store_present,
        &sibling_stores,
        workspace.as_deref(),
        &built,
    ) {
        return Ok(early);
    }

    execute_recall_sync_with_engine(
        snapshot,
        search,
        cfg,
        req,
        workspace.as_deref(),
        store_present,
        &sibling_stores,
        built,
    )
}

fn check_presence_and_signal_floor(
    store_present: bool,
    sibling_stores: &[String],
    workspace: Option<&Path>,
    built: &BuiltQueries,
) -> Option<RecallSyncResult> {
    if !store_present && sibling_stores.is_empty() {
        return Some(RecallSyncResult {
            active_tier: "none".to_string(),
            store_present: false,
            workspace: workspace.map(|p| p.display().to_string()),
            semantic_query: built.semantic_query.clone(),
            subsystem_terms: built.subsystem_terms.clone(),
            keywords: built.keywords.clone(),
            distinct_non_id_terms: built.distinct_non_id_terms,
            filtered_inactive_count: 0,
            warning: Some(
                "No Mnema or sibling project stores found on disk (read-only probe; nothing created)."
                    .to_string(),
            ),
            hits: Vec::new(),
        });
    }
    if built.distinct_non_id_terms < 2 {
        return Some(RecallSyncResult {
            active_tier: if store_present { "mnema" } else { "sibling" }.to_string(),
            store_present,
            workspace: workspace.map(|p| p.display().to_string()),
            semantic_query: built.semantic_query.clone(),
            subsystem_terms: built.subsystem_terms.clone(),
            keywords: built.keywords.clone(),
            distinct_non_id_terms: built.distinct_non_id_terms,
            filtered_inactive_count: 0,
            warning: Some(format!(
                "Signal floor not met: found {} distinct non-ID term(s) after stripping stopwords and ticket IDs (minimum 2 required).",
                built.distinct_non_id_terms
            )),
            hits: Vec::new(),
        });
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn execute_recall_sync_with_engine(
    snapshot: &StoreSnapshot,
    search: &mut SearchEngine,
    cfg: &MnemaConfig,
    req: &RecallSyncRequest,
    workspace: Option<&Path>,
    store_present: bool,
    sibling_stores: &[String],
    built: BuiltQueries,
) -> Result<RecallSyncResult, String> {
    let now = now_ms();
    let inactive_ids = collect_inactive_memory_ids(snapshot, now);
    let filtered_inactive_count =
        count_matching_inactive(snapshot, &inactive_ids, &built.all_signal_terms);

    let ws_slug = workspace.map(project_slug);
    let mut exclude_ids: Vec<String> = inactive_ids.into_iter().collect();
    if req.room.is_none() {
        if let Some(ref slug) = ws_slug {
            for mem in snapshot.memories.values() {
                if memory_belongs_to_other_project(mem, slug) {
                    exclude_ids.push(mem.id.clone());
                }
            }
        }
    }

    let top_k = req.top_k.clamp(1, 50);
    let pull_limit = (top_k.saturating_mul(3)).max(12);
    let mut sources = Vec::new();
    if store_present {
        sources.push("memory".to_string());
    }
    for s in sibling_stores {
        if s == "relatum" || s == "libellus" {
            sources.push(s.clone());
        }
    }
    if sources.is_empty() {
        sources.push("memory".to_string());
    }

    let mut channels: Vec<(&'static str, String)> = Vec::new();
    if !built.semantic_query.trim().is_empty() {
        channels.push(("semantic", built.semantic_query.clone()));
    }
    if !built.subsystem_terms.is_empty() {
        channels.push(("subsystem_terms", built.subsystem_terms.join(" ")));
    }
    if !built.keywords.is_empty() {
        channels.push(("keywords", built.keywords.join(" ")));
    }

    let mut merged: HashMap<String, (RecallHit, Vec<String>, f64)> = HashMap::new();
    for (channel, q_text) in &channels {
        let q = RecallQuery {
            query: q_text.clone(),
            strategy: Some(RecallStrategy::Hybrid),
            sources: sources.clone(),
            room: req.room.clone(),
            limit: pull_limit,
            strict_floor: cfg.strict_floor,
            exclude_ids: exclude_ids.clone(),
            ..RecallQuery::default()
        };
        let outcome = search.recall_with_live(snapshot, cfg, &q, workspace, true);
        for (rank_idx, hit) in outcome.hits.into_iter().enumerate() {
            if hit.deprecated {
                continue;
            }
            let rrf_gain = 1.0 / (RRF_K + (rank_idx + 1) as f64);
            let entry = merged
                .entry(hit.id.clone())
                .or_insert_with(|| (hit.clone(), Vec::new(), 0.0));
            if !entry.1.iter().any(|c| c == channel) {
                entry.1.push((*channel).to_string());
            }
            entry.2 += rrf_gain;
        }
    }

    let mut ranked: Vec<RecallSyncHit> = merged
        .into_values()
        .map(|(hit, mut matched_by, mut rrf_score)| {
            matched_by.sort_by_key(|c| match c.as_str() {
                "semantic" => 0u8,
                "subsystem_terms" => 1,
                "keywords" => 2,
                _ => 3,
            });
            let agreement = 1.0 + 0.15 * (matched_by.len().saturating_sub(1) as f64);
            let ws_boost = match (&ws_slug, snapshot.memories.get(&hit.id)) {
                (Some(slug), Some(mem)) if memory_matches_workspace(mem, slug) => 1.25,
                (Some(slug), None)
                    if hit
                        .project
                        .as_deref()
                        .is_some_and(|p| p.eq_ignore_ascii_case(slug)) =>
                {
                    1.20
                }
                _ => 1.0,
            };
            rrf_score *= agreement * ws_boost;
            let norm_score = (rrf_score * RRF_K / 3.0).clamp(0.0, 1.0);
            RecallSyncHit {
                title: derive_hit_title(&hit.content),
                id: hit.id,
                content: hit.content,
                source_store: hit.source_store,
                room: hit.room,
                canonical_ref: hit.canonical_ref,
                matched_by,
                score: norm_score,
            }
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    ranked.truncate(top_k);

    let active_tier =
        if store_present && (!snapshot.memories.is_empty() || sibling_stores.is_empty()) {
            "mnema"
        } else if !sibling_stores.is_empty() {
            "sibling"
        } else {
            "mnema"
        };

    Ok(RecallSyncResult {
        active_tier: active_tier.to_string(),
        store_present,
        workspace: workspace.map(|p| p.display().to_string()),
        semantic_query: built.semantic_query,
        subsystem_terms: built.subsystem_terms,
        keywords: built.keywords,
        distinct_non_id_terms: built.distinct_non_id_terms,
        filtered_inactive_count,
        warning: None,
        hits: ranked,
    })
}
