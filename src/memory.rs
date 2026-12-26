//! Bitemporal memory operations, permanent rejected-value tombstones, P1 atomic links,
//! P3 read-only conflict candidate discovery, session policy auditing, and provenance.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use crate::config::MnemaConfig;
use crate::embedder::Embedder;
use crate::store::MnemaStore;
use crate::types::{
    now_ms, AuthorType, EdgeType, LinkInput, MemoryEdge, MemoryRecord, MemoryType, SourceType,
    StoreSnapshot, TimelineEvent, TombstoneRecord, TrustTier,
};
use crate::velum::crypto::{sha256_hex, uuid_v7};
use crate::velum::json::JsonValue;
use crate::velum::privacy::{redact, PrivacyMode};
use crate::velum::unicode::{tombstone_canonical, tombstone_hash};

/// Unified error type across Mnema domain operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryError {
    RejectedValue(String),
    PolicyDenied(String),
    NotFound(String),
    InvalidInput(String),
    Storage(String),
}

impl MemoryError {
    /// Suggested HTTP status code for HTTP / viewer handlers.
    pub fn http_status(&self) -> u16 {
        match self {
            Self::RejectedValue(_) => 409,
            Self::PolicyDenied(_) => 403,
            Self::NotFound(_) => 404,
            Self::InvalidInput(_) => 400,
            Self::Storage(_) => 500,
        }
    }
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RejectedValue(m) => write!(f, "rejected_value: {m}"),
            Self::PolicyDenied(m) => write!(f, "policy_denied: {m}"),
            Self::NotFound(m) => write!(f, "not_found: {m}"),
            Self::InvalidInput(m) => write!(f, "invalid_input: {m}"),
            Self::Storage(m) => write!(f, "storage_error: {m}"),
        }
    }
}

impl Error for MemoryError {}

/// Input payload for [`remember`].
#[derive(Debug, Clone, Default)]
pub struct RememberRequest {
    pub content: String,
    pub room: Option<String>,
    pub tags: Vec<String>,
    pub metadata: BTreeMap<String, String>,
    pub memory_type: Option<MemoryType>,
    pub importance: Option<f64>,
    pub pinned: bool,
    pub author: Option<String>,
    pub author_type: Option<AuthorType>,
    pub source: Option<String>,
    pub source_type: Option<SourceType>,
    pub trust_tier: Option<TrustTier>,
    pub valid_from_ms: Option<i64>,
    pub valid_until_ms: Option<i64>,
    pub external_ref: Option<String>,
    pub links: Vec<LinkInput>,
    pub session_id: Option<String>,
}

/// Partial update payload for [`update_memory`].
#[derive(Debug, Clone, Default)]
pub struct UpdateMemoryRequest {
    pub content: Option<String>,
    pub tags: Option<Vec<String>>,
    pub metadata: Option<BTreeMap<String, String>>,
    pub room: Option<Option<String>>,
    pub memory_type: Option<MemoryType>,
    pub importance: Option<f64>,
    pub pinned: Option<bool>,
    pub valid_from_ms: Option<i64>,
    pub valid_until_ms: Option<Option<i64>>,
    pub actor: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct SessionMetrics {
    recalled: bool,
    writes: Vec<String>,
    unlinked_writes: Vec<String>,
    supersedes: Vec<(String, String)>,
    contradiction_watermark: u64,
}

/// Tracks per-session recall/write telemetry for `[write_policy]` enforcement and `mnema_session_audit`.
#[derive(Debug, Clone, Default)]
pub struct SessionState {
    sessions: BTreeMap<String, SessionMetrics>,
}

impl SessionState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_recall(&mut self, session_id: &str) {
        let sid = session_id.trim();
        if sid.is_empty() {
            return;
        }
        self.sessions.entry(sid.to_string()).or_default().recalled = true;
    }

    pub fn has_recalled(&self, session_id: &str) -> bool {
        self.sessions
            .get(session_id.trim())
            .map(|m| m.recalled)
            .unwrap_or(false)
    }

    pub fn record_write(
        &mut self,
        session_id: &str,
        memory_id: &str,
        has_links: bool,
        superseded_targets: Vec<String>,
    ) {
        let sid = session_id.trim();
        if sid.is_empty() {
            return;
        }
        let entry = self.sessions.entry(sid.to_string()).or_default();
        entry.writes.push(memory_id.to_string());
        if !has_links {
            entry.unlinked_writes.push(memory_id.to_string());
        }
        for target in superseded_targets {
            entry.supersedes.push((memory_id.to_string(), target));
        }
    }

    pub fn session_writes(&self, session_id: &str) -> Vec<String> {
        self.sessions
            .get(session_id.trim())
            .map(|m| m.writes.clone())
            .unwrap_or_default()
    }

    pub fn unlinked_writes(&self, session_id: &str) -> Vec<String> {
        self.sessions
            .get(session_id.trim())
            .map(|m| m.unlinked_writes.clone())
            .unwrap_or_default()
    }

    pub fn session_supersedes(&self, session_id: &str) -> Vec<(String, String)> {
        self.sessions
            .get(session_id.trim())
            .map(|m| m.supersedes.clone())
            .unwrap_or_default()
    }

    pub fn set_contradiction_watermark(&mut self, session_id: &str, seq: u64) {
        let sid = session_id.trim();
        if sid.is_empty() {
            return;
        }
        self.sessions
            .entry(sid.to_string())
            .or_default()
            .contradiction_watermark = seq;
    }

    pub fn contradiction_watermark(&self, session_id: &str) -> u64 {
        self.sessions
            .get(session_id.trim())
            .map(|m| m.contradiction_watermark)
            .unwrap_or(0)
    }
}

/// Resolve an exact memory ID or unique prefix against `snapshot.memories`.
pub fn resolve_memory_id(
    snapshot: &StoreSnapshot,
    id_or_prefix: &str,
) -> Result<String, MemoryError> {
    let needle = id_or_prefix.trim();
    if needle.is_empty() {
        return Err(MemoryError::InvalidInput(
            "memory id cannot be empty".into(),
        ));
    }
    if snapshot.memories.contains_key(needle) {
        return Ok(needle.to_string());
    }
    let matches: Vec<&String> = snapshot
        .memories
        .keys()
        .filter(|k| k.starts_with(needle))
        .collect();
    match matches.len() {
        0 => Err(MemoryError::NotFound(format!("memory not found: {needle}"))),
        1 => Ok(matches[0].clone()),
        n => Err(MemoryError::InvalidInput(format!(
            "ambiguous memory id prefix '{needle}' matched {n} records"
        ))),
    }
}

/// Compute L2 cosine similarity between two embeddings. Returns `0.0` on empty/mismatched/zero vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Resolve a room name through `snapshot.room_aliases` with cycle protection.
pub fn resolve_room_name(snapshot: &StoreSnapshot, room: &str) -> String {
    let mut current = room.trim().to_string();
    let mut seen = BTreeSet::new();
    while let Some(next) = snapshot.room_aliases.get(&current) {
        if !seen.insert(current.clone()) {
            break;
        }
        current = next.clone();
    }
    current
}

/// Append a sequenced timeline event to `snapshot.timeline`.
pub fn push_timeline_event(
    snapshot: &mut StoreSnapshot,
    kind: &str,
    target_id: &str,
    actor: &str,
    detail: String,
) -> TimelineEvent {
    let seq = snapshot.next_seq;
    snapshot.next_seq = snapshot.next_seq.saturating_add(1);
    let ev = TimelineEvent {
        seq,
        ts_ms: now_ms(),
        kind: kind.to_string(),
        target_id: target_id.to_string(),
        actor: actor.to_string(),
        detail,
    };
    snapshot.timeline.push(ev.clone());
    ev
}

fn ensure_writable(store: &MnemaStore) -> Result<(), MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    Ok(())
}

fn clean_tags(tags: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for t in tags {
        let trimmed = t.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn room_allowed(allowed: &[String], candidate: &str) -> bool {
    for pattern in allowed {
        let pat = pattern.trim();
        if pat == "*" || pat == candidate {
            return true;
        }
        if let Some(prefix) = pat.strip_suffix('*') {
            if candidate.starts_with(prefix) {
                return true;
            }
        }
    }
    false
}

fn enforce_write_policy(
    cfg: &MnemaConfig,
    session: &SessionState,
    req: &RememberRequest,
    resolved_room: Option<&str>,
    cleaned_tags: &[String],
) -> Result<(), MemoryError> {
    let policy = &cfg.write_policy;

    if policy.require_room {
        let has_room = resolved_room.map(|r| !r.is_empty()).unwrap_or(false);
        if !has_room {
            return Err(MemoryError::PolicyDenied(
                "write_policy: room is required".into(),
            ));
        }
    }

    if !policy.allowed_rooms.is_empty() {
        let Some(room) = resolved_room else {
            return Err(MemoryError::PolicyDenied(
                "write_policy: room must be in allowed_rooms".into(),
            ));
        };
        let raw_ok = req
            .room
            .as_deref()
            .map(|raw| room_allowed(&policy.allowed_rooms, raw.trim()))
            .unwrap_or(false);
        if !raw_ok && !room_allowed(&policy.allowed_rooms, room) {
            return Err(MemoryError::PolicyDenied(format!(
                "write_policy: room '{room}' is not in allowed_rooms"
            )));
        }
    }

    if policy.require_author {
        let ok = req
            .author
            .as_deref()
            .map(|a| !a.trim().is_empty())
            .unwrap_or(false);
        if !ok {
            return Err(MemoryError::PolicyDenied(
                "write_policy: author is required".into(),
            ));
        }
    }

    if policy.require_author_type && req.author_type.is_none() {
        return Err(MemoryError::PolicyDenied(
            "write_policy: author_type is required".into(),
        ));
    }

    if policy.require_source {
        let ok = req
            .source
            .as_deref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        if !ok {
            return Err(MemoryError::PolicyDenied(
                "write_policy: source is required".into(),
            ));
        }
    }

    if policy.require_type && req.memory_type.is_none() {
        return Err(MemoryError::PolicyDenied(
            "write_policy: memory_type is required".into(),
        ));
    }

    for req_tag in &policy.required_tags {
        let wanted = req_tag.trim();
        if wanted.is_empty() {
            continue;
        }
        let present = cleaned_tags.iter().any(|t| t.eq_ignore_ascii_case(wanted));
        if !present {
            return Err(MemoryError::PolicyDenied(format!(
                "write_policy: required tag '{wanted}' is missing"
            )));
        }
    }

    if policy.require_links && req.links.is_empty() {
        return Err(MemoryError::PolicyDenied(
            "write_policy: at least one link is required".into(),
        ));
    }

    if policy.require_prior_recall_in_session {
        let recalled = req
            .session_id
            .as_deref()
            .map(|sid| session.has_recalled(sid))
            .unwrap_or(false);
        if !recalled {
            return Err(MemoryError::PolicyDenied(
                "write_policy: prior recall in session is required before writing".into(),
            ));
        }
    }

    Ok(())
}

/// Parse inline `^<uuid-or-prefix>` references from content.
/// MUST ONLY be invoked when `cfg.write_safety.content_edges == true`.
fn extract_inline_supersede_refs(snapshot: &StoreSnapshot, content: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = content.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'^' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() {
                let b = bytes[end];
                if b.is_ascii_hexdigit() || b == b'-' {
                    end += 1;
                } else {
                    break;
                }
            }
            if end - start >= 8 {
                let token = &content[start..end];
                if let Ok(resolved) = resolve_memory_id(snapshot, token) {
                    if !out.contains(&resolved) {
                        out.push(resolved);
                    }
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

pub(crate) fn add_edge_if_absent(
    snapshot: &mut StoreSnapshot,
    source_id: &str,
    target_id: &str,
    edge_type: EdgeType,
    weight: f64,
    now: i64,
    context: Option<String>,
) -> (MemoryEdge, bool) {
    if let Some(existing) = snapshot
        .memory_edges
        .iter()
        .find(|e| e.source_id == source_id && e.target_id == target_id && e.edge_type == edge_type)
    {
        return (existing.clone(), false);
    }
    let edge = MemoryEdge {
        id: uuid_v7(),
        source_id: source_id.to_string(),
        target_id: target_id.to_string(),
        edge_type,
        weight,
        created_at_ms: now,
        context,
    };
    snapshot.memory_edges.push(edge.clone());
    (edge, true)
}

pub(crate) fn should_add_inverse_referenced_by(edge_type: EdgeType) -> bool {
    matches!(
        edge_type,
        EdgeType::Supersedes
            | EdgeType::Refines
            | EdgeType::Supports
            | EdgeType::RelatedTo
            | EdgeType::DerivedFrom
    )
}

/// Scan and redact a single user-supplied string field under `mode`.
/// Fails closed in [`PrivacyMode::Strict`] or when the privacy scanner reports an error.
pub(crate) fn redact_field(
    value: &str,
    mode: PrivacyMode,
    field_name: &str,
) -> Result<String, MemoryError> {
    if mode == PrivacyMode::Off || value.is_empty() {
        return Ok(value.to_string());
    }
    let red = redact(value, mode).map_err(|e| {
        MemoryError::PolicyDenied(format!("privacy scan failed for {field_name}: {e}"))
    })?;
    if red.rejected {
        return Err(MemoryError::PolicyDenied(format!(
            "privacy_strict_rejected: secrets detected in {field_name}"
        )));
    }
    Ok(red.text)
}

/// Scan and redact every tag before deduplication.
pub(crate) fn redact_tags(tags: &[String], mode: PrivacyMode) -> Result<Vec<String>, MemoryError> {
    let mut out = Vec::with_capacity(tags.len());
    for tag in tags {
        out.push(redact_field(tag, mode, "tags")?);
    }
    Ok(out)
}

/// Scan and redact every key/value pair in a metadata map, including context-key assignments
/// (`key=value`) so secrets placed under sensitive keys (e.g. `api_key`, `password`) are caught.
pub(crate) fn redact_metadata_map(
    meta: BTreeMap<String, String>,
    mode: PrivacyMode,
) -> Result<BTreeMap<String, String>, MemoryError> {
    if mode == PrivacyMode::Off || meta.is_empty() {
        return Ok(meta);
    }
    let mut out = BTreeMap::new();
    for (k, v) in meta {
        let k_red = redact_field(&k, mode, "metadata")?;
        let mut v_red = redact_field(&v, mode, "metadata")?;
        if !k_red.is_empty() && !v_red.is_empty() {
            let pair = format!("{k_red}={v_red}");
            let combined = redact(&pair, mode).map_err(|e| {
                MemoryError::PolicyDenied(format!("privacy scan failed for metadata: {e}"))
            })?;
            if combined.rejected {
                return Err(MemoryError::PolicyDenied(
                    "privacy_strict_rejected: secrets detected in metadata".into(),
                ));
            }
            if !combined.findings.is_empty() {
                if let Some((_, rhs)) = combined.text.split_once('=') {
                    v_red = rhs.to_string();
                } else {
                    v_red = combined.text;
                }
            }
        }
        out.insert(k_red, v_red);
    }
    Ok(out)
}

fn is_tombstone_edge_punct(c: char) -> bool {
    c.is_whitespace()
        || c.is_ascii_punctuation()
        || matches!(
            c,
            '\u{3002}'
                | '\u{FF0E}'
                | '\u{FF01}'
                | '\u{FF1F}'
                | '\u{FF0C}'
                | '\u{FF1B}'
                | '\u{FF1A}'
                | '\u{3001}'
                | '\u{2018}'
                | '\u{2019}'
                | '\u{201C}'
                | '\u{201D}'
                | '\u{2026}'
                | '\u{2013}'
                | '\u{2014}'
                | '\u{00AB}'
                | '\u{00BB}'
        )
}

/// Mnema-level canonical tombstone form: applies Velum's NFKC + invisible-strip + casefold
/// normalization, then strips leading/trailing ASCII and Unicode punctuation & whitespace
/// so wrapping quotes or trailing punctuation (`.`, `,`, `"`, `!`, `?`, etc.) cannot bypass
/// a rejected-value tombstone.
pub fn mnema_tombstone_canonical(input: &str) -> String {
    let base = tombstone_canonical(input);
    let trimmed = base.trim_matches(is_tombstone_edge_punct);
    if trimmed.is_empty() {
        base
    } else {
        trimmed.to_string()
    }
}

/// SHA-256 hex digest of [`mnema_tombstone_canonical`].
pub fn mnema_tombstone_hash(input: &str) -> String {
    sha256_hex(mnema_tombstone_canonical(input).as_bytes())
}

pub(crate) fn is_tombstoned_content(store: &StoreSnapshot, content: &str) -> bool {
    let mh = mnema_tombstone_hash(content);
    if store.tombstones.contains_key(&mh) {
        return true;
    }
    let legacy = tombstone_hash(content);
    store.tombstones.contains_key(&legacy)
}

pub(crate) fn deprecate_target_preserving_valid_until(
    target: &mut MemoryRecord,
    reason: String,
    now: i64,
) {
    // Keep deprecation strictly after creation so bitemporal `at_ms = created_at_ms`
    // queries remain deterministic even when remember + forget occur in the same ms.
    let eff_now = now.max(target.created_at_ms.saturating_add(1));
    if !target.deprecated {
        target.deprecated = true;
        target.deprecate_reason = Some(reason);
        target.deprecated_at_ms = Some(eff_now);
        if !target.caller_valid_until_set {
            target.valid_until_ms = Some(eff_now);
        }
    } else {
        // Already deprecated (e.g. superseded): never re-stamp deprecated_at_ms or valid_until_ms!
        if target.deprecated_at_ms.is_none() {
            target.deprecated_at_ms = Some(eff_now);
        }
        if !target.caller_valid_until_set && target.valid_until_ms.is_none() {
            target.valid_until_ms = target.deprecated_at_ms;
        }
    }
    target.updated_at_ms = eff_now;
}

/// Store a new bitemporal memory with privacy redaction, tombstone enforcement, native `[write_policy]`,
/// fail-closed `[write]` safety switches, and P1 atomic links in a single WAL commit.
pub fn remember(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    embedder: &dyn Embedder,
    session: &mut SessionState,
    req: RememberRequest,
) -> Result<MemoryRecord, MemoryError> {
    ensure_writable(store)?;

    if req.content.trim().is_empty() {
        return Err(MemoryError::InvalidInput(
            "memory content cannot be empty".into(),
        ));
    }

    // 1. Privacy redaction across ALL user-supplied fields (fail closed on Strict or DoS budget error).
    let content = redact_field(&req.content, cfg.privacy_mode, "memory content")?;
    let redacted_tags = redact_tags(&req.tags, cfg.privacy_mode)?;
    let redacted_metadata = redact_metadata_map(req.metadata.clone(), cfg.privacy_mode)?;
    let redacted_room_raw = match req.room.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(r) => Some(redact_field(r, cfg.privacy_mode, "room")?),
        None => None,
    };
    let redacted_external_ref = match req.external_ref.as_deref() {
        Some(er) => Some(redact_field(er, cfg.privacy_mode, "external_ref")?),
        None => None,
    };
    let redacted_source = match req.source.as_deref() {
        Some(s) => Some(redact_field(s, cfg.privacy_mode, "source")?),
        None => None,
    };
    let redacted_author = match req.author.as_deref() {
        Some(a) => Some(redact_field(a, cfg.privacy_mode, "author")?),
        None => None,
    };

    // 2. Permanent Rejected-Value Tombstone check (NFKC + invisible-stripped + edge punctuation).
    if is_tombstoned_content(&store.snapshot, &content) {
        return Err(MemoryError::RejectedValue("409 rejected_value".into()));
    }

    // 3. Resolve room alias & clean tags, then enforce global-only `[write_policy]`.
    let resolved_room = redacted_room_raw
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|r| resolve_room_name(&store.snapshot, r));
    let tags = clean_tags(&redacted_tags);
    enforce_write_policy(cfg, session, &req, resolved_room.as_deref(), &tags)?;

    // 4. Validate bitemporal interval.
    let now = now_ms();
    let valid_from_ms = req.valid_from_ms.unwrap_or(now);
    let caller_valid_until_set = req.valid_until_ms.is_some();
    if let Some(vu) = req.valid_until_ms {
        if vu < valid_from_ms {
            return Err(MemoryError::InvalidInput(
                "valid_until_ms cannot precede valid_from_ms".into(),
            ));
        }
    }

    // 5. Generate ID & validate ALL P1 atomic links BEFORE any store mutation!
    let new_id = uuid_v7();
    let mut resolved_links: Vec<(String, EdgeType)> = Vec::new();
    for link in &req.links {
        if matches!(
            link.edge_type,
            EdgeType::ReferencesDoc | EdgeType::ReferencesGraph
        ) {
            return Err(MemoryError::InvalidInput(
                "memory links must target memories; use link_doc or link_atlas for doc/graph edges"
                    .into(),
            ));
        }
        let trimmed = link.target.trim();
        if trimmed == new_id || trimmed.eq_ignore_ascii_case("self") {
            return Err(MemoryError::InvalidInput(
                "self-loop link is not allowed".into(),
            ));
        }
        let target_id = resolve_memory_id(&store.snapshot, trimmed)?;
        if target_id == new_id {
            return Err(MemoryError::InvalidInput(
                "self-loop link is not allowed".into(),
            ));
        }
        if !resolved_links
            .iter()
            .any(|(t, et)| *t == target_id && *et == link.edge_type)
        {
            resolved_links.push((target_id, link.edge_type));
        }
    }

    // Inline `^<uuid>` content edges ONLY when `cfg.write_safety.content_edges == true`!
    if cfg.write_safety.content_edges {
        for inline_target in extract_inline_supersede_refs(&store.snapshot, &content) {
            if inline_target != new_id
                && !resolved_links
                    .iter()
                    .any(|(t, et)| *t == inline_target && *et == EdgeType::Supersedes)
            {
                resolved_links.push((inline_target, EdgeType::Supersedes));
            }
        }
    }

    // 6. Compute embedding outside snapshot mutation.
    let embedding = embedder
        .embed(&content)
        .map_err(|e| MemoryError::Storage(format!("embedding failed: {e}")))?;

    // 7. Fail-closed near-duplicate dedup: ONLY when `cfg.write_safety.dedup == true`!
    if cfg.write_safety.dedup {
        let mut best_dup: Option<(String, f64)> = None;
        for (id, mem) in &store.snapshot.memories {
            if mem.deprecated || mem.room != resolved_room {
                continue;
            }
            if let Some(ref existing_emb) = mem.embedding {
                let sim = cosine_similarity(&embedding, existing_emb);
                if sim >= 0.95 {
                    let replace = match &best_dup {
                        Some((_, best_sim)) => sim > *best_sim,
                        None => true,
                    };
                    if replace {
                        best_dup = Some((id.clone(), sim));
                    }
                }
            }
        }
        if let Some((dup_id, _)) = best_dup {
            if let Some(existing) = store.snapshot.memories.get_mut(&dup_id) {
                existing.access_count = existing.access_count.saturating_add(1);
                existing.last_accessed_ms = now;
                let updated = existing.clone();
                let payload = JsonValue::object(vec![
                    ("dedup_hit_id", JsonValue::Str(dup_id)),
                    ("access_count", JsonValue::Int(updated.access_count as i64)),
                ]);
                store
                    .commit_frame("remember_dedup_hit", &payload)
                    .map_err(MemoryError::Storage)?;
                return Ok(updated);
            }
        }
    }

    // 8. Fail-closed auto-linking: ONLY when `cfg.write_safety.auto_link == true`!
    let mut auto_links: Vec<(String, f64)> = Vec::new();
    if cfg.write_safety.auto_link {
        for (id, mem) in &store.snapshot.memories {
            if mem.deprecated {
                continue;
            }
            if let Some(ref existing_emb) = mem.embedding {
                let sim = cosine_similarity(&embedding, existing_emb);
                if sim >= 0.78 {
                    auto_links.push((id.clone(), sim));
                }
            }
        }
        auto_links.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        auto_links.truncate(3);
    }

    // 9. Construct record and apply atomic mutation (snapshot rollback on WAL commit failure).
    let author_type = req.author_type.unwrap_or(AuthorType::Human);
    let default_trust = match author_type {
        AuthorType::Agent => TrustTier::Observed,
        AuthorType::Human | AuthorType::System => TrustTier::Direct,
    };
    let record = MemoryRecord {
        id: new_id.clone(),
        content: content.clone(),
        tags,
        metadata: redacted_metadata,
        created_at_ms: now,
        updated_at_ms: now,
        access_count: 0,
        recall_count: 0,
        last_accessed_ms: now,
        deprecated: false,
        deprecate_reason: None,
        deprecated_at_ms: None,
        valid_from_ms,
        valid_until_ms: req.valid_until_ms,
        caller_valid_until_set,
        memory_type: req.memory_type.unwrap_or(MemoryType::Note),
        importance: req.importance.unwrap_or(0.5).clamp(0.0, 1.0),
        pinned: req.pinned,
        room: resolved_room,
        slug: None,
        source: redacted_source,
        source_type: req.source_type.unwrap_or(SourceType::Manual),
        author: redacted_author.clone(),
        author_type,
        trust_tier: req.trust_tier.unwrap_or(default_trust),
        source_hash: sha256_hex(content.as_bytes()),
        external_ref: redacted_external_ref,
        embedding: Some(embedding),
    };

    let backup_snapshot = store.snapshot.clone();
    let actor = redacted_author.as_deref().unwrap_or("system");

    store
        .snapshot
        .memories
        .insert(new_id.clone(), record.clone());

    let mut superseded_ids = Vec::new();
    let mut created_edge_ids = Vec::new();

    for (target_id, edge_type) in &resolved_links {
        let (edge, created) = add_edge_if_absent(
            &mut store.snapshot,
            &new_id,
            target_id,
            *edge_type,
            1.0,
            now,
            None,
        );
        if created {
            created_edge_ids.push(edge.id.clone());
        }
        if *edge_type == EdgeType::Contradicts && created {
            push_timeline_event(
                &mut store.snapshot,
                "contradiction",
                &edge.id,
                actor,
                format!("{} contradicts {}", new_id, target_id),
            );
        }
        if should_add_inverse_referenced_by(*edge_type) {
            let _ = add_edge_if_absent(
                &mut store.snapshot,
                target_id,
                &new_id,
                EdgeType::ReferencedBy,
                1.0,
                now,
                None,
            );
        }
        if *edge_type == EdgeType::Supersedes {
            if let Some(target) = store.snapshot.memories.get_mut(target_id) {
                deprecate_target_preserving_valid_until(
                    target,
                    format!("superseded by {new_id}"),
                    now,
                );
                superseded_ids.push(target_id.clone());
            }
        }
    }

    for (target_id, sim) in &auto_links {
        if !resolved_links
            .iter()
            .any(|(t, et)| t == target_id && *et == EdgeType::RelatedTo)
        {
            let (edge, created) = add_edge_if_absent(
                &mut store.snapshot,
                &new_id,
                target_id,
                EdgeType::RelatedTo,
                *sim,
                now,
                Some("auto_link".to_string()),
            );
            if created {
                created_edge_ids.push(edge.id);
            }
        }
    }

    push_timeline_event(
        &mut store.snapshot,
        "remember",
        &new_id,
        actor,
        format!(
            "stored memory with {} explicit link(s)",
            resolved_links.len()
        ),
    );

    let payload = JsonValue::object(vec![
        ("id", JsonValue::Str(new_id.clone())),
        ("link_count", JsonValue::Int(resolved_links.len() as i64)),
        (
            "created_edge_ids",
            JsonValue::Array(created_edge_ids.into_iter().map(JsonValue::Str).collect()),
        ),
        (
            "superseded_ids",
            JsonValue::Array(superseded_ids.iter().cloned().map(JsonValue::Str).collect()),
        ),
    ]);

    if let Err(err) = store.commit_frame("remember", &payload) {
        store.snapshot = backup_snapshot;
        return Err(MemoryError::Storage(err));
    }

    if let Some(sid) = req.session_id.as_deref() {
        let has_links = !resolved_links.is_empty() || !auto_links.is_empty();
        session.record_write(sid, &new_id, has_links, superseded_ids);
    }

    Ok(record)
}

/// Fetch a single memory record by exact ID or unique prefix.
pub fn get_memory(store: &StoreSnapshot, id_or_prefix: &str) -> Result<MemoryRecord, MemoryError> {
    let id = resolve_memory_id(store, id_or_prefix)?;
    store
        .memories
        .get(&id)
        .cloned()
        .ok_or_else(|| MemoryError::NotFound(format!("memory not found: {id}")))
}

/// List memories filtered by optional room, tag, deprecation flag, newest-first.
pub fn list_memories(
    store: &StoreSnapshot,
    room: Option<&str>,
    tag: Option<&str>,
    include_deprecated: bool,
    limit: usize,
) -> Vec<MemoryRecord> {
    let resolved_room = room
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|r| resolve_room_name(store, r));
    let wanted_tag = tag.map(str::trim).filter(|s| !s.is_empty());

    let mut out: Vec<MemoryRecord> = store
        .memories
        .values()
        .filter(|m| {
            if !include_deprecated && m.deprecated {
                return false;
            }
            if let Some(ref r) = resolved_room {
                if m.room.as_deref() != Some(r.as_str()) {
                    return false;
                }
            }
            if let Some(t) = wanted_tag {
                if !m.tags.iter().any(|mt| mt.eq_ignore_ascii_case(t)) {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();

    out.sort_by(|a, b| {
        b.created_at_ms
            .cmp(&a.created_at_ms)
            .then_with(|| b.id.cmp(&a.id))
    });
    if limit > 0 {
        out.truncate(limit);
    }
    out
}

/// Update an existing memory, re-checking privacy redaction and rejected-value tombstones if content changes.
///
/// When `req.content` is provided, history is preserved: the old record stays intact and is
/// deprecated (`superseded by <new_id>`), while a new record linked via `EdgeType::Supersedes`
/// carries the updated text. Past-time (`at`) queries, provenance, and timeline keep the old text.
pub fn update_memory(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    embedder: &dyn Embedder,
    id_or_prefix: &str,
    req: UpdateMemoryRequest,
) -> Result<MemoryRecord, MemoryError> {
    ensure_writable(store)?;
    let id = resolve_memory_id(&store.snapshot, id_or_prefix)?;

    let mut new_content_and_emb: Option<(String, Vec<f32>)> = None;
    if let Some(raw_content) = req.content {
        if raw_content.trim().is_empty() {
            return Err(MemoryError::InvalidInput(
                "memory content cannot be empty".into(),
            ));
        }
        let red = redact(&raw_content, cfg.privacy_mode)
            .map_err(|e| MemoryError::PolicyDenied(format!("privacy scan failed: {e}")))?;
        if red.rejected {
            return Err(MemoryError::PolicyDenied(
                "privacy_strict_rejected: secrets detected in updated content".into(),
            ));
        }
        if is_tombstoned_content(&store.snapshot, &red.text) {
            return Err(MemoryError::RejectedValue("409 rejected_value".into()));
        }
        let emb = embedder
            .embed(&red.text)
            .map_err(|e| MemoryError::Storage(format!("embedding failed: {e}")))?;
        new_content_and_emb = Some((red.text, emb));
    }

    let redacted_tags_opt = match req.tags {
        Some(t) => Some(redact_tags(&t, cfg.privacy_mode)?),
        None => None,
    };
    let redacted_meta_opt = match req.metadata {
        Some(m) => Some(redact_metadata_map(m, cfg.privacy_mode)?),
        None => None,
    };
    let redacted_actor = match req.actor {
        Some(a) => Some(redact_field(&a, cfg.privacy_mode, "actor")?),
        None => None,
    };
    let resolved_room_opt = match req.room {
        None => None,
        Some(None) => Some(None),
        Some(Some(r)) => {
            let trimmed = r.trim();
            if trimmed.is_empty() {
                Some(None)
            } else {
                let red_r = redact_field(trimmed, cfg.privacy_mode, "room")?;
                let resolved = resolve_room_name(&store.snapshot, red_r.trim());
                Some((!resolved.is_empty()).then_some(resolved))
            }
        }
    };

    let now = now_ms();
    let actor = redacted_actor.as_deref().unwrap_or("system");
    let backup = store.snapshot.clone();

    if let Some((new_text, new_emb)) = new_content_and_emb {
        // Content update supersedes: preserve old record & text intact for bitemporal history!
        let old_snapshot = store
            .snapshot
            .memories
            .get(&id)
            .cloned()
            .ok_or_else(|| MemoryError::NotFound(format!("memory not found: {id}")))?;
        let eff_now = now.max(old_snapshot.created_at_ms.saturating_add(1));

        let next_valid_from = req.valid_from_ms.unwrap_or(eff_now);
        let (next_valid_until, next_caller_vu) = match req.valid_until_ms {
            Some(v) => (v, v.is_some()),
            None => (
                if old_snapshot.caller_valid_until_set {
                    old_snapshot.valid_until_ms
                } else {
                    None
                },
                old_snapshot.caller_valid_until_set,
            ),
        };
        if let Some(vu) = next_valid_until {
            if vu < next_valid_from {
                return Err(MemoryError::InvalidInput(
                    "valid_until_ms cannot precede valid_from_ms".into(),
                ));
            }
        }

        let new_id = uuid_v7();
        let new_rec = MemoryRecord {
            id: new_id.clone(),
            content: new_text.clone(),
            tags: redacted_tags_opt
                .map(|t| clean_tags(&t))
                .unwrap_or(old_snapshot.tags),
            metadata: redacted_meta_opt.unwrap_or(old_snapshot.metadata),
            created_at_ms: eff_now,
            updated_at_ms: eff_now,
            access_count: 0,
            recall_count: 0,
            last_accessed_ms: eff_now,
            deprecated: false,
            deprecate_reason: None,
            deprecated_at_ms: None,
            valid_from_ms: next_valid_from,
            valid_until_ms: next_valid_until,
            caller_valid_until_set: next_caller_vu,
            memory_type: req.memory_type.unwrap_or(old_snapshot.memory_type),
            importance: req
                .importance
                .map(|v| v.clamp(0.0, 1.0))
                .unwrap_or(old_snapshot.importance),
            pinned: req.pinned.unwrap_or(old_snapshot.pinned),
            room: resolved_room_opt.unwrap_or(old_snapshot.room),
            slug: None,
            source: old_snapshot.source,
            source_type: old_snapshot.source_type,
            author: redacted_actor.clone().or(old_snapshot.author),
            author_type: old_snapshot.author_type,
            trust_tier: old_snapshot.trust_tier,
            source_hash: sha256_hex(new_text.as_bytes()),
            external_ref: old_snapshot.external_ref,
            embedding: Some(new_emb),
        };

        if let Some(old_mem) = store.snapshot.memories.get_mut(&id) {
            deprecate_target_preserving_valid_until(
                old_mem,
                format!("superseded by {new_id}"),
                eff_now,
            );
        }
        store
            .snapshot
            .memories
            .insert(new_id.clone(), new_rec.clone());
        let _ = add_edge_if_absent(
            &mut store.snapshot,
            &new_id,
            &id,
            EdgeType::Supersedes,
            1.0,
            eff_now,
            Some("updated memory".to_string()),
        );
        let _ = add_edge_if_absent(
            &mut store.snapshot,
            &id,
            &new_id,
            EdgeType::ReferencedBy,
            1.0,
            eff_now,
            Some("superseded by update".to_string()),
        );
        push_timeline_event(
            &mut store.snapshot,
            "update_memory",
            &new_id,
            actor,
            format!("superseded {id} with updated content"),
        );
        push_timeline_event(
            &mut store.snapshot,
            "superseded",
            &id,
            actor,
            format!("superseded by {new_id} via update"),
        );

        let payload = JsonValue::object(vec![
            ("id", JsonValue::Str(new_id)),
            ("superseded_id", JsonValue::Str(id)),
        ]);
        if let Err(err) = store.commit_frame("update_memory", &payload) {
            store.snapshot = backup;
            return Err(MemoryError::Storage(err));
        }
        return Ok(new_rec);
    }

    // Metadata-only update (content unchanged): apply in-place.
    let updated = {
        let mem = store
            .snapshot
            .memories
            .get_mut(&id)
            .ok_or_else(|| MemoryError::NotFound(format!("memory not found: {id}")))?;

        let next_valid_from = req.valid_from_ms.unwrap_or(mem.valid_from_ms);
        let next_valid_until = match req.valid_until_ms {
            Some(v) => v,
            None => mem.valid_until_ms,
        };
        if let Some(vu) = next_valid_until {
            if vu < next_valid_from {
                return Err(MemoryError::InvalidInput(
                    "valid_until_ms cannot precede valid_from_ms".into(),
                ));
            }
        }

        if let Some(tags) = redacted_tags_opt {
            mem.tags = clean_tags(&tags);
        }
        if let Some(meta) = redacted_meta_opt {
            mem.metadata = meta;
        }
        if let Some(room) = resolved_room_opt {
            mem.room = room;
        }
        if let Some(mt) = req.memory_type {
            mem.memory_type = mt;
        }
        if let Some(imp) = req.importance {
            mem.importance = imp.clamp(0.0, 1.0);
        }
        if let Some(pinned) = req.pinned {
            mem.pinned = pinned;
        }
        if let Some(vf) = req.valid_from_ms {
            mem.valid_from_ms = vf;
        }
        if let Some(vu_opt) = req.valid_until_ms {
            mem.valid_until_ms = vu_opt;
            mem.caller_valid_until_set = vu_opt.is_some();
        }
        mem.updated_at_ms = now;
        mem.clone()
    };

    push_timeline_event(
        &mut store.snapshot,
        "update_memory",
        &id,
        actor,
        "updated memory metadata".into(),
    );

    let payload = JsonValue::object(vec![("id", JsonValue::Str(id))]);
    if let Err(err) = store.commit_frame("update_memory", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(updated)
}

fn safe_tombstone_preview(raw: &str, privacy_mode: PrivacyMode) -> Result<String, MemoryError> {
    // Redact FULL raw text BEFORE lowercasing or 120-char truncation so secrets spanning
    // char 120 or requiring case preservation (e.g. AKIA...) are always caught.
    let redacted_raw = redact_field(raw, privacy_mode, "tombstone canonical_preview")?;
    let canon = mnema_tombstone_canonical(&redacted_raw);
    let redacted_canon = redact_field(&canon, privacy_mode, "tombstone canonical_preview")?;
    Ok(redacted_canon.chars().take(120).collect())
}

/// Deprecate/forget a memory and optionally create a permanent NFKC + invisible-stripped tombstone
/// that survives Dream Phase 6 pruning.
pub fn forget_memory(
    store: &mut MnemaStore,
    id_or_prefix: &str,
    tombstone: bool,
    reason: &str,
    actor: Option<&str>,
) -> Result<MemoryRecord, MemoryError> {
    forget_memory_with_privacy(
        store,
        id_or_prefix,
        tombstone,
        reason,
        actor,
        PrivacyMode::Redact,
    )
}

/// Privacy-aware [`forget_memory`] scanning `reason`, `actor`, and `canonical_preview`.
pub fn forget_memory_with_privacy(
    store: &mut MnemaStore,
    id_or_prefix: &str,
    tombstone: bool,
    reason: &str,
    actor: Option<&str>,
    privacy_mode: PrivacyMode,
) -> Result<MemoryRecord, MemoryError> {
    ensure_writable(store)?;
    let clean_reason = redact_field(reason, privacy_mode, "forget reason")?;
    let clean_actor = redact_field(actor.unwrap_or("system"), privacy_mode, "actor")?;
    let id = resolve_memory_id(&store.snapshot, id_or_prefix)?;
    let now = now_ms();
    let actor_str = clean_actor.as_str();
    let preview_opt = if tombstone {
        let content_for_preview = store
            .snapshot
            .memories
            .get(&id)
            .ok_or_else(|| MemoryError::NotFound(format!("memory not found: {id}")))?
            .content
            .clone();
        Some(safe_tombstone_preview(&content_for_preview, privacy_mode)?)
    } else {
        None
    };
    let backup = store.snapshot.clone();

    let forgotten = {
        let mem = store
            .snapshot
            .memories
            .get_mut(&id)
            .ok_or_else(|| MemoryError::NotFound(format!("memory not found: {id}")))?;
        deprecate_target_preserving_valid_until(mem, clean_reason.clone(), now);
        mem.clone()
    };

    if let Some(preview) = preview_opt {
        let hash = mnema_tombstone_hash(&forgotten.content);
        store.snapshot.tombstones.insert(
            hash.clone(),
            TombstoneRecord {
                hash,
                canonical_preview: preview,
                reason: clean_reason.clone(),
                created_at_ms: now,
                actor: clean_actor.clone(),
            },
        );
    }

    push_timeline_event(
        &mut store.snapshot,
        if tombstone {
            "forget_tombstone"
        } else {
            "forget"
        },
        &id,
        actor_str,
        format!("reason={clean_reason}; tombstone={tombstone}"),
    );

    let payload = JsonValue::object(vec![
        ("id", JsonValue::Str(id)),
        ("tombstone", JsonValue::Bool(tombstone)),
        ("reason", JsonValue::Str(clean_reason)),
    ]);
    if let Err(err) = store.commit_frame("forget_memory", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(forgotten)
}

/// Bulk forget enforcing `cfg.admin_policy.allow_mcp_bulk_delete` when invoked over MCP.
pub fn forget_bulk(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    ids: &[String],
    tombstone: bool,
    reason: &str,
    actor: Option<&str>,
    is_mcp_call: bool,
) -> Result<Vec<MemoryRecord>, MemoryError> {
    ensure_writable(store)?;
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    if is_mcp_call && ids.len() > 1 && !cfg.admin_policy.allow_mcp_bulk_delete {
        return Err(MemoryError::PolicyDenied(
            "admin_policy: bulk delete over MCP is disabled".into(),
        ));
    }
    let clean_reason = redact_field(reason, cfg.privacy_mode, "forget reason")?;
    let clean_actor = redact_field(actor.unwrap_or("system"), cfg.privacy_mode, "actor")?;

    let mut resolved = Vec::with_capacity(ids.len());
    for raw in ids {
        resolved.push(resolve_memory_id(&store.snapshot, raw)?);
    }
    let mut previews: Vec<Option<String>> = Vec::with_capacity(resolved.len());
    for id in &resolved {
        if tombstone {
            let preview = match store.snapshot.memories.get(id) {
                Some(m) => Some(safe_tombstone_preview(&m.content, cfg.privacy_mode)?),
                None => None,
            };
            previews.push(preview);
        } else {
            previews.push(None);
        }
    }

    let now = now_ms();
    let actor_str = clean_actor.as_str();
    let backup = store.snapshot.clone();
    let mut out = Vec::with_capacity(resolved.len());

    for (id, preview_opt) in resolved.iter().zip(previews.into_iter()) {
        if let Some(mem) = store.snapshot.memories.get_mut(id) {
            deprecate_target_preserving_valid_until(mem, clean_reason.clone(), now);
            let snapshot_mem = mem.clone();
            if let Some(preview) = preview_opt {
                let hash = mnema_tombstone_hash(&snapshot_mem.content);
                store.snapshot.tombstones.insert(
                    hash.clone(),
                    TombstoneRecord {
                        hash,
                        canonical_preview: preview,
                        reason: clean_reason.clone(),
                        created_at_ms: now,
                        actor: clean_actor.clone(),
                    },
                );
            }
            push_timeline_event(
                &mut store.snapshot,
                if tombstone {
                    "forget_tombstone"
                } else {
                    "forget"
                },
                id,
                actor_str,
                format!("bulk forget reason={clean_reason}"),
            );
            out.push(snapshot_mem);
        }
    }

    let payload = JsonValue::object(vec![
        ("count", JsonValue::Int(out.len() as i64)),
        ("tombstone", JsonValue::Bool(tombstone)),
    ]);
    if let Err(err) = store.commit_frame("forget_bulk", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(out)
}

/// List all permanent rejected-value tombstones ordered by hash.
pub fn tombstone_list(store: &StoreSnapshot) -> Vec<TombstoneRecord> {
    store.tombstones.values().cloned().collect()
}

/// Add a permanent rejected-value tombstone for `value`.
pub fn tombstone_add(
    store: &mut MnemaStore,
    value: &str,
    reason: &str,
    actor: &str,
) -> Result<TombstoneRecord, MemoryError> {
    tombstone_add_with_privacy(store, value, reason, actor, PrivacyMode::Redact)
}

/// Privacy-aware [`tombstone_add`] scanning `canonical_preview`, `reason`, and `actor`.
pub fn tombstone_add_with_privacy(
    store: &mut MnemaStore,
    value: &str,
    reason: &str,
    actor: &str,
    privacy_mode: PrivacyMode,
) -> Result<TombstoneRecord, MemoryError> {
    ensure_writable(store)?;
    if value.trim().is_empty() {
        return Err(MemoryError::InvalidInput(
            "tombstone value cannot be empty".into(),
        ));
    }
    let clean_reason = redact_field(reason, privacy_mode, "tombstone reason")?;
    let clean_actor = redact_field(actor, privacy_mode, "tombstone actor")?;
    let preview = safe_tombstone_preview(value, privacy_mode)?;
    let now = now_ms();
    let hash = mnema_tombstone_hash(value);
    let rec = TombstoneRecord {
        hash: hash.clone(),
        canonical_preview: preview,
        reason: clean_reason.clone(),
        created_at_ms: now,
        actor: clean_actor.clone(),
    };
    let backup = store.snapshot.clone();
    store.snapshot.tombstones.insert(hash.clone(), rec.clone());
    push_timeline_event(
        &mut store.snapshot,
        "tombstone_add",
        &hash,
        &clean_actor,
        clean_reason,
    );
    let payload = JsonValue::object(vec![("hash", JsonValue::Str(hash))]);
    if let Err(err) = store.commit_frame("tombstone_add", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(rec)
}

/// Remove a tombstone by exact SHA-256 hash or by raw rejected text.
pub fn tombstone_remove(
    store: &mut MnemaStore,
    hash_or_value: &str,
) -> Result<TombstoneRecord, MemoryError> {
    ensure_writable(store)?;
    let key = if store.snapshot.tombstones.contains_key(hash_or_value.trim()) {
        hash_or_value.trim().to_string()
    } else {
        let mh = mnema_tombstone_hash(hash_or_value);
        if store.snapshot.tombstones.contains_key(&mh) {
            mh
        } else {
            tombstone_hash(hash_or_value)
        }
    };
    let backup = store.snapshot.clone();
    let Some(removed) = store.snapshot.tombstones.remove(&key) else {
        return Err(MemoryError::NotFound(format!(
            "tombstone not found: {hash_or_value}"
        )));
    };
    push_timeline_event(
        &mut store.snapshot,
        "tombstone_remove",
        &removed.hash,
        "admin",
        "removed rejected-value tombstone".into(),
    );
    let payload = JsonValue::object(vec![("hash", JsonValue::Str(removed.hash.clone()))]);
    if let Err(err) = store.commit_frame("tombstone_remove", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(removed)
}

/// Atomically supersede `old_id` with `new_id`, preserving `caller_valid_until_set` on `old_id`.
pub fn supersede_memory(
    store: &mut MnemaStore,
    new_id: &str,
    old_id: &str,
    reason: &str,
) -> Result<MemoryEdge, MemoryError> {
    supersede_memory_with_privacy(store, new_id, old_id, reason, PrivacyMode::Redact)
}

/// Privacy-aware [`supersede_memory`] scanning `reason` under `privacy_mode`.
pub fn supersede_memory_with_privacy(
    store: &mut MnemaStore,
    new_id: &str,
    old_id: &str,
    reason: &str,
    privacy_mode: PrivacyMode,
) -> Result<MemoryEdge, MemoryError> {
    ensure_writable(store)?;
    let clean_reason = redact_field(reason, privacy_mode, "supersede reason")?;
    let resolved_new = resolve_memory_id(&store.snapshot, new_id)?;
    let resolved_old = resolve_memory_id(&store.snapshot, old_id)?;
    if resolved_new == resolved_old {
        return Err(MemoryError::InvalidInput(
            "cannot supersede a memory with itself".into(),
        ));
    }

    let now = now_ms();
    let backup = store.snapshot.clone();

    if let Some(old_mem) = store.snapshot.memories.get_mut(&resolved_old) {
        let deprecate_msg = if clean_reason.trim().is_empty() {
            format!("superseded by {resolved_new}")
        } else {
            clean_reason.clone()
        };
        deprecate_target_preserving_valid_until(old_mem, deprecate_msg, now);
    }

    let (edge, _) = add_edge_if_absent(
        &mut store.snapshot,
        &resolved_new,
        &resolved_old,
        EdgeType::Supersedes,
        1.0,
        now,
        if clean_reason.trim().is_empty() {
            None
        } else {
            Some(clean_reason.clone())
        },
    );
    let _ = add_edge_if_absent(
        &mut store.snapshot,
        &resolved_old,
        &resolved_new,
        EdgeType::ReferencedBy,
        1.0,
        now,
        None,
    );

    push_timeline_event(
        &mut store.snapshot,
        "supersede",
        &resolved_old,
        "system",
        format!("superseded by {resolved_new}: {clean_reason}"),
    );

    let payload = JsonValue::object(vec![
        ("new_id", JsonValue::Str(resolved_new)),
        ("old_id", JsonValue::Str(resolved_old)),
        ("edge_id", JsonValue::Str(edge.id.clone())),
    ]);
    if let Err(err) = store.commit_frame("supersede_memory", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(edge)
}

/// Promote (un-deprecate) a memory while preserving `valid_until_ms` whenever `caller_valid_until_set == true`.
pub fn promote_memory(
    store: &mut MnemaStore,
    id_or_prefix: &str,
) -> Result<MemoryRecord, MemoryError> {
    ensure_writable(store)?;
    let id = resolve_memory_id(&store.snapshot, id_or_prefix)?;
    let now = now_ms();
    let backup = store.snapshot.clone();

    let promoted = {
        let mem = store
            .snapshot
            .memories
            .get_mut(&id)
            .ok_or_else(|| MemoryError::NotFound(format!("memory not found: {id}")))?;
        mem.deprecated = false;
        mem.deprecate_reason = None;
        mem.deprecated_at_ms = None;
        if !mem.caller_valid_until_set {
            mem.valid_until_ms = None;
        }
        mem.updated_at_ms = now;
        mem.clone()
    };

    push_timeline_event(
        &mut store.snapshot,
        "promote",
        &id,
        "system",
        format!(
            "promoted memory (caller_valid_until_set={})",
            promoted.caller_valid_until_set
        ),
    );

    let payload = JsonValue::object(vec![("id", JsonValue::Str(id))]);
    if let Err(err) = store.commit_frame("promote_memory", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(promoted)
}

/// List recorded `EdgeType::Contradicts` edges, optionally filtered by timeline sequence `> since_seq`.
pub fn list_contradictions(store: &StoreSnapshot, since_seq: Option<u64>) -> Vec<JsonValue> {
    let mut seq_by_edge: BTreeMap<&str, u64> = BTreeMap::new();
    for ev in &store.timeline {
        if ev.kind == "contradiction" {
            seq_by_edge.insert(ev.target_id.as_str(), ev.seq);
        }
    }

    let mut out = Vec::new();
    for edge in &store.memory_edges {
        if edge.edge_type != EdgeType::Contradicts {
            continue;
        }
        let seq = seq_by_edge.get(edge.id.as_str()).copied().unwrap_or(0);
        if let Some(min_seq) = since_seq {
            if seq <= min_seq {
                continue;
            }
        }
        let src_content = store
            .memories
            .get(&edge.source_id)
            .map(|m| m.content.clone())
            .unwrap_or_default();
        let tgt_content = store
            .memories
            .get(&edge.target_id)
            .map(|m| m.content.clone())
            .unwrap_or_default();
        out.push(JsonValue::object(vec![
            ("edge_id", JsonValue::Str(edge.id.clone())),
            ("source_id", JsonValue::Str(edge.source_id.clone())),
            ("target_id", JsonValue::Str(edge.target_id.clone())),
            ("source_content", JsonValue::Str(src_content)),
            ("target_content", JsonValue::Str(tgt_content)),
            (
                "context",
                match &edge.context {
                    Some(c) => JsonValue::Str(c.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("created_at_ms", JsonValue::Int(edge.created_at_ms)),
            ("seq", JsonValue::Int(seq as i64)),
        ]));
    }
    out
}

/// Undo (remove) a contradiction edge by exact ID or unique prefix.
pub fn undo_contradiction(store: &mut MnemaStore, edge_id: &str) -> Result<(), MemoryError> {
    ensure_writable(store)?;
    let needle = edge_id.trim();
    if needle.is_empty() {
        return Err(MemoryError::InvalidInput("edge_id cannot be empty".into()));
    }
    let matches: Vec<usize> = store
        .snapshot
        .memory_edges
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.edge_type == EdgeType::Contradicts && (e.id == needle || e.id.starts_with(needle))
        })
        .map(|(idx, _)| idx)
        .collect();

    let idx = match matches.len() {
        0 => {
            return Err(MemoryError::NotFound(format!(
                "contradiction edge not found: {needle}"
            )))
        }
        1 => matches[0],
        n => {
            return Err(MemoryError::InvalidInput(format!(
                "ambiguous contradiction edge prefix '{needle}' matched {n} edges"
            )))
        }
    };

    let backup = store.snapshot.clone();
    let removed = store.snapshot.memory_edges.remove(idx);
    push_timeline_event(
        &mut store.snapshot,
        "undo_contradiction",
        &removed.id,
        "system",
        format!(
            "removed contradiction between {} and {}",
            removed.source_id, removed.target_id
        ),
    );
    let payload = JsonValue::object(vec![("edge_id", JsonValue::Str(removed.id))]);
    if let Err(err) = store.commit_frame("undo_contradiction", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(())
}

/// P3 strictly read-only same-room live memory pair cosine scan. Zero store mutation.
pub fn conflict_candidates(
    store: &StoreSnapshot,
    room: Option<&str>,
    threshold: f64,
    limit: usize,
) -> Vec<JsonValue> {
    let filter_room = room
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|r| resolve_room_name(store, r));

    let mut by_room: BTreeMap<Option<String>, Vec<&MemoryRecord>> = BTreeMap::new();
    for mem in store.memories.values() {
        if mem.deprecated || mem.embedding.is_none() {
            continue;
        }
        if let Some(ref wanted) = filter_room {
            if mem.room.as_deref() != Some(wanted.as_str()) {
                continue;
            }
        }
        by_room.entry(mem.room.clone()).or_default().push(mem);
    }

    struct Candidate<'a> {
        a: &'a MemoryRecord,
        b: &'a MemoryRecord,
        sim: f64,
    }

    let mut pairs: Vec<Candidate<'_>> = Vec::new();
    for mems in by_room.values() {
        for i in 0..mems.len() {
            let a = mems[i];
            let Some(ref ea) = a.embedding else {
                continue;
            };
            for b in &mems[(i + 1)..] {
                let Some(ref eb) = b.embedding else {
                    continue;
                };
                let sim = cosine_similarity(ea, eb);
                if sim >= threshold {
                    pairs.push(Candidate { a, b, sim });
                }
            }
        }
    }

    pairs.sort_by(|x, y| {
        y.sim
            .partial_cmp(&x.sim)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.a.id.cmp(&y.a.id))
            .then_with(|| x.b.id.cmp(&y.b.id))
    });

    let effective_limit = if limit == 0 { 20 } else { limit };
    pairs.truncate(effective_limit);

    pairs
        .into_iter()
        .map(|c| {
            let existing_edges: Vec<JsonValue> = store
                .memory_edges
                .iter()
                .filter(|e| {
                    (e.source_id == c.a.id && e.target_id == c.b.id)
                        || (e.source_id == c.b.id && e.target_id == c.a.id)
                })
                .map(|e| JsonValue::Str(e.edge_type.as_str().to_string()))
                .collect();
            JsonValue::object(vec![
                ("memory_a_id", JsonValue::Str(c.a.id.clone())),
                ("memory_b_id", JsonValue::Str(c.b.id.clone())),
                (
                    "room",
                    match &c.a.room {
                        Some(r) => JsonValue::Str(r.clone()),
                        None => JsonValue::Null,
                    },
                ),
                ("similarity", JsonValue::Float(c.sim)),
                ("content_a", JsonValue::Str(c.a.content.clone())),
                ("content_b", JsonValue::Str(c.b.content.clone())),
                ("existing_edges", JsonValue::Array(existing_edges)),
            ])
        })
        .collect()
}

/// Produce a session audit report covering session writes, unlinked writes, supersedes, and contradictions.
pub fn session_audit(store: &StoreSnapshot, session: &SessionState, session_id: &str) -> JsonValue {
    let writes = session.session_writes(session_id);
    let unlinked = session.unlinked_writes(session_id);
    let supersedes = session.session_supersedes(session_id);
    let watermark = session.contradiction_watermark(session_id);
    let new_contradictions = list_contradictions(store, Some(watermark));

    let write_items: Vec<JsonValue> = writes
        .iter()
        .map(|id| {
            let edge_count = store
                .memory_edges
                .iter()
                .filter(|e| e.source_id == *id || e.target_id == *id)
                .count();
            let room = store.memories.get(id).and_then(|m| m.room.clone());
            JsonValue::object(vec![
                ("id", JsonValue::Str(id.clone())),
                (
                    "room",
                    match room {
                        Some(r) => JsonValue::Str(r),
                        None => JsonValue::Null,
                    },
                ),
                ("edge_count", JsonValue::Int(edge_count as i64)),
            ])
        })
        .collect();

    let supersede_items: Vec<JsonValue> = supersedes
        .into_iter()
        .map(|(new_id, old_id)| {
            JsonValue::object(vec![
                ("new_id", JsonValue::Str(new_id)),
                ("old_id", JsonValue::Str(old_id)),
            ])
        })
        .collect();

    JsonValue::object(vec![
        ("session_id", JsonValue::Str(session_id.to_string())),
        (
            "has_recalled",
            JsonValue::Bool(session.has_recalled(session_id)),
        ),
        ("write_count", JsonValue::Int(writes.len() as i64)),
        ("writes", JsonValue::Array(write_items)),
        (
            "unlinked_writes",
            JsonValue::Array(unlinked.into_iter().map(JsonValue::Str).collect()),
        ),
        ("new_supersedes", JsonValue::Array(supersede_items)),
        ("contradiction_watermark", JsonValue::Int(watermark as i64)),
        ("new_contradictions", JsonValue::Array(new_contradictions)),
    ])
}

/// Produce a full provenance and audit report for a memory record.
pub fn provenance_report(
    store: &StoreSnapshot,
    id_or_prefix: &str,
) -> Result<JsonValue, MemoryError> {
    let id = resolve_memory_id(store, id_or_prefix)?;
    let mem = store
        .memories
        .get(&id)
        .ok_or_else(|| MemoryError::NotFound(format!("memory not found: {id}")))?;

    let outgoing: Vec<JsonValue> = store
        .memory_edges
        .iter()
        .filter(|e| e.source_id == id)
        .map(|e| {
            JsonValue::object(vec![
                ("id", JsonValue::Str(e.id.clone())),
                ("target_id", JsonValue::Str(e.target_id.clone())),
                (
                    "edge_type",
                    JsonValue::Str(e.edge_type.as_str().to_string()),
                ),
                ("weight", JsonValue::Float(e.weight)),
                ("created_at_ms", JsonValue::Int(e.created_at_ms)),
            ])
        })
        .collect();

    let incoming: Vec<JsonValue> = store
        .memory_edges
        .iter()
        .filter(|e| e.target_id == id)
        .map(|e| {
            JsonValue::object(vec![
                ("id", JsonValue::Str(e.id.clone())),
                ("source_id", JsonValue::Str(e.source_id.clone())),
                (
                    "edge_type",
                    JsonValue::Str(e.edge_type.as_str().to_string()),
                ),
                ("weight", JsonValue::Float(e.weight)),
                ("created_at_ms", JsonValue::Int(e.created_at_ms)),
            ])
        })
        .collect();

    let doc_edges: Vec<JsonValue> = store
        .memory_doc_edges
        .iter()
        .filter(|e| e.memory_id == id)
        .map(|e| {
            JsonValue::object(vec![
                ("doc_id", JsonValue::Str(e.doc_id.clone())),
                ("relation", JsonValue::Str(e.relation.clone())),
                ("created_at_ms", JsonValue::Int(e.created_at_ms)),
            ])
        })
        .collect();

    let graph_edges: Vec<JsonValue> = store
        .memory_graph_edges
        .iter()
        .filter(|e| e.memory_id == id)
        .map(|e| {
            JsonValue::object(vec![
                ("atlas_ref", JsonValue::Str(e.atlas_ref.clone())),
                ("relation", JsonValue::Str(e.relation.clone())),
                ("created_at_ms", JsonValue::Int(e.created_at_ms)),
            ])
        })
        .collect();

    let timeline_events: Vec<JsonValue> = timeline_query(store, Some(&id), 100)
        .into_iter()
        .map(|ev| {
            JsonValue::object(vec![
                ("seq", JsonValue::Int(ev.seq as i64)),
                ("ts_ms", JsonValue::Int(ev.ts_ms)),
                ("kind", JsonValue::Str(ev.kind)),
                ("actor", JsonValue::Str(ev.actor)),
                ("detail", JsonValue::Str(ev.detail)),
            ])
        })
        .collect();

    let thash = mnema_tombstone_hash(&mem.content);
    let tombstoned = is_tombstoned_content(store, &mem.content);

    // Walk supersedes chain so provenance always exposes superseded predecessor text.
    let mut supersedes_history: Vec<JsonValue> = Vec::new();
    let mut visited: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut cur = id.clone();
    visited.insert(cur.clone());
    while let Some(edge) = store
        .memory_edges
        .iter()
        .find(|e| e.source_id == cur && e.edge_type == EdgeType::Supersedes)
    {
        if !visited.insert(edge.target_id.clone()) {
            break;
        }
        if let Some(prev) = store.memories.get(&edge.target_id) {
            supersedes_history.push(JsonValue::object(vec![
                ("id", JsonValue::Str(prev.id.clone())),
                ("content", JsonValue::Str(prev.content.clone())),
                ("created_at_ms", JsonValue::Int(prev.created_at_ms)),
                (
                    "deprecated_at_ms",
                    match prev.deprecated_at_ms {
                        Some(v) => JsonValue::Int(v),
                        None => JsonValue::Null,
                    },
                ),
            ]));
        }
        cur = edge.target_id.clone();
    }

    Ok(JsonValue::object(vec![
        ("id", JsonValue::Str(mem.id.clone())),
        ("memory", mem.to_json()),
        ("tombstone_hash", JsonValue::Str(thash)),
        ("tombstoned", JsonValue::Bool(tombstoned)),
        ("supersedes_history", JsonValue::Array(supersedes_history)),
        ("outgoing_edges", JsonValue::Array(outgoing)),
        ("incoming_edges", JsonValue::Array(incoming)),
        ("doc_edges", JsonValue::Array(doc_edges)),
        ("graph_edges", JsonValue::Array(graph_edges)),
        ("timeline", JsonValue::Array(timeline_events)),
    ]))
}

/// Query timeline events, optionally filtered by `target_id` (exact or prefix), newest-first.
pub fn timeline_query(
    store: &StoreSnapshot,
    target_id: Option<&str>,
    limit: usize,
) -> Vec<TimelineEvent> {
    let filter = target_id.map(str::trim).filter(|s| !s.is_empty());
    let mut events: Vec<TimelineEvent> = store
        .timeline
        .iter()
        .filter(|ev| match filter {
            Some(tid) => ev.target_id == tid || ev.target_id.starts_with(tid),
            None => true,
        })
        .cloned()
        .collect();
    events.sort_by_key(|b| std::cmp::Reverse(b.seq));
    if limit > 0 {
        events.truncate(limit);
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::velum::privacy::PrivacyMode;
    use std::path::PathBuf;

    struct HashTestEmbedder;

    impl Embedder for HashTestEmbedder {
        fn identity(&self) -> &str {
            "test-hash-64"
        }

        fn dims(&self) -> usize {
            64
        }

        fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
            let mut v = vec![0.0_f32; 64];
            let lower = text.to_ascii_lowercase();
            let tokens: Vec<&str> = lower.split_whitespace().collect();
            for tok in tokens {
                let mut h: u64 = 14695981039346656037;
                for b in tok.bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(1099511628211);
                }
                let idx = (h as usize) % 64;
                v[idx] += 1.0;
            }
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm;
                }
            }
            Ok(v)
        }
    }

    fn temp_home(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mnema_mem_test_{name}_{}", uuid_v7()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn verbatim_safety_preserves_duplicates_and_caret_prose() {
        let dir = temp_home("verbatim");
        let mut store = MnemaStore::open(&dir).expect("open store");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = HashTestEmbedder;
        let mut session = SessionState::new();

        let first = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Always use WAL with CRC32C checksums".into(),
                room: Some("arch:storage".into()),
                ..Default::default()
            },
        )
        .expect("first remember");

        // Near-duplicate MUST NOT be dropped when write_safety.dedup == false.
        let second = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Always use WAL with CRC32C checksums".into(),
                room: Some("arch:storage".into()),
                ..Default::default()
            },
        )
        .expect("second remember");
        assert_ne!(first.id, second.id);
        assert_eq!(store.snapshot.memories.len(), 2);
        assert!(store.snapshot.memory_edges.is_empty());

        // Caret reference `^<uuid>` in prose MUST NOT supersede when content_edges == false.
        let caret = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: format!("Mentioning ^{} in literal markdown prose", first.id),
                room: Some("arch:storage".into()),
                ..Default::default()
            },
        )
        .expect("caret prose remember");
        assert!(!store.snapshot.memories[&first.id].deprecated);
        assert!(store.snapshot.memory_edges.is_empty());
        assert!(caret.content.contains(&first.id));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn p1_atomic_links_and_valid_until_preservation() {
        let dir = temp_home("atomic_links");
        let mut store = MnemaStore::open(&dir).expect("open store");
        let mut cfg = MnemaConfig::verbatim_default(dir.clone());
        cfg.write_policy.require_links = false;
        let emb = HashTestEmbedder;
        let mut session = SessionState::new();

        let caller_deadline = now_ms() + 86_400_000;
        let old = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Use SQLite for state storage".into(),
                valid_until_ms: Some(caller_deadline),
                ..Default::default()
            },
        )
        .expect("old memory");
        assert!(old.caller_valid_until_set);

        // Missing link target fails atomically without inserting new memory!
        let bad = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Broken link write".into(),
                links: vec![LinkInput {
                    target: "nonexistent-id".into(),
                    edge_type: EdgeType::Supports,
                }],
                ..Default::default()
            },
        );
        assert!(matches!(bad, Err(MemoryError::NotFound(_))));
        assert_eq!(store.snapshot.memories.len(), 1);

        // Enable require_links and satisfy atomically with prefix-resolved Supersedes!
        cfg.write_policy.require_links = true;
        let prefix = old.id[..23].to_string();
        let replacement = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Use pure-std WAL + snapshot instead of SQLite".into(),
                links: vec![LinkInput {
                    target: prefix,
                    edge_type: EdgeType::Supersedes,
                }],
                session_id: Some("sess-1".into()),
                ..Default::default()
            },
        )
        .expect("atomic supersede remember");

        let old_after = &store.snapshot.memories[&old.id];
        assert!(old_after.deprecated);
        // caller_valid_until_set == true => valid_until_ms preserved!
        assert_eq!(old_after.valid_until_ms, Some(caller_deadline));
        assert!(store.snapshot.memory_edges.iter().any(|e| {
            e.source_id == replacement.id
                && e.target_id == old.id
                && e.edge_type == EdgeType::Supersedes
        }));
        assert!(store.snapshot.memory_edges.iter().any(|e| {
            e.source_id == old.id
                && e.target_id == replacement.id
                && e.edge_type == EdgeType::ReferencedBy
        }));

        // Promoting old preserves its caller_valid_until_set deadline!
        let promoted = promote_memory(&mut store, &old.id).expect("promote");
        assert!(!promoted.deprecated);
        assert_eq!(promoted.valid_until_ms, Some(caller_deadline));

        let audit = session_audit(&store.snapshot, &session, "sess-1");
        assert_eq!(audit.get("write_count").and_then(|v| v.as_i64()), Some(1));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn permanent_nfkc_invisible_tombstone_blocks_resurrection() {
        let dir = temp_home("tombstone");
        let mut store = MnemaStore::open(&dir).expect("open store");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = HashTestEmbedder;
        let mut session = SessionState::new();

        let rec = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Never ship debug credentials".into(),
                ..Default::default()
            },
        )
        .expect("store memory");

        forget_memory(&mut store, &rec.id, true, "forbidden fact", Some("admin"))
            .expect("forget with tombstone");

        // Attempt to re-insert with zero-width space + fullwidth letters + case change!
        let smuggled = "NEVER\u{200B} ship \u{FF44}ebug credentials";
        let res = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: smuggled.into(),
                ..Default::default()
            },
        );
        assert_eq!(
            res,
            Err(MemoryError::RejectedValue("409 rejected_value".into()))
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_policy_and_strict_privacy_enforced() {
        let dir = temp_home("policy");
        let mut store = MnemaStore::open(&dir).expect("open store");
        let mut cfg = MnemaConfig::verbatim_default(dir.clone());
        cfg.privacy_mode = PrivacyMode::Strict;
        cfg.write_policy.require_prior_recall_in_session = true;
        cfg.write_policy.allowed_rooms = vec!["arch:*".into()];
        let emb = HashTestEmbedder;
        let mut session = SessionState::new();

        // Denied without prior recall.
        let r1 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Architecture note".into(),
                room: Some("arch:core".into()),
                session_id: Some("s1".into()),
                ..Default::default()
            },
        );
        assert!(matches!(r1, Err(MemoryError::PolicyDenied(_))));

        session.record_recall("s1");

        // Denied for disallowed room.
        let r2 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Random note".into(),
                room: Some("other:room".into()),
                session_id: Some("s1".into()),
                ..Default::default()
            },
        );
        assert!(matches!(r2, Err(MemoryError::PolicyDenied(_))));

        // Denied in Strict privacy mode when secret present.
        let r3 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: ["gh", "p_1234567890abcdef1234567890abcdef1234"].concat(),
                room: Some("arch:core".into()),
                session_id: Some("s1".into()),
                ..Default::default()
            },
        );
        assert!(matches!(r3, Err(MemoryError::PolicyDenied(_))));

        // Allowed once clean & recalled & in allowed room!
        let r4 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Clean architectural decision".into(),
                room: Some("arch:core".into()),
                session_id: Some("s1".into()),
                ..Default::default()
            },
        );
        assert!(r4.is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn p3_conflict_candidates_is_readonly_and_same_room_only() {
        let dir = temp_home("p3_conflicts");
        let mut store = MnemaStore::open(&dir).expect("open store");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = HashTestEmbedder;
        let mut session = SessionState::new();

        remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "database timeout should be thirty seconds".into(),
                room: Some("arch:db".into()),
                ..Default::default()
            },
        )
        .expect("m1");
        remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "database timeout should be five seconds".into(),
                room: Some("arch:db".into()),
                ..Default::default()
            },
        )
        .expect("m2");
        remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "database timeout should be thirty seconds".into(),
                room: Some("arch:other".into()),
                ..Default::default()
            },
        )
        .expect("m3");

        let before = store.snapshot.clone();
        let cands = conflict_candidates(&store.snapshot, None, 0.65, 10);
        assert_eq!(cands.len(), 1);
        assert_eq!(
            cands[0].get("room").and_then(|v| v.as_str()),
            Some("arch:db")
        );
        // Zero mutation check!
        assert_eq!(store.snapshot, before);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_contradictions_provenance_conversational_and_bulk_mcp_gate() {
        let dir = temp_home("extra_ops");
        let mut store = MnemaStore::open(&dir).expect("open store");
        let mut cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = HashTestEmbedder;
        let mut session = SessionState::new();

        let m1 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Primary port is 4190".into(),
                room: Some("ops:net".into()),
                ..Default::default()
            },
        )
        .expect("m1");
        let m2 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Primary port is 8080".into(),
                room: Some("ops:net".into()),
                links: vec![LinkInput {
                    target: m1.id.clone(),
                    edge_type: EdgeType::Contradicts,
                }],
                ..Default::default()
            },
        )
        .expect("m2");

        // Contradictions list & undo.
        let contras = list_contradictions(&store.snapshot, None);
        assert_eq!(contras.len(), 1);
        let edge_id = contras[0]
            .get("edge_id")
            .and_then(|v| v.as_str())
            .unwrap()
            .to_string();
        undo_contradiction(&mut store, &edge_id[..12]).expect("undo contradiction");
        assert!(list_contradictions(&store.snapshot, None).is_empty());

        // Tombstone add/list/update re-check/remove.
        tombstone_add(&mut store, "banned phrase", "policy", "admin").expect("tombstone_add");
        assert_eq!(tombstone_list(&store.snapshot).len(), 1);
        let upd_blocked = update_memory(
            &mut store,
            &cfg,
            &emb,
            &m1.id,
            UpdateMemoryRequest {
                content: Some("BANNED\u{200B} phrase".into()),
                ..Default::default()
            },
        );
        assert_eq!(
            upd_blocked,
            Err(MemoryError::RejectedValue("409 rejected_value".into()))
        );
        tombstone_remove(&mut store, "banned phrase").expect("tombstone_remove");
        assert!(tombstone_list(&store.snapshot).is_empty());

        // Provenance report includes timeline & metadata.
        let prov = provenance_report(&store.snapshot, &m1.id[..23]).expect("provenance");
        assert_eq!(
            prov.get("id").and_then(|v| v.as_str()),
            Some(m1.id.as_str())
        );

        // Bulk forget over MCP fails closed when > 1 ID and allow_mcp_bulk_delete == false.
        let bulk_denied = forget_bulk(
            &mut store,
            &cfg,
            &[m1.id.clone(), m2.id.clone()],
            false,
            "cleanup",
            Some("mcp"),
            true,
        );
        assert!(matches!(bulk_denied, Err(MemoryError::PolicyDenied(_))));

        // Opt-in conversational WriteSafety enables dedup & inline ^<uuid> supersedes!
        cfg.write_safety = crate::types::WriteSafety::CONVERSATIONAL;
        let dup_hit = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Primary port is 4190".into(),
                room: Some("ops:net".into()),
                ..Default::default()
            },
        )
        .expect("conversational dedup");
        assert_eq!(dup_hit.id, m1.id);

        let inline_sup = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: format!("Switching away from ^{} to unix sockets", m2.id),
                room: Some("ops:net".into()),
                ..Default::default()
            },
        )
        .expect("conversational content_edges");
        assert!(store.snapshot.memories[&m2.id].deprecated);
        assert!(store.snapshot.memory_edges.iter().any(|e| {
            e.source_id == inline_sup.id
                && e.target_id == m2.id
                && e.edge_type == EdgeType::Supersedes
        }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_supersedes_history_and_forget_does_not_restamp_and_tombstone_blocks_period() {
        let dir = temp_home("history-keep");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let mut store = MnemaStore::open(&dir).expect("open");
        let emb = HashTestEmbedder;
        let mut session = SessionState::new();

        // 1. Finding 2: update supersedes keeping old text reachable in store, provenance, timeline.
        let old = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Retry failed requests at most 3 times".into(),
                room: Some("ops:retry".into()),
                ..Default::default()
            },
        )
        .expect("old");
        let t_before = old.created_at_ms;

        let new_rec = update_memory(
            &mut store,
            &cfg,
            &emb,
            &old.id,
            UpdateMemoryRequest {
                content: Some("Retry failed requests at most 9 times".into()),
                actor: Some("reviewer".into()),
                ..Default::default()
            },
        )
        .expect("update");
        assert_ne!(
            new_rec.id, old.id,
            "content update must supersede with new id"
        );
        let old_after = store.snapshot.memories.get(&old.id).expect("old kept");
        assert_eq!(old_after.content, "Retry failed requests at most 3 times");
        assert!(old_after.deprecated);
        let sup_ts = old_after.deprecated_at_ms.expect("deprecated_at_ms set");
        assert!(
            sup_ts > t_before,
            "supersede timestamp must follow creation"
        );

        let prov = provenance_report(&store.snapshot, &new_rec.id).expect("prov");
        let hist = prov
            .get("supersedes_history")
            .and_then(JsonValue::as_array)
            .expect("supersedes_history");
        assert_eq!(hist.len(), 1);
        assert_eq!(
            hist[0].get("content").and_then(JsonValue::as_str),
            Some("Retry failed requests at most 3 times")
        );

        // 2. Finding 4a: forgetting an already superseded memory must NOT re-stamp deprecated_at_ms.
        std::thread::sleep(std::time::Duration::from_millis(5));
        forget_memory(&mut store, &old.id, true, "tombstone old", Some("admin"))
            .expect("forget superseded");
        let old_forgotten = store.snapshot.memories.get(&old.id).expect("old kept");
        assert_eq!(
            old_forgotten.deprecated_at_ms,
            Some(sup_ts),
            "forgetting superseded memory must not re-stamp deprecated_at_ms"
        );

        // 3. Finding 9: trailing period variant is blocked by tombstone.
        let blocked = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Retry failed requests at most 3 times.".into(),
                ..Default::default()
            },
        );
        assert_eq!(
            blocked,
            Err(MemoryError::RejectedValue("409 rejected_value".into())),
            "trailing full stop must not bypass tombstone"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
