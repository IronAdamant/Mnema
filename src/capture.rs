//! P4 Quarantined Raw Capture Queue: `<50ms` hot-path enqueue with 2000-char tool cap,
//! privacy redaction, SHA-256 `(session_id, role, content)` dedup, backpressure cap,
//! lock-free 15-minute crash lease, offline salience rule extractor, strict `capture:inbox`
//! quarantine with `TrustTier::Observed` + `"unreviewed"` tag, and idempotent batch withdrawal.

use std::collections::BTreeMap;

use crate::config::MnemaConfig;
use crate::embedder::Embedder;
use crate::memory::{
    deprecate_target_preserving_valid_until, is_tombstoned_content, push_timeline_event,
    redact_field, MemoryError,
};
use crate::rooms::ensure_room_exists;
use crate::store::MnemaStore;
use crate::types::{
    now_ms, AuthorType, MemoryRecord, MemoryType, ObservationRecord, SourceType, TrustTier,
};
use crate::velum::crypto::{sha256_hex, uuid_v7};
use crate::velum::json::JsonValue;
use crate::velum::privacy::PrivacyMode;

/// Maximum character count preserved for tool-role observation payloads.
pub const MAX_TOOL_CONTENT_CHARS: usize = 2000;
/// Default unprocessed queue backpressure limit.
pub const DEFAULT_QUEUE_BACKPRESSURE_CAP: usize = 10_000;
/// Lock-free crash-recovery lease window (15 minutes).
pub const CRASH_LEASE_MS: i64 = 15 * 60 * 1000;

/// Summary returned by [`process_capture_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureBatchReport {
    pub batch_id: String,
    pub observations_claimed: usize,
    pub observations_processed: usize,
    pub memories_created: Vec<String>,
    pub skipped_noise: usize,
    pub skipped_tombstoned: usize,
    pub staging_room: String,
}

impl CaptureBatchReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("batch_id", JsonValue::Str(self.batch_id.clone())),
            (
                "observations_claimed",
                JsonValue::Int(self.observations_claimed as i64),
            ),
            (
                "observations_processed",
                JsonValue::Int(self.observations_processed as i64),
            ),
            (
                "memories_created",
                JsonValue::Array(
                    self.memories_created
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            ),
            ("skipped_noise", JsonValue::Int(self.skipped_noise as i64)),
            (
                "skipped_tombstoned",
                JsonValue::Int(self.skipped_tombstoned as i64),
            ),
            ("staging_room", JsonValue::Str(self.staging_room.clone())),
        ])
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut iter = s.chars();
    let collected: String = iter.by_ref().take(max_chars).collect();
    collected
}

/// Fast `<50ms` hot-path observation enqueue (zero embedding, zero LLM).
///
/// Enforces:
/// - Backpressure cap against unprocessed queue depth.
/// - 2000-char UTF-8 boundary cap for tool outputs.
/// - Privacy redaction via `velum::privacy::redact`.
/// - SHA-256 `(session_id, role, content)` deduplication.
///
/// Returns `(record, inserted_new)`.
pub fn enqueue_observation(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    session_id: &str,
    role: &str,
    content: &str,
    backpressure_cap: Option<usize>,
) -> Result<(ObservationRecord, bool), MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let sid = session_id.trim();
    let role_clean = role.trim();
    if sid.is_empty() {
        return Err(MemoryError::InvalidInput(
            "session_id cannot be empty".into(),
        ));
    }
    if role_clean.is_empty() {
        return Err(MemoryError::InvalidInput("role cannot be empty".into()));
    }
    if content.trim().is_empty() {
        return Err(MemoryError::InvalidInput(
            "observation content cannot be empty".into(),
        ));
    }

    let cap = backpressure_cap.unwrap_or(DEFAULT_QUEUE_BACKPRESSURE_CAP);
    let unprocessed_count = store
        .snapshot
        .observations
        .values()
        .filter(|o| !o.processed)
        .count();

    // Privacy scan ALL fields BEFORE truncation so boundary-spanning secrets are caught.
    let clean_sid = redact_field(sid, cfg.privacy_mode, "session_id")?;
    let clean_role = redact_field(role_clean, cfg.privacy_mode, "role")?;
    let redacted_full = redact_field(content, cfg.privacy_mode, "captured observation")?;

    // Enforce 2000-char cap for tool role outputs AFTER redaction (UTF-8 char-boundary safe).
    let clean_content = if clean_role.to_ascii_lowercase().contains("tool") {
        truncate_chars(&redacted_full, MAX_TOOL_CONTENT_CHARS)
    } else {
        redacted_full
    };

    // Deterministic SHA-256 `(session_id, role, content)` dedup key.
    let dedup_input = format!("{clean_sid}\0{clean_role}\0{clean_content}");
    let content_hash = sha256_hex(dedup_input.as_bytes());

    if let Some(existing) = store
        .snapshot
        .observations
        .values()
        .find(|o| o.content_hash == content_hash)
    {
        return Ok((existing.clone(), false));
    }

    if unprocessed_count >= cap {
        return Err(MemoryError::PolicyDenied(format!(
            "capture queue backpressure cap ({cap}) exceeded"
        )));
    }

    let obs = ObservationRecord {
        id: uuid_v7(),
        session_id: clean_sid,
        role: clean_role,
        content: clean_content,
        content_hash,
        created_at_ms: now_ms(),
        processed: false,
        lease_until_ms: None,
        batch_id: None,
    };

    let backup = store.snapshot.clone();
    store
        .snapshot
        .observations
        .insert(obs.id.clone(), obs.clone());

    let payload = JsonValue::object(vec![
        ("observation_id", JsonValue::Str(obs.id.clone())),
        ("session_id", JsonValue::Str(obs.session_id.clone())),
        ("role", JsonValue::Str(obs.role.clone())),
    ]);
    if let Err(err) = store.commit_frame("enqueue_observation", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok((obs, true))
}

/// Offline, deterministic, zero-LLM salience rule extractor.
/// Returns `Some((extracted_text, inferred_memory_type, salience_score))` if salient, or `None` for noise.
pub fn extract_salient_fact(role: &str, content: &str) -> Option<(String, MemoryType, f64)> {
    const DECISION_CUES: &[&str] = &[
        "decided",
        "decision",
        "chose",
        "chosen",
        "switched to",
        "migrate",
        "migrated",
        "adopt",
        "adopted",
        "must ",
        "never ",
        "always ",
        "invariant",
        "constraint",
        "require",
        "policy",
    ];
    const PREFERENCE_CUES: &[&str] = &[
        "prefer",
        "prefers",
        "preference",
        "default to",
        "dislike",
        "avoid ",
        "convention",
    ];
    const PROCEDURE_CUES: &[&str] = &[
        "steps:",
        "run `",
        "how to",
        "workflow",
        "playbook",
        "workaround",
        "checklist",
    ];
    const FACT_INSIGHT_CUES: &[&str] = &[
        "root cause",
        "bug",
        "fixed",
        "issue",
        "failed because",
        "reason:",
        "learned",
        "discovered",
        "note:",
        "important",
        "remember",
        "config",
        "endpoint",
        "schema",
        "architecture",
        "performance",
        "benchmark",
        "timeout",
        "security",
        "crash",
    ];

    let trimmed = content.trim();
    if trimmed.chars().count() < 16 {
        return None;
    }

    let mut salient_lines: Vec<&str> = Vec::new();
    let mut best_type = MemoryType::Fact;
    let mut best_score = 0.0_f64;

    for raw_line in trimmed.lines() {
        let line = raw_line.trim();
        if line.chars().count() < 12 {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let mut line_score = 0.0_f64;
        let mut line_type = MemoryType::Fact;

        if DECISION_CUES.iter().any(|c| lower.contains(c)) {
            line_score += 0.55;
            line_type = MemoryType::Decision;
        }
        if PREFERENCE_CUES.iter().any(|c| lower.contains(c)) {
            line_score += 0.45;
            if line_score > 0.5 && line_type == MemoryType::Fact {
                line_type = MemoryType::Preference;
            }
        }
        if PROCEDURE_CUES.iter().any(|c| lower.contains(c)) {
            line_score += 0.40;
            if line_type == MemoryType::Fact {
                line_type = MemoryType::Procedure;
            }
        }
        if FACT_INSIGHT_CUES.iter().any(|c| lower.contains(c)) {
            line_score += 0.35;
        }
        if line.contains(": ") || line.contains("->") || line.contains("=>") {
            line_score += 0.10;
        }

        if line_score >= 0.35 {
            salient_lines.push(line);
            if line_score > best_score {
                best_score = line_score;
                best_type = line_type;
            }
        }
    }

    if salient_lines.is_empty() {
        // Long substantive user/assistant utterances (>= 80 chars, >= 10 words) still qualify as observed context.
        let word_count = trimmed.split_whitespace().count();
        let is_tool = role.to_ascii_lowercase().contains("tool");
        if !is_tool && trimmed.chars().count() >= 80 && word_count >= 10 {
            let summary = truncate_chars(trimmed, 600);
            return Some((summary, MemoryType::Context, 0.35));
        }
        return None;
    }

    let joined = salient_lines
        .into_iter()
        .take(6)
        .collect::<Vec<_>>()
        .join("\n");
    let capped = truncate_chars(&joined, 1000);
    Some((capped, best_type, best_score.clamp(0.35, 0.85)))
}

/// Process a batch of queued observations using a lock-free 15-minute crash lease and the
/// offline salience rule extractor.
///
/// Extracted memories are ALWAYS quarantined inside `cfg.admin_policy.capture_staging_room`
/// (default `"capture:inbox"`) with `author_type = AuthorType::Agent`,
/// `trust_tier = TrustTier::Observed`, `source_type = SourceType::Capture`, and mandatory
/// tag `"unreviewed"`. They are NEVER auto-merged into curated rooms.
pub fn process_capture_batch(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    embedder: &dyn Embedder,
    max_items: usize,
    now_override_ms: Option<i64>,
) -> Result<CaptureBatchReport, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }

    let now = now_override_ms.unwrap_or_else(now_ms);
    let limit = if max_items == 0 { 50 } else { max_items };
    let staging_room = if cfg.admin_policy.capture_staging_room.trim().is_empty() {
        "capture:inbox".to_string()
    } else {
        cfg.admin_policy.capture_staging_room.trim().to_string()
    };

    // Claim eligible unprocessed observations whose lease is absent or expired (> 15 min).
    let mut eligible: Vec<ObservationRecord> = store
        .snapshot
        .observations
        .values()
        .filter(|o| !o.processed && o.lease_until_ms.is_none_or(|until| until <= now))
        .cloned()
        .collect();
    eligible.sort_by(|a, b| {
        a.created_at_ms
            .cmp(&b.created_at_ms)
            .then_with(|| a.id.cmp(&b.id))
    });
    eligible.truncate(limit);

    let batch_id = format!("cap-{}", uuid_v7());
    if eligible.is_empty() {
        return Ok(CaptureBatchReport {
            batch_id,
            observations_claimed: 0,
            observations_processed: 0,
            memories_created: Vec::new(),
            skipped_noise: 0,
            skipped_tombstoned: 0,
            staging_room,
        });
    }

    // Phase A: Persist lock-free 15-min crash lease before doing embedding work!
    let lease_until = now.saturating_add(CRASH_LEASE_MS);
    let claimed_ids: Vec<String> = eligible.iter().map(|o| o.id.clone()).collect();
    {
        let backup_lease = store.snapshot.clone();
        for id in &claimed_ids {
            if let Some(obs) = store.snapshot.observations.get_mut(id) {
                obs.lease_until_ms = Some(lease_until);
                obs.batch_id = Some(batch_id.clone());
            }
        }
        let lease_payload = JsonValue::object(vec![
            ("batch_id", JsonValue::Str(batch_id.clone())),
            ("claimed", JsonValue::Int(claimed_ids.len() as i64)),
            ("lease_until_ms", JsonValue::Int(lease_until)),
        ]);
        if let Err(err) = store.commit_frame("capture_claim_lease", &lease_payload) {
            store.snapshot = backup_lease;
            return Err(MemoryError::Storage(err));
        }
    }

    // Phase B: Run offline salience extraction + embeddings outside snapshot lock.
    let mut pending_memories: Vec<MemoryRecord> = Vec::new();
    let mut skipped_noise = 0usize;
    let mut skipped_tombstoned = 0usize;

    for obs in &eligible {
        let Some((fact_text, mem_type, salience)) = extract_salient_fact(&obs.role, &obs.content)
        else {
            skipped_noise += 1;
            continue;
        };

        // Re-check permanent rejected-value tombstones before creating any memory!
        if is_tombstoned_content(&store.snapshot, &fact_text) {
            skipped_tombstoned += 1;
            continue;
        }

        let emb = embedder
            .embed(&fact_text)
            .map_err(|e| MemoryError::Storage(format!("capture embedding failed: {e}")))?;

        let mut metadata = BTreeMap::new();
        metadata.insert("capture_batch_id".to_string(), batch_id.clone());
        metadata.insert("capture_observation_id".to_string(), obs.id.clone());
        metadata.insert("capture_session_id".to_string(), obs.session_id.clone());
        metadata.insert("capture_role".to_string(), obs.role.clone());

        let rec = MemoryRecord {
            id: uuid_v7(),
            content: fact_text.clone(),
            tags: vec![
                "unreviewed".to_string(),
                "captured".to_string(),
                format!("batch:{batch_id}"),
            ],
            metadata,
            created_at_ms: now,
            updated_at_ms: now,
            access_count: 0,
            recall_count: 0,
            last_accessed_ms: now,
            deprecated: false,
            deprecate_reason: None,
            deprecated_at_ms: None,
            valid_from_ms: obs.created_at_ms,
            valid_until_ms: None,
            caller_valid_until_set: false,
            memory_type: mem_type,
            importance: salience,
            pinned: false,
            room: Some(staging_room.clone()),
            slug: None,
            source: Some(format!("capture:{batch_id}")),
            source_type: SourceType::Capture,
            author: Some("mnema-capture".to_string()),
            author_type: AuthorType::Agent,
            trust_tier: TrustTier::Observed,
            source_hash: sha256_hex(fact_text.as_bytes()),
            external_ref: Some(format!("obs:{}", obs.id)),
            embedding: Some(emb),
        };
        pending_memories.push(rec);
    }

    // Phase C: Atomically commit quarantined memories + mark observations processed.
    let backup = store.snapshot.clone();
    let canonical_staging = ensure_room_exists(&mut store.snapshot, &staging_room)?;
    let mut created_ids = Vec::with_capacity(pending_memories.len());

    for mut rec in pending_memories {
        rec.room = Some(canonical_staging.clone());
        created_ids.push(rec.id.clone());
        store.snapshot.memories.insert(rec.id.clone(), rec);
    }

    for id in &claimed_ids {
        if let Some(obs) = store.snapshot.observations.get_mut(id) {
            obs.processed = true;
            obs.lease_until_ms = None;
            obs.batch_id = Some(batch_id.clone());
        }
    }

    push_timeline_event(
        &mut store.snapshot,
        "capture_batch",
        &batch_id,
        "mnema-capture",
        format!(
            "processed {} observations -> {} quarantined memories in '{}'",
            claimed_ids.len(),
            created_ids.len(),
            canonical_staging
        ),
    );

    let payload = JsonValue::object(vec![
        ("batch_id", JsonValue::Str(batch_id.clone())),
        ("processed", JsonValue::Int(claimed_ids.len() as i64)),
        ("created", JsonValue::Int(created_ids.len() as i64)),
        ("staging_room", JsonValue::Str(canonical_staging.clone())),
    ]);
    if let Err(err) = store.commit_frame("process_capture_batch", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(CaptureBatchReport {
        batch_id,
        observations_claimed: claimed_ids.len(),
        observations_processed: claimed_ids.len(),
        memories_created: created_ids,
        skipped_noise,
        skipped_tombstoned,
        staging_room: canonical_staging,
    })
}

/// Idempotently withdraw all quarantined memories created by `batch_id`.
///
/// Calling `withdraw_batch` multiple times with the same `batch_id` is safe and returns `Ok(0)`
/// on subsequent invocations.
pub fn withdraw_batch(
    store: &mut MnemaStore,
    batch_id: &str,
    actor: Option<&str>,
) -> Result<usize, MemoryError> {
    withdraw_batch_with_privacy(store, batch_id, actor, PrivacyMode::Redact)
}

/// Privacy-aware [`withdraw_batch`] that scans `actor` under `privacy_mode`.
pub fn withdraw_batch_with_privacy(
    store: &mut MnemaStore,
    batch_id: &str,
    actor: Option<&str>,
    privacy_mode: PrivacyMode,
) -> Result<usize, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let bid = batch_id.trim();
    if bid.is_empty() {
        return Err(MemoryError::InvalidInput("batch_id cannot be empty".into()));
    }
    let actor_clean = redact_field(actor.unwrap_or("admin"), privacy_mode, "actor")?;

    let batch_tag = format!("batch:{bid}");
    let target_ids: Vec<String> = store
        .snapshot
        .memories
        .values()
        .filter(|m| {
            !m.deprecated
                && (m.metadata.get("capture_batch_id").map(String::as_str) == Some(bid)
                    || m.tags.iter().any(|t| t == &batch_tag))
        })
        .map(|m| m.id.clone())
        .collect();

    if target_ids.is_empty() {
        return Ok(0);
    }

    let now = now_ms();
    let actor_str = actor_clean.as_str();
    let backup = store.snapshot.clone();

    for id in &target_ids {
        if let Some(mem) = store.snapshot.memories.get_mut(id) {
            deprecate_target_preserving_valid_until(
                mem,
                format!("capture batch withdrawn: {bid}"),
                now,
            );
        }
    }

    push_timeline_event(
        &mut store.snapshot,
        "capture_withdraw",
        bid,
        actor_str,
        format!("withdrew {} memories from batch '{bid}'", target_ids.len()),
    );

    let payload = JsonValue::object(vec![
        ("batch_id", JsonValue::Str(bid.to_string())),
        ("withdrawn", JsonValue::Int(target_ids.len() as i64)),
    ]);
    if let Err(err) = store.commit_frame("withdraw_batch", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(target_ids.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct ConstEmbedder;
    impl Embedder for ConstEmbedder {
        fn identity(&self) -> &str {
            "const-8"
        }
        fn dims(&self) -> usize {
            8
        }
        fn embed(&self, _text: &str) -> Result<Vec<f32>, String> {
            Ok(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        }
    }

    fn temp_home(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mnema_capture_test_{name}_{}", uuid_v7()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn p4_quarantine_tool_cap_dedup_lease_and_idempotent_withdraw() {
        let dir = temp_home("p4_flow");
        let mut store = MnemaStore::open(&dir).expect("open");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = ConstEmbedder;

        // Tool output > 2000 chars is cleanly capped to 2000 chars on UTF-8 boundary.
        let long_tool = format!("Decision: {}", "x".repeat(3000));
        let (obs_tool, inserted) =
            enqueue_observation(&mut store, &cfg, "s1", "tool", &long_tool, None)
                .expect("tool obs");
        assert!(inserted);
        assert_eq!(obs_tool.content.chars().count(), MAX_TOOL_CONTENT_CHARS);

        // Exact `(session_id, role, content)` duplicate is deduped!
        let (obs_dup, inserted_dup) =
            enqueue_observation(&mut store, &cfg, "s1", "tool", &long_tool, None).expect("dup obs");
        assert!(!inserted_dup);
        assert_eq!(obs_tool.id, obs_dup.id);

        // Salient user decision + pure noise observation.
        enqueue_observation(
            &mut store,
            &cfg,
            "s1",
            "user",
            "We decided to always keep capture writes quarantined in capture:inbox.",
            None,
        )
        .expect("salient");
        enqueue_observation(&mut store, &cfg, "s1", "user", "ok thanks", None).expect("noise");

        // Backpressure check.
        let bp = enqueue_observation(&mut store, &cfg, "s1", "user", "another msg", Some(2));
        assert!(matches!(bp, Err(MemoryError::PolicyDenied(_))));

        // Simulate a stale crashed lease on obs_tool (expired 16 min ago) -> must be reclaimed!
        let base_now = 1_700_000_000_000_i64;
        store
            .snapshot
            .observations
            .get_mut(&obs_tool.id)
            .unwrap()
            .lease_until_ms = Some(base_now - 1000);

        let report =
            process_capture_batch(&mut store, &cfg, &emb, 10, Some(base_now)).expect("process");
        assert_eq!(report.observations_claimed, 3);
        assert_eq!(report.staging_room, "capture:inbox");
        assert_eq!(report.skipped_noise, 1);
        assert_eq!(report.memories_created.len(), 2);

        // Verify strict quarantine invariants on every created memory!
        for id in &report.memories_created {
            let mem = &store.snapshot.memories[id];
            assert_eq!(mem.room.as_deref(), Some("capture:inbox"));
            assert_eq!(mem.author_type, AuthorType::Agent);
            assert_eq!(mem.trust_tier, TrustTier::Observed);
            assert_eq!(mem.source_type, SourceType::Capture);
            assert!(mem.tags.iter().any(|t| t == "unreviewed"));
        }

        // Idempotent batch withdrawal!
        let w1 = withdraw_batch(&mut store, &report.batch_id, Some("admin")).expect("withdraw 1");
        assert_eq!(w1, 2);
        let w2 = withdraw_batch(&mut store, &report.batch_id, Some("admin")).expect("withdraw 2");
        assert_eq!(w2, 0);

        // Active unexpired lease is NOT double-claimed; tombstoned fact is NEVER resurrected!
        crate::memory::tombstone_add(
            &mut store,
            "We decided to never store forbidden secrets in capture.",
            "banned",
            "admin",
        )
        .expect("tombstone");
        enqueue_observation(
            &mut store,
            &cfg,
            "s2",
            "user",
            "We decided to never store forbidden secrets in capture.",
            None,
        )
        .expect("banned obs");
        let (leased_obs, _) = enqueue_observation(
            &mut store,
            &cfg,
            "s2",
            "user",
            "We decided to enable strict clippy checks in CI.",
            None,
        )
        .expect("leased obs");
        store
            .snapshot
            .observations
            .get_mut(&leased_obs.id)
            .unwrap()
            .lease_until_ms = Some(base_now + 60_000);

        let r2 = process_capture_batch(&mut store, &cfg, &emb, 10, Some(base_now)).expect("p2");
        assert_eq!(r2.observations_claimed, 1);
        assert_eq!(r2.skipped_tombstoned, 1);
        assert!(r2.memories_created.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
