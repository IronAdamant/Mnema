//! Resumable sliced 7-Phase Dream Cycle maintenance engine with fail-closed MCP admin gating,
//! unified importance rounding, asymmetric feedback (`+0.05` / `-0.10`), and permanent tombstone/timeline survival.

use std::collections::{BTreeMap, BTreeSet};

use crate::config::MnemaConfig;
use crate::memory::{add_edge_if_absent, cosine_similarity, push_timeline_event, MemoryError};
use crate::rooms::room_segments;
use crate::store::MnemaStore;
use crate::types::{now_ms, EdgeType, MaintenanceRun, MemoryRecord};
use crate::velum::crypto::uuid_v7;
use crate::velum::json::JsonValue;

/// Default minimum age (in days) before Dream Phase 6 may hard-delete deprecated/expired memories.
pub const DEFAULT_PRUNE_MIN_AGE_DAYS: u64 = 30;
const MS_PER_DAY: i64 = 86_400_000;

/// Positive reinforcement step for memory importance feedback.
pub const FEEDBACK_POSITIVE_DELTA: f64 = 0.05;
/// Asymmetric negative penalty step for memory importance feedback.
pub const FEEDBACK_NEGATIVE_DELTA: f64 = -0.10;

/// Unified 4-decimal rounding to avoid cross-platform floating-point drift.
pub fn round_importance(v: f64) -> f64 {
    let clamped = v.clamp(0.0, 1.0);
    (clamped * 10_000.0).round() / 10_000.0
}

/// Apply asymmetric feedback (`+0.05` positive / `-0.10` negative) with unified rounding.
pub fn apply_feedback_delta(current: f64, positive: bool) -> f64 {
    let delta = if positive {
        FEEDBACK_POSITIVE_DELTA
    } else {
        FEEDBACK_NEGATIVE_DELTA
    };
    round_importance(current + delta)
}

fn has_negation_cue(text: &str) -> bool {
    const NEGATIONS: &[&str] = &[
        "never",
        "not",
        "no",
        "dont",
        "don't",
        "cannot",
        "can't",
        "avoid",
        "disable",
        "disabled",
        "forbid",
        "forbidden",
        "deprecated",
        "stop",
    ];
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .any(|w| {
            let lw = w.to_ascii_lowercase();
            NEGATIONS.contains(&lw.as_str())
        })
}

fn l2_normalize_in_place(vec: &mut [f32]) -> bool {
    let norm_sq: f64 = vec.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if norm_sq <= 1e-12 {
        return false;
    }
    let norm = norm_sq.sqrt();
    if (norm - 1.0).abs() <= 1e-4 {
        return false;
    }
    for x in vec.iter_mut() {
        *x = (f64::from(*x) / norm) as f32;
    }
    true
}

fn run_phase_1_dedupe_overlap(store: &mut MnemaStore, dry_run: bool, now: i64) -> String {
    struct LiveOverlapItem {
        id: String,
        room: Option<String>,
        source_hash: String,
        embedding: Option<Vec<f32>>,
    }

    let live: Vec<LiveOverlapItem> = store
        .snapshot
        .memories
        .values()
        .filter(|m| !m.deprecated)
        .map(|m| LiveOverlapItem {
            id: m.id.clone(),
            room: m.room.clone(),
            source_hash: m.source_hash.clone(),
            embedding: m.embedding.clone(),
        })
        .collect();

    let mut exact_pairs = 0usize;
    let mut near_pairs = 0usize;
    let mut linked = 0usize;

    for i in 0..live.len() {
        for j in (i + 1)..live.len() {
            if live[i].room != live[j].room {
                continue;
            }
            let same_hash = live[i].source_hash == live[j].source_hash;
            let sim = match (&live[i].embedding, &live[j].embedding) {
                (Some(a), Some(b)) => cosine_similarity(a, b),
                _ => 0.0,
            };
            if same_hash {
                exact_pairs += 1;
            }
            if same_hash || sim >= 0.95 {
                near_pairs += 1;
                if !dry_run {
                    let (_, created) = add_edge_if_absent(
                        &mut store.snapshot,
                        &live[i].id,
                        &live[j].id,
                        EdgeType::RelatedTo,
                        sim.max(0.95),
                        now,
                        Some("dream_overlap_scan".to_string()),
                    );
                    if created {
                        linked += 1;
                    }
                }
            }
        }
    }

    format!(
        "phase 1 (dedupe_overlap_scan): exact_hash_pairs={exact_pairs}, overlap_pairs={near_pairs}, overlap_links_added={linked}, dry_run={dry_run}"
    )
}

fn run_phase_2_contradiction_audit(store: &mut MnemaStore, dry_run: bool) -> String {
    let mut by_room: BTreeMap<Option<String>, Vec<&MemoryRecord>> = BTreeMap::new();
    for m in store.snapshot.memories.values() {
        if !m.deprecated {
            by_room.entry(m.room.clone()).or_default().push(m);
        }
    }

    let mut polarity_candidates = 0usize;
    let existing_contradictions = store
        .snapshot
        .memory_edges
        .iter()
        .filter(|e| e.edge_type == EdgeType::Contradicts)
        .count();

    for mems in by_room.values() {
        for i in 0..mems.len() {
            for j in (i + 1)..mems.len() {
                let (a, b) = (mems[i], mems[j]);
                let sim = match (&a.embedding, &b.embedding) {
                    (Some(ea), Some(eb)) => cosine_similarity(ea, eb),
                    _ => 0.0,
                };
                if sim >= 0.72 && (has_negation_cue(&a.content) != has_negation_cue(&b.content)) {
                    polarity_candidates += 1;
                }
            }
        }
    }

    format!(
        "phase 2 (contradiction_audit): existing_contradictions={existing_contradictions}, polarity_candidates={polarity_candidates}, dry_run={dry_run}"
    )
}

fn run_phase_3_aging_importance(store: &mut MnemaStore, dry_run: bool, now: i64) -> String {
    let mut contradiction_counts: BTreeMap<String, u64> = BTreeMap::new();
    for edge in &store.snapshot.memory_edges {
        if edge.edge_type == EdgeType::Contradicts {
            *contradiction_counts
                .entry(edge.source_id.clone())
                .or_insert(0) += 1;
            *contradiction_counts
                .entry(edge.target_id.clone())
                .or_insert(0) += 1;
        }
    }

    let mut recalculated = 0usize;
    let ms_per_day = 86_400_000.0_f64;

    for mem in store.snapshot.memories.values_mut() {
        if mem.deprecated {
            continue;
        }
        let age_days = ((now - mem.last_accessed_ms).max(0) as f64) / ms_per_day;
        let tau = mem.memory_type.recency_tau_days().max(1.0);
        let decay = (-age_days / tau).exp();

        let pos_steps = mem.recall_count.min(6) as f64 * FEEDBACK_POSITIVE_DELTA;
        let neg_steps = contradiction_counts
            .get(&mem.id)
            .copied()
            .unwrap_or(0)
            .min(5) as f64
            * FEEDBACK_NEGATIVE_DELTA;

        let base = if mem.pinned {
            mem.importance.max(0.8)
        } else {
            mem.importance * (0.65 + 0.35 * decay)
        };
        let next = round_importance(base + pos_steps + neg_steps);
        let final_imp = if mem.pinned { next.max(0.8) } else { next };

        if (final_imp - mem.importance).abs() >= 1e-4 {
            recalculated += 1;
            if !dry_run {
                mem.importance = final_imp;
                mem.updated_at_ms = now;
            }
        }
    }

    format!("phase 3 (aging_importance_recalc): adjusted={recalculated}, dry_run={dry_run}")
}

fn run_phase_4_orphan_link_hygiene(store: &mut MnemaStore, dry_run: bool) -> String {
    let mem_ids: BTreeSet<String> = store.snapshot.memories.keys().cloned().collect();
    let doc_ids: BTreeSet<String> = store.snapshot.documents.keys().cloned().collect();

    let dangling_mem_edges = store
        .snapshot
        .memory_edges
        .iter()
        .filter(|e| !mem_ids.contains(&e.source_id) || !mem_ids.contains(&e.target_id))
        .count();
    let dangling_doc_edges = store
        .snapshot
        .memory_doc_edges
        .iter()
        .filter(|e| !mem_ids.contains(&e.memory_id) || !doc_ids.contains(&e.doc_id))
        .count();
    let dangling_graph_edges = store
        .snapshot
        .memory_graph_edges
        .iter()
        .filter(|e| !mem_ids.contains(&e.memory_id))
        .count();

    if !dry_run {
        store
            .snapshot
            .memory_edges
            .retain(|e| mem_ids.contains(&e.source_id) && mem_ids.contains(&e.target_id));
        store
            .snapshot
            .memory_doc_edges
            .retain(|e| mem_ids.contains(&e.memory_id) && doc_ids.contains(&e.doc_id));
        store
            .snapshot
            .memory_graph_edges
            .retain(|e| mem_ids.contains(&e.memory_id));
    }

    let mut connected: BTreeSet<&str> = BTreeSet::new();
    for e in &store.snapshot.memory_edges {
        connected.insert(e.source_id.as_str());
        connected.insert(e.target_id.as_str());
    }
    let orphan_memories = store
        .snapshot
        .memories
        .values()
        .filter(|m| !m.deprecated && m.room.is_none() && !connected.contains(m.id.as_str()))
        .count();

    format!(
        "phase 4 (orphan_link_hygiene): dangling_mem_edges={dangling_mem_edges}, dangling_doc_edges={dangling_doc_edges}, dangling_graph_edges={dangling_graph_edges}, orphan_memories={orphan_memories}, dry_run={dry_run}"
    )
}

fn run_phase_5_room_segment_refresh(store: &MnemaStore, dry_run: bool) -> String {
    let mut room_names: BTreeSet<String> = store.snapshot.rooms.keys().cloned().collect();
    for mem in store.snapshot.memories.values() {
        if let Some(ref r) = mem.room {
            room_names.insert(r.clone());
        }
    }
    let mut total_segments = 0usize;
    for room in &room_names {
        total_segments += room_segments(&store.snapshot, room, None).len();
    }
    format!(
        "phase 5 (room_segment_refresh): rooms_scanned={}, total_segments={total_segments}, dry_run={dry_run}",
        room_names.len()
    )
}

fn run_phase_6_prune_stale(
    store: &mut MnemaStore,
    dry_run: bool,
    now: i64,
    min_age_days: u64,
) -> (String, Vec<String>) {
    // Identify memories referenced by any live memory edge so we NEVER prune referenced memories.
    let live_ids: BTreeSet<String> = store
        .snapshot
        .memories
        .values()
        .filter(|m| !m.deprecated)
        .map(|m| m.id.clone())
        .collect();

    let mut referenced_by_live: BTreeSet<String> = BTreeSet::new();
    for edge in &store.snapshot.memory_edges {
        if live_ids.contains(&edge.source_id) {
            referenced_by_live.insert(edge.target_id.clone());
        }
        if live_ids.contains(&edge.target_id) {
            referenced_by_live.insert(edge.source_id.clone());
        }
    }

    let min_age_ms = (min_age_days as i64).saturating_mul(MS_PER_DAY);
    let mut prunable: Vec<String> = Vec::new();
    let mut kept_young: usize = 0;
    for (id, mem) in &store.snapshot.memories {
        if mem.pinned || referenced_by_live.contains(id) {
            continue;
        }
        let dep_ts = mem.deprecated_at_ms.unwrap_or(mem.updated_at_ms);
        let dep_old_enough = now.saturating_sub(dep_ts) >= min_age_ms;
        let stale_deprecated = mem.deprecated && dep_old_enough;
        let stale_expired = mem
            .valid_until_ms
            .is_some_and(|u| u < now && now.saturating_sub(u) >= min_age_ms)
            && mem.importance < 0.2
            && mem.access_count == 0;
        if stale_deprecated || stale_expired {
            prunable.push(id.clone());
        } else if mem.deprecated {
            kept_young += 1;
        }
    }
    prunable.sort();

    // HARD INVARIANT: NEVER prune tombstones, timeline, or skill_ledger!
    let tombstone_count = store.snapshot.tombstones.len();
    let timeline_count = store.snapshot.timeline.len();

    let removed_ids = if !dry_run && !prunable.is_empty() {
        let drop_set: BTreeSet<&str> = prunable.iter().map(String::as_str).collect();
        store
            .snapshot
            .memories
            .retain(|id, _| !drop_set.contains(id.as_str()));
        store.snapshot.memory_edges.retain(|e| {
            !drop_set.contains(e.source_id.as_str()) && !drop_set.contains(e.target_id.as_str())
        });
        store
            .snapshot
            .memory_doc_edges
            .retain(|e| !drop_set.contains(e.memory_id.as_str()));
        store
            .snapshot
            .memory_graph_edges
            .retain(|e| !drop_set.contains(e.memory_id.as_str()));
        prunable.clone()
    } else {
        Vec::new()
    };

    let removed_summary = if prunable.is_empty() {
        "none".to_string()
    } else {
        prunable.join(",")
    };
    let note = format!(
        "phase 6 (prune_stale): pruned={}, min_age_days={min_age_days}, kept_young={kept_young}, removed_ids=[{removed_summary}], tombstones_preserved={tombstone_count}, timeline_preserved={timeline_count}, dry_run={dry_run}",
        prunable.len()
    );
    (note, removed_ids)
}

fn run_phase_7_compact(store: &mut MnemaStore, dry_run: bool) -> Result<String, MemoryError> {
    let mut renormalized = 0usize;
    if !dry_run {
        for mem in store.snapshot.memories.values_mut() {
            if let Some(ref mut emb) = mem.embedding {
                if l2_normalize_in_place(emb) {
                    renormalized += 1;
                }
            }
        }
        store.compact().map_err(MemoryError::Storage)?;
    }
    Ok(format!(
        "phase 7 (vector_snapshot_compaction): vectors_renormalized={renormalized}, compacted={}, dry_run={dry_run}",
        !dry_run
    ))
}

/// Run (or resume) the sliced 7-Phase Dream Cycle using `cfg.admin_policy.prune_min_age_days`.
pub fn run_dream(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    dry_run: bool,
    max_slices: usize,
    resume_run_id: Option<&str>,
    is_mcp_call: bool,
) -> Result<MaintenanceRun, MemoryError> {
    run_dream_with_min_age(
        store,
        cfg,
        dry_run,
        max_slices,
        resume_run_id,
        is_mcp_call,
        cfg.admin_policy.prune_min_age_days,
    )
}

/// Run (or resume) the sliced 7-Phase Dream Cycle with an explicit `min_age_days` floor for Phase 6.
///
/// Enforces fail-closed MCP gating: if `is_mcp_call && !dry_run && !cfg.admin_policy.allow_mcp_dream_apply`,
/// returns `Err(MemoryError::PolicyDenied)`.
pub fn run_dream_with_min_age(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    dry_run: bool,
    max_slices: usize,
    resume_run_id: Option<&str>,
    is_mcp_call: bool,
    min_age_days: u64,
) -> Result<MaintenanceRun, MemoryError> {
    if is_mcp_call && !dry_run && !cfg.admin_policy.allow_mcp_dream_apply {
        return Err(MemoryError::PolicyDenied(
            "admin_policy: dream apply over MCP is disabled (use dry_run=true or CLI)".into(),
        ));
    }
    if !dry_run && store.readonly {
        return Err(MemoryError::Storage(
            "cannot apply dream maintenance on read-only store".into(),
        ));
    }

    let now = now_ms();
    let existing_idx = match resume_run_id {
        Some(rid) => {
            let trimmed = rid.trim();
            let pos = store
                .snapshot
                .maintenance_runs
                .iter()
                .position(|r| r.run_id == trimmed || r.run_id.starts_with(trimmed));
            match pos {
                Some(idx) => Some(idx),
                None => {
                    return Err(MemoryError::NotFound(format!(
                        "maintenance run not found: '{trimmed}'"
                    )))
                }
            }
        }
        None => None,
    };

    let mut run = if let Some(idx) = existing_idx {
        let r = store.snapshot.maintenance_runs[idx].clone();
        if r.completed_at_ms.is_some() {
            return Ok(r);
        }
        r
    } else {
        MaintenanceRun {
            run_id: uuid_v7(),
            started_at_ms: now,
            completed_at_ms: None,
            dry_run,
            current_phase: 1,
            slices_completed: 0,
            notes: Vec::new(),
            pruned_ids: Vec::new(),
        }
    };

    // Preserve the resumed run's dry_run guard if caller passed dry_run=false on MCP.
    let effective_dry_run = dry_run || run.dry_run;
    run.dry_run = effective_dry_run;

    let slice_budget = if max_slices == 0 { 7 } else { max_slices };
    let backup = store.snapshot.clone();

    let mut executed = 0usize;
    while executed < slice_budget && run.completed_at_ms.is_none() {
        let phase = run.current_phase.clamp(1, 7);
        let note = match phase {
            1 => run_phase_1_dedupe_overlap(store, effective_dry_run, now),
            2 => run_phase_2_contradiction_audit(store, effective_dry_run),
            3 => run_phase_3_aging_importance(store, effective_dry_run, now),
            4 => run_phase_4_orphan_link_hygiene(store, effective_dry_run),
            5 => run_phase_5_room_segment_refresh(store, effective_dry_run),
            6 => {
                let (note, removed) =
                    run_phase_6_prune_stale(store, effective_dry_run, now, min_age_days);
                run.pruned_ids.extend(removed);
                note
            }
            _ => run_phase_7_compact(store, effective_dry_run)?,
        };
        run.notes.push(note);
        run.slices_completed = run.slices_completed.saturating_add(1);
        executed += 1;

        if phase >= 7 {
            run.current_phase = 7;
            run.completed_at_ms = Some(now_ms());
        } else {
            run.current_phase = phase + 1;
        }
    }

    if !store.readonly {
        if let Some(idx) = existing_idx {
            store.snapshot.maintenance_runs[idx] = run.clone();
        } else {
            store.snapshot.maintenance_runs.push(run.clone());
        }
        push_timeline_event(
            &mut store.snapshot,
            "dream_cycle",
            &run.run_id,
            if is_mcp_call { "mcp" } else { "cli" },
            format!(
                "dry_run={}, phase={}, slices={}, completed={}",
                run.dry_run,
                run.current_phase,
                run.slices_completed,
                run.completed_at_ms.is_some()
            ),
        );
        let payload = JsonValue::object(vec![
            ("run_id", JsonValue::Str(run.run_id.clone())),
            ("dry_run", JsonValue::Bool(run.dry_run)),
            (
                "current_phase",
                JsonValue::Int(i64::from(run.current_phase)),
            ),
            (
                "slices_completed",
                JsonValue::Int(i64::from(run.slices_completed)),
            ),
        ]);
        if let Err(err) = store.commit_frame("dream_cycle", &payload) {
            store.snapshot = backup;
            return Err(MemoryError::Storage(err));
        }
    }

    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::Embedder;
    use crate::memory::{forget_memory, remember, RememberRequest, SessionState};
    use std::path::PathBuf;

    struct SimpleEmbedder;
    impl Embedder for SimpleEmbedder {
        fn identity(&self) -> &str {
            "simple-4"
        }
        fn dims(&self) -> usize {
            4
        }
        fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
            let l = text.len() as f32;
            let norm = (1.0 + l * l).sqrt();
            Ok(vec![1.0 / norm, l / norm, 0.0, 0.0])
        }
    }

    fn temp_home(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mnema_dream_test_{name}_{}", uuid_v7()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn mcp_dream_apply_fails_closed_by_default() {
        let dir = temp_home("mcp_gate");
        let mut store = MnemaStore::open(&dir).expect("open");
        let cfg = MnemaConfig::verbatim_default(dir.clone());

        let denied = run_dream(&mut store, &cfg, false, 7, None, true);
        assert!(matches!(denied, Err(MemoryError::PolicyDenied(_))));

        // Dry-run over MCP is permitted.
        let dry = run_dream(&mut store, &cfg, true, 3, None, true).expect("dry run");
        assert!(dry.dry_run);
        assert_eq!(dry.slices_completed, 3);
        assert!(dry.completed_at_ms.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resumable_slices_prune_stale_while_preserving_tombstones_and_pinned() {
        let dir = temp_home("resume_prune");
        let mut store = MnemaStore::open(&dir).expect("open");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = SimpleEmbedder;
        let mut session = SessionState::new();

        let pinned = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Pinned immutable rule".into(),
                pinned: true,
                ..Default::default()
            },
        )
        .expect("pinned");

        let doomed = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Secret value to tombstone and prune".into(),
                ..Default::default()
            },
        )
        .expect("doomed");

        forget_memory(&mut store, &doomed.id, true, "ban value", Some("admin"))
            .expect("forget with tombstone");
        assert_eq!(store.snapshot.tombstones.len(), 1);
        let timeline_before = store.snapshot.timeline.len();

        // Young deprecated memory (< 30 days) MUST NOT be hard-deleted by default dream apply!
        let young_run = run_dream(&mut store, &cfg, false, 7, None, false).expect("young dream");
        assert!(
            store.snapshot.memories.contains_key(&doomed.id),
            "recently forgotten memory must be preserved when younger than min_age_days"
        );
        assert!(young_run.pruned_ids.is_empty());

        // Age the deprecated record past 30 days so Phase 6 may prune it and report its ID.
        if let Some(m) = store.snapshot.memories.get_mut(&doomed.id) {
            let old_ts = now_ms() - 35 * MS_PER_DAY;
            m.deprecated_at_ms = Some(old_ts);
            m.updated_at_ms = old_ts;
        }

        // Execute first 3 slices via CLI (apply mode).
        let run1 = run_dream(&mut store, &cfg, false, 3, None, false).expect("slices 1..3");
        assert_eq!(run1.slices_completed, 3);
        assert_eq!(run1.current_phase, 4);
        assert!(run1.completed_at_ms.is_none());

        // Resume remaining 4 slices.
        let run2 =
            run_dream(&mut store, &cfg, false, 4, Some(&run1.run_id), false).expect("slices 4..7");
        assert_eq!(run2.slices_completed, 7);
        assert!(run2.completed_at_ms.is_some());
        assert_eq!(run2.notes.len(), 7);

        // Aged stale unreferenced deprecated memory was pruned & reported, pinned survived,
        // and permanent tombstone + timeline survived Phase 6!
        assert!(!store.snapshot.memories.contains_key(&doomed.id));
        assert!(run2.pruned_ids.contains(&doomed.id));
        assert!(run2.notes[5].contains(&doomed.id));
        assert!(store.snapshot.memories.contains_key(&pinned.id));
        assert_eq!(store.snapshot.tombstones.len(), 1);
        assert!(store.snapshot.timeline.len() >= timeline_before);

        // Asymmetric feedback check.
        assert_eq!(apply_feedback_delta(0.5, true), 0.55);
        assert_eq!(apply_feedback_delta(0.5, false), 0.4);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
