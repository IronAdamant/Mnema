//! Rooms (`category:title`), alias resolution, LycheeMemory V2 chronological topic segmentation,
//! LLM-free tag-cluster room summaries, and provenance-guarded segment consolidation.

use std::collections::{BTreeMap, BTreeSet};

use crate::docs::chunk_markdown_fence_aware;
use crate::embedder::Embedder;
use crate::memory::{
    add_edge_if_absent, cosine_similarity, push_timeline_event, resolve_memory_id,
    resolve_room_name, MemoryError,
};
use crate::store::MnemaStore;
use crate::types::{
    now_ms, AuthorType, DocumentRecord, EdgeType, MemoryRecord, MemoryType, RoomRecord, SourceType,
    StoreSnapshot, TrustTier,
};
use crate::velum::crypto::{sha256_hex, uuid_v7};
use crate::velum::json::JsonValue;

/// Default cosine drop threshold for LycheeMemory V2 room topic segmentation.
pub const DEFAULT_SEGMENT_COSINE_THRESHOLD: f64 = 0.45;

/// Hedge words that must NEVER be stripped or upgraded into certainty during consolidation.
const HEDGE_WORDS: &[&str] = &[
    "maybe",
    "possibly",
    "might",
    "unconfirmed",
    "tentative",
    "perhaps",
    "uncertain",
    "allegedly",
    "probably",
    "rumored",
    "unverified",
];

/// Management actions for [`manage_room`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoomAction {
    Rename { new_name: String },
    AddAlias { alias: String },
    RemoveAlias { alias: String },
    Describe { description: String },
    Delete { reassign_to: Option<String> },
}

/// Chronological semantic topic segment produced by [`room_segments`].
#[derive(Debug, Clone, PartialEq)]
pub struct RoomSegment {
    pub segment_idx: usize,
    pub start_ms: i64,
    pub end_ms: i64,
    pub memory_ids: Vec<String>,
    pub min_internal_cosine: f64,
    pub dominant_tags: Vec<String>,
}

impl RoomSegment {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("segment_idx", JsonValue::Int(self.segment_idx as i64)),
            ("start_ms", JsonValue::Int(self.start_ms)),
            ("end_ms", JsonValue::Int(self.end_ms)),
            (
                "memory_ids",
                JsonValue::Array(
                    self.memory_ids
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            ),
            (
                "min_internal_cosine",
                JsonValue::Float(self.min_internal_cosine),
            ),
            (
                "dominant_tags",
                JsonValue::Array(
                    self.dominant_tags
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            ),
        ])
    }
}

/// Parse a room name following the `category:title` convention.
/// Returns `(canonical_name, category, title)`.
pub fn parse_room_name(name: &str) -> Result<(String, String, String), MemoryError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(MemoryError::InvalidInput(
            "room name cannot be empty".into(),
        ));
    }
    if let Some((cat, title)) = trimmed.split_once(':') {
        let c = cat.trim();
        let t = title.trim();
        if c.is_empty() || t.is_empty() {
            return Err(MemoryError::InvalidInput(format!(
                "invalid room name '{trimmed}': expected non-empty 'category:title'"
            )));
        }
        Ok((format!("{c}:{t}"), c.to_string(), t.to_string()))
    } else {
        Ok((
            trimmed.to_string(),
            "general".to_string(),
            trimmed.to_string(),
        ))
    }
}

/// Resolve a room name or alias to its canonical room name.
pub fn resolve_room(store: &StoreSnapshot, name_or_alias: &str) -> String {
    resolve_room_name(store, name_or_alias)
}

/// Create a new room with optional aliases.
pub fn create_room(
    store: &mut MnemaStore,
    name: &str,
    description: &str,
    aliases: Vec<String>,
) -> Result<RoomRecord, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let (canonical, category, title) = parse_room_name(name)?;
    if store.snapshot.rooms.contains_key(&canonical)
        || store.snapshot.room_aliases.contains_key(&canonical)
    {
        return Err(MemoryError::InvalidInput(format!(
            "room or alias already exists: '{canonical}'"
        )));
    }

    let mut clean_aliases = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in aliases {
        let a = raw.trim();
        if a.is_empty() || a == canonical {
            continue;
        }
        if store.snapshot.rooms.contains_key(a) || store.snapshot.room_aliases.contains_key(a) {
            return Err(MemoryError::InvalidInput(format!(
                "alias collides with existing room or alias: '{a}'"
            )));
        }
        if seen.insert(a.to_string()) {
            clean_aliases.push(a.to_string());
        }
    }

    let now = now_ms();
    let rec = RoomRecord {
        id: uuid_v7(),
        name: canonical.clone(),
        category,
        title,
        description: description.trim().to_string(),
        aliases: clean_aliases.clone(),
        summary_doc_id: None,
        created_at_ms: now,
    };

    let backup = store.snapshot.clone();
    store.snapshot.rooms.insert(canonical.clone(), rec.clone());
    for a in &clean_aliases {
        store
            .snapshot
            .room_aliases
            .insert(a.clone(), canonical.clone());
    }
    push_timeline_event(
        &mut store.snapshot,
        "room_create",
        &canonical,
        "system",
        format!("created room '{canonical}'"),
    );

    let payload = JsonValue::object(vec![
        ("name", JsonValue::Str(canonical)),
        ("id", JsonValue::Str(rec.id.clone())),
    ]);
    if let Err(err) = store.commit_frame("create_room", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(rec)
}

/// Rename, alias, describe, or delete a room.
pub fn manage_room(
    store: &mut MnemaStore,
    room_name: &str,
    action: RoomAction,
) -> Result<JsonValue, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let canonical = resolve_room(&store.snapshot, room_name);
    if !store.snapshot.rooms.contains_key(&canonical) {
        return Err(MemoryError::NotFound(format!(
            "room not found: '{room_name}'"
        )));
    }

    let backup = store.snapshot.clone();
    let result_json = match action {
        RoomAction::Rename { new_name } => {
            let (new_canon, new_cat, new_title) = parse_room_name(&new_name)?;
            if new_canon != canonical
                && (store.snapshot.rooms.contains_key(&new_canon)
                    || store.snapshot.room_aliases.contains_key(&new_canon))
            {
                return Err(MemoryError::InvalidInput(format!(
                    "target room name already exists: '{new_canon}'"
                )));
            }
            let mut rec =
                store.snapshot.rooms.remove(&canonical).ok_or_else(|| {
                    MemoryError::NotFound(format!("room not found: '{canonical}'"))
                })?;
            rec.name = new_canon.clone();
            rec.category = new_cat;
            rec.title = new_title;
            if !rec.aliases.contains(&canonical) && canonical != new_canon {
                rec.aliases.push(canonical.clone());
            }

            // Re-point existing aliases and map old name as alias to new name.
            let old_aliases: Vec<String> = store
                .snapshot
                .room_aliases
                .iter()
                .filter(|(_, target)| *target == &canonical)
                .map(|(k, _)| k.clone())
                .collect();
            for alias in old_aliases {
                store.snapshot.room_aliases.insert(alias, new_canon.clone());
            }
            if canonical != new_canon {
                store
                    .snapshot
                    .room_aliases
                    .insert(canonical.clone(), new_canon.clone());
            }
            for mem in store.snapshot.memories.values_mut() {
                if mem.room.as_deref() == Some(canonical.as_str()) {
                    mem.room = Some(new_canon.clone());
                }
            }
            store.snapshot.rooms.insert(new_canon.clone(), rec);
            push_timeline_event(
                &mut store.snapshot,
                "room_rename",
                &new_canon,
                "system",
                format!("renamed '{canonical}' -> '{new_canon}'"),
            );
            JsonValue::object(vec![
                ("action", JsonValue::Str("rename".into())),
                ("old_name", JsonValue::Str(canonical)),
                ("new_name", JsonValue::Str(new_canon)),
            ])
        }
        RoomAction::AddAlias { alias } => {
            let a = alias.trim().to_string();
            if a.is_empty() || a == canonical {
                return Err(MemoryError::InvalidInput("invalid alias".into()));
            }
            if store.snapshot.rooms.contains_key(&a) || store.snapshot.room_aliases.contains_key(&a)
            {
                return Err(MemoryError::InvalidInput(format!(
                    "alias already exists: '{a}'"
                )));
            }
            store
                .snapshot
                .room_aliases
                .insert(a.clone(), canonical.clone());
            if let Some(rec) = store.snapshot.rooms.get_mut(&canonical) {
                if !rec.aliases.contains(&a) {
                    rec.aliases.push(a.clone());
                }
            }
            push_timeline_event(
                &mut store.snapshot,
                "room_add_alias",
                &canonical,
                "system",
                format!("added alias '{a}'"),
            );
            JsonValue::object(vec![
                ("action", JsonValue::Str("add_alias".into())),
                ("room", JsonValue::Str(canonical)),
                ("alias", JsonValue::Str(a)),
            ])
        }
        RoomAction::RemoveAlias { alias } => {
            let a = alias.trim();
            if store.snapshot.room_aliases.get(a).map(String::as_str) != Some(canonical.as_str()) {
                return Err(MemoryError::NotFound(format!(
                    "alias '{a}' not found for room '{canonical}'"
                )));
            }
            store.snapshot.room_aliases.remove(a);
            if let Some(rec) = store.snapshot.rooms.get_mut(&canonical) {
                rec.aliases.retain(|x| x != a);
            }
            push_timeline_event(
                &mut store.snapshot,
                "room_remove_alias",
                &canonical,
                "system",
                format!("removed alias '{a}'"),
            );
            JsonValue::object(vec![
                ("action", JsonValue::Str("remove_alias".into())),
                ("room", JsonValue::Str(canonical)),
                ("alias", JsonValue::Str(a.to_string())),
            ])
        }
        RoomAction::Describe { description } => {
            if let Some(rec) = store.snapshot.rooms.get_mut(&canonical) {
                rec.description = description.trim().to_string();
            }
            push_timeline_event(
                &mut store.snapshot,
                "room_describe",
                &canonical,
                "system",
                "updated room description".into(),
            );
            JsonValue::object(vec![
                ("action", JsonValue::Str("describe".into())),
                ("room", JsonValue::Str(canonical)),
                (
                    "description",
                    JsonValue::Str(description.trim().to_string()),
                ),
            ])
        }
        RoomAction::Delete { reassign_to } => {
            let target_room = match reassign_to {
                Some(ref t) if !t.trim().is_empty() => {
                    let resolved = resolve_room(&store.snapshot, t);
                    if resolved == canonical {
                        return Err(MemoryError::InvalidInput(
                            "cannot reassign deleted room to itself".into(),
                        ));
                    }
                    Some(resolved)
                }
                _ => None,
            };
            store.snapshot.rooms.remove(&canonical);
            store
                .snapshot
                .room_aliases
                .retain(|_, target| target != &canonical);
            let mut moved = 0usize;
            for mem in store.snapshot.memories.values_mut() {
                if mem.room.as_deref() == Some(canonical.as_str()) {
                    mem.room = target_room.clone();
                    moved += 1;
                }
            }
            push_timeline_event(
                &mut store.snapshot,
                "room_delete",
                &canonical,
                "system",
                format!("deleted room; affected {moved} memories"),
            );
            JsonValue::object(vec![
                ("action", JsonValue::Str("delete".into())),
                ("room", JsonValue::Str(canonical)),
                ("affected_memories", JsonValue::Int(moved as i64)),
            ])
        }
    };

    if let Err(err) = store.commit_frame("manage_room", &result_json) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(result_json)
}

/// Ensure a room record exists for `canonical_name` inside `snapshot.rooms`.
pub(crate) fn ensure_room_exists(
    snapshot: &mut StoreSnapshot,
    room_name: &str,
) -> Result<String, MemoryError> {
    let resolved = resolve_room(snapshot, room_name);
    let (canonical, category, title) = parse_room_name(&resolved)?;
    if !snapshot.rooms.contains_key(&canonical) {
        snapshot.rooms.insert(
            canonical.clone(),
            RoomRecord {
                id: uuid_v7(),
                name: canonical.clone(),
                category,
                title,
                description: String::new(),
                aliases: Vec::new(),
                summary_doc_id: None,
                created_at_ms: now_ms(),
            },
        );
    }
    Ok(canonical)
}

/// Assign a memory to a room (resolving aliases and creating the room record if absent).
pub fn link_memory_to_room(
    store: &mut MnemaStore,
    memory_id: &str,
    room_name: &str,
) -> Result<MemoryRecord, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let mem_id = resolve_memory_id(&store.snapshot, memory_id)?;
    let backup = store.snapshot.clone();
    let canonical = ensure_room_exists(&mut store.snapshot, room_name)?;

    let updated = {
        let mem = store
            .snapshot
            .memories
            .get_mut(&mem_id)
            .ok_or_else(|| MemoryError::NotFound(format!("memory not found: {mem_id}")))?;
        mem.room = Some(canonical.clone());
        mem.updated_at_ms = now_ms();
        mem.clone()
    };

    push_timeline_event(
        &mut store.snapshot,
        "room_link_memory",
        &mem_id,
        "system",
        format!("assigned to room '{canonical}'"),
    );

    let payload = JsonValue::object(vec![
        ("memory_id", JsonValue::Str(mem_id)),
        ("room", JsonValue::Str(canonical)),
    ]);
    if let Err(err) = store.commit_frame("link_memory_to_room", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(updated)
}

/// List memories belonging to a room (resolving aliases), newest-first.
pub fn room_memories(
    store: &StoreSnapshot,
    room_name: &str,
    include_deprecated: bool,
    limit: usize,
) -> Vec<MemoryRecord> {
    let canonical = resolve_room(store, room_name);
    let mut mems: Vec<MemoryRecord> = store
        .memories
        .values()
        .filter(|m| {
            if !include_deprecated && m.deprecated {
                return false;
            }
            m.room.as_deref() == Some(canonical.as_str())
        })
        .cloned()
        .collect();
    mems.sort_by(|a, b| {
        b.created_at_ms
            .cmp(&a.created_at_ms)
            .then_with(|| b.id.cmp(&a.id))
    });
    if limit > 0 {
        mems.truncate(limit);
    }
    mems
}

fn token_jaccard(a: &str, b: &str) -> f64 {
    let ta: BTreeSet<String> = a
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() >= 2)
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let tb: BTreeSet<String> = b
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() >= 2)
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if ta.is_empty() && tb.is_empty() {
        return 1.0;
    }
    let inter = ta.intersection(&tb).count();
    let union = ta.union(&tb).count();
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

fn pair_similarity(a: &MemoryRecord, b: &MemoryRecord) -> f64 {
    match (&a.embedding, &b.embedding) {
        (Some(ea), Some(eb)) if ea.len() == eb.len() && !ea.is_empty() => cosine_similarity(ea, eb),
        _ => token_jaccard(&a.content, &b.content),
    }
}

fn dominant_tags_for(mems: &[&MemoryRecord]) -> Vec<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for m in mems {
        for tag in &m.tags {
            *counts.entry(tag.clone()).or_insert(0) += 1;
        }
    }
    let mut pairs: Vec<(String, usize)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.into_iter().take(5).map(|(t, _)| t).collect()
}

/// LycheeMemory V2 chronological topic segmentation: splits consecutive live room memories
/// whenever cosine similarity drops below `split_threshold` (default `0.45`).
pub fn room_segments(
    store: &StoreSnapshot,
    room_name: &str,
    split_threshold: Option<f64>,
) -> Vec<RoomSegment> {
    let threshold = split_threshold.unwrap_or(DEFAULT_SEGMENT_COSINE_THRESHOLD);
    let canonical = resolve_room(store, room_name);

    let mut live: Vec<&MemoryRecord> = store
        .memories
        .values()
        .filter(|m| !m.deprecated && m.room.as_deref() == Some(canonical.as_str()))
        .collect();
    live.sort_by(|a, b| {
        a.created_at_ms
            .cmp(&b.created_at_ms)
            .then_with(|| a.id.cmp(&b.id))
    });

    if live.is_empty() {
        return Vec::new();
    }

    let mut segments: Vec<RoomSegment> = Vec::new();
    let mut cur_group: Vec<&MemoryRecord> = vec![live[0]];
    let mut cur_min_cos = 1.0_f64;

    for pair in live.windows(2) {
        let prev = pair[0];
        let curr = pair[1];
        let sim = pair_similarity(prev, curr);
        if sim < threshold {
            segments.push(RoomSegment {
                segment_idx: segments.len(),
                start_ms: cur_group.first().map(|m| m.created_at_ms).unwrap_or(0),
                end_ms: cur_group.last().map(|m| m.created_at_ms).unwrap_or(0),
                memory_ids: cur_group.iter().map(|m| m.id.clone()).collect(),
                min_internal_cosine: cur_min_cos,
                dominant_tags: dominant_tags_for(&cur_group),
            });
            cur_group = vec![curr];
            cur_min_cos = 1.0;
        } else {
            if sim < cur_min_cos {
                cur_min_cos = sim;
            }
            cur_group.push(curr);
        }
    }

    if !cur_group.is_empty() {
        segments.push(RoomSegment {
            segment_idx: segments.len(),
            start_ms: cur_group.first().map(|m| m.created_at_ms).unwrap_or(0),
            end_ms: cur_group.last().map(|m| m.created_at_ms).unwrap_or(0),
            memory_ids: cur_group.iter().map(|m| m.id.clone()).collect(),
            min_internal_cosine: cur_min_cos,
            dominant_tags: dominant_tags_for(&cur_group),
        });
    }

    segments
}

fn sanitize_slug_fragment(s: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

/// Generate an LLM-free tag-cluster room summary and optionally persist it as a
/// `room_summary_document` linked to `RoomRecord::summary_doc_id`.
pub fn room_summary(
    store: &mut MnemaStore,
    embedder: &dyn Embedder,
    room_name: &str,
    persist_doc: bool,
) -> Result<JsonValue, MemoryError> {
    let canonical = resolve_room(&store.snapshot, room_name);
    let mems = room_memories(&store.snapshot, &canonical, false, 0);
    let segments = room_segments(&store.snapshot, &canonical, None);

    let mut clusters: BTreeMap<String, Vec<&MemoryRecord>> = BTreeMap::new();
    for m in &mems {
        let key = m
            .tags
            .first()
            .cloned()
            .unwrap_or_else(|| "untagged".to_string());
        clusters.entry(key).or_default().push(m);
    }

    let mut md = format!("# Room Summary: {canonical}\n\n");
    md.push_str(&format!(
        "- Live memories: {}\n- Topic segments: {}\n\n",
        mems.len(),
        segments.len()
    ));

    let mut cluster_json = Vec::new();
    for (tag, group) in &clusters {
        md.push_str(&format!("## Tag: {tag} ({})\n\n", group.len()));
        for m in group.iter().take(10) {
            let line: String = m.content.replace('\n', " ").chars().take(180).collect();
            md.push_str(&format!("- [{}] {}\n", &m.id[..m.id.len().min(8)], line));
        }
        md.push('\n');
        cluster_json.push(JsonValue::object(vec![
            ("tag", JsonValue::Str(tag.clone())),
            ("count", JsonValue::Int(group.len() as i64)),
            (
                "memory_ids",
                JsonValue::Array(group.iter().map(|m| JsonValue::Str(m.id.clone())).collect()),
            ),
        ]));
    }

    let mut summary_doc_id: Option<String> = None;
    if persist_doc {
        if store.readonly {
            return Err(MemoryError::Storage("store is opened read-only".into()));
        }
        let backup = store.snapshot.clone();
        let canonical = ensure_room_exists(&mut store.snapshot, &canonical)?;
        let slug = format!("room-summary-{}", sanitize_slug_fragment(&canonical));
        let path = format!("rooms/{}", sanitize_slug_fragment(&canonical));

        let existing_doc_id = store
            .snapshot
            .rooms
            .get(&canonical)
            .and_then(|r| r.summary_doc_id.clone())
            .filter(|id| store.snapshot.documents.contains_key(id))
            .or_else(|| {
                store
                    .snapshot
                    .documents
                    .values()
                    .find(|d| d.slug == slug)
                    .map(|d| d.id.clone())
            });

        let now = now_ms();
        let doc_id = existing_doc_id.unwrap_or_else(uuid_v7);
        let created_at_ms = store
            .snapshot
            .documents
            .get(&doc_id)
            .map(|d| d.created_at_ms)
            .unwrap_or(now);

        let mut chunks = chunk_markdown_fence_aware(&md);
        for chunk in &mut chunks {
            let emb = embedder
                .embed(&chunk.text)
                .map_err(|e| MemoryError::Storage(format!("embedding failed: {e}")))?;
            chunk.embedding = Some(emb);
        }

        let doc = DocumentRecord {
            id: doc_id.clone(),
            slug,
            path,
            title: format!("Room Summary: {canonical}"),
            content: md.clone(),
            content_type: "room_summary_document".to_string(),
            tags: vec!["room-summary".to_string(), canonical.clone()],
            room: Some(canonical.clone()),
            depth: 2,
            created_at_ms,
            updated_at_ms: now,
            chunks,
        };

        store.snapshot.documents.insert(doc_id.clone(), doc);
        if let Some(room_rec) = store.snapshot.rooms.get_mut(&canonical) {
            room_rec.summary_doc_id = Some(doc_id.clone());
        }
        push_timeline_event(
            &mut store.snapshot,
            "room_summary",
            &canonical,
            "system",
            format!("persisted room_summary_document {doc_id}"),
        );
        let payload = JsonValue::object(vec![
            ("room", JsonValue::Str(canonical.clone())),
            ("summary_doc_id", JsonValue::Str(doc_id.clone())),
        ]);
        if let Err(err) = store.commit_frame("room_summary", &payload) {
            store.snapshot = backup;
            return Err(MemoryError::Storage(err));
        }
        summary_doc_id = Some(doc_id);
    }

    Ok(JsonValue::object(vec![
        ("room", JsonValue::Str(canonical)),
        ("memory_count", JsonValue::Int(mems.len() as i64)),
        ("segment_count", JsonValue::Int(segments.len() as i64)),
        (
            "segments",
            JsonValue::Array(segments.iter().map(RoomSegment::to_json).collect()),
        ),
        ("tag_clusters", JsonValue::Array(cluster_json)),
        ("summary_markdown", JsonValue::Str(md)),
        (
            "summary_doc_id",
            match summary_doc_id {
                Some(id) => JsonValue::Str(id),
                None => JsonValue::Null,
            },
        ),
    ]))
}

/// Detect hedge words in `text` using ASCII/Unicode alphanumeric word boundaries.
pub fn detect_hedge_words(text: &str) -> Vec<&'static str> {
    let words: BTreeSet<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect();
    let mut found = Vec::new();
    for &h in HEDGE_WORDS {
        if words.contains(h) {
            found.push(h);
        }
    }
    found
}

/// Provenance-guarded segment consolidation for a room.
///
/// Enforces:
/// 1. **TrustTier non-amplification**: `output.trust_tier = min(min_source_tier, TrustTier::Consolidated)`.
/// 2. **Hedge-word preservation guard**: if any source memory contains hedging (`maybe`, `possibly`,
///    `might`, `unconfirmed`, `tentative`, etc.), the consolidated summary explicitly preserves
///    hedging and never upgrades uncertain statements into assertions of fact.
pub fn consolidate_room(
    store: &mut MnemaStore,
    embedder: &dyn Embedder,
    room_name: &str,
    actor: Option<&str>,
) -> Result<Vec<MemoryRecord>, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let canonical = resolve_room(&store.snapshot, room_name);
    let segments = room_segments(&store.snapshot, &canonical, None);
    if segments.is_empty() {
        return Ok(Vec::new());
    }

    let now = now_ms();
    let actor_str = actor.unwrap_or("system");

    // Pre-compute consolidated drafts & embeddings before mutating snapshot.
    struct PendingConsolidation {
        record: MemoryRecord,
        source_ids: Vec<String>,
    }

    let mut pending: Vec<PendingConsolidation> = Vec::new();
    for seg in &segments {
        if seg.memory_ids.len() < 2 {
            continue;
        }
        let sources: Vec<&MemoryRecord> = seg
            .memory_ids
            .iter()
            .filter_map(|id| store.snapshot.memories.get(id))
            .filter(|m| !m.deprecated)
            .collect();
        if sources.len() < 2 {
            continue;
        }

        // Guard 1: TrustTier non-amplification!
        let min_source_tier = sources
            .iter()
            .map(|m| m.trust_tier)
            .min()
            .unwrap_or(TrustTier::External);
        let output_tier = min_source_tier.min(TrustTier::Consolidated);

        // Guard 2: Hedge-word preservation!
        let mut hedges: BTreeSet<&'static str> = BTreeSet::new();
        for src in &sources {
            for h in detect_hedge_words(&src.content) {
                hedges.insert(h);
            }
        }

        let bullets: Vec<String> = sources
            .iter()
            .map(|m| format!("- {}", m.content.trim()))
            .collect();

        let content = if !hedges.is_empty() {
            let hedge_list: Vec<&str> = hedges.into_iter().collect();
            format!(
                "Tentative/unconfirmed consolidated summary for {} (preserving source hedging: {}):\n{}",
                canonical,
                hedge_list.join(", "),
                bullets.join("\n")
            )
        } else {
            format!(
                "Consolidated summary for {} (segment {}):\n{}",
                canonical,
                seg.segment_idx,
                bullets.join("\n")
            )
        };

        let emb = embedder
            .embed(&content)
            .map_err(|e| MemoryError::Storage(format!("embedding failed: {e}")))?;

        let mut tags = vec!["consolidated".to_string()];
        for t in &seg.dominant_tags {
            if !tags.contains(t) {
                tags.push(t.clone());
            }
        }
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "consolidated_segment".to_string(),
            seg.segment_idx.to_string(),
        );
        metadata.insert("source_count".to_string(), sources.len().to_string());
        metadata.insert(
            "min_source_trust_tier".to_string(),
            min_source_tier.as_str().to_string(),
        );

        let record = MemoryRecord {
            id: uuid_v7(),
            content: content.clone(),
            tags,
            metadata,
            created_at_ms: now,
            updated_at_ms: now,
            access_count: 0,
            recall_count: 0,
            last_accessed_ms: now,
            deprecated: false,
            deprecate_reason: None,
            deprecated_at_ms: None,
            valid_from_ms: seg.start_ms,
            valid_until_ms: None,
            caller_valid_until_set: false,
            memory_type: MemoryType::Insight,
            importance: 0.65,
            pinned: false,
            room: Some(canonical.clone()),
            slug: None,
            source: Some(format!("consolidation:{canonical}:seg{}", seg.segment_idx)),
            source_type: SourceType::Session,
            author: Some(actor_str.to_string()),
            author_type: AuthorType::System,
            trust_tier: output_tier,
            source_hash: sha256_hex(content.as_bytes()),
            external_ref: None,
            embedding: Some(emb),
        };

        pending.push(PendingConsolidation {
            record,
            source_ids: sources.iter().map(|m| m.id.clone()).collect(),
        });
    }

    if pending.is_empty() {
        return Ok(Vec::new());
    }

    let backup = store.snapshot.clone();
    let _ = ensure_room_exists(&mut store.snapshot, &canonical)?;
    let mut created = Vec::with_capacity(pending.len());

    for item in pending {
        let new_id = item.record.id.clone();
        store
            .snapshot
            .memories
            .insert(new_id.clone(), item.record.clone());
        for src_id in &item.source_ids {
            let _ = add_edge_if_absent(
                &mut store.snapshot,
                &new_id,
                src_id,
                EdgeType::DerivedFrom,
                1.0,
                now,
                Some("room_consolidation".to_string()),
            );
            let _ = add_edge_if_absent(
                &mut store.snapshot,
                src_id,
                &new_id,
                EdgeType::ReferencedBy,
                1.0,
                now,
                None,
            );
        }
        push_timeline_event(
            &mut store.snapshot,
            "consolidate_room",
            &new_id,
            actor_str,
            format!(
                "consolidated {} memories in '{}' with trust_tier={}",
                item.source_ids.len(),
                canonical,
                item.record.trust_tier.as_str()
            ),
        );
        created.push(item.record);
    }

    let payload = JsonValue::object(vec![
        ("room", JsonValue::Str(canonical)),
        ("created_count", JsonValue::Int(created.len() as i64)),
    ]);
    if let Err(err) = store.commit_frame("consolidate_room", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(created)
}

/// Count tag frequencies across all live (non-deprecated) memories, sorted descending by frequency.
pub fn list_tags(store: &StoreSnapshot) -> Vec<(String, usize)> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for mem in store.memories.values() {
        if mem.deprecated {
            continue;
        }
        for tag in &mem.tags {
            *counts.entry(tag.clone()).or_insert(0) += 1;
        }
    }
    let mut pairs: Vec<(String, usize)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MnemaConfig;
    use crate::memory::{remember, RememberRequest, SessionState};
    use std::path::PathBuf;

    /// Deterministic topic embedder: words in group A map to dim 0, group B to dim 1.
    struct TopicEmbedder;
    impl Embedder for TopicEmbedder {
        fn identity(&self) -> &str {
            "topic-2d"
        }
        fn dims(&self) -> usize {
            2
        }
        fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
            let lower = text.to_ascii_lowercase();
            let a: f32 =
                if lower.contains("storage") || lower.contains("wal") || lower.contains("disk") {
                    1.0
                } else {
                    0.0
                };
            let b: f32 =
                if lower.contains("frontend") || lower.contains("css") || lower.contains("html") {
                    1.0
                } else {
                    0.0
                };
            let norm = (a * a + b * b).sqrt();
            if norm > 0.0 {
                Ok(vec![a / norm, b / norm])
            } else {
                Ok(vec![
                    std::f32::consts::FRAC_1_SQRT_2,
                    std::f32::consts::FRAC_1_SQRT_2,
                ])
            }
        }
    }

    fn temp_home(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mnema_rooms_test_{name}_{}", uuid_v7()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn lychee_v2_segments_split_at_cosine_drop_and_consolidate_guards() {
        let dir = temp_home("lychee_consolidate");
        let mut store = MnemaStore::open(&dir).expect("open");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = TopicEmbedder;
        let mut session = SessionState::new();

        create_room(
            &mut store,
            "eng:systems",
            "Systems engineering",
            vec!["sys".into()],
        )
        .expect("create_room");
        assert_eq!(resolve_room(&store.snapshot, "sys"), "eng:systems");

        // Segment 0: storage topic (cosine = 1.0 between m1 and m2), one has TrustTier::External & hedge word!
        let m1 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "WAL storage uses CRC32C framing on disk".into(),
                room: Some("sys".into()),
                tags: vec!["storage".into()],
                trust_tier: Some(TrustTier::Direct),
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
                content: "Maybe storage disk flush latency might spike under fsync".into(),
                room: Some("eng:systems".into()),
                tags: vec!["storage".into()],
                trust_tier: Some(TrustTier::External),
                ..Default::default()
            },
        )
        .expect("m2");

        // Segment 1: orthogonal frontend topic (cosine = 0.0 < 0.45 -> triggers segment split!).
        let m3 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Frontend HTML viewer avoids innerHTML completely".into(),
                room: Some("eng:systems".into()),
                tags: vec!["ui".into()],
                trust_tier: Some(TrustTier::Direct),
                ..Default::default()
            },
        )
        .expect("m3");
        let m4 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Frontend CSS layout uses grid for five tabs".into(),
                room: Some("eng:systems".into()),
                tags: vec!["ui".into()],
                trust_tier: Some(TrustTier::Direct),
                ..Default::default()
            },
        )
        .expect("m4");

        // Ensure deterministic chronological ordering.
        store
            .snapshot
            .memories
            .get_mut(&m1.id)
            .unwrap()
            .created_at_ms = 1000;
        store
            .snapshot
            .memories
            .get_mut(&m2.id)
            .unwrap()
            .created_at_ms = 2000;
        store
            .snapshot
            .memories
            .get_mut(&m3.id)
            .unwrap()
            .created_at_ms = 3000;
        store
            .snapshot
            .memories
            .get_mut(&m4.id)
            .unwrap()
            .created_at_ms = 4000;

        let segs = room_segments(&store.snapshot, "sys", None);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].memory_ids, vec![m1.id.clone(), m2.id.clone()]);
        assert_eq!(segs[1].memory_ids, vec![m3.id.clone(), m4.id.clone()]);

        // Consolidate and verify TrustTier non-amplification + hedge preservation!
        let created =
            consolidate_room(&mut store, &emb, "eng:systems", Some("test")).expect("consolidate");
        assert_eq!(created.len(), 2);

        // Segment 0 had External + Direct -> min(External, Consolidated) = External!
        assert_eq!(created[0].trust_tier, TrustTier::External);
        let lower0 = created[0].content.to_ascii_lowercase();
        assert!(lower0.contains("tentative") || lower0.contains("unconfirmed"));
        assert!(lower0.contains("maybe") && lower0.contains("might"));

        // Segment 1 had Direct + Direct -> min(Direct, Consolidated) = Consolidated!
        assert_eq!(created[1].trust_tier, TrustTier::Consolidated);

        // Room summary persistence.
        let summary = room_summary(&mut store, &emb, "eng:systems", true).expect("summary");
        let doc_id = summary
            .get("summary_doc_id")
            .and_then(|v| v.as_str())
            .expect("summary_doc_id");
        assert_eq!(
            store.snapshot.documents[doc_id].content_type,
            "room_summary_document"
        );

        let tags = list_tags(&store.snapshot);
        assert!(tags.iter().any(|(t, _)| t == "storage"));

        // Room management: alias, describe, rename, delete with reassignment.
        manage_room(
            &mut store,
            "sys",
            RoomAction::AddAlias {
                alias: "infra".into(),
            },
        )
        .expect("add alias");
        assert_eq!(resolve_room(&store.snapshot, "infra"), "eng:systems");

        manage_room(
            &mut store,
            "infra",
            RoomAction::Rename {
                new_name: "eng:core".into(),
            },
        )
        .expect("rename");
        assert_eq!(resolve_room(&store.snapshot, "eng:systems"), "eng:core");
        assert_eq!(resolve_room(&store.snapshot, "infra"), "eng:core");
        assert!(!room_memories(&store.snapshot, "eng:core", false, 0).is_empty());

        create_room(&mut store, "eng:archive", "Archive", vec![]).expect("archive room");
        manage_room(
            &mut store,
            "eng:core",
            RoomAction::Delete {
                reassign_to: Some("eng:archive".into()),
            },
        )
        .expect("delete with reassign");
        assert!(!store.snapshot.rooms.contains_key("eng:core"));
        assert!(!room_memories(&store.snapshot, "eng:archive", false, 0).is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
