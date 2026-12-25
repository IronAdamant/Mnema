//! Strictly separated knowledge graph edges (`memory_edges`, `memory_doc_edges`,
//! `memory_graph_edges`) and in-process `mnema_related` BFS neighborhood traversal.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::memory::{
    add_edge_if_absent, deprecate_target_preserving_valid_until, push_timeline_event, redact_field,
    resolve_memory_id, should_add_inverse_referenced_by, MemoryError,
};
use crate::store::MnemaStore;
use crate::types::{now_ms, EdgeType, MemoryDocEdge, MemoryEdge, MemoryGraphEdge, StoreSnapshot};
use crate::velum::json::JsonValue;
use crate::velum::privacy::PrivacyMode;

fn resolve_doc_id(snapshot: &StoreSnapshot, doc_id_or_slug: &str) -> Result<String, MemoryError> {
    let needle = doc_id_or_slug.trim();
    if needle.is_empty() {
        return Err(MemoryError::InvalidInput("doc_id cannot be empty".into()));
    }
    if snapshot.documents.contains_key(needle) {
        return Ok(needle.to_string());
    }
    if let Some(doc) = snapshot
        .documents
        .values()
        .find(|d| d.slug.eq_ignore_ascii_case(needle))
    {
        return Ok(doc.id.clone());
    }
    let matches: Vec<&String> = snapshot
        .documents
        .keys()
        .filter(|k| k.starts_with(needle))
        .collect();
    match matches.len() {
        0 => Err(MemoryError::NotFound(format!(
            "document not found: {needle}"
        ))),
        1 => Ok(matches[0].clone()),
        n => Err(MemoryError::InvalidInput(format!(
            "ambiguous document id prefix '{needle}' matched {n} documents"
        ))),
    }
}

/// Idempotently create a directed memory-to-memory edge in `store.snapshot.memory_edges`.
///
/// Prefix-resolves both `source` and `target`, rejects self-loops and missing IDs, and
/// rejects doc/graph edge types (which belong in `memory_doc_edges` / `memory_graph_edges`).
pub fn link_memories(
    store: &mut MnemaStore,
    source: &str,
    target: &str,
    edge_type: EdgeType,
    context: Option<String>,
) -> Result<MemoryEdge, MemoryError> {
    link_memories_with_privacy(
        store,
        source,
        target,
        edge_type,
        context,
        PrivacyMode::Redact,
    )
}

/// Privacy-aware [`link_memories`] scanning optional edge `context` under `privacy_mode`.
pub fn link_memories_with_privacy(
    store: &mut MnemaStore,
    source: &str,
    target: &str,
    edge_type: EdgeType,
    context: Option<String>,
    privacy_mode: PrivacyMode,
) -> Result<MemoryEdge, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    if matches!(
        edge_type,
        EdgeType::ReferencesDoc | EdgeType::ReferencesGraph
    ) {
        return Err(MemoryError::InvalidInput(
            "use link_doc or link_atlas for document and graph edges".into(),
        ));
    }

    let clean_context = match context {
        Some(c) => Some(redact_field(&c, privacy_mode, "edge context")?),
        None => None,
    };

    let src_id = resolve_memory_id(&store.snapshot, source)?;
    let tgt_id = resolve_memory_id(&store.snapshot, target)?;
    if src_id == tgt_id {
        return Err(MemoryError::InvalidInput(
            "self-loop edge is not allowed".into(),
        ));
    }

    // Idempotent fast-path if the exact directed edge already exists.
    if let Some(existing) = store
        .snapshot
        .memory_edges
        .iter()
        .find(|e| e.source_id == src_id && e.target_id == tgt_id && e.edge_type == edge_type)
    {
        return Ok(existing.clone());
    }

    let now = now_ms();
    let backup = store.snapshot.clone();

    let (edge, created) = add_edge_if_absent(
        &mut store.snapshot,
        &src_id,
        &tgt_id,
        edge_type,
        1.0,
        now,
        clean_context,
    );

    if should_add_inverse_referenced_by(edge_type) {
        let _ = add_edge_if_absent(
            &mut store.snapshot,
            &tgt_id,
            &src_id,
            EdgeType::ReferencedBy,
            1.0,
            now,
            None,
        );
    }

    if edge_type == EdgeType::Supersedes {
        if let Some(target_mem) = store.snapshot.memories.get_mut(&tgt_id) {
            deprecate_target_preserving_valid_until(
                target_mem,
                format!("superseded by {src_id}"),
                now,
            );
        }
    }

    if created {
        if edge_type == EdgeType::Contradicts {
            push_timeline_event(
                &mut store.snapshot,
                "contradiction",
                &edge.id,
                "system",
                format!("{src_id} contradicts {tgt_id}"),
            );
        } else {
            push_timeline_event(
                &mut store.snapshot,
                "link_memories",
                &edge.id,
                "system",
                format!("{src_id} -[{}]-> {tgt_id}", edge_type.as_str()),
            );
        }
    }

    let payload = JsonValue::object(vec![
        ("edge_id", JsonValue::Str(edge.id.clone())),
        ("source_id", JsonValue::Str(src_id)),
        ("target_id", JsonValue::Str(tgt_id)),
        ("edge_type", JsonValue::Str(edge_type.as_str().to_string())),
    ]);
    if let Err(err) = store.commit_frame("link_memories", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(edge)
}

/// Idempotently create a memory-to-document edge strictly inside `store.snapshot.memory_doc_edges`.
pub fn link_doc(
    store: &mut MnemaStore,
    memory_id: &str,
    doc_id: &str,
    relation: &str,
) -> Result<MemoryDocEdge, MemoryError> {
    link_doc_with_privacy(store, memory_id, doc_id, relation, PrivacyMode::Redact)
}

/// Privacy-aware [`link_doc`] scanning `relation` under `privacy_mode`.
pub fn link_doc_with_privacy(
    store: &mut MnemaStore,
    memory_id: &str,
    doc_id: &str,
    relation: &str,
    privacy_mode: PrivacyMode,
) -> Result<MemoryDocEdge, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let rel_raw = relation.trim();
    if rel_raw.is_empty() {
        return Err(MemoryError::InvalidInput("relation cannot be empty".into()));
    }
    let rel = redact_field(rel_raw, privacy_mode, "edge relation")?;
    let mem_id = resolve_memory_id(&store.snapshot, memory_id)?;
    let resolved_doc = resolve_doc_id(&store.snapshot, doc_id)?;

    if let Some(existing) = store
        .snapshot
        .memory_doc_edges
        .iter()
        .find(|e| e.memory_id == mem_id && e.doc_id == resolved_doc && e.relation == rel)
    {
        return Ok(existing.clone());
    }

    let now = now_ms();
    let edge = MemoryDocEdge {
        memory_id: mem_id.clone(),
        doc_id: resolved_doc.clone(),
        relation: rel.clone(),
        created_at_ms: now,
    };

    let backup = store.snapshot.clone();
    store.snapshot.memory_doc_edges.push(edge.clone());
    push_timeline_event(
        &mut store.snapshot,
        "link_doc",
        &mem_id,
        "system",
        format!("{mem_id} -[{rel}]-> doc:{resolved_doc}"),
    );

    let payload = JsonValue::object(vec![
        ("memory_id", JsonValue::Str(mem_id)),
        ("doc_id", JsonValue::Str(resolved_doc)),
        ("relation", JsonValue::Str(rel)),
    ]);
    if let Err(err) = store.commit_frame("link_doc", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(edge)
}

/// Idempotently create a memory-to-Atlas-node edge (`atlas:<repo>::<node_id>`) strictly inside
/// `store.snapshot.memory_graph_edges`.
pub fn link_atlas(
    store: &mut MnemaStore,
    memory_id: &str,
    atlas_ref: &str,
    relation: &str,
) -> Result<MemoryGraphEdge, MemoryError> {
    link_atlas_with_privacy(store, memory_id, atlas_ref, relation, PrivacyMode::Redact)
}

/// Privacy-aware [`link_atlas`] scanning `atlas_ref` and `relation` under `privacy_mode`.
pub fn link_atlas_with_privacy(
    store: &mut MnemaStore,
    memory_id: &str,
    atlas_ref: &str,
    relation: &str,
    privacy_mode: PrivacyMode,
) -> Result<MemoryGraphEdge, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let rel_raw = relation.trim();
    if rel_raw.is_empty() {
        return Err(MemoryError::InvalidInput("relation cannot be empty".into()));
    }
    let trimmed_ref_raw = atlas_ref.trim();
    let valid_atlas_ref = match trimmed_ref_raw.strip_prefix("atlas:") {
        Some(rest) => match rest.split_once("::") {
            Some((repo, node)) => !repo.trim().is_empty() && !node.trim().is_empty(),
            None => false,
        },
        None => false,
    };
    if !valid_atlas_ref {
        return Err(MemoryError::InvalidInput(format!(
            "invalid atlas_ref '{trimmed_ref_raw}': expected format 'atlas:<repo>::<node_id>'"
        )));
    }
    let rel = redact_field(rel_raw, privacy_mode, "edge relation")?;
    let clean_ref = redact_field(trimmed_ref_raw, privacy_mode, "atlas_ref")?;

    let mem_id = resolve_memory_id(&store.snapshot, memory_id)?;

    if let Some(existing) = store
        .snapshot
        .memory_graph_edges
        .iter()
        .find(|e| e.memory_id == mem_id && e.atlas_ref == clean_ref && e.relation == rel)
    {
        return Ok(existing.clone());
    }

    let now = now_ms();
    let edge = MemoryGraphEdge {
        memory_id: mem_id.clone(),
        atlas_ref: clean_ref.clone(),
        relation: rel.clone(),
        created_at_ms: now,
    };

    let backup = store.snapshot.clone();
    store.snapshot.memory_graph_edges.push(edge.clone());
    push_timeline_event(
        &mut store.snapshot,
        "link_atlas",
        &mem_id,
        "system",
        format!("{mem_id} -[{rel}]-> {clean_ref}"),
    );

    let payload = JsonValue::object(vec![
        ("memory_id", JsonValue::Str(mem_id)),
        ("atlas_ref", JsonValue::Str(clean_ref)),
        ("relation", JsonValue::Str(rel)),
    ]);
    if let Err(err) = store.commit_frame("link_atlas", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(edge)
}

/// In-process `mnema_related` BFS neighborhood walk across `memory_edges`, `memory_doc_edges`,
/// and `memory_graph_edges`.
pub fn related_walk(
    store: &StoreSnapshot,
    id_or_prefix: &str,
    depth: usize,
    limit: usize,
) -> Result<JsonValue, MemoryError> {
    let seed_id = resolve_memory_id(store, id_or_prefix)?;
    let max_depth = if depth == 0 { 1 } else { depth.min(6) };
    let max_nodes = if limit == 0 { 50 } else { limit };

    let mut distances: BTreeMap<String, usize> = BTreeMap::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();
    distances.insert(seed_id.clone(), 0);
    queue.push_back((seed_id.clone(), 0));

    let mut collected_mem_edges: Vec<&MemoryEdge> = Vec::new();
    let mut seen_edge_ids: BTreeSet<&str> = BTreeSet::new();

    while let Some((curr_id, dist)) = queue.pop_front() {
        if dist >= max_depth {
            continue;
        }
        for edge in &store.memory_edges {
            let neighbor = if edge.source_id == curr_id {
                Some(&edge.target_id)
            } else if edge.target_id == curr_id {
                Some(&edge.source_id)
            } else {
                None
            };

            let Some(next_id) = neighbor else {
                continue;
            };

            if seen_edge_ids.insert(edge.id.as_str()) {
                collected_mem_edges.push(edge);
            }

            if !distances.contains_key(next_id) && distances.len() < max_nodes {
                distances.insert(next_id.clone(), dist + 1);
                queue.push_back((next_id.clone(), dist + 1));
            }
        }
    }

    // Also include edges connecting already-visited nodes.
    for edge in &store.memory_edges {
        if distances.contains_key(&edge.source_id)
            && distances.contains_key(&edge.target_id)
            && seen_edge_ids.insert(edge.id.as_str())
        {
            collected_mem_edges.push(edge);
        }
    }

    let mut mem_nodes: Vec<(usize, &String)> = distances.iter().map(|(id, d)| (*d, id)).collect();
    mem_nodes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));

    let memories_json: Vec<JsonValue> = mem_nodes
        .into_iter()
        .filter_map(|(dist, id)| {
            store.memories.get(id).map(|m| {
                JsonValue::object(vec![
                    ("id", JsonValue::Str(m.id.clone())),
                    ("distance", JsonValue::Int(dist as i64)),
                    ("content", JsonValue::Str(m.content.clone())),
                    (
                        "room",
                        match &m.room {
                            Some(r) => JsonValue::Str(r.clone()),
                            None => JsonValue::Null,
                        },
                    ),
                    (
                        "memory_type",
                        JsonValue::Str(m.memory_type.as_str().to_string()),
                    ),
                    ("deprecated", JsonValue::Bool(m.deprecated)),
                ])
            })
        })
        .collect();

    let mem_edges_json: Vec<JsonValue> = collected_mem_edges
        .into_iter()
        .map(|e| {
            JsonValue::object(vec![
                ("id", JsonValue::Str(e.id.clone())),
                ("source_id", JsonValue::Str(e.source_id.clone())),
                ("target_id", JsonValue::Str(e.target_id.clone())),
                (
                    "edge_type",
                    JsonValue::Str(e.edge_type.as_str().to_string()),
                ),
                ("weight", JsonValue::Float(e.weight)),
                (
                    "context",
                    match &e.context {
                        Some(c) => JsonValue::Str(c.clone()),
                        None => JsonValue::Null,
                    },
                ),
            ])
        })
        .collect();

    let doc_edges_json: Vec<JsonValue> = store
        .memory_doc_edges
        .iter()
        .filter(|e| distances.contains_key(&e.memory_id))
        .map(|e| {
            let doc_title = store
                .documents
                .get(&e.doc_id)
                .map(|d| d.title.clone())
                .unwrap_or_default();
            let doc_slug = store
                .documents
                .get(&e.doc_id)
                .map(|d| d.slug.clone())
                .unwrap_or_default();
            JsonValue::object(vec![
                ("memory_id", JsonValue::Str(e.memory_id.clone())),
                ("doc_id", JsonValue::Str(e.doc_id.clone())),
                ("doc_slug", JsonValue::Str(doc_slug)),
                ("doc_title", JsonValue::Str(doc_title)),
                ("relation", JsonValue::Str(e.relation.clone())),
                ("created_at_ms", JsonValue::Int(e.created_at_ms)),
            ])
        })
        .collect();

    let graph_edges_json: Vec<JsonValue> = store
        .memory_graph_edges
        .iter()
        .filter(|e| distances.contains_key(&e.memory_id))
        .map(|e| {
            JsonValue::object(vec![
                ("memory_id", JsonValue::Str(e.memory_id.clone())),
                ("atlas_ref", JsonValue::Str(e.atlas_ref.clone())),
                ("relation", JsonValue::Str(e.relation.clone())),
                ("created_at_ms", JsonValue::Int(e.created_at_ms)),
            ])
        })
        .collect();

    Ok(JsonValue::object(vec![
        ("seed_id", JsonValue::Str(seed_id)),
        ("depth", JsonValue::Int(max_depth as i64)),
        ("memories", JsonValue::Array(memories_json)),
        ("memory_edges", JsonValue::Array(mem_edges_json)),
        ("doc_edges", JsonValue::Array(doc_edges_json)),
        ("graph_edges", JsonValue::Array(graph_edges_json)),
    ]))
}

/// Query separated graph edges and federated Atlas refs matching `entity_or_ref`.
pub fn query_graph(store: &StoreSnapshot, entity_or_ref: &str, limit: usize) -> JsonValue {
    let needle = entity_or_ref.trim().to_ascii_lowercase();
    let cap = if limit == 0 { 25 } else { limit };

    let mut matched_mem_ids: BTreeSet<String> = BTreeSet::new();

    let graph_edges: Vec<JsonValue> = store
        .memory_graph_edges
        .iter()
        .filter(|e| {
            needle.is_empty()
                || e.atlas_ref.to_ascii_lowercase().contains(&needle)
                || e.relation.to_ascii_lowercase().contains(&needle)
                || e.memory_id.to_ascii_lowercase().starts_with(&needle)
        })
        .take(cap)
        .map(|e| {
            matched_mem_ids.insert(e.memory_id.clone());
            JsonValue::object(vec![
                ("memory_id", JsonValue::Str(e.memory_id.clone())),
                ("atlas_ref", JsonValue::Str(e.atlas_ref.clone())),
                ("relation", JsonValue::Str(e.relation.clone())),
                ("created_at_ms", JsonValue::Int(e.created_at_ms)),
            ])
        })
        .collect();

    let doc_edges: Vec<JsonValue> = store
        .memory_doc_edges
        .iter()
        .filter(|e| {
            let doc_match = store
                .documents
                .get(&e.doc_id)
                .map(|d| {
                    d.slug.to_ascii_lowercase().contains(&needle)
                        || d.title.to_ascii_lowercase().contains(&needle)
                })
                .unwrap_or(false);
            needle.is_empty()
                || doc_match
                || e.doc_id.to_ascii_lowercase().contains(&needle)
                || e.relation.to_ascii_lowercase().contains(&needle)
                || e.memory_id.to_ascii_lowercase().starts_with(&needle)
        })
        .take(cap)
        .map(|e| {
            matched_mem_ids.insert(e.memory_id.clone());
            JsonValue::object(vec![
                ("memory_id", JsonValue::Str(e.memory_id.clone())),
                ("doc_id", JsonValue::Str(e.doc_id.clone())),
                ("relation", JsonValue::Str(e.relation.clone())),
                ("created_at_ms", JsonValue::Int(e.created_at_ms)),
            ])
        })
        .collect();

    let memory_edges: Vec<JsonValue> = store
        .memory_edges
        .iter()
        .filter(|e| {
            needle.is_empty()
                || e.source_id.to_ascii_lowercase().starts_with(&needle)
                || e.target_id.to_ascii_lowercase().starts_with(&needle)
                || e.edge_type.as_str().contains(&needle)
                || e.context
                    .as_deref()
                    .map(|c| c.to_ascii_lowercase().contains(&needle))
                    .unwrap_or(false)
        })
        .take(cap)
        .map(|e| {
            matched_mem_ids.insert(e.source_id.clone());
            matched_mem_ids.insert(e.target_id.clone());
            JsonValue::object(vec![
                ("id", JsonValue::Str(e.id.clone())),
                ("source_id", JsonValue::Str(e.source_id.clone())),
                ("target_id", JsonValue::Str(e.target_id.clone())),
                (
                    "edge_type",
                    JsonValue::Str(e.edge_type.as_str().to_string()),
                ),
                ("weight", JsonValue::Float(e.weight)),
            ])
        })
        .collect();

    let federated_atlas_refs: Vec<JsonValue> = store
        .federated_refs
        .values()
        .filter(|f| {
            f.source_store == "atlas"
                && (needle.is_empty()
                    || f.canonical_ref.to_ascii_lowercase().contains(&needle)
                    || f.title.to_ascii_lowercase().contains(&needle)
                    || f.content.to_ascii_lowercase().contains(&needle))
        })
        .take(cap)
        .map(|f| {
            JsonValue::object(vec![
                ("canonical_ref", JsonValue::Str(f.canonical_ref.clone())),
                ("project", JsonValue::Str(f.project.clone())),
                ("title", JsonValue::Str(f.title.clone())),
                (
                    "authoritative_tool",
                    JsonValue::Str(f.authoritative_tool.clone()),
                ),
            ])
        })
        .collect();

    let memories: Vec<JsonValue> = matched_mem_ids
        .into_iter()
        .filter_map(|id| store.memories.get(&id).map(|m| m.to_json()))
        .collect();

    JsonValue::object(vec![
        ("query", JsonValue::Str(entity_or_ref.to_string())),
        ("graph_edges", JsonValue::Array(graph_edges)),
        ("doc_edges", JsonValue::Array(doc_edges)),
        ("memory_edges", JsonValue::Array(memory_edges)),
        (
            "federated_atlas_refs",
            JsonValue::Array(federated_atlas_refs),
        ),
        ("memories", JsonValue::Array(memories)),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MnemaConfig;
    use crate::docs::{doc_upsert, DocUpsertRequest};
    use crate::embedder::Embedder;
    use crate::memory::{remember, RememberRequest, SessionState};
    use crate::velum::crypto::uuid_v7;
    use std::path::PathBuf;

    struct DummyEmbedder;
    impl Embedder for DummyEmbedder {
        fn identity(&self) -> &str {
            "dummy-8"
        }
        fn dims(&self) -> usize {
            8
        }
        fn embed(&self, _text: &str) -> Result<Vec<f32>, String> {
            Ok(vec![0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
        }
    }

    fn temp_home(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mnema_graph_test_{name}_{}", uuid_v7()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn strict_edge_separation_and_bfs_related_walk() {
        let dir = temp_home("sep");
        let mut store = MnemaStore::open(&dir).expect("open");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = DummyEmbedder;
        let mut session = SessionState::new();

        let m1 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Root memory".into(),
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
                content: "Hop 1 memory".into(),
                ..Default::default()
            },
        )
        .expect("m2");
        let m3 = remember(
            &mut store,
            &cfg,
            &emb,
            &mut session,
            RememberRequest {
                content: "Hop 2 memory".into(),
                ..Default::default()
            },
        )
        .expect("m3");

        // Self-loop rejected.
        assert!(matches!(
            link_memories(&mut store, &m1.id, &m1.id, EdgeType::RelatedTo, None),
            Err(MemoryError::InvalidInput(_))
        ));

        // Prefix-resolved + idempotent memory link.
        let e1 = link_memories(
            &mut store,
            &m1.id[..23],
            &m2.id[..23],
            EdgeType::Supports,
            Some("evidence".into()),
        )
        .expect("link m1->m2");
        let e1_dup = link_memories(&mut store, &m1.id, &m2.id, EdgeType::Supports, None)
            .expect("idempotent");
        assert_eq!(e1.id, e1_dup.id);

        link_memories(&mut store, &m2.id, &m3.id, EdgeType::Refines, None).expect("link m2->m3");

        let doc = doc_upsert(
            &mut store,
            &cfg,
            &emb,
            DocUpsertRequest {
                id: None,
                slug: "wal-spec".into(),
                path: "arch/wal".into(),
                title: "WAL Spec".into(),
                content: "# WAL\nCRC32C frames".into(),
                content_type: None,
                tags: vec![],
                room: None,
            },
        )
        .expect("doc");

        link_doc(&mut store, &m1.id, &doc.slug, "documents").expect("link_doc");
        link_atlas(
            &mut store,
            &m2.id,
            "atlas:Mnema::src/store.rs::MnemaStore",
            "implements",
        )
        .expect("link_atlas");

        // Invalid atlas ref rejected.
        assert!(matches!(
            link_atlas(&mut store, &m1.id, "bad-ref", "implements"),
            Err(MemoryError::InvalidInput(_))
        ));

        // Strict table separation!
        assert_eq!(store.snapshot.memory_doc_edges.len(), 1);
        assert_eq!(store.snapshot.memory_graph_edges.len(), 1);
        assert!(store.snapshot.memory_edges.iter().all(|e| !matches!(
            e.edge_type,
            EdgeType::ReferencesDoc | EdgeType::ReferencesGraph
        )));

        // Depth-2 BFS walk reaches m1, m2, m3 + doc edge + atlas edge!
        let walk = related_walk(&store.snapshot, &m1.id[..23], 2, 20).expect("related_walk");
        let mems = walk.get("memories").and_then(|v| v.as_array()).unwrap();
        assert_eq!(mems.len(), 3);
        assert_eq!(
            walk.get("doc_edges")
                .and_then(|v| v.as_array())
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            walk.get("graph_edges")
                .and_then(|v| v.as_array())
                .unwrap()
                .len(),
            1
        );

        let q = query_graph(&store.snapshot, "MnemaStore", 10);
        assert_eq!(
            q.get("graph_edges")
                .and_then(|v| v.as_array())
                .unwrap()
                .len(),
            1
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
