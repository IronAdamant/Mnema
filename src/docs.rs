//! Hierarchical Document Engine: depth-10 materialized paths, globally unique slugs,
//! fence-aware Markdown heading chunker, on-the-fly L2 mean-chunk similarity,
//! Union-Find duplicate clustering, and Obsidian YAML frontmatter export.

use std::collections::BTreeSet;

use crate::config::MnemaConfig;
use crate::embedder::Embedder;
use crate::memory::{
    cosine_similarity, push_timeline_event, redact_field, redact_tags, resolve_room_name,
    MemoryError,
};
use crate::store::MnemaStore;
use crate::types::{now_ms, DocChunk, DocumentRecord, StoreSnapshot};
use crate::velum::crypto::{sha256_hex, uuid_v7};
use crate::velum::json::JsonValue;

/// Maximum permitted materialized path depth for hierarchical documents.
pub const MAX_DOC_PATH_DEPTH: usize = 10;

/// Input request for [`doc_upsert`].
#[derive(Debug, Clone, Default)]
pub struct DocUpsertRequest {
    pub id: Option<String>,
    pub slug: String,
    pub path: String,
    pub title: String,
    pub content: String,
    pub content_type: Option<String>,
    pub tags: Vec<String>,
    pub room: Option<String>,
}

/// Normalize and validate a materialized path, returning `(canonical_path, depth)`.
/// Enforces `1 <= depth <= 10` and rejects empty or traversal (`..`, `.`) segments.
pub fn validate_doc_path(raw: &str) -> Result<(String, usize), MemoryError> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Err(MemoryError::InvalidInput(
            "document path cannot be empty".into(),
        ));
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        let s = seg.trim();
        if s.is_empty() || s == "." || s == ".." {
            return Err(MemoryError::InvalidInput(format!(
                "invalid document path segment in '{raw}'"
            )));
        }
        parts.push(s);
    }
    let depth = parts.len();
    if depth > MAX_DOC_PATH_DEPTH {
        return Err(MemoryError::InvalidInput(format!(
            "document path depth {depth} exceeds maximum {MAX_DOC_PATH_DEPTH}"
        )));
    }
    Ok((parts.join("/"), depth))
}

/// Validate and normalize a globally unique document slug.
pub fn normalize_slug(raw: &str) -> Result<String, MemoryError> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return Err(MemoryError::InvalidInput(
            "document slug cannot be empty".into(),
        ));
    }
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if ch.is_whitespace() || ch == '/' || ch == ':' {
            out.push('-');
        } else {
            return Err(MemoryError::InvalidInput(format!(
                "invalid character '{ch}' in document slug '{raw}'"
            )));
        }
    }
    let clean = out.trim_matches('-').to_string();
    if clean.is_empty() {
        return Err(MemoryError::InvalidInput(format!(
            "document slug '{raw}' normalized to empty string"
        )));
    }
    Ok(clean)
}

fn detect_fence_marker(line: &str) -> Option<(char, usize, bool)> {
    let trimmed_start = line.trim_start();
    let leading_spaces = line.len() - trimmed_start.len();
    if leading_spaces > 3 {
        return None;
    }
    let mut chars = trimmed_start.chars();
    let first = chars.next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let mut count = 1usize;
    for ch in chars {
        if ch == first {
            count += 1;
        } else {
            break;
        }
    }
    if count < 3 {
        return None;
    }
    let rest = &trimmed_start[count..];
    // Backtick info strings cannot contain backticks in CommonMark.
    if first == '`' && rest.contains('`') {
        return None;
    }
    let is_pure_closing = rest.trim().is_empty();
    Some((first, count, is_pure_closing))
}

fn parse_atx_heading(line: &str) -> Option<String> {
    let trimmed_start = line.trim_start();
    let leading_spaces = line.len() - trimmed_start.len();
    if leading_spaces > 3 {
        return None;
    }
    let mut hashes = 0usize;
    for ch in trimmed_start.chars() {
        if ch == '#' {
            hashes += 1;
        } else {
            break;
        }
    }
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let after = &trimmed_start[hashes..];
    if !after.is_empty() && !after.starts_with(' ') && !after.starts_with('\t') {
        return None;
    }
    let heading = after.trim().trim_end_matches('#').trim();
    Some(heading.to_string())
}

/// Fence-aware Markdown heading chunker.
///
/// Splits documents on ATX headings (`#`..`######`) ONLY outside fenced code blocks
/// (`` ``` `` or `~~~`), guaranteeing that `#` comments inside code fences are NEVER treated as
/// section boundaries.
pub fn chunk_markdown_fence_aware(content: &str) -> Vec<DocChunk> {
    let mut chunks: Vec<DocChunk> = Vec::new();
    let mut current_heading = String::new();
    let mut current_lines: Vec<&str> = Vec::new();
    let mut open_fence: Option<(char, usize)> = None;

    for line in content.lines() {
        if let Some((f_char, f_len)) = open_fence {
            current_lines.push(line);
            if let Some((c, len, pure_close)) = detect_fence_marker(line) {
                if c == f_char && len >= f_len && pure_close {
                    open_fence = None;
                }
            }
            continue;
        }

        if let Some((c, len, _)) = detect_fence_marker(line) {
            open_fence = Some((c, len));
            current_lines.push(line);
            continue;
        }

        if let Some(heading) = parse_atx_heading(line) {
            if !current_lines.is_empty() {
                let text = current_lines.join("\n").trim().to_string();
                if !text.is_empty() {
                    chunks.push(DocChunk {
                        chunk_idx: chunks.len(),
                        heading: current_heading.clone(),
                        text,
                        embedding: None,
                    });
                }
                current_lines.clear();
            }
            current_heading = heading;
            current_lines.push(line);
        } else {
            current_lines.push(line);
        }
    }

    if !current_lines.is_empty() {
        let text = current_lines.join("\n").trim().to_string();
        if !text.is_empty() {
            chunks.push(DocChunk {
                chunk_idx: chunks.len(),
                heading: current_heading,
                text,
                embedding: None,
            });
        }
    }

    if chunks.is_empty() {
        chunks.push(DocChunk {
            chunk_idx: 0,
            heading: String::new(),
            text: content.trim().to_string(),
            embedding: None,
        });
    }

    chunks
}

/// Compute the on-the-fly L2-normalized mean embedding across all embedded chunks of a document.
pub fn doc_mean_embedding(doc: &DocumentRecord) -> Option<Vec<f32>> {
    let mut acc: Vec<f64> = Vec::new();
    let mut count = 0usize;
    for chunk in &doc.chunks {
        let Some(ref emb) = chunk.embedding else {
            continue;
        };
        if emb.is_empty() {
            continue;
        }
        if acc.is_empty() {
            acc.resize(emb.len(), 0.0);
        }
        if emb.len() != acc.len() {
            continue;
        }
        for (a, &e) in acc.iter_mut().zip(emb.iter()) {
            *a += f64::from(e);
        }
        count += 1;
    }
    if count == 0 || acc.is_empty() {
        return None;
    }
    for a in &mut acc {
        *a /= count as f64;
    }
    let norm = acc.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return None;
    }
    Some(acc.into_iter().map(|x| (x / norm) as f32).collect())
}

fn find_doc_id(store: &StoreSnapshot, id_or_slug: &str) -> Result<String, MemoryError> {
    let needle = id_or_slug.trim();
    if needle.is_empty() {
        return Err(MemoryError::InvalidInput(
            "document id or slug cannot be empty".into(),
        ));
    }
    if store.documents.contains_key(needle) {
        return Ok(needle.to_string());
    }
    if let Some(doc) = store
        .documents
        .values()
        .find(|d| d.slug.eq_ignore_ascii_case(needle))
    {
        return Ok(doc.id.clone());
    }
    let matches: Vec<&String> = store
        .documents
        .keys()
        .filter(|k| k.starts_with(needle))
        .collect();
    match matches.len() {
        0 => Err(MemoryError::NotFound(format!(
            "document not found: '{needle}'"
        ))),
        1 => Ok(matches[0].clone()),
        n => Err(MemoryError::InvalidInput(format!(
            "ambiguous document prefix '{needle}' matched {n} documents"
        ))),
    }
}

/// Upsert a hierarchical document, enforcing depth <= 10, global slug uniqueness,
/// privacy redaction, fence-aware chunking, and per-chunk embedding.
pub fn doc_upsert(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    embedder: &dyn Embedder,
    req: DocUpsertRequest,
) -> Result<DocumentRecord, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }

    let content_type_raw = req
        .content_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("markdown");
    if content_type_raw.eq_ignore_ascii_case("skill") {
        return Err(MemoryError::PolicyDenied(
            "content_type 'skill' is isolated; manage skills via skill_propose".into(),
        ));
    }
    let content_type = redact_field(content_type_raw, cfg.privacy_mode, "document content_type")?;
    if content_type.eq_ignore_ascii_case("skill") {
        return Err(MemoryError::PolicyDenied(
            "content_type 'skill' is isolated; manage skills via skill_propose".into(),
        ));
    }

    let redacted_slug = redact_field(&req.slug, cfg.privacy_mode, "document slug")?;
    let slug_input = if redacted_slug != req.slug {
        redacted_slug.replace(['[', ']'], "")
    } else {
        redacted_slug
    };
    let slug = normalize_slug(&slug_input)?;
    let redacted_path_raw = redact_field(&req.path, cfg.privacy_mode, "document path")?;
    let (path, depth) = validate_doc_path(&redacted_path_raw)?;
    if req.title.trim().is_empty() {
        return Err(MemoryError::InvalidInput(
            "document title cannot be empty".into(),
        ));
    }

    // Privacy scan before storage across content, title, tags, and room.
    let content = redact_field(&req.content, cfg.privacy_mode, "document content")?;
    let title = redact_field(req.title.trim(), cfg.privacy_mode, "document title")?;
    let redacted_tags = redact_tags(&req.tags, cfg.privacy_mode)?;
    let redacted_room_raw = match req.room.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(r) => Some(redact_field(r, cfg.privacy_mode, "document room")?),
        None => None,
    };

    // Resolve update target vs global slug collision check.
    let existing_by_slug = store
        .snapshot
        .documents
        .values()
        .find(|d| d.slug == slug)
        .map(|d| d.id.clone());

    let doc_id = match req.id {
        Some(ref explicit_id) if !explicit_id.trim().is_empty() => {
            let eid = explicit_id.trim().to_string();
            if let Some(ref slug_owner) = existing_by_slug {
                if slug_owner != &eid {
                    return Err(MemoryError::InvalidInput(format!(
                        "duplicate document slug '{slug}' already owned by '{slug_owner}'"
                    )));
                }
            }
            eid
        }
        _ => existing_by_slug.unwrap_or_else(uuid_v7),
    };

    let mut chunks = chunk_markdown_fence_aware(&content);
    for chunk in &mut chunks {
        let emb = embedder
            .embed(&chunk.text)
            .map_err(|e| MemoryError::Storage(format!("chunk embedding failed: {e}")))?;
        chunk.embedding = Some(emb);
    }

    let mut clean_tags = Vec::new();
    let mut seen_tags = BTreeSet::new();
    for t in &redacted_tags {
        let tr = t.trim();
        if !tr.is_empty() && seen_tags.insert(tr.to_string()) {
            clean_tags.push(tr.to_string());
        }
    }

    let room = redacted_room_raw
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|r| resolve_room_name(&store.snapshot, r));

    let now = now_ms();
    let created_at_ms = store
        .snapshot
        .documents
        .get(&doc_id)
        .map(|d| d.created_at_ms)
        .unwrap_or(now);

    let doc = DocumentRecord {
        id: doc_id.clone(),
        slug: slug.clone(),
        path: path.clone(),
        title,
        content,
        content_type,
        tags: clean_tags,
        room,
        depth,
        created_at_ms,
        updated_at_ms: now,
        chunks,
    };

    let backup = store.snapshot.clone();
    store.snapshot.documents.insert(doc_id.clone(), doc.clone());
    push_timeline_event(
        &mut store.snapshot,
        "doc_upsert",
        &doc_id,
        "system",
        format!("upserted doc slug='{slug}' path='{path}' depth={depth}"),
    );

    let payload = JsonValue::object(vec![
        ("id", JsonValue::Str(doc_id)),
        ("slug", JsonValue::Str(slug)),
        ("path", JsonValue::Str(path)),
    ]);
    if let Err(err) = store.commit_frame("doc_upsert", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok(doc)
}

/// Retrieve a document by ID, slug, or unique ID prefix.
pub fn doc_get(store: &StoreSnapshot, id_or_slug: &str) -> Result<DocumentRecord, MemoryError> {
    let id = find_doc_id(store, id_or_slug)?;
    store
        .documents
        .get(&id)
        .cloned()
        .ok_or_else(|| MemoryError::NotFound(format!("document not found: '{id}'")))
}

/// List documents filtered by optional path prefix, room, and content type.
/// Excludes `content_type == "skill"` unless explicitly requested.
pub fn doc_list(
    store: &StoreSnapshot,
    path_prefix: Option<&str>,
    room: Option<&str>,
    content_type: Option<&str>,
) -> Vec<DocumentRecord> {
    let prefix = path_prefix
        .map(|p| p.trim().trim_matches('/'))
        .filter(|p| !p.is_empty());
    let resolved_room = room
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .map(|r| resolve_room_name(store, r));
    let ct_filter = content_type.map(str::trim).filter(|c| !c.is_empty());

    let mut docs: Vec<DocumentRecord> = store
        .documents
        .values()
        .filter(|d| {
            if let Some(ct) = ct_filter {
                if !d.content_type.eq_ignore_ascii_case(ct) {
                    return false;
                }
            } else if d.content_type.eq_ignore_ascii_case("skill") {
                return false;
            }
            if let Some(pfx) = prefix {
                if d.path != pfx && !d.path.starts_with(&format!("{pfx}/")) {
                    return false;
                }
            }
            if let Some(ref r) = resolved_room {
                if d.room.as_deref() != Some(r.as_str()) {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();

    docs.sort_by(|a, b| a.path.cmp(&b.path).then_with(|| a.slug.cmp(&b.slug)));
    docs
}

/// Search non-skill documents using best-chunk vector similarity + lexical title/content matching.
pub fn doc_search(
    store: &StoreSnapshot,
    embedder: &dyn Embedder,
    query: &str,
    limit: usize,
) -> Vec<(DocumentRecord, f64)> {
    let q = query.trim();
    if q.is_empty() {
        return Vec::new();
    }
    let q_emb = embedder.embed(q).ok();
    let q_tokens: Vec<String> = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();
    let q_lower = q.to_ascii_lowercase();

    let mut scored: Vec<(DocumentRecord, f64)> = Vec::new();
    for doc in store.documents.values() {
        if doc.content_type.eq_ignore_ascii_case("skill") {
            continue;
        }
        let mut best_vec = 0.0_f64;
        if let Some(ref qe) = q_emb {
            for chunk in &doc.chunks {
                if let Some(ref ce) = chunk.embedding {
                    let s = cosine_similarity(qe, ce);
                    if s > best_vec {
                        best_vec = s;
                    }
                }
            }
            if let Some(mean) = doc_mean_embedding(doc) {
                let s = cosine_similarity(qe, &mean);
                if s > best_vec {
                    best_vec = s;
                }
            }
        }

        let title_lower = doc.title.to_ascii_lowercase();
        let content_lower = doc.content.to_ascii_lowercase();
        let mut lex = 0.0_f64;
        if title_lower.contains(&q_lower) {
            lex += 0.6;
        }
        if content_lower.contains(&q_lower) {
            lex += 0.3;
        }
        if !q_tokens.is_empty() {
            let hits = q_tokens
                .iter()
                .filter(|tok| {
                    title_lower.contains(tok.as_str()) || content_lower.contains(tok.as_str())
                })
                .count();
            lex += 0.4 * (hits as f64 / q_tokens.len() as f64);
        }

        let score = (0.65 * best_vec.max(0.0)) + (0.35 * lex.min(1.0));
        if score > 0.0 {
            scored.push((doc.clone(), score));
        }
    }

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.slug.cmp(&b.0.slug))
    });
    let cap = if limit == 0 { 10 } else { limit };
    scored.truncate(cap);
    scored
}

/// On-the-fly L2 mean-chunk cosine similarity search for documents similar to `doc_id_or_slug`.
pub fn doc_similar(
    store: &StoreSnapshot,
    doc_id_or_slug: &str,
    limit: usize,
) -> Result<Vec<(DocumentRecord, f64)>, MemoryError> {
    let target_id = find_doc_id(store, doc_id_or_slug)?;
    let target = store
        .documents
        .get(&target_id)
        .ok_or_else(|| MemoryError::NotFound(format!("document not found: '{target_id}'")))?;
    let Some(target_vec) = doc_mean_embedding(target) else {
        return Ok(Vec::new());
    };

    let mut out = Vec::new();
    for doc in store.documents.values() {
        if doc.id == target_id || doc.content_type.eq_ignore_ascii_case("skill") {
            continue;
        }
        if let Some(other_vec) = doc_mean_embedding(doc) {
            let sim = cosine_similarity(&target_vec, &other_vec);
            out.push((doc.clone(), sim));
        }
    }

    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.slug.cmp(&b.0.slug))
    });
    let cap = if limit == 0 { 10 } else { limit };
    out.truncate(cap);
    Ok(out)
}

struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let gp = self.parent[self.parent[x]];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            std::cmp::Ordering::Less => {
                self.parent[ra] = rb;
            }
            std::cmp::Ordering::Greater => {
                self.parent[rb] = ra;
            }
            std::cmp::Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] = self.rank[ra].saturating_add(1);
            }
        }
    }
}

/// Union-Find duplicate/near-duplicate clustering across non-skill documents using L2 mean-chunk
/// cosine similarity (`>= threshold`) or exact content hash equality.
pub fn doc_duplicates(store: &StoreSnapshot, threshold: f64) -> Vec<Vec<String>> {
    let docs: Vec<&DocumentRecord> = store
        .documents
        .values()
        .filter(|d| !d.content_type.eq_ignore_ascii_case("skill"))
        .collect();
    if docs.len() < 2 {
        return Vec::new();
    }

    let hashes: Vec<String> = docs
        .iter()
        .map(|d| sha256_hex(d.content.trim().as_bytes()))
        .collect();
    let vecs: Vec<Option<Vec<f32>>> = docs.iter().map(|d| doc_mean_embedding(d)).collect();

    let mut uf = DisjointSet::new(docs.len());
    for i in 0..docs.len() {
        for j in (i + 1)..docs.len() {
            let dup = if hashes[i] == hashes[j] {
                true
            } else {
                match (&vecs[i], &vecs[j]) {
                    (Some(a), Some(b)) => cosine_similarity(a, b) >= threshold,
                    _ => false,
                }
            };
            if dup {
                uf.union(i, j);
            }
        }
    }

    let mut groups: std::collections::BTreeMap<usize, Vec<String>> =
        std::collections::BTreeMap::new();
    for (i, doc) in docs.iter().enumerate() {
        let root = uf.find(i);
        groups.entry(root).or_default().push(doc.id.clone());
    }

    let mut clusters: Vec<Vec<String>> = groups
        .into_values()
        .filter(|g| g.len() >= 2)
        .map(|mut g| {
            g.sort();
            g
        })
        .collect();
    clusters.sort();
    clusters
}

/// Delete a document by ID or slug and clean up any dangling `memory_doc_edges`.
pub fn doc_delete(store: &mut MnemaStore, id_or_slug: &str) -> Result<DocumentRecord, MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let id = find_doc_id(&store.snapshot, id_or_slug)?;
    if let Some(doc) = store.snapshot.documents.get(&id) {
        if doc.content_type.eq_ignore_ascii_case("skill") {
            return Err(MemoryError::PolicyDenied(
                "cannot delete isolated skill document via doc_delete".into(),
            ));
        }
    }

    let backup = store.snapshot.clone();
    let removed = store
        .snapshot
        .documents
        .remove(&id)
        .ok_or_else(|| MemoryError::NotFound(format!("document not found: '{id}'")))?;
    store.snapshot.memory_doc_edges.retain(|e| e.doc_id != id);
    push_timeline_event(
        &mut store.snapshot,
        "doc_delete",
        &id,
        "system",
        format!("deleted doc slug='{}'", removed.slug),
    );

    let payload = JsonValue::object(vec![
        ("id", JsonValue::Str(id)),
        ("slug", JsonValue::Str(removed.slug.clone())),
    ]);
    if let Err(err) = store.commit_frame("doc_delete", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(removed)
}

fn yaml_quote(s: &str) -> String {
    let escaped = s
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "");
    format!("\"{escaped}\"")
}

/// Export a document with Obsidian-compatible YAML frontmatter.
pub fn export_obsidian_markdown(doc: &DocumentRecord) -> String {
    let mut out = String::new();
    out.push_str("---\n");
    out.push_str(&format!("id: {}\n", yaml_quote(&doc.id)));
    out.push_str(&format!("slug: {}\n", yaml_quote(&doc.slug)));
    out.push_str(&format!("path: {}\n", yaml_quote(&doc.path)));
    out.push_str(&format!("title: {}\n", yaml_quote(&doc.title)));
    out.push_str(&format!(
        "content_type: {}\n",
        yaml_quote(&doc.content_type)
    ));
    if let Some(ref room) = doc.room {
        out.push_str(&format!("room: {}\n", yaml_quote(room)));
    }
    out.push_str(&format!("depth: {}\n", doc.depth));
    if doc.tags.is_empty() {
        out.push_str("tags: []\n");
    } else {
        out.push_str("tags:\n");
        for tag in &doc.tags {
            out.push_str(&format!("  - {}\n", yaml_quote(tag)));
        }
    }
    out.push_str(&format!("created_at_ms: {}\n", doc.created_at_ms));
    out.push_str(&format!("updated_at_ms: {}\n", doc.updated_at_ms));
    out.push_str("---\n\n");
    out.push_str(&doc.content);
    if !doc.content.ends_with('\n') {
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct WordEmbedder;
    impl Embedder for WordEmbedder {
        fn identity(&self) -> &str {
            "word-32"
        }
        fn dims(&self) -> usize {
            32
        }
        fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
            let mut v = vec![0.0_f32; 32];
            for tok in text
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
            {
                let mut h: usize = 5381;
                for b in tok.to_ascii_lowercase().bytes() {
                    h = h.wrapping_mul(33).wrapping_add(usize::from(b));
                }
                v[h % 32] += 1.0;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm;
                }
            }
            Ok(v)
        }
    }

    fn temp_home(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mnema_docs_test_{name}_{}", uuid_v7()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn fence_aware_chunker_never_splits_inside_code_fences() {
        let md = "\
# Overview
Intro paragraph.

```python
# This is a Python comment, NOT a heading!
## Neither is this
def foo():
    return 42
```

## Storage Details
WAL details here.

~~~bash
# Bash comment inside tilde fence
echo ok
~~~
";
        let chunks = chunk_markdown_fence_aware(md);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].heading, "Overview");
        assert!(chunks[0].text.contains("# This is a Python comment"));
        assert_eq!(chunks[1].heading, "Storage Details");
        assert!(chunks[1].text.contains("# Bash comment inside tilde fence"));
    }

    #[test]
    fn depth_10_unique_slug_similar_union_find_and_obsidian_export() {
        let dir = temp_home("docs_full");
        let mut store = MnemaStore::open(&dir).expect("open");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = WordEmbedder;

        // Depth 11 MUST fail.
        let too_deep = doc_upsert(
            &mut store,
            &cfg,
            &emb,
            DocUpsertRequest {
                id: None,
                slug: "too-deep".into(),
                path: "a/b/c/d/e/f/g/h/i/j/k".into(),
                title: "Too Deep".into(),
                content: "# Deep\ntext".into(),
                content_type: None,
                tags: vec![],
                room: None,
            },
        );
        assert!(matches!(too_deep, Err(MemoryError::InvalidInput(_))));

        // Depth 10 succeeds.
        let d1 = doc_upsert(
            &mut store,
            &cfg,
            &emb,
            DocUpsertRequest {
                id: None,
                slug: "wal-design".into(),
                path: "a/b/c/d/e/f/g/h/i/j".into(),
                title: "WAL Design".into(),
                content: "# WAL\nCRC32C frames protect durability on crash.".into(),
                content_type: None,
                tags: vec!["storage".into()],
                room: Some("arch:storage".into()),
            },
        )
        .expect("d1");
        assert_eq!(d1.depth, 10);

        // Duplicate slug with different explicit ID MUST fail!
        let dup_slug = doc_upsert(
            &mut store,
            &cfg,
            &emb,
            DocUpsertRequest {
                id: Some("explicit-other-id".into()),
                slug: "wal-design".into(),
                path: "other/path".into(),
                title: "Collision".into(),
                content: "# Collision".into(),
                content_type: None,
                tags: vec![],
                room: None,
            },
        );
        assert!(matches!(dup_slug, Err(MemoryError::InvalidInput(_))));

        // Near-identical doc for doc_similar + Union-Find doc_duplicates!
        let d2 = doc_upsert(
            &mut store,
            &cfg,
            &emb,
            DocUpsertRequest {
                id: None,
                slug: "wal-copy".into(),
                path: "arch/wal-copy".into(),
                title: "WAL Design Copy".into(),
                content: "# WAL\nCRC32C frames protect durability on crash.".into(),
                content_type: None,
                tags: vec!["storage".into()],
                room: None,
            },
        )
        .expect("d2");

        let sim = doc_similar(&store.snapshot, &d1.slug, 5).expect("doc_similar");
        assert_eq!(sim.len(), 1);
        assert_eq!(sim[0].0.id, d2.id);
        assert!(sim[0].1 > 0.99);

        let clusters = doc_duplicates(&store.snapshot, 0.95);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].len(), 2);

        let obs = export_obsidian_markdown(&d1);
        assert!(obs.starts_with("---\n"));
        assert!(obs.contains("slug: \"wal-design\""));
        assert!(obs.contains("depth: 10"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
