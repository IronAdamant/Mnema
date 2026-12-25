//! Personal Skill Library: `SKILL.md` frontmatter parser & linter, deterministic SHA-256
//! package hashing, isolated `content_type = "skill"` storage, P2 policy-gated `skill_propose`,
//! admin-gated `skill_approve` / `skill_revert`, and strictly append-only `skill_ledger`.

use crate::config::MnemaConfig;
use crate::docs::{chunk_markdown_fence_aware, doc_mean_embedding};
use crate::embedder::Embedder;
use crate::memory::{cosine_similarity, push_timeline_event, redact_field, MemoryError};
use crate::store::MnemaStore;
use crate::types::{
    now_ms, DocumentRecord, SkillLedgerEntry, SkillRecord, SkillVersion, StoreSnapshot,
};
use crate::velum::crypto::{sha256_hex, uuid_v7};
use crate::velum::json::JsonValue;

/// Maximum recommended skill markdown size before emitting a lint warning.
const MAX_SKILL_RECOMMENDED_BYTES: usize = 32 * 1024;

/// Parsed result of [`parse_and_lint_skill_md`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSkillFrontmatter {
    pub name: String,
    pub description: String,
    pub tags: Vec<String>,
    pub body: String,
    pub warnings: Vec<String>,
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let t = raw.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn is_kebab_case(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && !s.ends_with('-')
        && !s.contains("--")
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

fn has_unclosed_code_fence(body: &str) -> bool {
    let mut open: Option<(char, usize)> = None;
    for line in body.lines() {
        let t = line.trim_start();
        let first = match t.chars().next() {
            Some(c) if c == '`' || c == '~' => c,
            _ => continue,
        };
        let count = t.chars().take_while(|&c| c == first).count();
        if count < 3 {
            continue;
        }
        let rest = &t[count..];
        match open {
            None => open = Some((first, count)),
            Some((oc, olen)) => {
                if first == oc && count >= olen && rest.trim().is_empty() {
                    open = None;
                }
            }
        }
    }
    open.is_some()
}

/// Parse YAML frontmatter and lint a `SKILL.md` document.
pub fn parse_and_lint_skill_md(raw: &str) -> Result<ParsedSkillFrontmatter, MemoryError> {
    let normalized = raw.replace("\r\n", "\n");
    let trimmed = normalized.trim_start();
    if trimmed.is_empty() {
        return Err(MemoryError::InvalidInput(
            "SKILL.md content cannot be empty".into(),
        ));
    }

    let mut name = String::new();
    let mut description = String::new();
    let mut tags: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let body: String;

    if let Some(after_open) = trimmed.strip_prefix("---") {
        let after_first_nl = after_open.strip_prefix('\n').ok_or_else(|| {
            MemoryError::InvalidInput("invalid SKILL.md frontmatter header".into())
        })?;
        let mut fm_lines = Vec::new();
        let mut body_start_offset: Option<usize> = None;
        let mut offset = 0usize;
        for line in after_first_nl.split_inclusive('\n') {
            let line_no_nl = line.trim_end_matches('\n');
            if line_no_nl.trim() == "---" {
                body_start_offset = Some(offset + line.len());
                break;
            }
            fm_lines.push(line_no_nl);
            offset += line.len();
        }
        let Some(b_start) = body_start_offset else {
            return Err(MemoryError::InvalidInput(
                "unterminated YAML frontmatter in SKILL.md".into(),
            ));
        };
        body = after_first_nl[b_start..].trim().to_string();

        let mut in_tags_list = false;
        for line in fm_lines {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            if in_tags_list {
                if let Some(item) = t.strip_prefix("- ") {
                    let v = unquote_yaml_scalar(item);
                    if !v.is_empty() {
                        tags.push(v);
                    }
                    continue;
                } else {
                    in_tags_list = false;
                }
            }
            if let Some((k, v)) = t.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "name" => name = unquote_yaml_scalar(val),
                    "description" => description = unquote_yaml_scalar(val),
                    "tags" => {
                        if val.is_empty() {
                            in_tags_list = true;
                        } else if val.starts_with('[') && val.ends_with(']') {
                            for item in val[1..val.len() - 1].split(',') {
                                let clean = unquote_yaml_scalar(item);
                                if !clean.is_empty() {
                                    tags.push(clean);
                                }
                            }
                        } else {
                            let clean = unquote_yaml_scalar(val);
                            if !clean.is_empty() {
                                tags.push(clean);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    } else {
        warnings.push("missing YAML frontmatter block (`--- ... ---`)".into());
        body = trimmed.to_string();
    }

    if name.trim().is_empty() {
        return Err(MemoryError::InvalidInput(
            "SKILL.md frontmatter must declare a non-empty 'name'".into(),
        ));
    }

    if !is_kebab_case(&name) {
        warnings.push(format!("skill name '{name}' is not lowercase kebab-case"));
    }
    if description.trim().len() < 10 {
        warnings.push("skill description should be at least 10 characters".into());
    }
    if body.trim().is_empty() {
        warnings.push("skill body is empty".into());
    }
    if !body.lines().any(|l| l.trim_start().starts_with('#')) {
        warnings.push("skill body has no Markdown headings".into());
    }
    if has_unclosed_code_fence(&body) {
        warnings.push("skill body contains an unclosed fenced code block".into());
    }
    if normalized.len() > MAX_SKILL_RECOMMENDED_BYTES {
        warnings.push(format!(
            "skill size ({} bytes) exceeds recommended {} bytes",
            normalized.len(),
            MAX_SKILL_RECOMMENDED_BYTES
        ));
    }

    Ok(ParsedSkillFrontmatter {
        name,
        description,
        tags,
        body,
        warnings,
    })
}

/// Compute deterministic SHA-256 package hash (CRLF normalized to LF).
pub fn compute_package_hash(name: &str, description: &str, content: &str) -> String {
    let normalized = content.replace("\r\n", "\n");
    let canonical = format!(
        "mnema-skill-v1\0{}\0{}\0{}",
        name.trim(),
        description.trim(),
        normalized
    );
    sha256_hex(canonical.as_bytes())
}

fn find_skill_id(store: &StoreSnapshot, id_or_name: &str) -> Result<String, MemoryError> {
    let needle = id_or_name.trim();
    if needle.is_empty() {
        return Err(MemoryError::InvalidInput(
            "skill id or name cannot be empty".into(),
        ));
    }
    if store.skills.contains_key(needle) {
        return Ok(needle.to_string());
    }
    if let Some(skill) = store
        .skills
        .values()
        .find(|s| s.name.eq_ignore_ascii_case(needle))
    {
        return Ok(skill.id.clone());
    }
    let matches: Vec<&String> = store
        .skills
        .keys()
        .filter(|k| k.starts_with(needle))
        .collect();
    match matches.len() {
        0 => Err(MemoryError::NotFound(format!(
            "skill not found: '{needle}'"
        ))),
        1 => Ok(matches[0].clone()),
        n => Err(MemoryError::InvalidInput(format!(
            "ambiguous skill prefix '{needle}' matched {n} skills"
        ))),
    }
}

fn skill_doc_id_for(skill_id: &str) -> String {
    format!("skilldoc-{skill_id}")
}

fn upsert_isolated_skill_doc(
    snapshot: &mut StoreSnapshot,
    embedder: &dyn Embedder,
    skill: &SkillRecord,
    content: &str,
    tags: &[String],
    now: i64,
) -> Result<(), MemoryError> {
    let doc_id = skill_doc_id_for(&skill.id);
    let mut chunks = chunk_markdown_fence_aware(content);
    for chunk in &mut chunks {
        let emb = embedder
            .embed(&chunk.text)
            .map_err(|e| MemoryError::Storage(format!("skill chunk embedding failed: {e}")))?;
        chunk.embedding = Some(emb);
    }
    let created_at_ms = snapshot
        .documents
        .get(&doc_id)
        .map(|d| d.created_at_ms)
        .unwrap_or(now);

    let doc = DocumentRecord {
        id: doc_id.clone(),
        slug: format!("skill-{}", skill.name.to_ascii_lowercase()),
        path: format!("skills/{}", skill.name),
        title: skill.name.clone(),
        content: content.to_string(),
        content_type: "skill".to_string(),
        tags: tags.to_vec(),
        room: None,
        depth: 2,
        created_at_ms,
        updated_at_ms: now,
        chunks,
    };
    snapshot.documents.insert(doc_id, doc);
    Ok(())
}

fn append_skill_ledger(
    snapshot: &mut StoreSnapshot,
    skill_id: &str,
    version: u32,
    action: &str,
    actor: &str,
    package_hash: &str,
    now: i64,
) -> SkillLedgerEntry {
    let seq = snapshot.next_seq;
    snapshot.next_seq = snapshot.next_seq.saturating_add(1);
    let entry = SkillLedgerEntry {
        seq,
        ts_ms: now,
        skill_id: skill_id.to_string(),
        version,
        action: action.to_string(),
        actor: actor.to_string(),
        package_hash: package_hash.to_string(),
    };
    snapshot.skill_ledger.push(entry.clone());
    entry
}

/// List personal skills, optionally filtered by version status (`"draft"`, `"approved"`, etc.).
pub fn skill_list(store: &StoreSnapshot, status_filter: Option<&str>) -> Vec<SkillRecord> {
    let filter = status_filter.map(str::trim).filter(|s| !s.is_empty());
    let mut out: Vec<SkillRecord> = store
        .skills
        .values()
        .filter(|s| match filter {
            Some(st) => s.versions.iter().any(|v| v.status.eq_ignore_ascii_case(st)),
            None => true,
        })
        .cloned()
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Show a single skill record by ID, name, or unique ID prefix.
pub fn skill_show(store: &StoreSnapshot, id_or_name: &str) -> Result<SkillRecord, MemoryError> {
    let id = find_skill_id(store, id_or_name)?;
    store
        .skills
        .get(&id)
        .cloned()
        .ok_or_else(|| MemoryError::NotFound(format!("skill not found: '{id}'")))
}

fn active_or_latest_content(skill: &SkillRecord) -> &str {
    if let Some(cur) = skill.versions.iter().find(|v| v.is_current) {
        return &cur.content;
    }
    skill
        .versions
        .last()
        .map(|v| v.content.as_str())
        .unwrap_or("")
}

/// Search skills using isolated `content_type = "skill"` chunk embeddings + lexical name/description match.
pub fn skill_search(
    store: &StoreSnapshot,
    embedder: &dyn Embedder,
    query: &str,
    limit: usize,
) -> Vec<(SkillRecord, f64)> {
    let q = query.trim();
    if q.is_empty() {
        return Vec::new();
    }
    let q_emb = embedder.embed(q).ok();
    let q_lower = q.to_ascii_lowercase();
    let q_tokens: Vec<String> = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();

    let mut scored: Vec<(SkillRecord, f64)> = Vec::new();
    for skill in store.skills.values() {
        let mut vec_score = 0.0_f64;
        if let Some(ref qe) = q_emb {
            if let Some(doc) = store.documents.get(&skill_doc_id_for(&skill.id)) {
                if let Some(mean) = doc_mean_embedding(doc) {
                    vec_score = cosine_similarity(qe, &mean).max(0.0);
                }
                for ch in &doc.chunks {
                    if let Some(ref ce) = ch.embedding {
                        let s = cosine_similarity(qe, ce).max(0.0);
                        if s > vec_score {
                            vec_score = s;
                        }
                    }
                }
            } else if let Ok(se) = embedder.embed(active_or_latest_content(skill)) {
                vec_score = cosine_similarity(qe, &se).max(0.0);
            }
        }

        let name_l = skill.name.to_ascii_lowercase();
        let desc_l = skill.description.to_ascii_lowercase();
        let body_l = active_or_latest_content(skill).to_ascii_lowercase();
        let mut lex = 0.0_f64;
        if name_l.contains(&q_lower) {
            lex += 0.6;
        }
        if desc_l.contains(&q_lower) {
            lex += 0.3;
        }
        if !q_tokens.is_empty() {
            let hits = q_tokens
                .iter()
                .filter(|t| {
                    name_l.contains(t.as_str())
                        || desc_l.contains(t.as_str())
                        || body_l.contains(t.as_str())
                })
                .count();
            lex += 0.4 * (hits as f64 / q_tokens.len() as f64);
        }

        let total = 0.6 * vec_score + 0.4 * lex.min(1.0);
        if total > 0.0 {
            scored.push((skill.clone(), total));
        }
    }

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.name.cmp(&b.0.name))
    });
    let cap = if limit == 0 { 10 } else { limit };
    scored.truncate(cap);
    scored
}

/// Find skills similar to `id_or_name` using L2 mean-chunk embeddings of isolated skill documents.
pub fn skill_similar(
    store: &StoreSnapshot,
    embedder: &dyn Embedder,
    id_or_name: &str,
    limit: usize,
) -> Result<Vec<(SkillRecord, f64)>, MemoryError> {
    let target_id = find_skill_id(store, id_or_name)?;
    let target = store
        .skills
        .get(&target_id)
        .ok_or_else(|| MemoryError::NotFound(format!("skill not found: '{target_id}'")))?;

    let target_vec = match store
        .documents
        .get(&skill_doc_id_for(&target.id))
        .and_then(doc_mean_embedding)
    {
        Some(v) => v,
        None => embedder
            .embed(active_or_latest_content(target))
            .map_err(MemoryError::Storage)?,
    };

    let mut out = Vec::new();
    for skill in store.skills.values() {
        if skill.id == target_id {
            continue;
        }
        let other_vec = match store
            .documents
            .get(&skill_doc_id_for(&skill.id))
            .and_then(doc_mean_embedding)
        {
            Some(v) => Some(v),
            None => embedder.embed(active_or_latest_content(skill)).ok(),
        };
        if let Some(ov) = other_vec {
            let sim = cosine_similarity(&target_vec, &ov);
            out.push((skill.clone(), sim));
        }
    }

    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.name.cmp(&b.0.name))
    });
    let cap = if limit == 0 { 10 } else { limit };
    out.truncate(cap);
    Ok(out)
}

/// P2 `skill_propose`: create or version a personal skill draft (`status = "draft"`,
/// `is_current = false`), lint `SKILL.md`, compute deterministic SHA-256 package hash,
/// mirror into isolated `content_type = "skill"` doc storage, and append to `skill_ledger`.
pub fn skill_propose(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    embedder: &dyn Embedder,
    name_override: Option<&str>,
    content: &str,
    author: &str,
) -> Result<(SkillRecord, SkillVersion), MemoryError> {
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }

    let clean_content = redact_field(content, cfg.privacy_mode, "SKILL.md")?;
    let clean_override = match name_override.map(str::trim).filter(|s| !s.is_empty()) {
        Some(ov) => Some(redact_field(ov, cfg.privacy_mode, "skill name_override")?),
        None => None,
    };
    let clean_author = if author.trim().is_empty() {
        "agent".to_string()
    } else {
        redact_field(author.trim(), cfg.privacy_mode, "skill author")?
    };

    let mut parsed = match parse_and_lint_skill_md(&clean_content) {
        Ok(p) => p,
        Err(e) => {
            if let Some(ref ov) = clean_override {
                // Allow caller-supplied name if SKILL.md lacked frontmatter name; record warning.
                let synthetic = format!(
                    "---\nname: {ov}\ndescription: Draft skill proposal\n---\n\n{clean_content}"
                );
                let mut p = parse_and_lint_skill_md(&synthetic)?;
                p.warnings
                    .push(format!("frontmatter fallback applied ({e})"));
                p
            } else {
                return Err(e);
            }
        }
    };

    if let Some(ref ov) = clean_override {
        if !parsed.name.eq_ignore_ascii_case(ov) {
            parsed.name = ov.clone();
        }
    }

    let package_hash = compute_package_hash(&parsed.name, &parsed.description, &clean_content);
    let now = now_ms();
    let actor = clean_author.as_str();

    let existing_id = store
        .snapshot
        .skills
        .values()
        .find(|s| s.name.eq_ignore_ascii_case(&parsed.name))
        .map(|s| s.id.clone());

    let backup = store.snapshot.clone();

    let (skill_id, version_rec) = if let Some(eid) = existing_id {
        let skill = store
            .snapshot
            .skills
            .get_mut(&eid)
            .ok_or_else(|| MemoryError::NotFound(format!("skill not found: '{eid}'")))?;
        let next_ver = skill
            .versions
            .iter()
            .map(|v| v.version)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let ver = SkillVersion {
            version: next_ver,
            status: "draft".to_string(),
            is_current: false,
            content: clean_content.clone(),
            author: actor.to_string(),
            created_at_ms: now,
            package_hash: package_hash.clone(),
            lint_warnings: parsed.warnings.clone(),
        };
        if !parsed.description.trim().is_empty() {
            skill.description = parsed.description.clone();
        }
        skill.versions.push(ver.clone());
        (eid, ver)
    } else {
        let new_id = uuid_v7();
        let ver = SkillVersion {
            version: 1,
            status: "draft".to_string(),
            is_current: false,
            content: clean_content.clone(),
            author: actor.to_string(),
            created_at_ms: now,
            package_hash: package_hash.clone(),
            lint_warnings: parsed.warnings.clone(),
        };
        let rec = SkillRecord {
            id: new_id.clone(),
            name: parsed.name.clone(),
            description: parsed.description.clone(),
            package_hash: package_hash.clone(),
            versions: vec![ver.clone()],
            usage_count: 0,
        };
        store.snapshot.skills.insert(new_id.clone(), rec);
        (new_id, ver)
    };

    let skill_clone = store.snapshot.skills[&skill_id].clone();
    if let Err(e) = upsert_isolated_skill_doc(
        &mut store.snapshot,
        embedder,
        &skill_clone,
        active_or_latest_content(&skill_clone),
        &parsed.tags,
        now,
    ) {
        store.snapshot = backup;
        return Err(e);
    }

    append_skill_ledger(
        &mut store.snapshot,
        &skill_id,
        version_rec.version,
        "propose",
        actor,
        &package_hash,
        now,
    );
    push_timeline_event(
        &mut store.snapshot,
        "skill_propose",
        &skill_id,
        actor,
        format!(
            "proposed draft '{}' v{} (warnings={})",
            skill_clone.name,
            version_rec.version,
            version_rec.lint_warnings.len()
        ),
    );

    let payload = JsonValue::object(vec![
        ("skill_id", JsonValue::Str(skill_id.clone())),
        ("version", JsonValue::Int(i64::from(version_rec.version))),
        ("status", JsonValue::Str("draft".into())),
        ("package_hash", JsonValue::Str(package_hash)),
    ]);
    if let Err(err) = store.commit_frame("skill_propose", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }

    Ok((skill_clone, version_rec))
}

/// Approve a specific skill version, strictly gated by `cfg.admin_policy.allow_mcp_skill_approve`
/// when called over MCP. Enforces the single `is_current` invariant and appends to `skill_ledger`.
pub fn skill_approve(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    id_or_name: &str,
    version: u32,
    actor: &str,
    is_mcp_call: bool,
) -> Result<SkillRecord, MemoryError> {
    if is_mcp_call && !cfg.admin_policy.allow_mcp_skill_approve {
        return Err(MemoryError::PolicyDenied(
            "admin_policy: skill_approve over MCP is disabled".into(),
        ));
    }
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let skill_id = find_skill_id(&store.snapshot, id_or_name)?;
    let now = now_ms();
    let clean_actor = if actor.trim().is_empty() {
        "admin".to_string()
    } else {
        redact_field(actor.trim(), cfg.privacy_mode, "skill actor")?
    };
    let actor_str = clean_actor.as_str();

    let backup = store.snapshot.clone();
    let (updated_skill, approved_hash) = {
        let skill = store
            .snapshot
            .skills
            .get_mut(&skill_id)
            .ok_or_else(|| MemoryError::NotFound(format!("skill not found: '{skill_id}'")))?;
        if !skill.versions.iter().any(|v| v.version == version) {
            return Err(MemoryError::NotFound(format!(
                "skill '{}' version {} not found",
                skill.name, version
            )));
        }
        let mut target_hash = String::new();
        for v in &mut skill.versions {
            if v.version == version {
                v.status = "approved".to_string();
                v.is_current = true;
                target_hash = v.package_hash.clone();
            } else {
                v.is_current = false;
            }
        }
        skill.package_hash = target_hash.clone();
        (skill.clone(), target_hash)
    };

    append_skill_ledger(
        &mut store.snapshot,
        &skill_id,
        version,
        "approve",
        actor_str,
        &approved_hash,
        now,
    );
    push_timeline_event(
        &mut store.snapshot,
        "skill_approve",
        &skill_id,
        actor_str,
        format!("approved '{}' v{}", updated_skill.name, version),
    );

    let payload = JsonValue::object(vec![
        ("skill_id", JsonValue::Str(skill_id)),
        ("version", JsonValue::Int(i64::from(version))),
        ("package_hash", JsonValue::Str(approved_hash)),
    ]);
    if let Err(err) = store.commit_frame("skill_approve", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(updated_skill)
}

/// Revert the current active version of a skill to `target_version`, strictly gated by
/// `cfg.admin_policy.allow_mcp_skill_approve` over MCP, maintaining the single `is_current` invariant
/// and appending to `skill_ledger`.
pub fn skill_revert(
    store: &mut MnemaStore,
    cfg: &MnemaConfig,
    id_or_name: &str,
    target_version: u32,
    actor: &str,
    is_mcp_call: bool,
) -> Result<SkillRecord, MemoryError> {
    if is_mcp_call && !cfg.admin_policy.allow_mcp_skill_approve {
        return Err(MemoryError::PolicyDenied(
            "admin_policy: skill_revert over MCP is disabled".into(),
        ));
    }
    if store.readonly {
        return Err(MemoryError::Storage("store is opened read-only".into()));
    }
    let skill_id = find_skill_id(&store.snapshot, id_or_name)?;
    let now = now_ms();
    let clean_actor = if actor.trim().is_empty() {
        "admin".to_string()
    } else {
        redact_field(actor.trim(), cfg.privacy_mode, "skill actor")?
    };
    let actor_str = clean_actor.as_str();

    let backup = store.snapshot.clone();
    let (updated_skill, reverted_hash) = {
        let skill = store
            .snapshot
            .skills
            .get_mut(&skill_id)
            .ok_or_else(|| MemoryError::NotFound(format!("skill not found: '{skill_id}'")))?;
        if !skill.versions.iter().any(|v| v.version == target_version) {
            return Err(MemoryError::NotFound(format!(
                "skill '{}' version {} not found",
                skill.name, target_version
            )));
        }
        let mut target_hash = String::new();
        for v in &mut skill.versions {
            if v.version == target_version {
                v.status = "approved".to_string();
                v.is_current = true;
                target_hash = v.package_hash.clone();
            } else {
                v.is_current = false;
            }
        }
        skill.package_hash = target_hash.clone();
        (skill.clone(), target_hash)
    };

    append_skill_ledger(
        &mut store.snapshot,
        &skill_id,
        target_version,
        "revert",
        actor_str,
        &reverted_hash,
        now,
    );
    push_timeline_event(
        &mut store.snapshot,
        "skill_revert",
        &skill_id,
        actor_str,
        format!("reverted '{}' to v{}", updated_skill.name, target_version),
    );

    let payload = JsonValue::object(vec![
        ("skill_id", JsonValue::Str(skill_id)),
        ("version", JsonValue::Int(i64::from(target_version))),
        ("package_hash", JsonValue::Str(reverted_hash)),
    ]);
    if let Err(err) = store.commit_frame("skill_revert", &payload) {
        store.snapshot = backup;
        return Err(MemoryError::Storage(err));
    }
    Ok(updated_skill)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::docs::doc_list;
    use std::path::PathBuf;

    struct SimpleSkillEmbedder;
    impl Embedder for SimpleSkillEmbedder {
        fn identity(&self) -> &str {
            "skill-test-16"
        }
        fn dims(&self) -> usize {
            16
        }
        fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
            let mut v = vec![0.0_f32; 16];
            for tok in text
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
            {
                let mut h: usize = 7;
                for b in tok.to_ascii_lowercase().bytes() {
                    h = h.wrapping_mul(31).wrapping_add(usize::from(b));
                }
                v[h % 16] += 1.0;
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
        let dir = std::env::temp_dir().join(format!("mnema_skills_test_{name}_{}", uuid_v7()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn p2_propose_lint_admin_gated_approve_revert_and_ledger_append_only() {
        let dir = temp_home("p2_skill");
        let mut store = MnemaStore::open(&dir).expect("open");
        let cfg = MnemaConfig::verbatim_default(dir.clone());
        let emb = SimpleSkillEmbedder;

        let md_v1 = "\
---
name: rust-zero-deps
description: Enforce pure-std zero-dependency Rust compilation and clippy cleanliness.
tags: [rust, hygiene]
---
# Zero-Dep Rust Checklist
1. Verify Cargo.toml has zero dependencies.
2. Run cargo clippy --all-targets -- -D warnings.
";

        let (s1, v1) =
            skill_propose(&mut store, &cfg, &emb, None, md_v1, "agent-1").expect("propose v1");
        assert_eq!(v1.version, 1);
        assert_eq!(v1.status, "draft");
        assert!(!v1.is_current);
        assert!(v1.lint_warnings.is_empty());
        assert_eq!(store.snapshot.skill_ledger.len(), 1);

        // Skill doc mirror MUST be isolated from normal doc_list!
        assert!(doc_list(&store.snapshot, None, None, None).is_empty());
        assert_eq!(
            doc_list(&store.snapshot, None, None, Some("skill")).len(),
            1
        );

        // MCP approve MUST fail closed by default!
        let mcp_denied = skill_approve(&mut store, &cfg, &s1.name, 1, "agent-1", true);
        assert!(matches!(mcp_denied, Err(MemoryError::PolicyDenied(_))));

        // CLI/admin approve succeeds!
        let approved_v1 =
            skill_approve(&mut store, &cfg, &s1.name, 1, "human-admin", false).expect("approve v1");
        assert_eq!(
            approved_v1.versions.iter().filter(|v| v.is_current).count(),
            1
        );
        assert!(approved_v1.versions[0].is_current);

        // Propose v2 -> stays draft, does NOT flip v1's is_current!
        let md_v2 = "\
---
name: rust-zero-deps
description: Extended zero-dep checklist including cargo fmt check.
---
# Extended Checklist
Run cargo fmt --check too.
";
        let (s2, v2) =
            skill_propose(&mut store, &cfg, &emb, None, md_v2, "agent-1").expect("propose v2");
        assert_eq!(v2.version, 2);
        assert_eq!(v2.status, "draft");
        assert!(!v2.is_current);
        assert!(s2.versions[0].is_current);

        // Approve v2, then revert back to v1 -> single is_current invariant holds at every step!
        let approved_v2 =
            skill_approve(&mut store, &cfg, &s1.name, 2, "human-admin", false).expect("approve v2");
        assert_eq!(
            approved_v2.versions.iter().filter(|v| v.is_current).count(),
            1
        );
        assert!(approved_v2.versions[1].is_current);

        let reverted =
            skill_revert(&mut store, &cfg, &s1.name, 1, "human-admin", false).expect("revert v1");
        assert_eq!(reverted.versions.iter().filter(|v| v.is_current).count(), 1);
        assert!(reverted.versions[0].is_current);
        assert!(!reverted.versions[1].is_current);

        // Strictly append-only ledger has all 5 lifecycle entries (propose, approve, propose, approve, revert).
        assert_eq!(store.snapshot.skill_ledger.len(), 5);

        let hits = skill_search(&store.snapshot, &emb, "clippy zero-dep", 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0.name, "rust-zero-deps");

        // Second skill for skill_similar + linter warning coverage (non-kebab, short desc, unclosed fence).
        let warn_md = "\
---
name: Bad_Name
description: short
---
No heading and unclosed fence:
```rust
fn x() {}
";
        let (s_warn, v_warn) =
            skill_propose(&mut store, &cfg, &emb, None, warn_md, "agent-2").expect("warn propose");
        assert!(v_warn.lint_warnings.len() >= 3);
        let sim = skill_similar(&store.snapshot, &emb, &s1.name, 5).expect("skill_similar");
        assert_eq!(sim.len(), 1);
        assert_eq!(sim[0].0.id, s_warn.id);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
