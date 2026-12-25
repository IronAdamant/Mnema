//! Query-construction, git-diff stem extraction, bare-ticket-ID signal-floor filtering,
//! and inactive/workspace scoping helpers for [`crate::recall_sync`].

use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::time::Duration;

use crate::fuzzy::{is_query_stopword, split_identifier};
use crate::mcp_format::cap_chars;
use crate::memory::{is_tombstoned_content, redact_field};
use crate::project_root::read_validated_context_file;
use crate::search::tokenize_bm25;
use crate::types::{EdgeType, MemoryRecord, StoreSnapshot};
use crate::velum::os_tools::run_with_deadline;
use crate::velum::privacy::PrivacyMode;
use crate::velum::root::has_git_marker;

const MAX_CONTEXT_BYTES: u64 = 256 * 1024;
const GIT_DIFF_TIMEOUT: Duration = Duration::from_secs(5);

/// Parsed orthogonal query channels and signal-floor accounting.
#[derive(Debug, Clone)]
pub struct BuiltQueries {
    pub semantic_query: String,
    pub subsystem_terms: Vec<String>,
    pub keywords: Vec<String>,
    pub distinct_non_id_terms: usize,
    pub all_signal_terms: HashSet<String>,
}

/// Construct the 3 orthogonal recall channels (intent + headings, git-diff stems + backtick
/// code identifiers, domain keywords) and count distinct non-ID semantic terms.
pub fn build_orthogonal_queries(
    text: &str,
    context_file: Option<&Path>,
    raw_keywords: &[String],
    workspace: Option<&Path>,
) -> BuiltQueries {
    build_orthogonal_queries_checked(
        text,
        context_file,
        raw_keywords,
        workspace,
        false,
        PrivacyMode::Redact,
    )
    .unwrap_or_else(|_| {
        build_orthogonal_queries_checked(
            text,
            None,
            raw_keywords,
            workspace,
            false,
            PrivacyMode::Redact,
        )
        .unwrap_or(BuiltQueries {
            semantic_query: String::new(),
            subsystem_terms: Vec::new(),
            keywords: Vec::new(),
            distinct_non_id_terms: 0,
            all_signal_terms: HashSet::new(),
        })
    })
}

/// Validated, privacy-redacted 3-channel query builder for `mnema recall-sync` / `mnema_recall_sync`.
pub fn build_orthogonal_queries_checked(
    text: &str,
    context_file: Option<&Path>,
    raw_keywords: &[String],
    workspace: Option<&Path>,
    confine_context_to_workspace: bool,
    privacy_mode: PrivacyMode,
) -> Result<BuiltQueries, String> {
    let context_body = match context_file {
        Some(raw) => Some(read_validated_context_file(
            raw,
            workspace,
            confine_context_to_workspace,
            MAX_CONTEXT_BYTES,
        )?),
        None => None,
    };
    let clean_term =
        |val: &str, label: &str| redact_field(val, privacy_mode, label).map_err(|e| e.to_string());

    // Query 1: intent text + H1/H2 headings from context file (privacy-redacted).
    let mut semantic_parts = Vec::new();
    let trimmed_text = clean_term(text.trim(), "recall_sync text")?;
    if !trimmed_text.is_empty() {
        semantic_parts.push(trimmed_text.clone());
    }
    if let Some(ref ctx) = context_body {
        for heading in extract_markdown_headings(ctx) {
            let safe_h = clean_term(&heading, "context heading")?;
            if !safe_h.is_empty()
                && !semantic_parts
                    .iter()
                    .any(|p| p.eq_ignore_ascii_case(&safe_h))
            {
                semantic_parts.push(safe_h);
            }
        }
    }
    let semantic_query = clean_term(&semantic_parts.join(" "), "semantic query")?;

    // Query 2: git-diff file stems + backtick code identifiers (privacy-redacted).
    let mut subsystem_set: BTreeSet<String> = BTreeSet::new();
    let mut push_sub = |raw: &str, label: &str| -> Result<(), String> {
        let safe = clean_term(raw, label)?;
        if !safe.is_empty() {
            subsystem_set.insert(safe);
        }
        Ok(())
    };
    if let Some(ws) = workspace {
        for stem in collect_git_diff_stems(ws) {
            push_sub(&stem, "subsystem term")?;
        }
    }
    for ident in extract_backtick_identifiers(&trimmed_text) {
        push_sub(&ident, "subsystem identifier")?;
    }
    if let Some(ref ctx) = context_body {
        for ident in extract_backtick_identifiers(ctx) {
            push_sub(&ident, "context identifier")?;
        }
    }
    let subsystem_terms: Vec<String> = subsystem_set.into_iter().take(24).collect();

    // Query 3: explicit domain keywords (deduplicated & privacy-redacted).
    let mut kw_seen: HashSet<String> = HashSet::new();
    let mut keywords: Vec<String> = Vec::new();
    for raw in raw_keywords {
        for piece in raw.split(',') {
            let clean = clean_term(piece.trim(), "keyword")?;
            if !clean.is_empty() && kw_seen.insert(clean.to_ascii_lowercase()) {
                keywords.push(clean);
            }
        }
    }

    let mut signal_terms: HashSet<String> = HashSet::new();
    collect_non_id_terms(&semantic_query, &mut signal_terms);
    for t in &subsystem_terms {
        collect_non_id_terms(t, &mut signal_terms);
    }
    for k in &keywords {
        collect_non_id_terms(k, &mut signal_terms);
    }

    Ok(BuiltQueries {
        semantic_query,
        subsystem_terms,
        keywords,
        distinct_non_id_terms: signal_terms.len(),
        all_signal_terms: signal_terms,
    })
}

/// Extract up to 6 H1/H2 headings from a Markdown handoff or context file.
pub fn extract_markdown_headings(md: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in md.lines() {
        let t = line.trim();
        let heading = t
            .strip_prefix("# ")
            .or_else(|| t.strip_prefix("## "))
            .map(str::trim);
        if let Some(h) = heading {
            if !h.is_empty() {
                out.push(h.to_string());
                if out.len() >= 6 {
                    break;
                }
            }
        }
    }
    out
}

/// Extract backtick-delimited code identifiers from prose or Markdown.
pub fn extract_backtick_identifiers(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let start = i + 1;
            if let Some(rel_end) = text[start..].find('`') {
                let candidate = text[start..start + rel_end].trim();
                if !candidate.is_empty()
                    && candidate.len() <= 64
                    && !candidate.contains('\n')
                    && candidate.chars().any(char::is_alphabetic)
                    && !is_bare_tracking_id(candidate)
                {
                    out.push(candidate.to_string());
                }
                i = start + rel_end + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn collect_git_diff_stems(workspace: &Path) -> Vec<String> {
    if !has_git_marker(workspace) {
        return Vec::new();
    }
    let ws_str = workspace.to_string_lossy();
    let mut stems: BTreeSet<String> = BTreeSet::new();
    let env_vars = [("GIT_OPTIONAL_LOCKS", "0"), ("GIT_TERMINAL_PROMPT", "0")];
    for extra in [
        &["diff", "--name-only"][..],
        &["diff", "--cached", "--name-only"][..],
    ] {
        let mut args: Vec<&str> = vec!["-C", ws_str.as_ref(), "--no-optional-locks"];
        args.extend_from_slice(extra);
        if let Ok(out) =
            run_with_deadline("git", &args, None, GIT_DIFF_TIMEOUT, 256 * 1024, &env_vars)
        {
            if out.exit_code == 0 && !out.timed_out {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Some(stem) = Path::new(trimmed).file_stem().and_then(|s| s.to_str()) {
                        let lc = stem.to_ascii_lowercase();
                        if lc.len() >= 2
                            && !matches!(lc.as_str(), "mod" | "lib" | "main" | "index" | "readme")
                            && !is_bare_tracking_id(&lc)
                        {
                            stems.insert(lc);
                        }
                    }
                }
            }
        }
    }
    stems.into_iter().collect()
}

/// Returns `true` if `raw` is a bare ticket/tracking identifier (`bd-123`, `bd-123.1`,
/// `task-12`, `issue-45`, `pr-9`, `gh-7`, `gh#456`, `#123`, composite `bd-123/gh-456` or
/// `bd-123:pr-99`, or purely numeric/dotted-numeric).
pub fn is_bare_tracking_id(raw: &str) -> bool {
    let trimmed = raw.trim().trim_matches(|c: char| {
        matches!(
            c,
            '#' | '[' | ']' | '(' | ')' | '{' | '}' | ',' | '.' | ':' | ';' | '"' | '\'' | '`'
        )
    });
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.contains('/') || trimmed.contains(':') {
        let parts: Vec<&str> = trimmed
            .split(['/', ':'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        return !parts.is_empty() && parts.iter().all(|p| is_single_tracking_id(p));
    }
    is_single_tracking_id(trimmed)
}

fn is_single_tracking_id(trimmed: &str) -> bool {
    let trimmed = trimmed.trim().trim_matches(|c: char| {
        matches!(
            c,
            '#' | '[' | ']' | '(' | ')' | '{' | '}' | ',' | '.' | ':' | ';' | '"' | '\'' | '`'
        )
    });
    if trimmed.is_empty() {
        return true;
    }
    if trimmed
        .split('.')
        .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()))
    {
        return true;
    }
    let lc = trimmed.to_ascii_lowercase();
    if let Some((prefix, suffix)) = lc
        .split_once('-')
        .or_else(|| lc.split_once('_'))
        .or_else(|| lc.split_once('#'))
    {
        let prefix_letters = !prefix.is_empty()
            && prefix.len() <= 6
            && prefix.bytes().all(|b| b.is_ascii_alphabetic());
        let suffix_numeric = !suffix.is_empty()
            && suffix
                .split(['.', '-'])
                .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()));
        if prefix_letters && suffix_numeric {
            return true;
        }
    }
    false
}

fn collect_non_id_terms(text: &str, out: &mut HashSet<String>) {
    for raw_word in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | ';' | ':' | '/' | '|' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`'
            )
    }) {
        let cleaned = raw_word.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '-' && c != '_' && c != '#' && c != '.'
        });
        if cleaned.is_empty() || is_bare_tracking_id(cleaned) {
            continue;
        }
        for tok in split_identifier(cleaned) {
            if tok.len() >= 2
                && !tok.bytes().all(|b| b.is_ascii_digit())
                && !is_query_stopword(&tok)
                && !matches!(
                    tok.as_str(),
                    "fix"
                        | "update"
                        | "check"
                        | "work"
                        | "task"
                        | "todo"
                        | "item"
                        | "note"
                        | "file"
                )
            {
                out.insert(tok);
            }
        }
    }
}

/// Collect IDs of every superseded, forgotten, deprecated, expired, or tombstoned memory.
pub fn collect_inactive_memory_ids(snapshot: &StoreSnapshot, now: i64) -> HashSet<String> {
    let mut superseded_targets: HashSet<&str> = HashSet::new();
    for edge in &snapshot.memory_edges {
        if edge.edge_type == EdgeType::Supersedes {
            superseded_targets.insert(edge.target_id.as_str());
        }
    }

    let mut inactive = HashSet::new();
    for mem in snapshot.memories.values() {
        let is_superseded = superseded_targets.contains(mem.id.as_str());
        let is_expired = mem.valid_until_ms.is_some_and(|u| u < now);
        let is_tombstoned =
            !snapshot.tombstones.is_empty() && is_tombstoned_content(snapshot, &mem.content);
        if mem.deprecated
            || mem.deprecate_reason.is_some()
            || is_superseded
            || is_expired
            || is_tombstoned
        {
            inactive.insert(mem.id.clone());
        }
    }
    inactive
}

/// Count how many inactive memories would otherwise have overlapped with `signal_terms`.
pub fn count_matching_inactive(
    snapshot: &StoreSnapshot,
    inactive_ids: &HashSet<String>,
    signal_terms: &HashSet<String>,
) -> usize {
    if inactive_ids.is_empty() || signal_terms.is_empty() {
        return 0;
    }
    let mut matched = 0usize;
    for id in inactive_ids {
        let Some(mem) = snapshot.memories.get(id) else {
            continue;
        };
        let toks: HashSet<String> = tokenize_bm25(&mem.content).into_iter().collect();
        if signal_terms.iter().any(|t| toks.contains(t)) {
            matched += 1;
        }
    }
    matched
}

/// Returns `true` when a memory explicitly belongs to the active workspace slug.
pub fn memory_matches_workspace(mem: &MemoryRecord, slug: &str) -> bool {
    if mem
        .metadata
        .get("project")
        .is_some_and(|p| p.eq_ignore_ascii_case(slug))
    {
        return true;
    }
    if let Some(ref room) = mem.room {
        let r_lc = room.to_ascii_lowercase();
        let s_lc = slug.to_ascii_lowercase();
        if r_lc == s_lc
            || r_lc == format!("project:{s_lc}")
            || r_lc.starts_with(&format!("{s_lc}:"))
        {
            return true;
        }
    }
    let tag_proj = format!("project:{slug}");
    mem.tags
        .iter()
        .any(|t| t.eq_ignore_ascii_case(slug) || t.eq_ignore_ascii_case(&tag_proj))
}

/// Returns `true` when a memory is explicitly bound to a *different* workspace/project.
pub fn memory_belongs_to_other_project(mem: &MemoryRecord, slug: &str) -> bool {
    if let Some(p) = mem.metadata.get("project") {
        if !p.trim().is_empty() && !p.eq_ignore_ascii_case(slug) {
            return true;
        }
    }
    if let Some(ref room) = mem.room {
        if let Some(proj_name) = room
            .strip_prefix("project:")
            .or_else(|| room.strip_prefix("PROJECT:"))
        {
            if !proj_name.trim().is_empty() && !proj_name.eq_ignore_ascii_case(slug) {
                return true;
            }
        }
    }
    false
}

/// Derive a concise single-line title from stored memory or frontmatter-bearing sibling note.
pub fn derive_hit_title(content: &str) -> String {
    let clean = content.strip_prefix('\u{feff}').unwrap_or(content);
    let trimmed = clean.trim_start();
    let body_slice = if let Some(after_open) = trimmed.strip_prefix("---") {
        if let Some(rest) = after_open
            .strip_prefix("\r\n")
            .or_else(|| after_open.strip_prefix('\n'))
        {
            let mut fm_title: Option<String> = None;
            let mut fm_summary: Option<String> = None;
            let mut body_offset: Option<usize> = None;
            let mut offset = 0usize;
            for line in rest.split_inclusive('\n') {
                let no_nl = line.trim_end_matches(['\r', '\n']);
                if no_nl.trim() == "---" {
                    body_offset = Some(offset + line.len());
                    break;
                }
                if let Some((k, v)) = no_nl.split_once(':') {
                    let key = k.trim();
                    let val = v.trim().trim_matches('"').trim_matches('\'').trim();
                    if !val.is_empty() {
                        if key.eq_ignore_ascii_case("title") && fm_title.is_none() {
                            fm_title = Some(val.to_string());
                        } else if key.eq_ignore_ascii_case("summary") && fm_summary.is_none() {
                            fm_summary = Some(val.to_string());
                        }
                    }
                }
                offset += line.len();
            }
            if let Some(t) = fm_title.or(fm_summary) {
                return cap_chars(&t, 96).0;
            }
            body_offset.map(|off| &rest[off..]).unwrap_or(clean)
        } else {
            clean
        }
    } else {
        clean
    };

    if let Some(heading) = body_slice.lines().map(str::trim).find_map(|l| {
        let h = l.trim_start_matches('#');
        if h.len() < l.len() && h.starts_with(' ') {
            let t = h.trim();
            (!t.is_empty()).then_some(t)
        } else {
            None
        }
    }) {
        return cap_chars(heading, 96).0;
    }

    let first_line = body_slice
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && *l != "---")
        .unwrap_or("")
        .trim_start_matches('#')
        .trim();
    cap_chars(first_line, 96).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_ticket_ids_fail_signal_floor_cleanly() {
        assert!(is_bare_tracking_id("bd-123"));
        assert!(is_bare_tracking_id("task-12"));
        assert!(is_bare_tracking_id("ISSUE_45"));
        assert!(is_bare_tracking_id("#999"));
        assert!(!is_bare_tracking_id("arena_lock"));
        assert!(!is_bare_tracking_id("tsan"));

        let built = build_orthogonal_queries(
            "bd-123 task-12",
            None,
            &["gh-42".into(), "pr-7".into()],
            None,
        );
        assert_eq!(built.distinct_non_id_terms, 0);
    }

    #[test]
    fn extracts_backtick_identifiers_and_headings() {
        let md = "# Arena Deadlock Fix\n## Lock Order\nHold `arena_mu` before `lease_table_mu`.\n";
        assert_eq!(
            extract_markdown_headings(md),
            vec!["Arena Deadlock Fix", "Lock Order"]
        );
        assert_eq!(
            extract_backtick_identifiers(md),
            vec!["arena_mu", "lease_table_mu"]
        );
    }
}
