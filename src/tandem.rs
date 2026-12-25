//! Read-Only Federated Mem-Harness Indexer (`mnema-tandem`).
//!
//! Strictly read-only across all foreign sibling stores (`relatum`, `libellus`, `wikifier`,
//! `trammel`, `adsertio`, `atlas`): performs zero writes, zero lockfile creation, and zero
//! mutation of any scanned directory. Uses incremental SHA-256 content-hash diffing into
//! `store.snapshot.federated_refs`, runs `velum::privacy::redact` before indexing, embeds
//! new/modified entries, and evicts deleted entries.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::embedder::Embedder;
use crate::memory::push_timeline_event;
use crate::store::MnemaStore;
use crate::types::FederatedRef;
use crate::velum::crypto::sha256_hex;
use crate::velum::json::JsonValue;
use crate::velum::privacy::{redact, PrivacyMode};

/// Maximum individual foreign file size read during tandem indexing (2 MiB).
const MAX_FOREIGN_FILE_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum directory walk depth inside a foreign store directory.
const MAX_WALK_DEPTH: usize = 16;

/// Summary report returned by [`sync_tandem`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TandemSyncReport {
    pub roots_scanned: usize,
    pub files_seen: usize,
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub evicted: usize,
    pub skipped_errors: usize,
    pub by_store: BTreeMap<String, usize>,
}

impl TandemSyncReport {
    pub fn to_json(&self) -> JsonValue {
        let store_entries: Vec<(String, JsonValue)> = self
            .by_store
            .iter()
            .map(|(k, v)| (k.clone(), JsonValue::Int(*v as i64)))
            .collect();
        JsonValue::object(vec![
            ("roots_scanned", JsonValue::Int(self.roots_scanned as i64)),
            ("files_seen", JsonValue::Int(self.files_seen as i64)),
            ("added", JsonValue::Int(self.added as i64)),
            ("updated", JsonValue::Int(self.updated as i64)),
            ("unchanged", JsonValue::Int(self.unchanged as i64)),
            ("evicted", JsonValue::Int(self.evicted as i64)),
            ("skipped_errors", JsonValue::Int(self.skipped_errors as i64)),
            ("by_store", JsonValue::Object(store_entries)),
        ])
    }
}

/// Discover default read-only scan roots: current working directory (if it contains sibling
/// Mem-Harness stores and is neither `$HOME` nor a filesystem root) plus every project
/// directory under `~/.mem-harness/projects/*`.
pub fn default_scan_roots() -> Vec<PathBuf> {
    let cwd = std::env::current_dir().ok().filter(|p| {
        !crate::velum::root::is_home_dir(p)
            && !crate::velum::root::is_filesystem_root(p)
            && has_any_sibling_store(p)
    });
    default_scan_roots_with_repo(cwd.as_deref())
}

/// Discover read-only scan roots given an explicit optional `active_repo` plus every project
/// directory under `~/.mem-harness/projects/*`. Never returns `$HOME` or a filesystem root.
pub fn default_scan_roots_with_repo(active_repo: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut seen = BTreeSet::new();

    if let Some(repo) = active_repo {
        if repo.is_dir()
            && !crate::velum::root::is_home_dir(repo)
            && !crate::velum::root::is_filesystem_root(repo)
            && seen.insert(repo.to_path_buf())
        {
            roots.push(repo.to_path_buf());
        }
    }

    if let Some(home) = crate::server::user_home_dir() {
        let mh_projects = home.join(".mem-harness").join("projects");
        if let Ok(rd) = fs::read_dir(&mh_projects) {
            let mut entries: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            entries.sort();
            for dir in entries {
                if seen.insert(dir.clone()) {
                    roots.push(dir);
                }
            }
        }
    }

    roots
}

pub(crate) struct DiscoveredEntry {
    pub source_store: String,
    pub project: String,
    pub canonical_ref: String,
    pub authoritative_tool: String,
    pub title: String,
    pub raw_content: String,
    pub tags: Vec<String>,
    pub mtime_ns: u64,
    pub size: u64,
    pub sha256: String,
}

pub(crate) fn has_any_sibling_store(dir: &Path) -> bool {
    dir.join(".swarmnotes").is_dir()
        || dir.join(".libellus").is_dir()
        || dir.join(".wikifier").is_dir()
        || dir.join(".trammel").is_dir()
        || dir.join(".adsertio").is_dir()
        || dir.join(".atlas").join("graph.json").is_file()
        || dir.join("graphify-out").join("graph.json").is_file()
}

fn expand_project_roots(scan_roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut projects = Vec::new();
    let mut seen = BTreeSet::new();
    for root in scan_roots {
        if !root.is_dir() {
            continue;
        }
        if has_any_sibling_store(root) && seen.insert(root.clone()) {
            projects.push(root.clone());
        }
        // Also support passing a container directory such as `~/.mem-harness/projects`.
        if let Ok(rd) = fs::read_dir(root) {
            let mut subdirs: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            subdirs.sort();
            for sub in subdirs {
                let name = sub.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with('.') || name == "target" || name == "node_modules" {
                    continue;
                }
                if has_any_sibling_store(&sub) && seen.insert(sub.clone()) {
                    projects.push(sub);
                }
            }
        }
    }
    projects
}

pub(crate) fn project_slug(project_dir: &Path) -> String {
    let raw = project_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("default");
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    if out.is_empty() {
        "default".to_string()
    } else {
        out
    }
}

fn collect_files_recursive(
    root: &Path,
    exts: &[&str],
    depth: usize,
    out: &mut Vec<PathBuf>,
    errors: &mut usize,
) {
    if depth > MAX_WALK_DEPTH {
        return;
    }
    let Ok(rd) = fs::read_dir(root) else {
        *errors += 1;
        return;
    };
    let mut children: Vec<PathBuf> = Vec::new();
    for entry in rd {
        match entry {
            Ok(e) => children.push(e.path()),
            Err(_) => *errors += 1,
        }
    }
    children.sort();

    for path in children {
        let Ok(meta) = fs::symlink_metadata(&path) else {
            *errors += 1;
            continue;
        };
        // Skip symlinks to prevent traversal outside the foreign store.
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_files_recursive(&path, exts, depth + 1, out, errors);
        } else if meta.is_file() {
            let ext_ok = if exts.is_empty() {
                true
            } else {
                path.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| exts.iter().any(|allowed| e.eq_ignore_ascii_case(allowed)))
                    .unwrap_or(false)
            };
            if ext_ok {
                out.push(path);
            }
        }
    }
}

fn read_text_bounded(path: &Path) -> Result<(String, u64, u64), String> {
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    let size = meta.len();
    if size > MAX_FOREIGN_FILE_BYTES {
        return Err(format!("file exceeds {MAX_FOREIGN_FILE_BYTES} bytes"));
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let raw_text = String::from_utf8_lossy(&bytes);
    let text = raw_text
        .strip_prefix('\u{feff}')
        .unwrap_or(&raw_text)
        .to_string();
    Ok((text, mtime_ns, size))
}

fn rel_posix_path(base: &Path, path: &Path) -> String {
    path.strip_prefix(base)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn extract_frontmatter_field(content: &str, key: &str) -> Option<String> {
    let trimmed = content.trim_start();
    let after_open = trimmed.strip_prefix("---")?;
    let rest = after_open
        .strip_prefix("\r\n")
        .or_else(|| after_open.strip_prefix('\n'))?;
    for line in rest.lines() {
        if line.trim() == "---" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case(key) {
                let val = v.trim().trim_matches('"').trim_matches('\'').trim();
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

fn extract_first_heading_or_fallback(content: &str, fallback: &str) -> String {
    if let Some(title) = extract_frontmatter_field(content, "title") {
        return title;
    }
    if let Some(summary) = extract_frontmatter_field(content, "summary") {
        return summary;
    }
    for line in content.lines() {
        let t = line.trim();
        if let Some(h) = t.strip_prefix("# ") {
            let clean = h.trim();
            if !clean.is_empty() {
                return clean.to_string();
            }
        }
    }
    fallback.to_string()
}

/// Returns `true` if a Markdown note's YAML frontmatter marks it as superseded,
/// deprecated, archived, retracted, expired, or otherwise inactive.
pub(crate) fn is_inactive_frontmatter_note(content: &str) -> bool {
    if let Some(status) = extract_frontmatter_field(content, "status") {
        if matches!(
            status.trim().to_ascii_lowercase().as_str(),
            "superseded"
                | "deprecated"
                | "archived"
                | "retracted"
                | "deleted"
                | "expired"
                | "obsolete"
        ) {
            return true;
        }
    }
    if let Some(sup_by) = extract_frontmatter_field(content, "superseded_by") {
        let v = sup_by.trim().to_ascii_lowercase();
        if !v.is_empty() && !matches!(v.as_str(), "null" | "none" | "~" | "false") {
            return true;
        }
    }
    false
}

pub(crate) fn scan_relatum_dir(
    base: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    if !base.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_files_recursive(base, &["md"], 0, &mut files, errors);
    for path in files {
        if path.parent().is_some_and(|p| p.join(".not-notes").exists()) {
            continue;
        }
        *files_seen += 1;
        let Ok((text, mtime_ns, size)) = read_text_bounded(&path) else {
            *errors += 1;
            continue;
        };
        if is_inactive_frontmatter_note(&text) {
            continue;
        }
        let rel = rel_posix_path(base, &path);
        let id = extract_frontmatter_field(&text, "id")
            .unwrap_or_else(|| rel.strip_suffix(".md").unwrap_or(&rel).to_string());
        let title = extract_first_heading_or_fallback(&text, &id);
        let canonical_ref = format!("relatum:{project}:{id}");
        let sha256 = sha256_hex(text.as_bytes());
        let mut tags = vec!["relatum".to_string(), project.to_string()];
        if let Some(kind) = extract_frontmatter_field(&text, "kind") {
            if !tags.iter().any(|t| t.eq_ignore_ascii_case(&kind)) {
                tags.push(kind);
            }
        }
        entries.push(DiscoveredEntry {
            source_store: "relatum".to_string(),
            project: project.to_string(),
            canonical_ref,
            authoritative_tool: "relatum_get".to_string(),
            title,
            raw_content: text,
            tags,
            mtime_ns,
            size,
            sha256,
        });
    }
}

fn scan_relatum(
    project_dir: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    scan_relatum_dir(
        &project_dir.join(".swarmnotes"),
        project,
        entries,
        files_seen,
        errors,
    );
}

pub(crate) fn scan_libellus_dir(
    base: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    if !base.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_files_recursive(base, &["md", "jsonl"], 0, &mut files, errors);
    for path in files {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.eq_ignore_ascii_case("ledger.jsonl")
                || name.eq_ignore_ascii_case("outcomes.jsonl")
            {
                continue;
            }
        }
        *files_seen += 1;
        let Ok((text, mtime_ns, size)) = read_text_bounded(&path) else {
            *errors += 1;
            continue;
        };
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("md"))
            && is_inactive_frontmatter_note(&text)
        {
            continue;
        }
        let rel = rel_posix_path(base, &path);
        let title = extract_first_heading_or_fallback(&text, &rel);
        let canonical_ref = format!("libellus:{project}:{rel}");
        let sha256 = sha256_hex(text.as_bytes());
        entries.push(DiscoveredEntry {
            source_store: "libellus".to_string(),
            project: project.to_string(),
            canonical_ref,
            authoritative_tool: "libellus_get".to_string(),
            title,
            raw_content: text,
            tags: vec!["libellus".to_string(), project.to_string()],
            mtime_ns,
            size,
            sha256,
        });
    }
}

fn scan_libellus(
    project_dir: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    scan_libellus_dir(
        &project_dir.join(".libellus"),
        project,
        entries,
        files_seen,
        errors,
    );
}

pub(crate) fn scan_wikifier(
    project_dir: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    let base = project_dir.join(".wikifier");
    if !base.is_dir() {
        return;
    }
    let mut files: Vec<(PathBuf, String)> = Vec::new();
    let mut inner_files = Vec::new();
    collect_files_recursive(&base, &["md", "txt", "json"], 0, &mut inner_files, errors);
    for path in inner_files {
        let rel = rel_posix_path(&base, &path);
        files.push((path, rel));
    }

    // Real Wikifier workspaces place journals & map-first docs at the project root alongside `.wikifier/`.
    let root_journal = project_dir.join("journal");
    if root_journal.is_dir() {
        let mut j_files = Vec::new();
        collect_files_recursive(&root_journal, &["md"], 0, &mut j_files, errors);
        for path in j_files {
            let rel = rel_posix_path(project_dir, &path);
            files.push((path, rel));
        }
    }
    for root_doc in ["file_health.md", "library.md", "pending_updates.md"] {
        let p = project_dir.join(root_doc);
        if let Ok(meta) = fs::symlink_metadata(&p) {
            if !meta.file_type().is_symlink() && meta.is_file() {
                files.push((p, root_doc.to_string()));
            }
        }
    }

    for (path, rel) in files {
        *files_seen += 1;
        let Ok((text, mtime_ns, size)) = read_text_bounded(&path) else {
            *errors += 1;
            continue;
        };
        let title = extract_first_heading_or_fallback(&text, &rel);
        let canonical_ref = format!("wikifier:{project}:{rel}");
        let sha256 = sha256_hex(text.as_bytes());
        entries.push(DiscoveredEntry {
            source_store: "wikifier".to_string(),
            project: project.to_string(),
            canonical_ref,
            authoritative_tool: "wikifier_why_file".to_string(),
            title,
            raw_content: text,
            tags: vec!["wikifier".to_string(), project.to_string()],
            mtime_ns,
            size,
            sha256,
        });
    }
}

pub(crate) fn scan_trammel_dir(
    base: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    if !base.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_files_recursive(base, &["json", "md"], 0, &mut files, errors);
    for path in files {
        *files_seen += 1;
        let Ok((text, mtime_ns, size)) = read_text_bounded(&path) else {
            *errors += 1;
            continue;
        };
        let rel = rel_posix_path(base, &path);
        let plan_id = rel
            .strip_suffix(".json")
            .or_else(|| rel.strip_suffix(".md"))
            .unwrap_or(&rel)
            .to_string();
        let title = if path.extension().and_then(|e| e.to_str()) == Some("json") {
            JsonValue::parse(&text)
                .ok()
                .and_then(|v| {
                    v.get("title")
                        .or_else(|| v.get("name"))
                        .and_then(|s| s.as_str())
                        .map(String::from)
                })
                .unwrap_or_else(|| plan_id.clone())
        } else {
            extract_first_heading_or_fallback(&text, &plan_id)
        };
        let canonical_ref = format!("trammel:{project}:{plan_id}");
        let sha256 = sha256_hex(text.as_bytes());
        entries.push(DiscoveredEntry {
            source_store: "trammel".to_string(),
            project: project.to_string(),
            canonical_ref,
            authoritative_tool: "trammel_get_plan".to_string(),
            title,
            raw_content: text,
            tags: vec!["trammel".to_string(), project.to_string()],
            mtime_ns,
            size,
            sha256,
        });
    }
}

fn scan_trammel(
    project_dir: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    scan_trammel_dir(
        &project_dir.join(".trammel"),
        project,
        entries,
        files_seen,
        errors,
    );
}

pub(crate) fn scan_adsertio_dir(
    base: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    if !base.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_files_recursive(base, &["json", "md"], 0, &mut files, errors);
    for path in files {
        *files_seen += 1;
        let Ok((text, mtime_ns, size)) = read_text_bounded(&path) else {
            *errors += 1;
            continue;
        };
        let rel = rel_posix_path(base, &path);
        let claim_id = rel
            .strip_suffix(".json")
            .or_else(|| rel.strip_suffix(".md"))
            .unwrap_or(&rel)
            .to_string();
        let title = if path.extension().and_then(|e| e.to_str()) == Some("json") {
            JsonValue::parse(&text)
                .ok()
                .and_then(|v| {
                    v.get("claim")
                        .or_else(|| v.get("title"))
                        .or_else(|| v.get("id"))
                        .and_then(|s| s.as_str())
                        .map(String::from)
                })
                .unwrap_or_else(|| claim_id.clone())
        } else {
            extract_first_heading_or_fallback(&text, &claim_id)
        };
        let canonical_ref = format!("adsertio:{project}:{claim_id}");
        let sha256 = sha256_hex(text.as_bytes());
        entries.push(DiscoveredEntry {
            source_store: "adsertio".to_string(),
            project: project.to_string(),
            canonical_ref,
            authoritative_tool: "adsertio_view".to_string(),
            title,
            raw_content: text,
            tags: vec!["adsertio".to_string(), project.to_string()],
            mtime_ns,
            size,
            sha256,
        });
    }
}

fn scan_adsertio(
    project_dir: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    scan_adsertio_dir(
        &project_dir.join(".adsertio"),
        project,
        entries,
        files_seen,
        errors,
    );
}

pub(crate) fn scan_atlas(
    project_dir: &Path,
    project: &str,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    let candidates = [
        project_dir.join(".atlas").join("graph.json"),
        project_dir.join("graphify-out").join("graph.json"),
    ];
    let mut seen_node_refs = BTreeSet::new();

    for graph_path in candidates {
        if !graph_path.is_file() {
            continue;
        }
        *files_seen += 1;
        let Ok((text, mtime_ns, size)) = read_text_bounded(&graph_path) else {
            *errors += 1;
            continue;
        };
        let Ok(parsed) = JsonValue::parse(&text) else {
            *errors += 1;
            continue;
        };
        let Some(nodes) = parsed.get("nodes").and_then(|v| v.as_array()) else {
            continue;
        };
        for node in nodes {
            let node_id = node
                .get("id")
                .and_then(|v| v.as_str())
                .or_else(|| node.get("qualified_name").and_then(|v| v.as_str()))
                .or_else(|| node.get("label").and_then(|v| v.as_str()));
            let Some(nid) = node_id.map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let canonical_ref = format!("atlas:{project}::{nid}");
            if !seen_node_refs.insert(canonical_ref.clone()) {
                continue;
            }
            let label = node
                .get("label")
                .or_else(|| node.get("name"))
                .or_else(|| node.get("title"))
                .and_then(|v| v.as_str())
                .unwrap_or(nid)
                .to_string();
            let kind = node
                .get("kind")
                .or_else(|| node.get("node_type"))
                .or_else(|| node.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or("node");
            let file = node
                .get("source_file")
                .or_else(|| node.get("file"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let summary = node
                .get("summary")
                .or_else(|| node.get("description"))
                .and_then(|v| v.as_str())
                .unwrap_or("");

            let raw_content =
                format!("{label} ({kind})\nref: {canonical_ref}\nfile: {file}\n{summary}");
            let sha256 = sha256_hex(raw_content.as_bytes());

            let mut tags = vec!["atlas".to_string(), project.to_string(), kind.to_string()];
            if let Some(arr) = node.get("tags").and_then(|v| v.as_array()) {
                for tv in arr {
                    if let Some(s) = tv.as_str() {
                        if !tags.iter().any(|existing| existing == s) {
                            tags.push(s.to_string());
                        }
                    }
                }
            }

            entries.push(DiscoveredEntry {
                source_store: "atlas".to_string(),
                project: project.to_string(),
                canonical_ref,
                authoritative_tool: "atlas_explain_concept".to_string(),
                title: label,
                raw_content,
                tags,
                mtime_ns,
                size,
                sha256,
            });
        }
    }
}

/// Incrementally synchronize federated read-only Mem-Harness references into
/// `store.snapshot.federated_refs`.
///
/// Guarantees:
/// - Strictly read-only on all foreign stores (zero writes outside `MnemaStore`).
/// - Skips unchanged entries by SHA-256 content hash.
/// - Redacts secrets via `velum::privacy::redact(..., PrivacyMode::Redact)` BEFORE indexing.
/// - Embeds new/modified entries and evicts deleted entries.
pub fn sync_tandem(
    store: &mut MnemaStore,
    embedder: &dyn Embedder,
    scan_roots: &[PathBuf],
) -> Result<TandemSyncReport, String> {
    if store.readonly {
        return Err("cannot run tandem sync on a read-only store".to_string());
    }

    let project_roots = expand_project_roots(scan_roots);
    let mut report = TandemSyncReport {
        roots_scanned: project_roots.len(),
        ..Default::default()
    };

    let mut discovered: Vec<DiscoveredEntry> = Vec::new();
    for proj_dir in &project_roots {
        let proj = project_slug(proj_dir);
        scan_relatum(
            proj_dir,
            &proj,
            &mut discovered,
            &mut report.files_seen,
            &mut report.skipped_errors,
        );
        scan_libellus(
            proj_dir,
            &proj,
            &mut discovered,
            &mut report.files_seen,
            &mut report.skipped_errors,
        );
        scan_wikifier(
            proj_dir,
            &proj,
            &mut discovered,
            &mut report.files_seen,
            &mut report.skipped_errors,
        );
        scan_trammel(
            proj_dir,
            &proj,
            &mut discovered,
            &mut report.files_seen,
            &mut report.skipped_errors,
        );
        scan_adsertio(
            proj_dir,
            &proj,
            &mut discovered,
            &mut report.files_seen,
            &mut report.skipped_errors,
        );
        scan_atlas(
            proj_dir,
            &proj,
            &mut discovered,
            &mut report.files_seen,
            &mut report.skipped_errors,
        );
    }

    let mut seen_refs: BTreeSet<String> = BTreeSet::new();
    let mut upserts: Vec<(String, FederatedRef, bool)> = Vec::new();

    for item in discovered {
        if !seen_refs.insert(item.canonical_ref.clone()) {
            continue;
        }
        *report
            .by_store
            .entry(item.source_store.clone())
            .or_insert(0) += 1;

        if let Some(existing) = store.snapshot.federated_refs.get(&item.canonical_ref) {
            if existing.sha256 == item.sha256 && existing.embedding.is_some() {
                report.unchanged += 1;
                continue;
            }
        }

        let is_update = store
            .snapshot
            .federated_refs
            .contains_key(&item.canonical_ref);

        // Redact secrets BEFORE storing or embedding!
        let redacted_content = match redact(&item.raw_content, PrivacyMode::Redact) {
            Ok(r) => r.text,
            Err(_) => {
                report.skipped_errors += 1;
                continue;
            }
        };
        let redacted_title = match redact(&item.title, PrivacyMode::Redact) {
            Ok(r) => r.text,
            Err(_) => item.title.clone(),
        };

        let embed_input = format!("{redacted_title}\n{redacted_content}");
        let embedding = embedder.embed(&embed_input)?;

        let fref = FederatedRef {
            id: item.canonical_ref.clone(),
            source_store: item.source_store,
            project: item.project,
            canonical_ref: item.canonical_ref.clone(),
            authoritative_tool: item.authoritative_tool,
            title: redacted_title,
            content: redacted_content,
            tags: item.tags,
            mtime_ns: item.mtime_ns,
            size: item.size,
            sha256: item.sha256,
            embedding: Some(embedding),
        };
        upserts.push((item.canonical_ref, fref, is_update));
    }

    let stale_keys: Vec<String> = store
        .snapshot
        .federated_refs
        .keys()
        .filter(|k| !seen_refs.contains(*k))
        .cloned()
        .collect();

    if upserts.is_empty() && stale_keys.is_empty() {
        return Ok(report);
    }

    let backup = store.snapshot.clone();
    for (key, fref, is_update) in upserts {
        store.snapshot.federated_refs.insert(key, fref);
        if is_update {
            report.updated += 1;
        } else {
            report.added += 1;
        }
    }
    for stale in stale_keys {
        if store.snapshot.federated_refs.remove(&stale).is_some() {
            report.evicted += 1;
        }
    }

    push_timeline_event(
        &mut store.snapshot,
        "tandem_sync",
        "federated_refs",
        "mnema-tandem",
        format!(
            "added={} updated={} unchanged={} evicted={}",
            report.added, report.updated, report.unchanged, report.evicted
        ),
    );

    let payload = report.to_json();
    if let Err(err) = store.commit_frame("sync_tandem", &payload) {
        store.snapshot = backup;
        return Err(err);
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::velum::crypto::uuid_v7;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingEmbedder {
        calls: AtomicUsize,
    }
    impl CountingEmbedder {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
            }
        }
        fn call_count(&self) -> usize {
            self.calls.load(Ordering::Relaxed)
        }
    }
    impl Embedder for CountingEmbedder {
        fn identity(&self) -> &str {
            "counting-8"
        }
        fn dims(&self) -> usize {
            8
        }
        fn embed(&self, _text: &str) -> Result<Vec<f32>, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(vec![0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
        }
    }

    fn dir_listing_snapshot(root: &Path) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        let mut errs = 0usize;
        collect_files_recursive(root, &[], 0, &mut out, &mut errs);
        out.into_iter()
            .map(|p| {
                let sz = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                (rel_posix_path(root, &p), sz)
            })
            .collect()
    }

    #[test]
    fn readonly_sync_across_all_six_stores_incremental_diff_redaction_and_eviction() {
        let base = std::env::temp_dir().join(format!("mnema_tandem_test_{}", uuid_v7()));
        let home = base.join("mnema_home");
        let proj = base.join("demo-repo");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(proj.join(".swarmnotes")).unwrap();
        fs::create_dir_all(proj.join(".libellus")).unwrap();
        fs::create_dir_all(proj.join(".wikifier").join("journal")).unwrap();
        fs::create_dir_all(proj.join(".trammel")).unwrap();
        fs::create_dir_all(proj.join(".adsertio")).unwrap();
        fs::create_dir_all(proj.join(".atlas")).unwrap();

        // Populate all 6 foreign stores (including a secret inside relatum to verify redaction!).
        fs::write(
            proj.join(".swarmnotes").join("note-1.md"),
            [
                "---\nid: n1\ntitle: Auth Note\n---\nToken gh",
                "p_1234567890abcdef1234567890abcdef1234 leaked",
            ]
            .concat(),
        )
        .unwrap();
        fs::write(
            proj.join(".libellus").join("guide.md"),
            "# Libellus Guide\nKnowledge base entry",
        )
        .unwrap();
        fs::write(
            proj.join(".wikifier").join("journal").join("day1.md"),
            "# Journal Day 1\nWhy src/store.rs exists",
        )
        .unwrap();
        fs::write(
            proj.join(".trammel").join("plan-a.json"),
            r#"{"title":"Rollout Plan A","steps":["build","verify"]}"#,
        )
        .unwrap();
        fs::write(
            proj.join(".adsertio").join("claim-1.json"),
            r#"{"claim":"Zero external crates enforced"}"#,
        )
        .unwrap();
        fs::write(
            proj.join(".atlas").join("graph.json"),
            r#"{"nodes":[{"id":"src/store.rs::MnemaStore","label":"MnemaStore","kind":"struct","source_file":"src/store.rs","summary":"ACID WAL store"}]}"#,
        )
        .unwrap();

        let foreign_before = dir_listing_snapshot(&proj);

        let mut store = MnemaStore::open(&home).expect("open store");
        let emb = CountingEmbedder::new();

        // First sync: indexes all 6 entries.
        let r1 = sync_tandem(&mut store, &emb, std::slice::from_ref(&proj)).expect("sync 1");
        assert_eq!(r1.added, 6);
        assert_eq!(r1.updated, 0);
        assert_eq!(r1.unchanged, 0);
        assert_eq!(r1.evicted, 0);
        assert_eq!(emb.call_count(), 6);

        // Verify canonical refs, authoritative tools, and secret redaction!
        let rel = &store.snapshot.federated_refs["relatum:demo-repo:n1"];
        assert_eq!(rel.authoritative_tool, "relatum_get");
        assert!(!rel.content.contains("ghp_1234567890"));
        assert!(rel.content.contains("[REDACTED:github_token]"));

        assert_eq!(
            store.snapshot.federated_refs["libellus:demo-repo:guide.md"].authoritative_tool,
            "libellus_get"
        );
        assert_eq!(
            store.snapshot.federated_refs["wikifier:demo-repo:journal/day1.md"].authoritative_tool,
            "wikifier_why_file"
        );
        assert_eq!(
            store.snapshot.federated_refs["trammel:demo-repo:plan-a"].authoritative_tool,
            "trammel_get_plan"
        );
        assert_eq!(
            store.snapshot.federated_refs["adsertio:demo-repo:claim-1"].authoritative_tool,
            "adsertio_view"
        );
        assert_eq!(
            store.snapshot.federated_refs["atlas:demo-repo::src/store.rs::MnemaStore"]
                .authoritative_tool,
            "atlas_explain_concept"
        );

        // Foreign repo MUST be 100% untouched (zero foreign writes)!
        assert_eq!(dir_listing_snapshot(&proj), foreign_before);

        // Second sync with zero changes -> 6 unchanged, ZERO re-embedding!
        let r2 = sync_tandem(&mut store, &emb, std::slice::from_ref(&proj)).expect("sync 2");
        assert_eq!(r2.unchanged, 6);
        assert_eq!(r2.added, 0);
        assert_eq!(r2.updated, 0);
        assert_eq!(emb.call_count(), 6);

        // Modify 1 file and delete 1 file -> 1 updated, 1 evicted, 4 unchanged!
        fs::write(
            proj.join(".libellus").join("guide.md"),
            "# Libellus Guide v2\nUpdated entry",
        )
        .unwrap();
        fs::remove_file(proj.join(".adsertio").join("claim-1.json")).unwrap();

        let r3 = sync_tandem(&mut store, &emb, std::slice::from_ref(&proj)).expect("sync 3");
        assert_eq!(r3.updated, 1);
        assert_eq!(r3.evicted, 1);
        assert_eq!(r3.unchanged, 4);
        assert_eq!(emb.call_count(), 7);
        assert!(!store
            .snapshot
            .federated_refs
            .contains_key("adsertio:demo-repo:claim-1"));

        let _ = fs::remove_dir_all(&base);
    }
}
