//! On-demand, time-bounded, strictly read-only live reader for sibling Mem-Harness stores
//! (`relatum`, `libellus`, `wikifier`, `trammel`, `adsertio`, `atlas`).
//!
//! Enables zero-setup recall ("a reader first"): calling `mnema_recall` immediately finds
//! rules in `.swarmnotes` and notes in `.libellus` without running `tandem-sync` first,
//! while guaranteeing zero writes to any foreign store and zero writes to Mnema's own store.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::embedder::Embedder;
use crate::tandem::{
    has_any_sibling_store, project_slug, scan_adsertio_dir, scan_atlas, scan_libellus_dir,
    scan_relatum_dir, scan_trammel_dir, scan_wikifier, DiscoveredEntry,
};
use crate::types::FederatedRef;
use crate::velum::crypto::sha256_hex;
use crate::velum::privacy::{redact, PrivacyMode};

/// Default time bound for on-demand live sibling store scanning during a recall call.
pub const DEFAULT_LIVE_SCAN_BUDGET: Duration = Duration::from_millis(750);

/// In-memory cache of live-scanned sibling store records, refreshed incrementally on demand.
#[derive(Default)]
pub struct LiveTandemCache {
    by_ref: BTreeMap<String, FederatedRef>,
}

/// Summary of what the live reader scanned during a recall call.
#[derive(Debug, Clone, Default)]
pub struct LiveScanSummary {
    pub refs: BTreeMap<String, FederatedRef>,
    pub budget_exhausted: bool,
    pub available_stores: Vec<String>,
}

impl LiveTandemCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Scan live sibling stores for the active project (plus optional `~/.mem-harness/projects/*`)
    /// within `budget`, redacting secrets and reusing cached embeddings when file hashes match.
    pub fn refresh_for_sources(
        &mut self,
        embedder: &dyn Embedder,
        wanted_stores: &BTreeSet<String>,
        want_all_tools: bool,
        active_dir: Option<&Path>,
        include_global_projects: bool,
        budget: Duration,
    ) -> LiveScanSummary {
        let deadline = Instant::now() + budget;
        let mut entries: Vec<DiscoveredEntry> = Vec::new();
        let mut files_seen = 0usize;
        let mut errors = 0usize;
        let mut seen_dirs: BTreeSet<(String, PathBuf)> = BTreeSet::new();
        let mut budget_exhausted = false;

        let want = |store: &str| want_all_tools || wanted_stores.contains(store);

        let project_root = resolve_active_project_root(active_dir);
        let default_project = project_root
            .as_deref()
            .map(project_slug)
            .unwrap_or_else(|| "default".to_string());

        // 1. Explicit Mem-Harness / tool environment overrides (highest priority).
        let mut env_overridden: BTreeSet<&'static str> = BTreeSet::new();
        let mut env_project_root: Option<PathBuf> = None;
        if let Some(dir) = env_dir("SWARMNOTES_DIR") {
            env_overridden.insert("relatum");
            if env_project_root.is_none()
                && dir.file_name().and_then(|n| n.to_str()) == Some(".swarmnotes")
            {
                env_project_root = dir.parent().map(Path::to_path_buf);
            }
            if want("relatum") {
                let proj = infer_project_from_store_dir(&dir, ".swarmnotes", &default_project);
                if seen_dirs.insert(("relatum".to_string(), dir.clone())) {
                    scan_relatum_dir(&dir, &proj, &mut entries, &mut files_seen, &mut errors);
                }
            }
        }
        if let Some(dir) = env_dir("LIBELLUS_DIR") {
            env_overridden.insert("libellus");
            if env_project_root.is_none()
                && dir.file_name().and_then(|n| n.to_str()) == Some(".libellus")
            {
                env_project_root = dir.parent().map(Path::to_path_buf);
            }
            if want("libellus") {
                let proj = infer_project_from_store_dir(&dir, ".libellus", &default_project);
                if seen_dirs.insert(("libellus".to_string(), dir.clone())) {
                    scan_libellus_dir(&dir, &proj, &mut entries, &mut files_seen, &mut errors);
                }
            }
        }
        if let Some(dir) = env_dir("ADSERTIO_DIR") {
            env_overridden.insert("adsertio");
            if env_project_root.is_none()
                && dir.file_name().and_then(|n| n.to_str()) == Some(".adsertio")
            {
                env_project_root = dir.parent().map(Path::to_path_buf);
            }
            if want("adsertio") {
                let proj = infer_project_from_store_dir(&dir, ".adsertio", &default_project);
                if seen_dirs.insert(("adsertio".to_string(), dir.clone())) {
                    scan_adsertio_dir(&dir, &proj, &mut entries, &mut files_seen, &mut errors);
                }
            }
        }
        if let Some(dir) = env_dir("TRAMMEL_DB_PATH") {
            env_overridden.insert("trammel");
            let scan_dir = if dir.is_file() {
                dir.parent().map(Path::to_path_buf).unwrap_or(dir)
            } else {
                dir
            };
            if env_project_root.is_none()
                && scan_dir.file_name().and_then(|n| n.to_str()) == Some(".trammel")
            {
                env_project_root = scan_dir.parent().map(Path::to_path_buf);
            }
            if want("trammel") {
                let proj = infer_project_from_store_dir(&scan_dir, ".trammel", &default_project);
                if seen_dirs.insert(("trammel".to_string(), scan_dir.clone())) {
                    scan_trammel_dir(&scan_dir, &proj, &mut entries, &mut files_seen, &mut errors);
                }
            }
        }

        // 2. Active project directory (explicit env parent, active_dir, or CWD ancestor).
        let effective_root = if active_dir.is_some() {
            project_root.clone()
        } else {
            env_project_root.or_else(|| project_root.clone())
        };
        if let Some(ref root) = effective_root {
            let root_project = project_slug(root);
            let want_unoverridden = |store: &str| want(store) && !env_overridden.contains(store);
            scan_project_selected(
                root,
                &root_project,
                &want_unoverridden,
                &mut seen_dirs,
                &mut entries,
                &mut files_seen,
                &mut errors,
            );
        }

        // 3. Global `~/.mem-harness/projects/*` if requested and budget permits.
        if include_global_projects && Instant::now() < deadline {
            if let Some(home) = crate::server::user_home_dir() {
                let mh_projects = home.join(".mem-harness").join("projects");
                if let Ok(rd) = std::fs::read_dir(&mh_projects) {
                    let mut dirs: Vec<PathBuf> = rd
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.is_dir())
                        .collect();
                    dirs.sort();
                    for dir in dirs {
                        if Instant::now() >= deadline {
                            budget_exhausted = true;
                            break;
                        }
                        if Some(dir.as_path()) == project_root.as_deref() {
                            continue;
                        }
                        if !has_any_sibling_store(&dir) {
                            continue;
                        }
                        let slug = project_slug(&dir);
                        scan_project_selected(
                            &dir,
                            &slug,
                            &want,
                            &mut seen_dirs,
                            &mut entries,
                            &mut files_seen,
                            &mut errors,
                        );
                    }
                }
            }
        }

        // Deduplicate by canonical_ref (active project / env wins) and update cache.
        let mut active_refs: BTreeMap<String, FederatedRef> = BTreeMap::new();
        for item in entries {
            if active_refs.contains_key(&item.canonical_ref) {
                continue;
            }
            if let Some(cached) = self.by_ref.get(&item.canonical_ref) {
                if cached.sha256 == item.sha256 && cached.size == item.size {
                    active_refs.insert(item.canonical_ref.clone(), cached.clone());
                    continue;
                }
            }
            if Instant::now() >= deadline && !active_refs.is_empty() {
                budget_exhausted = true;
                // Still include text without expensive re-embedding if budget is tight.
            }
            let content = match redact(&item.raw_content, PrivacyMode::Redact) {
                Ok(r) if !r.rejected => r.text,
                _ => continue,
            };
            let title = match redact(&item.title, PrivacyMode::Redact) {
                Ok(r) if !r.rejected => r.text,
                _ => item.canonical_ref.clone(),
            };
            let emb_text = format!("{title}\n{content}");
            let embedding = embedder.embed(&emb_text).ok();
            let id = format!("live:{}", &sha256_hex(item.canonical_ref.as_bytes())[..24]);
            let fref = FederatedRef {
                id,
                source_store: item.source_store,
                project: item.project,
                canonical_ref: item.canonical_ref.clone(),
                authoritative_tool: item.authoritative_tool,
                title,
                content,
                tags: item.tags,
                mtime_ns: item.mtime_ns,
                size: item.size,
                sha256: item.sha256,
                embedding,
            };
            self.by_ref.insert(item.canonical_ref.clone(), fref.clone());
            active_refs.insert(item.canonical_ref, fref);
        }

        let available_stores = detect_available_project_stores(project_root.as_deref());
        let mut by_id: BTreeMap<String, FederatedRef> = BTreeMap::new();
        for fref in active_refs.into_values() {
            by_id.insert(fref.id.clone(), fref);
        }

        LiveScanSummary {
            refs: by_id,
            budget_exhausted,
            available_stores,
        }
    }
}

/// Detect which sibling stores currently exist for the active project (used for `why_empty` hints).
pub fn detect_available_project_stores(active_dir: Option<&Path>) -> Vec<String> {
    let root = resolve_active_project_root(active_dir);
    let mut stores = BTreeSet::new();
    if env_dir("SWARMNOTES_DIR").is_some()
        || root
            .as_ref()
            .is_some_and(|r| r.join(".swarmnotes").is_dir())
    {
        stores.insert("relatum".to_string());
    }
    if env_dir("LIBELLUS_DIR").is_some()
        || root.as_ref().is_some_and(|r| r.join(".libellus").is_dir())
    {
        stores.insert("libellus".to_string());
    }
    if env_dir("ADSERTIO_DIR").is_some()
        || root.as_ref().is_some_and(|r| r.join(".adsertio").is_dir())
    {
        stores.insert("adsertio".to_string());
    }
    if env_dir("TRAMMEL_DB_PATH").is_some()
        || root.as_ref().is_some_and(|r| r.join(".trammel").is_dir())
    {
        stores.insert("trammel".to_string());
    }
    if root.as_ref().is_some_and(|r| r.join(".wikifier").is_dir()) {
        stores.insert("wikifier".to_string());
    }
    if root.as_ref().is_some_and(|r| {
        r.join(".atlas").join("graph.json").is_file()
            || r.join("graphify-out").join("graph.json").is_file()
    }) {
        stores.insert("atlas".to_string());
    }
    stores.into_iter().collect()
}

fn scan_project_selected<F: Fn(&str) -> bool>(
    project_dir: &Path,
    project: &str,
    want: &F,
    seen_dirs: &mut BTreeSet<(String, PathBuf)>,
    entries: &mut Vec<DiscoveredEntry>,
    files_seen: &mut usize,
    errors: &mut usize,
) {
    if want("relatum") {
        let dir = project_dir.join(".swarmnotes");
        if dir.is_dir() && seen_dirs.insert(("relatum".to_string(), dir.clone())) {
            scan_relatum_dir(&dir, project, entries, files_seen, errors);
        }
    }
    if want("libellus") {
        let dir = project_dir.join(".libellus");
        if dir.is_dir() && seen_dirs.insert(("libellus".to_string(), dir.clone())) {
            scan_libellus_dir(&dir, project, entries, files_seen, errors);
        }
    }
    if want("wikifier") {
        let dir = project_dir.join(".wikifier");
        if dir.is_dir() && seen_dirs.insert(("wikifier".to_string(), dir.clone())) {
            scan_wikifier(project_dir, project, entries, files_seen, errors);
        }
    }
    if want("trammel") {
        let dir = project_dir.join(".trammel");
        if dir.is_dir() && seen_dirs.insert(("trammel".to_string(), dir.clone())) {
            scan_trammel_dir(&dir, project, entries, files_seen, errors);
        }
    }
    if want("adsertio") {
        let dir = project_dir.join(".adsertio");
        if dir.is_dir() && seen_dirs.insert(("adsertio".to_string(), dir.clone())) {
            scan_adsertio_dir(&dir, project, entries, files_seen, errors);
        }
    }
    if want("atlas") {
        let key = project_dir.join(".atlas");
        if seen_dirs.insert(("atlas".to_string(), key)) {
            scan_atlas(project_dir, project, entries, files_seen, errors);
        }
    }
}

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.exists())
}

fn infer_project_from_store_dir(dir: &Path, expected_name: &str, fallback: &str) -> String {
    if dir.file_name().and_then(|n| n.to_str()) == Some(expected_name) {
        if let Some(parent) = dir.parent() {
            return project_slug(parent);
        }
    }
    fallback.to_string()
}

fn resolve_active_project_root(explicit: Option<&Path>) -> Option<PathBuf> {
    let start = match explicit {
        Some(p) => p.to_path_buf(),
        None => {
            let cwd = std::env::current_dir().ok()?;
            if crate::velum::root::is_home_dir(&cwd) || crate::velum::root::is_filesystem_root(&cwd)
            {
                return None;
            }
            cwd
        }
    };
    if !start.is_dir() {
        return None;
    }
    let mut cur: Option<&Path> = Some(start.as_path());
    for _ in 0..5 {
        let Some(dir) = cur else {
            break;
        };
        if explicit.is_none()
            && (crate::velum::root::is_home_dir(dir) || crate::velum::root::is_filesystem_root(dir))
        {
            break;
        }
        if has_any_sibling_store(dir) {
            return Some(dir.to_path_buf());
        }
        if crate::velum::root::has_git_marker(dir) {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    Some(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::LexicalHashEmbedder;
    use crate::velum::crypto::id_hex;

    #[test]
    fn live_reader_finds_relatum_rule_and_libellus_note_without_sync() {
        let dir = std::env::temp_dir().join(format!("mnema-live-reader-{}", id_hex(6)));
        let swarmnotes = dir.join(".swarmnotes").join("rules");
        let libellus = dir.join(".libellus").join("notes");
        std::fs::create_dir_all(&swarmnotes).unwrap();
        std::fs::create_dir_all(&libellus).unwrap();

        std::fs::write(
            swarmnotes.join("rule-trace.md"),
            "---\r\nid: rule-trace-01\r\nkind: rule\r\nsummary: All reference models are traced before release\r\n---\r\nBody details.\r\n",
        )
        .unwrap();
        std::fs::write(
            libellus.join("note-01.md"),
            "# Tracing Note\nVerified reference models are traced across suites.\n",
        )
        .unwrap();

        let emb = LexicalHashEmbedder::new();
        let mut cache = LiveTandemCache::new();
        let summary = cache.refresh_for_sources(
            &emb,
            &BTreeSet::new(),
            true,
            Some(&dir),
            false,
            DEFAULT_LIVE_SCAN_BUDGET,
        );
        assert_eq!(summary.refs.len(), 2);
        assert!(summary.refs.values().any(
            |r| r.source_store == "relatum" && r.title.contains("reference models are traced")
        ));
        assert!(summary
            .refs
            .values()
            .any(|r| r.source_store == "libellus"
                && r.content.contains("reference models are traced")));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
