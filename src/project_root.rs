//! Per-call `project_root` resolution and `$HOME` / filesystem-root refusal guards.
//!
//! Built directly on the embedded `crate::velum::root` primitive so `mnema`,
//! `mnema-mcp`, and `mnema recall-sync` share identical Windows/POSIX path
//! normalisation, NTFS ADS rejection, worktree `.git` (`gitdir:`) discovery,
//! and fail-closed `$HOME` / filesystem-root guards across CLI and MCP surfaces.

use std::path::{Path, PathBuf};

use crate::velum::json::JsonValue;
use crate::velum::root::{
    discover_git_root, is_filesystem_root, is_home_dir, strip_verbatim_prefix, validate_root_path,
    RootError,
};

/// Resolve and validate an explicit `project_root` / `--workspace` argument.
///
/// First-principles policy:
/// 1. Empty paths, NUL bytes, and Windows NTFS Alternate Data Streams are refused.
/// 2. User home directories (`$HOME`, `USERPROFILE`, `C:\Users\*`, `/Users/*`,
///    `/home/*`, `/root`) and filesystem roots (`/`, `C:\`, UNC share roots) are
///    hard-refused unless `allow_home_root == true`.
/// 3. If the validated path lies inside a git repository or linked worktree,
///    returns the nearest enclosing git root (again checking `$HOME`/root refusal).
/// 4. If the validated path is a non-git directory (such as a standalone folder or
///    test fixture that is neither `$HOME` nor a filesystem root), returns the
///    sanitised path cleanly so standalone non-git projects continue working.
pub fn resolve_project_root(
    candidate: Option<&Path>,
    allow_home_root: bool,
) -> Result<Option<PathBuf>, String> {
    let Some(raw) = candidate else {
        return Ok(None);
    };
    let clean = validate_root_path(raw, allow_home_root).map_err(|e| e.to_string())?;
    match discover_git_root(&clean, allow_home_root) {
        Ok(git_root) => Ok(Some(git_root)),
        Err(RootError::NotGitRepo(_)) => {
            let resolved = match std::fs::canonicalize(&clean) {
                Ok(c) => strip_verbatim_prefix(&c),
                Err(_) if clean.is_absolute() => clean,
                Err(_) => std::env::current_dir()
                    .map(|cwd| strip_verbatim_prefix(&cwd.join(&clean)))
                    .unwrap_or(clean),
            };
            validate_root_path(&resolved, allow_home_root).map_err(|e| e.to_string())?;
            Ok(Some(resolved))
        }
        Err(RootError::InvalidPath(_)) if !clean.exists() => Ok(Some(clean)),
        Err(other) => Err(other.to_string()),
    }
}

/// Resolve an optional CWD fallback safely: never returns `$HOME` or a filesystem root.
///
/// Used when no explicit `project_root` is supplied and the host launched the MCP
/// server with `CWD == $HOME` (AGY multi-workspace bug). Returns `None` rather than
/// crawling the user's home directory.
pub fn safe_cwd_project_root() -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok()?;
    let clean = strip_verbatim_prefix(&cwd);
    if is_home_dir(&clean) || is_filesystem_root(&clean) {
        return None;
    }
    match discover_git_root(&clean, false) {
        Ok(root) => Some(root),
        Err(RootError::NotGitRepo(_)) => Some(clean),
        Err(_) => None,
    }
}

/// Returns `true` if `meta` represents a symlink or Windows reparse point (NTFS junction/mount).
fn is_symlink_or_reparse_meta(meta: &std::fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// Returns `true` if `path` exists as a symlink or Windows reparse point without following it.
pub fn is_symlink_or_reparse(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| is_symlink_or_reparse_meta(&m))
        .unwrap_or(false)
}

fn has_trailing_dot_or_space_segment(raw: &str) -> bool {
    raw.split(['\\', '/']).any(|seg| {
        !seg.is_empty() && seg != "." && seg != ".." && (seg.ends_with('.') || seg.ends_with(' '))
    })
}

fn path_is_within(child: &Path, root: &Path) -> bool {
    let c_norm = crate::velum::root::normalize_separators(child);
    let r_norm = crate::velum::root::normalize_separators(root);
    let r_trim = r_norm.trim_end_matches('/');
    if cfg!(windows) {
        let c_lc = c_norm.to_ascii_lowercase();
        let r_lc = r_trim.to_ascii_lowercase();
        c_lc == r_lc
            || (c_lc.starts_with(&r_lc) && c_lc.as_bytes().get(r_lc.len()).copied() == Some(b'/'))
    } else {
        c_norm == r_trim
            || (c_norm.starts_with(r_trim)
                && c_norm.as_bytes().get(r_trim.len()).copied() == Some(b'/'))
    }
}

/// Check that every component of `path` (from `start_after` if provided, else from prefix/root)
/// is neither a symlink nor a Windows reparse point.
fn check_no_symlink_components(path: &Path, start_after: Option<&Path>) -> Result<(), String> {
    let mut cur = PathBuf::new();
    let skip_prefix = start_after.map(strip_verbatim_prefix);
    for comp in path.components() {
        cur.push(comp.as_os_str());
        if matches!(
            comp,
            std::path::Component::Prefix(_) | std::path::Component::RootDir
        ) {
            continue;
        }
        if let Some(ref base) = skip_prefix {
            if path_is_within(base, &cur) && cur != *base {
                continue;
            }
            if cur == *base {
                continue;
            }
        }
        if is_symlink_or_reparse(&cur) {
            return Err(format!(
                "unsafe path rejected: symlink or reparse point component '{}'",
                cur.display()
            ));
        }
    }
    Ok(())
}

/// Validate a `recall-sync --context` / MCP `mnema_recall_sync(context=...)` file path.
///
/// Rejects Windows device paths (`CONIN$`, `\\?\CON`, etc.), NTFS ADS, trailing dot/space
/// aliasing, symlinks/reparse points, and non-regular files. When `confine_to_workspace` is
/// `true` (MCP), strictly confines the canonical target inside canonical `workspace`.
pub fn validate_context_file_path(
    raw: &Path,
    workspace: Option<&Path>,
    confine_to_workspace: bool,
) -> Result<PathBuf, String> {
    let raw_str = raw.to_string_lossy();
    let clean = validate_root_path(raw, true).map_err(|e| e.to_string())?;
    if cfg!(windows) && has_trailing_dot_or_space_segment(&raw_str) {
        return Err(format!(
            "unsafe path rejected: trailing dot or space in path segment '{}'",
            raw.display()
        ));
    }

    let ws_canon = match workspace {
        Some(ws) => Some(strip_verbatim_prefix(&std::fs::canonicalize(ws).map_err(
            |e| format!("failed to canonicalize workspace '{}': {e}", ws.display()),
        )?)),
        None if confine_to_workspace => {
            return Err(
                "context file requires an explicit, valid workspace or project_root".to_string(),
            );
        }
        None => None,
    };

    let candidate = if clean.is_absolute() {
        clean
    } else if let Some(ws) = workspace {
        ws.join(&clean)
    } else {
        clean
    };

    // Always inspect raw/candidate leaf and intermediate components before opening.
    if is_symlink_or_reparse(&candidate) {
        return Err(format!(
            "unsafe path rejected: context file '{}' is a symlink or reparse point",
            raw.display()
        ));
    }
    if cfg!(windows) || confine_to_workspace {
        check_no_symlink_components(&candidate, workspace)?;
    }

    let meta = std::fs::symlink_metadata(&candidate).map_err(|e| {
        format!(
            "context file '{}' is not accessible: {e}",
            candidate.display()
        )
    })?;
    if is_symlink_or_reparse_meta(&meta) {
        return Err(format!(
            "unsafe path rejected: context file '{}' is a symlink or reparse point",
            raw.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "context path '{}' is not a regular file",
            raw.display()
        ));
    }

    let canon_ctx = strip_verbatim_prefix(&std::fs::canonicalize(&candidate).map_err(|e| {
        format!(
            "failed to canonicalize context file '{}': {e}",
            candidate.display()
        )
    })?);
    if confine_to_workspace {
        if let Some(ref canon_ws) = ws_canon {
            if !path_is_within(&canon_ctx, canon_ws) {
                return Err(format!(
                    "context file '{}' escapes workspace root '{}'",
                    raw.display(),
                    canon_ws.display()
                ));
            }
        }
    }
    Ok(canon_ctx)
}

/// Validate and read a bounded UTF-8 `recall-sync` context file safely.
pub fn read_validated_context_file(
    raw: &Path,
    workspace: Option<&Path>,
    confine_to_workspace: bool,
    max_bytes: u64,
) -> Result<String, String> {
    use std::io::Read;
    let safe_path = validate_context_file_path(raw, workspace, confine_to_workspace)?;
    let f = std::fs::File::open(&safe_path)
        .map_err(|e| format!("failed to open context file '{}': {e}", safe_path.display()))?;
    let mut buf = Vec::new();
    f.take(max_bytes)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read context file '{}': {e}", safe_path.display()))?;
    String::from_utf8(buf).map_err(|e| {
        format!(
            "context file '{}' is not valid UTF-8: {e}",
            safe_path.display()
        )
    })
}

/// Validate a resolved `--home` / `MNEMA_HOME` directory via `velum::root::validate_root_path`.
/// Refuses Windows device paths, NTFS ADS, bare `$HOME`, and filesystem roots (including
/// junctions/symlinks to them), while permitting subdirectories such as `$HOME/.mnema`.
pub fn validate_home_path(path: &Path) -> Result<PathBuf, String> {
    validate_root_path(path, false).map_err(|e| e.to_string())
}

/// Extract and validate optional `project_root` and `allow_home_root` parameters from
/// a JSON-RPC MCP argument object.
pub fn parse_mcp_project_root(args: &JsonValue) -> Result<(Option<PathBuf>, bool), String> {
    let allow_home = match args.get("allow_home_root") {
        None | Some(JsonValue::Null) => false,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => {
            return Err(
                "invalid parameter 'allow_home_root': expected a boolean (true or false)"
                    .to_string(),
            );
        }
    };
    let raw_root = match args.get("project_root") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Str(s)) if !s.trim().is_empty() => Some(PathBuf::from(s.trim())),
        Some(JsonValue::Str(_)) => {
            return Err("invalid parameter 'project_root': must be a non-empty path".to_string());
        }
        Some(_) => {
            return Err("invalid parameter 'project_root': expected a path string".to_string());
        }
    };
    let resolved = resolve_project_root(raw_root.as_deref(), allow_home)?;
    Ok((resolved, allow_home))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::velum::crypto::id_hex;

    #[test]
    fn refuses_home_and_filesystem_roots_by_default() {
        let home_err = resolve_project_root(Some(Path::new(r"C:\Users\alice")), false)
            .expect_err("Windows home dir must be refused");
        assert!(home_err.contains("home directory"), "err={home_err}");

        let posix_home = resolve_project_root(Some(Path::new("/home/bob")), false)
            .expect_err("POSIX home dir must be refused");
        assert!(posix_home.contains("home directory"), "err={posix_home}");

        let root_err = resolve_project_root(Some(Path::new("/")), false)
            .expect_err("filesystem root must be refused");
        assert!(root_err.contains("filesystem root"), "err={root_err}");

        let ads_err = resolve_project_root(Some(Path::new(r"D:\proj\repo:Zone.Identifier")), false)
            .expect_err("NTFS ADS must be refused");
        assert!(ads_err.contains("alternate data stream"), "err={ads_err}");

        // Explicit allow_home_root: true overrides the home guard.
        let allowed = resolve_project_root(Some(Path::new("/home/bob")), true);
        assert!(allowed.is_ok(), "allow_home_root=true should permit home");
    }

    #[test]
    fn discovers_git_root_from_nested_subdir_and_handles_worktree_gitfile() {
        let base = std::env::temp_dir().join(format!("mnema-root-test-{}", id_hex(8)));
        let repo = base.join("repo");
        let sub = repo.join("src").join("nested");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(&sub).unwrap();

        let got = resolve_project_root(Some(&sub), false)
            .unwrap()
            .expect("resolved git root");
        let expected = strip_verbatim_prefix(&std::fs::canonicalize(&repo).unwrap());
        assert_eq!(got, expected);

        // Linked worktree with `gitdir:` file.
        let wt = base.join("wt");
        let wt_sub = wt.join("crates").join("app");
        std::fs::create_dir_all(&wt_sub).unwrap();
        std::fs::write(wt.join(".git"), "gitdir: ../repo/.git/worktrees/wt\n").unwrap();

        let got_wt = resolve_project_root(Some(&wt_sub), false)
            .unwrap()
            .expect("resolved worktree root");
        let expected_wt = strip_verbatim_prefix(&std::fs::canonicalize(&wt).unwrap());
        assert_eq!(got_wt, expected_wt);

        // Non-git temp dir (not home/root) resolves cleanly to itself.
        let plain = base.join("standalone");
        std::fs::create_dir_all(&plain).unwrap();
        let got_plain = resolve_project_root(Some(&plain), false)
            .unwrap()
            .expect("resolved plain dir");
        let expected_plain = strip_verbatim_prefix(&std::fs::canonicalize(&plain).unwrap());
        assert_eq!(got_plain, expected_plain);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn parse_mcp_project_root_validates_types_and_home_refusal() {
        let bad = JsonValue::object(vec![("allow_home_root", JsonValue::Str("yes".into()))]);
        assert!(parse_mcp_project_root(&bad).is_err());

        let home_call = JsonValue::object(vec![(
            "project_root",
            JsonValue::Str(r"C:\Users\miko5".into()),
        )]);
        let err = parse_mcp_project_root(&home_call).unwrap_err();
        assert!(err.contains("home directory"), "err={err}");

        let ok_call = JsonValue::object(vec![
            ("project_root", JsonValue::Str(r"C:\Users\miko5".into())),
            ("allow_home_root", JsonValue::Bool(true)),
        ]);
        assert!(parse_mcp_project_root(&ok_call).is_ok());
    }
}
