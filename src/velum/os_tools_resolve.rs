//! Trusted OS binary resolution with zero `unsafe` code and strict `.cmd`/`.bat` rejection.
//!
//! Prevents caller-controlled `PATH` hijacking of security-sensitive executables:
//! - `ssh-keygen` resolves strictly from trusted OS system locations
//!   (`<System32>\OpenSSH\ssh-keygen.exe` on Windows, root-owned non-symlink
//!   `/usr/bin/ssh-keygen` or `/bin/ssh-keygen` on Unix), never caller `PATH`.
//! - `git` resolves from standard OS install locations first and refuses `.cmd`/`.bat`/`.com`
//!   shims and binaries inside CWD or temp directories.
//! - Suite sibling binaries resolve strictly from `current_exe().parent()` and `~/.cargo/bin`
//!   (`.exe` only on Windows, refusing symlinks/reparse points and script wrappers).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn is_reparse_point(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        (meta.file_attributes() & 0x0400) != 0
    }
    #[cfg(not(windows))]
    {
        let _ = meta;
        false
    }
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    meta.file_type().is_symlink() || is_reparse_point(meta)
}

fn strip_verbatim(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    let b = raw.as_bytes();
    if b.len() >= 6
        && (&b[..4] == br"\\?\" || &b[..4] == b"//?/")
        && b[4].is_ascii_alphabetic()
        && b[5] == b':'
        && (b.len() == 6 || matches!(b[6], b'\\' | b'/'))
    {
        if b.len() == 6 {
            PathBuf::from(format!("{}\\", &raw[4..6]))
        } else {
            PathBuf::from(&raw[4..])
        }
    } else {
        path.to_path_buf()
    }
}

fn is_within_root(cand: &Path, root: &Path) -> bool {
    let cs = strip_verbatim(cand).to_string_lossy().replace('\\', "/");
    let rs = strip_verbatim(root)
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    if cfg!(windows) {
        let (cl, rl) = (cs.to_ascii_lowercase(), rs.to_ascii_lowercase());
        cl == rl
            || cl
                .strip_prefix(&rl)
                .is_some_and(|rest| rest.starts_with('/'))
    } else {
        cs == rs
            || cs
                .strip_prefix(&rs)
                .is_some_and(|rest| rest.starts_with('/'))
    }
}

fn collect_untrusted_roots(include_user_dirs: bool) -> Vec<PathBuf> {
    let mut raw = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        raw.push(cwd);
    }
    raw.push(env::temp_dir());
    let base_vars: &[&str] = if include_user_dirs {
        &[
            "TEMP",
            "TMP",
            "TMPDIR",
            "USERPROFILE",
            "HOME",
            "LOCALAPPDATA",
            "APPDATA",
        ]
    } else {
        &["TEMP", "TMP", "TMPDIR"]
    };
    for k in base_vars {
        if let Some(v) = env::var_os(k).filter(|s| !s.is_empty()) {
            raw.push(PathBuf::from(v));
        }
    }
    let mut out = Vec::with_capacity(raw.len() * 2);
    for p in raw {
        let s = strip_verbatim(&p);
        if let Ok(c) = fs::canonicalize(&s) {
            out.push(strip_verbatim(&c));
        }
        out.push(s);
    }
    out
}

pub(super) fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn has_exe_ext(path: &Path) -> bool {
    !cfg!(windows)
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
}

fn is_safe_regular_bin(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if is_symlink_or_reparse(&meta) || !meta.file_type().is_file() || !has_exe_ext(path) {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode();
        (mode & 0o111) != 0 && (mode & 0o002) == 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Returns `true` if `name` refers to a `.cmd`, `.bat`, or `.com` script wrapper for
/// `ssh-keygen` or `git` (whether bare or prefixed with a directory path).
pub(super) fn is_protected_tool_wrapper(name: &str) -> bool {
    let leaf = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let lower = leaf.to_ascii_lowercase();
    for ext in [".cmd", ".bat", ".com"] {
        if let Some(stem) = lower.strip_suffix(ext) {
            if stem == "ssh-keygen" || stem == "git" {
                return true;
            }
        }
    }
    false
}

fn is_bare_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('\0')
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains(':')
}

pub(super) fn is_bare_ssh_keygen(name: &str) -> bool {
    if !is_bare_name(name) {
        return false;
    }
    if cfg!(windows) {
        name.eq_ignore_ascii_case("ssh-keygen") || name.eq_ignore_ascii_case("ssh-keygen.exe")
    } else {
        name == "ssh-keygen"
    }
}

pub(super) fn is_bare_git(name: &str) -> bool {
    if !is_bare_name(name) {
        return false;
    }
    if cfg!(windows) {
        name.eq_ignore_ascii_case("git") || name.eq_ignore_ascii_case("git.exe")
    } else {
        name == "git"
    }
}

#[cfg(windows)]
fn is_safe_dir(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| !is_symlink_or_reparse(&m) && m.file_type().is_dir())
}

#[cfg(windows)]
fn is_top_level_drive_dir(path: &Path) -> bool {
    let raw = strip_verbatim(path).to_string_lossy().replace('/', "\\");
    let trimmed = raw.trim_end_matches('\\');
    let b = trimmed.as_bytes();
    b.len() >= 4
        && b[0].is_ascii_alphabetic()
        && b[1] == b':'
        && b[2] == b'\\'
        && !trimmed[3..].contains('\\')
}

#[cfg(windows)]
fn is_verified_windows_root(root: &Path, untrusted: &[PathBuf]) -> bool {
    if !is_top_level_drive_dir(root) || !is_safe_dir(root) {
        return false;
    }
    let canon = fs::canonicalize(root)
        .map(|p| strip_verbatim(&p))
        .unwrap_or_else(|_| strip_verbatim(root));
    if untrusted.iter().any(|u| is_within_root(&canon, u)) {
        return false;
    }
    let sys32 = root.join("System32");
    if !is_safe_dir(&sys32) {
        return false;
    }
    ["ntdll.dll", "kernel32.dll"].iter().all(|dll| {
        fs::symlink_metadata(sys32.join(dll))
            .is_ok_and(|m| !is_symlink_or_reparse(&m) && m.file_type().is_file())
    })
}

#[cfg(windows)]
fn trusted_windows_system32_dirs() -> Vec<PathBuf> {
    let untrusted = collect_untrusted_roots(true);
    let mut roots = vec![PathBuf::from(r"C:\Windows")];
    if let Some(drive) = env::var_os("SystemDrive") {
        let d = drive.to_string_lossy();
        let b = d.as_bytes();
        if b.len() == 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            roots.push(PathBuf::from(format!(r"{}\Windows", d.trim())));
        }
    }
    for var in ["SystemRoot", "WINDIR"] {
        if let Some(val) = env::var_os(var).filter(|s| !s.is_empty()) {
            roots.push(strip_verbatim(Path::new(&val)));
        }
    }
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut dirs = Vec::new();
    for root in roots {
        if seen.iter().any(|s| {
            s.to_string_lossy()
                .eq_ignore_ascii_case(&root.to_string_lossy())
        }) {
            continue;
        }
        seen.push(root.clone());
        if is_verified_windows_root(&root, &untrusted) {
            dirs.push(root.join("System32"));
            let sysnative = root.join("Sysnative");
            if is_safe_dir(&sysnative) {
                dirs.push(sysnative);
            }
        }
    }
    dirs
}

/// Resolves `ssh-keygen` strictly from trusted OS system locations, never caller `PATH`:
/// - Windows: `<TrustedSystem32>\OpenSSH\ssh-keygen.exe` (non-symlink/non-reparse `.exe`).
/// - Unix: root-owned, non-symlink, non-group/world-writable `/usr/bin/ssh-keygen` or
///   `/bin/ssh-keygen`.
pub fn resolve_trusted_ssh_keygen() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        for sys32 in trusted_windows_system32_dirs() {
            let openssh = sys32.join("OpenSSH");
            if !is_safe_dir(&openssh) {
                continue;
            }
            let cand = openssh.join("ssh-keygen.exe");
            if is_safe_regular_bin(&cand) {
                return Some(cand);
            }
        }
        None
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        for raw in ["/usr/bin/ssh-keygen", "/bin/ssh-keygen"] {
            let cand = Path::new(raw);
            let Some(parent) = cand.parent() else {
                continue;
            };
            let Ok(pmeta) = fs::metadata(parent) else {
                continue;
            };
            if !pmeta.is_dir() || pmeta.uid() != 0 || (pmeta.mode() & 0o002) != 0 {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(cand) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                continue;
            }
            let mode = meta.mode();
            if meta.uid() == 0 && (mode & 0o111) != 0 && (mode & 0o022) == 0 {
                return Some(cand.to_path_buf());
            }
        }
        None
    }
    #[cfg(not(any(windows, unix)))]
    {
        None
    }
}

#[cfg(windows)]
pub(super) fn resolve_trusted_taskkill() -> Option<PathBuf> {
    for sys32 in trusted_windows_system32_dirs() {
        let cand = sys32.join("taskkill.exe");
        if is_safe_regular_bin(&cand) {
            return Some(cand);
        }
    }
    None
}

fn is_trusted_git_candidate(cand: &Path, untrusted: &[PathBuf]) -> bool {
    if !cand.is_absolute() || !has_exe_ext(cand) || !is_executable_file(cand) {
        return false;
    }
    #[cfg(windows)]
    if fs::symlink_metadata(cand).is_ok_and(|m| is_symlink_or_reparse(&m)) {
        return false;
    }
    let canon = fs::canonicalize(cand)
        .map(|p| strip_verbatim(&p))
        .unwrap_or_else(|_| strip_verbatim(cand));
    has_exe_ext(&canon) && !untrusted.iter().any(|u| is_within_root(&canon, u))
}

/// Resolves a trusted OS `git` executable (`git.exe` on Windows, `git` on Unix),
/// rejecting `.cmd`/`.bat`/`.com` wrappers and binaries inside CWD or temp directories.
pub fn resolve_trusted_git() -> Option<PathBuf> {
    let untrusted = collect_untrusted_roots(false);
    #[cfg(windows)]
    {
        let bases = [
            Some(PathBuf::from(r"C:\Program Files\Git")),
            Some(PathBuf::from(r"C:\Program Files (x86)\Git")),
            env::var_os("ProgramFiles").map(|v| PathBuf::from(v).join("Git")),
            env::var_os("ProgramFiles(x86)").map(|v| PathBuf::from(v).join("Git")),
            env::var_os("LOCALAPPDATA").map(|v| PathBuf::from(v).join(r"Programs\Git")),
            env::var_os("USERPROFILE").map(|v| PathBuf::from(v).join(r"scoop\apps\git\current")),
            env::var_os("SCOOP").map(|v| PathBuf::from(v).join(r"apps\git\current")),
        ];
        for base in bases.into_iter().flatten() {
            for sub in [r"cmd\git.exe", r"bin\git.exe"] {
                let cand = base.join(sub);
                if is_trusted_git_candidate(&cand, &untrusted) {
                    return Some(cand);
                }
            }
        }
    }
    #[cfg(not(windows))]
    for raw in [
        "/usr/bin/git",
        "/bin/git",
        "/usr/local/bin/git",
        "/opt/homebrew/bin/git",
        "/opt/local/bin/git",
    ] {
        let cand = PathBuf::from(raw);
        if is_trusted_git_candidate(&cand, &untrusted) {
            return Some(cand);
        }
    }
    if let Some(path_var) = env::var_os("PATH") {
        let bin = if cfg!(windows) { "git.exe" } else { "git" };
        for dir in env::split_paths(&path_var).filter(|d| d.is_absolute()) {
            let cand = dir.join(bin);
            if is_trusted_git_candidate(&cand, &untrusted) {
                return Some(cand);
            }
        }
    }
    None
}

/// Resolves a suite sibling binary strictly from `current_exe().parent()` or canonical
/// `~/.cargo/bin` (`.exe` only on Windows, rejecting symlinks/reparse points and script wrappers).
pub fn resolve_trusted_sibling(name: &str) -> Option<PathBuf> {
    if !is_bare_name(name) || matches!(name, "." | "..") {
        return None;
    }
    let lower = name.to_ascii_lowercase();
    for bad in [".cmd", ".bat", ".com", ".ps1", ".vbs", ".js"] {
        if lower.ends_with(bad) {
            return None;
        }
    }
    let file_name = if cfg!(windows) {
        if lower.ends_with(".exe") {
            name.to_string()
        } else {
            format!("{name}.exe")
        }
    } else {
        name.to_string()
    };

    let untrusted = collect_untrusted_roots(false);
    let mut dirs = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(strip_verbatim(parent));
        }
    }
    let home_var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    if let Some(home) = env::var_os(home_var).filter(|s| !s.is_empty()) {
        let cargo_bin = PathBuf::from(home).join(".cargo").join("bin");
        let dir_ok = fs::symlink_metadata(&cargo_bin)
            .is_ok_and(|m| !is_symlink_or_reparse(&m) && m.file_type().is_dir());
        if dir_ok {
            let canon = fs::canonicalize(&cargo_bin)
                .map(|p| strip_verbatim(&p))
                .unwrap_or(cargo_bin);
            if !untrusted.iter().any(|u| is_within_root(&canon, u)) {
                dirs.push(canon);
            }
        }
    }
    for dir in dirs {
        let cand = dir.join(&file_name);
        if is_safe_regular_bin(&cand) {
            return Some(cand);
        }
    }
    None
}

/// Resolves an executable command path safely:
/// - Rejects `.cmd`/`.bat`/`.com` wrappers for `ssh-keygen` and `git`.
/// - Routes `ssh-keygen` strictly to [`resolve_trusted_ssh_keygen`] (never `PATH`).
/// - Routes `git` strictly to [`resolve_trusted_git`] (never `.cmd`/`.bat`, CWD, or temp).
/// - Searches `PATH` for other bare executable names.
pub fn resolve_command(name: &str) -> Option<PathBuf> {
    if name.is_empty() || name.contains('\0') || is_protected_tool_wrapper(name) {
        return None;
    }
    if is_bare_ssh_keygen(name) {
        return resolve_trusted_ssh_keygen();
    }
    if is_bare_git(name) {
        return resolve_trusted_git();
    }
    let candidate = Path::new(name);
    if candidate.components().count() > 1 {
        return is_executable_file(candidate).then(|| candidate.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let full = dir.join(name);
        if is_executable_file(&full) {
            return Some(full);
        }
        #[cfg(windows)]
        {
            for ext in [".exe", ".cmd", ".bat", ".com"] {
                let with_ext = dir.join(format!("{name}{ext}"));
                if is_executable_file(&with_ext) {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}
