//! Safe OS-tool probing, bounded-deadline subprocess execution with cleared
//! environment, and stdin-only `curl -K -` HTTP invocation pinned via SSRF resolution.

use std::env;
use std::error::Error;
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use super::crypto::random_hex;
use super::json::JsonValue;
use super::ssrf::validate_and_resolve;

/// Execution/probe outcome recorded in a tool ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolLedgerState {
    Pass,
    Fail,
    NotInstalled,
    UnsupportedEnv,
    NotRun,
}

impl ToolLedgerState {
    pub fn as_str(&self) -> &'static str {
        match self {
            ToolLedgerState::Pass => "pass",
            ToolLedgerState::Fail => "fail",
            ToolLedgerState::NotInstalled => "not_installed",
            ToolLedgerState::UnsupportedEnv => "unsupported_env",
            ToolLedgerState::NotRun => "not_run",
        }
    }
}

/// Structured ledger record for an external tool check or invocation.
#[derive(Debug, Clone)]
pub struct ToolLedgerEntry {
    pub tool: String,
    pub state: ToolLedgerState,
    pub detail: String,
}

impl ToolLedgerEntry {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("tool", JsonValue::Str(self.tool.clone())),
            ("state", JsonValue::Str(self.state.as_str().to_string())),
            ("detail", JsonValue::Str(self.detail.clone())),
        ])
    }
}

/// Captured bounded output of a subprocess execution.
#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub exit_code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub timed_out: bool,
}

/// Error returned when an OS tool cannot be invoked or violates policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsToolError {
    pub state: ToolLedgerState,
    pub message: String,
}

impl OsToolError {
    pub fn new(state: ToolLedgerState, message: impl Into<String>) -> Self {
        Self {
            state,
            message: message.into(),
        }
    }
}

impl fmt::Display for OsToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.state.as_str(), self.message)
    }
}

impl Error for OsToolError {}

/// Checks whether `name` exists as an executable binary on `PATH` without spawning a process.
pub fn probe_binary(name: &str) -> ToolLedgerState {
    if name.is_empty() || name.contains('\0') {
        return ToolLedgerState::NotInstalled;
    }

    let candidate = Path::new(name);
    if candidate.components().count() > 1 {
        return if is_executable_file(candidate) {
            ToolLedgerState::Pass
        } else {
            ToolLedgerState::NotInstalled
        };
    }

    let path_var = match env::var_os("PATH") {
        Some(v) => v,
        None => return ToolLedgerState::NotInstalled,
    };

    for dir in env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let full = dir.join(name);
        if is_executable_file(&full) {
            return ToolLedgerState::Pass;
        }
        #[cfg(windows)]
        {
            for ext in [".exe", ".cmd", ".bat", ".com"] {
                let with_ext = dir.join(format!("{name}{ext}"));
                if is_executable_file(&with_ext) {
                    return ToolLedgerState::Pass;
                }
            }
        }
    }

    ToolLedgerState::NotInstalled
}

fn is_executable_file(path: &Path) -> bool {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(_) => return false,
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

fn drain_capped<R: Read>(mut reader: R, max_output: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < max_output {
                    let take = (max_output - out.len()).min(n);
                    out.extend_from_slice(&buf[..take]);
                }
                // Continue draining so the child never blocks on a full pipe.
            }
            Err(_) => break,
        }
    }
    out
}

/// Runs `bin` with a cleared environment (`env_clear()` + minimal `PATH` + explicit
/// `env_allowlist`), capped stdout/stderr readers, and a hard wall-clock deadline.
pub fn run_with_deadline(
    bin: &str,
    args: &[&str],
    stdin_data: Option<&[u8]>,
    timeout: Duration,
    max_output: usize,
    env_allowlist: &[(&str, &str)],
) -> Result<ToolOutput, OsToolError> {
    if bin.is_empty() || bin.contains('\0') {
        return Err(OsToolError::new(
            ToolLedgerState::Fail,
            "invalid binary name",
        ));
    }

    let mut cmd = Command::new(bin);
    cmd.args(args);
    cmd.env_clear();

    let has_custom_path = env_allowlist
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("PATH"));
    if !has_custom_path {
        if let Some(p) = env::var_os("PATH") {
            cmd.env("PATH", p);
        } else {
            #[cfg(unix)]
            cmd.env("PATH", "/usr/bin:/bin");
        }
    }
    #[cfg(windows)]
    {
        if let Some(root) = env::var_os("SystemRoot") {
            cmd.env("SystemRoot", root);
        }
    }
    for (k, v) in env_allowlist {
        cmd.env(k, v);
    }

    cmd.stdin(if stdin_data.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        let state = if e.kind() == std::io::ErrorKind::NotFound {
            ToolLedgerState::NotInstalled
        } else {
            ToolLedgerState::Fail
        };
        OsToolError::new(state, format!("failed to spawn '{bin}': {e}"))
    })?;

    let stdin_handle = if let Some(data) = stdin_data {
        let owned = data.to_vec();
        child.stdin.take().map(|mut pipe| {
            thread::spawn(move || {
                let _ = pipe.write_all(&owned);
                let _ = pipe.flush();
            })
        })
    } else {
        None
    };

    let stdout_handle = child
        .stdout
        .take()
        .map(|pipe| thread::spawn(move || drain_capped(pipe, max_output)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|pipe| thread::spawn(move || drain_capped(pipe, max_output)));

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    if let Some(h) = stdin_handle {
        let _ = h.join();
    }
    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    let exit_code = match exit_status {
        Some(s) => s.code().unwrap_or(-1),
        None => -1,
    };

    Ok(ToolOutput {
        exit_code,
        stdout,
        stderr,
        timed_out,
    })
}

fn escape_curl_config_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\0' => {}
            other => out.push(other),
        }
    }
    out
}

/// Builds a safe `curl -K -` stdin configuration block, escaping `"`, `\`, `\n`,
/// and `\r` so secrets and headers NEVER appear on `argv` and cannot inject extra
/// config directives.
pub fn build_curl_stdin_config(
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    resolve_pin: Option<&str>,
    max_time_secs: u64,
) -> String {
    let mut cfg = String::new();
    cfg.push_str("request = \"");
    cfg.push_str(&escape_curl_config_str(method));
    cfg.push_str("\"\n");

    cfg.push_str("url = \"");
    cfg.push_str(&escape_curl_config_str(url));
    cfg.push_str("\"\n");

    cfg.push_str("max-time = \"");
    cfg.push_str(&max_time_secs.to_string());
    cfg.push_str("\"\n");

    if let Some(pin) = resolve_pin {
        cfg.push_str("resolve = \"");
        cfg.push_str(&escape_curl_config_str(pin));
        cfg.push_str("\"\n");
    }

    for (k, v) in headers {
        cfg.push_str("header = \"");
        cfg.push_str(&escape_curl_config_str(k));
        cfg.push_str(": ");
        cfg.push_str(&escape_curl_config_str(v));
        cfg.push_str("\"\n");
    }

    cfg
}

struct TempBodyGuard {
    path: PathBuf,
}

impl TempBodyGuard {
    fn create(bytes: &[u8]) -> Result<Self, OsToolError> {
        let filename = format!("velum-curl-body-{}.bin", random_hex(12));
        let path = env::temp_dir().join(filename);
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path).map_err(|e| {
            OsToolError::new(
                ToolLedgerState::Fail,
                format!("failed to create temp request body file: {e}"),
            )
        })?;
        file.write_all(bytes).map_err(|e| {
            let _ = fs::remove_file(&path);
            OsToolError::new(
                ToolLedgerState::Fail,
                format!("failed to write temp request body: {e}"),
            )
        })?;
        Ok(Self { path })
    }
}

impl Drop for TempBodyGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn is_http_header_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// Executes an HTTP/HTTPS request via `curl -K -` after SSRF validation and DNS IP pinning.
///
/// Security invariants:
/// - URL and ALL resolved IPs are verified via [`super::ssrf::validate_and_resolve`].
/// - Redirects are disabled (`--max-redirs 0`).
/// - Headers (including `Authorization: Bearer ...`) and URLs are passed exclusively
///   over stdin (`-K -`), NEVER on process `argv`.
pub fn curl_request(
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
    allow_loopback: bool,
    timeout: Duration,
    max_output: usize,
) -> Result<ToolOutput, OsToolError> {
    if method.is_empty() || !method.bytes().all(|b| b.is_ascii_uppercase() || b == b'-') {
        return Err(OsToolError::new(
            ToolLedgerState::Fail,
            "invalid HTTP method",
        ));
    }
    for (k, v) in headers {
        if k.is_empty()
            || !k.bytes().all(is_http_header_tchar)
            || v.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f)
        {
            return Err(OsToolError::new(
                ToolLedgerState::Fail,
                "invalid HTTP header name or value",
            ));
        }
    }

    let resolved = validate_and_resolve(url, allow_loopback)
        .map_err(|e| OsToolError::new(ToolLedgerState::Fail, format!("ssrf blocked: {e}")))?;

    let resolve_pin = if resolved.addr.is_ipv6() {
        format!(
            "{}:{}:[{}]",
            resolved.host,
            resolved.port,
            resolved.addr.ip()
        )
    } else {
        resolved.curl_resolve_arg()
    };

    let max_time_secs = timeout.as_secs().max(1);
    let mut config =
        build_curl_stdin_config(method, url, headers, Some(&resolve_pin), max_time_secs);

    let _temp_guard = if let Some(payload) = body {
        // Never inline payloads starting with `@` (curl's `--data-binary @file` local-file
        // read sigil) or containing NUL bytes; route them through a 0o600 temp file instead.
        let utf8_inline = if !payload.contains(&0) && !payload.starts_with(b"@") {
            std::str::from_utf8(payload).ok()
        } else {
            None
        };
        if let Some(text) = utf8_inline {
            config.push_str("data-binary = \"");
            config.push_str(&escape_curl_config_str(text));
            config.push_str("\"\n");
            None
        } else {
            let guard = TempBodyGuard::create(payload)?;
            let p = guard.path.to_string_lossy().into_owned();
            config.push_str("data-binary = \"@");
            config.push_str(&escape_curl_config_str(&p));
            config.push_str("\"\n");
            Some(guard)
        }
    } else {
        None
    };

    run_with_deadline(
        "curl",
        &[
            "--silent",
            "--show-error",
            "--fail-with-body",
            "--max-redirs",
            "0",
            "-K",
            "-",
        ],
        Some(config.as_bytes()),
        timeout,
        max_output,
        &[],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curl_config_escapes_special_chars_single_line() {
        let cfg = build_curl_stdin_config(
            "POST",
            "https://api.example.com/v1",
            &[("Authorization", "Bearer sec\"ret\\tok\r\noutput = /tmp/pwn")],
            Some("api.example.com:443:93.184.216.34"),
            15,
        );
        assert!(cfg.contains("request = \"POST\"\n"));
        assert!(cfg.contains("resolve = \"api.example.com:443:93.184.216.34\"\n"));
        assert!(cfg.contains(
            "header = \"Authorization: Bearer sec\\\"ret\\\\tok\\r\\noutput = /tmp/pwn\"\n"
        ));
        assert!(!cfg.lines().any(|l| l.starts_with("output")));
    }

    #[test]
    fn ledger_entry_serializes() {
        let entry = ToolLedgerEntry {
            tool: "curl".to_string(),
            state: ToolLedgerState::NotInstalled,
            detail: "missing from PATH".to_string(),
        };
        let j = entry.to_json();
        assert_eq!(j.get("tool").and_then(JsonValue::as_str), Some("curl"));
        assert_eq!(
            j.get("state").and_then(JsonValue::as_str),
            Some("not_installed")
        );
    }
}
