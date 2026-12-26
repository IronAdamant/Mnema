//! Safe OS-tool probing and bounded-deadline subprocess execution with a cleared
//! environment and process-tree termination.

use std::env;
use std::error::Error;
use std::fmt;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use super::json::JsonValue;
#[cfg(windows)]
use super::os_tools_resolve::resolve_trusted_taskkill;
use super::os_tools_resolve::{is_bare_git, is_bare_ssh_keygen, is_protected_tool_wrapper};
pub use super::os_tools_resolve::{
    resolve_command, resolve_trusted_git, resolve_trusted_sibling, resolve_trusted_ssh_keygen,
};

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

/// Checks whether `name` resolves to an executable binary without spawning a process.
///
/// Rejects `.cmd`/`.bat`/`.com` wrappers for `ssh-keygen` and `git`, and resolves
/// `ssh-keygen` strictly from trusted OS locations rather than caller `PATH`.
pub fn probe_binary(name: &str) -> ToolLedgerState {
    if resolve_command(name).is_some() {
        ToolLedgerState::Pass
    } else {
        ToolLedgerState::NotInstalled
    }
}

struct StdinWriter {
    done_rx: mpsc::Receiver<()>,
    handle: thread::JoinHandle<()>,
}

impl StdinWriter {
    fn spawn<W: Write + Send + 'static>(mut pipe: W, owned: Vec<u8>) -> Self {
        let (tx, done_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let _ = pipe.write_all(&owned);
            let _ = pipe.flush();
            let _ = tx.send(());
        });
        Self { done_rx, handle }
    }

    fn finish_by(self, deadline: Instant) -> bool {
        let wait = deadline.saturating_duration_since(Instant::now());
        let finished = if wait.is_zero() {
            self.done_rx.try_recv().is_ok()
        } else {
            self.done_rx.recv_timeout(wait).is_ok()
        };
        if finished {
            let _ = self.handle.join();
        }
        finished
    }
}

struct PipeCapture {
    buf: Arc<Mutex<Vec<u8>>>,
    done_rx: mpsc::Receiver<()>,
    handle: thread::JoinHandle<()>,
}

impl PipeCapture {
    fn spawn<R: Read + Send + 'static>(mut reader: R, max_output: usize) -> Self {
        let buf = Arc::new(Mutex::new(Vec::new()));
        let shared = Arc::clone(&buf);
        let (tx, done_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let mut chunk = [0u8; 8192];
            loop {
                match reader.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Ok(mut guard) = shared.lock() {
                            if guard.len() < max_output {
                                let take = (max_output - guard.len()).min(n);
                                guard.extend_from_slice(&chunk[..take]);
                            }
                        }
                        // Continue draining so the child never blocks on a full pipe.
                    }
                    Err(_) => break,
                }
            }
            let _ = tx.send(());
        });
        Self {
            buf,
            done_rx,
            handle,
        }
    }

    /// Waits for EOF up to `until`; returns `(captured_bytes, reached_eof)`.
    /// Never calls an unbounded `join()` past `until`.
    fn finish_by(self, until: Instant) -> (Vec<u8>, bool) {
        let wait = until.saturating_duration_since(Instant::now());
        let finished = if wait.is_zero() {
            self.done_rx.try_recv().is_ok()
        } else {
            self.done_rx.recv_timeout(wait).is_ok()
        };
        if finished {
            let _ = self.handle.join();
        }
        let bytes = self.buf.lock().map(|g| g.clone()).unwrap_or_default();
        (bytes, finished)
    }
}

/// Maximum wait budget for Windows `taskkill /F /T` so multi-level `.cmd -> child -> grandchild`
/// process trees finish terminating cleanly without leaking orphans.
#[cfg(windows)]
const WINDOWS_TASKKILL_WAIT: Duration = Duration::from_millis(3000);

/// Upper bound used when `Instant::checked_add(timeout)` would overflow (e.g. `u64::MAX`).
const MAX_DEADLINE_HORIZON: Duration = Duration::from_secs(365 * 24 * 60 * 60 * 10);

fn deadline_after(now: Instant, timeout: Duration) -> Instant {
    if let Some(d) = now.checked_add(timeout) {
        return d;
    }
    now.checked_add(MAX_DEADLINE_HORIZON)
        .or_else(|| now.checked_add(Duration::from_secs(365 * 24 * 60 * 60)))
        .unwrap_or(now)
}

fn run_kill_helper_bounded(mut cmd: Command, max_wait: Duration) {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Ok(mut helper) = cmd.spawn() {
        let stop_at = deadline_after(Instant::now(), max_wait);
        loop {
            match helper.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if Instant::now() >= stop_at {
                        let _ = helper.kill();
                        let _ = helper.wait();
                        break;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => {
                    let _ = helper.kill();
                    let _ = helper.wait();
                    break;
                }
            }
        }
    }
}

fn kill_process_tree(pid: u32, child: Option<&mut Child>) {
    #[cfg(windows)]
    {
        if let Some(taskkill) = resolve_trusted_taskkill() {
            let mut cmd = Command::new(taskkill);
            cmd.args(["/F", "/T", "/PID", &pid.to_string()]);
            run_kill_helper_bounded(cmd, WINDOWS_TASKKILL_WAIT);
        }
    }
    #[cfg(unix)]
    {
        let pgid_arg = format!("-{pid}");
        let kill_bin = if std::path::Path::new("/bin/kill").is_file() {
            "/bin/kill"
        } else {
            "/usr/bin/kill"
        };
        let mut cmd = Command::new(kill_bin);
        cmd.env_clear().args(["-KILL", &pgid_arg]);
        run_kill_helper_bounded(cmd, Duration::from_millis(300));
    }
    if let Some(c) = child {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Runs `bin` with a cleared environment (`env_clear()` + minimal `PATH` + explicit
/// `env_allowlist`), capped stdout/stderr readers, and a hard wall-clock deadline.
///
/// Every exit path (normal exit, timeout, early-exiting parent whose grandchild keeps
/// stdout/stderr open, or `try_wait` error) bounds pipe draining to `timeout` and never
/// blocks in an unbounded thread join past the deadline.
///
/// On Unix, the child starts in its own process group (`process_group(0)`) and timeout
/// sends `SIGKILL` to `-pgid`. On Windows (pure `std`, `#![forbid(unsafe_code)]`, no
/// Win32 Job Object FFI), timeout runs `taskkill /F /T /PID <pid>` (bounded) followed
/// by `Child::kill()`; in restricted sandboxes where `taskkill` is blocked, the direct
/// child is still terminated and the call returns on time, though detached grandchildren
/// may outlive the timeout.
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
    if is_protected_tool_wrapper(bin) {
        return Err(OsToolError::new(
            ToolLedgerState::Fail,
            format!("refusing script wrapper for trusted tool '{bin}'"),
        ));
    }
    let resolved_bin: PathBuf = if is_bare_ssh_keygen(bin) {
        resolve_trusted_ssh_keygen().ok_or_else(|| {
            OsToolError::new(
                ToolLedgerState::NotInstalled,
                "trusted ssh-keygen executable not found",
            )
        })?
    } else if is_bare_git(bin) {
        resolve_trusted_git().ok_or_else(|| {
            OsToolError::new(
                ToolLedgerState::NotInstalled,
                "trusted git executable not found",
            )
        })?
    } else {
        PathBuf::from(bin)
    };

    let mut cmd = Command::new(&resolved_bin);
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

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Put the child in its own process group so timeout kills every descendant.
        cmd.process_group(0);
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
    let pid = child.id();

    let stdin_writer = if let Some(data) = stdin_data {
        child
            .stdin
            .take()
            .map(|pipe| StdinWriter::spawn(pipe, data.to_vec()))
    } else {
        None
    };

    let stdout_cap = child
        .stdout
        .take()
        .map(|pipe| PipeCapture::spawn(pipe, max_output));
    let stderr_cap = child
        .stderr
        .take()
        .map(|pipe| PipeCapture::spawn(pipe, max_output));

    let deadline = deadline_after(Instant::now(), timeout);
    let mut timed_out = false;
    let exit_status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    kill_process_tree(pid, Some(&mut child));
                    break None;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                timed_out = true;
                kill_process_tree(pid, Some(&mut child));
                break None;
            }
        }
    };

    let (stdout, stderr) = if timed_out {
        drop(stdin_writer);
        let grace_until = deadline_after(Instant::now(), Duration::from_millis(50));
        let out = stdout_cap
            .map(|c| c.finish_by(grace_until).0)
            .unwrap_or_default();
        let err = stderr_cap
            .map(|c| c.finish_by(grace_until).0)
            .unwrap_or_default();
        (out, err)
    } else {
        let stdin_ok = stdin_writer.map(|w| w.finish_by(deadline)).unwrap_or(true);
        let (out, out_eof) = stdout_cap
            .map(|c| c.finish_by(deadline))
            .unwrap_or((Vec::new(), true));
        let (err, err_eof) = stderr_cap
            .map(|c| c.finish_by(deadline))
            .unwrap_or((Vec::new(), true));
        if !stdin_ok || !out_eof || !err_eof {
            // Child exited early while a descendant still held a pipe open past deadline.
            timed_out = true;
            kill_process_tree(pid, None);
        } else {
            // Unconditionally reap any detached descendants remaining in the child's
            // process group on Unix even when stdio closed cleanly on child exit.
            #[cfg(unix)]
            kill_process_tree(pid, None);
        }
        (out, err)
    };

    let exit_code = if timed_out {
        -1
    } else {
        exit_status.and_then(|s| s.code()).unwrap_or(-1)
    };

    Ok(ToolOutput {
        exit_code,
        stdout,
        stderr,
        timed_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_entry_serializes() {
        let entry = ToolLedgerEntry {
            tool: "git".to_string(),
            state: ToolLedgerState::NotInstalled,
            detail: "missing from PATH".to_string(),
        };
        let j = entry.to_json();
        assert_eq!(j.get("tool").and_then(JsonValue::as_str), Some("git"));
        assert_eq!(
            j.get("state").and_then(JsonValue::as_str),
            Some("not_installed")
        );
    }

    #[test]
    fn deadline_after_caps_overflow_and_windows_taskkill_wait_is_generous() {
        let now = Instant::now();
        let capped = deadline_after(now, Duration::from_secs(u64::MAX));
        assert!(capped >= now);
        #[cfg(windows)]
        assert!(WINDOWS_TASKKILL_WAIT >= Duration::from_millis(3000));
    }
}
