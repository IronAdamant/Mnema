//! Combined Suite #2 regressions for `Mnema`:
//! - `C2-CB-6`: `-h`/`--help` on `remember` and ALL CLI subcommands must print usage and exit
//!   `0` WITHOUT mutating `MNEMA_HOME`; unknown `--*` flags before `--` must exit `2` without
//!   mutating `MNEMA_HOME`; tokens after explicit `--` are treated as literal positional text.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use mnema::cli::run_cli_captured;
use mnema::store::MnemaStore;
use mnema::velum::json::JsonValue;

fn temp_home(tag: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "mnema-c2-{tag}-{}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn run_bin(home: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mnema"))
        .env("MNEMA_HOME", home)
        .env_remove("MNEMA_SERVER_URL")
        .args(args)
        .output()
        .expect("run mnema binary");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n"),
        String::from_utf8_lossy(&out.stderr).replace("\r\n", "\n"),
    )
}

fn dir_snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    if !dir.exists() {
        return Vec::new();
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir).expect("read home dir") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            entries.push((name, fs::read(&path).expect("read file")));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}

#[test]
fn c2_cb_6_remember_help_and_unknown_flags_never_mutate_store() {
    let home = temp_home("remember-repro");

    // 1. Exact C2-CB-6 repro against the real binary on an initialized store.
    let (init_code, _, init_err) = run_bin(&home, &["init"]);
    assert_eq!(init_code, 0, "init stderr: {init_err}");
    let (r0_code, r0_out, _) = run_bin(&home, &["remember", "seed baseline fact"]);
    assert_eq!(r0_code, 0, "seed remember failed: {r0_out}");

    let before_files = dir_snapshot(&home);
    let before_count = MnemaStore::open_readonly(&home)
        .unwrap()
        .snapshot
        .memories
        .len();
    assert_eq!(before_count, 1);

    // `-h` and `--help` print usage, exit 0, and leave MNEMA_HOME byte-identical.
    for help_args in [
        &["remember", "--help"][..],
        &["remember", "-h"][..],
        &["remember", "--room", "eng", "--help"][..],
        &["help", "remember"][..],
    ] {
        let (code, out, err) = run_bin(&home, help_args);
        assert_eq!(code, 0, "args={help_args:?} err={err}");
        assert!(
            out.contains("Usage: mnema remember"),
            "args={help_args:?} out={out}"
        );
        assert!(err.is_empty(), "args={help_args:?} err={err}");
        assert_eq!(
            dir_snapshot(&home),
            before_files,
            "help mutated store for {help_args:?}"
        );
    }

    // Unknown `--*` flags before `--` exit 2 and leave MNEMA_HOME byte-identical.
    for bad_args in [
        &["remember", "--unknown-flag"][..],
        &["remember", "--bogus", "some text"][..],
        &["remember", "hello", "--not-a-flag"][..],
    ] {
        let (code, out, err) = run_bin(&home, bad_args);
        assert_eq!(code, 2, "args={bad_args:?} out={out} err={err}");
        assert!(
            err.contains("unknown remember flag"),
            "args={bad_args:?} err={err}"
        );
        assert_eq!(
            dir_snapshot(&home),
            before_files,
            "unknown flag mutated store for {bad_args:?}"
        );
    }

    // Explicit `--` allows literal `--help` or `--home` text without being parsed as flags.
    let (code, out, err) = run_bin(
        &home,
        &[
            "remember", "--room", "flags", "--json", "--", "--help", "--home", "literal",
        ],
    );
    assert_eq!(code, 0, "err={err}");
    let rec = JsonValue::parse(out.trim()).expect("json memory record");
    assert_eq!(
        rec.get("content").and_then(JsonValue::as_str),
        Some("--help --home literal")
    );
    assert_eq!(rec.get("room").and_then(JsonValue::as_str), Some("flags"));

    let after_count = MnemaStore::open_readonly(&home)
        .unwrap()
        .snapshot
        .memories
        .len();
    assert_eq!(after_count, 2);

    let _ = fs::remove_dir_all(&home);
}

#[test]
fn c2_cb_6_all_cli_subcommands_handle_help_and_reject_unknown_flags_without_mutation() {
    let uninit_home = temp_home("all-subcmds-uninit");
    assert!(!uninit_home.exists());

    // Every top-level CLI subcommand (including nested room/doc/skill/capture forms).
    let subcommands: &[&[&str]] = &[
        &["init"],
        &["remember"],
        &["recall"],
        &["recall-sync"],
        &["search"],
        &["link"],
        &["related"],
        &["forget"],
        &["supersede"],
        &["contradictions"],
        &["conflicts"],
        &["room"],
        &["room", "create"],
        &["room", "list"],
        &["room", "rename"],
        &["room", "alias"],
        &["room", "unalias"],
        &["room", "describe"],
        &["room", "delete"],
        &["room", "link"],
        &["room", "memories"],
        &["room", "segments"],
        &["room", "summary"],
        &["room", "consolidate"],
        &["room", "tags"],
        &["doc"],
        &["doc", "upsert"],
        &["doc", "get"],
        &["doc", "list"],
        &["doc", "search"],
        &["doc", "similar"],
        &["doc", "duplicates"],
        &["doc", "delete"],
        &["doc", "export-obsidian"],
        &["skill"],
        &["skill", "list"],
        &["skill", "show"],
        &["skill", "search"],
        &["skill", "similar"],
        &["skill", "propose"],
        &["skill", "approve"],
        &["skill", "revert"],
        &["capture"],
        &["capture", "enqueue"],
        &["capture", "process"],
        &["capture", "withdraw"],
        &["dream"],
        &["tandem-sync"],
        &["export"],
        &["import"],
        &["backup"],
        &["doctor"],
        &["ready"],
        &["serve"],
        &["view"],
        &["mcp"],
        &["connect"],
    ];

    for prefix in subcommands {
        // 1. Both `-h` and `--help` return exit 0 with usage and never create MNEMA_HOME.
        for flag in ["-h", "--help"] {
            let mut argv: Vec<String> = vec!["--home".into(), uninit_home.display().to_string()];
            argv.extend(prefix.iter().map(|s| (*s).to_string()));
            argv.push(flag.to_string());
            let (code, out, err) = run_cli_captured(&argv);
            assert_eq!(code, 0, "help failed for {prefix:?} {flag}: err={err}");
            assert!(
                out.contains("Usage: mnema"),
                "missing usage for {prefix:?} {flag}: out={out}"
            );
            assert!(
                !uninit_home.exists(),
                "help created MNEMA_HOME for {prefix:?} {flag}"
            );
        }

        // 2. Unknown `--*` flag returns exit 2 and never creates MNEMA_HOME.
        let mut bad: Vec<String> = vec!["--home".into(), uninit_home.display().to_string()];
        bad.extend(prefix.iter().map(|s| (*s).to_string()));
        bad.push("--c2-unknown-flag".to_string());
        let (code, _out, _err) = run_cli_captured(&bad);
        assert_eq!(code, 2, "unknown flag did not exit 2 for {prefix:?}");
        assert!(
            !uninit_home.exists(),
            "unknown flag created MNEMA_HOME for {prefix:?}"
        );
    }

    // Also verify `room help`, `doc help`, `skill help`, `capture help` exit 0 cleanly.
    for parent in ["room", "doc", "skill", "capture"] {
        let argv = vec![
            "--home".to_string(),
            uninit_home.display().to_string(),
            parent.to_string(),
            "help".to_string(),
        ];
        let (code, out, err) = run_cli_captured(&argv);
        assert_eq!(code, 0, "{parent} help err={err}");
        assert!(out.contains("Usage: mnema"), "{parent} help out={out}");
        assert!(!uninit_home.exists(), "{parent} help created MNEMA_HOME");
    }

    let _ = fs::remove_dir_all(&uninit_home);
}
