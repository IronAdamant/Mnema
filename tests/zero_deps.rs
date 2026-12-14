use std::fs;
use std::path::Path;

use mnema::velum::toml::{parse as parse_toml, TomlValue};

#[test]
fn cargo_toml_has_zero_dependencies() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo_toml_raw =
        fs::read_to_string(manifest_dir.join("Cargo.toml")).expect("read Cargo.toml");

    for (idx, line) in cargo_toml_raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            continue;
        }
        assert!(
            !trimmed.starts_with("[target.") && !trimmed.starts_with("[target]"),
            "Cargo.toml line {} must not declare target-specific sections: {}",
            idx + 1,
            trimmed
        );
    }

    let parsed = parse_toml(&cargo_toml_raw).expect("parse Cargo.toml with velum::toml");

    for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(val) = parsed.get(section) {
            let tbl = val
                .as_table()
                .unwrap_or_else(|| panic!("[{section}] must be a table"));
            assert!(
                tbl.is_empty(),
                "[{section}] must be completely empty, found: {tbl:?}"
            );
        }
    }

    assert!(
        parsed.get("target").is_none(),
        "Cargo.toml must not have any [target.*] entries"
    );

    if let Some(TomlValue::Table(ws)) = parsed.get("workspace") {
        for (k, v) in ws {
            if k == "dependencies" {
                let tbl = v.as_table().expect("workspace.dependencies table");
                assert!(tbl.is_empty(), "workspace.dependencies must be empty");
            }
        }
    }
}

#[test]
fn cargo_lock_has_exactly_one_package() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lock_path = manifest_dir.join("Cargo.lock");
    let lock_raw = fs::read_to_string(&lock_path)
        .expect("Cargo.lock must exist and contain only the mnema package");

    let raw_pkg_headers = lock_raw
        .lines()
        .filter(|l| l.trim() == "[[package]]")
        .count();
    assert_eq!(
        raw_pkg_headers, 1,
        "Cargo.lock must contain exactly 1 [[package]] entry, found {raw_pkg_headers}"
    );

    let parsed = parse_toml(&lock_raw).expect("parse Cargo.lock with velum::toml");
    let pkgs = parsed
        .get("package")
        .and_then(TomlValue::as_array)
        .expect("Cargo.lock must have [[package]] array");
    assert_eq!(pkgs.len(), 1, "Cargo.lock must have exactly 1 package");
    assert_eq!(
        pkgs[0].get("name").and_then(TomlValue::as_str),
        Some("mnema"),
        "the sole package in Cargo.lock must be mnema"
    );
}

#[test]
fn crate_roots_forbid_unsafe_code() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for root_file in [
        "src/lib.rs",
        "src/main.rs",
        "src/bin/mnema_mcp.rs",
        "src/bin/mnema_serve.rs",
    ] {
        let src = fs::read_to_string(manifest_dir.join(root_file))
            .unwrap_or_else(|e| panic!("read {root_file}: {e}"));
        assert!(
            src.contains("#![forbid(unsafe_code)]"),
            "{root_file} must declare #![forbid(unsafe_code)]"
        );
    }
}
