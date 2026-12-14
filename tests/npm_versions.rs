//! The npm packages carry the crate's version, so a release tag publishes one
//! version everywhere. `npm/pack-check.sh` checks the same with node and also
//! packs; this test runs with `cargo test` alone.
use std::fs;
use std::path::Path;

const PLATFORMS: &[&str] = &[
    "linux-x64",
    "linux-arm64",
    "darwin-x64",
    "darwin-arm64",
    "windows-x64",
];

fn read(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

fn has(text: &str, rel: &str, line: &str) {
    assert!(
        text.lines().any(|l| l.trim().trim_end_matches(',') == line),
        "{rel} has no line {line}"
    );
}

#[test]
fn npm_packages_match_the_crate_version() {
    let ver = env!("CARGO_PKG_VERSION");
    let version = format!("\"version\": \"{ver}\"");
    let rel = "npm/mnema/package.json";
    let main = read(rel);
    has(&main, rel, "\"name\": \"@iron_adamant/mnema\"");
    has(&main, rel, &version);
    has(&main, rel, "\"mnema\": \"bin/mnema.js\"");
    has(&main, rel, "\"mnema-mcp\": \"bin/mnema-mcp.js\"");
    has(&main, rel, "\"mnema-serve\": \"bin/mnema-serve.js\"");
    for p in PLATFORMS {
        has(
            &main,
            rel,
            &format!("\"@iron_adamant/mnema-{p}\": \"{ver}\""),
        );
        let plat_rel = format!("npm/mnema-{p}/package.json");
        let plat = read(&plat_rel);
        has(
            &plat,
            &plat_rel,
            &format!("\"name\": \"@iron_adamant/mnema-{p}\""),
        );
        has(&plat, &plat_rel, &version);
    }
    let srv = read("server.json");
    has(&srv, "server.json", &version);
    has(
        &srv,
        "server.json",
        "\"name\": \"io.github.IronAdamant/mnema\"",
    );
    has(
        &srv,
        "server.json",
        "\"identifier\": \"@iron_adamant/mnema\"",
    );
}
