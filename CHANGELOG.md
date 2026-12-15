# Changelog

## 0.1.1 (2026-12-15)

### Windows Adversarial Hardening Fixes
- **`src/store.rs` (Windows lock exclusivity):** Enforced `share_mode` lock exclusivity for `store.lock` on Windows so concurrent writers cannot race on the lockfile.
- **`src/config.rs` & `src/tandem.rs` (`USERPROFILE` discovery):** Added `USERPROFILE` fallback for home directory and Mem-Harness tandem store discovery on Windows.
- **`src/cli.rs` & `src/server.rs` (read-only Contract 1 `ready --json`):** Fixed read-only `ready --json` reporting and status parity on Windows.

## 0.1.0 (2026-12-14)

Initial clean-room, zero-dependency, pure-`std` Rust release (`rust-version = "1.83"`, `#![forbid(unsafe_code)]`, `Cargo.lock == 1` package, Schema v1, embedded `Velum` core stamp `4cd19e258ff4f44440be2073f1c88e53e89a7644d1610590716f32e80b831aae`).

### Core Engine, Domain & Surfaces
- **Storage & Config:** Fail-closed `mnema.toml` (`Patches 1-6`), 16-key untrusted project-config sanitisation, crash-safe ACID `state.wal` (CRC32C frames + torn trailing frame recovery + auto-compaction) and `b"MNEM"` `state.snap`, `store.lock` stale-PID handoff, strict zero-write `open_readonly`, NDJSON full export/import/backup.
- **Embeddings & Search:** Pure-`std` `QuantizedTransformer` (`.mllm` MiniLM Q8_0 / Gemma Q4_0 with 8-wide unrolled `std::thread::scope` matvec), 4-tier embedder cascade with CRC32C `embed_cache.wal`, `QVecIndex` + deterministic `HnswIndex` with `#mnema-keys` sidecar verification, field-weighted BM25 + CJK bigrams, gated fuzzy rescue (trigrams, Damerau-Levenshtein, Jaro-Winkler, 128-perm MinHash/LSH), Patch-6 post-cache scale-normalised boosts, honest bitemporal Option C `--at`/`--valid-at`, MMR `--diverse`, raw-cosine `--strict`, `--pack`, `--explain`, `--enrich`.
- **Memory, Rooms, Docs, Skills, Capture & Tandem:** Verbatim `WriteSafety::VERBATIM`, permanent NFKC rejected-value tombstones (`409 rejected_value`), P1 atomic links, P2 linted `SKILL.md` lifecycle with single `is_current` invariant, P3 read-only `conflict_candidates`, P4 quarantined capture queue (`capture:inbox`), P5 dynamic `tools/list` strategy schemas and fail-closed `[admin_policy]` MCP gates, LycheeMemory V2 room segmentation, provenance-guarded room consolidation, resumable 7-phase Dream Cycle, and strictly read-only Mem-Harness tandem sync across `relatum`, `libellus`, `wikifier`, `trammel`, `adsertio`, and `atlas`.
- **Binaries:** `mnema` (27 CLI subcommands + identity-verified `MNEMA_SERVER_URL` auto-proxy), `mnema-mcp` (42 non-overlapping tools, 4 resources, `<stored-data>` fencing), `mnema-serve` (loopback HostGuard, dual-level SHA-256 Bearer auth, pre-lock warmup, 2-permit `EmbedGate` returning `429`), and `mnema view` (strictly read-only viewer, `HttpOnly; SameSite=Strict` launch cookie, rotating CSP nonce, zero `innerHTML`).

### Pre-Release Adversarial Hardening Fixes
- **`src/store.rs` (room map key corruption across WAL/snapshot/NDJSON):** Fixed `import_ndjson`, `apply_delta_json`, and `snapshot_from_json` to key `snapshot.rooms` strictly by canonical `room.name` instead of `room.id` UUID, preventing `manage_room` `NotFound`, duplicate room creation, and WAL delete misses after reopen.
- **`src/search.rs` (Patch-6 salience/recency scale-collision at corpus scale `N >= 3`):** Anchored `base_norm` in `Fusion`/`Hybrid` on continuous per-strategy vector/BM25/fuzzy relevance ratios (`base_ratio * rel`) and incorporated `access_count.max(recall_count)` into salience so high-salience spam decoys cannot outrank genuinely relevant rulings in large stores while preserving `0.0/0.0` verbatim ranking.
- **`src/fuzzy.rs` (O(N^2) latency cliff on large real docs):** Replaced linear `Vec::contains` token scanning in `fuzzy_score_document` with O(N) `HashSet<String>` deduplication and O(1) exact-token short-circuiting, eliminating a ~13.5s stall on 482 KiB Wikifier journals.
- **`src/fuzzy.rs` & `src/search.rs` (COBOL/compound identifier transposition rescue & BM25 fuzzy scale mismatch):** Added query-word-normalised joined-identifier matching, tightened the monotonic Jaro-Winkler ceiling (`0.80`, `abs_diff <= 3`) so 1-edit transpositions (`CBACT40C` -> `CBACT04C`) beat 5-edit prefix siblings, and scale-normalised BM25 fuzzy tie-breaking (`bm25_s * (1.0 + 0.75 * fuzzy_s) + fuzzy_rrf`).
- **`src/tandem.rs` (real Wikifier workspace artifact discovery):** Extended strictly read-only, symlink-skipping `scan_wikifier` to index root workspace artifacts (`journal/**/*.md`, `file_health.md`, `library.md`, `pending_updates.md`) whenever `.wikifier/` is present.
- **`src/transformer.rs` (GGML `Q4_0` signed-max block quantisation):** Upgraded `QuantMatrix::from_f32` from `max_abs / 7.0` to exact GGML signed-max scaling (`max_v / -8.0`), achieving `>= 0.99` cosine similarity against unquantised `f32` across symmetric and skewed blocks with bit-identical multi-thread determinism.

### Verification
- `119/119` tests passing (`96` unit + `8` `adversarial_samples` + `11` `integration` + `1` `velum_copy` SHA-256 stamp + `3` `zero_deps`), `0` clippy warnings, `Cargo.lock == 1` package.
