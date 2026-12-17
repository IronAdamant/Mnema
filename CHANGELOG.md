# Changelog

## Unreleased

### Security & HTTP Daemon Hardening
- **Mandatory auth on `mnema-serve` (`src/serve_auth.rs`, `src/server.rs`):** Every HTTP route (including `/health` and `/export`) now requires a valid Bearer token. Non-loopback binds are refused without an owner-supplied token (`MNEMA_ADMIN_TOKEN` / `MNEMA_TOKEN` or `[auth].admin_token_sha256`). On Unix loopback first start, a 32-byte token is generated from `/dev/urandom` and persisted at `<MNEMA_HOME>/serve.token` (`0600`); on Windows without an owner-supplied token, startup fails with a one-line instruction.
- **Cross-site request protection (`src/serve_auth.rs`, `src/server.rs`):** `Host`, `Origin`, and `Sec-Fetch-Site` headers are checked on every request (`403` on cross-site or mismatched `Origin`), and write endpoints require `Content-Type: application/json` (`415` otherwise).
- **Removed network/model embedders (`src/embedder.rs`, `src/cli.rs`):** Removed `OpenAiEmbedder` (and its `curl_request` path) and `OllamaEmbedder` so Mnema makes zero outbound network or remote model calls. *(Removed capability: remote OpenAI and HTTP Ollama embedding backends.)*

### History Preservation, Locking & Tombstones
- **Non-destructive `update` (`src/memory.rs`):** Updating memory content now creates a new superseding record linked via `EdgeType::Supersedes` and deprecates the older record instead of overwriting it in place, keeping historical text reachable via `--at`, `mnema_provenance`, and `mnema_timeline`.
- **Dream Phase 6 retention age (`src/dream.rs`, `src/types.rs`, `src/config.rs`):** `dream --apply` never hard-deletes deprecated or expired memories younger than `min_age_days` (default `30`, configurable via `[admin_policy].prune_min_age_days`, `--min-age-days`, or MCP `min_age_days`) and reports exact `pruned_ids`.
- **Past-time query fixes (`src/memory.rs`, `src/search.rs`):** Forgetting an already superseded memory preserves its original `deprecated_at_ms` and `valid_until_ms`. `--valid-at` alone now evaluates validity windows across full history including superseded records.
- **Windows lock retry & holder diagnostics (`src/store.rs`, `src/server.rs`):** `store.lock` creation and atomic renames retry on transient Windows OS errors 5, 32, and 33; when `mnema-serve` holds the store, contending writes fail with a message naming `mnema-serve` and the holding PID.
- **Per-operation MCP locking & `--version`:** Documented untagged `ac1b00c` change acquiring `store.lock` per MCP write operation and adding `--version`.
- **Trailing-punctuation tombstones (`src/memory.rs`, `src/capture.rs`):** Rejected-value tombstones strip trailing sentence punctuation (`.`, `!`, `?`, `;`, `:`) after NFKC normalisation so appending a full stop cannot bypass a tombstone.
- **Tilde expansion & sidecar verification (`src/server.rs`, `src/search.rs`):** `--home ~/.mnema` and `MNEMA_HOME` expand leading `~` instead of creating a literal `~` directory; `vectors.keys` is now written and verified/rebuilt on writable load and commit.

### Reader-First Recall, Tool Groups, Validation & Lean Output
- **Zero-setup live sibling store reader (`src/recall_live.rs`, `src/tandem.rs`, `src/search.rs`):** `mnema_recall` and `mnema recall` read sibling stores (`.swarmnotes`, `.libellus`, `.wikifier`, `.trammel`, `.adsertio`, `.atlas`, plus `SWARMNOTES_DIR`/`LIBELLUS_DIR`/`ADSERTIO_DIR`/`TRAMMEL_DB_PATH`) on demand within a time bound with zero prior sync step and zero foreign writes. Fixed Windows CRLF frontmatter parsing and Relatum `summary:` extraction.
- **Empty-result diagnostics (`why_empty`):** Empty recall and list answers include a single-sentence `why_empty` field reporting which sources were read, record counts, pre-filter match count, which filter removed matches, and a follow-up call.
- **Honest retrieval, relevance floor & exact `--strict` (`src/search.rs`, `src/fuzzy.rs`, `src/mcp.rs`):** Descriptions and docs state "keyword and fuzzy-word recall" for the built-in hashed bag-of-words default rather than "semantic". Added a stopword-aware relevance floor so unrelated queries return empty, and changed `--strict` to require all meaningful query words verbatim (disabling fuzzy rescue).
- **MCP tool groups & folded aliases (`src/mcp_groups.rs`, `src/mcp.rs`):** Organised all tools into 8 primary groups (38 tools: `core`, `edit`, `audit`, `rooms`, `docs`, `skills`, `graph`, `maintenance`) plus `aliases` (off by default: `mnema_search`, `mnema_room_recall`, `mnema_room_search`, `mnema_room_memories`, folded into `mnema_recall` and `mnema_list`). Added `MNEMA_TOOLS` / `MNEMA_DISABLE` filtering; unknown names exit 2 with a single-line error.
- **Strict input validation (`src/mcp_validate.rs`, `src/mcp_format.rs`, `src/mcp.rs`, `src/cli.rs`):** Unknown parameters, missing `query`, invalid `at`/`valid_at` timestamps, and non-boolean values like `tombstone: "yes"` are refused with errors naming the parameter and expected form. Valid ISO-8601 dates/timestamps (`YYYY-MM-DD`, RFC 3339) are parsed cleanly.
- **Lean compact MCP output & agent defaults (`src/mcp_format.rs`, `src/mcp.rs`, `src/memory.rs`):** MCP responses emit compact JSON with per-hit (600 chars) and total-response (12,000 chars) caps, write acks return IDs rather than full unfenced records, and agent writes over MCP default to `author_type: "agent"` and `trust_tier: "observed"`.
- **Hermetic test suite (`tests/adversarial_samples.rs`, `tests/round6_regressions.rs`):** Removed machine-specific host paths from adversarial tests and added Round 6 regression tests.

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
