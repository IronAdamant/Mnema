# Mnema - Agent Guide

Single-file reference for AI coding agents working in or integrating with `Mnema` (`v0.1.1`, Schema v1).

## Purpose & Suite Role

Mnema is **Mem-Harness Backend #12**: the cross-project, bitemporal, zero-dependency memory engine with keyword and fuzzy-word recall (built-in hashed bag-of-words default), quantised/HNSW vector search, gated fuzzy rescue, hierarchical documents, personal skill lifecycle, and live read-only Mem-Harness tandem recall (zero sync step required).

- **Single-owner boundary:** Mnema owns `~/.mnema` (`MNEMA_HOME`), bitemporal memory records, rooms, permanent NFKC rejected-value tombstones, `memory_edges` / `memory_doc_edges` / `memory_graph_edges` (`atlas:<repo>::<node_id>`), hierarchical docs, isolated personal `SKILL.md` versions, quarantined capture queue, 7-phase Dream Cycle, and read-only federated indexing (`federated_refs`).
- **What Mnema MUST NOT duplicate or mutate:**
  - Never writes a single byte into foreign stores (`.swarmnotes` / `relatum`, `.libellus` / `libellus`, `.wikifier` / `wikifier`, `.trammel` / `trammel`, `.adsertio` / `adsertio`, `.atlas` / `atlas`).
  - Never duplicates single-repo AST/callers/callees (`stele`, `wikifier`, `chisel`), task/ticket/plan state (`libellus`, `trammel`, `hub`), verification/adjudication (`probatio`, `adsertio`), content stamps/signatures (`sigillum`), prompt-guard/monitoring (`vigil`), or repository knowledge graphs (`atlas`).
- **Authority documents:** [SPEC.md](SPEC.md) is the normative specification for storage formats, config fail-closed rules, retrieval math, and security invariants.

## Architecture & Module Map

### Binaries & Library Root (`src/`)
- `src/lib.rs` - Library root (`#![forbid(unsafe_code)]`), exposes all 32 crate modules.
- `src/main.rs` - `mnema` CLI binary entrypoint (`#![forbid(unsafe_code)]`).
- `src/bin/mnema_mcp.rs` - `mnema-mcp` stdio JSON-RPC 2.0 MCP server binary (`#![forbid(unsafe_code)]`).
- `src/bin/mnema_serve.rs` - `mnema-serve` warm HTTP daemon binary (`#![forbid(unsafe_code)]`).

### Embedded Velum Core (`src/velum/`, 38 `.rs` files - DO NOT EDIT!)
- `src/velum/*.rs` (38 modules: `mod`, `compact`, `crypto`, `deflate*`, `fence`, `git_config`, `git_union`, `health`, `http*`, `json*`, `mcp*`, `os_tools*`, `privacy*`, `root`, `ssrf`, `stamp`, `toml*`, `unicode*`) - Verbatim copy of `Velum v0.3.6` (`src/velum_core/`) pinned to stamp `b69971e0c5502ac9048d9025aab92a94e30da5690e5231939d9045734ce78e6d` (`VELUM_EXPECTED_STAMP` in `src/types.rs`, verified by `tests/velum_copy.rs` and `velum embed-check src/velum`).

### Engine & Retrieval (`src/`)
- `src/types.rs` - Schema v1 domain types (`SCHEMA_VERSION = 1`, `VELUM_EXPECTED_STAMP`, `MemoryType` with per-type recency half-life `tau`, `TrustTier`, `AuthorType`, `SourceType`, `EdgeType`, `RecallStrategy`, `WriteSafety`, `RecallBoostConfig`, `WritePolicyConfig`, `AdminPolicyConfig`, `StoreSnapshot`).
- `src/config.rs` - Fail-closed `MnemaConfig::load_strict` / `load_or_init_home` (`0o600` verbatim `mnema.toml`) + project config sanitisation via `velum::toml::strip_untrusted_project_keys`.
- `src/store.rs` - Crash-safe ACID `MnemaStore`: CRC32C `state.wal` (auto-compact at 256 frames / 4 MiB, torn trailing frame recovery), atomic `b"MNEM"` + CRC32C `state.snap`, `store.lock` (`create_new` + stale PID rename handoff), strict zero-write `open_readonly`, NDJSON export/import, `record_backup`, `backup_age_days`, `verify_wal_recovery`. (Room map always keyed by canonical `room.name`.)
- `src/vec_index.rs` - `QVecIndex` (L2-normalised `i8`, 8-wide unrolled dot, tombstone auto-compaction at `total >= 128 && dead * 4 > total`), deterministic `HnswIndex` (`M=16`, `M0=32`, `ef_construction=200`, SplitMix64 levels, exact `f32` rerank), `VectorEngine`, `#mnema-keys\t<sha256>\t<rows>` sidecar persistence & integrity check.
- `src/transformer.rs` - Pure-`std` `QuantizedTransformer` (`MiniLm` Q8_0 / `Gemma` Q4_0 with GGML signed-max scaling), WordPiece + SentencePiece Unigram/BPE tokeniser, 8-wide unrolled `std::thread::scope` matvec/matmul (bit-identical multi-thread determinism), LayerNorm, RMSNorm, RoPE, GELU, GeGLU, MHA/GQA, mean-pool L2, `.mllm` container (`b"MLLM"` + SHA-256 footer).
- `src/embedder.rs` & `src/embedder_http.rs` - 3-tier offline cascade (`LexicalHashEmbedder` 256d default, local `.mvec` `Model2VecEmbedder`, local `.mllm` `TransformerEmbedder`) plus strictly opt-in global-only pure-`std` `HttpEmbedder` (`/v1/embeddings` via `velum::ssrf` DNS-pinning; offline/disabled by default), `DimensionCheckEmbedder`, CRC32C `CachedEmbedder` (`embed_cache.wal`), `FallbackEmbedder` (never caches fallback vectors under primary key), `build_embedder` / `build_embedder_readonly`.
- `src/synonyms.rs` & `src/synonyms_data.rs` - Pure-`std` conceptual synonym/alias & live tag/room co-occurrence query expander (`SynonymConfig`, `SynonymExpander`, built-in domain groups + `[synonyms]` / `synonyms.toml`).
- `src/fuzzy.rs` - `split_identifier`, `is_query_stopword`, `TrigramIndex` (10% selectivity guard at corpus `>= 30`), `damerau_levenshtein`, monotonic `jaro_winkler`, 128-perm Mersenne-prime (`2^61 - 1`) `MinHashLsh`, O(N) `HashSet`-backed `fuzzy_score_document`.
- `src/search.rs` - Field-weighted `Bm25Index` (title/room 2.0, tags 1.5, content 1.0, CJK bigrams, phrase bonus), `SearchEngine` + 256-entry pre-boost LRU `RecallCache`, multi-source live recall (`recall_with_live`), stopword-aware relevance floor, single-sentence `why_empty`, bitemporal `--at` / `--valid-at`, `Hybrid` (default for Tier 0: BM25 + char trigrams + vector RRF + conceptual synonyms) / `Vector` / `Bm25` / `Fusion`, gated fuzzy rescue, scale-normalised salience/recency boosts, log graph rerank, min-max MMR `--diverse`, exact-word `--strict`, `--pack` budget, `--explain`/`--enrich`, and `vectors.keys` sidecar verification.
- `src/recall_live.rs` - On-demand, time-bounded, strictly read-only live reader for sibling Mem-Harness stores (`.swarmnotes`, `.libellus`, `.wikifier`, `.trammel`, `.adsertio`, `.atlas`, plus `SWARMNOTES_DIR`/`LIBELLUS_DIR`/`ADSERTIO_DIR`/`TRAMMEL_DB_PATH`), refusing `$HOME`/filesystem-root CWD crawls.
- `src/recall_sync.rs` & `src/recall_sync_query.rs` - Presence-gated 3-query deduplicated recall sync (`mnema recall-sync` / `mnema_recall_sync`): intent + git-diff file stems/backtick identifiers + keywords, ULID deduplication with `matched_by[]`, `>= 2` distinct non-ID term floor, strict superseded/forgotten/tombstoned exclusion, workspace/room scoping, zero DB auto-creation on read probes.
- `src/project_root.rs` - Per-call `project_root` resolution & `$HOME` / filesystem-root / NTFS ADS refusal built on `velum::root`.

### Domain & Operations (`src/`)
- `src/memory.rs` - `remember` (privacy DFA, permanent NFKC tombstone `409 rejected_value`, global-only `[write_policy]`, verbatim `WriteSafety::VERBATIM` preserving duplicates & literal `^<uuid>` prose, atomic links), `get_memory`, `list_memories`, `update_memory`, `forget_memory`, `forget_bulk` (MCP admin gate), `tombstone_{list,add,remove}`, `supersede_memory`, `promote_memory`, `list_contradictions`, `undo_contradiction`, read-only `conflict_candidates`, `session_audit`, `provenance_report`, `timeline_query`.
- `src/graph.rs` - Strictly separated `memory_edges`, `memory_doc_edges`, `memory_graph_edges` (`atlas:<repo>::<node_id>`), prefix-resolving `link_memories`, `link_doc`, `link_atlas`, BFS `related_walk`, `query_graph`.
- `src/rooms.rs` - `category:title` validation, alias resolution, `create_room`, `manage_room`, `link_memory_to_room`, `room_memories`, LycheeMemory V2 `room_segments` (cosine `< 0.45` split), LLM-free `room_summary`, provenance-guarded `consolidate_room` (`TrustTier` non-amplification + hedge preservation), `list_tags`.
- `src/dream.rs` - Resumable sliced 7-phase Dream Cycle (`run_dream`) with MCP apply gate (`allow_mcp_dream_apply`), 4-decimal importance rounding, asymmetric feedback (`+0.05` / `-0.10`), permanent tombstone/timeline/ledger survival across Phase 6 pruning.
- `src/docs.rs` - Depth-10 materialised path, unique slug, fence-aware heading chunker, on-the-fly L2 mean-chunk `doc_similar`, Union-Find `doc_duplicates`, Obsidian YAML export, skill-isolated `doc_{upsert,get,list,search,delete}`.
- `src/skills.rs` - `SKILL.md` frontmatter parser & linter, deterministic SHA-256 `package_hash`, isolated `content_type = "skill"` mirroring, `skill_{list,show,search,similar}`, `skill_propose`, admin-gated `skill_approve` / `skill_revert` (single `is_current` invariant).
- `src/capture.rs` - Quarantined capture queue: `<50ms` `enqueue_observation` (2000-char tool cap, privacy redaction, SHA-256 dedup), lock-free 15-min crash lease `process_capture_batch` into `capture:inbox` (`Agent` / `Observed` / `"unreviewed"` tag / tombstone respect), idempotent `withdraw_batch`.
- `src/tandem.rs` - Strictly read-only federated Mem-Harness indexer (`sync_tandem`, `default_scan_roots`) scanning `relatum`, `libellus`, `wikifier` (including root `journal/**/*.md`, `file_health.md`, `library.md`, `pending_updates.md` when `.wikifier/` exists), `trammel`, `adsertio`, and `atlas` with incremental SHA-256 diffing, privacy redaction, and deleted-entry eviction.

### Surfaces & Tests (`src/`, `tests/`)
- `src/mcp.rs` - `MnemaMcpServer` implementing `velum::mcp::McpHandler`: 38 primary tools across 8 groups + 4 off-by-default aliases, 4 resources (`mnema://stats`, `mnema://rooms`, `mnema://guide`, `mnema://health`), dynamic `tools/list` strategy default, admin policy gates, compact JSON with caps, `<stored-data>` fencing.
- `src/mcp_groups.rs` - `MNEMA_TOOLS` / `MNEMA_DISABLE` tool-group filtering (`core` always on; unknown name exits 2 with a one-line error).
- `src/mcp_validate.rs` & `src/mcp_format.rs` - Strict parameter validation (unknown params, ISO-8601/epoch timestamps, typed booleans) and lean compact JSON formatting (600-char per-hit / 12,000-char total caps).
- `src/serve_auth.rs` & `src/server.rs` - `MnemaDaemon` (`mnema-serve`): 12 HTTP routes, mandatory Bearer auth on every route, non-loopback refusal without token, Unix `/dev/urandom` first-start token (`0600`) / Windows explicit-token requirement, `Host`/`Origin`/`Sec-Fetch-Site` CSRF guard, `application/json` write requirement, 2-permit `EmbedGate` (`429`), `GET /store` identity hash.
- `src/viewer.rs` - `ViewerServer` (`mnema view`): strictly read-only (`open_readonly`, `GET`/`HEAD` only, zero `store.lock`), localhost-only launch token (OS CSPRNG on Unix or explicit `MNEMA_VIEW_TOKEN` >= 16 chars on Windows) -> `HttpOnly; SameSite=Strict; Path=/` cookie, per-request CSP nonce, pure DOM `createElement`/`textContent` (zero `innerHTML`).
- `src/cli.rs` - 27 CLI subcommands + `MNEMA_SERVER_URL` identity-checked auto-proxy + `doctor` / `ready --json` / `connect`.
- `tests/` - `zero_deps.rs`, `velum_copy.rs`, `npm_versions.rs`, `integration.rs`, `adversarial_samples.rs` (hermetic), `round6_regressions.rs`.

## Hard Invariants

1. **Zero external crates:** `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]` empty, no `[target.*]`, `Cargo.lock == 1` (`mnema`). Enforced by `tests/zero_deps.rs`.
2. **No unsafe code:** `#![forbid(unsafe_code)]` on `src/lib.rs`, `src/main.rs`, `src/bin/mnema_mcp.rs`, `src/bin/mnema_serve.rs`.
3. **Rust 1.83 MSRV:** Pinned via `rust-toolchain.toml` (`1.83.0`) and `Cargo.toml` (`rust-version = "1.83"`).
4. **Verbatim Velum core:** Never edit `src/velum/*.rs` directly. Stamp must match `VELUM_EXPECTED_STAMP = "b69971e0c5502ac9048d9025aab92a94e30da5690e5231939d9045734ce78e6d"` (`tests/velum_copy.rs`).
5. **Fail-closed config & verbatim write safety:**
   - `mnema.toml` missing any required `[write]`, `[import]`, or `[recall_boost]` key MUST fail closed (`ConfigError`).
   - Project config MUST pass through `velum::toml::strip_untrusted_project_keys`.
   - Under `WriteSafety::VERBATIM`, duplicate content and literal `^<uuid>` prose MUST NOT silently drop or auto-link.
   - Scale-normalised salience/recency boosts MUST stay anchored on continuous relevance ratios so high-salience decoys never drown high-relevance hits.
6. **Fail-closed admin & MCP safety:**
   - `mnema_dream(dry_run=false)`, bulk `mnema_forget(ids=...)`, and `mnema_skill_propose(action="approve"|"revert")` fail closed over MCP unless explicitly enabled in `[admin_policy]`.
   - `Access::ReadOnly` hides mutating tools and denies calls with `ErrorClass::PolicyDenied`.
   - Every memory/doc/skill/room/graph read output over MCP is wrapped via `ToolResult::ok_fenced`.
7. **Strict read-only guarantees:** `MnemaStore::open_readonly`, `mnema view`, `mnema ready`, `mnema doctor`, and `sync_tandem` (on foreign dirs) MUST NOT create lockfiles or write any bytes to read-only targets.
8. **House style:** Docs use Australian spelling (`canonicalise`, `normalise`, `licence`, `quantise`) and plain ASCII (no em-dashes).

## CLI & MCP Summary

- **CLI (28 subcommands):** `init`, `remember`, `recall`, `recall-sync`, `search`, `link`, `related`, `forget`, `supersede`, `contradictions`, `conflicts`, `room`, `doc`, `skill`, `capture`, `dream`, `tandem-sync`, `export`, `import`, `backup`, `doctor`, `ready`, `serve`, `view`, `mcp`, `connect`, `version`, `help`.
- **MCP (`mnema-mcp`, 39 primary tools in 8 groups + 4 off-by-default aliases + 4 resources):**
  - `core` (6, always on): `mnema_recall`, `mnema_recall_sync`, `mnema_remember`, `mnema_list`, `mnema_get`, `mnema_stats`.
  - `edit` (5): `mnema_update`, `mnema_forget`, `mnema_supersede`, `mnema_tombstone_manage`, `mnema_tandem_sync`.
  - `audit` (5): `mnema_contradictions`, `mnema_conflict_candidates`, `mnema_session_audit`, `mnema_provenance`, `mnema_timeline`.
  - `rooms` (6): `mnema_room_create`, `mnema_room_manage`, `mnema_room_link`, `mnema_room_summary`, `mnema_room_consolidate`, `mnema_tags`.
  - `docs` (6): `mnema_doc_upsert`, `mnema_doc_get`, `mnema_doc_list`, `mnema_doc_search`, `mnema_doc_similar`, `mnema_doc_delete`.
  - `skills` (5): `mnema_skill_search`, `mnema_skill_list`, `mnema_skill_show`, `mnema_skill_similar`, `mnema_skill_propose`.
  - `graph` (4): `mnema_link`, `mnema_related`, `mnema_graph_query`, `mnema_graph_edge`.
  - `maintenance` (2): `mnema_capture`, `mnema_dream`.
  - `aliases` (4, off by default): `mnema_search`, `mnema_room_recall`, `mnema_room_search`, `mnema_room_memories`.
  - Resources (4): `mnema://stats`, `mnema://rooms`, `mnema://guide`, `mnema://health`.

## Build, Lint & Test Commands

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
```

Hermetic test suite green on Windows and Linux clippy checks, `0` clippy warnings, `Cargo.lock == 1` package.

## Gotchas & Safety Notes

- **Room map keying invariant:** `StoreSnapshot::rooms` MUST always be keyed by canonical `room.name` across WAL replay, snapshot load, and NDJSON import (never by `room.id` UUID).
- **Never hold the store mutex while embedding:** `mnema-serve` acquires an `EmbedGate` permit (`DEFAULT_EMBED_PERMITS = 2`) and computes embeddings BEFORE locking `LockedEngine` so slow models never stall reads.
- **Tombstone permanence:** Phase 6 Dream pruning MUST NEVER delete `rejected_values` tombstones, `timeline` entries, or `skill_ledger` records.
- **Updating embedded Velum:** Always copy all 38 files from a tagged `Velum/src/velum_core/`, update `VELUM_EXPECTED_STAMP` in `src/types.rs`, and verify with both `cargo test --locked` and `velum embed-check src/velum`.
