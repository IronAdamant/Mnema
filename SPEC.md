# Mnema Specification

Version 1 (`v0.1.0`, 2026-12-14, `SCHEMA_VERSION = 1`). Normative contract for `mnema`, `mnema-mcp`, and `mnema-serve`.

## 1. Crate & Security Invariants

1. **Zero external dependencies:** `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]` empty; no `[target.*]` dependencies; `Cargo.lock` contains strictly 1 package (`mnema`).
2. **Memory safety:** `#![forbid(unsafe_code)]` on all crate roots (`src/lib.rs`, `src/main.rs`, `src/bin/mnema_mcp.rs`, `src/bin/mnema_serve.rs`).
3. **Pinned Velum core:** `src/velum/` is a verbatim 12-file copy of `Velum/src/velum_core/` matching SHA-256 stamp `4cd19e258ff4f44440be2073f1c88e53e89a7644d1610590716f32e80b831aae`.
4. **Zero foreign writes:** Read-only tandem sync (`src/tandem.rs`) never creates, modifies, or deletes files inside any sibling Mem-Harness store.

## 2. Fail-Closed Configuration (`config.rs`)

- Global `MNEMA_HOME/mnema.toml` is created with `0o600` permissions on `mnema init` using verbatim defaults:
  - `[recall]`: `default_strategy = "vector"`, `strict_floor = 0.50`
  - `[write]`: `auto_link = false`, `dedup = false`, `content_edges = false`
  - `[import]`: `dedup_content = false`
  - `[recall_boost]`: `salience = 0.0`, `recency = 0.0`
  - `[privacy]`: `mode = "redact"`
  - `[embedder]`: `tier = "auto"`, `[vector]`: `hnsw_threshold = 25000`
  - `[admin_policy]`: `allow_mcp_dream_apply = false`, `allow_mcp_bulk_delete = false`, `allow_mcp_skill_approve = false`, `backup_max_age_days = 7`, `capture_staging_room = "capture:inbox"`
  - `[server]`: `bind = "127.0.0.1:4190"`
- `MnemaConfig::load_strict` fails closed (`ConfigError`) if any required key in `[write]`, `[import]`, or `[recall_boost]` is missing.
- Optional project-local TOML is filtered via `velum::toml::strip_untrusted_project_keys` (16-key denylist) before deep-merge; untrusted projects cannot enable admin permissions, disable privacy, hijack `embedder_url`, or mutate `[write_policy]`.

## 3. On-Disk Storage Formats (`store.rs`, `vec_index.rs`, `transformer.rs`)

- **Lockfile (`store.lock`):** Acquired via atomic `OpenOptions::create_new` writing PID; stale lockfiles whose PID is no longer alive are recovered via zero-window rename handoff. `MnemaStore::open_readonly` never touches `store.lock` or creates files.
- **Write-ahead log (`state.wal`):** Sequence of length-prefixed JSON delta frames protected by Castagnoli CRC32C checksums, flushed with `sync_data`. Torn or corrupted trailing frames are truncated cleanly during `open()` without losing previously committed frames. Auto-compaction triggers at `256` frames or `4 MiB`.
- **Atomic snapshot (`state.snap`):** `b"MNEM"` magic header + canonical JSON snapshot payload + trailing CRC32C footer, written to temp file, `sync_data`, and atomically renamed into place. `snapshot.rooms` is keyed strictly by canonical `room.name`.
- **Vector sidecar (`vectors.keys`):** Header `#mnema-keys\t<sha256>\t<rows>` followed by row-key lines; verified on load (`check_keys_file_integrity`) and rebuilt automatically on mismatch.
- **Quantised Transformer container (`.mllm`):** `b"MLLM"` magic header + architecture metadata (`MiniLm` Q8_0 or `Gemma` Q4_0 with GGML signed-max scaling `max_v / -8.0`) + quantised tensors + trailing SHA-256 integrity footer.
- **Full NDJSON export/import:** Portable line-delimited JSON covering memories, rooms, edges, tombstones, docs, skills, timeline, and metadata; import honours `[import].dedup_content`.

## 4. Write Safety, Provenance & Tombstones (`memory.rs`, `rooms.rs`, `dream.rs`)

- **Privacy enforcement:** All memory content, updates, capture observations, and tandem records pass through `velum::privacy::redact` under `cfg.privacy_mode` (`Strict` rejects any finding).
- **Permanent Rejected-Value Tombstones:** Canonicalised via `velum::unicode::tombstone_hash` (strip 23-range invisible chars -> NFKC -> 6-pass fixpoint casefold -> whitespace collapse -> SHA-256). Creating or updating any memory matching a tombstone fails closed with `MemoryError::RejectedValue` (HTTP `409 rejected_value` / MCP `-32009`). Tombstones, timeline entries, and `skill_ledger` records are immune to Phase 6 Dream pruning.
- **Verbatim write guarantees (`WriteSafety::VERBATIM`):** Duplicate text is preserved; literal `^<uuid>` references inside prose never trigger automatic `supersedes` edges; `write_policy` is global-only.
- **P1 Atomic links:** `links` passed to `remember` resolve unique prefixes and reject self-loops/missing targets before committing, writing the memory and all edges in a single WAL transaction while preserving `caller_valid_until_set`.
- **TrustTier non-amplification:** `TrustTier` is totally ordered (`External < Derived < Consolidated < Observed < Direct`). `consolidate_room` caps output tier at `min(min_source_tier, Consolidated)` and preserves hedge words.
- **7-Phase Dream Cycle (`dream.rs`):** Sliced and resumable via persisted `MaintenanceRun`. Asymmetric feedback adjusts importance by `+0.05` / `-0.10` rounded to 4 decimals. Mutating runs (`dry_run = false`) over MCP require `admin_policy.allow_mcp_dream_apply = true`.

## 5. Retrieval, Bitemporal & Gated Fuzzy Semantics (`search.rs`, `fuzzy.rs`)

- **Strategies:** `vector` (default), `fusion`, `hybrid`, `bm25`.
- **Gated fuzzy rescue:** Activates automatically on zero/weak exact hits or when `fuzzy = true` (disabled when `fuzzy = false`). Uses `TrigramIndex` (10% selectivity guard at corpus `>= 30`), `damerau_levenshtein`, monotonic `jaro_winkler`, and 128-perm Mersenne-prime `MinHashLsh`. Blended via `0.6 / (60 + rank_fuzzy)` for RRF strategies and scale-normalised tie-breaking for BM25 without degrading exact clean queries.
- **Patch-6 scale-normalised boosts:** Applied strictly post-cache (leaving the 256-entry `RecallCache` pure). When `salience == 0.0 && recency == 0.0` (default), base scores are untouched. When non-zero, boosts anchor on continuous per-strategy relevance ratios (`base_ratio * rel`) and `access_count.max(recall_count)` so high-salience unrelated memories cannot outrank high-relevance hits.
- **Bitemporal queries:** `--at <ms>` evaluates honest transaction-time visibility (Option C: includes memories created at or before `at` and not yet superseded/deprecated at `at`); `--valid-at <ms>` evaluates `[valid_from_ms, valid_until_ms]` validity intervals.
- **Strict & diverse filters:** `--strict` enforces raw cosine `>= strict_floor`; `--diverse` applies min-max normalised MMR reranking; `--pack <chars>` packs top hits within character budget; `--explain` and `--enrich` produce zero store mutations.

## 6. Documents, Skills, Capture & Tandem (`docs.rs`, `skills.rs`, `capture.rs`, `tandem.rs`)

- **Documents:** Materialised path depth `<= 10`, globally unique `slug`, fence-aware Markdown heading chunker, `content_type = "skill"` strictly isolated from normal doc queries.
- **Personal skills (P2):** `SKILL.md` YAML frontmatter linter, deterministic SHA-256 `package_hash`, append-only `skill_ledger`, single `is_current` version invariant, admin-gated `approve`/`revert`.
- **Quarantined capture (P4):** `enqueue_observation` caps tool output at 2000 chars, redacts secrets, and deduplicates by SHA-256 `(session_id, role, content)`. `process_capture_batch` uses a 15-minute lock-free lease and writes strictly into `capture:inbox` with `AuthorType::Agent`, `TrustTier::Observed`, mandatory `"unreviewed"` tag, and tombstone enforcement. `withdraw_batch` is idempotent.
- **Tandem federated sync:** Read-only incremental SHA-256 scan of `.swarmnotes`, `.libellus`, `.wikifier` (plus workspace `journal/**/*.md`, `file_health.md`, `library.md`, `pending_updates.md`), `.trammel`, `.adsertio`, and `.atlas`. Redacts via `velum::privacy::redact`, evicts deleted entries, and returns `(source_store, canonical_ref, authoritative_tool)` pointers on recall.

## 7. Protocol & HTTP Security Boundaries (`mcp.rs`, `server.rs`, `viewer.rs`)

- **MCP (`mnema-mcp`):** 42 tools and 4 resources over stdio JSON-RPC 2.0 (`MAX_LINE_BYTES = 4 MiB`). Dynamic `tools/list` embeds `cfg.default_strategy` as `default` for `mnema_recall` and `mnema_room_recall`. All read outputs pass through `velum::fence::fence_stored_data`.
- **HTTP daemon (`mnema-serve`):** Loopback `HostGuard`, CORS disabled by default, dual-level SHA-256 Bearer auth (`401` missing/invalid, `403` ReadOnly token on mutating route), 2-permit `EmbedGate` (`429 Too Many Requests` on saturation), `GET /store` returns `identity_hash` for CLI auto-proxy verification.
- **Web viewer (`mnema view`):** Strictly `GET`/`HEAD`, strictly `open_readonly`, 64-hex launch token -> `HttpOnly; SameSite=Strict; Path=/` cookie via `ct_eq`, loopback `HostGuard`, per-request CSP nonce, pure DOM `createElement`/`textContent` (zero `innerHTML`).
