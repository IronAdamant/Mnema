# Mnema Specification

Version 1 (`v0.1.1`, `SCHEMA_VERSION = 1`). Normative contract for `mnema`, `mnema-mcp`, and `mnema-serve`.

## 1. Crate & Security Invariants

1. **Zero external dependencies:** `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]` empty; no `[target.*]` dependencies; `Cargo.lock` contains strictly 1 package (`mnema`).
2. **Memory safety:** `#![forbid(unsafe_code)]` on all crate roots (`src/lib.rs`, `src/main.rs`, `src/bin/mnema_mcp.rs`, `src/bin/mnema_serve.rs`).
3. **Pinned Velum core:** `src/velum/` is a verbatim 38-file copy of `Velum/src/velum_core/` (`v0.3.6`) matching SHA-256 stamp `b69971e0c5502ac9048d9025aab92a94e30da5690e5231939d9045734ce78e6d`.
4. **Zero foreign writes:** Read-only tandem sync (`src/tandem.rs`) never creates, modifies, or deletes files inside any sibling Mem-Harness store.

## 2. Fail-Closed Configuration (`config.rs`)

- Global `MNEMA_HOME/mnema.toml` is created with `0o600` permissions on `mnema init` using verbatim defaults:
  - `[recall]`: `default_strategy = "vector"`, `strict_floor = 0.50`
  - `[write]`: `auto_link = false`, `dedup = false`, `content_edges = false`
  - `[import]`: `dedup_content = false`
  - `[recall_boost]`: `salience = 0.0`, `recency = 0.0`
  - `[privacy]`: `mode = "redact"`
  - `[embedder]`: `tier = "auto"`, `[vector]`: `hnsw_threshold = 25000`
  - `[admin_policy]`: `allow_mcp_dream_apply = false`, `allow_mcp_bulk_delete = false`, `allow_mcp_skill_approve = false`, `backup_max_age_days = 7`, `prune_min_age_days = 30`, `capture_staging_room = "capture:inbox"`
  - `[server]`: `bind = "127.0.0.1:4190"`
- `MnemaConfig::load_strict` fails closed (`ConfigError`) if any required key in `[write]`, `[import]`, or `[recall_boost]` is missing.
- Optional project-local TOML is filtered via `velum::toml::strip_untrusted_project_keys` (16-key denylist) before deep-merge; untrusted projects cannot enable admin permissions, disable privacy, hijack `embedder_url`, or mutate `[write_policy]`.

## 3. On-Disk Storage Formats (`store.rs`, `vec_index.rs`, `transformer.rs`)

- **Lockfile (`store.lock`):** Acquired via atomic `OpenOptions::create_new` writing PID and holder role (with retry on Windows transient OS errors 5 and 32); stale lockfiles whose PID is no longer alive are recovered via zero-window rename handoff. When `mnema-serve` holds the store, contending writes fail naming `mnema-serve` and the holding PID. `MnemaStore::open_readonly` never touches `store.lock` or creates files.
- **Write-ahead log (`state.wal`):** Sequence of length-prefixed JSON delta frames protected by Castagnoli CRC32C checksums, flushed with `sync_data`. Torn or corrupted trailing frames are truncated cleanly during `open()` without losing previously committed frames. Auto-compaction triggers at `256` frames or `4 MiB`.
- **Atomic snapshot (`state.snap`):** `b"MNEM"` magic header + canonical JSON snapshot payload + trailing CRC32C footer, written to temp file, `sync_data`, and atomically renamed into place. `snapshot.rooms` is keyed strictly by canonical `room.name`.
- **Vector sidecar (`vectors.keys`):** Header `#mnema-keys\t<sha256>\t<rows>` followed by row-key lines; verified on load (`check_keys_file_integrity`) and rebuilt automatically on mismatch.
- **Quantised Transformer container (`.mllm`):** `b"MLLM"` magic header + architecture metadata (`MiniLm` Q8_0 or `Gemma` Q4_0 with GGML signed-max scaling `max_v / -8.0`) + quantised tensors + trailing SHA-256 integrity footer.
- **Full NDJSON export/import:** Portable line-delimited JSON covering memories, rooms, edges, tombstones, docs, skills, timeline, and metadata; import honours `[import].dedup_content`.

## 4. Write Safety, Provenance & Tombstones (`memory.rs`, `rooms.rs`, `dream.rs`)

- **Privacy enforcement:** All memory content, updates, capture observations, and tandem records pass through `velum::privacy::redact` under `cfg.privacy_mode` (`Strict` rejects any finding).
- **Permanent Rejected-Value Tombstones:** Canonicalised via `mnema_tombstone_hash` (strip invisible chars -> NFKC -> fixpoint casefold -> whitespace collapse -> trailing sentence punctuation trim -> SHA-256; also checks legacy Velum hashes). Creating or updating any memory matching a tombstone fails closed with `MemoryError::RejectedValue` (HTTP `409 rejected_value` / MCP `-32009`). Tombstones, timeline entries, and `skill_ledger` records are immune to Phase 6 Dream pruning.
- **History-preserving updates & pruning:** Updating memory content creates a new record linked via `EdgeType::Supersedes` and deprecates the previous record so `--at`, provenance, and timeline retain the old text. Forgetting an already superseded memory preserves its original `deprecated_at_ms` and `valid_until_ms`. Dream Phase 6 never hard-deletes deprecated or expired memories younger than `prune_min_age_days` (default `30`) and reports `pruned_ids`.
- **Verbatim write guarantees (`WriteSafety::VERBATIM`):** Duplicate text is preserved; literal `^<uuid>` references inside prose never trigger automatic `supersedes` edges; `write_policy` is global-only.
- **Atomic links:** `links` passed to `remember` resolve unique prefixes and reject self-loops/missing targets before committing, writing the memory and all edges in a single WAL transaction while preserving `caller_valid_until_set`.
- **TrustTier non-amplification:** `TrustTier` is totally ordered (`External < Derived < Consolidated < Observed < Direct`). `consolidate_room` caps output tier at `min(min_source_tier, Consolidated)` and preserves hedge words.
- **7-Phase Dream Cycle (`dream.rs`):** Sliced and resumable via persisted `MaintenanceRun`. Asymmetric feedback adjusts importance by `+0.05` / `-0.10` rounded to 4 decimals. Mutating runs (`dry_run = false`) over MCP require `admin_policy.allow_mcp_dream_apply = true`.

## 5. Retrieval, Bitemporal & Gated Fuzzy Semantics (`search.rs`, `fuzzy.rs`)

- **Strategies:** `vector` (default), `fusion`, `hybrid`, `bm25`.
- **Gated fuzzy rescue:** Activates automatically on zero/weak exact hits or when `fuzzy = true` (disabled when `fuzzy = false`). Uses `TrigramIndex` (10% selectivity guard at corpus `>= 30`), `damerau_levenshtein`, monotonic `jaro_winkler`, and 128-perm Mersenne-prime `MinHashLsh`. Blended via `0.6 / (60 + rank_fuzzy)` for RRF strategies and scale-normalised tie-breaking for BM25 without degrading exact clean queries.
- **Scale-normalised boosts:** Applied strictly post-cache (leaving the 256-entry `RecallCache` pure). When `salience == 0.0 && recency == 0.0` (default), base scores are untouched. When non-zero, boosts anchor on continuous per-strategy relevance ratios (`base_ratio * rel`) and `access_count.max(recall_count)` so high-salience unrelated memories cannot outrank high-relevance hits.
- **Honest retrieval & relevance floor:** Default built-in `LexicalHashEmbedder` (`lexical-hash-v1-256`) provides keyword and fuzzy-word recall (hashed bag-of-words + character trigrams, not neural semantic matching). A stopword-aware relevance floor prevents unrelated queries from returning spurious hits. Every empty recall includes a single-sentence `why_empty` field naming sources read, record counts, pre-filter matches, and the filter that removed them.
- **Bitemporal queries:** `--at <ms|ISO-8601>` evaluates transaction-time visibility (includes memories created at or before `at` and not yet superseded/deprecated at `at`); `--valid-at <ms|ISO-8601>` evaluates `[valid_from_ms, valid_until_ms]` across full history (including superseded records active at that time).
- **Strict & diverse filters:** `--strict` requires every meaningful query word to appear verbatim (disabling fuzzy rescue); `--diverse` applies min-max normalised MMR reranking; `--pack <chars>` packs top hits within character budget; `--explain` and `--enrich` produce zero store mutations.

## 6. Documents, Skills, Capture & Tandem (`docs.rs`, `skills.rs`, `capture.rs`, `tandem.rs`)

- **Documents:** Materialised path depth `<= 10`, globally unique `slug`, fence-aware Markdown heading chunker, `content_type = "skill"` strictly isolated from normal doc queries.
- **Personal skills:** `SKILL.md` YAML frontmatter linter, deterministic SHA-256 `package_hash`, append-only `skill_ledger`, single `is_current` version invariant, admin-gated `approve`/`revert`.
- **Quarantined capture:** `enqueue_observation` caps tool output at 2000 chars, redacts secrets, and deduplicates by SHA-256 `(session_id, role, content)`. `process_capture_batch` uses a 15-minute lock-free lease and writes strictly into `capture:inbox` with `AuthorType::Agent`, `TrustTier::Observed`, mandatory `"unreviewed"` tag, and tombstone enforcement. `withdraw_batch` is idempotent.
- **On-demand live tandem reading & sync:** Recall reads sibling Mem-Harness stores (`.swarmnotes`, `.libellus`, `.wikifier`, `.trammel`, `.adsertio`, `.atlas`, plus `SWARMNOTES_DIR` / `LIBELLUS_DIR` / `ADSERTIO_DIR` / `TRAMMEL_DB_PATH` overrides) on demand within a time bound without requiring a prior sync step, while staying strictly read-only. Explicit `tandem-sync` persists incremental SHA-256 snapshots into `federated_refs`. All foreign content is redacted via `velum::privacy::redact` and returns `(source_store, canonical_ref, authoritative_tool)` pointers.

## 7. Protocol & HTTP Security Boundaries (`mcp.rs`, `server.rs`, `viewer.rs`)

- **MCP (`mnema-mcp`):** 38 primary tools across 8 groups (`core`, `edit`, `audit`, `rooms`, `docs`, `skills`, `graph`, `maintenance`) plus 4 off-by-default aliases (`aliases`: `mnema_search`, `mnema_room_recall`, `mnema_room_search`, `mnema_room_memories`) and 4 resources over stdio JSON-RPC 2.0 (`MAX_LINE_BYTES = 4 MiB`). `MNEMA_TOOLS` and `MNEMA_DISABLE` filter groups/tools (unknown name exits 2 with a single-line error; `core` cannot be disabled). Dynamic `tools/list` embeds `cfg.default_strategy`. Strict validation refuses unknown parameters, missing required fields, bad timestamps, and mistyped booleans. Responses use compact JSON capped per-hit (600 chars) and overall (12,000 chars); writes return compact IDs and default to `author_type = "agent"`, `trust_tier = "observed"`. All read outputs pass through `velum::fence::fence_stored_data`.
- **HTTP daemon (`mnema-serve`):** Mandatory Bearer auth on every endpoint (no open routes). Non-loopback binds are refused without an owner-supplied token; on Unix loopback first start provisions a 32-byte `/dev/urandom` token at `<MNEMA_HOME>/serve.token` (`0600`); on Windows starting without `MNEMA_ADMIN_TOKEN` / `auth.admin_token_sha256` is refused with a single-line instruction. Cross-site browser requests are refused via `Host`, `Origin`, `Sec-Fetch-Site`, and mandatory `Content-Type: application/json` on write endpoints. 2-permit `EmbedGate` returns `429 Too Many Requests` on saturation.
- **Web viewer (`mnema view`):** Strictly `GET`/`HEAD`, strictly `open_readonly`, localhost-only launch token (OS CSPRNG on Unix or explicit `MNEMA_VIEW_TOKEN` >= 16 chars on Windows; never weak RNG) -> `HttpOnly; SameSite=Strict; Path=/` cookie via `ct_eq`, loopback `HostGuard`, per-request CSP nonce, pure DOM `createElement`/`textContent` (zero `innerHTML`).
