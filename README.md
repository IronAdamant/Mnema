# Mnema

**A reliable long-term memory notebook for your AI coding assistants -- one that remembers decisions across every project without silently rewriting what you said.**

Every time you start a new conversation with an AI assistant, it wakes up with amnesia. You explain your coding standards, architectural decisions, past bug lessons, and preferences all over again. Even worse, many "smart memory" tools try to be too clever: they silently merge two slightly different notes into one, auto-expire an old ruling without asking, or let a frequently viewed trivia note drown out the one critical rule you actually needed.

Mnema gives your AI assistants durable, searchable memory that stays strictly faithful to what was recorded -- on your own machine, with zero cloud lock-in and zero third-party runtime clutter.

## Why It Matters (Plain English)

Think of Mnema like a **bound engineering lab notebook paired with a librarian who never alters a page**:

- **Writes down exactly what you meant (verbatim safety):** By default, Mnema never silently deduplicates, rewrites, or auto-links memories behind your back. When an older rule is replaced, the replacement is explicit and the full history stays intact.
- **Finds what you meant, even when you misspell it:** Search by meaning (semantic vectors), exact keywords, or a blend of both. If you mistype a cryptic legacy module name like `CBACT40C` instead of `CBACT04C`, gated fuzzy rescue still surfaces the right note without muddying normal searches.
- **Remembers *when* a fact was true (bitemporal history):** Ask "what did we know last Tuesday?" or "what policy applied in Q1?" and Mnema answers honestly from its time-stamped ledger instead of pretending the latest edit was always true.
- **Never lets a banned mistake creep back in:** When you reject a wrong value or retired pattern with a tombstone, Mnema blocks it permanently -- even if someone tries to re-enter it with sneaky formatting or invisible characters, and even after automated cleanup runs.
- **Searches across your other tools without touching them:** Inside the IronAdamant suite, Mnema reads notes, findings, and architecture graphs from sibling tools (Relatum, Libellus, Wikifier, Trammel, Adsertio, Atlas) in one unified search while guaranteeing zero writes to any of their files.
- **Protects secrets and runs locally:** Embedded Velum redaction scrubs leaked keys before storage, every memory handed back to an AI is wrapped in prompt-injection fences, and the whole engine compiles to fast standalone binaries with zero external dependencies.

### Everyday Examples

- **Cross-project recall:** Record a PostgreSQL connection-pool lesson once in room `infra:postgres`, and recall it weeks later while working in a completely different repository.
- **Auditing past decisions:** Run a point-in-time query (`--at`) during a post-mortem to see the exact rules an assistant saw when it made a change last month.
- **Inspecting memory safely in a browser:** Launch `mnema view` to browse rooms, documents, skills, and health status on localhost with a strictly read-only viewer that cannot mutate your store.

---

## Technical Reference

> **AI coding agents:** Read [AGENTS.md](AGENTS.md) first for the single-file module map, Patch 1-8 and P1-P5 invariants, complete CLI/MCP contracts, and exact build/lint/test commands.

### Overview & Guarantees

Mnema (`v0.1.0`, Schema v1) is a clean-room, zero-dependency, pure-`std` Rust bitemporal semantic memory engine shipping three binaries (`mnema`, `mnema-mcp`, `mnema-serve`) over one ACID local store.

- **Zero external dependencies:** `[dependencies]`, `[dev-dependencies]`, and `[build-dependencies]` are all empty; `Cargo.lock` contains strictly `1` package (`mnema`).
- **Memory-safe & portable:** `#![forbid(unsafe_code)]` across all four crate roots (`lib.rs`, `main.rs`, `mnema_mcp.rs`, `mnema_serve.rs`); Rust `1.83` (`edition = "2021"`). MIT licence.
- **Verified Velum core:** Embeds `Velum/src/velum_core/` verbatim at `src/velum/` and verifies its SHA-256 stamp (`4cd19e258ff4f44440be2073f1c88e53e89a7644d1610590716f32e80b831aae`) in `tests/velum_copy.rs`.
- **Crash-safe ACID storage (`src/store.rs`):** Length-prefixed CRC32C write-ahead log (`state.wal`) with `sync_data`, torn trailing frame recovery, atomic `b"MNEM"` + CRC32C snapshot compaction (`state.snap` at 256 frames / 4 MiB), `create_new` PID lockfile (`store.lock`) with stale-PID rename handoff, and strict zero-write `open_readonly` mode.

### Architecture, Formats & Algorithms

- **Fail-closed configuration (`src/config.rs`, Patches 1-6):** Global `mnema.toml` MUST explicitly declare `[write]` (`auto_link`, `dedup`, `content_edges`), `[import]` (`dedup_content`), and `[recall_boost]` (`salience`, `recency`) or loading fails closed. Verbatim defaults keep all silent write mutations `false` and recall boosts `0.0/0.0`. Project-local TOML overrides pass through `velum::toml::strip_untrusted_project_keys` (stripping all 16 security-sensitive keys) before deep-merge.
- **4-tier embedder cascade (`src/embedder.rs`, `src/transformer.rs`):**
  1. Pure-`std` `QuantizedTransformer` loading `.mllm` (`b"MLLM"` + SHA-256 footer) MiniLM (`Q8_0`) or Gemma (`Q4_0` with exact GGML signed-max block scaling) models; 8-wide unrolled matvec parallelised via `std::thread::scope` with bit-identical multi-threaded determinism.
  2. `Model2VecEmbedder` (`.mvec` static token tables).
  3. Built-in `LexicalHashEmbedder` (256-dim, zero model files required).
  4. Optional loopback SSRF-validated `OllamaEmbedder` (`TcpStream`) or stdin-only `curl -K -` `OpenAiEmbedder`.
  - Wrapped in `DimensionCheckEmbedder`, persistent CRC32C `CachedEmbedder` (`embed_cache.wal`), and `FallbackEmbedder` (never caches fallback vectors under primary keys).
- **Vector & lexical retrieval (`src/vec_index.rs`, `src/fuzzy.rs`, `src/search.rs`):**
  - `QVecIndex` (L2-normalised `i8` quantised vectors with 8-wide unrolled dot product and tombstone auto-compaction) with automatic promotion to deterministic `HnswIndex` (`M=16`, `M0=32`, `ef_construction=200`, SplitMix64 levels, exact `f32` rerank) at `hnsw_threshold` (`25000`), backed by `#mnema-keys\t<sha256>\t<rows>` sidecar verification (`vectors.keys`).
  - Field-weighted `Bm25Index` (title/room `2.0`, tags `1.5`, content `1.0`, CJK bigrams, phrase bonus) + gated fuzzy rescue (`TrigramIndex` with 10% selectivity guard at corpus `>= 30`, true `damerau_levenshtein`, monotonic `jaro_winkler`, 128-perm Mersenne-prime `MinHashLsh`).
  - Four strategies: `vector` (default), `fusion`, `hybrid`, `bm25`; 256-entry pre-boost LRU `RecallCache`; Patch-6 post-cache continuous relevance-ratio scale-normalised salience/recency boosts; honest bitemporal `--at` (Option C) & `--valid-at`; min-max MMR `--diverse`; raw-cosine `--strict`; `--pack` budget; side-effect-free `--explain` and `--enrich`.
- **Production safety features (`P1-P5`, `src/memory.rs`, `src/rooms.rs`, `src/dream.rs`, `src/docs.rs`, `src/skills.rs`, `src/capture.rs`):**
  - **P1 Atomic links:** `links: [{target, edge_type}]` validated pre-commit (prefix resolution, self-loop refusal, `caller_valid_until_set` preservation) in a single WAL transaction.
  - **P2 Skill lifecycle:** `SKILL.md` frontmatter linting, deterministic SHA-256 `package_hash`, isolated `content_type = "skill"` mirroring, draft proposal (`skill_propose`), append-only `skill_ledger`, and admin-gated `approve`/`revert` maintaining a single `is_current` version.
  - **P3 Read-only conflict scan:** `conflict_candidates` performs same-room cosine scanning with zero store mutation.
  - **P4 Quarantined capture queue:** `<50ms` `enqueue_observation` (2000-char tool cap, privacy redaction, SHA-256 dedup), lock-free 15-min lease `process_capture_batch` into `capture:inbox` (`AuthorType::Agent`, `TrustTier::Observed`, mandatory `"unreviewed"` tag), and idempotent `withdraw_batch`.
  - **P5 Dynamic MCP schemas & admin gates:** `tools/list` dynamically reflects `cfg.default_strategy`; mutating `mnema_dream(dry_run=false)`, bulk `mnema_forget`, and `mnema_skill_propose(action="approve"|"revert")` fail closed over MCP unless explicitly enabled in `[admin_policy]`.
  - **Permanent Rejected-Value Tombstones:** NFKC + 23-range invisible-stripped + fixpoint-casefolded SHA-256 hashes survive Phase 6 Dream pruning and reject resurrection (`409 rejected_value`).

### CLI Quickstart (27 Subcommands)

```sh
# Initialise MNEMA_HOME (~/.mnema or --home DIR) with fail-closed verbatim mnema.toml
mnema init

# Store a memory with room, tags, provenance, and atomic P1 link
mnema remember "Prefer WAL mode for local stores" --room arch:storage --tag durability --type decision --json

# Recall across local memories, docs, and read-only Mem-Harness tandem stores
mnema recall "local storage durability" --strategy fusion --sources memory,docs,all_tools --explain --json

# Lexical search, bitemporal recall, and conflict inspection
mnema search "CBACT04C" --fuzzy --json
mnema recall "storage policy" --at 1734134400000 --json
mnema conflicts --room arch:storage

# Rooms, hierarchical docs, personal skills, capture queue, and 7-phase Dream Cycle
mnema room create project:mnema --description "Mnema core"
mnema doc upsert --slug rfc-01 --path eng/rfc/storage --title "Storage RFC" --content "# Storage..."
mnema skill list
mnema dream --dry-run

# Read-only sync of sibling Mem-Harness stores (zero foreign writes)
mnema tandem-sync

# Backups, full NDJSON export/import, health diagnostics, and readiness
mnema backup
mnema export --full > backup.ndjson
mnema doctor
mnema ready --json

# Servers, read-only browser viewer, and MCP client config snippet
mnema serve --bind 127.0.0.1:4190
mnema view --bind 127.0.0.1:4191
mnema mcp --read-only
mnema connect --client claude --read-only
```

All 27 CLI subcommands: `init`, `remember`, `recall`, `search`, `link`, `related`, `forget`, `supersede`, `contradictions`, `conflicts`, `room`, `doc`, `skill`, `capture`, `dream`, `tandem-sync`, `export`, `import`, `backup`, `doctor`, `ready`, `serve`, `view`, `mcp`, `connect`, `version`, `help`.

When `MNEMA_SERVER_URL` is set, the CLI verifies the daemon's `GET /store` `identity_hash` against the local `MNEMA_HOME` before proxying requests.

### MCP Server (`mnema-mcp`)

Run `mnema-mcp [--home <dir>] [--project-config <toml>] [--read-only]` (or `mnema mcp`). Exposes **42 non-overlapping tools** and **4 resources** over newline-delimited JSON-RPC 2.0 (`MAX_LINE_BYTES = 4 MiB`), wrapping all read outputs in `<stored-data>` prompt-injection fences.

#### Core & Tandem Memory Tools (15)

| Tool | Access | Purpose | Key Parameters |
| --- | --- | --- | --- |
| `mnema_remember` | Write | Store bitemporal memory with optional atomic P1 links | `content`, `room?`, `tags?`, `metadata?`, `memory_type?`, `importance?`, `pinned?`, `author?`, `author_type?`, `source?`, `source_type?`, `trust_tier?`, `valid_from_ms?`, `valid_until_ms?`, `external_ref?`, `links?`, `session_id?` |
| `mnema_recall` | Read | Multi-source semantic/lexical/hybrid/fusion/fuzzy recall (dynamic default strategy) | `query`, `strategy?`, `sources?`, `project?`, `room?`, `tags?`, `limit?`, `fuzzy?`, `strict?`, `strict_floor?`, `at?`, `valid_at?`, `pack?`, `diverse?`, `salience?`, `recency?`, `graph_rerank?`, `exclude_ids?`, `explain?`, `enrich?`, `session_id?` |
| `mnema_search` | Read | Lexical BM25 (+ optional gated fuzzy) memory search | `query`, `room?`, `tags?`, `limit?`, `fuzzy?` |
| `mnema_tandem_sync` | Write | Read-only incremental SHA-256 sync of Mem-Harness sibling stores into `federated_refs` | `roots?` |
| `mnema_list` | Read | List memories filtered by room, tag, and deprecation status | `room?`, `tag?`, `include_deprecated?`, `limit?` |
| `mnema_get` | Read | Fetch a single memory by exact ID or unique prefix | `id` |
| `mnema_update` | Write | Update memory fields (re-checks privacy and tombstones) | `id`, `content?`, `tags?`, `metadata?`, `room?`, `memory_type?`, `importance?`, `pinned?`, `valid_from_ms?`, `valid_until_ms?`, `actor?` |
| `mnema_forget` | Write (Destructive) | Deprecate memory (+ optional NFKC tombstone; bulk `ids` admin-gated) | `id?`, `ids?`, `tombstone?`, `reason?`, `actor?` |
| `mnema_tombstone_manage` | Write (Destructive) | List, add, or remove permanent NFKC rejected-value tombstones | `action` (`list`/`add`/`remove`), `value?`, `reason?`, `actor?` |
| `mnema_supersede` | Write | Atomically supersede an older memory preserving `caller_valid_until_set` | `new_id`, `old_id`, `reason?` |
| `mnema_contradictions` | Read | List contradiction edges (or undo by `undo_edge_id` in ReadWrite mode) | `since_seq?`, `undo_edge_id?` |
| `mnema_conflict_candidates` | Read | P3 strictly read-only same-room cosine scan for candidate conflicts | `room?`, `threshold?`, `limit?` |
| `mnema_session_audit` | Read | Inspect writes, unlinked writes, supersedes, and contradictions for a session | `session_id` |
| `mnema_provenance` | Read | Full provenance, edges, tombstone check, and timeline history | `id` |
| `mnema_timeline` | Read | Chronological audit timeline events | `target_id?`, `limit?` |

#### Rooms Tools (9)

| Tool | Access | Purpose | Key Parameters |
| --- | --- | --- | --- |
| `mnema_room_create` | Write | Create a `category:title` room with optional aliases | `name`, `description?`, `aliases?` |
| `mnema_room_manage` | Write (Destructive) | Rename, alias, unalias, describe, or delete+reassign a room | `room`, `action`, `new_name?`, `alias?`, `description?`, `reassign_to?` |
| `mnema_room_link` | Write | Assign a memory to a room (resolving aliases) | `memory_id`, `room` |
| `mnema_room_recall` | Read | Room-scoped recall (dynamic default strategy) | `room`, `query`, plus `mnema_recall` options |
| `mnema_room_memories` | Read | List memories and LycheeMemory V2 topic segments (`cosine < 0.45` split) | `room`, `include_deprecated?`, `include_segments?`, `limit?` |
| `mnema_room_search` | Read | Lexical BM25 search scoped to a single room | `room`, `query`, `limit?` |
| `mnema_room_summary` | Read | LLM-free tag-cluster room summary (optional `persist_doc` in ReadWrite) | `room`, `persist_doc?` |
| `mnema_room_consolidate` | Write | Provenance-guarded consolidation (`TrustTier` non-amplification + hedge preservation) | `room`, `actor?` |
| `mnema_tags` | Read | List all tags across live memories with counts | *(none)* |

#### Documents Tools (6)

| Tool | Access | Purpose | Key Parameters |
| --- | --- | --- | --- |
| `mnema_doc_upsert` | Write | Upsert hierarchical document (max depth 10, unique slug, fence-aware chunking) | `slug`, `path`, `title`, `content`, `id?`, `content_type?`, `tags?`, `room?` |
| `mnema_doc_get` | Read | Retrieve document by ID, slug, or unique prefix | `id_or_slug` |
| `mnema_doc_list` | Read | List documents by path prefix, room, or content type | `path_prefix?`, `room?`, `content_type?` |
| `mnema_doc_search` | Read | Semantic + lexical search over hierarchical documents | `query`, `limit?` |
| `mnema_doc_similar` | Read | Find documents with similar mean-chunk embeddings | `id_or_slug`, `limit?` |
| `mnema_doc_delete` | Write (Destructive) | Delete document by ID or slug | `id_or_slug` |

#### Skills Tools (5)

| Tool | Access | Purpose | Key Parameters |
| --- | --- | --- | --- |
| `mnema_skill_search` | Read | Search isolated personal skills (`content_type = "skill"`) | `query`, `limit?` |
| `mnema_skill_list` | Read | List personal skills filtered by version status (`draft`/`approved`) | `status?` |
| `mnema_skill_show` | Read | Show full `SKILL.md` versions, hashes, and lint warnings | `id_or_name` |
| `mnema_skill_similar` | Read | Find similar personal skills | `id_or_name`, `limit?` |
| `mnema_skill_propose` | Write | P2 skill lifecycle: propose linted draft, or admin-gated `approve`/`revert` | `action?`, `name?`, `content?`, `version?`, `author?` |

#### Graph, Capture & Hygiene Tools (7)

| Tool | Access | Purpose | Key Parameters |
| --- | --- | --- | --- |
| `mnema_link` | Write | Idempotent typed edge in `memory_edges` | `source`, `target`, `edge_type`, `context?` |
| `mnema_related` | Read | In-process BFS walk across `memory_edges`, `memory_doc_edges`, `memory_graph_edges` | `id`, `depth?`, `limit?` |
| `mnema_graph_query` | Read | Query edges matching a memory, doc slug, or `atlas:<repo>::<node>` ref | `entity`, `limit?` |
| `mnema_graph_edge` | Write | Create strictly separated `memory_doc_edges` or `memory_graph_edges` entry | `memory_id`, `doc_id?`, `atlas_ref?`, `relation?` |
| `mnema_capture` | Write | P4 quarantined capture queue (`enqueue`, `process`, `withdraw`) | `action`, `session_id?`, `role?`, `content?`, `max_items?`, `batch_id?`, `actor?` |
| `mnema_dream` | Write (Destructive) | Run/resume 7-phase Dream Cycle (`dry_run=false` admin-gated over MCP) | `dry_run?`, `max_slices?`, `resume_run_id?` |
| `mnema_stats` | Read | Store statistics, counts, backup freshness, and active policy config | *(none)* |

#### MCP Resources (4)

| URI | MIME Type | Description |
| --- | --- | --- |
| `mnema://stats` | `application/json` | Live counts, schema version, and configuration summary |
| `mnema://rooms` | `application/json` | All memory rooms, aliases, and live memory counts |
| `mnema://guide` | `text/markdown` | Active strategy, write-safety settings, tandem sources, and fencing guide |
| `mnema://health` | `application/json` | Readiness, access mode, embedder identity/dims, backup age, store identity hash |

MCP client configuration:

```json
{
  "mcpServers": {
    "mnema": {
      "command": "mnema-mcp",
      "args": ["--home", "~/.mnema"]
    }
  }
}
```

### HTTP Daemon (`mnema-serve`) & Read-Only Viewer (`mnema view`)

- **`mnema-serve` (`127.0.0.1:4190` default):**
  - Routes: `GET /health`, `GET /store`, `GET /stats`, `POST /remember`, `POST /recall`, `POST /link`, `GET /related`, `GET /memories`, `GET /rooms`, `POST /tandem/sync`, `POST /dream`, `GET /export`.
  - Security: loopback `HostGuard`, CORS disabled by default, dual-level SHA-256 Bearer auth (`admin_token_sha256` / `readonly_token_sha256`), pre-lock startup embedder warmup, and 2-permit `EmbedGate` semaphore returning `429 Too Many Requests` under burst overload without holding the store mutex during embedding.
- **`mnema view` (`127.0.0.1:4191` default):**
  - Strictly read-only: uses `MnemaStore::open_readonly` (zero writes, zero `store.lock`, zero embedder loading; works on `0o555` directories), accepts only `GET` and `HEAD`.
  - Security: 64-hex cryptographic launch token exchanged at `/auth?token=...` for an `HttpOnly; SameSite=Strict; Path=/` cookie verified via `ct_eq`, loopback `HostGuard`, fresh per-request CSP nonce (`script-src 'nonce-...'`), and pure DOM `createElement` / `textContent` rendering (zero `innerHTML`).

### Inside IronAdamant / Mem-Harness (Backend #12 -- Zero Overlap)

Mnema is **Mem-Harness Backend #12** (cross-project bitemporal semantic memory, rooms, documents, personal skills, and federated read-only tandem recall):

- **What Mnema owns:** `~/.mnema` persistent semantic memory, bitemporal history, permanent NFKC tombstones, rooms, hierarchical docs, personal `SKILL.md` lifecycle, P4 capture inbox, and read-only tandem indexing into `federated_refs`.
- **Zero-overlap guarantee:** Mnema NEVER mutates foreign Mem-Harness stores (`.swarmnotes`, `.libellus`, `.wikifier`, `.trammel`, `.adsertio`, `.atlas`) and NEVER duplicates single-repo symbol/AST analysis (`stele`, `wikifier`, `chisel`), task/ticket/plan state (`libellus`, `trammel`, `hub`), claim/evidence adjudication (`adsertio`, `probatio`), integrity seals (`sigillum`), or repo knowledge graphs (`atlas`). Tandem hits return authoritative `(source_store, canonical_ref, authoritative_tool)` pointers back to the owning tool.

### Install, Build, Lint & Test

Pre-built binaries (`mnema`, `mnema-mcp`, `mnema-serve`) for Linux, macOS, and Windows (x64 and arm64) with `SHA256SUMS` are published on the GitHub Releases page. Or build from source with Rust `1.83`:

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
```

Verified `v0.1.0` baseline: `119/119` tests passing (`96` unit + `8` adversarial real-corpus + `11` integration + `1` `velum_copy` SHA-256 stamp + `3` zero-dependency checks), `0` clippy warnings, `Cargo.lock == 1` package.

### Credits & Inspiration

Velum, Mnema, and Atlas draw architectural ideas, retrieval/memory/graph concepts, and production design inspiration from **[Uteke](https://github.com/codecoradev/uteke)** (`codecoradev/uteke`) and **[Graphify](https://github.com/Graphify-Labs/graphify)** (`Graphify-Labs/graphify`). Velum, Mnema, and Atlas are clean-room, zero-dependency, pure-`std` Rust implementations under the MIT licence.

### Licence

MIT. See [LICENSE](LICENSE).
