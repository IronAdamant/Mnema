//! Subcommand usage strings and option-boundary helpers for the `mnema` CLI (`C2-CB-6`).
//!
//! First principles: `-h`/`--help` before any `--` end-of-options marker must always print
//! usage and exit `0` without opening or mutating `MNEMA_HOME`, while unknown `--*` flags
//! before `--` must fail closed with exit code `2`.

/// Returns `true` when `args` contains `-h` or `--help` before an explicit `--` marker.
pub fn has_help_flag(args: &[String]) -> bool {
    for arg in args {
        if arg == "--" {
            return false;
        }
        if arg == "-h" || arg == "--help" {
            return true;
        }
    }
    false
}

/// Top-level `mnema` usage text.
pub fn usage_text() -> &'static str {
    "mnema -- zero-dependency bitemporal memory CLI (keyword and fuzzy-word recall)\n\n\
     USAGE:\n  \
       mnema [--home <dir>] [--project-config <toml>] <subcommand> [options]\n\n\
     SUBCOMMANDS:\n  \
       init               Initialize MNEMA_HOME with verbatim fail-closed mnema.toml\n  \
       remember           Store a new memory with optional atomic links\n  \
       recall             Keyword, vector, hybrid, fusion, and gated-fuzzy recall (reads sibling stores live)\n  \
       recall-sync        Presence-gated 3-query deduplicated recall sync (intent + git-diff + keywords)\n  \
       search             BM25 keyword search over memories and sibling stores\n  \
       link               Create memory, document, or Atlas graph edges\n  \
       related            BFS neighborhood walk across memory/doc/graph edges\n  \
       forget             Deprecate memory (with optional permanent NFKC tombstone)\n  \
       supersede          Atomically supersede an older memory with a newer one\n  \
       contradictions     List or undo contradiction edges\n  \
       conflicts          Read-only same-room conflict candidate cosine scan\n  \
       room               Manage rooms, segments, summaries, and consolidation\n  \
       doc                Manage hierarchical documents and Obsidian export\n  \
       skill              Manage personal skills, drafts, approval, and revert\n  \
       capture            Manage quarantined raw capture queue\n  \
       dream              Run or resume the sliced 7-phase Dream Cycle (--min-age-days N)\n  \
       tandem-sync        Read-only sync of Mem-Harness sibling stores\n  \
       export --full      Export full store to NDJSON\n  \
       import --full      Import full store from NDJSON\n  \
       backup             Write NDJSON backup and update last_backup_at_ms\n  \
       doctor             Verify config, WAL, vector .keys, backup age, tool_ledger\n  \
       ready --json       Emit JSON readiness report\n  \
       serve              Run warm HTTP daemon (mnema-serve)\n  \
       view               Run strictly read-only localhost web viewer\n  \
       mcp                Run MCP JSON-RPC 2.0 server over stdio (mnema-mcp)\n  \
       connect            Emit MCP client configuration snippet\n  \
       version            Show version and schema version\n  \
       help               Show this help message"
}

/// Per-subcommand usage text returned for `mnema <subcommand> --help` / `mnema help <subcommand>`.
pub fn subcommand_usage(cmd: &str) -> Option<&'static str> {
    let text = match cmd {
        "init" => {
            "Usage: mnema init [--json]\n\n\
             Initialize MNEMA_HOME with fail-closed mnema.toml, WAL, and vector keys sidecar."
        }
        "remember" => {
            "Usage: mnema remember [options] [--] <content...>\n\n\
             Options:\n  \
               --room <name>          Assign memory to a room\n  \
               --tag, --tags <csv>    Comma-separated tags\n  \
               --type <kind>          Memory type (fact|decision|preference|procedure|episodic|semantic)\n  \
               --importance <0..1>    Importance score\n  \
               --pinned               Pin memory against decay/pruning\n  \
               --author <name>        Author identifier\n  \
               --author-type <type>   Author type (user|agent|system)\n  \
               --source <ref>         Source reference\n  \
               --source-type <type>   Source type\n  \
               --trust-tier <tier>    Trust tier\n  \
               --valid-from <ms>      Bitemporal valid-from epoch ms\n  \
               --valid-until <ms>     Bitemporal valid-until epoch ms\n  \
               --external-ref <ref>   External reference URI/id\n  \
               --link <[type:]id>     Create an atomic edge to target memory\n  \
               --session <id>         Session identifier\n  \
               --json                 Emit JSON record"
        }
        "recall" => {
            "Usage: mnema recall [options] [--] <query...>\n\n\
             Options: --project-root <dir> --allow-home-root --strategy <vector|fusion|hybrid|bm25>\n  \
             --sources <csv> --project <slug> --room <name> --tag <csv> --limit <n> --fuzzy|--no-fuzzy\n  \
             --strict --strict-floor <f> --at <ts> --valid-at <ts> --diverse --salience <f> --recency <f>\n  \
             --graph-rerank --pack <bytes> --explain --enrich --session <id> --verbose --json"
        }
        "recall-sync" => {
            "Usage: mnema recall-sync [options] [--] [intent_text...]\n\n\
             Options: --workspace|--project-root <dir> --allow-home-root --text <str>\n  \
             --context <file> --keywords <csv> --room <name> --top-k <n> --verbose --json"
        }
        "search" => {
            "Usage: mnema search [recall-options] [--] <query...>\n\n\
             BM25 keyword search over memories and sibling stores (alias for `mnema recall --strategy bm25`)."
        }
        "link" => {
            "Usage: mnema link [options] [--] <source_id> <target_id>\n       \
             mnema link --doc <doc_id> [--relation <rel>] [--] <memory_id>\n       \
             mnema link --atlas <ref> [--relation <rel>] [--] <memory_id>\n\n\
             Options: --type|--edge-type <kind> --context <text> --doc <id> --atlas <ref> --relation <rel> --json"
        }
        "related" => {
            "Usage: mnema related [--depth <n>] [--limit <n>] [--json] [--] <memory_id>\n\n\
             BFS neighborhood walk across memory, document, and Atlas graph edges."
        }
        "forget" => {
            "Usage: mnema forget [--tombstone] [--reason <text>] [--actor <name>] [--json] [--] <id...>\n\n\
             Deprecate one or more memories (with optional permanent NFKC tombstone)."
        }
        "supersede" => {
            "Usage: mnema supersede [--reason <text>] [--json] [--] <new_id> <old_id>\n\n\
             Atomically supersede an older memory with a newer one."
        }
        "contradictions" => {
            "Usage: mnema contradictions [--since-seq <n>] [--undo <edge_id>] [--json]\n\n\
             List contradiction edges or undo a contradiction edge."
        }
        "conflicts" => {
            "Usage: mnema conflicts [--room <name>] [--threshold <f>] [--limit <n>] [--json]\n\n\
             Read-only same-room conflict candidate cosine scan."
        }
        "room" => {
            "Usage: mnema room <subcommand> [options]\n\n\
             Subcommands: create | list | rename | alias | unalias | describe | delete |\n  \
             link | memories | segments | summary | consolidate | tags"
        }
        "doc" => {
            "Usage: mnema doc <subcommand> [options]\n\n\
             Subcommands: upsert | get | list | search | similar | duplicates | delete | export-obsidian"
        }
        "skill" => {
            "Usage: mnema skill <subcommand> [options]\n\n\
             Subcommands: list | show | search | similar | propose | approve | revert"
        }
        "capture" => {
            "Usage: mnema capture <enqueue|process|withdraw> [options]\n\n\
             Subcommands:\n  \
               enqueue [--session <id>] [--role <role>] [--] <content...>\n  \
               process [--max <n>]\n  \
               withdraw [--actor <name>] [--] <batch_id>"
        }
        "dream" => {
            "Usage: mnema dream [--apply|--dry-run] [--max-slices <n>] [--min-age-days <n>] [--resume <run_id>] [--json]"
        }
        "tandem-sync" => {
            "Usage: mnema tandem-sync [--root <dir>] [--project-root <dir>] [--allow-home-root] [--json] [--] [roots...]"
        }
        "export" => "Usage: mnema export [--full] [--out|-o <path>]",
        "import" => {
            "Usage: mnema import [--full] [--file|-f <path>] [--dedup-content|--no-dedup-content] [--] [path]"
        }
        "backup" => "Usage: mnema backup [--out|-o <path>] [--json]",
        "doctor" => "Usage: mnema doctor [--json]",
        "ready" => {
            "Usage: mnema ready [--json] [--verbose] [--project-root <dir>] [--allow-home-root]"
        }
        "serve" => "Usage: mnema serve [--home <dir>] [--bind <addr>] [--version]",
        "view" => "Usage: mnema view [--bind <addr>]",
        "mcp" => {
            "Usage: mnema mcp [--home <dir>] [--project-config <toml>] [--read-only] [--version]"
        }
        "connect" => "Usage: mnema connect [--client <name>] [--read-only|--readonly]",
        _ => return None,
    };
    Some(text)
}
