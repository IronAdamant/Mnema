//! Built-in conceptual synonym groups and user-configurable `[synonyms]` TOML loader.
//!
//! Separated from [`crate::synonyms`] so the static lexicon table and configuration
//! parser stay compact, auditable, and strictly under 500 executable lines.

use std::collections::BTreeMap;
use std::path::Path;

use crate::velum::crypto::{hex_encode, Sha256};
use crate::velum::toml::{parse as parse_toml, TomlValue};

/// Built-in bidirectional domain synonym groups covering engineering, security, systems,
/// database, AI harness, and biomedical/vision vocabulary.
pub const BUILTIN_SYNONYM_GROUPS: &[&[&str]] = &[
    &[
        "eyelid gap",
        "palpebral fissure",
        "eyelid aperture",
        "lid fissure",
        "interpalpebral",
    ],
    &[
        "request smuggling",
        "chunked u64 overflow",
        "http desync",
        "transfer encoding smuggling",
        "chunk size overflow",
        "cl te smuggling",
        "te cl smuggling",
    ],
    &[
        "deadlock",
        "lock order inversion",
        "circular lock wait",
        "mutex cycle",
        "livelock",
        "lock ordering",
    ],
    &[
        "memory leak",
        "oom",
        "out of memory",
        "unbounded growth",
        "rss growth",
        "arena leak",
        "heap exhaustion",
    ],
    &[
        "use after free",
        "uaf",
        "dangling pointer",
        "stale pointer",
        "freed memory",
    ],
    &[
        "race condition",
        "data race",
        "toctou",
        "concurrent mutation",
        "tsan",
        "thread sanitizer",
    ],
    &[
        "sql injection",
        "sqli",
        "unsanitized query",
        "parameterized query bypass",
    ],
    &[
        "ssrf",
        "server side request forgery",
        "metadata endpoint",
        "dns rebinding",
        "ip pinning",
    ],
    &[
        "path traversal",
        "directory traversal",
        "symlink escape",
        "zip slip",
        "dot dot slash",
    ],
    &[
        "prompt injection",
        "indirect injection",
        "stored data breakout",
        "instruction smuggling",
    ],
    &[
        "buffer overflow",
        "out of bounds",
        "oob write",
        "heap overflow",
        "stack smashing",
        "integer overflow",
    ],
    &[
        "connection pool",
        "pool exhaustion",
        "db pool",
        "pgbouncer",
        "connection limit",
    ],
    &[
        "wal",
        "write ahead log",
        "crash recovery",
        "torn write",
        "durability log",
        "fsync",
    ],
    &[
        "cache invalidation",
        "stale cache",
        "cache coherence",
        "cache poisoning",
        "ttl expiry",
    ],
    &[
        "rate limit",
        "token bucket",
        "leaky bucket",
        "throttling",
        "backpressure",
    ],
    &[
        "authentication",
        "authn",
        "bearer token",
        "jwt",
        "session cookie",
        "oauth",
    ],
    &[
        "authorization",
        "authz",
        "rbac",
        "acl",
        "permission check",
        "privilege escalation",
    ],
    &[
        "garbage collection",
        "gc pause",
        "stop the world",
        "latency spike",
        "tail latency",
    ],
    &[
        "compaction",
        "context compaction",
        "memory pruning",
        "context overflow",
        "truncation",
    ],
    &[
        "sharding",
        "partitioning",
        "consistent hashing",
        "rebalancing",
    ],
    &[
        "serialization",
        "deserialization",
        "marshalling",
        "wire format",
        "codec",
        "framing",
    ],
    &[
        "flaky test",
        "nondeterministic test",
        "heisenbug",
        "race flake",
    ],
    &[
        "symlink",
        "hardlink",
        "junction",
        "ntfs ads",
        "alternate data stream",
        "short name",
    ],
    &[
        "rollback",
        "revert",
        "atomic commit",
        "two phase commit",
        "worktree restore",
    ],
    &[
        "constant time",
        "timing side channel",
        "hmac",
        "signature verification",
    ],
    &[
        "embedding",
        "vector search",
        "cosine similarity",
        "nearest neighbor",
        "hnsw",
    ],
];

/// Normalize a synonym phrase to lowercase alphanumeric words separated by single spaces.
pub fn normalize_phrase(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_ws = true;
    for ch in raw.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_ws = false;
        } else if !prev_ws {
            out.push(' ');
            prev_ws = true;
        }
    }
    out.trim().to_string()
}

/// User-configurable synonym groups and bidirectional aliases.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SynonymConfig {
    /// Disable built-in groups when explicitly requested (`disable_builtins = true`).
    pub disable_builtins: bool,
    /// Bidirectional synonym groups (each inner list contains equivalent phrases/terms).
    pub groups: Vec<Vec<String>>,
    /// Key-to-synonyms mapping (merged bidirectionally into synonym groups).
    pub aliases: BTreeMap<String, Vec<String>>,
}

impl SynonymConfig {
    /// Parse an optional `[synonyms]` table from a parsed TOML document.
    pub fn parse_from_toml(root: &TomlValue) -> Result<Self, String> {
        let Some(tbl) = root.get("synonyms") else {
            return Ok(Self::default());
        };
        if tbl.as_table().is_none() {
            return Err("[synonyms] must be a TOML table".to_string());
        }
        Self::parse_table(tbl)
    }

    /// Load optional `<home_dir>/synonyms.toml` strictly read-only. Missing file yields default.
    pub fn load_optional_file(home_dir: &Path) -> Self {
        let path = home_dir.join("synonyms.toml");
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        let Ok(parsed) = parse_toml(&raw) else {
            return Self::default();
        };
        if parsed.get("synonyms").is_some() {
            Self::parse_from_toml(&parsed).unwrap_or_default()
        } else {
            Self::parse_table(&parsed).unwrap_or_default()
        }
    }

    /// Merge another [`SynonymConfig`] into `self`.
    pub fn merge_from(&mut self, other: &Self) {
        if other.disable_builtins {
            self.disable_builtins = true;
        }
        self.groups.extend(other.groups.iter().cloned());
        for (k, vals) in &other.aliases {
            let entry = self.aliases.entry(k.clone()).or_default();
            for v in vals {
                if !entry.iter().any(|e| e.eq_ignore_ascii_case(v)) {
                    entry.push(v.clone());
                }
            }
        }
    }

    /// Stable SHA-256 fingerprint for `RecallCache` invalidation.
    pub fn fingerprint(&self) -> String {
        let mut h = Sha256::new();
        h.update(&[u8::from(self.disable_builtins)]);
        for grp in &self.groups {
            for item in grp {
                h.update(item.as_bytes());
                h.update(b"\x1f");
            }
            h.update(b"\x1e");
        }
        for (k, vals) in &self.aliases {
            h.update(k.as_bytes());
            h.update(b"=");
            for v in vals {
                h.update(v.as_bytes());
                h.update(b",");
            }
            h.update(b"\n");
        }
        hex_encode(&h.finalize())
    }

    fn parse_table(tbl: &TomlValue) -> Result<Self, String> {
        let mut cfg = Self::default();
        if let Some(v) = tbl.get("disable_builtins") {
            cfg.disable_builtins = v
                .as_bool()
                .ok_or_else(|| "synonyms.disable_builtins must be a boolean".to_string())?;
        }
        if let Some(v) = tbl.get("groups") {
            let arr = v
                .as_array()
                .ok_or_else(|| "synonyms.groups must be an array of string arrays".to_string())?;
            for item in arr {
                let inner = item.as_array().ok_or_else(|| {
                    "each entry in synonyms.groups must be an array of strings".to_string()
                })?;
                let mut grp = Vec::with_capacity(inner.len());
                for s_val in inner {
                    let s = s_val.as_str().ok_or_else(|| {
                        "synonyms.groups elements must all be strings".to_string()
                    })?;
                    let norm = normalize_phrase(s);
                    if !norm.is_empty() {
                        grp.push(norm);
                    }
                }
                if grp.len() >= 2 {
                    cfg.groups.push(grp);
                }
            }
        }
        if let Some(v) = tbl.get("aliases") {
            let entries = v
                .as_table()
                .ok_or_else(|| "synonyms.aliases must be a table".to_string())?;
            for (k, val) in entries {
                let key_norm = normalize_phrase(k);
                if key_norm.is_empty() {
                    continue;
                }
                let mut targets = Vec::new();
                if let Some(s) = val.as_str() {
                    let norm = normalize_phrase(s);
                    if !norm.is_empty() {
                        targets.push(norm);
                    }
                } else if let Some(arr) = val.as_array() {
                    for elem in arr {
                        let s = elem.as_str().ok_or_else(|| {
                            format!("synonyms.aliases.{k} elements must be strings")
                        })?;
                        let norm = normalize_phrase(s);
                        if !norm.is_empty() {
                            targets.push(norm);
                        }
                    }
                } else {
                    return Err(format!(
                        "synonyms.aliases.{k} must be a string or array of strings"
                    ));
                }
                if !targets.is_empty() {
                    cfg.aliases.insert(key_norm, targets);
                }
            }
        }
        Ok(cfg)
    }
}
