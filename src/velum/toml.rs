//! Pure-`std` TOML 1.0 value model, deep-merge, path lookup, and untrusted project-key sanitizer.
//!
//! Supports standard tables (`[section]`, `[a.b]`), arrays of tables (`[[array_table]]`),
//! dotted keys, inline tables (`{ a = 1 }`), arrays, basic/literal/multiline strings,
//! decimal/hex/octal/binary integers, floats, booleans, and `#` comments with zero
//! external crates and zero `unsafe` code.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

pub(super) const MAX_NESTING_DEPTH: usize = 128;

pub(super) enum BuildValue {
    Scalar(TomlValue),
    Array(Vec<BuildValue>),
    Table(BuildTable),
}

impl BuildValue {
    pub(super) fn into_toml(self) -> TomlValue {
        match self {
            BuildValue::Scalar(v) => v,
            BuildValue::Array(items) => {
                TomlValue::Array(items.into_iter().map(BuildValue::into_toml).collect())
            }
            BuildValue::Table(tbl) => tbl.into_toml(),
        }
    }
}

#[derive(Default)]
pub(super) struct BuildTable {
    pub(super) entries: Vec<(String, BuildValue)>,
    index: HashMap<String, usize>,
}

impl BuildTable {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn get_index(&self, key: &str, probes: &mut usize) -> Option<usize> {
        *probes += 1;
        self.index.get(key).copied()
    }

    pub(super) fn contains_key(&self, key: &str, probes: &mut usize) -> bool {
        *probes += 1;
        self.index.contains_key(key)
    }

    pub(super) fn insert(&mut self, key: String, val: BuildValue) -> usize {
        let idx = self.entries.len();
        self.index.insert(key.clone(), idx);
        self.entries.push((key, val));
        idx
    }

    pub(super) fn into_toml(self) -> TomlValue {
        TomlValue::Table(
            self.entries
                .into_iter()
                .map(|(k, v)| (k, v.into_toml()))
                .collect(),
        )
    }
}

pub(super) fn insert_nested_inline(
    entries: &mut BuildTable,
    keys: &[String],
    val: BuildValue,
    depth: usize,
    line: usize,
    probes: &mut usize,
) -> Result<(), TomlError> {
    if depth.saturating_add(keys.len()) > MAX_NESTING_DEPTH {
        return Err(TomlError::new("maximum nesting depth exceeded", line));
    }
    let mut cur = entries;
    let last_i = keys.len() - 1;
    for (i, seg) in keys.iter().enumerate() {
        if i < last_i {
            if let Some(pos) = cur.get_index(seg, probes) {
                match &mut cur.entries[pos].1 {
                    BuildValue::Table(sub) => cur = sub,
                    _ => {
                        return Err(TomlError::new(
                            format!("duplicate/non-table key '{seg}' in inline table"),
                            line,
                        ));
                    }
                }
            } else {
                let pos = cur.insert(seg.clone(), BuildValue::Table(BuildTable::new()));
                cur = match &mut cur.entries[pos].1 {
                    BuildValue::Table(sub) => sub,
                    _ => unreachable!(),
                };
            }
        } else {
            if cur.contains_key(seg, probes) {
                return Err(TomlError::new(
                    format!("duplicate key '{seg}' in inline table"),
                    line,
                ));
            }
            cur.insert(seg.clone(), val);
            break;
        }
    }
    Ok(())
}

/// Keys stripped from untrusted project-local TOML configuration files.
pub const UNTRUSTED_PROJECT_KEYS: &[&str] = &[
    "write",
    "import",
    "recall_boost",
    "write_policy",
    "admin_policy",
    "server",
    "auth",
    "privacy",
    "hooks",
    "upgrade",
    "models",
    "embedder_url",
    "llm_api_key",
    "database_url",
    "allow_mcp_dream_apply",
    "allow_mcp_bulk_delete",
];

/// A parsed TOML value with order-preserving tables.
#[derive(Debug, Clone, PartialEq)]
pub enum TomlValue {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Array(Vec<TomlValue>),
    Table(Vec<(String, TomlValue)>),
}

/// Error returned when parsing invalid TOML.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TomlError {
    pub message: String,
    pub line: usize,
}

impl TomlError {
    pub(super) fn new(message: impl Into<String>, line: usize) -> Self {
        Self {
            message: message.into(),
            line,
        }
    }
}

impl fmt::Display for TomlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TOML parse error at line {}: {}",
            self.line, self.message
        )
    }
}

impl Error for TomlError {}

impl TomlValue {
    /// Return inner `&str` if `TomlValue::Str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            TomlValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Return inner `i64` if `TomlValue::Int`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            TomlValue::Int(n) => Some(*n),
            _ => None,
        }
    }

    /// Return numeric value as `f64` if `TomlValue::Float` or `TomlValue::Int`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            TomlValue::Float(f) => Some(*f),
            TomlValue::Int(n) => Some(*n as f64),
            _ => None,
        }
    }

    /// Return inner `bool` if `TomlValue::Bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            TomlValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Return inner slice if `TomlValue::Array`.
    pub fn as_array(&self) -> Option<&[TomlValue]> {
        match self {
            TomlValue::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Return inner key-value slice if `TomlValue::Table`.
    pub fn as_table(&self) -> Option<&[(String, TomlValue)]> {
        match self {
            TomlValue::Table(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    /// Look up key `k` in a `TomlValue::Table`.
    pub fn get(&self, k: &str) -> Option<&TomlValue> {
        match self {
            TomlValue::Table(entries) => entries.iter().find(|(ek, _)| ek == k).map(|(_, v)| v),
            _ => None,
        }
    }
}

/// Parse a TOML document into a root `TomlValue::Table`.
pub fn parse(input: &str) -> Result<TomlValue, TomlError> {
    super::toml_parse::parse_document(input)
}

/// Recursively merge `overlay` onto `base`.
///
/// Tables are merged key-by-key preserving existing key order; all other values
/// (including arrays and scalars) in `overlay` replace the corresponding entry in `base`.
pub fn deep_merge(base: &mut TomlValue, overlay: &TomlValue) {
    match (base, overlay) {
        (TomlValue::Table(base_entries), TomlValue::Table(overlay_entries)) => {
            let mut index: HashMap<String, usize> = base_entries
                .iter()
                .enumerate()
                .map(|(i, (k, _))| (k.clone(), i))
                .collect();
            for (k, v) in overlay_entries {
                if let Some(&idx) = index.get(k) {
                    deep_merge(&mut base_entries[idx].1, v);
                } else {
                    let idx = base_entries.len();
                    index.insert(k.clone(), idx);
                    base_entries.push((k.clone(), v.clone()));
                }
            }
        }
        (target, replacement) => {
            *target = replacement.clone();
        }
    }
}

/// Recursively remove all keys listed in [`UNTRUSTED_PROJECT_KEYS`] from `table`
/// (including nested subtables and arrays of tables) and return the dotted paths stripped.
pub fn strip_untrusted_project_keys(table: &mut TomlValue) -> Vec<String> {
    let mut stripped = Vec::new();
    strip_recursive(table, "", &mut stripped);
    stripped
}

fn strip_recursive(val: &mut TomlValue, prefix: &str, stripped: &mut Vec<String>) {
    match val {
        TomlValue::Table(entries) => {
            let mut kept = Vec::with_capacity(entries.len());
            for (k, mut v) in entries.drain(..) {
                let full_path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                if UNTRUSTED_PROJECT_KEYS.contains(&k.as_str()) {
                    stripped.push(full_path);
                } else {
                    strip_recursive(&mut v, &full_path, stripped);
                    kept.push((k, v));
                }
            }
            *entries = kept;
        }
        TomlValue::Array(items) => {
            for (idx, item) in items.iter_mut().enumerate() {
                let item_prefix = if prefix.is_empty() {
                    format!("[{idx}]")
                } else {
                    format!("{prefix}[{idx}]")
                };
                strip_recursive(item, &item_prefix, stripped);
            }
        }
        _ => {}
    }
}

/// Resolve a dot-separated path (e.g. `"server.bind"` or `"items.0.name"`) against `root`.
pub fn get_path<'a>(root: &'a TomlValue, path: &str) -> Option<&'a TomlValue> {
    if path.is_empty() {
        return Some(root);
    }
    let mut cur = root;
    for segment in path.split('.') {
        match cur {
            TomlValue::Table(_) => {
                cur = cur.get(segment)?;
            }
            TomlValue::Array(items) => {
                let idx = segment.parse::<usize>().ok()?;
                cur = items.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

#[cfg(test)]
mod tests {
    use super::super::toml_parse::parse_document_with_probes;
    use super::*;

    #[test]
    fn toml_key_insertion_is_linear_in_key_count() {
        let build_doc = |count: usize| -> String {
            let mut doc = String::with_capacity(count * 12);
            for i in 0..count {
                doc.push_str(&format!("k{i} = {i}\n"));
            }
            doc
        };
        let measure = |count: usize| -> usize {
            let doc = build_doc(count);
            let (parsed, probes) =
                parse_document_with_probes(&doc).expect("parse linear TOML keys");
            assert_eq!(parsed.as_table().map(|t| t.len()), Some(count));
            probes
        };

        let n = 500usize;
        let steps_n = measure(n);
        let steps_4n = measure(4 * n);
        assert!(
            steps_4n <= steps_n.saturating_mul(5),
            "TOML key lookup must scale linearly (steps_n={steps_n}, steps_4n={steps_4n})"
        );
        assert!(
            steps_4n <= 4 * n * 4,
            "TOML key lookup work per key must be O(1) (steps_4n={steps_4n})"
        );

        let measure_tables = |count: usize| -> usize {
            let mut doc = String::with_capacity(count * 16);
            for i in 0..count {
                doc.push_str(&format!("[s{i}]\nv = {i}\n"));
            }
            let (parsed, probes) =
                parse_document_with_probes(&doc).expect("parse many TOML tables");
            assert_eq!(parsed.as_table().map(|t| t.len()), Some(count));
            probes
        };
        let t_n = measure_tables(n);
        let t_4n = measure_tables(4 * n);
        assert!(
            t_4n <= t_n.saturating_mul(5),
            "TOML table lookups must scale linearly (t_n={t_n}, t_4n={t_4n})"
        );

        let measure_inline = |count: usize| -> usize {
            let mut doc = String::from("tbl = { ");
            for i in 0..count {
                if i > 0 {
                    doc.push_str(", ");
                }
                doc.push_str(&format!("k{i} = {i}"));
            }
            doc.push_str(" }\n");
            let (parsed, probes) =
                parse_document_with_probes(&doc).expect("parse large inline TOML table");
            assert_eq!(
                parsed
                    .get("tbl")
                    .and_then(TomlValue::as_table)
                    .map(|t| t.len()),
                Some(count)
            );
            probes
        };
        let i_n = measure_inline(n);
        let i_4n = measure_inline(4 * n);
        assert!(
            i_4n <= i_n.saturating_mul(5),
            "TOML inline table lookups must scale linearly (i_n={i_n}, i_4n={i_4n})"
        );
    }
}
