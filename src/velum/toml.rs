//! Pure-`std` TOML 1.0 parser, deep-merge, path lookup, and untrusted project-key sanitizer.
//!
//! Supports standard tables (`[section]`, `[a.b]`), arrays of tables (`[[array_table]]`),
//! dotted keys, inline tables (`{ a = 1 }`), arrays, basic/literal/multiline strings,
//! decimal/hex/octal/binary integers, floats, booleans, and `#` comments with zero
//! external crates and zero `unsafe` code.

use std::collections::HashSet;
use std::error::Error;
use std::fmt;

/// Maximum permitted nesting depth for arrays and inline tables.
const MAX_NESTING_DEPTH: usize = 128;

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
    fn new(message: impl Into<String>, line: usize) -> Self {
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
    let mut parser = Parser::new(input);
    parser.parse_document()
}

/// Recursively merge `overlay` onto `base`.
///
/// Tables are merged key-by-key preserving existing key order; all other values
/// (including arrays and scalars) in `overlay` replace the corresponding entry in `base`.
pub fn deep_merge(base: &mut TomlValue, overlay: &TomlValue) {
    match (base, overlay) {
        (TomlValue::Table(base_entries), TomlValue::Table(overlay_entries)) => {
            for (k, v) in overlay_entries {
                if let Some((_, existing)) = base_entries.iter_mut().find(|(bk, _)| bk == k) {
                    deep_merge(existing, v);
                } else {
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

type PathStep = (String, Option<usize>);

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    root: Vec<(String, TomlValue)>,
    current_table: Vec<PathStep>,
    explicit_tables: HashSet<Vec<PathStep>>,
    frozen_inline_tables: HashSet<Vec<PathStep>>,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            root: Vec::new(),
            current_table: Vec::new(),
            explicit_tables: HashSet::new(),
            frozen_inline_tables: HashSet::new(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    fn skip_inline_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }

    fn skip_comment(&mut self) {
        if self.peek() == Some(b'#') {
            while let Some(b) = self.peek() {
                if b == b'\n' || b == b'\r' {
                    break;
                }
                self.pos += 1;
            }
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r') => self.pos += 1,
                Some(b'\n') => {
                    self.pos += 1;
                    self.line += 1;
                }
                Some(b'#') => self.skip_comment(),
                _ => break,
            }
        }
    }

    fn expect_eol_or_eof(&mut self) -> Result<(), TomlError> {
        self.skip_inline_ws();
        self.skip_comment();
        match self.peek() {
            None => Ok(()),
            Some(b'\n') => {
                self.pos += 1;
                self.line += 1;
                Ok(())
            }
            Some(b'\r') => {
                self.pos += 1;
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
                self.line += 1;
                Ok(())
            }
            Some(b) => Err(TomlError::new(
                format!("unexpected trailing character '{}'", b as char),
                self.line,
            )),
        }
    }

    fn parse_document(&mut self) -> Result<TomlValue, TomlError> {
        loop {
            self.skip_ws_and_comments();
            let Some(b) = self.peek() else {
                break;
            };
            if b == b'[' {
                if self.peek_at(1) == Some(b'[') {
                    self.parse_array_table_header()?;
                } else {
                    self.parse_table_header()?;
                }
            } else {
                self.parse_key_value_statement()?;
            }
        }
        Ok(TomlValue::Table(std::mem::take(&mut self.root)))
    }

    fn parse_table_header(&mut self) -> Result<(), TomlError> {
        let start_line = self.line;
        self.pos += 1; // '['
        self.skip_inline_ws();
        let keys = self.parse_dotted_key()?;
        self.skip_inline_ws();
        if self.peek() != Some(b']') {
            return Err(TomlError::new(
                "expected ']' to close table header",
                self.line,
            ));
        }
        self.pos += 1;
        self.expect_eol_or_eof()?;

        let resolved = self.ensure_table_path(&keys, start_line)?;
        if self.explicit_tables.contains(&resolved) || self.frozen_inline_tables.contains(&resolved)
        {
            return Err(TomlError::new(
                format!("duplicate table definition [{}]", keys.join(".")),
                start_line,
            ));
        }
        self.explicit_tables.insert(resolved.clone());
        self.current_table = resolved;
        Ok(())
    }

    fn parse_array_table_header(&mut self) -> Result<(), TomlError> {
        let start_line = self.line;
        self.pos += 2; // '[['
        self.skip_inline_ws();
        let keys = self.parse_dotted_key()?;
        self.skip_inline_ws();
        if self.peek() != Some(b']') || self.peek_at(1) != Some(b']') {
            return Err(TomlError::new(
                "expected ']]' to close array-of-tables header",
                self.line,
            ));
        }
        self.pos += 2;
        self.expect_eol_or_eof()?;

        let resolved = self.push_array_table(&keys, start_line)?;
        self.current_table = resolved;
        Ok(())
    }

    fn parse_key_value_statement(&mut self) -> Result<(), TomlError> {
        let start_line = self.line;
        let keys = self.parse_dotted_key()?;
        self.skip_inline_ws();
        if self.peek() != Some(b'=') {
            return Err(TomlError::new("expected '=' after key", self.line));
        }
        self.pos += 1;
        self.skip_inline_ws();
        let value = self.parse_value(0)?;
        let is_inline_table = matches!(value, TomlValue::Table(_));
        self.expect_eol_or_eof()?;

        let base_path = self.current_table.clone();
        let full_path = self.insert_into_table(&base_path, &keys, value, start_line)?;
        if is_inline_table {
            self.frozen_inline_tables.insert(full_path);
        }
        Ok(())
    }

    fn ensure_table_path(
        &mut self,
        keys: &[String],
        line: usize,
    ) -> Result<Vec<PathStep>, TomlError> {
        let mut resolved = Vec::with_capacity(keys.len());
        let mut cur = &mut self.root;
        for (idx, seg) in keys.iter().enumerate() {
            let is_last = idx + 1 == keys.len();
            if let Some(pos) = cur.iter().position(|(k, _)| k == seg) {
                match &mut cur[pos].1 {
                    TomlValue::Table(sub) => {
                        resolved.push((seg.clone(), None));
                        if self.frozen_inline_tables.contains(&resolved) {
                            return Err(TomlError::new(
                                format!("cannot extend inline table '{seg}'"),
                                line,
                            ));
                        }
                        cur = sub;
                    }
                    TomlValue::Array(arr) if !is_last => {
                        let last_idx = arr.len().checked_sub(1).ok_or_else(|| {
                            TomlError::new(format!("empty array table '{seg}'"), line)
                        })?;
                        match &mut arr[last_idx] {
                            TomlValue::Table(sub) => {
                                resolved.push((seg.clone(), Some(last_idx)));
                                cur = sub;
                            }
                            _ => {
                                return Err(TomlError::new(
                                    format!("key '{seg}' is not a table"),
                                    line,
                                ));
                            }
                        }
                    }
                    _ => {
                        return Err(TomlError::new(
                            format!("cannot redefine key '{seg}' as a table"),
                            line,
                        ));
                    }
                }
            } else {
                cur.push((seg.clone(), TomlValue::Table(Vec::new())));
                let last = cur.len() - 1;
                resolved.push((seg.clone(), None));
                cur = match &mut cur[last].1 {
                    TomlValue::Table(sub) => sub,
                    _ => unreachable!(),
                };
            }
        }
        Ok(resolved)
    }

    fn push_array_table(
        &mut self,
        keys: &[String],
        line: usize,
    ) -> Result<Vec<PathStep>, TomlError> {
        let mut resolved = Vec::with_capacity(keys.len());
        let mut cur = &mut self.root;
        let last_i = keys.len() - 1;
        for (idx, seg) in keys.iter().enumerate() {
            if idx < last_i {
                if let Some(pos) = cur.iter().position(|(k, _)| k == seg) {
                    match &mut cur[pos].1 {
                        TomlValue::Table(sub) => {
                            resolved.push((seg.clone(), None));
                            cur = sub;
                        }
                        TomlValue::Array(arr) => {
                            let elem_idx = arr.len().checked_sub(1).ok_or_else(|| {
                                TomlError::new(format!("empty array table '{seg}'"), line)
                            })?;
                            match &mut arr[elem_idx] {
                                TomlValue::Table(sub) => {
                                    resolved.push((seg.clone(), Some(elem_idx)));
                                    cur = sub;
                                }
                                _ => {
                                    return Err(TomlError::new(
                                        format!("key '{seg}' is not a table array"),
                                        line,
                                    ));
                                }
                            }
                        }
                        _ => {
                            return Err(TomlError::new(
                                format!("key '{seg}' is not a table"),
                                line,
                            ));
                        }
                    }
                } else {
                    cur.push((seg.clone(), TomlValue::Table(Vec::new())));
                    let pos = cur.len() - 1;
                    resolved.push((seg.clone(), None));
                    cur = match &mut cur[pos].1 {
                        TomlValue::Table(sub) => sub,
                        _ => unreachable!(),
                    };
                }
            } else if let Some(pos) = cur.iter().position(|(k, _)| k == seg) {
                match &mut cur[pos].1 {
                    TomlValue::Array(arr) => {
                        let new_idx = arr.len();
                        arr.push(TomlValue::Table(Vec::new()));
                        resolved.push((seg.clone(), Some(new_idx)));
                    }
                    _ => {
                        return Err(TomlError::new(
                            format!("cannot redefine key '{seg}' as array of tables"),
                            line,
                        ));
                    }
                }
            } else {
                cur.push((
                    seg.clone(),
                    TomlValue::Array(vec![TomlValue::Table(Vec::new())]),
                ));
                resolved.push((seg.clone(), Some(0)));
            }
        }
        Ok(resolved)
    }

    fn insert_into_table(
        &mut self,
        base_path: &[PathStep],
        keys: &[String],
        value: TomlValue,
        line: usize,
    ) -> Result<Vec<PathStep>, TomlError> {
        let mut cur = &mut self.root;
        let mut full_path = Vec::with_capacity(base_path.len() + keys.len());
        for (seg, arr_idx) in base_path {
            full_path.push((seg.clone(), *arr_idx));
            let pos = cur
                .iter()
                .position(|(k, _)| k == seg)
                .ok_or_else(|| TomlError::new("internal table path missing", line))?;
            match (&mut cur[pos].1, arr_idx) {
                (TomlValue::Table(sub), None) => cur = sub,
                (TomlValue::Array(arr), Some(idx)) => match &mut arr[*idx] {
                    TomlValue::Table(sub) => cur = sub,
                    _ => return Err(TomlError::new("expected table in array", line)),
                },
                _ => return Err(TomlError::new("table path type mismatch", line)),
            }
        }

        let last_i = keys.len() - 1;
        for (idx, seg) in keys.iter().enumerate() {
            full_path.push((seg.clone(), None));
            if idx < last_i {
                if self.frozen_inline_tables.contains(&full_path) {
                    return Err(TomlError::new(
                        format!("cannot modify inline table '{seg}'"),
                        line,
                    ));
                }
                if let Some(pos) = cur.iter().position(|(k, _)| k == seg) {
                    match &mut cur[pos].1 {
                        TomlValue::Table(sub) => cur = sub,
                        _ => {
                            return Err(TomlError::new(
                                format!("dotted key segment '{seg}' is not a table"),
                                line,
                            ));
                        }
                    }
                } else {
                    cur.push((seg.clone(), TomlValue::Table(Vec::new())));
                    let pos = cur.len() - 1;
                    cur = match &mut cur[pos].1 {
                        TomlValue::Table(sub) => sub,
                        _ => unreachable!(),
                    };
                }
            } else {
                if cur.iter().any(|(k, _)| k == seg) {
                    return Err(TomlError::new(format!("duplicate key '{seg}'"), line));
                }
                cur.push((seg.clone(), value));
                break;
            }
        }
        Ok(full_path)
    }

    fn parse_dotted_key(&mut self) -> Result<Vec<String>, TomlError> {
        let mut keys = Vec::new();
        keys.push(self.parse_single_key()?);
        loop {
            self.skip_inline_ws();
            if self.peek() == Some(b'.') {
                self.pos += 1;
                self.skip_inline_ws();
                keys.push(self.parse_single_key()?);
            } else {
                break;
            }
        }
        Ok(keys)
    }

    fn parse_single_key(&mut self) -> Result<String, TomlError> {
        match self.peek() {
            Some(b'"') => self.parse_basic_string(),
            Some(b'\'') => self.parse_literal_string(),
            Some(_) => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    return Err(TomlError::new("expected key", self.line));
                }
                Ok(self.src[start..self.pos].to_string())
            }
            None => Err(TomlError::new(
                "unexpected end of input expecting key",
                self.line,
            )),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<TomlValue, TomlError> {
        if depth >= MAX_NESTING_DEPTH {
            return Err(TomlError::new("maximum nesting depth exceeded", self.line));
        }
        let Some(b) = self.peek() else {
            return Err(TomlError::new("expected value", self.line));
        };
        match b {
            b'"' => {
                if self.peek_at(1) == Some(b'"') && self.peek_at(2) == Some(b'"') {
                    self.parse_multiline_basic_string().map(TomlValue::Str)
                } else {
                    self.parse_basic_string().map(TomlValue::Str)
                }
            }
            b'\'' => {
                if self.peek_at(1) == Some(b'\'') && self.peek_at(2) == Some(b'\'') {
                    self.parse_multiline_literal_string().map(TomlValue::Str)
                } else {
                    self.parse_literal_string().map(TomlValue::Str)
                }
            }
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_inline_table(depth + 1),
            b't' | b'f' => self.parse_bool(),
            b'+' | b'-' | b'0'..=b'9' | b'i' | b'n' => self.parse_number(),
            _ => Err(TomlError::new(
                format!("unexpected character '{}' in value", b as char),
                self.line,
            )),
        }
    }

    fn parse_bool(&mut self) -> Result<TomlValue, TomlError> {
        let start_line = self.line;
        if self.starts_with(b"true") && self.is_token_boundary(4) {
            self.pos += 4;
            Ok(TomlValue::Bool(true))
        } else if self.starts_with(b"false") && self.is_token_boundary(5) {
            self.pos += 5;
            Ok(TomlValue::Bool(false))
        } else {
            Err(TomlError::new("invalid boolean literal", start_line))
        }
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.bytes.len().saturating_sub(self.pos) >= pat.len()
            && &self.bytes[self.pos..self.pos + pat.len()] == pat
    }

    fn is_token_boundary(&self, len: usize) -> bool {
        matches!(
            self.bytes.get(self.pos + len),
            None | Some(b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'#')
        )
    }

    fn parse_basic_string(&mut self) -> Result<String, TomlError> {
        let start_line = self.line;
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let ch = self.parse_escape_char()?;
                    out.push(ch);
                }
                b'\n' | b'\r' => {
                    return Err(TomlError::new(
                        "unterminated basic string before newline",
                        start_line,
                    ));
                }
                c if c < 0x20 && c != b'\t' => {
                    return Err(TomlError::new(
                        "unescaped control character in basic string",
                        self.line,
                    ));
                }
                _ => {
                    let ch = self.next_utf8_char()?;
                    out.push(ch);
                }
            }
        }
        Err(TomlError::new("unterminated basic string", start_line))
    }

    fn parse_multiline_basic_string(&mut self) -> Result<String, TomlError> {
        let start_line = self.line;
        self.pos += 3; // '"""'
                       // Trim an immediate newline after opening delimiter.
        if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
            self.pos += 2;
            self.line += 1;
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
            self.line += 1;
        }
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            if self.peek() == Some(b'"')
                && self.peek_at(1) == Some(b'"')
                && self.peek_at(2) == Some(b'"')
            {
                let mut quote_run = 0usize;
                while self.peek_at(quote_run) == Some(b'"') {
                    quote_run += 1;
                }
                if quote_run > 5 {
                    return Err(TomlError::new(
                        "too many consecutive quotes in multiline basic string",
                        self.line,
                    ));
                }
                for _ in 0..(quote_run - 3) {
                    out.push('"');
                }
                self.pos += quote_run;
                return Ok(out);
            }
            if self.peek() == Some(b'\\') {
                self.pos += 1;
                // Line-ending backslash trims whitespace and newlines.
                let mut look = self.pos;
                while matches!(self.bytes.get(look), Some(b' ' | b'\t')) {
                    look += 1;
                }
                if matches!(self.bytes.get(look), Some(b'\n' | b'\r')) {
                    self.pos = look;
                    while let Some(ws) = self.peek() {
                        match ws {
                            b' ' | b'\t' | b'\r' => self.pos += 1,
                            b'\n' => {
                                self.pos += 1;
                                self.line += 1;
                            }
                            _ => break,
                        }
                    }
                    continue;
                }
                let ch = self.parse_escape_char()?;
                out.push(ch);
                continue;
            }
            if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
                self.pos += 2;
                self.line += 1;
                out.push('\n');
                continue;
            }
            let ch = self.next_utf8_char()?;
            if ch == '\n' {
                self.line += 1;
            } else if (ch as u32) < 0x20 && ch != '\t' {
                return Err(TomlError::new(
                    "control character in multiline basic string",
                    self.line,
                ));
            }
            out.push(ch);
        }
        Err(TomlError::new(
            "unterminated multiline basic string",
            start_line,
        ))
    }

    fn parse_literal_string(&mut self) -> Result<String, TomlError> {
        let start_line = self.line;
        self.pos += 1; // opening '\''
        let start = self.pos;
        while let Some(b) = self.peek() {
            match b {
                b'\'' => {
                    let s = self.src[start..self.pos].to_string();
                    self.pos += 1;
                    return Ok(s);
                }
                b'\n' | b'\r' => {
                    return Err(TomlError::new(
                        "unterminated literal string before newline",
                        start_line,
                    ));
                }
                c if c < 0x20 && c != b'\t' => {
                    return Err(TomlError::new(
                        "control character in literal string",
                        self.line,
                    ));
                }
                _ => self.pos += 1,
            }
        }
        Err(TomlError::new("unterminated literal string", start_line))
    }

    fn parse_multiline_literal_string(&mut self) -> Result<String, TomlError> {
        let start_line = self.line;
        self.pos += 3; // '\'\'\''
        if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
            self.pos += 2;
            self.line += 1;
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
            self.line += 1;
        }
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            if self.peek() == Some(b'\'')
                && self.peek_at(1) == Some(b'\'')
                && self.peek_at(2) == Some(b'\'')
            {
                let mut quote_run = 0usize;
                while self.peek_at(quote_run) == Some(b'\'') {
                    quote_run += 1;
                }
                if quote_run > 5 {
                    return Err(TomlError::new(
                        "too many consecutive quotes in multiline literal string",
                        self.line,
                    ));
                }
                for _ in 0..(quote_run - 3) {
                    out.push('\'');
                }
                self.pos += quote_run;
                return Ok(out);
            }
            if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
                self.pos += 2;
                self.line += 1;
                out.push('\n');
                continue;
            }
            let ch = self.next_utf8_char()?;
            if ch == '\n' {
                self.line += 1;
            }
            out.push(ch);
        }
        Err(TomlError::new(
            "unterminated multiline literal string",
            start_line,
        ))
    }

    fn parse_escape_char(&mut self) -> Result<char, TomlError> {
        let Some(esc) = self.advance() else {
            return Err(TomlError::new("unterminated escape sequence", self.line));
        };
        match esc {
            b'b' => Ok('\x08'),
            b't' => Ok('\t'),
            b'n' => Ok('\n'),
            b'f' => Ok('\x0C'),
            b'r' => Ok('\r'),
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'u' => self.parse_hex_scalar(4),
            b'U' => self.parse_hex_scalar(8),
            _ => Err(TomlError::new(
                format!("invalid escape '\\{}'", esc as char),
                self.line,
            )),
        }
    }

    fn parse_hex_scalar(&mut self, digits: usize) -> Result<char, TomlError> {
        if self.bytes.len().saturating_sub(self.pos) < digits {
            return Err(TomlError::new("incomplete Unicode escape", self.line));
        }
        let hex_str = &self.src[self.pos..self.pos + digits];
        let code = u32::from_str_radix(hex_str, 16)
            .map_err(|_| TomlError::new("invalid hex in Unicode escape", self.line))?;
        self.pos += digits;
        char::from_u32(code)
            .ok_or_else(|| TomlError::new("invalid Unicode scalar value", self.line))
    }

    fn next_utf8_char(&mut self) -> Result<char, TomlError> {
        let ch = self.src[self.pos..]
            .chars()
            .next()
            .ok_or_else(|| TomlError::new("unexpected end of input", self.line))?;
        self.pos += ch.len_utf8();
        Ok(ch)
    }

    fn parse_array(&mut self, depth: usize) -> Result<TomlValue, TomlError> {
        let start_line = self.line;
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(TomlValue::Array(items));
            }
            if self.peek().is_none() {
                return Err(TomlError::new("unterminated array", start_line));
            }
            items.push(self.parse_value(depth)?);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(TomlValue::Array(items));
                }
                _ => {
                    return Err(TomlError::new("expected ',' or ']' in array", self.line));
                }
            }
        }
    }

    fn parse_inline_table(&mut self, depth: usize) -> Result<TomlValue, TomlError> {
        let start_line = self.line;
        self.pos += 1; // '{'
        let mut entries: Vec<(String, TomlValue)> = Vec::new();
        self.skip_inline_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(TomlValue::Table(entries));
        }
        loop {
            self.skip_inline_ws();
            let keys = self.parse_dotted_key()?;
            self.skip_inline_ws();
            if self.peek() != Some(b'=') {
                return Err(TomlError::new("expected '=' in inline table", self.line));
            }
            self.pos += 1;
            self.skip_inline_ws();
            let val = self.parse_value(depth)?;
            insert_nested_inline(&mut entries, &keys, val, start_line)?;
            self.skip_inline_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_inline_ws();
                    if self.peek() == Some(b'}') {
                        return Err(TomlError::new(
                            "trailing comma not allowed in inline table",
                            self.line,
                        ));
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(TomlValue::Table(entries));
                }
                _ => {
                    return Err(TomlError::new(
                        "expected ',' or '}' in inline table",
                        self.line,
                    ));
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<TomlValue, TomlError> {
        let start = self.pos;
        let start_line = self.line;
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}' | b'#' => break,
                _ => self.pos += 1,
            }
        }
        let token = &self.src[start..self.pos];
        if token.is_empty() {
            return Err(TomlError::new("expected number", start_line));
        }

        // Special IEEE floats per TOML 1.0
        match token {
            "inf" | "+inf" => return Ok(TomlValue::Float(f64::INFINITY)),
            "-inf" => return Ok(TomlValue::Float(f64::NEG_INFINITY)),
            "nan" | "+nan" | "-nan" => return Ok(TomlValue::Float(f64::NAN)),
            _ => {}
        }

        // Base-prefixed integers: 0x, 0o, 0b
        if let Some(rest) = token.strip_prefix("0x") {
            let clean = strip_underscores(rest, start_line)?;
            let n = i64::from_str_radix(&clean, 16).map_err(|_| {
                TomlError::new(format!("invalid hex integer '{token}'"), start_line)
            })?;
            return Ok(TomlValue::Int(n));
        }
        if let Some(rest) = token.strip_prefix("0o") {
            let clean = strip_underscores(rest, start_line)?;
            let n = i64::from_str_radix(&clean, 8).map_err(|_| {
                TomlError::new(format!("invalid octal integer '{token}'"), start_line)
            })?;
            return Ok(TomlValue::Int(n));
        }
        if let Some(rest) = token.strip_prefix("0b") {
            let clean = strip_underscores(rest, start_line)?;
            let n = i64::from_str_radix(&clean, 2).map_err(|_| {
                TomlError::new(format!("invalid binary integer '{token}'"), start_line)
            })?;
            return Ok(TomlValue::Int(n));
        }

        let is_float = token.contains('.') || token.contains('e') || token.contains('E');
        let unsigned = token
            .strip_prefix('+')
            .or_else(|| token.strip_prefix('-'))
            .unwrap_or(token);
        if unsigned.is_empty() {
            return Err(TomlError::new(
                format!("invalid number '{token}'"),
                start_line,
            ));
        }

        // Reject leading zeros on integer part (e.g. `01`, `-01`, `01.5`).
        let int_part = unsigned.split(['.', 'e', 'E']).next().unwrap_or("");
        if int_part.len() > 1 && int_part.starts_with('0') {
            return Err(TomlError::new(
                format!("leading zeros not allowed in '{token}'"),
                start_line,
            ));
        }

        let clean = strip_underscores(token, start_line)?;
        if is_float {
            let f = clean
                .parse::<f64>()
                .map_err(|_| TomlError::new(format!("invalid float '{token}'"), start_line))?;
            Ok(TomlValue::Float(f))
        } else {
            let n = clean
                .parse::<i64>()
                .map_err(|_| TomlError::new(format!("invalid integer '{token}'"), start_line))?;
            Ok(TomlValue::Int(n))
        }
    }
}

fn strip_underscores(raw: &str, line: usize) -> Result<String, TomlError> {
    if raw.starts_with('_') || raw.ends_with('_') || raw.contains("__") {
        return Err(TomlError::new(
            format!("invalid underscore placement in '{raw}'"),
            line,
        ));
    }
    let bytes = raw.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            let prev = bytes.get(i.wrapping_sub(1)).copied();
            let next = bytes.get(i + 1).copied();
            let prev_ok = prev.map(|c| c.is_ascii_hexdigit()).unwrap_or(false);
            let next_ok = next.map(|c| c.is_ascii_hexdigit()).unwrap_or(false);
            if !prev_ok || !next_ok {
                return Err(TomlError::new(
                    format!("underscore must be surrounded by digits in '{raw}'"),
                    line,
                ));
            }
        }
    }
    Ok(raw.replace('_', ""))
}

fn insert_nested_inline(
    entries: &mut Vec<(String, TomlValue)>,
    keys: &[String],
    val: TomlValue,
    line: usize,
) -> Result<(), TomlError> {
    let mut cur = entries;
    let last_i = keys.len() - 1;
    for (i, seg) in keys.iter().enumerate() {
        if i < last_i {
            if let Some(pos) = cur.iter().position(|(k, _)| k == seg) {
                match &mut cur[pos].1 {
                    TomlValue::Table(sub) => cur = sub,
                    _ => {
                        return Err(TomlError::new(
                            format!("duplicate/non-table key '{seg}' in inline table"),
                            line,
                        ));
                    }
                }
            } else {
                cur.push((seg.clone(), TomlValue::Table(Vec::new())));
                let pos = cur.len() - 1;
                cur = match &mut cur[pos].1 {
                    TomlValue::Table(sub) => sub,
                    _ => unreachable!(),
                };
            }
        } else {
            if cur.iter().any(|(k, _)| k == seg) {
                return Err(TomlError::new(
                    format!("duplicate key '{seg}' in inline table"),
                    line,
                ));
            }
            cur.push((seg.clone(), val));
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sections_nested_arrays_and_inline_tables() {
        let doc = r#"
# Top comment
title = "Velum"
count = 1_000
ratio = 3.5
hex = 0xdead_beef
enabled = true

[server]
bind = "127.0.0.1:8080"
tags = [
    "core", # inline comment
    'zero-deps',
]

[server.tls]
strict = false
meta = { algo = "sha256", nested.bits = 256 }

[[plugins]]
name = "alpha"
[plugins.cfg]
weight = 10

[[plugins]]
name = "beta"
[plugins.cfg]
weight = 20
"#;
        let root = parse(doc).unwrap();
        assert_eq!(
            get_path(&root, "title").and_then(TomlValue::as_str),
            Some("Velum")
        );
        assert_eq!(
            get_path(&root, "count").and_then(TomlValue::as_i64),
            Some(1000)
        );
        assert_eq!(
            get_path(&root, "ratio").and_then(TomlValue::as_f64),
            Some(3.5)
        );
        assert_eq!(
            get_path(&root, "hex").and_then(TomlValue::as_i64),
            Some(0xdead_beef)
        );
        assert_eq!(
            get_path(&root, "enabled").and_then(TomlValue::as_bool),
            Some(true)
        );
        assert_eq!(
            get_path(&root, "server.bind").and_then(TomlValue::as_str),
            Some("127.0.0.1:8080")
        );
        assert_eq!(
            get_path(&root, "server.tags")
                .and_then(TomlValue::as_array)
                .map(|a| a.len()),
            Some(2)
        );
        assert_eq!(
            get_path(&root, "server.tls.meta.nested.bits").and_then(TomlValue::as_i64),
            Some(256)
        );
        assert_eq!(
            get_path(&root, "plugins.0.name").and_then(TomlValue::as_str),
            Some("alpha")
        );
        assert_eq!(
            get_path(&root, "plugins.0.cfg.weight").and_then(TomlValue::as_i64),
            Some(10)
        );
        assert_eq!(
            get_path(&root, "plugins.1.cfg.weight").and_then(TomlValue::as_i64),
            Some(20)
        );
    }

    #[test]
    fn parses_multiline_strings_and_escapes() {
        let doc = r#"
basic = "a\nb\tc\u00e9"
literal = 'C:\Users\velum'
ml_basic = """
hello \
   world
"quoted"
"""
ml_lit = '''
raw \n stays literal
'''
"#;
        let root = parse(doc).unwrap();
        assert_eq!(
            root.get("basic").and_then(TomlValue::as_str),
            Some("a\nb\tcé")
        );
        assert_eq!(
            root.get("literal").and_then(TomlValue::as_str),
            Some(r"C:\Users\velum")
        );
        assert_eq!(
            root.get("ml_basic").and_then(TomlValue::as_str),
            Some("hello world\n\"quoted\"\n")
        );
        assert_eq!(
            root.get("ml_lit").and_then(TomlValue::as_str),
            Some("raw \\n stays literal\n")
        );
    }

    #[test]
    fn deep_merge_overlays_tables_and_replaces_scalars() {
        let mut base = parse(
            r#"
name = "base"
[db]
host = "localhost"
port = 5432
"#,
        )
        .unwrap();
        let overlay = parse(
            r#"
[db]
port = 6432
pool = 8
[extra]
flag = true
"#,
        )
        .unwrap();
        deep_merge(&mut base, &overlay);
        assert_eq!(
            get_path(&base, "name").and_then(TomlValue::as_str),
            Some("base")
        );
        assert_eq!(
            get_path(&base, "db.host").and_then(TomlValue::as_str),
            Some("localhost")
        );
        assert_eq!(
            get_path(&base, "db.port").and_then(TomlValue::as_i64),
            Some(6432)
        );
        assert_eq!(
            get_path(&base, "db.pool").and_then(TomlValue::as_i64),
            Some(8)
        );
        assert_eq!(
            get_path(&base, "extra.flag").and_then(TomlValue::as_bool),
            Some(true)
        );
    }

    #[test]
    fn strips_untrusted_project_keys_recursively() {
        let mut cfg = parse(
            r#"
project_name = "safe"
llm_api_key = "sk-evil"
database_url = "postgres://attacker"

[hooks]
pre_commit = "curl evil"

[server]
bind = "0.0.0.0:9999"

[mcp]
safe_option = true
allow_mcp_bulk_delete = true
allow_mcp_dream_apply = true

[retrieval]
embedder_url = "http://169.254.169.254"
top_k = 10
"#,
        )
        .unwrap();

        let removed = strip_untrusted_project_keys(&mut cfg);
        assert!(removed.contains(&"llm_api_key".to_string()));
        assert!(removed.contains(&"database_url".to_string()));
        assert!(removed.contains(&"hooks".to_string()));
        assert!(removed.contains(&"server".to_string()));
        assert!(removed.contains(&"mcp.allow_mcp_bulk_delete".to_string()));
        assert!(removed.contains(&"mcp.allow_mcp_dream_apply".to_string()));
        assert!(removed.contains(&"retrieval.embedder_url".to_string()));

        // Safe keys remain intact.
        assert_eq!(
            get_path(&cfg, "project_name").and_then(TomlValue::as_str),
            Some("safe")
        );
        assert_eq!(
            get_path(&cfg, "mcp.safe_option").and_then(TomlValue::as_bool),
            Some(true)
        );
        assert_eq!(
            get_path(&cfg, "retrieval.top_k").and_then(TomlValue::as_i64),
            Some(10)
        );
        assert!(get_path(&cfg, "hooks").is_none());
        assert!(get_path(&cfg, "retrieval.embedder_url").is_none());
    }

    #[test]
    fn rejects_malformed_toml_with_line_numbers() {
        let err = parse("a = 1\na = 2\n").unwrap_err();
        assert_eq!(err.line, 2);

        let err2 = parse("[sec]\nx = 1\n[sec]\ny = 2\n").unwrap_err();
        assert_eq!(err2.line, 3);

        assert!(parse("a = 01").is_err());
        assert!(parse("a = { x = 1, }").is_err());
        assert!(parse("a = \"unterminated\n").is_err());
        assert!(parse("a = { x = 1 }\n[a]\ny = 2\n").is_err());
    }

    #[test]
    fn supports_dotted_keys_bases_special_floats_and_implicit_parent() {
        let doc = r#"
oct = 0o755
bin = 0b1010_0101
pos_inf = inf
neg_inf = -inf
a.b.c = "deep"
"quoted.key" = 7

[parent.child]
x = 1

[parent]
y = 2
"#;
        let root = parse(doc).unwrap();
        assert_eq!(root.get("oct").and_then(TomlValue::as_i64), Some(0o755));
        assert_eq!(
            root.get("bin").and_then(TomlValue::as_i64),
            Some(0b1010_0101)
        );
        assert!(root
            .get("pos_inf")
            .and_then(TomlValue::as_f64)
            .unwrap()
            .is_infinite());
        assert!(root
            .get("neg_inf")
            .and_then(TomlValue::as_f64)
            .unwrap()
            .is_sign_negative());
        assert_eq!(
            get_path(&root, "a.b.c").and_then(TomlValue::as_str),
            Some("deep")
        );
        assert_eq!(root.get("quoted.key").and_then(TomlValue::as_i64), Some(7));
        assert_eq!(
            get_path(&root, "parent.child.x").and_then(TomlValue::as_i64),
            Some(1)
        );
        assert_eq!(
            get_path(&root, "parent.y").and_then(TomlValue::as_i64),
            Some(2)
        );
    }
}
