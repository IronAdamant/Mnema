//! Strict RFC 8259 JSON parser and serializer with order-preserving objects.
//!
//! Pure `std` implementation with zero external crates and zero `unsafe` code.
//! Enforces RFC 8259 grammar, rejects `NaN`/`Infinity`, caps nesting depth at 128,
//! decodes `\uXXXX` escapes including UTF-16 surrogate pairs, and rejects trailing data.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

/// Maximum permitted container (`[` / `{`) nesting depth.
pub const MAX_NESTING_DEPTH: usize = 128;

/// An RFC 8259 JSON value with order-preserving object fields.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

/// Error returned when parsing invalid RFC 8259 JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub message: String,
    pub offset: usize,
}

impl JsonError {
    fn new(message: impl Into<String>, offset: usize) -> Self {
        Self {
            message: message.into(),
            offset,
        }
    }
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "JSON parse error at byte {}: {}",
            self.offset, self.message
        )
    }
}

impl Error for JsonError {}

impl fmt::Display for JsonValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_string())
    }
}

impl JsonValue {
    /// Parse a strict RFC 8259 JSON document.
    pub fn parse(input: &str) -> Result<JsonValue, JsonError> {
        let mut parser = Parser::new(input);
        parser.skip_ws();
        let value = parser.parse_value(0)?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(JsonError::new(
                "trailing characters after JSON value",
                parser.pos,
            ));
        }
        Ok(value)
    }

    /// Construct a `JsonValue::Object` from `(key, value)` pairs, preserving order.
    pub fn object(entries: Vec<(&str, JsonValue)>) -> JsonValue {
        let mut out: Vec<(String, JsonValue)> = Vec::with_capacity(entries.len());
        for (k, v) in entries {
            if let Some((_, existing)) = out.iter_mut().find(|(ek, _)| ek == k) {
                *existing = v;
            } else {
                out.push((k.to_string(), v));
            }
        }
        JsonValue::Object(out)
    }

    /// Serialize to compact RFC 8259 JSON, preserving object key order.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serialize to pretty-printed (2-space indented) RFC 8259 JSON, preserving key order.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    /// Return inner `&str` if `JsonValue::Str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Return inner `i64` if `JsonValue::Int`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Int(n) => Some(*n),
            _ => None,
        }
    }

    /// Return non-negative integer as `u64` if `JsonValue::Int(n)` with `n >= 0`.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Int(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    /// Return numeric value as `f64` for `JsonValue::Float` or `JsonValue::Int`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Float(f) => Some(*f),
            JsonValue::Int(n) => Some(*n as f64),
            _ => None,
        }
    }

    /// Return inner `bool` if `JsonValue::Bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Return inner slice if `JsonValue::Array`.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Return inner key-value slice if `JsonValue::Object`.
    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    /// Look up `key` in a `JsonValue::Object`.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Look up mutable reference to `key` in a `JsonValue::Object`.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonValue> {
        match self {
            JsonValue::Object(entries) => {
                entries.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
            }
            _ => None,
        }
    }

    /// Insert or update `key` in a `JsonValue::Object`, preserving existing key position.
    pub fn set_key(&mut self, key: impl Into<String>, val: JsonValue) {
        if let JsonValue::Object(entries) = self {
            let key = key.into();
            if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| *k == key) {
                *existing = val;
            } else {
                entries.push((key, val));
            }
        }
    }

    /// Remove `key` from a `JsonValue::Object` and return its previous value if present.
    pub fn remove_key(&mut self, key: &str) -> Option<JsonValue> {
        match self {
            JsonValue::Object(entries) => {
                let pos = entries.iter().position(|(k, _)| k == key)?;
                Some(entries.remove(pos).1)
            }
            _ => None,
        }
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(true) => out.push_str("true"),
            JsonValue::Bool(false) => out.push_str("false"),
            JsonValue::Int(n) => {
                use std::fmt::Write;
                let _ = write!(out, "{n}");
            }
            JsonValue::Float(f) => write_float(*f, out),
            JsonValue::Str(s) => write_escaped_string(s, out),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            JsonValue::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            JsonValue::Null
            | JsonValue::Bool(_)
            | JsonValue::Int(_)
            | JsonValue::Float(_)
            | JsonValue::Str(_) => self.write_compact(out),
            JsonValue::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                let child_indent = indent + 2;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    push_spaces(out, child_indent);
                    item.write_pretty(out, child_indent);
                }
                out.push('\n');
                push_spaces(out, indent);
                out.push(']');
            }
            JsonValue::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                let child_indent = indent + 2;
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    push_spaces(out, child_indent);
                    write_escaped_string(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, child_indent);
                }
                out.push('\n');
                push_spaces(out, indent);
                out.push('}');
            }
        }
    }
}

fn push_spaces(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push(' ');
    }
}

fn write_float(f: f64, out: &mut String) {
    if !f.is_finite() {
        out.push_str("null");
        return;
    }
    let formatted = format!("{f}");
    out.push_str(&formatted);
    if !formatted.contains('.') && !formatted.contains('e') && !formatted.contains('E') {
        out.push_str(".0");
    }
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        let Some(b) = self.peek() else {
            return Err(JsonError::new("unexpected end of input", self.pos));
        };
        match b {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::Str),
            b'[' => self.parse_array(depth),
            b'{' => self.parse_object(depth),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(JsonError::new(
                format!("unexpected byte 0x{b:02x}"),
                self.pos,
            )),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], val: JsonValue) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.bytes.len().saturating_sub(self.pos) >= expected.len()
            && &self.bytes[self.pos..self.pos + expected.len()] == expected
        {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(JsonError::new("invalid literal", start))
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if depth >= MAX_NESTING_DEPTH {
            return Err(JsonError::new("maximum nesting depth exceeded", start));
        }
        self.pos += 1; // consume '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let item = self.parse_value(depth + 1)?;
            items.push(item);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                Some(_) => {
                    return Err(JsonError::new("expected ',' or ']' in array", self.pos));
                }
                None => {
                    return Err(JsonError::new("unterminated array", start));
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if depth >= MAX_NESTING_DEPTH {
            return Err(JsonError::new("maximum nesting depth exceeded", start));
        }
        self.pos += 1; // consume '{'
        self.skip_ws();
        let mut entries: Vec<(String, JsonValue)> = Vec::new();
        let mut index_map: HashMap<String, usize> = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(JsonError::new("expected string key in object", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(JsonError::new("expected ':' after object key", self.pos));
            }
            self.pos += 1;
            self.skip_ws();
            let val = self.parse_value(depth + 1)?;
            if let Some(&idx) = index_map.get(&key) {
                entries[idx].1 = val;
            } else {
                index_map.insert(key.clone(), entries.len());
                entries.push((key, val));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                Some(_) => {
                    return Err(JsonError::new("expected ',' or '}' in object", self.pos));
                }
                None => {
                    return Err(JsonError::new("unterminated object", start));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        let start = self.pos;
        if self.peek() != Some(b'"') {
            return Err(JsonError::new("expected '\"'", start));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(JsonError::new(
                    "unescaped control character in string",
                    self.pos,
                ));
            }
            if b == b'\\' {
                out.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err(JsonError::new("unterminated escape sequence", self.pos));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let ch = self.parse_unicode_escape()?;
                        out.push(ch);
                    }
                    _ => {
                        return Err(JsonError::new(
                            format!("invalid escape sequence '\\{}'", esc as char),
                            self.pos - 1,
                        ));
                    }
                }
                chunk_start = self.pos;
                continue;
            }
            self.pos += 1;
        }
        Err(JsonError::new("unterminated string", start))
    }

    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        let start = self.pos;
        if self.bytes.len().saturating_sub(self.pos) < 4 {
            return Err(JsonError::new("incomplete \\uXXXX escape", start));
        }
        let mut value: u16 = 0;
        for i in 0..4 {
            let b = self.bytes[self.pos + i];
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(JsonError::new(
                        "invalid hex digit in \\uXXXX escape",
                        self.pos + i,
                    ));
                }
            };
            value = (value << 4) | digit;
        }
        self.pos += 4;
        Ok(value)
    }

    fn parse_unicode_escape(&mut self) -> Result<char, JsonError> {
        let unit_start = self.pos;
        let first = self.parse_hex4()?;
        if (0xD800..=0xDBFF).contains(&first) {
            // High surrogate: must be followed immediately by \uXXXX low surrogate.
            if self.bytes.len().saturating_sub(self.pos) < 2
                || self.bytes[self.pos] != b'\\'
                || self.bytes[self.pos + 1] != b'u'
            {
                return Err(JsonError::new("unpaired UTF-16 high surrogate", unit_start));
            }
            self.pos += 2;
            let low_start = self.pos;
            let second = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&second) {
                return Err(JsonError::new(
                    "expected UTF-16 low surrogate after high surrogate",
                    low_start,
                ));
            }
            let codepoint =
                0x10000 + (((u32::from(first) - 0xD800) << 10) | (u32::from(second) - 0xDC00));
            char::from_u32(codepoint)
                .ok_or_else(|| JsonError::new("invalid surrogate pair scalar", unit_start))
        } else if (0xDC00..=0xDFFF).contains(&first) {
            Err(JsonError::new("unpaired UTF-16 low surrogate", unit_start))
        } else {
            char::from_u32(u32::from(first))
                .ok_or_else(|| JsonError::new("invalid Unicode scalar", unit_start))
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        // Integer part
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(JsonError::new("leading zeros are not allowed", start));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(JsonError::new("expected digit in number", self.pos));
            }
        }

        let mut is_float = false;

        // Fraction part
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::new(
                    "expected digit after decimal point",
                    self.pos,
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        // Exponent part
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::new("expected digit in exponent", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let slice = &self.src[start..self.pos];
        if !is_float {
            if let Ok(i) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(i));
            }
        }
        let f = slice
            .parse::<f64>()
            .map_err(|_| JsonError::new("invalid number", start))?;
        if !f.is_finite() {
            return Err(JsonError::new("non-finite number (overflow)", start));
        }
        Ok(JsonValue::Float(f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_primitives_and_roundtrip() {
        assert_eq!(JsonValue::parse("null").unwrap(), JsonValue::Null);
        assert_eq!(JsonValue::parse("true").unwrap(), JsonValue::Bool(true));
        assert_eq!(JsonValue::parse("false").unwrap(), JsonValue::Bool(false));
        assert_eq!(JsonValue::parse("0").unwrap(), JsonValue::Int(0));
        assert_eq!(JsonValue::parse("-42").unwrap(), JsonValue::Int(-42));
        assert_eq!(
            JsonValue::parse("9223372036854775807").unwrap(),
            JsonValue::Int(i64::MAX)
        );
        assert_eq!(
            JsonValue::parse("-9223372036854775808").unwrap(),
            JsonValue::Int(i64::MIN)
        );
        assert_eq!(JsonValue::parse("12.5").unwrap(), JsonValue::Float(12.5));
        assert_eq!(JsonValue::parse("-0").unwrap(), JsonValue::Int(0));
        assert_eq!(JsonValue::parse("1e3").unwrap(), JsonValue::Float(1000.0));
        assert_eq!(
            JsonValue::parse("\"hello\"").unwrap(),
            JsonValue::Str("hello".into())
        );
    }

    #[test]
    fn preserves_object_key_order() {
        let raw = r#"{"z": 1, "a": 2, "m": 3}"#;
        let val = JsonValue::parse(raw).unwrap();
        assert_eq!(val.to_json_string(), r#"{"z":1,"a":2,"m":3}"#);

        let mut obj = JsonValue::object(vec![
            ("second", JsonValue::Int(2)),
            ("first", JsonValue::Int(1)),
        ]);
        obj.set_key("second", JsonValue::Int(20));
        obj.set_key("third", JsonValue::Int(3));
        assert_eq!(obj.to_json_string(), r#"{"second":20,"first":1,"third":3}"#);
        assert_eq!(obj.remove_key("first"), Some(JsonValue::Int(1)));
        assert_eq!(obj.to_json_string(), r#"{"second":20,"third":3}"#);
    }

    #[test]
    fn decodes_escapes_and_surrogate_pairs() {
        let s = r#"{"emoji":"\uD83D\uDE80","ctrl":"a\nb\tc\"d\\e\/f\bg\fh","bmp":"\u00e9"}"#;
        let v = JsonValue::parse(s).unwrap();
        assert_eq!(v.get("emoji").and_then(JsonValue::as_str), Some("🚀"));
        assert_eq!(
            v.get("ctrl").and_then(JsonValue::as_str),
            Some("a\nb\tc\"d\\e/f\x08g\x0ch")
        );
        assert_eq!(v.get("bmp").and_then(JsonValue::as_str), Some("é"));

        // Roundtrip escaped control characters
        let encoded = v.to_json_string();
        let reparsed = JsonValue::parse(&encoded).unwrap();
        assert_eq!(v, reparsed);
    }

    #[test]
    fn rejects_invalid_surrogates_and_escapes() {
        assert!(JsonValue::parse(r#""\uD83D""#).is_err());
        assert!(JsonValue::parse(r#""\uD83Dabc""#).is_err());
        assert!(JsonValue::parse(r#""\uD83D\u0041""#).is_err());
        assert!(JsonValue::parse(r#""\uDC00""#).is_err());
        assert!(JsonValue::parse(r#""\x41""#).is_err());
        assert!(JsonValue::parse("\"raw\nnewline\"").is_err());
        assert!(JsonValue::parse("\"raw\x00nul\"").is_err());
    }

    #[test]
    fn rejects_nan_inf_leading_zeros_and_trailing_garbage() {
        for bad in [
            "NaN",
            "Infinity",
            "-Infinity",
            "01",
            "-01",
            "+1",
            ".5",
            "1.",
            "1e",
            "1e+",
            "1e9999",
            "[1,]",
            r#"{"a":1,}"#,
            "true false",
            "123 abc",
            "",
            "   ",
        ] {
            assert!(JsonValue::parse(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn enforces_max_nesting_depth_128() {
        let ok_128 = format!("{}1{}", "[".repeat(128), "]".repeat(128));
        assert!(JsonValue::parse(&ok_128).is_ok());

        let bad_129 = format!("{}1{}", "[".repeat(129), "]".repeat(129));
        let err = JsonValue::parse(&bad_129).unwrap_err();
        assert!(err.message.contains("depth"));

        let bad_obj = format!(
            "{}{}",
            "{\"a\":".repeat(129),
            "1".to_string() + &"}".repeat(129)
        );
        assert!(JsonValue::parse(&bad_obj).is_err());
    }

    #[test]
    fn accessors_and_pretty_format() {
        let mut v = JsonValue::object(vec![
            ("s", JsonValue::Str("hi".into())),
            ("i", JsonValue::Int(42)),
            ("neg", JsonValue::Int(-1)),
            ("f", JsonValue::Float(1.0)),
            ("b", JsonValue::Bool(true)),
            ("arr", JsonValue::Array(vec![JsonValue::Int(1)])),
        ]);
        assert_eq!(v.get("s").and_then(JsonValue::as_str), Some("hi"));
        assert_eq!(v.get("i").and_then(JsonValue::as_i64), Some(42));
        assert_eq!(v.get("i").and_then(JsonValue::as_u64), Some(42));
        assert_eq!(v.get("i").and_then(JsonValue::as_f64), Some(42.0));
        assert_eq!(v.get("neg").and_then(JsonValue::as_u64), None);
        assert_eq!(v.get("f").and_then(JsonValue::as_f64), Some(1.0));
        assert_eq!(v.get("b").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            v.get("arr").and_then(JsonValue::as_array).map(|a| a.len()),
            Some(1)
        );
        assert_eq!(v.as_object().map(|o| o.len()), Some(6));

        *v.get_mut("i").unwrap() = JsonValue::Int(99);
        assert_eq!(v.get("i").and_then(JsonValue::as_i64), Some(99));

        let pretty = v.to_json_pretty();
        assert!(pretty.contains("\n  \"s\": \"hi\""));
        let reparsed = JsonValue::parse(&pretty).unwrap();
        assert_eq!(v, reparsed);
    }

    #[test]
    fn serializing_non_finite_float_produces_valid_json_null() {
        assert_eq!(JsonValue::Float(f64::NAN).to_json_string(), "null");
        assert_eq!(JsonValue::Float(f64::INFINITY).to_json_string(), "null");
        assert_eq!(JsonValue::Float(1.0).to_json_string(), "1.0");
    }

    #[test]
    fn duplicate_keys_preserve_first_position_and_last_value() {
        let mut v = JsonValue::parse(r#"{"a": 1, "b": 2, "a": 3}"#).unwrap();
        assert_eq!(v.to_json_string(), r#"{"a":3,"b":2}"#);
        assert_eq!(v.remove_key("a"), Some(JsonValue::Int(3)));
        assert_eq!(v.get("a"), None);
    }
}
