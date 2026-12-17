//! Pure-std TOML 1.0 scalar lexer (strings, escapes, numbers, booleans, and cursor helpers).

use super::toml::{TomlError, TomlValue};

pub(super) struct Cursor<'a> {
    pub(super) src: &'a str,
    pub(super) bytes: &'a [u8],
    pub(super) pos: usize,
    pub(super) line: usize,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    pub(super) fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    pub(super) fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    pub(super) fn advance(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    pub(super) fn skip_inline_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }

    pub(super) fn skip_comment(&mut self) {
        if self.peek() == Some(b'#') {
            while let Some(b) = self.peek() {
                if b == b'\n' || b == b'\r' {
                    break;
                }
                self.pos += 1;
            }
        }
    }

    pub(super) fn skip_ws_and_comments(&mut self) {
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

    pub(super) fn expect_eol_or_eof(&mut self) -> Result<(), TomlError> {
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

    pub(super) fn parse_bool(&mut self) -> Result<TomlValue, TomlError> {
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

    pub(super) fn parse_basic_string(&mut self) -> Result<String, TomlError> {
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

    pub(super) fn parse_multiline_basic_string(&mut self) -> Result<String, TomlError> {
        let start_line = self.line;
        self.pos += 3; // '"""'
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

    pub(super) fn parse_literal_string(&mut self) -> Result<String, TomlError> {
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

    pub(super) fn parse_multiline_literal_string(&mut self) -> Result<String, TomlError> {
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
        let hex_bytes = &self.bytes[self.pos..self.pos + digits];
        if !hex_bytes.iter().all(|b| b.is_ascii_hexdigit()) {
            return Err(TomlError::new("invalid hex in Unicode escape", self.line));
        }
        // All `digits` bytes are ASCII hex digits, so both slice bounds are UTF-8 char boundaries.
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

    pub(super) fn parse_number(&mut self) -> Result<TomlValue, TomlError> {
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

#[cfg(test)]
mod tests {
    use super::super::toml::{parse, TomlValue};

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
    fn non_ascii_unicode_escape_returns_error_without_panic() {
        assert!(parse("s = \"\\u000\u{00e9}\"").is_err());
        assert!(parse("s = \"\\U0000000\u{00e9}\"").is_err());
    }
}
