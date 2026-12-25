//! Pure-std TOML 1.0 document, table, array, and inline-table parser with O(1) key indexing.

use std::collections::HashSet;

use super::toml::{
    insert_nested_inline, BuildTable, BuildValue, TomlError, TomlValue, MAX_NESTING_DEPTH,
};
use super::toml_scalar::Cursor;

pub(super) fn parse_document(input: &str) -> Result<TomlValue, TomlError> {
    parse_document_with_probes(input).map(|(val, _)| val)
}

pub(super) fn parse_document_with_probes(input: &str) -> Result<(TomlValue, usize), TomlError> {
    let mut parser = Parser::new(input);
    let val = parser.parse_document()?;
    Ok((val, parser.probes))
}

type PathStep = (String, Option<usize>);

struct Parser<'a> {
    cur: Cursor<'a>,
    root: BuildTable,
    current_table: Vec<PathStep>,
    explicit_tables: HashSet<Vec<PathStep>>,
    frozen_inline_tables: HashSet<Vec<PathStep>>,
    probes: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        let src = src.strip_prefix('\u{FEFF}').unwrap_or(src);
        Self {
            cur: Cursor::new(src),
            root: BuildTable::new(),
            current_table: Vec::new(),
            explicit_tables: HashSet::new(),
            frozen_inline_tables: HashSet::new(),
            probes: 0,
        }
    }

    fn parse_document(&mut self) -> Result<TomlValue, TomlError> {
        loop {
            self.cur.skip_ws_and_comments();
            let Some(b) = self.cur.peek() else {
                break;
            };
            if b == b'[' {
                if self.cur.peek_at(1) == Some(b'[') {
                    self.parse_array_table_header()?;
                } else {
                    self.parse_table_header()?;
                }
            } else {
                self.parse_key_value_statement()?;
            }
        }
        Ok(std::mem::take(&mut self.root).into_toml())
    }

    fn parse_table_header(&mut self) -> Result<(), TomlError> {
        let start_line = self.cur.line;
        self.cur.pos += 1; // '['
        self.cur.skip_inline_ws();
        let keys = self.parse_dotted_key()?;
        self.cur.skip_inline_ws();
        if self.cur.peek() != Some(b']') {
            return Err(TomlError::new(
                "expected ']' to close table header",
                self.cur.line,
            ));
        }
        self.cur.pos += 1;
        self.cur.expect_eol_or_eof()?;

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
        let start_line = self.cur.line;
        self.cur.pos += 2; // '[['
        self.cur.skip_inline_ws();
        let keys = self.parse_dotted_key()?;
        self.cur.skip_inline_ws();
        if self.cur.peek() != Some(b']') || self.cur.peek_at(1) != Some(b']') {
            return Err(TomlError::new(
                "expected ']]' to close array-of-tables header",
                self.cur.line,
            ));
        }
        self.cur.pos += 2;
        self.cur.expect_eol_or_eof()?;

        let resolved = self.push_array_table(&keys, start_line)?;
        self.current_table = resolved;
        Ok(())
    }

    fn parse_key_value_statement(&mut self) -> Result<(), TomlError> {
        let start_line = self.cur.line;
        let keys = self.parse_dotted_key()?;
        let base_len = self.current_table.len();
        if base_len.saturating_add(keys.len()) > MAX_NESTING_DEPTH {
            return Err(TomlError::new("maximum nesting depth exceeded", start_line));
        }
        self.cur.skip_inline_ws();
        if self.cur.peek() != Some(b'=') {
            return Err(TomlError::new("expected '=' after key", self.cur.line));
        }
        self.cur.pos += 1;
        self.cur.skip_inline_ws();
        let val_depth = base_len.saturating_add(keys.len()).saturating_sub(1);
        let value = self.parse_value(val_depth)?;
        let is_inline_table = matches!(value, BuildValue::Table(_));
        self.cur.expect_eol_or_eof()?;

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
            if let Some(pos) = cur.get_index(seg, &mut self.probes) {
                match &mut cur.entries[pos].1 {
                    BuildValue::Table(sub) => {
                        resolved.push((seg.clone(), None));
                        if self.frozen_inline_tables.contains(&resolved) {
                            return Err(TomlError::new(
                                format!("cannot extend inline table '{seg}'"),
                                line,
                            ));
                        }
                        cur = sub;
                    }
                    BuildValue::Array(arr) if !is_last => {
                        let last_idx = arr.len().checked_sub(1).ok_or_else(|| {
                            TomlError::new(format!("empty array table '{seg}'"), line)
                        })?;
                        match &mut arr[last_idx] {
                            BuildValue::Table(sub) => {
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
                let last = cur.insert(seg.clone(), BuildValue::Table(BuildTable::new()));
                resolved.push((seg.clone(), None));
                cur = match &mut cur.entries[last].1 {
                    BuildValue::Table(sub) => sub,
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
                if let Some(pos) = cur.get_index(seg, &mut self.probes) {
                    match &mut cur.entries[pos].1 {
                        BuildValue::Table(sub) => {
                            resolved.push((seg.clone(), None));
                            cur = sub;
                        }
                        BuildValue::Array(arr) => {
                            let elem_idx = arr.len().checked_sub(1).ok_or_else(|| {
                                TomlError::new(format!("empty array table '{seg}'"), line)
                            })?;
                            match &mut arr[elem_idx] {
                                BuildValue::Table(sub) => {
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
                    let pos = cur.insert(seg.clone(), BuildValue::Table(BuildTable::new()));
                    resolved.push((seg.clone(), None));
                    cur = match &mut cur.entries[pos].1 {
                        BuildValue::Table(sub) => sub,
                        _ => unreachable!(),
                    };
                }
            } else if let Some(pos) = cur.get_index(seg, &mut self.probes) {
                match &mut cur.entries[pos].1 {
                    BuildValue::Array(arr) => {
                        let new_idx = arr.len();
                        arr.push(BuildValue::Table(BuildTable::new()));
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
                cur.insert(
                    seg.clone(),
                    BuildValue::Array(vec![BuildValue::Table(BuildTable::new())]),
                );
                resolved.push((seg.clone(), Some(0)));
            }
        }
        Ok(resolved)
    }

    fn insert_into_table(
        &mut self,
        base_path: &[PathStep],
        keys: &[String],
        value: BuildValue,
        line: usize,
    ) -> Result<Vec<PathStep>, TomlError> {
        if base_path.len().saturating_add(keys.len()) > MAX_NESTING_DEPTH {
            return Err(TomlError::new("maximum nesting depth exceeded", line));
        }
        let mut cur = &mut self.root;
        let mut full_path = Vec::with_capacity(base_path.len() + keys.len());
        for (seg, arr_idx) in base_path {
            full_path.push((seg.clone(), *arr_idx));
            let pos = cur
                .get_index(seg, &mut self.probes)
                .ok_or_else(|| TomlError::new("internal table path missing", line))?;
            match (&mut cur.entries[pos].1, arr_idx) {
                (BuildValue::Table(sub), None) => cur = sub,
                (BuildValue::Array(arr), Some(idx)) => match &mut arr[*idx] {
                    BuildValue::Table(sub) => cur = sub,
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
                if let Some(pos) = cur.get_index(seg, &mut self.probes) {
                    match &mut cur.entries[pos].1 {
                        BuildValue::Table(sub) => cur = sub,
                        _ => {
                            return Err(TomlError::new(
                                format!("dotted key segment '{seg}' is not a table"),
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
                if cur.contains_key(seg, &mut self.probes) {
                    return Err(TomlError::new(format!("duplicate key '{seg}'"), line));
                }
                cur.insert(seg.clone(), value);
                break;
            }
        }
        Ok(full_path)
    }

    fn parse_dotted_key(&mut self) -> Result<Vec<String>, TomlError> {
        let mut keys = Vec::new();
        keys.push(self.parse_single_key()?);
        loop {
            self.cur.skip_inline_ws();
            if self.cur.peek() == Some(b'.') {
                if keys.len() >= MAX_NESTING_DEPTH {
                    return Err(TomlError::new(
                        "maximum nesting depth exceeded",
                        self.cur.line,
                    ));
                }
                self.cur.pos += 1;
                self.cur.skip_inline_ws();
                keys.push(self.parse_single_key()?);
            } else {
                break;
            }
        }
        Ok(keys)
    }

    fn parse_single_key(&mut self) -> Result<String, TomlError> {
        match self.cur.peek() {
            Some(b'"') => self.cur.parse_basic_string(),
            Some(b'\'') => self.cur.parse_literal_string(),
            Some(_) => {
                let start = self.cur.pos;
                while let Some(b) = self.cur.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                        self.cur.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.cur.pos == start {
                    return Err(TomlError::new("expected key", self.cur.line));
                }
                Ok(self.cur.src[start..self.cur.pos].to_string())
            }
            None => Err(TomlError::new(
                "unexpected end of input expecting key",
                self.cur.line,
            )),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<BuildValue, TomlError> {
        if depth >= MAX_NESTING_DEPTH {
            return Err(TomlError::new(
                "maximum nesting depth exceeded",
                self.cur.line,
            ));
        }
        let Some(b) = self.cur.peek() else {
            return Err(TomlError::new("expected value", self.cur.line));
        };
        match b {
            b'"' => {
                if self.cur.peek_at(1) == Some(b'"') && self.cur.peek_at(2) == Some(b'"') {
                    self.cur
                        .parse_multiline_basic_string()
                        .map(|s| BuildValue::Scalar(TomlValue::Str(s)))
                } else {
                    self.cur
                        .parse_basic_string()
                        .map(|s| BuildValue::Scalar(TomlValue::Str(s)))
                }
            }
            b'\'' => {
                if self.cur.peek_at(1) == Some(b'\'') && self.cur.peek_at(2) == Some(b'\'') {
                    self.cur
                        .parse_multiline_literal_string()
                        .map(|s| BuildValue::Scalar(TomlValue::Str(s)))
                } else {
                    self.cur
                        .parse_literal_string()
                        .map(|s| BuildValue::Scalar(TomlValue::Str(s)))
                }
            }
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_inline_table(depth + 1),
            b't' | b'f' => self.cur.parse_bool().map(BuildValue::Scalar),
            b'+' | b'-' | b'0'..=b'9' | b'i' | b'n' => {
                self.cur.parse_number().map(BuildValue::Scalar)
            }
            _ => Err(TomlError::new(
                format!("unexpected character '{}' in value", b as char),
                self.cur.line,
            )),
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<BuildValue, TomlError> {
        let start_line = self.cur.line;
        self.cur.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.cur.skip_ws_and_comments();
            if self.cur.peek() == Some(b']') {
                self.cur.pos += 1;
                return Ok(BuildValue::Array(items));
            }
            if self.cur.peek().is_none() {
                return Err(TomlError::new("unterminated array", start_line));
            }
            items.push(self.parse_value(depth)?);
            self.cur.skip_ws_and_comments();
            match self.cur.peek() {
                Some(b',') => self.cur.pos += 1,
                Some(b']') => {
                    self.cur.pos += 1;
                    return Ok(BuildValue::Array(items));
                }
                _ => {
                    return Err(TomlError::new(
                        "expected ',' or ']' in array",
                        self.cur.line,
                    ));
                }
            }
        }
    }

    fn parse_inline_table(&mut self, depth: usize) -> Result<BuildValue, TomlError> {
        let start_line = self.cur.line;
        self.cur.pos += 1; // '{'
        let mut table = BuildTable::new();
        self.cur.skip_inline_ws();
        if self.cur.peek() == Some(b'}') {
            self.cur.pos += 1;
            return Ok(BuildValue::Table(table));
        }
        loop {
            self.cur.skip_inline_ws();
            let keys = self.parse_dotted_key()?;
            if depth.saturating_add(keys.len()) > MAX_NESTING_DEPTH {
                return Err(TomlError::new(
                    "maximum nesting depth exceeded",
                    self.cur.line,
                ));
            }
            self.cur.skip_inline_ws();
            if self.cur.peek() != Some(b'=') {
                return Err(TomlError::new(
                    "expected '=' in inline table",
                    self.cur.line,
                ));
            }
            self.cur.pos += 1;
            self.cur.skip_inline_ws();
            let val_depth = depth.saturating_add(keys.len()).saturating_sub(1);
            let val = self.parse_value(val_depth)?;
            insert_nested_inline(&mut table, &keys, val, depth, start_line, &mut self.probes)?;
            self.cur.skip_inline_ws();
            match self.cur.peek() {
                Some(b',') => {
                    self.cur.pos += 1;
                    self.cur.skip_inline_ws();
                    if self.cur.peek() == Some(b'}') {
                        return Err(TomlError::new(
                            "trailing comma not allowed in inline table",
                            self.cur.line,
                        ));
                    }
                }
                Some(b'}') => {
                    self.cur.pos += 1;
                    return Ok(BuildValue::Table(table));
                }
                _ => {
                    return Err(TomlError::new(
                        "expected ',' or '}' in inline table",
                        self.cur.line,
                    ));
                }
            }
        }
    }
}
