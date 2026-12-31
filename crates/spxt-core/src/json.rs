//! Zero-dependency JSON parser/serializer and CSV spatial panel reader.

use crate::error::{Result, SpxtError};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Minimal JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic key order.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document string.
    pub fn parse(input: &str) -> Result<Self> {
        let mut parser = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        parser.skip_ws();
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(SpxtError::ParseError(format!(
                "trailing characters at byte {}",
                parser.pos
            )));
        }
        Ok(val)
    }

    /// Returns object field if `self` is an `Object`.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Interprets value as `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(x) => Some(*x),
            _ => None,
        }
    }

    /// Interprets value as `i64` if exact integer.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(x) if x.abs() <= 9_007_199_254_740_991.0 && x.fract() == 0.0 => {
                Some(*x as i64)
            }
            _ => None,
        }
    }

    /// Interprets value as `usize` if non-negative exact integer.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(x)
                if x.abs() <= 9_007_199_254_740_991.0 && x.fract() == 0.0 && *x >= 0.0 =>
            {
                Some(*x as usize)
            }
            _ => None,
        }
    }

    /// Interprets value as `bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Interprets value as `&str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Interprets value as `&[JsonValue]`.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Interprets value as `&BTreeMap<String, JsonValue>`.
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Serializes JSON value cleanly.
    pub fn to_json_string(&self, pretty: bool) -> String {
        let mut out = String::new();
        self.write_json(&mut out, pretty, 0);
        out
    }

    fn write_json(&self, out: &mut String, pretty: bool, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if !x.is_finite() {
                    out.push_str("null");
                } else if *x == 0.0 {
                    out.push_str("0.0");
                } else {
                    let _ = write!(out, "{x}");
                }
            }
            Self::String(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            let _ = write!(out, "\\u{:04x}", c as u32);
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Self::Array(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    v.write_json(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    Self::String(k.clone()).write_json(out, false, 0);
                    out.push_str(if pretty { ": " } else { ":" });
                    v.write_json(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let ch = self
            .peek()
            .ok_or_else(|| SpxtError::ParseError("unexpected EOF".to_string()))?;
        match ch {
            b'n' => self.parse_lit(b"null", JsonValue::Null),
            b't' => self.parse_lit(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_lit(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(SpxtError::ParseError(format!(
                "unexpected byte '{}' at {}",
                ch as char, self.pos
            ))),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        if self.bytes.len() - self.pos >= lit.len()
            && &self.bytes[self.pos..self.pos + lit.len()] == lit
        {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(SpxtError::ParseError(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| SpxtError::ParseError("unterminated escape".to_string()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err(SpxtError::ParseError(
                                "incomplete unicode escape".to_string(),
                            ));
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|e| SpxtError::ParseError(e.to_string()))?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|e| SpxtError::ParseError(e.to_string()))?;
                        let ch = char::from_u32(code).ok_or_else(|| {
                            SpxtError::ParseError("invalid unicode scalar".to_string())
                        })?;
                        out.push(ch);
                        self.pos += 4;
                    }
                    _ => {
                        return Err(SpxtError::ParseError(format!(
                            "unknown escape \\{}",
                            esc as char
                        )))
                    }
                }
            } else {
                if b < 0x20 {
                    return Err(SpxtError::ParseError(
                        "unescaped control character in JSON string".into(),
                    ));
                }
                if b.is_ascii() {
                    out.push(b as char);
                    self.pos += 1;
                    continue;
                }
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|e| SpxtError::ParseError(e.to_string()))?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| SpxtError::ParseError("empty utf8".to_string()))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(SpxtError::ParseError("unterminated string".to_string()))
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| SpxtError::ParseError(e.to_string()))?;
        let num: f64 = s
            .parse()
            .map_err(|_| SpxtError::ParseError(format!("invalid number '{s}'")))?;
        if !num.is_finite() {
            return Err(SpxtError::ParseError(format!("non-finite number '{s}'")));
        }
        Ok(JsonValue::Number(num))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(SpxtError::ParseError(format!(
                        "expected ',' or ']' in array at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(SpxtError::ParseError(format!(
                    "expected string key at byte {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(SpxtError::ParseError(format!(
                    "expected ':' after key '{key}' at byte {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key, val).is_some() {
                return Err(SpxtError::ParseError("duplicate JSON key".into()));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(SpxtError::ParseError(format!(
                        "expected ',' or '}}' in object at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }
}

/// Parses a vector of `f64` from a `JsonValue::Array`.
pub fn json_f64_vec(val: &JsonValue, name: &str) -> Result<Vec<f64>> {
    let arr = val
        .as_array()
        .ok_or_else(|| SpxtError::InvalidInput(format!("'{name}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let x = item.as_f64().ok_or_else(|| {
            SpxtError::InvalidInput(format!("'{name}[{idx}]' must be a finite number"))
        })?;
        out.push(x);
    }
    Ok(out)
}

/// Parses a vector of `usize` from a `JsonValue::Array`.
pub fn json_usize_vec(val: &JsonValue, name: &str) -> Result<Vec<usize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| SpxtError::InvalidInput(format!("'{name}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let x = item.as_usize().ok_or_else(|| {
            SpxtError::InvalidInput(format!("'{name}[{idx}]' must be a non-negative integer"))
        })?;
        out.push(x);
    }
    Ok(out)
}

/// Parses a vector of `i64` from a `JsonValue::Array`.
pub fn json_i64_vec(val: &JsonValue, name: &str) -> Result<Vec<i64>> {
    let arr = val
        .as_array()
        .ok_or_else(|| SpxtError::InvalidInput(format!("'{name}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let x = item.as_i64().ok_or_else(|| {
            SpxtError::InvalidInput(format!("'{name}[{idx}]' must be an integer"))
        })?;
        out.push(x);
    }
    Ok(out)
}

/// Parses a 2D numeric matrix (`Vec<Vec<f64>>`) from a `JsonValue::Array` of arrays.
pub fn json_f64_matrix(val: &JsonValue, name: &str) -> Result<Vec<Vec<f64>>> {
    let rows = val
        .as_array()
        .ok_or_else(|| SpxtError::InvalidInput(format!("'{name}' must be a 2D array")))?;
    let mut out = Vec::with_capacity(rows.len());
    for (r, row_val) in rows.iter().enumerate() {
        out.push(json_f64_vec(row_val, &format!("{name}[{r}]"))?);
    }
    Ok(out)
}

/// Simple RFC-4180-compatible CSV table (`headers`, `rows`).
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column header names.
    pub headers: Vec<String>,
    /// Data rows as string cells.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Parses a CSV string with a header row.
    pub fn parse(input: &str) -> Result<Self> {
        let mut lines = input
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let header_line = lines
            .next()
            .ok_or_else(|| SpxtError::ParseError("empty CSV input".to_string()))?;
        let headers = split_csv_line(header_line.trim_start_matches('\u{feff}'))?;
        if headers.iter().any(String::is_empty)
            || headers
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != headers.len()
        {
            return Err(SpxtError::ParseError(
                "empty or duplicate CSV column".into(),
            ));
        }
        if headers.is_empty() {
            return Err(SpxtError::ParseError("CSV header row is empty".to_string()));
        }
        let mut rows = Vec::new();
        for (idx, line) in lines.enumerate() {
            let cells = split_csv_line(line)?;
            if cells.len() != headers.len() {
                return Err(SpxtError::ParseError(format!(
                    "CSV row {} has {} columns, expected {}",
                    idx + 1,
                    cells.len(),
                    headers.len()
                )));
            }
            rows.push(cells);
        }
        Ok(Self { headers, rows })
    }

    /// Returns column index by header name.
    pub fn col_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| SpxtError::InvalidInput(format!("CSV column '{name}' not found")))
    }

    /// Parses a column as `f64`.
    pub fn col_f64(&self, name: &str) -> Result<Vec<f64>> {
        let idx = self.col_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r, row) in self.rows.iter().enumerate() {
            let v: f64 = row[idx].trim().parse().map_err(|_| {
                SpxtError::ParseError(format!(
                    "invalid float '{}' in column '{name}' row {}",
                    row[idx],
                    r + 1
                ))
            })?;
            if !v.is_finite() {
                return Err(SpxtError::ParseError(format!(
                    "non-finite float in column '{name}' row {}",
                    r + 1
                )));
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Parses a column as `i64`.
    pub fn col_i64(&self, name: &str) -> Result<Vec<i64>> {
        let idx = self.col_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r, row) in self.rows.iter().enumerate() {
            let v: i64 = row[idx].trim().parse().map_err(|_| {
                SpxtError::ParseError(format!(
                    "invalid integer '{}' in column '{name}' row {}",
                    row[idx],
                    r + 1
                ))
            })?;
            out.push(v);
        }
        Ok(out)
    }
}

fn split_csv_line(line: &str) -> Result<Vec<String>> {
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == ',' {
            cells.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    if in_quotes {
        return Err(SpxtError::ParseError(
            "unterminated quoted CSV field".to_string(),
        ));
    }
    cells.push(cur.trim().to_string());
    Ok(cells)
}
