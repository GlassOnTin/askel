//! Pure-Rust `W^X` `WASIp2` Structural Code Outline Extractor (`artifacts/code-outline.wasm`).
//!
//! Zero network imports, zero filesystem imports, zero external crates, zero `unsafe`:
//! - Accepts either `invoke_wasm_tool`'s JSON `{"input":"<optional filter>","path":"...","content":"..."}`
//!   or raw source text on `stdin`.
//! - Extracts exact 1-indexed `start_line..end_line` structural symbol ranges for Rust,
//!   TS/JS/C/CUDA, Python, and Markdown while ignoring braces inside strings, char literals,
//!   and comments, staying well inside the `50M` Wasm fuel cap even on `8,000+`-line files.

use std::io::{self, Read};

const MAX_OUTLINE_ITEMS: usize = 160;
const MAX_SIG_CHARS: usize = 96;

const SPECIAL_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'{' as usize] = 1;
    t[b'}' as usize] = 1;
    t[b'/' as usize] = 1;
    t[b'"' as usize] = 1;
    t[b'\'' as usize] = 1;
    t[b'`' as usize] = 1;
    t[b';' as usize] = 2;
    t
};

const JSON_ESC_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'"' as usize] = 1;
    t[b'\\' as usize] = 1;
    t
};

/// Fast byte-oriented JSON extractor for `{"input": "...", "path": "...", "content": "..."}`.
/// Records line slices during `"content"` unescaping so large files skip full-buffer UTF-8
/// re-validation and redundant `.lines()` passes.
struct FastJsonInput<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> FastJsonInput<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len()
            && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.i += 1;
        }
    }

    fn parse_str_bytes(&mut self, cap_hint: usize) -> Result<Vec<u8>, ()> {
        let (buf, _) = self.parse_str_bytes_with_lines(cap_hint, false)?;
        Ok(buf)
    }

    fn parse_str_bytes_with_lines(
        &mut self,
        cap_hint: usize,
        track_lines: bool,
    ) -> Result<(Vec<u8>, Vec<(usize, usize)>), ()> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err(());
        }
        self.i += 1;
        let mut out = Vec::with_capacity(cap_hint);
        let mut line_spans = if track_lines {
            Vec::with_capacity((cap_hint / 40).max(64))
        } else {
            Vec::new()
        };
        let mut line_start = 0usize;
        let n = self.b.len();
        let b = self.b;

        while self.i < n {
            let run_start = self.i;
            let mut idx = run_start;
            while idx + 4 <= n {
                if (JSON_ESC_LUT[b[idx] as usize]
                    | JSON_ESC_LUT[b[idx + 1] as usize]
                    | JSON_ESC_LUT[b[idx + 2] as usize]
                    | JSON_ESC_LUT[b[idx + 3] as usize])
                    != 0
                {
                    break;
                }
                idx += 4;
            }
            while idx < n && JSON_ESC_LUT[b[idx] as usize] == 0 {
                idx += 1;
            }
            if idx > run_start {
                out.extend_from_slice(&b[run_start..idx]);
                self.i = idx;
            }
            if self.i >= n {
                return Err(());
            }
            let c = b[self.i];
            if c == b'"' {
                self.i += 1;
                if track_lines && line_start < out.len() {
                    let mut end = out.len();
                    if end > line_start && out[end - 1] == b'\r' {
                        end -= 1;
                    }
                    line_spans.push((line_start, end));
                }
                return Ok((out, line_spans));
            }
            self.i += 1;
            if self.i >= n {
                return Err(());
            }
            let e = b[self.i];
            self.i += 1;
            match e {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'n' => {
                    if track_lines {
                        let mut end = out.len();
                        if end > line_start && out[end - 1] == b'\r' {
                            end -= 1;
                        }
                        line_spans.push((line_start, end));
                    }
                    out.push(b'\n');
                    line_start = out.len();
                }
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0c),
                b'u' => {
                    if self.i + 4 > n {
                        return Err(());
                    }
                    let hex = std::str::from_utf8(&b[self.i..self.i + 4]).map_err(|_| ())?;
                    self.i += 4;
                    let code = u32::from_str_radix(hex, 16).map_err(|_| ())?;
                    if let Some(ch) = char::from_u32(code) {
                        let mut tmp = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                other => out.push(other),
            }
        }
        Err(())
    }

    fn parse_str(&mut self, cap_hint: usize) -> Result<String, ()> {
        let bytes = self.parse_str_bytes(cap_hint)?;
        Ok(String::from_utf8(bytes)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    fn skip_val(&mut self) -> Result<(), ()> {
        self.skip_ws();
        match self.b.get(self.i).copied() {
            Some(b'"') => {
                let _ = self.parse_str_bytes(16)?;
                Ok(())
            }
            Some(b'{') => {
                self.i += 1;
                self.skip_ws();
                if self.b.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_str_bytes(16)?;
                    self.skip_ws();
                    if self.b.get(self.i) != Some(&b':') {
                        return Err(());
                    }
                    self.i += 1;
                    self.skip_val()?;
                    self.skip_ws();
                    match self.b.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err(()),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                self.skip_ws();
                if self.b.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.skip_val()?;
                    self.skip_ws();
                    match self.b.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err(()),
                    }
                }
            }
            Some(b't') if self.b.get(self.i..self.i + 4) == Some(b"true") => {
                self.i += 4;
                Ok(())
            }
            Some(b'f') if self.b.get(self.i..self.i + 5) == Some(b"false") => {
                self.i += 5;
                Ok(())
            }
            Some(b'n') if self.b.get(self.i..self.i + 4) == Some(b"null") => {
                self.i += 4;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => {
                while self.i < self.b.len()
                    && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    self.i += 1;
                }
                Ok(())
            }
            _ => Err(()),
        }
    }

    fn parse_top_obj(
        &mut self,
    ) -> Result<(Option<String>, Option<String>, Option<(Vec<u8>, Vec<(usize, usize)>)>), ()> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'{') {
            return Err(());
        }
        self.i += 1;
        self.skip_ws();
        let mut input = None;
        let mut path = None;
        let mut content = None;
        if self.b.get(self.i) == Some(&b'}') {
            return Ok((input, path, content));
        }
        loop {
            let k = self.parse_str(16)?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(());
            }
            self.i += 1;
            self.skip_ws();
            match k.as_str() {
                "input" if self.b.get(self.i) == Some(&b'"') => input = Some(self.parse_str(32)?),
                "path" if self.b.get(self.i) == Some(&b'"') => path = Some(self.parse_str(64)?),
                "content" if self.b.get(self.i) == Some(&b'"') => {
                    let rem = self.b.len().saturating_sub(self.i).min(2 * 1024 * 1024);
                    content = Some(self.parse_str_bytes_with_lines(rem, true)?);
                }
                _ => self.skip_val()?,
            }
            self.skip_ws();
            match self.b.get(self.i) {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok((input, path, content));
                }
                _ => return Err(()),
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    Rust,
    CStyle,
    Python,
    Markdown,
}

#[derive(Debug, Clone)]
struct OutlineItem {
    start_line: usize,
    end_line: usize,
    depth: usize,
    label: String,
}

#[derive(Debug, Clone, Copy)]
struct ScannedLine {
    depth_before: u16,
    depth_after: u16,
    min_depth_after_open: u16,
    opened_brace: bool,
    semicolon_before_open: bool,
    code_start: u32,
    code_end: u32,
}

#[inline]
fn trim_ascii_bytes(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if first.is_ascii_whitespace() {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = b.last() {
        if last.is_ascii_whitespace() {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

#[inline]
fn trim_ascii_start_bytes(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if first.is_ascii_whitespace() {
            b = &b[1..];
        } else {
            break;
        }
    }
    b
}

fn split_raw_lines(buf: &[u8]) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity((buf.len() / 40).max(32));
    let mut start = 0usize;
    for (i, &b) in buf.iter().enumerate() {
        if b == b'\n' {
            let mut end = i;
            if end > start && buf[end - 1] == b'\r' {
                end -= 1;
            }
            spans.push((start, end));
            start = i + 1;
        }
    }
    if start < buf.len() {
        let mut end = buf.len();
        if end > start && buf[end - 1] == b'\r' {
            end -= 1;
        }
        spans.push((start, end));
    }
    spans
}

fn detect_lang(path: &str, buf: &[u8], spans: &[(usize, usize)]) -> Lang {
    let lower = path.to_ascii_lowercase();
    if let Some(ext) = lower.rsplit('.').next() {
        if lower.contains('.') {
            match ext {
                "rs" => return Lang::Rust,
                "py" | "pyi" => return Lang::Python,
                "md" | "markdown" => return Lang::Markdown,
                "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" | "c" | "h" | "cc" | "cpp" | "cxx"
                | "hpp" | "hh" | "cu" | "cuh" => return Lang::CStyle,
                _ => {}
            }
        }
    }
    let mut rust_score = 0usize;
    let mut py_score = 0usize;
    let mut md_score = 0usize;
    let mut c_score = 0usize;
    let mut has_brace = false;
    for &(s, e) in spans.iter().take(120) {
        let t = trim_ascii_bytes(&buf[s..e]);
        if t.contains(&b'{') {
            has_brace = true;
        }
        if t.starts_with(b"fn ")
            || t.starts_with(b"pub fn ")
            || t.starts_with(b"pub struct ")
            || t.starts_with(b"struct ")
            || t.starts_with(b"impl ")
            || t.starts_with(b"impl<")
            || t.starts_with(b"#[test]")
        {
            rust_score += 2;
        } else if (t.starts_with(b"def ")
            || t.starts_with(b"async def ")
            || t.starts_with(b"class "))
            && t.ends_with(b":")
        {
            py_score += 2;
        } else if t.starts_with(b"# ") || t.starts_with(b"## ") || t.starts_with(b"### ") {
            md_score += 1;
        } else if t.starts_with(b"function ")
            || t.starts_with(b"export function ")
            || t.starts_with(b"interface ")
            || t.starts_with(b"__global__ ")
            || t.starts_with(b"#include ")
        {
            c_score += 2;
        }
    }
    if rust_score >= py_score && rust_score >= md_score && rust_score >= c_score && rust_score > 0 {
        Lang::Rust
    } else if py_score >= md_score && py_score >= c_score && py_score > 0 {
        Lang::Python
    } else if md_score > c_score && md_score > 0 && !has_brace {
        Lang::Markdown
    } else if c_score > 0 {
        Lang::CStyle
    } else {
        Lang::Rust
    }
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn scan_brace_lines(buf: &[u8], spans: &[(usize, usize)], rust_mode: bool) -> Vec<ScannedLine> {
    let mut out = Vec::with_capacity(spans.len());
    let mut depth = 0u16;
    let mut block_comment_depth = 0usize;
    let mut in_raw_string: Option<usize> = None;
    let mut in_double_string = false;
    let mut in_template_string = false;

    for &(ls, le) in spans {
        let depth_before = depth;
        let bytes = &buf[ls..le];
        let n = bytes.len();

        if block_comment_depth == 0
            && in_raw_string.is_none()
            && !in_double_string
            && !in_template_string
        {
            let mut mask = 0u8;
            let mut chunks = bytes.chunks_exact(4);
            for c in &mut chunks {
                mask |= SPECIAL_LUT[c[0] as usize]
                    | SPECIAL_LUT[c[1] as usize]
                    | SPECIAL_LUT[c[2] as usize]
                    | SPECIAL_LUT[c[3] as usize];
            }
            for &b in chunks.remainder() {
                mask |= SPECIAL_LUT[b as usize];
            }
            if (mask & 1) == 0 {
                let mut st = ls;
                let mut en = le;
                while st < en && buf[st].is_ascii_whitespace() {
                    st += 1;
                }
                while en > st && buf[en - 1].is_ascii_whitespace() {
                    en -= 1;
                }
                out.push(ScannedLine {
                    depth_before,
                    depth_after: depth,
                    min_depth_after_open: u16::MAX,
                    opened_brace: false,
                    semicolon_before_open: (mask & 2) != 0,
                    code_start: st as u32,
                    code_end: en as u32,
                });
                continue;
            }
        }

        let mut i = 0usize;
        let mut opened_brace = false;
        let mut min_depth_after_open = u16::MAX;
        let mut semicolon_before_open = false;
        let mut first_code_byte: Option<usize> = None;
        let mut last_code_byte = 0usize;

        while i < n {
            if block_comment_depth > 0 {
                if rust_mode && i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    block_comment_depth += 1;
                    i += 2;
                } else if i + 1 < n && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    block_comment_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }

            if let Some(hashes) = in_raw_string {
                if bytes[i] == b'"' {
                    let mut h = 0usize;
                    while h < hashes && i + 1 + h < n && bytes[i + 1 + h] == b'#' {
                        h += 1;
                    }
                    if h == hashes {
                        in_raw_string = None;
                        i += 1 + hashes;
                        continue;
                    }
                }
                i += 1;
                continue;
            }

            if in_double_string {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'"' {
                    in_double_string = false;
                    i += 1;
                } else {
                    i += 1;
                }
                continue;
            }

            if in_template_string {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                } else if bytes[i] == b'`' {
                    in_template_string = false;
                    i += 1;
                } else {
                    i += 1;
                }
                continue;
            }

            let b = bytes[i];
            if b == b'/' && i + 1 < n {
                if bytes[i + 1] == b'/' {
                    break;
                }
                if bytes[i + 1] == b'*' {
                    block_comment_depth = 1;
                    i += 2;
                    continue;
                }
            }

            if rust_mode && b == b'r' {
                let prev_ok = i == 0
                    || !is_ident_byte(bytes[i - 1])
                    || ((bytes[i - 1] == b'b' || bytes[i - 1] == b'c')
                        && (i < 2 || !is_ident_byte(bytes[i - 2])));
                if prev_ok {
                    let mut j = i + 1;
                    while j < n && bytes[j] == b'#' {
                        j += 1;
                    }
                    if j < n && bytes[j] == b'"' {
                        in_raw_string = Some(j - (i + 1));
                        i = j + 1;
                        continue;
                    }
                }
            }

            if b == b'"' {
                in_double_string = true;
                i += 1;
                continue;
            }

            if !rust_mode && b == b'`' {
                in_template_string = true;
                i += 1;
                continue;
            }

            if b == b'\'' {
                if rust_mode {
                    if i + 2 < n && bytes[i + 1] == b'\\' {
                        let mut j = i + 3;
                        while j < n && bytes[j] != b'\'' {
                            j += 1;
                        }
                        if j < n && bytes[j] == b'\'' {
                            i = j + 1;
                            continue;
                        }
                    } else if i + 2 < n && bytes[i + 2] == b'\'' {
                        i += 3;
                        continue;
                    } else if i + 1 < n && bytes[i + 1] >= 0x80 {
                        let clen = match bytes[i + 1] {
                            0xC0..=0xDF => 2,
                            0xE0..=0xEF => 3,
                            0xF0..=0xF7 => 4,
                            _ => 1,
                        };
                        if i + 1 + clen < n && bytes[i + 1 + clen] == b'\'' {
                            i = i + 2 + clen;
                            continue;
                        }
                    }
                } else {
                    let mut j = i + 1;
                    while j < n {
                        if bytes[j] == b'\\' && j + 1 < n {
                            j += 2;
                        } else if bytes[j] == b'\'' {
                            j += 1;
                            break;
                        } else {
                            j += 1;
                        }
                    }
                    i = j;
                    continue;
                }
            }

            if first_code_byte.is_none() && !b.is_ascii_whitespace() {
                first_code_byte = Some(i);
            }
            if !b.is_ascii_whitespace() {
                last_code_byte = i + 1;
            }

            if b == b'{' {
                depth = depth.saturating_add(1);
                opened_brace = true;
            } else if b == b'}' {
                depth = depth.saturating_sub(1);
                if opened_brace && depth < min_depth_after_open {
                    min_depth_after_open = depth;
                }
            } else if b == b';' && !opened_brace && depth == depth_before {
                semicolon_before_open = true;
            }
            i += 1;
        }

        if !rust_mode && in_double_string && !trim_ascii_bytes(bytes).ends_with(b"\\") {
            in_double_string = false;
        }

        let (cs, ce) = match first_code_byte {
            None => (ls as u32, ls as u32),
            Some(st) => ((ls + st) as u32, (ls + last_code_byte.min(n)) as u32),
        };
        out.push(ScannedLine {
            depth_before,
            depth_after: depth,
            min_depth_after_open,
            opened_brace,
            semicolon_before_open,
            code_start: cs,
            code_end: ce,
        });
    }
    out
}

fn find_brace_item_end(scanned: &[ScannedLine], start_idx: usize) -> usize {
    let start_depth = scanned[start_idx].depth_before;
    let mut opened = false;

    for (i, sc) in scanned.iter().enumerate().skip(start_idx) {
        if !opened {
            if sc.semicolon_before_open && sc.depth_before == start_depth {
                return i + 1;
            }
            if sc.opened_brace {
                opened = true;
                if sc.min_depth_after_open <= start_depth || sc.depth_after <= start_depth {
                    return i + 1;
                }
            } else if i >= start_idx + 24 {
                return start_idx + 1;
            }
        } else if sc.depth_after <= start_depth
            || (sc.opened_brace && sc.min_depth_after_open <= start_depth)
        {
            return i + 1;
        }
    }
    scanned.len()
}

fn compact_signature_bytes(raw: &[u8]) -> String {
    let s = String::from_utf8_lossy(raw);
    let mut cut = s.as_ref();
    if let Some(idx) = cut.find('{') {
        cut = &cut[..idx];
    }
    if let Some(idx) = cut.find(';') {
        cut = &cut[..idx];
    }
    let mut out = String::new();
    let mut prev_ws = false;
    let mut count = 0usize;
    for ch in cut.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
                count += 1;
            }
        } else {
            out.push(ch);
            prev_ws = false;
            count += 1;
        }
        if count >= MAX_SIG_CHARS {
            out.push_str("...");
            break;
        }
    }
    out.trim_end().to_string()
}

fn strip_rust_prefix_bytes(mut s: &[u8]) -> &[u8] {
    loop {
        s = trim_ascii_start_bytes(s);
        if let Some(rest) = s.strip_prefix(b"pub(") {
            if let Some(close) = rest.iter().position(|&b| b == b')') {
                s = &rest[close + 1..];
                continue;
            }
        }
        if let Some(rest) = s.strip_prefix(b"pub") {
            if rest.first().is_some_and(u8::is_ascii_whitespace) {
                s = rest;
                continue;
            }
        }
        if let Some(rest) = s.strip_prefix(b"default") {
            if rest.first().is_some_and(u8::is_ascii_whitespace) {
                s = rest;
                continue;
            }
        }
        if let Some(rest) = s.strip_prefix(b"unsafe") {
            if rest.first().is_some_and(u8::is_ascii_whitespace) {
                s = rest;
                continue;
            }
        }
        if let Some(rest) = s.strip_prefix(b"async") {
            if rest.first().is_some_and(u8::is_ascii_whitespace) {
                s = rest;
                continue;
            }
        }
        if let Some(rest) = s.strip_prefix(b"const") {
            if rest.first().is_some_and(u8::is_ascii_whitespace) {
                let after = trim_ascii_start_bytes(rest);
                if after.starts_with(b"fn ") || after.starts_with(b"unsafe ") {
                    s = after;
                    continue;
                }
            }
        }
        if let Some(rest) = s.strip_prefix(b"extern") {
            if rest.first().is_some_and(u8::is_ascii_whitespace) {
                let after = trim_ascii_start_bytes(rest);
                if let Some(qrest) = after.strip_prefix(b"\"") {
                    if let Some(endq) = qrest.iter().position(|&b| b == b'"') {
                        s = &qrest[endq + 1..];
                        continue;
                    }
                } else {
                    s = after;
                    continue;
                }
            }
        }
        break;
    }
    trim_ascii_start_bytes(s)
}

#[inline]
fn starts_with_kw_bytes(s: &[u8], kw: &[u8]) -> bool {
    if let Some(rest) = s.strip_prefix(kw) {
        match rest.first() {
            None => true,
            Some(&b) => b.is_ascii_whitespace() || b == b'<' || b == b'(',
        }
    } else {
        false
    }
}

fn is_test_attr_bytes(b: &[u8]) -> bool {
    let mut compact = [0u8; 64];
    let mut len = 0usize;
    for &c in b {
        if !c.is_ascii_whitespace() {
            if len < compact.len() {
                compact[len] = c;
                len += 1;
            }
        }
    }
    let s = &compact[..len];
    s == b"#[test]"
        || s == b"#[rstest]"
        || s.ends_with(b"::test]")
        || s.windows(7).any(|w| w == b"::test(")
}

fn extract_rust(buf: &[u8], spans: &[(usize, usize)]) -> Vec<OutlineItem> {
    let scanned = scan_brace_lines(buf, spans, true);
    let mut items = Vec::new();
    let mut pending_test = false;
    let mut fn_body_ends: Vec<usize> = Vec::new();

    for (idx, sc) in scanned.iter().enumerate() {
        let line_no = idx + 1;
        fn_body_ends.retain(|&end| line_no <= end);
        let in_fn_body = !fn_body_ends.is_empty();

        let code_trimmed = &buf[sc.code_start as usize..sc.code_end as usize];
        if code_trimmed.is_empty() {
            continue;
        }
        if code_trimmed.starts_with(b"#[") {
            if is_test_attr_bytes(code_trimmed) {
                pending_test = true;
            }
            continue;
        }

        let after = strip_rust_prefix_bytes(code_trimmed);
        let kind = if starts_with_kw_bytes(after, b"fn") {
            Some("fn")
        } else if starts_with_kw_bytes(after, b"struct") {
            Some("struct")
        } else if starts_with_kw_bytes(after, b"enum") {
            Some("enum")
        } else if starts_with_kw_bytes(after, b"trait") {
            Some("trait")
        } else if starts_with_kw_bytes(after, b"impl") {
            Some("impl")
        } else if starts_with_kw_bytes(after, b"mod") {
            Some("mod")
        } else if !in_fn_body && starts_with_kw_bytes(after, b"const") {
            Some("const")
        } else if !in_fn_body && starts_with_kw_bytes(after, b"static") {
            Some("static")
        } else if !in_fn_body && starts_with_kw_bytes(after, b"type") {
            Some("type")
        } else {
            None
        };

        let Some(kind) = kind else {
            pending_test = false;
            continue;
        };

        let end_line = find_brace_item_end(&scanned, idx);
        let (ls, le) = spans[idx];
        let raw_sig = compact_signature_bytes(&buf[ls..le]);
        let label = if kind == "fn" && pending_test {
            format!("#[test] {raw_sig}")
        } else {
            raw_sig
        };
        pending_test = false;

        if kind == "fn" {
            fn_body_ends.push(end_line);
        }

        items.push(OutlineItem {
            start_line: line_no,
            end_line,
            depth: sc.depth_before as usize,
            label,
        });
    }
    items
}

fn strip_cstyle_prefix_bytes(mut s: &[u8]) -> &[u8] {
    loop {
        s = trim_ascii_start_bytes(s);
        let mut matched = false;
        for kw in [
            &b"export"[..],
            b"default",
            b"declare",
            b"abstract",
            b"async",
            b"public",
            b"private",
            b"protected",
            b"readonly",
            b"override",
            b"static",
            b"inline",
            b"virtual",
            b"constexpr",
            b"get",
            b"set",
            b"extern",
        ] {
            if let Some(rest) = s.strip_prefix(kw) {
                if rest.first().is_some_and(u8::is_ascii_whitespace) {
                    s = trim_ascii_start_bytes(rest);
                    if kw == b"extern" {
                        if let Some(q) = s.strip_prefix(b"\"") {
                            if let Some(endq) = q.iter().position(|&b| b == b'"') {
                                s = &q[endq + 1..];
                            }
                        }
                    }
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            break;
        }
    }
    trim_ascii_start_bytes(s)
}

fn is_c_control_keyword(ident: &[u8]) -> bool {
    matches!(
        ident,
        b"if"
            | b"for"
            | b"while"
            | b"switch"
            | b"catch"
            | b"return"
            | b"sizeof"
            | b"typeof"
            | b"else"
            | b"do"
            | b"new"
            | b"delete"
            | b"typedef"
            | b"try"
            | b"finally"
            | b"throw"
            | b"case"
    )
}

fn looks_like_c_fn_def(code_trimmed: &[u8], scanned: &[ScannedLine], idx: usize) -> bool {
    if code_trimmed.starts_with(b"#")
        || code_trimmed.starts_with(b"using ")
        || code_trimmed.starts_with(b"typedef ")
        || code_trimmed.starts_with(b"return ")
        || code_trimmed.contains(&b'=')
        || code_trimmed.ends_with(b";")
    {
        return false;
    }
    let Some(paren_pos) = code_trimmed.iter().position(|&b| b == b'(') else {
        return false;
    };
    let before_paren = trim_ascii_bytes(&code_trimmed[..paren_pos]);
    if before_paren.is_empty() {
        return false;
    }
    let mut end = before_paren.len();
    while end > 0 && (is_ident_byte(before_paren[end - 1]) || before_paren[end - 1] == b':') {
        end -= 1;
    }
    let ident = &before_paren[end..];
    if ident.is_empty() || is_c_control_keyword(ident) {
        return false;
    }
    if trim_ascii_bytes(&before_paren[..end]).is_empty() {
        return false;
    }
    let start_depth = scanned[idx].depth_before;
    for sc in scanned.iter().skip(idx).take(10) {
        if sc.opened_brace {
            return true;
        }
        if sc.semicolon_before_open && sc.depth_before == start_depth {
            return false;
        }
    }
    false
}

fn looks_like_class_method(code_trimmed: &[u8], scanned: &[ScannedLine], idx: usize) -> bool {
    if code_trimmed.starts_with(b"#")
        || code_trimmed.starts_with(b"@")
        || code_trimmed.starts_with(b"using ")
        || code_trimmed.starts_with(b"typedef ")
        || code_trimmed.starts_with(b"return ")
        || code_trimmed.ends_with(b";")
    {
        return false;
    }
    let after = strip_cstyle_prefix_bytes(code_trimmed);
    let Some(paren_pos) = after.iter().position(|&b| b == b'(') else {
        return false;
    };
    let mut before_paren = trim_ascii_bytes(&after[..paren_pos]);
    if before_paren.is_empty()
        || before_paren.contains(&b'=')
        || before_paren.contains(&b';')
        || before_paren.contains(&b'.')
        || before_paren.contains(&b',')
        || before_paren.contains(&b'[')
    {
        return false;
    }
    if before_paren.ends_with(b">") {
        if let Some(lt) = before_paren.iter().position(|&b| b == b'<') {
            before_paren = trim_ascii_bytes(&before_paren[..lt]);
        }
    }
    let mut end = before_paren.len();
    while end > 0
        && (is_ident_byte(before_paren[end - 1])
            || before_paren[end - 1] == b'$'
            || before_paren[end - 1] == b'~'
            || before_paren[end - 1] == b':')
    {
        end -= 1;
    }
    let ident = &before_paren[end..];
    if ident.is_empty() || is_c_control_keyword(ident) {
        return false;
    }
    let first = ident[0];
    if !(first.is_ascii_alphabetic() || first == b'_' || first == b'$' || first == b'~') {
        return false;
    }
    let start_depth = scanned[idx].depth_before;
    for sc in scanned.iter().skip(idx).take(10) {
        if sc.opened_brace {
            return true;
        }
        if sc.semicolon_before_open && sc.depth_before == start_depth {
            return false;
        }
    }
    false
}

fn extract_cstyle(buf: &[u8], spans: &[(usize, usize)]) -> Vec<OutlineItem> {
    let scanned = scan_brace_lines(buf, spans, false);
    let mut items = Vec::new();
    let mut fn_body_ends: Vec<usize> = Vec::new();
    let mut class_body_ends: Vec<usize> = Vec::new();

    for (idx, sc) in scanned.iter().enumerate() {
        let line_no = idx + 1;
        fn_body_ends.retain(|&end| line_no <= end);
        class_body_ends.retain(|&end| line_no <= end);
        let in_fn_body = !fn_body_ends.is_empty();
        let in_class_body = !class_body_ends.is_empty();
        let code_trimmed = &buf[sc.code_start as usize..sc.code_end as usize];
        if code_trimmed.is_empty() || code_trimmed.starts_with(b"#") {
            continue;
        }

        let after = strip_cstyle_prefix_bytes(code_trimmed);
        let is_cuda = code_trimmed.starts_with(b"__global__")
            || code_trimmed.starts_with(b"__device__")
            || code_trimmed.starts_with(b"__host__");
        let is_class_or_struct =
            starts_with_kw_bytes(after, b"class") || starts_with_kw_bytes(after, b"struct");
        let is_arrow = !in_fn_body
            && sc.depth_before <= 1
            && (starts_with_kw_bytes(after, b"const")
                || starts_with_kw_bytes(after, b"let")
                || starts_with_kw_bytes(after, b"var"))
            && (code_trimmed.windows(2).any(|w| w == b"=>")
                || (sc.depth_before == 0
                    && code_trimmed.contains(&b'=')
                    && scanned
                        .iter()
                        .skip(idx)
                        .take(5)
                        .any(|s| {
                            let seg = &buf[s.code_start as usize..s.code_end as usize];
                            seg.windows(2).any(|w| w == b"=>")
                        })));
        let is_c_fn = sc.depth_before == 0
            && !in_fn_body
            && looks_like_c_fn_def(code_trimmed, &scanned, idx);
        let is_class_method = sc.depth_before == 1
            && in_class_body
            && !in_fn_body
            && !is_class_or_struct
            && !starts_with_kw_bytes(after, b"function")
            && looks_like_class_method(code_trimmed, &scanned, idx);
        let matched = is_cuda
            || starts_with_kw_bytes(after, b"function")
            || is_class_or_struct
            || starts_with_kw_bytes(after, b"interface")
            || starts_with_kw_bytes(after, b"enum")
            || starts_with_kw_bytes(after, b"namespace")
            || (!in_fn_body
                && starts_with_kw_bytes(after, b"type")
                && code_trimmed.contains(&b'='))
            || is_arrow
            || is_c_fn
            || is_class_method;

        if !matched {
            continue;
        }
        let end_line = find_brace_item_end(&scanned, idx);
        if is_class_or_struct {
            class_body_ends.push(end_line);
        }
        if is_cuda
            || starts_with_kw_bytes(after, b"function")
            || is_arrow
            || is_c_fn
            || is_class_method
        {
            fn_body_ends.push(end_line);
        }
        let (ls, le) = spans[idx];
        items.push(OutlineItem {
            start_line: line_no,
            end_line,
            depth: sc.depth_before as usize,
            label: compact_signature_bytes(&buf[ls..le]),
        });
    }
    items
}

fn leading_indent(line: &[u8]) -> usize {
    let mut cols = 0usize;
    for &b in line {
        match b {
            b' ' => cols += 1,
            b'\t' => cols += 4,
            _ => break,
        }
    }
    cols
}

fn count_triple(line: &[u8], delim: &[u8; 3]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    while i + 3 <= line.len() {
        if &line[i..i + 3] == delim {
            count += 1;
            i += 3;
        } else {
            i += 1;
        }
    }
    count
}

fn extract_python(buf: &[u8], spans: &[(usize, usize)]) -> Vec<OutlineItem> {
    let mut items = Vec::new();
    let mut in_triple: Option<&[u8; 3]> = None;
    let mut indents: Vec<Option<usize>> = Vec::with_capacity(spans.len());
    let mut candidates: Vec<(usize, usize, String)> = Vec::new();

    for (idx, &(ls, le)) in spans.iter().enumerate() {
        let line = &buf[ls..le];
        let trimmed = trim_ascii_bytes(line);
        if let Some(delim) = in_triple {
            indents.push(None);
            if count_triple(trimmed, delim) % 2 == 1 {
                in_triple = None;
            }
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with(b"#") {
            indents.push(None);
            continue;
        }
        let ind = leading_indent(line);
        indents.push(Some(ind));

        for delim in [b"\"\"\"", b"'''"] {
            if count_triple(trimmed, delim) % 2 == 1 {
                in_triple = Some(delim);
                break;
            }
        }

        if trimmed.starts_with(b"def ")
            || trimmed.starts_with(b"async def ")
            || trimmed.starts_with(b"class ")
        {
            let sig = trimmed.strip_suffix(b":").unwrap_or(trimmed);
            candidates.push((idx, ind, compact_signature_bytes(sig)));
        }
    }

    for (start_idx, item_ind, label) in candidates {
        let mut last_body = start_idx + 1;
        for (j, ind_opt) in indents.iter().enumerate().skip(start_idx + 1) {
            if let Some(ind) = ind_opt {
                if *ind <= item_ind {
                    break;
                }
                last_body = j + 1;
            }
        }
        items.push(OutlineItem {
            start_line: start_idx + 1,
            end_line: last_body,
            depth: item_ind / 4,
            label,
        });
    }
    items
}

fn extract_markdown(buf: &[u8], spans: &[(usize, usize)]) -> Vec<OutlineItem> {
    let mut headings: Vec<(usize, usize, String)> = Vec::new();
    let mut in_fence = false;
    for (idx, &(ls, le)) in spans.iter().enumerate() {
        let trimmed = trim_ascii_start_bytes(&buf[ls..le]);
        if trimmed.starts_with(b"```") || trimmed.starts_with(b"~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let hashes = trimmed.iter().take_while(|&&b| b == b'#').count();
        if (1..=4).contains(&hashes) {
            let rest = &trimmed[hashes..];
            if rest.first().is_some_and(|&b| b == b' ' || b == b'\t') {
                headings.push((idx + 1, hashes, compact_signature_bytes(trimmed)));
            }
        }
    }

    let total = spans.len().max(1);
    let mut items = Vec::with_capacity(headings.len());
    for i in 0..headings.len() {
        let (start_line, level, ref label) = headings[i];
        let mut end_line = total;
        for &(next_start, next_level, _) in headings.iter().skip(i + 1) {
            if next_level <= level {
                end_line = next_start.saturating_sub(1).max(start_line);
                break;
            }
        }
        items.push(OutlineItem {
            start_line,
            end_line,
            depth: level.saturating_sub(1),
            label: label.clone(),
        });
    }
    items
}

fn parse_input(raw: Vec<u8>) -> (String, String, Vec<u8>, Vec<(usize, usize)>) {
    let trimmed_start = raw
        .iter()
        .position(|&b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
        .unwrap_or(raw.len());
    if raw.get(trimmed_start) == Some(&b'{') {
        let mut parser = FastJsonInput::new(&raw[trimmed_start..]);
        if let Ok((input, path, Some((content_bytes, spans)))) = parser.parse_top_obj() {
            let p = path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("<stdin>")
                .to_string();
            let f = input.unwrap_or_default().trim().to_string();
            return (p, f, content_bytes, spans);
        }
    }
    let spans = split_raw_lines(&raw);
    ("<stdin>".to_string(), String::new(), raw, spans)
}

fn main() {
    let mut buf = Vec::with_capacity(64 * 1024);
    let _ = io::stdin().lock().read_to_end(&mut buf);

    let (path, filter, content, spans) = parse_input(buf);
    let total_lines = spans.len();
    let lang = detect_lang(&path, &content, &spans);

    let all_items = match lang {
        Lang::Rust => extract_rust(&content, &spans),
        Lang::CStyle => extract_cstyle(&content, &spans),
        Lang::Python => extract_python(&content, &spans),
        Lang::Markdown => extract_markdown(&content, &spans),
    };

    let filter_lower = filter.to_ascii_lowercase();
    let filtered: Vec<&OutlineItem> = if filter_lower.is_empty() {
        all_items.iter().collect()
    } else {
        all_items
            .iter()
            .filter(|it| it.label.to_ascii_lowercase().contains(&filter_lower))
            .collect()
    };

    if filter_lower.is_empty() {
        println!(
            "[code_outline: {path} ({total_lines} lines, {} items)]",
            filtered.len()
        );
    } else {
        println!(
            "[code_outline: {path} ({total_lines} lines, {} items, filter=\"{filter}\")]",
            filtered.len()
        );
    }

    for item in filtered.iter().take(MAX_OUTLINE_ITEMS) {
        let indent = "  ".repeat(item.depth.min(4));
        println!(
            "{}..{}: {indent}{}",
            item.start_line, item.end_line, item.label
        );
    }

    if filtered.len() > MAX_OUTLINE_ITEMS {
        println!(
            "... ({} more items; pass input=\"<filter>\" to narrow)",
            filtered.len() - MAX_OUTLINE_ITEMS
        );
    }
}
