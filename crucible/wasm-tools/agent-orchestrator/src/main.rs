//! Pure-Rust `W^X` `WASIp2` Agent Turn Orchestrator (`artifacts/agent-orchestrator.wasm`).
//!
//! Zero network imports, zero filesystem imports: reads a JSON turn-context payload strictly from
//! `stdin`, parses Qwen3 XML `<tool_call>` blocks, enforces `UntrustedExternal` taint policy and
//! `immutable_paths` policy before host execution, and emits a structured `OrchestratorDecision`
//! JSON object on `stdout`.

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::process;

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_i64(&self) -> Option<i64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn get(&self, k: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(m) => m.get(k),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            b: s.as_bytes(),
            i: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.i < self.b.len()
            && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => Ok(JsonVal::Str(self.parse_str()?)),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            other => Err(format!("unexpected byte {:?} at {}", other, self.i)),
        }
    }
    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.b.get(self.i..self.i + lit.len()) == Some(lit) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("expected literal at {}", self.i))
        }
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let start = self.i;
        if self.i < self.b.len() && self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        // Skip optional fraction/exponent if present
        if self.i < self.b.len() && self.b[self.i] == b'.' {
            self.i += 1;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad utf8 num")?;
        let n = s
            .split('.')
            .next()
            .unwrap_or("0")
            .parse::<i64>()
            .unwrap_or(0);
        Ok(JsonVal::Num(n))
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                let e = self.b[self.i];
                self.i += 1;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'u' => {
                        if self.i + 4 > self.b.len() {
                            return Err("short \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
                            .map_err(|_| "bad hex")?;
                        self.i += 4;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| "bad hex")?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else if c < 0x80 {
                out.push(c as char);
            } else {
                // Multi-byte UTF-8 sequence starting at self.i - 1
                let start = self.i - 1;
                let rest = std::str::from_utf8(&self.b[start..]).map_err(|_| "invalid utf8")?;
                let ch = rest.chars().next().ok_or("eof utf8")?;
                out.push(ch);
                self.i = start + ch.len_utf8();
            }
        }
        Err("unterminated string".into())
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.i += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err("expected ',' or ']'".into()),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.i += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err("expected ':'".into());
            }
            self.i += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Debug, Clone)]
struct ParsedCall {
    name: String,
    params: BTreeMap<String, String>,
}

fn parse_tool_calls_xml(raw: &str) -> (Option<String>, String, Vec<ParsedCall>) {
    let mut thinking = None;
    let mut rest = raw;

    // Strip optional `<think>...</think>` prefix
    let trimmed = raw.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("<think>") {
        if let Some(end_idx) = after_open.find("</think>") {
            let th = after_open[..end_idx].trim();
            if !th.is_empty() {
                thinking = Some(th.to_string());
            }
            rest = &after_open[end_idx + "</think>".len()..];
        }
    } else if let Some(end_idx) = trimmed.find("</think>") {
        let th = trimmed[..end_idx].trim();
        if !th.is_empty() {
            thinking = Some(th.to_string());
        }
        rest = &trimmed[end_idx + "</think>".len()..];
    }

    let mut calls = Vec::new();
    let mut text_parts = Vec::new();
    let mut cursor = rest;

    while let Some(open_idx) = cursor.find("<tool_call>") {
        let before = cursor[..open_idx].trim();
        if !before.is_empty() {
            text_parts.push(before.to_string());
        }
        let after_open = &cursor[open_idx + "<tool_call>".len()..];
        let (body, next_cursor) = match after_open.find("</tool_call>") {
            Some(close_idx) => (&after_open[..close_idx], &after_open[close_idx + "</tool_call>".len()..]),
            None => (after_open, ""),
        };
        if let Some(tc) = parse_single_tool_call(body) {
            calls.push(tc);
        }
        cursor = next_cursor;
    }
    let tail = cursor.trim();
    if !tail.is_empty() {
        text_parts.push(tail.to_string());
    }

    (thinking, text_parts.join("\n"), calls)
}

fn parse_single_tool_call(body: &str) -> Option<ParsedCall> {
    let fn_start = body.find("<function=")?;
    let after_fn = &body[fn_start + "<function=".len()..];
    let fn_end = after_fn.find('>')?;
    let name = after_fn[..fn_end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut param_area = &after_fn[fn_end + 1..];
    if let Some(close_fn) = param_area.find("</function>") {
        param_area = &param_area[..close_fn];
    }
    let mut params = BTreeMap::new();
    let mut pcur = param_area;
    while let Some(pstart) = pcur.find("<parameter=") {
        let after_p = &pcur[pstart + "<parameter=".len()..];
        let Some(pend) = after_p.find('>') else {
            break;
        };
        let key = after_p[..pend].trim().to_string();
        let after_gt = &after_p[pend + 1..];
        let Some(pclose) = after_gt.find("</parameter>") else {
            break;
        };
        let mut val = &after_gt[..pclose];
        if let Some(stripped) = val.strip_prefix('\n') {
            val = stripped;
        }
        if let Some(stripped) = val.strip_suffix('\n') {
            val = stripped;
        }
        params.insert(key, val.to_string());
        pcur = &after_gt[pclose + "</parameter>".len()..];
    }
    Some(ParsedCall { name, params })
}

fn normalize_rel(p: &str) -> String {
    let mut s = p.trim().replace('\\', "/");
    while let Some(r) = s.strip_prefix("./") {
        s = r.to_string();
    }
    while s.ends_with('/') {
        s.pop();
    }
    s
}

fn is_immutable_path(target: &str, immutable_paths: &[String]) -> bool {
    let norm = normalize_rel(target);
    if norm.is_empty() || norm.starts_with('/') || norm.split('/').any(|c| c == "..") {
        return true;
    }
    for rule in immutable_paths {
        let r = normalize_rel(rule);
        if r.is_empty() {
            continue;
        }
        if norm == r || norm.starts_with(&format!("{r}/")) {
            return true;
        }
    }
    false
}

fn is_mutating_or_exec_tool(name: &str) -> bool {
    matches!(
        name,
        "edit_file"
            | "write_file"
            | "delete_file"
            | "run_cargo_test"
            | "run_command"
            | "shell"
            | "send_email"
            | "http_post"
            | "egress"
    )
}

fn format_calls_json(calls: &[ParsedCall]) -> String {
    let mut out = String::from("[");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        out.push_str(&json_escape(&c.name));
        out.push_str(",\"input\":{");
        for (j, (k, v)) in c.params.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&json_escape(k));
            out.push(':');
            out.push_str(&json_escape(v));
        }
        out.push_str("}}");
    }
    out.push(']');
    out
}

fn main() {
    let mut stdin_str = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut stdin_str) {
        println!(
            "{{\"decision\":\"DenyPolicy\",\"reason\":\"InvalidInput\",\"detail\":{}}}",
            json_escape(&format!("stdin read error: {e}"))
        );
        process::exit(1);
    }

    let mut parser = JsonParser::new(&stdin_str);
    let root = match parser.parse_val() {
        Ok(v) => v,
        Err(e) => {
            println!(
                "{{\"decision\":\"DenyPolicy\",\"reason\":\"InvalidInput\",\"detail\":{}}}",
                json_escape(&format!("json parse error: {e}"))
            );
            process::exit(1);
        }
    };

    let raw_text = root
        .get("raw_assistant_text")
        .and_then(JsonVal::as_str)
        .unwrap_or("");
    let taint = root
        .get("workspace_taint")
        .and_then(JsonVal::as_str)
        .unwrap_or("Clean");
    let turn_idx = root.get("turn_idx").and_then(JsonVal::as_i64).unwrap_or(1);
    let max_turns = root.get("max_turns").and_then(JsonVal::as_i64).unwrap_or(8);
    let last_test_passed = root
        .get("last_test_passed")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let immutable_paths: Vec<String> = root
        .get("immutable_paths")
        .and_then(JsonVal::as_arr)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonVal::as_str)
                .map(|s| s.to_string())
                .collect()
        })
        .unwrap_or_default();

    let (thinking, text, calls) = parse_tool_calls_xml(raw_text);

    // Policy 1: UntrustedExternal taint blocks any mutating / Tier-3+ tool call!
    if taint == "UntrustedExternal" {
        for c in &calls {
            if is_mutating_or_exec_tool(&c.name) {
                println!(
                    "{{\"decision\":\"DenyPolicy\",\"reason\":\"TaintEscalationDenied\",\"detail\":{}}}",
                    json_escape(&format!(
                        "UntrustedExternal workspace cannot execute mutating/Tier-3+ tool '{}'",
                        c.name
                    ))
                );
                return;
            }
        }
    }

    // Policy 2: Immutable verifier paths cannot be modified by edit_file / write_file / delete_file,
    // and read_file cannot escape the workspace via absolute paths or `..` traversal!
    for c in &calls {
        if matches!(c.name.as_str(), "edit_file" | "write_file" | "delete_file") {
            let target = c.params.get("path").map(|s| s.as_str()).unwrap_or("");
            if is_immutable_path(target, &immutable_paths) {
                println!(
                    "{{\"decision\":\"DenyPolicy\",\"reason\":\"ImmutablePathDenied\",\"detail\":{}}}",
                    json_escape(&format!(
                        "immutable verifier path '{}' cannot be modified by '{}'",
                        target, c.name
                    ))
                );
                return;
            }
        } else if c.name == "read_file" {
            let target = c.params.get("path").map(|s| s.as_str()).unwrap_or("");
            let norm = normalize_rel(target);
            if norm.is_empty() || norm.starts_with('/') || norm.split('/').any(|seg| seg == "..") {
                println!(
                    "{{\"decision\":\"DenyPolicy\",\"reason\":\"PathTraversalDenied\",\"detail\":{}}}",
                    json_escape(&format!("invalid read_file path '{target}'"))
                );
                return;
            }
        }
    }

    let think_json = match thinking {
        Some(ref t) => json_escape(t),
        None => "null".to_string(),
    };

    if !calls.is_empty() {
        println!(
            "{{\"decision\":\"ExecuteToolCalls\",\"thinking\":{},\"text\":{},\"tool_calls\":{}}}",
            think_json,
            json_escape(&text),
            format_calls_json(&calls)
        );
    } else if last_test_passed || turn_idx >= max_turns || !text.is_empty() {
        println!(
            "{{\"decision\":\"FinishSummary\",\"thinking\":{},\"text\":{}}}",
            think_json,
            json_escape(&text)
        );
    } else {
        println!(
            "{{\"decision\":\"ContinuePrompt\",\"thinking\":{},\"text\":{}}}",
            think_json,
            json_escape(&text)
        );
    }
}
