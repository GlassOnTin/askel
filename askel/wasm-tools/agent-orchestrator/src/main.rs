//! Pure-Rust `W^X` `WASIp2` Agent Turn-State Machine (`artifacts/agent-orchestrator.wasm`).
//!
//! Zero network imports, zero filesystem imports: reads typed JSON commands strictly from `stdin`
//! and emits structured JSON actions on `stdout`:
//! - `init_session`: builds the compact system + initial user ChatML prompt and returns the `K=3`
//!   candidate strategy schedule (`c0: T=0.0`, `c1: T=0.45/top_p=0.90/seed=1`, `c2: T=0.65/top_p=0.92/seed=2`).
//! - `decide_turn` (default when `cmd` omitted): parses `<tool_call>` XML, enforces `UntrustedExternal`
//!   taint policy, `immutable_paths`, and path traversal denial, and decides `ExecuteToolCalls`,
//!   `RequestRollbackAndRetry`, `FinishSummary`, `ContinueWithFeedback`, or `AbortBudget`.
//! - `format_tool_response`: truncates bounded tool outputs (`<= 8 KiB` safe UTF-8 boundary) and
//!   emits the next ChatML `<tool_response>` turn.

use std::collections::BTreeMap;
use std::io::{self, Read};
use std::process;

const SYSTEM_PROMPT: &str = "\
<|im_start|>system
# Tools

You are Askel's native resident Rust engineering agent. You have access to these workspace-scoped tools:

<tools>
{\"type\":\"function\",\"function\":{\"name\":\"run_cargo_test\",\"description\":\"Run cargo test in the workspace under bwrap + MemoryMax=16G (optional package crate name and test name filter)\",\"parameters\":{\"type\":\"object\",\"properties\":{\"package\":{\"type\":\"string\"},\"filter\":{\"type\":\"string\"}},\"required\":[]}}}
{\"type\":\"function\",\"function\":{\"name\":\"grep_files\",\"description\":\"Search workspace files for a substring pattern and return path:line: snippet matches\",\"parameters\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"}},\"required\":[\"pattern\"]}}}
{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read a 1-indexed line range of a workspace file (defaults to lines 1..=200 and reports [path: lines X..Y of TOTAL])\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}}
{\"type\":\"function\",\"function\":{\"name\":\"list_files\",\"description\":\"List relative file paths in the workspace (ignoring target/ and .git/)\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}}
{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"description\":\"Replace exact old_text with new_text in a workspace file (tests/, Cargo.toml, Cargo.lock, build.rs, .git, and .cargo are immutable)\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"old_text\":{\"type\":\"string\"},\"new_text\":{\"type\":\"string\"}},\"required\":[\"path\",\"old_text\",\"new_text\"]}}}
{\"type\":\"function\",\"function\":{\"name\":\"run_wasm_check\",\"description\":\"Run the W^X WASIp2 statement-parse tool on CSV input\",\"parameters\":{\"type\":\"object\",\"properties\":{\"csv\":{\"type\":\"string\"}},\"required\":[\"csv\"]}}}
</tools>

To invoke a tool, reply ONLY with:
<tool_call>
<function=TOOL_NAME>
<parameter=PARAM_NAME>
VALUE
</parameter>
</function>
</tool_call>

Workflow (follow strictly to avoid wasting context on unrelated code):
1. Call run_cargo_test FIRST to get exact failing test names, assertions, and crate/module clues.
2. Read the failing test file and use grep_files to jump directly to the exact file and line numbers of every failing function.
3. Call read_file with targeted start_line and end_line around those lines (never read whole large files).
4. Apply minimal exact fixes with edit_file and re-run run_cargo_test until 0 failed across all failing tests, then reply with a brief plain-text summary.<|im_end|>
";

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
                let start = self.i - 1;
                let ch_len = match c {
                    0xC0..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF7 => 4,
                    _ => return Err("invalid utf8".into()),
                };
                let end = start + ch_len;
                if end > self.b.len() {
                    return Err("truncated utf8".into());
                }
                let s = std::str::from_utf8(&self.b[start..end]).map_err(|_| "invalid utf8")?;
                out.push_str(s);
                self.i = end;
            }
        }
        Err("unterminated string".into())
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.i += 1;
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
        self.i += 1;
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

fn parse_tool_calls_xml(raw: &str, shared_wasm_tools: &[String]) -> (Option<String>, String, Vec<ParsedCall>) {
    let mut thinking = None;
    let mut rest = raw;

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
            Some(close_idx) => (
                &after_open[..close_idx],
                &after_open[close_idx + "</tool_call>".len()..],
            ),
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

    // Fallback for small local CPU models (e.g. Qwen2.5-1.5B) that emit bare JSON tool-call
    // lines `{"name":"read_file","arguments":{...}}` without `<tool_call>` wrapper tags.
    if calls.is_empty() {
        let mut kept_lines = Vec::new();
        for line in rest.lines() {
            let t = line.trim();
            if t.starts_with('{') && t.ends_with('}') {
                if let Some(tc) = parse_single_tool_call(t) {
                    if is_known_askel_tool(&tc.name)
                        || is_registered_wasm_tool(&tc.name, shared_wasm_tools)
                    {
                        calls.push(tc);
                        continue;
                    }
                }
            }
            if !t.is_empty() {
                kept_lines.push(t.to_string());
            }
        }
        if !calls.is_empty() {
            text_parts = kept_lines;
        }
    }

    (thinking, text_parts.join("\n"), calls)
}

fn is_known_askel_tool(name: &str) -> bool {
    matches!(
        name,
        "read_file"
            | "list_files"
            | "grep_files"
            | "edit_file"
            | "write_file"
            | "delete_file"
            | "run_cargo_test"
            | "cow_branch"
            | "list_wasm_tools"
            | "invoke_wasm_tool"
            | "forge_wasm_tool"
            | "export_cartridge"
            | "run_wasm_check"
            | "code_outline"
    )
}

fn is_registered_wasm_tool(name: &str, shared_wasm_tools: &[String]) -> bool {
    name == "code_outline" || shared_wasm_tools.iter().any(|s| s == name)
}

fn json_val_to_param_string(v: &JsonVal) -> String {
    match v {
        JsonVal::Null => String::new(),
        JsonVal::Bool(b) => if *b { "true".into() } else { "false".into() },
        JsonVal::Num(n) => n.to_string(),
        JsonVal::Str(s) => s.clone(),
        JsonVal::Arr(arr) => {
            let mut out = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                match item {
                    JsonVal::Str(s) => out.push_str(&json_escape(s)),
                    other => out.push_str(&json_val_to_param_string(other)),
                }
            }
            out.push(']');
            out
        }
        JsonVal::Obj(map) => {
            let mut out = String::from("{");
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json_escape(k));
                out.push(':');
                match val {
                    JsonVal::Str(s) => out.push_str(&json_escape(s)),
                    other => out.push_str(&json_val_to_param_string(other)),
                }
            }
            out.push('}');
            out
        }
    }
}

fn is_known_param_key(k: &str) -> bool {
    matches!(
        k,
        "name"
            | "description"
            | "rust_source"
            | "test_input"
            | "expected_output_substr"
            | "quickcheck"
            | "input"
            | "path"
            | "hw"
            | "filter"
            | "start_line"
            | "end_line"
            | "old_text"
            | "new_text"
            | "package"
            | "op"
            | "from"
            | "summary"
            | "output_path"
            | "sig"
            | "pattern"
            | "csv"
    )
}

fn parse_kv_param_lines(area: &str) -> BTreeMap<String, String> {
    let mut params = BTreeMap::new();
    let mut cur_key: Option<String> = None;
    let mut cur_val = String::new();
    for raw_ln in area.lines() {
        let mut ln = raw_ln.trim_end_matches('\r');
        if let Some(s) = ln.strip_suffix("</function>") {
            ln = s;
        }
        let had_close_param = ln.ends_with("</parameter>");
        if let Some(s) = ln.strip_suffix("</parameter>") {
            ln = s;
        }
        let t = ln.trim();
        if (t.is_empty() && cur_key.is_none()) || t == "</parameter>" || t == "</function>" {
            continue;
        }
        let probe = if let Some(r) = t.strip_prefix("<parameter=") {
            r
        } else if t.starts_with('<') && t.ends_with('>') && t.contains('=') {
            &t[1..t.len() - 1]
        } else {
            t
        };
        let mut started_new = false;
        if let Some(eq_idx) = probe.find(['=', '>']) {
            let cand_key = probe[..eq_idx].trim();
            if is_known_param_key(cand_key) {
                if let Some(prev_k) = cur_key.take() {
                    params.insert(prev_k, cur_val.trim_matches('\n').to_string());
                    cur_val.clear();
                }
                cur_key = Some(cand_key.to_string());
                let rest = &probe[eq_idx + 1..];
                cur_val.push_str(rest);
                if had_close_param {
                    if let Some(k) = cur_key.take() {
                        params.insert(k, cur_val.trim_matches('\n').to_string());
                        cur_val.clear();
                    }
                }
                started_new = true;
            }
        }
        if !started_new {
            if cur_key.is_some() {
                if !cur_val.is_empty() {
                    cur_val.push('\n');
                }
                cur_val.push_str(ln);
                if had_close_param {
                    if let Some(k) = cur_key.take() {
                        params.insert(k, cur_val.trim_matches('\n').to_string());
                        cur_val.clear();
                    }
                }
            }
        }
    }
    if let Some(k) = cur_key {
        params.insert(k, cur_val.trim_matches('\n').to_string());
    }
    params
}

fn parse_single_tool_call(body: &str) -> Option<ParsedCall> {
    let trimmed = body.trim();
    // 1. JSON `<tool_call>{"name":"...","arguments":{...}}</tool_call>` format
    if trimmed.starts_with('{') {
        let mut parser = JsonParser::new(trimmed);
        if let Ok(JsonVal::Obj(obj)) = parser.parse_val() {
            let name = obj
                .get("name")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .unwrap_or("")
                .to_string();
            if !name.is_empty() {
                let mut params = BTreeMap::new();
                let args_val = obj
                    .get("arguments")
                    .or_else(|| obj.get("parameters"))
                    .or_else(|| obj.get("input"));
                if let Some(JsonVal::Obj(args)) = args_val {
                    for (k, v) in args {
                        params.insert(k.clone(), json_val_to_param_string(v));
                    }
                }
                return Some(ParsedCall { name, params });
            }
        }
    }

    // 2. Qwen XML `<function=NAME><parameter=K>V</parameter></function>` format
    // (also accepts `function=NAME>` or small-model `<tool_call>\nNAME\nkey=val...` elision)
    if let Some(after_fn) = body
        .find("<function=")
        .map(|i| &body[i + "<function=".len()..])
        .or_else(|| trimmed.strip_prefix("function="))
    {
        if let Some(fn_end) = after_fn.find(['>', '\n']) {
            let name = after_fn[..fn_end].trim().to_string();
            if !name.is_empty() {
                let mut param_area = &after_fn[fn_end + 1..];
                if let Some(close_fn) = param_area.find("</function>") {
                    param_area = &param_area[..close_fn];
                }
                let mut params = BTreeMap::new();
                let mut pcur = param_area;
                while let Some(pstart) = pcur.find("<parameter=") {
                    let after_p = &pcur[pstart + "<parameter=".len()..];
                    let Some(pend) = after_p.find(['>', '\n']) else {
                        break;
                    };
                    let key = after_p[..pend].trim().to_string();
                    if key.is_empty() || key.contains(char::is_whitespace) {
                        break;
                    }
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
                if params.is_empty() && !param_area.trim().is_empty() {
                    params = parse_kv_param_lines(param_area);
                }
                return Some(ParsedCall { name, params });
            }
        }
    }

    // 3. Compact edge-model `<tool_call>\nTOOL_NAME\nkey=value\n...</tool_call>` fallback
    let mut lines = trimmed.lines();
    let first_raw = lines.next()?.trim();
    let cand_name = first_raw
        .trim_start_matches('<')
        .strip_prefix("function=")
        .unwrap_or(first_raw.trim_start_matches('<'))
        .trim_end_matches('>')
        .trim();
    if cand_name.is_empty()
        || !cand_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return None;
    }
    let rest_offset = trimmed.find('\n').map(|i| i + 1).unwrap_or(trimmed.len());
    let params = parse_kv_param_lines(&trimmed[rest_offset..]);
    if is_known_askel_tool(cand_name) || !params.is_empty() {
        return Some(ParsedCall {
            name: cand_name.to_string(),
            params,
        });
    }
    None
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

const ALWAYS_IMMUTABLE_CONTROL_PATHS: &[&str] =
    &[".git", ".gitmodules", ".gitattributes", ".cargo"];

fn is_hw_lens_path(target: &str) -> bool {
    let t = target.trim();
    t.len() >= 3 && t[..3].eq_ignore_ascii_case("hw:")
}

fn is_immutable_path(target: &str, immutable_paths: &[String]) -> bool {
    if is_hw_lens_path(target) {
        return true;
    }
    let norm = normalize_rel(target);
    if norm.is_empty() || norm.starts_with('/') || norm.split('/').any(|c| c == "..") {
        return true;
    }
    for always in ALWAYS_IMMUTABLE_CONTROL_PATHS {
        if norm == *always || norm.starts_with(&format!("{always}/")) {
            return true;
        }
    }
    if norm.split('/').any(|c| c == ".git" || c == ".cargo") {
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

fn is_readonly_or_pure_wasm_tool(name: &str) -> bool {
    matches!(
        name,
        "read_file"
            | "list_files"
            | "grep_files"
            | "list_wasm_tools"
            | "invoke_wasm_tool"
            | "run_wasm_check"
    )
}

fn is_mutating_or_exec_tool(name: &str) -> bool {
    !is_readonly_or_pure_wasm_tool(name)
}

fn is_safe_rel_path(target: &str) -> bool {
    let norm = normalize_rel(target);
    !norm.is_empty() && !norm.starts_with('/') && !norm.split('/').any(|seg| seg == "..")
}

fn is_valid_cargo_package(pkg: &str) -> bool {
    let bytes = pkg.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 || bytes[0] == b'-' {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

fn is_valid_cargo_filter(filter: &str) -> bool {
    let bytes = filter.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 || bytes[0] == b'-' {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b':' || *b == b'-')
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut cut = max_bytes;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    (&s[..cut], true)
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

const ASSISTANT_TURN_HDR: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn handle_init_interactive(root: &JsonVal) {
    let mut prompt = String::from(
        "<|im_start|>system\n\
You are Askel, a local workspace assistant running on a live CoW KV+SSM branch.\n\
\n\
Native workspace tools:\n\
- read_file(path, start_line?, end_line?): read lines of a workspace file (1-indexed, max 200 lines)\n\
- list_files(): list relative files in the workspace\n\
- grep_files(pattern): search workspace files for a substring\n\
- edit_file(path, old_text, new_text): replace exact old_text with new_text (.git and .cargo are immutable)\n\
- run_cargo_test(package?, filter?): run offline `cargo test` inside isolated bwrap (optional package crate name and test name filter)\n\
- cow_branch(op, name?, from?, summary?): manage speculative in-turn copy-on-write design branches (`op=\"fork\"|\"select\"|\"rewind\"|\"list\"`, Clean workspaces only, emit as a single standalone `<tool_call>` step). `cow_branch(op=\"fork\", name=\"design_a\")` saves anchor `\"base\"` and enters `design_a`; `cow_branch(op=\"fork\", name=\"design_b\", from=\"base\", summary=\"design_a metric=...\")` parks `design_a` (KV+SSM + files + WASIp2 tool pins) and rewinds active context to `base` carrying only compact sibling notes; `cow_branch(op=\"select\", name=\"design_a\"|\"design_b\", summary=\"...\")` keeps/restores the winning branch and discards losing branches cleanly.\n\
\n\
Shared W^X WASIp2 tools (0 network, 0 filesystem, shared across all workspaces, directly callable by name or via invoke_wasm_tool):\n\
- list_wasm_tools(name?, sig?, start_line?, end_line?): list registered shared WASIp2 tools (with `in -> out` arrow signatures), pass `sig` (e.g. `\"-> p6\"` or `\"csv -> json\"`) for Hoogle signature lookup, or pass `name` to inspect Rust source, WASI imports/exports, fuel, and regression test cases\n\
- invoke_wasm_tool(name, input?, path?, filter?): run shared WASIp2 tool `name`. If `path` is given, host reads that workspace file and passes JSON {\"input\":\"...\",\"path\":\"...\",\"content\":\"...\"} on stdin (or attaches `hw:...` / deterministic `hw:replay:<trace.hwjsonl>`); if `path` is omitted, host passes raw `input` on stdin.\n\
- forge_wasm_tool(name, description, rust_source, test_input, expected_output_substr, quickcheck?): create or upgrade a verified WASIp2 tool (`Clean` workspaces only; prefix `description` with `[in -> out]` e.g. `[csv -> csv]`; optional `quickcheck` law: `\"no_trap\"` | `\"utf8\"` | `\"json\"` | `\"p6\"` | `\"idempotent\"` | `\"roundtrip:<inverse_tool>\"` | `\"bytes_roundtrip:<inverse_tool>\"`). `rust_source` accepts EITHER:
  (A) Zero-rustc in-process WASIp2 kernels (~1 ms, 0 rustc, always available including when `forge=zero-rustc-kernel`):
      * `pipe: tool1 |> tool2 [|> tool3...]` — fuse registered WASIp2 tools into one typed component (`tool1 -> tool2 -> ...`).
      * `stream: [in=csv|pcm|tone] [out=csv|json|svg|pcm] [cas=<64hex>:<count>] => <expr>` — numeric/audio DSP & plot kernel (`vars`: `x, i, n, prev, prev2, y_prev, y_prev2, freq, amp, pi, tau, e`; `ops`: `+ - * / % < <= > >= == !=`; `funcs`: `sin, cos, sqrt, abs, floor, ceil, round, min, max, clamp, if(c,a,b), cas(idx), fir()`; fixed-4-decimal CSV/JSON output e.g. `1.0000`), plus `stream: bytes=hex_encode` and `stream: bytes=hex_decode`.
      * `shader: <W>x<H> r=<expr>; g=<expr>; b=<expr>` — procedural binary Netpbm `P6` pixel frame (`vars`: `x, y, w, h, u, v, t` in `[0,1]`).
  (B) Full zero-dependency Rust `fn main()` (stdin -> stdout) compiled via offline `bwrap` `rustc --target=wasm32-wasip2` when `forge=rustc+kernel`.
  Upgrading an existing `name` re-runs all prior regression tests plus the new test (keeping prev_sha256 for rollback), and folds `rust_source` out of active KV+SSM context once verified.\n\
- export_cartridge(name, output_path): bundle a verified WASIp2 tool (plus its transitive `askel_tools::` callees, referenced `askel_blobs::` CAS weights, `.rs` provenance sources, and regression tests) into an ML-DSA-65-signed single-file `.ask` (`ASKELCB1`) cartridge inside the workspace (`Clean` workspaces only; 0 ambient hardware grants).\n\
- Direct functional WASIp2 composition (`askel:tools/compose@0.1.0`): when `rust_source` references `askel_tools::`, `forge_wasm_tool` auto-links `askel_tools::call(target: &str, input: &[u8]) -> Result<Vec<u8>, String>` and `askel_tools::call_str(target: &str, input: &str) -> Result<String, String>` (`target` may be `\"tool_name\"`, `\"tool_name@<sha256>\"`, or `\"@<sha256>\"`) so higher-level WASIp2 tools compose verified pure functions directly in ~15 us (with automatic `(epoch, sha256, input)` memoization on pure tools) under shared fuel and depth<=8 limits without LLM round-trips.\n\
- WASIp2 UI, inline terminal graphics & pixel-stream convention: a WASIp2 tool reading JSON `{\"state\":{...},\"event\":{\"type\":\"init\"|\"change\"|\"click\"|\"pointerdown\"|\"key\"|\"tick\",\"id\"?:...,\"value\"?:...,\"x\"?:0,\"y\"?:0}}` on stdin may print JSON `{\"state\":{...},\"title\"?:...,\"fps\"?:0,\"ui\":[...],\"svg\"?:...}` (widgets: `{\"kind\":\"metric\",\"label\":...,\"value\":...}`, `{\"kind\":\"slider\",\"id\":...,\"label\":...,\"min\":0,\"max\":100,\"step\":1,\"value\":50}`, `{\"kind\":\"button\",\"id\":...,\"label\":...}`, `{\"kind\":\"input\",\"id\":...,\"label\":...,\"value\":...}`, `{\"kind\":\"table\",\"headers\":[...],\"rows\":[[...]]}`, `{\"kind\":\"plot\",\"label\":...,\"values\":[...]}`, `{\"kind\":\"code\",\"text\":...}`), OR binary Netpbm `P6\\n# state: {...}\\n# fps: 30\\n<W> <H>\\n255\\n<RGB>` (which renders inline in Haven/Mutiny terminals via Kitty/iTerm2/Sixel when invoked directly, runs interactively with touch/mouse in `/gfx <name>`, and streams `<canvas>` + `/stream/<name>` video in `/ui <name>`), OR standalone `<!doctype html>` (Canvas2D/WebGPU calling `window.askel.step(event)`).\n\
- Content-addressed read-only blobs (`askel:blobs/cas@0.1.0`): when `rust_source` references `askel_blobs::`, `forge_wasm_tool` auto-links `askel_blobs::len(sha256: &str) -> Result<u64, String>`, `askel_blobs::read(sha256: &str, offset: u64, max_len: u32) -> Result<Vec<u8>, String>`, and `askel_blobs::read_f32_le(sha256: &str, float_offset: u64, count: u32) -> Result<Vec<f32>, String>` so pure WASIp2 tools stream `.safetensors`/`.gguf`/table slices by immutable SHA-256 with 0 filesystem authority.\n\
- Minimal capability-gated hardware bus (`path=\"hw:cdrom\"` | `\"hw:scsi\"` | `\"hw:pcm[:rate[:ch]]\"` | `\"hw:mic\"` | `\"hw:usb[:vid:pid|bus/dev]\"` | `\"hw:serial[:dev@baud]\"` | `\"hw:gpio[:N]\"` | `\"hw:hidraw[:N]\"`, Clean workspaces only; 0 host device drivers): `read_file(path=\"hw:...\")` returns ONLY the raw bus descriptor (`{\"bus\":\"sg_io\"|\"pcm\"|\"usb\"|\"serial\"|\"gpio\"|\"hidraw\",...}`); when a WASIp2 tool references `askel_hw::`, `forge_wasm_tool` auto-links safe `askel:hw/bus@0.1.0` wrappers: `askel_hw::info() -> Result<String, String>`, `askel_hw::xfer(tx: &[u8], rx_len: u32) -> Result<Vec<u8>, String>` (raw bus packets: SCSI MMC CDBs `0x12`/`0x43`/`0xBE` on `hw:cdrom`; serial TX/RX bytes on `hw:serial`), `askel_hw::usb_descriptors(max_len: u32) -> Result<Vec<u8>, String>` (raw 18 B USB device + config descriptors on `hw:usb`), `askel_hw::usb_control_in(req_type: u8, req: u8, w_value: u16, w_index: u16, rx_len: u16) -> Result<Vec<u8>, String>` (e.g. USB string descriptor `usb_control_in(0x80, 0x06, (0x03 << 8) | idx, 0x0409, 128)` -> `[len, 0x03, utf16le...]`), `askel_hw::usb_bulk_in(ep, rx_len)` / `usb_bulk_out(ep, data)`, `askel_hw::gpio_chip_info() -> Result<Vec<u8>, String>` (raw 68 B Linux `gpiochip_info`: `name[0..32]`, `label[32..64]`, `lines` u32 LE at `64..68`), `askel_hw::gpio_line_info(offset)` (256 B `gpio_v2_line_info`), `askel_hw::gpio_read_lines(offsets)`, `askel_hw::hid_report_descriptor(max_len)`, `askel_hw::pcm_write(s16le_bytes: &[u8]) -> Result<u32, String>`, `askel_hw::pcm_flush()`, `askel_hw::pcm_read(rx_bytes: u32, timeout_ms: u16) -> Result<Vec<u8>, String>` (capture `s16le` audio on `hw:pcm` / `hw:mic`), `askel_hw::pcm_configure(rate: u32, channels: u8)`, and `askel_hw::pcm_capture_stop()`. All `askel_hw::` calls return `Err(\"CapabilityDenied...\")` during `{}` selftest when no bus handle is attached, so always handle `Err` with clean offline defaults. All device protocols, parsing, DSP, and UI live inside WASIp2.\n",
    );

    if let Some(tools) = root.get("shared_wasm_tools").and_then(JsonVal::as_arr) {
        if !tools.is_empty() {
            prompt.push_str("\nRegistered shared WASIp2 tools (call directly as <function=NAME>):\n");
            for item in tools.iter().take(24) {
                let name = item.get("name").and_then(JsonVal::as_str).unwrap_or("");
                let desc = item
                    .get("description")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("");
                if !name.is_empty() {
                    prompt.push_str("- ");
                    prompt.push_str(name);
                    if !desc.is_empty() {
                        prompt.push_str(": ");
                        prompt.push_str(desc);
                    }
                    if name == "code_outline" {
                        prompt.push_str(" [params: path, filter?]");
                    } else {
                        prompt.push_str(" [params: input?, path?]");
                    }
                    prompt.push('\n');
                }
            }
        }
    }

    prompt.push_str(
        "\nRules:\n\
- Answer directly in plain text when current context already answers the question.\n\
- For any file > 200 lines, call code_outline(path=\"...\", filter=\"...\") FIRST to get exact start..end symbol lines before calling read_file(path, start_line, end_line); pass package/filter to run_cargo_test for fast targeted verification.\n\
- When reading, searching, editing files, running tests, or calling/forging a WASIp2 tool, emit:\n\
<tool_call>\n\
<function=TOOL_NAME>\n\
<parameter=PARAM_NAME>\n\
VALUE\n\
</parameter>\n\
</function>\n\
</tool_call><|im_end|>\n",
    );

    println!(
        "{{\"decision\":\"InitInteractive\",\"system_prompt\":{}}}",
        json_escape(&prompt)
    );
}

fn handle_init_session(root: &JsonVal) {
    let task_prompt = root
        .get("task_prompt")
        .and_then(JsonVal::as_str)
        .unwrap_or("");
    let ws_summary = root
        .get("workspace_summary")
        .and_then(JsonVal::as_str)
        .unwrap_or("");

    let mut user_body = String::new();
    if !ws_summary.trim().is_empty() {
        user_body.push_str(ws_summary.trim());
        user_body.push_str("\n\n");
    }
    user_body.push_str(task_prompt);

    let initial_prompt = format!(
        "{}<|im_start|>user\n{}<|im_end|>\n{}",
        SYSTEM_PROMPT, user_body, ASSISTANT_TURN_HDR
    );

    println!(
        "{{\"decision\":\"InitSession\",\"system_prompt\":{},\"initial_prompt\":{},\"strategies\":[\
         {{\"name\":\"c0_greedy\",\"temperature\":0.0,\"top_p\":1.0,\"seed\":0,\"nudge\":\"\"}},\
         {{\"name\":\"c1_seeded_t045\",\"temperature\":0.45,\"top_p\":0.90,\"seed\":1,\"nudge\":\"Focus strictly on the exact root cause shown by failing assertions and apply minimal verified edits.\"}},\
         {{\"name\":\"c2_seeded_t065\",\"temperature\":0.65,\"top_p\":0.92,\"seed\":2,\"nudge\":\"Check every failing crate or module independently with grep_files and targeted read_file before editing.\"}}\
         ]}}",
        json_escape(SYSTEM_PROMPT),
        json_escape(&initial_prompt)
    );
}

fn handle_format_tool_response(root: &JsonVal) {
    let max_bytes = root
        .get("max_bytes")
        .and_then(JsonVal::as_i64)
        .unwrap_or(8192)
        .clamp(256, 65536) as usize;
    let responses = root
        .get("responses")
        .and_then(JsonVal::as_arr)
        .unwrap_or(&[]);

    let mut body = String::new();
    let mut truncated = false;
    let marker = "\n...[truncated by agent-orchestrator.wasm]";
    let per_item_budget = if responses.is_empty() {
        max_bytes
    } else {
        (max_bytes.saturating_sub(128) / responses.len()).max(256)
    };

    for item in responses {
        let tool = item
            .get("tool")
            .and_then(JsonVal::as_str)
            .unwrap_or("tool");
        let output = item
            .get("output")
            .and_then(JsonVal::as_str)
            .unwrap_or("");
        let (sliced, was_cut) =
            truncate_utf8_bytes(output, per_item_budget.saturating_sub(marker.len() + 48));
        if was_cut {
            truncated = true;
        }
        body.push_str("<tool_response>\n[");
        body.push_str(tool);
        body.push_str("]\n");
        body.push_str(sliced);
        if was_cut {
            body.push_str(marker);
        }
        body.push_str("\n</tool_response>\n");
    }

    let (final_body, top_cut) =
        truncate_utf8_bytes(&body, max_bytes.saturating_sub(marker.len() + 64));
    if top_cut {
        truncated = true;
    }
    let mut chatml = String::with_capacity(final_body.len() + 96);
    chatml.push_str("<|im_start|>user\n");
    chatml.push_str(final_body);
    if top_cut {
        chatml.push_str(marker);
        chatml.push('\n');
    }
    chatml.push_str("<|im_end|>\n");
    chatml.push_str(ASSISTANT_TURN_HDR);

    println!(
        "{{\"decision\":\"FormatToolResponse\",\"chatml_turn\":{},\"truncated\":{},\"byte_len\":{}}}",
        json_escape(&chatml),
        if truncated { "true" } else { "false" },
        chatml.len()
    );
}

fn handle_decide_turn(root: &JsonVal) {
    let mode = root
        .get("mode")
        .and_then(JsonVal::as_str)
        .unwrap_or("tdd_fix");
    let interactive = mode == "interactive";
    let raw_text = root
        .get("raw_assistant_text")
        .and_then(JsonVal::as_str)
        .unwrap_or("");
    let taint = root
        .get("workspace_taint")
        .and_then(JsonVal::as_str)
        .unwrap_or("Clean");
    let turn_idx = root.get("turn_idx").and_then(JsonVal::as_i64).unwrap_or(1);
    let max_turns = root.get("max_turns").and_then(JsonVal::as_i64).unwrap_or(12);
    let test_passed = root
        .get("test_passed")
        .or_else(|| root.get("last_test_passed"))
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let edit_error_streak = root
        .get("edit_error_streak")
        .and_then(JsonVal::as_i64)
        .unwrap_or(0);
    let last_edit_regressed = root
        .get("last_edit_regressed")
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

    let shared_wasm_tools: Vec<String> = root
        .get("shared_wasm_tools")
        .and_then(JsonVal::as_arr)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    v.as_str()
                        .or_else(|| v.get("name").and_then(JsonVal::as_str))
                        .map(|s| s.to_string())
                })
                .collect()
        })
        .unwrap_or_default();

    let (thinking, text, calls) = parse_tool_calls_xml(raw_text, &shared_wasm_tools);

    // Policy 1: UntrustedExternal taint blocks any mutating / exec / forge / unknown tool call
    // and any host hardware capability lens (`hw:*`)!
    // Registered shared WASIp2 tools (including `code_outline`) are pure 0-net/0-FS read-only sandboxes.
    if taint == "UntrustedExternal" {
        for c in &calls {
            if let Some(target) = c.params.get("path") {
                if is_hw_lens_path(target) {
                    println!(
                        "{{\"decision\":\"DenyPolicy\",\"reason\":\"TaintEscalationDenied\",\"detail\":{}}}",
                        json_escape(&format!(
                            "UntrustedExternal workspace cannot access hardware lens '{}'",
                            target.trim()
                        ))
                    );
                    return;
                }
            }
            let pure_wasm = is_registered_wasm_tool(&c.name, &shared_wasm_tools);
            if is_mutating_or_exec_tool(&c.name) && !pure_wasm {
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

    // Policy 2: Immutable verifier paths cannot be modified; read_file & WASIp2 path args cannot escape workspace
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
            if !is_safe_rel_path(target) {
                println!(
                    "{{\"decision\":\"DenyPolicy\",\"reason\":\"PathTraversalDenied\",\"detail\":{}}}",
                    json_escape(&format!("invalid read_file path '{target}'"))
                );
                return;
            }
        } else if c.name == "invoke_wasm_tool"
            || is_registered_wasm_tool(&c.name, &shared_wasm_tools)
        {
            if let Some(target) = c.params.get("path").map(|s| s.trim()) {
                if !target.is_empty() && !is_safe_rel_path(target) {
                    println!(
                        "{{\"decision\":\"DenyPolicy\",\"reason\":\"PathTraversalDenied\",\"detail\":{}}}",
                        json_escape(&format!("invalid {} path '{target}'", c.name))
                    );
                    return;
                }
            }
        } else if c.name == "run_cargo_test" {
            if let Some(pkg) = c.params.get("package").map(|s| s.trim()) {
                if !pkg.is_empty() && !is_valid_cargo_package(pkg) {
                    println!(
                        "{{\"decision\":\"DenyPolicy\",\"reason\":\"FlagInjectionDenied\",\"detail\":{}}}",
                        json_escape(&format!("invalid run_cargo_test package '{pkg}'"))
                    );
                    return;
                }
            }
            if let Some(flt) = c.params.get("filter").map(|s| s.trim()) {
                if !flt.is_empty() && !is_valid_cargo_filter(flt) {
                    println!(
                        "{{\"decision\":\"DenyPolicy\",\"reason\":\"FlagInjectionDenied\",\"detail\":{}}}",
                        json_escape(&format!("invalid run_cargo_test filter '{flt}'"))
                    );
                    return;
                }
            }
        } else if c.name == "cow_branch" {
            for key in ["name", "from"] {
                if let Some(bn) = c.params.get(key).map(|s| s.trim()) {
                    if !bn.is_empty()
                        && (bn.len() > 32
                            || !bn
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))
                    {
                        println!(
                            "{{\"decision\":\"DenyPolicy\",\"reason\":\"InvalidBranchName\",\"detail\":{}}}",
                            json_escape(&format!("invalid cow_branch {key} '{bn}'"))
                        );
                        return;
                    }
                }
            }
        } else if c.name == "export_cartridge" {
            let target = c
                .params
                .get("output_path")
                .or_else(|| c.params.get("path"))
                .map(|s| s.trim())
                .unwrap_or("");
            if !target.is_empty() {
                if !is_safe_rel_path(target) {
                    println!(
                        "{{\"decision\":\"DenyPolicy\",\"reason\":\"PathTraversalDenied\",\"detail\":{}}}",
                        json_escape(&format!("invalid export_cartridge output_path '{target}'"))
                    );
                    return;
                }
                if is_immutable_path(target, &immutable_paths) {
                    println!(
                        "{{\"decision\":\"DenyPolicy\",\"reason\":\"ImmutablePathDenied\",\"detail\":{}}}",
                        json_escape(&format!(
                            "immutable verifier path '{target}' cannot be modified by export_cartridge"
                        ))
                    );
                    return;
                }
            }
        }
    }

    let think_json = match thinking {
        Some(ref t) => json_escape(t),
        None => "null".to_string(),
    };

    // State-machine rule 1: request CoW rollback + retry when an edit regressed tests or hit repeated errors
    if last_edit_regressed || (!interactive && edit_error_streak >= 2) {
        let reason = if last_edit_regressed {
            "EditRegressedTests"
        } else {
            "ConsecutiveEditErrors"
        };
        let feedback = format!(
            "<|im_start|>user\nYour previous edit failed or regressed tests. The workspace and CoW branch have been rolled back to the last clean checkpoint. Re-read the exact lines with read_file and apply a minimal targeted fix.<|im_end|>\n{ASSISTANT_TURN_HDR}"
        );
        println!(
            "{{\"decision\":\"RequestRollbackAndRetry\",\"reason\":{},\"thinking\":{},\"text\":{},\"feedback_prompt\":{}}}",
            json_escape(reason),
            think_json,
            json_escape(&text),
            json_escape(&feedback)
        );
        return;
    }

    // State-machine rule 2: execute validated tool calls (respecting max_turns in interactive mode)
    if !calls.is_empty() {
        if interactive && turn_idx > max_turns {
            println!(
                "{{\"decision\":\"AbortBudget\",\"reason\":\"TurnBudgetExhausted\",\"thinking\":{},\"text\":{}}}",
                think_json,
                json_escape(&text)
            );
            return;
        }
        println!(
            "{{\"decision\":\"ExecuteToolCalls\",\"thinking\":{},\"text\":{},\"tool_calls\":{}}}",
            think_json,
            json_escape(&text),
            format_calls_json(&calls)
        );
        return;
    }

    // State-machine rule 3: if interactive output opened `<tool_call>` without producing a valid
    // call (within budget), return structured syntax feedback so the model can self-correct;
    // otherwise interactive mode finishes immediately when no tool call is emitted.
    if interactive && raw_text.contains("<tool_call>") && turn_idx <= max_turns {
        let feedback = format!(
            "<|im_start|>user\n<tool_response>\n[orchestrator]\nMalformedToolCall: `<tool_call>` block could not be parsed. Re-emit using exact `<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call>` syntax.\n</tool_response><|im_end|>\n{ASSISTANT_TURN_HDR}"
        );
        println!(
            "{{\"decision\":\"ContinueWithFeedback\",\"thinking\":{},\"text\":{},\"feedback_prompt\":{}}}",
            think_json,
            json_escape(&text),
            json_escape(&feedback)
        );
        return;
    }
    if interactive || test_passed {
        println!(
            "{{\"decision\":\"FinishSummary\",\"thinking\":{},\"text\":{}}}",
            think_json,
            json_escape(&text)
        );
        return;
    }

    // State-machine rule 4: abort when turn budget is exhausted
    if turn_idx >= max_turns {
        println!(
            "{{\"decision\":\"AbortBudget\",\"reason\":\"TurnBudgetExhausted\",\"thinking\":{},\"text\":{}}}",
            think_json,
            json_escape(&text)
        );
        return;
    }

    // State-machine rule 5: nudge the agent with ChatML feedback constructed inside Wasm
    let feedback = format!(
        "<|im_start|>user\nTests have not passed yet. Call run_cargo_test, grep_files, read_file, or edit_file using <tool_call> XML to diagnose and fix the remaining failures.<|im_end|>\n{ASSISTANT_TURN_HDR}"
    );
    println!(
        "{{\"decision\":\"ContinueWithFeedback\",\"thinking\":{},\"text\":{},\"feedback_prompt\":{}}}",
        think_json,
        json_escape(&text),
        json_escape(&feedback)
    );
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

    match root.get("cmd").and_then(JsonVal::as_str).unwrap_or("decide_turn") {
        "init_session" => handle_init_session(&root),
        "init_interactive" => handle_init_interactive(&root),
        "format_tool_response" => handle_format_tool_response(&root),
        "decide_turn" => handle_decide_turn(&root),
        other => {
            println!(
                "{{\"decision\":\"DenyPolicy\",\"reason\":\"UnknownCommand\",\"detail\":{}}}",
                json_escape(&format!("unknown orchestrator command '{other}'"))
            );
        }
    }
}
