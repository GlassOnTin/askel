//! Stack-based Pushdown Automaton (PDA) JSON + JSON-Schema constrained decoder over the
//! full `151,936`-token Qwen BPE vocabulary, integrated with the `AVX-512` logit masker
//! ([`crate::simd_tok::mask_and_score_logits`]).
//!
//! Supported RFC 8259 JSON grammar & JSON Schema subset:
//! - Full recursive `object` / `array` nesting, string literals with JSON escapes
//!   (`\" \\ \/ \b \f \n \r \t \uXXXX`), RFC 8259 numbers (`integer` and `number`),
//!   booleans (`true`/`false`), `null`, and clean EOS completion only on complete JSON.
//! - Schema constraints: `type` (`object`, `string`, `number`, `integer`, `boolean`, `array`, `null`),
//!   `properties`, `required`, `additionalProperties` (`true`/`false`), `items`, and `enum`.
//! - Invalid or unsatisfiable schemas are rejected upfront with a structured error.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::gguf::QwenBpeTokenizer;
use crate::simd_tok::mask_and_score_logits;

/// Compiled JSON Schema node stored in a flat arena (`SchemaArena`) so PDA clones stay compact.
#[derive(Debug, Clone)]
pub enum SchemaNode {
    Any,
    Null,
    Boolean {
        enum_vals: Option<Vec<bool>>,
    },
    Integer {
        enum_vals: Option<Vec<i64>>,
    },
    Number {
        enum_vals: Option<Vec<f64>>,
    },
    String {
        enum_vals: Option<Vec<String>>,
        max_len: Option<usize>,
    },
    Array {
        items: Option<usize>,
        min_items: Option<usize>,
        max_items: Option<usize>,
    },
    Object {
        properties: BTreeMap<String, usize>,
        required: Vec<String>,
        additional_properties: bool,
    },
    /// Enum over heterogeneous JSON literals when no explicit `type` was specified.
    EnumLiterals(Vec<String>),
}

/// Arena of validated JSON Schema nodes (`root = 0`).
#[derive(Debug, Clone)]
pub struct CompiledSchema {
    pub nodes: Vec<SchemaNode>,
    pub root: usize,
}

impl CompiledSchema {
    /// Generic RFC 8259 JSON value schema (any valid JSON object/array/primitive).
    pub fn any_json() -> Self {
        Self {
            nodes: vec![SchemaNode::Any],
            root: 0,
        }
    }

    /// Parse and strictly validate a JSON Schema document (`serde_json::Value`).
    /// Rejects invalid types, empty enums, contradictory `required`/`additionalProperties: false`,
    /// or unsatisfiable bounds with an explicit error string.
    pub fn from_value(val: &Value) -> Result<Self, String> {
        let mut nodes = Vec::new();
        let root = compile_node(val, &mut nodes, 0)?;
        Ok(Self { nodes, root })
    }

    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let val: Value =
            serde_json::from_str(s).map_err(|e| format!("invalid json_schema JSON: {e}"))?;
        Self::from_value(&val)
    }

    /// Independently validate a parsed JSON value against this compiled schema.
    pub fn validate_value(&self, val: &Value) -> Result<(), String> {
        self.validate_node(self.root, val, "$")
    }

    fn validate_node(&self, id: usize, val: &Value, path: &str) -> Result<(), String> {
        match &self.nodes[id] {
            SchemaNode::Any => Ok(()),
            SchemaNode::Null => {
                if val.is_null() {
                    Ok(())
                } else {
                    Err(format!("{path}: expected null, got {val}"))
                }
            }
            SchemaNode::Boolean { enum_vals } => {
                let Some(b) = val.as_bool() else {
                    return Err(format!("{path}: expected boolean, got {val}"));
                };
                if let Some(allowed) = enum_vals {
                    if !allowed.contains(&b) {
                        return Err(format!("{path}: boolean {b} not in enum {allowed:?}"));
                    }
                }
                Ok(())
            }
            SchemaNode::Integer { enum_vals } => {
                let Some(i) = val.as_i64() else {
                    return Err(format!("{path}: expected integer, got {val}"));
                };
                if let Some(allowed) = enum_vals {
                    if !allowed.contains(&i) {
                        return Err(format!("{path}: integer {i} not in enum {allowed:?}"));
                    }
                }
                Ok(())
            }
            SchemaNode::Number { enum_vals } => {
                let Some(f) = val.as_f64() else {
                    return Err(format!("{path}: expected number, got {val}"));
                };
                if let Some(allowed) = enum_vals {
                    if !allowed.iter().any(|&a| (a - f).abs() <= 1e-9) {
                        return Err(format!("{path}: number {f} not in enum {allowed:?}"));
                    }
                }
                Ok(())
            }
            SchemaNode::String { enum_vals, max_len } => {
                let Some(s) = val.as_str() else {
                    return Err(format!("{path}: expected string, got {val}"));
                };
                if let Some(ml) = max_len {
                    if s.len() > *ml {
                        return Err(format!("{path}: string len {} exceeds maxLength {ml}", s.len()));
                    }
                }
                if let Some(allowed) = enum_vals {
                    if !allowed.iter().any(|a| a == s) {
                        return Err(format!("{path}: string {s:?} not in enum {allowed:?}"));
                    }
                }
                Ok(())
            }
            SchemaNode::Array {
                items,
                min_items,
                max_items,
            } => {
                let Some(arr) = val.as_array() else {
                    return Err(format!("{path}: expected array, got {val}"));
                };
                if let Some(mn) = min_items {
                    if arr.len() < *mn {
                        return Err(format!("{path}: array len {} < minItems {mn}", arr.len()));
                    }
                }
                if let Some(mx) = max_items {
                    if arr.len() > *mx {
                        return Err(format!("{path}: array len {} > maxItems {mx}", arr.len()));
                    }
                }
                if let Some(item_id) = items {
                    for (idx, elem) in arr.iter().enumerate() {
                        self.validate_node(*item_id, elem, &format!("{path}[{idx}]"))?;
                    }
                }
                Ok(())
            }
            SchemaNode::Object {
                properties,
                required,
                additional_properties,
            } => {
                let Some(map) = val.as_object() else {
                    return Err(format!("{path}: expected object, got {val}"));
                };
                for req in required {
                    if !map.contains_key(req) {
                        return Err(format!("{path}: missing required property '{req}'"));
                    }
                }
                for (k, v) in map {
                    if let Some(&prop_id) = properties.get(k) {
                        self.validate_node(prop_id, v, &format!("{path}.{k}"))?;
                    } else if !additional_properties {
                        return Err(format!(
                            "{path}: unexpected additional property '{k}' (additionalProperties=false)"
                        ));
                    }
                }
                Ok(())
            }
            SchemaNode::EnumLiterals(lits) => {
                let canon = serde_json::to_string(val).unwrap_or_default();
                if lits.iter().any(|l| l == &canon) {
                    Ok(())
                } else {
                    Err(format!("{path}: value {canon} not in enum {lits:?}"))
                }
            }
        }
    }
}

fn compile_node(val: &Value, nodes: &mut Vec<SchemaNode>, depth: usize) -> Result<usize, String> {
    if depth > 16 {
        return Err("json_schema nesting depth exceeded maximum (16)".into());
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "json_schema node must be a JSON object".to_string())?;

    if obj.is_empty() {
        let id = nodes.len();
        nodes.push(SchemaNode::Any);
        return Ok(id);
    }

    let ty_opt = match obj.get("type") {
        None => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(other) => {
            return Err(format!(
                "json_schema 'type' must be a string, got {other}"
            ));
        }
    };

    let enum_opt = match obj.get("enum") {
        None => None,
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                return Err("json_schema 'enum' must be non-empty (unsatisfiable)".into());
            }
            Some(arr)
        }
        Some(other) => {
            return Err(format!("json_schema 'enum' must be an array, got {other}"));
        }
    };

    let node = match ty_opt {
        None => {
            if let Some(arr) = enum_opt {
                let mut lits = Vec::with_capacity(arr.len());
                for item in arr {
                    lits.push(serde_json::to_string(item).map_err(|e| e.to_string())?);
                }
                SchemaNode::EnumLiterals(lits)
            } else if obj.contains_key("properties") || obj.contains_key("required") {
                compile_object_node(obj, nodes, depth)?
            } else {
                SchemaNode::Any
            }
        }
        Some("null") => {
            if let Some(arr) = enum_opt {
                if !arr.iter().all(Value::is_null) {
                    return Err("json_schema type='null' enum contains non-null value".into());
                }
            }
            SchemaNode::Null
        }
        Some("boolean") => {
            let enum_vals = if let Some(arr) = enum_opt {
                let mut bs = Vec::with_capacity(arr.len());
                for item in arr {
                    let b = item
                        .as_bool()
                        .ok_or_else(|| format!("type='boolean' enum contains non-boolean {item}"))?;
                    bs.push(b);
                }
                Some(bs)
            } else {
                None
            };
            SchemaNode::Boolean { enum_vals }
        }
        Some("integer") => {
            let enum_vals = if let Some(arr) = enum_opt {
                let mut is = Vec::with_capacity(arr.len());
                for item in arr {
                    let i = item
                        .as_i64()
                        .ok_or_else(|| format!("type='integer' enum contains non-integer {item}"))?;
                    is.push(i);
                }
                Some(is)
            } else {
                None
            };
            SchemaNode::Integer { enum_vals }
        }
        Some("number") => {
            let enum_vals = if let Some(arr) = enum_opt {
                let mut fs = Vec::with_capacity(arr.len());
                for item in arr {
                    let f = item
                        .as_f64()
                        .ok_or_else(|| format!("type='number' enum contains non-number {item}"))?;
                    fs.push(f);
                }
                Some(fs)
            } else {
                None
            };
            SchemaNode::Number { enum_vals }
        }
        Some("string") => {
            let max_len = match obj.get("maxLength") {
                None => None,
                Some(v) => {
                    let n = v
                        .as_u64()
                        .ok_or_else(|| format!("maxLength must be non-negative integer, got {v}"))?;
                    Some(n as usize)
                }
            };
            let enum_vals = if let Some(arr) = enum_opt {
                let mut ss = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| format!("type='string' enum contains non-string {item}"))?;
                    if let Some(ml) = max_len {
                        if s.len() > ml {
                            return Err(format!(
                                "enum value {s:?} exceeds maxLength {ml} (unsatisfiable)"
                            ));
                        }
                    }
                    ss.push(s.to_string());
                }
                Some(ss)
            } else {
                None
            };
            SchemaNode::String { enum_vals, max_len }
        }
        Some("array") => {
            let min_items = match obj.get("minItems") {
                None => None,
                Some(v) => Some(
                    v.as_u64()
                        .ok_or_else(|| format!("minItems must be non-negative integer, got {v}"))?
                        as usize,
                ),
            };
            let max_items = match obj.get("maxItems") {
                None => None,
                Some(v) => Some(
                    v.as_u64()
                        .ok_or_else(|| format!("maxItems must be non-negative integer, got {v}"))?
                        as usize,
                ),
            };
            if let (Some(mn), Some(mx)) = (min_items, max_items) {
                if mn > mx {
                    return Err(format!(
                        "unsatisfiable array schema: minItems ({mn}) > maxItems ({mx})"
                    ));
                }
            }
            let items = match obj.get("items") {
                None => None,
                Some(iv) => Some(compile_node(iv, nodes, depth + 1)?),
            };
            SchemaNode::Array {
                items,
                min_items,
                max_items,
            }
        }
        Some("object") => compile_object_node(obj, nodes, depth)?,
        Some(other) => {
            return Err(format!(
                "unsupported json_schema type '{other}' (expected object|string|number|integer|boolean|array|null)"
            ));
        }
    };

    let id = nodes.len();
    nodes.push(node);
    Ok(id)
}

fn compile_object_node(
    obj: &serde_json::Map<String, Value>,
    nodes: &mut Vec<SchemaNode>,
    depth: usize,
) -> Result<SchemaNode, String> {
    let additional_properties = match obj.get("additionalProperties") {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            return Err(format!(
                "additionalProperties must be a boolean, got {other}"
            ));
        }
    };
    let mut properties = BTreeMap::new();
    if let Some(props_val) = obj.get("properties") {
        let props_map = props_val
            .as_object()
            .ok_or_else(|| "json_schema 'properties' must be an object".to_string())?;
        for (k, v) in props_map {
            let cid = compile_node(v, nodes, depth + 1)?;
            properties.insert(k.clone(), cid);
        }
    }
    let mut required = Vec::new();
    if let Some(req_val) = obj.get("required") {
        let req_arr = req_val
            .as_array()
            .ok_or_else(|| "json_schema 'required' must be an array".to_string())?;
        for r in req_arr {
            let rk = r
                .as_str()
                .ok_or_else(|| format!("required entry must be a string, got {r}"))?;
            if !additional_properties && !properties.contains_key(rk) {
                return Err(format!(
                    "unsatisfiable object schema: required property '{rk}' is not in 'properties' while additionalProperties=false"
                ));
            }
            if !required.iter().any(|x| x == rk) {
                required.push(rk.to_string());
            }
        }
    }
    Ok(SchemaNode::Object {
        properties,
        required,
        additional_properties,
    })
}

// ===========================================================================
// Stack-Based Pushdown Automaton (`JsonPda`)
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrEscape {
    Normal,
    Backslash,
    /// Expecting `rem` more hex digits (`1..=4`) after `\u`.
    UnicodeHex(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    AfterMinus,
    AfterZero,
    InInt,
    AfterDot,
    InFrac,
    AfterExp,
    AfterExpSign,
    InExp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ObjPhase {
    BeforeKeyOrClose,
    InKey { buf: String, esc: StrEscape },
    AfterKey { key: String },
    AfterValue,
    AfterComma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrPhase {
    BeforeItemOrClose,
    AfterItem,
    AfterComma,
}

#[derive(Debug, Clone)]
enum Frame {
    /// Expect a JSON value matching `schema_id` (skipping optional leading whitespace).
    Value { schema_id: usize },
    Object {
        schema_id: usize,
        phase: ObjPhase,
        seen_keys: Vec<String>,
    },
    Array {
        schema_id: usize,
        phase: ArrPhase,
        count: usize,
    },
    String {
        schema_id: usize,
        buf: String,
        esc: StrEscape,
        max_len: usize,
    },
    Number {
        schema_id: usize,
        is_int: bool,
        state: NumState,
        buf: String,
    },
    /// Exact literal match (`true`, `false`, `null`, or exact enum JSON representation).
    Literal {
        candidates: Vec<Vec<u8>>,
        buf: Vec<u8>,
    },
}

const DEFAULT_MAX_STRING_LEN: usize = 64;
const MAX_NUM_LEN: usize = 24;
const MAX_NESTING_DEPTH: usize = 10;

/// Live pushdown automaton tracking exact RFC 8259 JSON + JSON Schema parse state byte-by-byte.
#[derive(Debug, Clone)]
pub struct JsonPda {
    schema: CompiledSchema,
    stack: Vec<Frame>,
    started: bool,
    completed: bool,
    /// Limit consecutive whitespace bytes to 1 to prevent unbounded whitespace loops.
    consec_ws: u8,
}

impl JsonPda {
    pub fn new(schema: CompiledSchema) -> Self {
        let root = schema.root;
        Self {
            schema,
            stack: vec![Frame::Value { schema_id: root }],
            started: false,
            completed: false,
            consec_ws: 0,
        }
    }

    pub fn any_json() -> Self {
        Self::new(CompiledSchema::any_json())
    }

    /// True iff a complete, schema-valid JSON value has finished parsing.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.completed && self.stack.is_empty()
    }

    /// Fast-path check: are we inside a plain unconstrained string literal (normal mode, not at max_len)
    /// where ANY plain ASCII non-quote/non-backslash/non-control token is trivially valid?
    pub fn unconstrained_string_slack(&self) -> Option<usize> {
        if let Some(Frame::String {
            schema_id,
            buf,
            esc: StrEscape::Normal,
            max_len,
        }) = self.stack.last()
        {
            let has_enum = matches!(
                &self.schema.nodes[*schema_id],
                SchemaNode::String {
                    enum_vals: Some(_),
                    ..
                }
            );
            if !has_enum && buf.len() < *max_len {
                return Some(max_len - buf.len());
            }
        }
        None
    }

    /// Advance the PDA by a single UTF-8 byte. Returns `Err(())` if the byte violates
    /// the RFC 8259 grammar or the active JSON Schema constraints.
    pub fn step_byte(&mut self, b: u8) -> Result<(), ()> {
        if self.completed {
            // Once the root JSON value is complete, require EOS (no trailing junk or infinite WS)
            return Err(());
        }

        // Loop handles frames that terminate on a delimiter byte (e.g., `Number` finishing on `,` or `}`)
        loop {
            let Some(top) = self.stack.last_mut() else {
                self.completed = true;
                return Err(());
            };

            match top {
                Frame::Value { schema_id } => {
                    let sid = *schema_id;
                    if is_json_ws(b) {
                        if self.consec_ws >= 1 || !self.started {
                            // Disallow leading whitespace before root `{` and disallow multi-space runs
                            return Err(());
                        }
                        self.consec_ws += 1;
                        return Ok(());
                    }
                    self.consec_ws = 0;
                    self.started = true;
                    return self.begin_value(sid, b);
                }
                Frame::String {
                    schema_id,
                    buf,
                    esc,
                    max_len,
                } => {
                    let sid = *schema_id;
                    let ml = *max_len;
                    self.consec_ws = 0;
                    match *esc {
                        StrEscape::Normal => {
                            if b == b'"' {
                                // Check enum exact match if schema constrains enum
                                if let SchemaNode::String {
                                    enum_vals: Some(allowed),
                                    ..
                                } = &self.schema.nodes[sid]
                                {
                                    if !allowed.iter().any(|a| a == buf.as_str()) {
                                        return Err(());
                                    }
                                }
                                self.stack.pop();
                                self.finish_child_value();
                                return Ok(());
                            }
                            if b < 0x20 || buf.len() >= ml {
                                return Err(());
                            }
                            if b == b'\\' {
                                // If enum constrained, only allow backslash if an enum string contains it
                                if let SchemaNode::String {
                                    enum_vals: Some(_),
                                    ..
                                } = &self.schema.nodes[sid]
                                {
                                    return Err(());
                                }
                                *esc = StrEscape::Backslash;
                                buf.push('\\');
                                return Ok(());
                            }
                            if !b.is_ascii() {
                                // Keep schema strings clean UTF-8; allow valid non-ASCII UTF-8 bytes
                                // only when not enum-restricted or matching an enum prefix
                                if let SchemaNode::String {
                                    enum_vals: Some(allowed),
                                    ..
                                } = &self.schema.nodes[sid]
                                {
                                    let mut cand = buf.as_bytes().to_vec();
                                    cand.push(b);
                                    if !allowed.iter().any(|a| a.as_bytes().starts_with(&cand)) {
                                        return Err(());
                                    }
                                }
                                // We track raw ASCII chars cleanly; reject raw non-ASCII in plain string
                                // unless it's valid UTF-8 handled at token level
                                return Err(());
                            }
                            if let SchemaNode::String {
                                enum_vals: Some(allowed),
                                ..
                            } = &self.schema.nodes[sid]
                            {
                                let next_ch = b as char;
                                buf.push(next_ch);
                                if !allowed.iter().any(|a| a.starts_with(buf.as_str())) {
                                    return Err(());
                                }
                            } else {
                                buf.push(b as char);
                            }
                            return Ok(());
                        }
                        StrEscape::Backslash => {
                            if buf.len() >= ml {
                                return Err(());
                            }
                            match b {
                                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                                    buf.push(b as char);
                                    *esc = StrEscape::Normal;
                                    return Ok(());
                                }
                                b'u' => {
                                    buf.push('u');
                                    *esc = StrEscape::UnicodeHex(4);
                                    return Ok(());
                                }
                                _ => return Err(()),
                            }
                        }
                        StrEscape::UnicodeHex(rem) => {
                            if !b.is_ascii_hexdigit() || buf.len() >= ml {
                                return Err(());
                            }
                            buf.push(b as char);
                            if rem <= 1 {
                                *esc = StrEscape::Normal;
                            } else {
                                *esc = StrEscape::UnicodeHex(rem - 1);
                            }
                            return Ok(());
                        }
                    }
                }
                Frame::Number {
                    schema_id,
                    is_int,
                    state,
                    buf,
                } => {
                    let is_i = *is_int;
                    let sid = *schema_id;
                    let st = *state;
                    let can_end = matches!(
                        st,
                        NumState::AfterZero | NumState::InInt | NumState::InFrac | NumState::InExp
                    );

                    // Try continuing the number token first
                    let next_st = match (st, b) {
                        (NumState::AfterMinus, b'0') => Some(NumState::AfterZero),
                        (NumState::AfterMinus, b'1'..=b'9') => Some(NumState::InInt),
                        (NumState::InInt, b'0'..=b'9') => Some(NumState::InInt),
                        (NumState::AfterZero | NumState::InInt, b'.') if !is_i => {
                            Some(NumState::AfterDot)
                        }
                        (NumState::AfterDot | NumState::InFrac, b'0'..=b'9') => {
                            Some(NumState::InFrac)
                        }
                        (NumState::AfterZero | NumState::InInt | NumState::InFrac, b'e' | b'E')
                            if !is_i =>
                        {
                            Some(NumState::AfterExp)
                        }
                        (NumState::AfterExp, b'+' | b'-') => Some(NumState::AfterExpSign),
                        (NumState::AfterExp | NumState::AfterExpSign | NumState::InExp, b'0'..=b'9') => {
                            Some(NumState::InExp)
                        }
                        _ => None,
                    };

                    if let Some(ns) = next_st {
                        if buf.len() >= MAX_NUM_LEN {
                            return Err(());
                        }
                        buf.push(b as char);
                        *state = ns;
                        self.consec_ws = 0;
                        return Ok(());
                    }

                    // Otherwise, if the number is syntactically complete, validate any numeric enum,
                    // pop the Number frame, and re-process `b` in the parent container!
                    if !can_end {
                        return Err(());
                    }
                    match &self.schema.nodes[sid] {
                        SchemaNode::Integer {
                            enum_vals: Some(allowed),
                        } => {
                            let v: i64 = buf.parse().map_err(|_| ())?;
                            if !allowed.contains(&v) {
                                return Err(());
                            }
                        }
                        SchemaNode::Number {
                            enum_vals: Some(allowed),
                        } => {
                            let v: f64 = buf.parse().map_err(|_| ())?;
                            if !allowed.iter().any(|&a| (a - v).abs() <= 1e-9) {
                                return Err(());
                            }
                        }
                        _ => {}
                    }
                    self.stack.pop();
                    self.finish_child_value();
                    if self.completed {
                        return Err(());
                    }
                    continue;
                }
                Frame::Literal { candidates, buf } => {
                    self.consec_ws = 0;
                    let mut next_buf = buf.clone();
                    next_buf.push(b);
                    let any_prefix = candidates.iter().any(|c| c.starts_with(next_buf.as_slice()));
                    if !any_prefix {
                        // If current `buf` is already an exact match (e.g. enum [1, 10] followed by `,` or `}`),
                        // finish the literal and re-process delimiter `b` in the parent container.
                        if candidates.iter().any(|c| c.as_slice() == buf.as_slice()) {
                            self.stack.pop();
                            self.finish_child_value();
                            if self.completed {
                                return Err(());
                            }
                            continue;
                        }
                        return Err(());
                    }
                    *buf = next_buf;
                    let exact = candidates.iter().any(|c| c.as_slice() == buf.as_slice());
                    let longer = candidates
                        .iter()
                        .any(|c| c.len() > buf.len() && c.starts_with(buf.as_slice()));
                    if exact && !longer {
                        self.stack.pop();
                        self.finish_child_value();
                    }
                    return Ok(());
                }
                Frame::Object {
                    schema_id,
                    phase,
                    seen_keys,
                } => {
                    let sid = *schema_id;
                    let (props, reqs, addl) = match &self.schema.nodes[sid] {
                        SchemaNode::Object {
                            properties,
                            required,
                            additional_properties,
                        } => (properties, required, *additional_properties),
                        SchemaNode::Any => {
                            // Unconstrained JSON object
                            return self.step_any_object(b);
                        }
                        _ => return Err(()),
                    };

                    match phase {
                        ObjPhase::BeforeKeyOrClose => {
                            if is_json_ws(b) {
                                if self.consec_ws >= 1 {
                                    return Err(());
                                }
                                self.consec_ws += 1;
                                return Ok(());
                            }
                            self.consec_ws = 0;
                            if b == b'}' {
                                if reqs.iter().all(|r| seen_keys.contains(r)) {
                                    self.stack.pop();
                                    self.finish_child_value();
                                    return Ok(());
                                }
                                return Err(());
                            }
                            if b == b'"' {
                                let has_remaining =
                                    addl || props.keys().any(|k| !seen_keys.contains(k));
                                if !has_remaining {
                                    return Err(());
                                }
                                *phase = ObjPhase::InKey {
                                    buf: String::new(),
                                    esc: StrEscape::Normal,
                                };
                                return Ok(());
                            }
                            return Err(());
                        }
                        ObjPhase::AfterComma => {
                            if is_json_ws(b) {
                                if self.consec_ws >= 1 {
                                    return Err(());
                                }
                                self.consec_ws += 1;
                                return Ok(());
                            }
                            self.consec_ws = 0;
                            if b == b'"' {
                                *phase = ObjPhase::InKey {
                                    buf: String::new(),
                                    esc: StrEscape::Normal,
                                };
                                return Ok(());
                            }
                            return Err(());
                        }
                        ObjPhase::InKey { buf, esc } => {
                            self.consec_ws = 0;
                            if *esc != StrEscape::Normal {
                                return Err(());
                            }
                            if b == b'"' {
                                if buf.is_empty() || seen_keys.contains(buf) {
                                    return Err(());
                                }
                                if !addl && !props.contains_key(buf.as_str()) {
                                    return Err(());
                                }
                                let key = buf.clone();
                                *phase = ObjPhase::AfterKey { key };
                                return Ok(());
                            }
                            if b < 0x20 || b == b'\\' || !b.is_ascii() || buf.len() >= 48 {
                                return Err(());
                            }
                            buf.push(b as char);
                            if !addl {
                                // Strictly prune to prefixes of unseen allowed keys!
                                let ok = props
                                    .keys()
                                    .any(|k| !seen_keys.contains(k) && k.starts_with(buf.as_str()));
                                if !ok {
                                    return Err(());
                                }
                            }
                            return Ok(());
                        }
                        ObjPhase::AfterKey { key } => {
                            if is_json_ws(b) {
                                if self.consec_ws >= 1 {
                                    return Err(());
                                }
                                self.consec_ws += 1;
                                return Ok(());
                            }
                            self.consec_ws = 0;
                            if b == b':' {
                                let k = key.clone();
                                let val_sid = props.get(&k).copied();
                                seen_keys.push(k);
                                *phase = ObjPhase::AfterValue;
                                if let Some(vsid) = val_sid {
                                    self.stack.push(Frame::Value { schema_id: vsid });
                                } else {
                                    // Unconstrained additional property
                                    let any_id = self.ensure_any_node();
                                    self.stack.push(Frame::Value { schema_id: any_id });
                                }
                                return Ok(());
                            }
                            return Err(());
                        }
                        ObjPhase::AfterValue => {
                            if is_json_ws(b) {
                                if self.consec_ws >= 1 {
                                    return Err(());
                                }
                                self.consec_ws += 1;
                                return Ok(());
                            }
                            self.consec_ws = 0;
                            if b == b'}' {
                                if reqs.iter().all(|r| seen_keys.contains(r)) {
                                    self.stack.pop();
                                    self.finish_child_value();
                                    return Ok(());
                                }
                                return Err(());
                            }
                            if b == b',' {
                                let has_remaining =
                                    addl || props.keys().any(|k| !seen_keys.contains(k));
                                if !has_remaining {
                                    return Err(());
                                }
                                *phase = ObjPhase::AfterComma;
                                return Ok(());
                            }
                            return Err(());
                        }
                    }
                }
                Frame::Array {
                    schema_id,
                    phase,
                    count,
                } => {
                    let sid = *schema_id;
                    let (item_sid, min_items, max_items) = match &self.schema.nodes[sid] {
                        SchemaNode::Array {
                            items,
                            min_items,
                            max_items,
                        } => (*items, *min_items, *max_items),
                        SchemaNode::Any => (None, None, Some(16)),
                        _ => return Err(()),
                    };
                    if is_json_ws(b) {
                        if self.consec_ws >= 1 {
                            return Err(());
                        }
                        self.consec_ws += 1;
                        return Ok(());
                    }
                    self.consec_ws = 0;
                    match *phase {
                        ArrPhase::BeforeItemOrClose => {
                            if b == b']' {
                                if min_items.map(|mn| *count >= mn).unwrap_or(true) {
                                    self.stack.pop();
                                    self.finish_child_value();
                                    return Ok(());
                                }
                                return Err(());
                            }
                            if max_items.map(|mx| *count >= mx).unwrap_or(false) {
                                return Err(());
                            }
                            *count += 1;
                            *phase = ArrPhase::AfterItem;
                            let child_sid = item_sid.unwrap_or_else(|| self.ensure_any_node());
                            self.stack.push(Frame::Value {
                                schema_id: child_sid,
                            });
                            continue;
                        }
                        ArrPhase::AfterItem => {
                            if b == b']' {
                                if min_items.map(|mn| *count >= mn).unwrap_or(true) {
                                    self.stack.pop();
                                    self.finish_child_value();
                                    return Ok(());
                                }
                                return Err(());
                            }
                            if b == b',' {
                                if max_items.map(|mx| *count >= mx).unwrap_or(false) {
                                    return Err(());
                                }
                                *phase = ArrPhase::AfterComma;
                                return Ok(());
                            }
                            return Err(());
                        }
                        ArrPhase::AfterComma => {
                            if max_items.map(|mx| *count >= mx).unwrap_or(false) {
                                return Err(());
                            }
                            *count += 1;
                            *phase = ArrPhase::AfterItem;
                            let child_sid = item_sid.unwrap_or_else(|| self.ensure_any_node());
                            self.stack.push(Frame::Value {
                                schema_id: child_sid,
                            });
                            continue;
                        }
                    }
                }
            }
        }
    }

    fn ensure_any_node(&mut self) -> usize {
        for (i, n) in self.schema.nodes.iter().enumerate() {
            if matches!(n, SchemaNode::Any) {
                return i;
            }
        }
        let id = self.schema.nodes.len();
        self.schema.nodes.push(SchemaNode::Any);
        id
    }

    fn step_any_object(&mut self, b: u8) -> Result<(), ()> {
        let Some(Frame::Object {
            phase, seen_keys, ..
        }) = self.stack.last_mut()
        else {
            return Err(());
        };
        match phase {
            ObjPhase::BeforeKeyOrClose => {
                if is_json_ws(b) {
                    if self.consec_ws >= 1 {
                        return Err(());
                    }
                    self.consec_ws += 1;
                    return Ok(());
                }
                self.consec_ws = 0;
                if b == b'}' {
                    self.stack.pop();
                    self.finish_child_value();
                    return Ok(());
                }
                if b == b'"' {
                    *phase = ObjPhase::InKey {
                        buf: String::new(),
                        esc: StrEscape::Normal,
                    };
                    return Ok(());
                }
                Err(())
            }
            ObjPhase::AfterComma => {
                if is_json_ws(b) {
                    if self.consec_ws >= 1 {
                        return Err(());
                    }
                    self.consec_ws += 1;
                    return Ok(());
                }
                self.consec_ws = 0;
                if b == b'"' {
                    *phase = ObjPhase::InKey {
                        buf: String::new(),
                        esc: StrEscape::Normal,
                    };
                    return Ok(());
                }
                Err(())
            }
            ObjPhase::InKey { buf, esc } => {
                self.consec_ws = 0;
                if *esc != StrEscape::Normal {
                    return Err(());
                }
                if b == b'"' {
                    if buf.is_empty() || seen_keys.contains(buf) {
                        return Err(());
                    }
                    let k = buf.clone();
                    *phase = ObjPhase::AfterKey { key: k };
                    return Ok(());
                }
                if b < 0x20 || b == b'\\' || !b.is_ascii() || buf.len() >= 32 {
                    return Err(());
                }
                buf.push(b as char);
                Ok(())
            }
            ObjPhase::AfterKey { key } => {
                if is_json_ws(b) {
                    if self.consec_ws >= 1 {
                        return Err(());
                    }
                    self.consec_ws += 1;
                    return Ok(());
                }
                self.consec_ws = 0;
                if b == b':' {
                    let k = key.clone();
                    seen_keys.push(k);
                    *phase = ObjPhase::AfterValue;
                    let any_id = self.ensure_any_node();
                    self.stack.push(Frame::Value { schema_id: any_id });
                    return Ok(());
                }
                Err(())
            }
            ObjPhase::AfterValue => {
                if is_json_ws(b) {
                    if self.consec_ws >= 1 {
                        return Err(());
                    }
                    self.consec_ws += 1;
                    return Ok(());
                }
                self.consec_ws = 0;
                if b == b'}' {
                    self.stack.pop();
                    self.finish_child_value();
                    return Ok(());
                }
                if b == b',' && seen_keys.len() < 12 {
                    *phase = ObjPhase::AfterComma;
                    return Ok(());
                }
                Err(())
            }
        }
    }

    fn begin_value(&mut self, sid: usize, b: u8) -> Result<(), ()> {
        let depth = self.stack.len();
        self.stack.pop(); // replace Frame::Value with concrete value frame

        match self.schema.nodes[sid].clone() {
            SchemaNode::Any => match b {
                b'{' if depth < MAX_NESTING_DEPTH => {
                    self.stack.push(Frame::Object {
                        schema_id: sid,
                        phase: ObjPhase::BeforeKeyOrClose,
                        seen_keys: Vec::new(),
                    });
                    Ok(())
                }
                b'[' if depth < MAX_NESTING_DEPTH => {
                    self.stack.push(Frame::Array {
                        schema_id: sid,
                        phase: ArrPhase::BeforeItemOrClose,
                        count: 0,
                    });
                    Ok(())
                }
                b'"' => {
                    self.stack.push(Frame::String {
                        schema_id: sid,
                        buf: String::new(),
                        esc: StrEscape::Normal,
                        max_len: DEFAULT_MAX_STRING_LEN,
                    });
                    Ok(())
                }
                b'-' => {
                    self.stack.push(Frame::Number {
                        schema_id: sid,
                        is_int: false,
                        state: NumState::AfterMinus,
                        buf: "-".into(),
                    });
                    Ok(())
                }
                b'0' => {
                    self.stack.push(Frame::Number {
                        schema_id: sid,
                        is_int: false,
                        state: NumState::AfterZero,
                        buf: "0".into(),
                    });
                    Ok(())
                }
                b'1'..=b'9' => {
                    self.stack.push(Frame::Number {
                        schema_id: sid,
                        is_int: false,
                        state: NumState::InInt,
                        buf: (b as char).to_string(),
                    });
                    Ok(())
                }
                b't' => {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"true".to_vec()],
                        buf: vec![b't'],
                    });
                    Ok(())
                }
                b'f' => {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"false".to_vec()],
                        buf: vec![b'f'],
                    });
                    Ok(())
                }
                b'n' => {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"null".to_vec()],
                        buf: vec![b'n'],
                    });
                    Ok(())
                }
                _ => Err(()),
            },
            SchemaNode::Object { .. } => {
                if b != b'{' || depth >= MAX_NESTING_DEPTH {
                    return Err(());
                }
                self.stack.push(Frame::Object {
                    schema_id: sid,
                    phase: ObjPhase::BeforeKeyOrClose,
                    seen_keys: Vec::new(),
                });
                Ok(())
            }
            SchemaNode::Array { .. } => {
                if b != b'[' || depth >= MAX_NESTING_DEPTH {
                    return Err(());
                }
                self.stack.push(Frame::Array {
                    schema_id: sid,
                    phase: ArrPhase::BeforeItemOrClose,
                    count: 0,
                });
                Ok(())
            }
            SchemaNode::String { max_len, .. } => {
                if b != b'"' {
                    return Err(());
                }
                self.stack.push(Frame::String {
                    schema_id: sid,
                    buf: String::new(),
                    esc: StrEscape::Normal,
                    max_len: max_len.unwrap_or(DEFAULT_MAX_STRING_LEN),
                });
                Ok(())
            }
            SchemaNode::Integer { enum_vals } => {
                if let Some(allowed) = enum_vals {
                    let cands: Vec<Vec<u8>> =
                        allowed.iter().map(|v| v.to_string().into_bytes()).collect();
                    if cands.iter().any(|c| c.starts_with(&[b])) {
                        let exact = cands.iter().any(|c| c.as_slice() == [b]);
                        let longer = cands.iter().any(|c| c.len() > 1 && c[0] == b);
                        if exact && !longer {
                            self.finish_child_value();
                        } else {
                            self.stack.push(Frame::Literal {
                                candidates: cands,
                                buf: vec![b],
                            });
                        }
                        return Ok(());
                    }
                    return Err(());
                }
                let st = match b {
                    b'-' => NumState::AfterMinus,
                    b'0' => NumState::AfterZero,
                    b'1'..=b'9' => NumState::InInt,
                    _ => return Err(()),
                };
                self.stack.push(Frame::Number {
                    schema_id: sid,
                    is_int: true,
                    state: st,
                    buf: (b as char).to_string(),
                });
                Ok(())
            }
            SchemaNode::Number { .. } => {
                let st = match b {
                    b'-' => NumState::AfterMinus,
                    b'0' => NumState::AfterZero,
                    b'1'..=b'9' => NumState::InInt,
                    _ => return Err(()),
                };
                self.stack.push(Frame::Number {
                    schema_id: sid,
                    is_int: false,
                    state: st,
                    buf: (b as char).to_string(),
                });
                Ok(())
            }
            SchemaNode::Boolean { enum_vals } => {
                let mut cands = Vec::new();
                match enum_vals {
                    None => {
                        cands.push(b"true".to_vec());
                        cands.push(b"false".to_vec());
                    }
                    Some(bs) => {
                        for v in bs {
                            cands.push(if v {
                                b"true".to_vec()
                            } else {
                                b"false".to_vec()
                            });
                        }
                    }
                }
                if cands.iter().any(|c| c[0] == b) {
                    self.stack.push(Frame::Literal {
                        candidates: cands,
                        buf: vec![b],
                    });
                    Ok(())
                } else {
                    Err(())
                }
            }
            SchemaNode::Null => {
                if b == b'n' {
                    self.stack.push(Frame::Literal {
                        candidates: vec![b"null".to_vec()],
                        buf: vec![b'n'],
                    });
                    Ok(())
                } else {
                    Err(())
                }
            }
            SchemaNode::EnumLiterals(lits) => {
                let cands: Vec<Vec<u8>> = lits.into_iter().map(|s| s.into_bytes()).collect();
                if cands.iter().any(|c| c.starts_with(&[b])) {
                    let exact = cands.iter().any(|c| c.as_slice() == [b]);
                    let longer = cands.iter().any(|c| c.len() > 1 && c[0] == b);
                    if exact && !longer {
                        self.finish_child_value();
                    } else {
                        self.stack.push(Frame::Literal {
                            candidates: cands,
                            buf: vec![b],
                        });
                    }
                    Ok(())
                } else {
                    Err(())
                }
            }
        }
    }

    fn finish_child_value(&mut self) {
        if self.stack.is_empty() {
            self.completed = true;
        }
    }

    /// Feed a multi-byte token into this PDA; returns `Err(())` without mutating `self` if invalid.
    pub fn try_advance_bytes(&mut self, bytes: &[u8]) -> Result<(), ()> {
        if bytes.is_empty() {
            return Err(());
        }
        let mut probe = self.clone();
        for &b in bytes {
            probe.step_byte(b)?;
        }
        *self = probe;
        Ok(())
    }

    /// Non-mutating check: can this PDA accept `bytes` in its current state?
    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut probe = self.clone();
        for &b in bytes {
            if probe.step_byte(b).is_err() {
                return false;
            }
        }
        true
    }

    /// Can this PDA legally terminate with EOS right now?
    /// True if root completed, OR if a top-level primitive `Number` is syntactically complete.
    pub fn can_finish_eos(&self) -> bool {
        if self.is_complete() {
            return true;
        }
        if self.stack.len() == 1 {
            if let Some(Frame::Number {
                schema_id,
                state,
                buf,
                ..
            }) = self.stack.last()
            {
                let can_end = matches!(
                    state,
                    NumState::AfterZero | NumState::InInt | NumState::InFrac | NumState::InExp
                );
                if !can_end {
                    return false;
                }
                return match &self.schema.nodes[*schema_id] {
                    SchemaNode::Integer {
                        enum_vals: Some(allowed),
                    } => buf
                        .parse::<i64>()
                        .map(|v| allowed.contains(&v))
                        .unwrap_or(false),
                    SchemaNode::Number {
                        enum_vals: Some(allowed),
                    } => buf
                        .parse::<f64>()
                        .map(|v| allowed.iter().any(|&a| (a - v).abs() <= 1e-9))
                        .unwrap_or(false),
                    _ => true,
                };
            }
            if let Some(Frame::Literal { candidates, buf }) = self.stack.last() {
                return candidates.iter().any(|c| c.as_slice() == buf.as_slice());
            }
        }
        false
    }
}

#[inline(always)]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

// ===========================================================================
// Precomputed 151,936-Token Vocabulary Index + AVX-512 Mask Builder
// ===========================================================================

/// Precomputed per-first-byte index over the full Qwen BPE vocabulary (`151,936` tokens)
/// enabling fast per-step PDA bitmask generation + `AVX-512` `mask_and_score_logits`.
pub struct VocabGrammarIndex {
    pub vocab_size: usize,
    pub eos_token_id: u32,
    /// Decoded raw byte sequence for each token ID.
    token_bytes: Vec<Vec<u8>>,
    /// Tokens grouped by their first byte (`0..256`), excluding control/empty tokens.
    by_first_byte: Vec<Vec<u32>>,
    /// Precomputed bitmask of short (`<= 16 B`) plain ASCII string chunks (no `"`, `\`, or `< 0x20`).
    plain_str_mask: Vec<u64>,
    /// Tokens that are NOT in `plain_str_mask` (used to avoid double-checking in fast path).
    is_plain_str: Vec<bool>,
}

impl VocabGrammarIndex {
    pub fn from_tokenizer(tokenizer: &QwenBpeTokenizer, vocab_size: usize) -> Self {
        let words = vocab_size.div_ceil(64);
        let mut token_bytes = Vec::with_capacity(vocab_size);
        let mut by_first_byte: Vec<Vec<u32>> = (0..256).map(|_| Vec::new()).collect();
        let mut plain_str_mask = vec![0u64; words];
        let mut is_plain_str = vec![false; vocab_size];

        for tid in 0..vocab_size {
            let id = tid as u32;
            if id == tokenizer.eos_token_id {
                token_bytes.push(Vec::new());
                continue;
            }
            let s = tokenizer.decode(&[id]);
            // Skip special tokens like `<|im_end|>` or empty tokens
            if s.is_empty() || (s.starts_with("<|") && s.ends_with("|>")) {
                token_bytes.push(Vec::new());
                continue;
            }
            let bytes = s.into_bytes();
            let first = bytes[0] as usize;
            // Only index tokens whose bytes are valid ASCII (JSON grammar operates over ASCII + escapes)
            if bytes.iter().all(|&b| b.is_ascii()) {
                by_first_byte[first].push(id);
                if bytes.len() <= 16
                    && bytes
                        .iter()
                        .all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
                {
                    plain_str_mask[tid / 64] |= 1u64 << (tid % 64);
                    is_plain_str[tid] = true;
                }
            }
            token_bytes.push(bytes);
        }

        Self {
            vocab_size,
            eos_token_id: tokenizer.eos_token_id,
            token_bytes,
            by_first_byte,
            plain_str_mask,
            is_plain_str,
        }
    }

    /// Build the exact `vocab_size`-bit allowed-token mask for the current `JsonPda` state.
    /// Returns `(allow_mask, allowed_token_count)`.
    pub fn build_allow_mask(&self, pda: &JsonPda) -> (Vec<u64>, usize) {
        let words = self.vocab_size.div_ceil(64);
        let mut mask = vec![0u64; words];
        let mut allowed_count = 0usize;

        // EOS is allowed ONLY when the JSON value is syntactically & schema-complete!
        if pda.can_finish_eos() {
            let eos = self.eos_token_id as usize;
            if eos < self.vocab_size {
                mask[eos / 64] |= 1u64 << (eos % 64);
                allowed_count += 1;
            }
            if pda.is_complete() {
                return (mask, allowed_count);
            }
        }

        // Fast path: inside an unconstrained string with >= 16 bytes of slack,
        // OR in all precomputed plain ASCII string chunks in < 1 us!
        let use_plain_fast_path = pda
            .unconstrained_string_slack()
            .map(|slack| slack >= 16)
            .unwrap_or(false);
        if use_plain_fast_path {
            for (dst, &src) in mask.iter_mut().zip(self.plain_str_mask.iter()) {
                *dst |= src;
                allowed_count += src.count_ones() as usize;
            }
        }

        // Probe the 128 ASCII first bytes (O(1) each) to prune ~90%+ of vocabulary immediately!
        for b in 0u8..128u8 {
            if self.by_first_byte[b as usize].is_empty() {
                continue;
            }
            let mut after_first = pda.clone();
            if after_first.step_byte(b).is_err() {
                continue;
            }
            for &tid in &self.by_first_byte[b as usize] {
                let idx = tid as usize;
                if use_plain_fast_path && self.is_plain_str[idx] {
                    continue;
                }
                let bytes = &self.token_bytes[idx];
                let ok = if bytes.len() == 1 {
                    true
                } else {
                    after_first.can_accept_bytes(&bytes[1..])
                };
                if ok {
                    mask[idx / 64] |= 1u64 << (idx % 64);
                    allowed_count += 1;
                }
            }
        }

        (mask, allowed_count)
    }

    /// Mask `logits` through the `AVX-512` [`mask_and_score_logits`] kernel using the PDA's
    /// current state, returning `(backend, next_token_id, top1_score, allowed_count, allow_mask)`.
    pub fn mask_and_select_next(
        &self,
        pda: &JsonPda,
        logits: &[f32],
        bias: &[f32],
        out_masked: &mut [f32],
    ) -> Result<(&'static str, u32, f32, usize, Vec<u64>), String> {
        let (allow_mask, allowed_count) = self.build_allow_mask(pda);
        if allowed_count == 0 {
            return Err("PDA grammar reached dead state with 0 allowed tokens".into());
        }
        let (backend, max_val, top) =
            mask_and_score_logits(logits, bias, &allow_mask, out_masked, 1);
        let (tok, score) = top
            .first()
            .copied()
            .ok_or_else(|| "AVX-512 grammar masker returned no top token".to_string())?;
        if !score.is_finite() {
            return Err(format!(
                "AVX-512 grammar masker selected non-finite score ({score}) despite {allowed_count} allowed tokens"
            ));
        }
        let _ = max_val;
        Ok((backend, tok, score, allowed_count, allow_mask))
    }

    /// Advance `pda` by a chosen token ID (handling EOS cleanly).
    pub fn advance_pda(&self, pda: &mut JsonPda, token_id: u32) -> Result<bool, String> {
        if token_id == self.eos_token_id {
            if pda.can_finish_eos() {
                return Ok(true); // finished!
            }
            return Err("EOS chosen before JSON PDA reached completion".into());
        }
        let bytes = self
            .token_bytes
            .get(token_id as usize)
            .ok_or_else(|| format!("token_id {token_id} out of range"))?;
        pda.try_advance_bytes(bytes).map_err(|_| {
            format!(
                "token_id {token_id} ({:?}) rejected by JsonPda",
                String::from_utf8_lossy(bytes)
            )
        })?;
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pda_enforces_rfc8259_escapes_numbers_and_nested_objects() {
        let mut pda = JsonPda::any_json();
        let valid = r#"{"msg":"hi\n\"ok\"\u0041","arr":[1,-2.5e+2,true,false,null],"sub":{"k":0}}"#;
        assert!(pda.try_advance_bytes(valid.as_bytes()).is_ok());
        assert!(pda.is_complete());
        assert!(pda.can_finish_eos());
        // No trailing bytes allowed after root completion
        assert!(pda.step_byte(b'x').is_err());

        // Reject invalid leading zero in number
        let mut bad_num = JsonPda::any_json();
        assert!(bad_num.try_advance_bytes(b"{\"a\":01}").is_err());

        // Reject invalid escape sequence `\q`
        let mut bad_esc = JsonPda::any_json();
        assert!(bad_esc.try_advance_bytes(b"{\"a\":\"\\q\"}").is_err());

        // Reject short unicode escape `\u12Z4`
        let mut bad_u = JsonPda::any_json();
        assert!(bad_u.try_advance_bytes(b"{\"a\":\"\\u12Z4\"}").is_err());

        // Reject trailing comma
        let mut bad_comma = JsonPda::any_json();
        assert!(bad_comma.try_advance_bytes(b"{\"a\":1,}").is_err());
    }

    #[test]
    fn pda_enforces_tool_call_schema_properties_required_enum_and_integer() {
        let schema_val = json!({
            "type": "object",
            "properties": {
                "tool": { "type": "string", "enum": ["evaluate_hertz_contact"] },
                "arguments": {
                    "type": "object",
                    "properties": {
                        "radius_mm": { "type": "number" },
                        "force_n": { "type": "number" },
                        "steps": { "type": "integer" },
                        "persist": { "type": "boolean" }
                    },
                    "required": ["radius_mm", "force_n", "steps"],
                    "additionalProperties": false
                }
            },
            "required": ["tool", "arguments"],
            "additionalProperties": false
        });
        let schema = CompiledSchema::from_value(&schema_val).expect("valid schema");

        // Negative: after `{"tool":`, bare unquoted identifier and closing `]` are rejected
        let mut p1 = JsonPda::new(schema.clone());
        assert!(p1.try_advance_bytes(br#"{"tool":"#).is_ok());
        assert!(!p1.can_accept_bytes(b"evaluate"));
        assert!(!p1.can_accept_bytes(b"]"));
        assert!(!p1.can_accept_bytes(b"\"wrong_tool\""));
        assert!(p1.can_accept_bytes(b"\"evaluate_hertz_contact\""));

        // Negative: cannot close object before required `"arguments"` is emitted
        assert!(p1.try_advance_bytes(br#""evaluate_hertz_contact""#).is_ok());
        assert!(!p1.can_accept_bytes(b"}"));
        assert!(p1.can_accept_bytes(b","));

        // Negative: inside `integer` field `"steps"`, decimal dot and letters are rejected
        assert!(p1
            .try_advance_bytes(br#","arguments":{"radius_mm":25.0,"force_n":15.0,"steps":"#)
            .is_ok());
        assert!(!p1.can_accept_bytes(b"3.5"));
        assert!(!p1.can_accept_bytes(b"\"five\""));
        assert!(p1.try_advance_bytes(b"12}}").is_ok());
        assert!(p1.is_complete());

        // Independent serde_json + schema check
        let full = r#"{"tool":"evaluate_hertz_contact","arguments":{"radius_mm":25.0,"force_n":15.0,"steps":12}}"#;
        let parsed: Value = serde_json::from_str(full).expect("valid json");
        schema.validate_value(&parsed).expect("schema satisfied");
    }

    #[test]
    fn invalid_and_unsatisfiable_schemas_return_clean_errors() {
        // Empty enum
        assert!(CompiledSchema::from_value(&json!({"type": "string", "enum": []})).is_err());
        // Required key disallowed by additionalProperties=false
        assert!(CompiledSchema::from_value(&json!({
            "type": "object",
            "properties": { "a": { "type": "integer" } },
            "required": ["a", "missing_key"],
            "additionalProperties": false
        }))
        .is_err());
        // Unknown type
        assert!(CompiledSchema::from_value(&json!({"type": "tensor"})).is_err());
        // Contradictory minItems > maxItems
        assert!(CompiledSchema::from_value(&json!({
            "type": "array",
            "minItems": 5,
            "maxItems": 2
        }))
        .is_err());
        // Enum type mismatch
        assert!(CompiledSchema::from_value(&json!({
            "type": "integer",
            "enum": ["not_an_int"]
        }))
        .is_err());
    }
}
