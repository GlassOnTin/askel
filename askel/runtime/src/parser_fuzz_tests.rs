use std::fs::{self, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use askel_trajectories::json::parse_json;
use serde_json::{Value, json};

use crate::grammar::{CompiledSchema, JsonPda};

const FIXED_SEED: u64 = 0x41_53_4b_45_4c_50_41_53;
const MAX_INPUT_LEN: usize = 512;
const DEFAULT_CASES: usize = 64;
const MAX_CASES: usize = 4096;

struct JsonControl {
    name: &'static str,
    bytes: &'static [u8],
    parse_ok: Option<bool>,
    pda_ok: Option<bool>,
}

macro_rules! json_control {
    ($name:literal, $bytes:expr, $parse_ok:expr, $pda_ok:expr) => {
        JsonControl {
            name: $name,
            bytes: $bytes,
            parse_ok: $parse_ok,
            pda_ok: $pda_ok,
        }
    };
}

const JSON_CORPUS: &[JsonControl] = &[
    json_control!(
        "mcp_initialize_compact",
        br#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"synthetic","version":"1"}}}"#,
        Some(true),
        Some(true)
    ),
    json_control!(
        "mcp_notification_compact",
        br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        Some(true),
        Some(true)
    ),
    json_control!(
        "mcp_tools_call_nested",
        br#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"evaluate","arguments":{"radii":[1,2.5,-3e2],"persist":true,"note":null}}}"#,
        Some(true),
        Some(true)
    ),
    json_control!(
        "mcp_response_escapes",
        br#"{"jsonrpc":"2.0","id":3,"result":"\"\\\/\b\f\n\r\tA"}"#,
        Some(true),
        Some(true)
    ),
    json_control!(
        "mcp_escaped_nul",
        br#"{"jsonrpc":"2.0","id":4,"result":"a\u0000b"}"#,
        Some(true),
        Some(true)
    ),
    json_control!(
        "mcp_unicode_utf8",
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"result\":\"3× µ\"}".as_bytes(),
        Some(true),
        None
    ),
    json_control!(
        "mcp_lossy_invalid_utf8_inside_string",
        b"{\"jsonrpc\":\"2.0\",\"id\":\"\xff\",\"method\":\"initialize\"}",
        Some(true),
        None
    ),
    json_control!(
        "json_single_space_whitespace",
        br#"{ "jsonrpc" : "2.0", "id" : 6, "method" : "ping" }"#,
        Some(true),
        None
    ),
    json_control!(
        "json_bounded_nesting_six",
        br#"[[[[[[0]]]]]]"#,
        Some(true),
        Some(true)
    ),
    json_control!(
        "json_root_number",
        br#"-2.5e+2"#,
        Some(true),
        Some(true)
    ),
    json_control!(
        "pda_nesting_above_bound",
        br#"[[[[[[[[[[[[0]]]]]]]]]]]]"#,
        Some(true),
        Some(false)
    ),
    json_control!("empty", b"", Some(false), Some(false)),
    json_control!(
        "truncated_object",
        br#"{"jsonrpc":"2.0","id":1,"method":"initialize""#,
        Some(false),
        Some(false)
    ),
    json_control!("truncated_array", br#"[1,2"#, Some(false), Some(false)),
    json_control!("truncated_unicode_escape", br#"{"s":"\u12"#, Some(false), Some(false)),
    json_control!("invalid_escape", br#"{"s":"\q"}"#, Some(false), Some(false)),
    json_control!("trailing_comma", br#"{"a":1,}"#, Some(false), Some(false)),
    json_control!("incomplete_number", br#"1."#, Some(false), Some(false)),
    json_control!("invalid_literal", br#"tru"#, Some(false), Some(false)),
    json_control!("trailing_junk", br#"{}x"#, Some(false), Some(false)),
    json_control!(
        "raw_nul_inside_string",
        b"{\"s\":\"\x00\"}",
        Some(false),
        Some(false)
    ),
    json_control!(
        "nul_after_document",
        b"{\"jsonrpc\":\"2.0\"}\x00",
        Some(false),
        Some(false)
    ),
    json_control!(
        "invalid_utf8_after_document",
        b"{\"jsonrpc\":\"2.0\"}\xff",
        Some(false),
        Some(false)
    ),
    json_control!(
        "unescaped_newline_inside_string",
        b"{\"s\":\"a\nb\"}",
        Some(false),
        Some(false)
    ),
    // The MCP parser is exercised without assigning it an RFC conformance verdict here.
    json_control!("pda_rejects_leading_zero", br#"01"#, None, Some(false)),
];

struct SchemaControl {
    name: &'static str,
    schema: &'static str,
    valid: bool,
    valid_value: Option<&'static str>,
    invalid_value: Option<&'static str>,
}

macro_rules! schema_control {
    ($name:literal, $schema:literal, $valid:expr, $valid_value:expr, $invalid_value:expr) => {
        SchemaControl {
            name: $name,
            schema: $schema,
            valid: $valid,
            valid_value: $valid_value,
            invalid_value: $invalid_value,
        }
    };
}

const SCHEMA_CORPUS: &[SchemaControl] = &[
    schema_control!(
        "any_empty_object",
        "{}",
        true,
        Some(r#"{"a":[1,true,null]}"#),
        None
    ),
    schema_control!(
        "mcp_initialize_schema",
        r#"{"type":"object","properties":{"jsonrpc":{"type":"string","enum":["2.0"]},"id":{"type":"integer"},"method":{"type":"string"}},"required":["jsonrpc","id","method"],"additionalProperties":false}"#,
        true,
        Some(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#),
        Some(r#"{"jsonrpc":"2.0","id":"one","method":"initialize"}"#)
    ),
    schema_control!(
        "nested_tool_schema",
        r#"{"type":"object","properties":{"name":{"type":"string"},"arguments":{"type":"object","properties":{"radius":{"type":"number"},"steps":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"},"maxItems":2}},"required":["radius","steps"],"additionalProperties":false}},"required":["name","arguments"],"additionalProperties":false}"#,
        true,
        Some(r#"{"name":"evaluate","arguments":{"radius":2.5,"steps":3,"tags":["a","b"]}}"#),
        Some(r#"{"name":"evaluate","arguments":{"radius":2.5,"steps":3,"tags":["a","b","c"]}}"#)
    ),
    schema_control!(
        "string_enum",
        r#"{"type":"string","enum":["alpha","beta"]}"#,
        true,
        Some(r#""alpha""#),
        Some(r#""gamma""#)
    ),
    schema_control!(
        "bounded_integer_array",
        r#"{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}"#,
        true,
        Some("[1,2]"),
        Some(r#"[1,"x"]"#)
    ),
    schema_control!(
        "number_enum",
        r#"{"type":"number","enum":[1.5,2.5]}"#,
        true,
        Some("1.5"),
        Some("2.0")
    ),
    schema_control!(
        "heterogeneous_enum",
        r#"{"enum":[1,"1",true,null]}"#,
        true,
        Some("true"),
        Some("false")
    ),
    schema_control!("malformed_schema_json", r#"{"type":"#, false, None, None),
    schema_control!("schema_not_object", "[]", false, None, None),
    schema_control!(
        "unsupported_type",
        r#"{"type":"tensor"}"#,
        false,
        None,
        None
    ),
    schema_control!(
        "empty_enum",
        r#"{"type":"string","enum":[]}"#,
        false,
        None,
        None
    ),
    schema_control!(
        "required_but_disallowed",
        r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["missing"],"additionalProperties":false}"#,
        false,
        None,
        None
    ),
    schema_control!(
        "contradictory_array_bounds",
        r#"{"type":"array","minItems":5,"maxItems":2}"#,
        false,
        None,
        None
    ),
    schema_control!(
        "invalid_properties",
        r#"{"properties":[]}"#,
        false,
        None,
        None
    ),
    schema_control!(
        "enum_type_mismatch",
        r#"{"type":"integer","enum":["one"]}"#,
        false,
        None,
        None
    ),
];

const VALUE_PROBES: &[&str] = &[
    "null",
    "true",
    "0",
    "1.5",
    r#""alpha""#,
    "[]",
    "[1,2]",
    "{}",
    r#"{"a":[1,"x"]}"#,
    r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#,
];

#[derive(Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Mutant {
    corpus_index: usize,
    case_index: usize,
    bytes: Vec<u8>,
}

fn mutate(base: &[u8], seed: u64, corpus_index: usize, case_index: usize) -> Vec<u8> {
    assert!(base.len() <= MAX_INPUT_LEN);
    let mut rng = SplitMix64::new(
        seed ^ (corpus_index as u64 + 1).wrapping_mul(0xd6e8_feb8_6659_fd93)
            ^ (case_index as u64 + 1).wrapping_mul(0xa5a5_a5a5_5a5a_3c3c),
    );
    let mut out = base.to_vec();
    let operations = 1 + (rng.next() % 3) as usize;
    for operation_index in 0..operations {
        let operation = if operation_index == 0 {
            case_index % 6
        } else {
            (rng.next() % 6) as usize
        };
        match operation {
            0 if !out.is_empty() => {
                let at = rng.next() as usize % out.len();
                let delta = 1 + (rng.next() % 255) as u8;
                out[at] = out[at].wrapping_add(delta);
            }
            1 if !out.is_empty() => {
                let at = rng.next() as usize % out.len();
                out[at] ^= 1 << (rng.next() % 8);
            }
            2 if out.len() < MAX_INPUT_LEN => {
                let at = rng.next() as usize % (out.len() + 1);
                out.insert(at, rng.next() as u8);
            }
            3 if !out.is_empty() => {
                let at = rng.next() as usize % out.len();
                out.remove(at);
            }
            4 if !out.is_empty() => {
                let len = rng.next() as usize % out.len();
                out.truncate(len);
            }
            5 if !out.is_empty() => {
                let start = rng.next() as usize % out.len();
                let len = 1 + rng.next() as usize % (out.len() - start).min(16);
                let slice = out[start..start + len].to_vec();
                let at = rng.next() as usize % (out.len() + 1);
                out.splice(at..at, slice);
                out.truncate(MAX_INPUT_LEN);
            }
            2 => out.push(rng.next() as u8),
            _ => out.push(0x5a),
        }
    }
    out.truncate(MAX_INPUT_LEN);
    if out == base {
        if let Some(first) = out.first_mut() {
            *first ^= 1;
        } else {
            out.push(0x5a);
        }
    }
    out
}

fn json_mutants(count: usize) -> Vec<Mutant> {
    let mut out = Vec::new();
    for case_index in 0..count {
        for (corpus_index, control) in JSON_CORPUS.iter().enumerate() {
            out.push(Mutant {
                corpus_index,
                case_index,
                bytes: mutate(control.bytes, FIXED_SEED, corpus_index, case_index),
            });
        }
    }
    out
}

fn parse_case_count(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_CASES)
        .clamp(1, MAX_CASES)
}

fn configured_case_count() -> usize {
    parse_case_count(std::env::var("ASKEL_PARSER_FUZZ_CASES").ok().as_deref())
}

#[derive(Clone, Copy)]
struct CaseLocation {
    target: &'static str,
    property: &'static str,
    corpus_index: usize,
    case_index: Option<usize>,
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn receipt_path(location: CaseLocation) -> Result<PathBuf, String> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| "CARGO_MANIFEST_DIR has no workspace parent".to_string())?;
    let case = location
        .case_index
        .map(|index| format!("mutation-{index}"))
        .unwrap_or_else(|| "control".to_string());
    let stem = format!(
        "{}-{}-corpus-{}-{case}",
        location.target, location.property, location.corpus_index
    );
    let safe_stem: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Ok(workspace
        .join("target/ci-logs/parser-fuzz")
        .join(format!("{safe_stem}.json")))
}

fn write_receipt(location: CaseLocation, input: &[u8], error: &str) -> Result<PathBuf, String> {
    let path = receipt_path(location)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create receipt directory: {e}"))?;
    }
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options
        .open(&path)
        .map_err(|e| format!("open receipt {}: {e}", path.display()))?;
    #[cfg(unix)]
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("secure receipt {}: {e}", path.display()))?;
    let receipt = json!({
        "target": location.target,
        "property": location.property,
        "seed": FIXED_SEED,
        "corpus_index": location.corpus_index,
        "case_index": location.case_index,
        "input_hex": hex(input),
        "error": error,
        "receipt_path": path.to_string_lossy(),
    });
    let bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
    file.write_all(&bytes)
        .and_then(|()| file.write_all(b"\n"))
        .map_err(|e| format!("write receipt {}: {e}", path.display()))?;
    Ok(path)
}

fn run_case<F>(
    location: CaseLocation,
    input: &[u8],
    write_failure_receipt: bool,
    property: F,
) -> Result<(), String>
where
    F: FnOnce(&[u8]) -> Result<(), String>,
{
    let outcome = catch_unwind(AssertUnwindSafe(|| property(input)));
    let result = match outcome {
        Ok(result) => result,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic payload".to_string());
            Err(format!("caught panic: {detail}"))
        }
    };
    if let Err(error) = result {
        let prefix = format!(
            "{} {} corpus={} case={:?}: {error}",
            location.target, location.property, location.corpus_index, location.case_index
        );
        if write_failure_receipt {
            return match write_receipt(location, input, &error) {
                Ok(path) => Err(format!("{prefix}; receipt={}", path.display())),
                Err(receipt_error) => Err(format!("{prefix}; receipt failed: {receipt_error}")),
            };
        }
        return Err(prefix);
    }
    Ok(())
}

fn run_real<F>(location: CaseLocation, input: &[u8], property: F)
where
    F: FnOnce(&[u8]) -> Result<(), String>,
{
    if let Err(error) = run_case(location, input, true, property) {
        panic!("{error}");
    }
}

fn mcp_parse_and_stabilize(input: &[u8]) -> Result<bool, String> {
    // This is the conversion order used by the POST /mcp parser.
    let body = String::from_utf8_lossy(input);
    let parsed = match parse_json(&body) {
        Ok(parsed) => parsed,
        Err(_) => return Ok(false),
    };
    let compact = parsed.to_compact_string();
    let reparsed = parse_json(&compact)
        .map_err(|e| format!("successful parse did not reparse after serialization: {e}"))?;
    let second = reparsed.to_compact_string();
    if second != compact {
        return Err(format!(
            "compact serialization did not stabilize: first={compact:?} second={second:?}"
        ));
    }
    Ok(true)
}

#[derive(Debug)]
struct PdaOutcome {
    accepted: bool,
    eos: bool,
    complete: bool,
    rejection_offset: Option<usize>,
}

fn check_root(schema: &CompiledSchema) -> Result<(), String> {
    if schema.nodes.get(schema.root).is_none() {
        return Err(format!(
            "schema root {} is outside arena of {} nodes",
            schema.root,
            schema.nodes.len()
        ));
    }
    Ok(())
}

fn check_pda_state(
    pda: &JsonPda,
    prefix: &[u8],
    schema: Option<&CompiledSchema>,
) -> Result<(), String> {
    if pda.is_complete() && !pda.can_finish_eos() {
        return Err("is_complete was true while can_finish_eos was false".to_string());
    }
    if pda.can_finish_eos() {
        let text = std::str::from_utf8(prefix)
            .map_err(|e| format!("EOS-permitted prefix was not UTF-8: {e}"))?;
        let value: Value = serde_json::from_str(text)
            .map_err(|e| format!("EOS-permitted prefix failed serde_json: {e}"))?;
        if let Some(schema) = schema {
            schema
                .validate_value(&value)
                .map_err(|e| format!("EOS-permitted prefix failed schema validation: {e}"))?;
        }
    }
    Ok(())
}

fn check_pda(input: &[u8], schema: Option<&CompiledSchema>) -> Result<PdaOutcome, String> {
    if let Some(schema) = schema {
        check_root(schema)?;
    }
    // Every invocation is independent; no PDA is reused after an advance error.
    let mut pda = match schema {
        Some(schema) => JsonPda::new(schema.clone()),
        None => JsonPda::any_json(),
    };
    check_pda_state(&pda, &[], schema)?;
    let mut offset = 0;
    loop {
        let remaining = input.len() - offset;
        let take = if remaining == 0 {
            0
        } else {
            1 + (offset % 7).min(remaining - 1)
        };
        let end = offset + take;
        let chunk = &input[offset..end];
        let before = format!("{pda:?}");
        let predicted = pda.can_accept_bytes(chunk);
        let advanced = pda.try_advance_bytes(chunk);
        if predicted != advanced.is_ok() {
            return Err(format!(
                "can_accept_bytes={predicted} but try_advance_bytes={} at offset {offset} chunk={}",
                advanced.is_ok(),
                hex(chunk)
            ));
        }
        if advanced.is_err() {
            if format!("{pda:?}") != before {
                return Err(format!(
                    "failed advance mutated PDA at offset {offset} chunk={}",
                    hex(chunk)
                ));
            }
            check_pda_state(&pda, &input[..offset], schema)?;
            return Ok(PdaOutcome {
                accepted: false,
                eos: false,
                complete: false,
                rejection_offset: Some(offset),
            });
        }
        offset = end;
        check_pda_state(&pda, &input[..offset], schema)?;
        if offset == input.len() {
            break;
        }
    }
    Ok(PdaOutcome {
        accepted: true,
        eos: pda.can_finish_eos(),
        complete: pda.is_complete(),
        rejection_offset: None,
    })
}

fn check_json_control(control: &JsonControl, input: &[u8]) -> Result<(), String> {
    let parsed = mcp_parse_and_stabilize(input)?;
    if let Some(expected) = control.parse_ok {
        let body = String::from_utf8_lossy(input);
        let serde_ok = serde_json::from_str::<Value>(&body).is_ok();
        if serde_ok != expected {
            return Err(format!(
                "{}: named control has serde_json={serde_ok}, expected {expected}",
                control.name
            ));
        }
        if parsed != expected {
            return Err(format!(
                "{}: MCP parse result {parsed}, expected {expected}",
                control.name
            ));
        }
    }
    let outcome = check_pda(input, None)?;
    if let Some(expected) = control.pda_ok {
        let valid = if expected {
            outcome.accepted && outcome.eos
        } else {
            !outcome.eos
        };
        if !valid {
            return Err(format!(
                "{}: PDA accepted={} eos={} complete={} rejection={:?}, expected EOS acceptance={expected}",
                control.name,
                outcome.accepted,
                outcome.eos,
                outcome.complete,
                outcome.rejection_offset
            ));
        }
    }
    Ok(())
}

fn compile_schema_pair(text: &str) -> Result<(CompiledSchema, CompiledSchema), String> {
    let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let from_str = CompiledSchema::from_json_str(text)?;
    let from_value = CompiledSchema::from_value(&value)?;
    check_root(&from_str)?;
    check_root(&from_value)?;
    Ok((from_str, from_value))
}

fn check_schema_control(control: &SchemaControl, input: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(input).map_err(|e| e.to_string())?;
    let parsed_schema = serde_json::from_str::<Value>(text);
    let from_str = CompiledSchema::from_json_str(text);
    if !control.valid {
        if from_str.is_ok() {
            return Err(format!("{}: invalid schema was accepted", control.name));
        }
        if let Ok(value) = parsed_schema {
            if CompiledSchema::from_value(&value).is_ok() {
                return Err(format!(
                    "{}: from_value accepted a schema rejected by from_json_str",
                    control.name
                ));
            }
        }
        return Ok(());
    }

    let (from_str, from_value) = compile_schema_pair(text)?;
    for probe in VALUE_PROBES {
        let value: Value = serde_json::from_str(probe).map_err(|e| e.to_string())?;
        if from_str.validate_value(&value).is_ok() != from_value.validate_value(&value).is_ok() {
            return Err(format!(
                "{}: constructors disagreed while validating probe {probe}",
                control.name
            ));
        }
    }
    let valid_text = control
        .valid_value
        .ok_or_else(|| format!("{}: valid schema lacks a valid-value control", control.name))?;
    let valid: Value = serde_json::from_str(valid_text).map_err(|e| e.to_string())?;
    from_str
        .validate_value(&valid)
        .map_err(|e| format!("{}: valid value rejected: {e}", control.name))?;
    let valid_outcome = check_pda(valid_text.as_bytes(), Some(&from_str))?;
    if !valid_outcome.accepted || !valid_outcome.eos {
        return Err(format!(
            "{}: PDA rejected valid schema value at {:?}",
            control.name, valid_outcome.rejection_offset
        ));
    }
    if let Some(invalid_text) = control.invalid_value {
        let invalid: Value = serde_json::from_str(invalid_text).map_err(|e| e.to_string())?;
        if from_str.validate_value(&invalid).is_ok() {
            return Err(format!("{}: invalid value passed validation", control.name));
        }
        let invalid_outcome = check_pda(invalid_text.as_bytes(), Some(&from_str))?;
        if invalid_outcome.eos {
            return Err(format!(
                "{}: PDA permitted EOS for invalid value",
                control.name
            ));
        }
    }
    Ok(())
}

fn check_schema_mutant(input: &[u8]) -> Result<(), String> {
    let text = String::from_utf8_lossy(input);
    let parsed = serde_json::from_str::<Value>(&text);
    let from_str = CompiledSchema::from_json_str(&text);
    let value = match parsed {
        Ok(value) => value,
        Err(_) => {
            if from_str.is_ok() {
                return Err("from_json_str accepted JSON rejected by serde_json".to_string());
            }
            return Ok(());
        }
    };
    let from_value = CompiledSchema::from_value(&value);
    if from_str.is_ok() != from_value.is_ok() {
        return Err(format!(
            "schema constructors disagreed: from_json_str={} from_value={}",
            from_str.is_ok(),
            from_value.is_ok()
        ));
    }
    let (from_str, from_value) = match (from_str, from_value) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(_), Err(_)) => return Ok(()),
        _ => unreachable!("constructor agreement checked above"),
    };
    check_root(&from_str)?;
    check_root(&from_value)?;
    for probe in VALUE_PROBES {
        let probe_value: Value = serde_json::from_str(probe).map_err(|e| e.to_string())?;
        if from_str.validate_value(&probe_value).is_ok()
            != from_value.validate_value(&probe_value).is_ok()
        {
            return Err(format!(
                "constructors disagreed on validation probe {probe}"
            ));
        }
        // Acceptance is intentionally not compared with serde validation (one-way check only).
        let _ = check_pda(probe.as_bytes(), Some(&from_str))?;
    }
    Ok(())
}

#[test]
fn json_corpus_then_bounded_mutations() {
    let mut control_failures = Vec::new();
    for (corpus_index, control) in JSON_CORPUS.iter().enumerate() {
        let location = CaseLocation {
            target: "runtime-json",
            property: "named-control",
            corpus_index,
            case_index: None,
        };
        if let Err(error) = run_case(location, control.bytes, true, |input| {
            check_json_control(control, input)
        }) {
            control_failures.push(error);
        }
    }

    for mutant in json_mutants(configured_case_count()) {
        run_real(
            CaseLocation {
                target: "runtime-json",
                property: "bounded-mutation",
                corpus_index: mutant.corpus_index,
                case_index: Some(mutant.case_index),
            },
            &mutant.bytes,
            |input| {
                let _ = mcp_parse_and_stabilize(input)?;
                let _ = check_pda(input, None)?;
                Ok(())
            },
        );
    }
    assert!(
        control_failures.is_empty(),
        "named controls failed:\n{}",
        control_failures.join("\n")
    );
}

#[test]
fn schema_corpus_then_bounded_mutations() {
    run_real(
        CaseLocation {
            target: "compiled-schema",
            property: "any-json",
            corpus_index: 0,
            case_index: None,
        },
        b"{}",
        |_| {
            let any = CompiledSchema::any_json();
            check_root(&any)?;
            for probe in VALUE_PROBES {
                let value: Value = serde_json::from_str(probe).map_err(|e| e.to_string())?;
                any.validate_value(&value).map_err(|e| e.to_string())?;
            }
            Ok(())
        },
    );
    for (corpus_index, control) in SCHEMA_CORPUS.iter().enumerate() {
        run_real(
            CaseLocation {
                target: "compiled-schema",
                property: "named-control",
                corpus_index,
                case_index: None,
            },
            control.schema.as_bytes(),
            |input| check_schema_control(control, input),
        );
    }

    let cases = configured_case_count();
    for (corpus_index, control) in SCHEMA_CORPUS.iter().enumerate() {
        for case_index in 0..cases {
            let input = mutate(
                control.schema.as_bytes(),
                FIXED_SEED,
                corpus_index,
                case_index,
            );
            run_real(
                CaseLocation {
                    target: "compiled-schema",
                    property: "bounded-mutation",
                    corpus_index,
                    case_index: Some(case_index),
                },
                &input,
                |input| check_schema_mutant(input),
            );
        }
    }
}

#[test]
fn same_seed_reproduces_prefix_and_changes_input() {
    assert_eq!(parse_case_count(None), DEFAULT_CASES);
    assert_eq!(parse_case_count(Some("0")), 1);
    assert_eq!(parse_case_count(Some("1")), 1);
    assert_eq!(parse_case_count(Some("4096")), MAX_CASES);
    assert_eq!(parse_case_count(Some("4097")), MAX_CASES);

    let short = json_mutants(64);
    let long = json_mutants(256);
    assert_eq!(short, long[..short.len()]);
    assert_eq!(short, json_mutants(64));
    assert!(short.iter().all(|case| case.bytes.len() <= MAX_INPUT_LEN));
    assert!(
        short.iter().any(|case| {
            case.bytes != JSON_CORPUS[case.corpus_index].bytes && case.case_index < 6
        })
    );

    // Stable indices, rather than iteration order or a shared RNG, define each case.
    for (corpus_index, control) in JSON_CORPUS.iter().enumerate().rev() {
        for case_index in (0..256).rev() {
            assert_eq!(
                mutate(control.bytes, FIXED_SEED, corpus_index, case_index),
                long[case_index * JSON_CORPUS.len() + corpus_index].bytes
            );
        }
    }
}

#[test]
fn harness_reports_injected_error_and_panic_without_receipts() {
    let error_location = CaseLocation {
        target: "harness-control",
        property: "injected-error",
        corpus_index: 0,
        case_index: None,
    };
    let panic_location = CaseLocation {
        target: "harness-control",
        property: "injected-panic",
        corpus_index: 0,
        case_index: None,
    };
    let error_path = receipt_path(error_location).expect("control receipt path");
    let panic_path = receipt_path(panic_location).expect("control receipt path");
    let _ = fs::remove_file(&error_path);
    let _ = fs::remove_file(&panic_path);

    let error = run_case(error_location, b"synthetic-err", false, |_| {
        Err("injected Err control".to_string())
    })
    .expect_err("injected Err must be reported");
    assert!(error.contains("injected Err control"));

    let panic = run_case(panic_location, b"synthetic-panic", false, |_| {
        panic!("injected panic control")
    })
    .expect_err("injected panic must be caught and reported");
    assert!(panic.contains("caught panic: injected panic control"));
    assert!(!error_path.exists(), "Err control wrote a fake receipt");
    assert!(!panic_path.exists(), "panic control wrote a fake receipt");
}
