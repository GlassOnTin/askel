// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

use askel_serve::protocol::{
    build_anthropic_json_response, build_anthropic_sse_events, build_openai_json_response,
    format_anthropic_request, format_openai_request, parse_assistant_output, FormattedPrompt,
    ParsedAssistantOutput,
};
use askel_serve::resident_tools::ToolCallStreamFilter;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const FIXED_SEED: u64 = 0xA5CE_1F0D_5EED_2026;
const MAX_INPUT_BYTES: usize = 512;
const DEFAULT_FUZZ_CASES: usize = 64;
const MAX_FUZZ_CASES: usize = 4096;
const CORPUS_JSON: &str = include_str!("protocol_corpus.json");
static RECEIPT_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
struct Corpus {
    outputs: Vec<OutputCase>,
    requests: Vec<RequestCase>,
    streams: Vec<StreamCase>,
}

#[derive(Debug)]
struct OutputCase {
    name: String,
    input: String,
    started_in_thinking: bool,
    expected: Option<ExpectedOutput>,
}

#[derive(Debug)]
struct ExpectedOutput {
    thinking: Option<String>,
    text: String,
    calls: Vec<ExpectedCall>,
}

#[derive(Debug)]
struct ExpectedCall {
    name: String,
    input: Value,
}

#[derive(Debug)]
struct RequestCase {
    name: String,
    targets: Vec<String>,
    request: Value,
    default_max_tokens: usize,
    expect_ok: bool,
    expected_max_tokens: Option<usize>,
    prompt_order: Vec<String>,
}

#[derive(Debug)]
struct StreamCase {
    name: String,
    input: String,
    expected: String,
}

fn required_str<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("corpus field '{key}' must be a string"))
}

fn required_array<'a>(value: &'a Value, key: &str) -> Result<&'a [Value], String> {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| format!("corpus field '{key}' must be an array"))
}

fn parse_expected_output(value: &Value) -> Result<ExpectedOutput, String> {
    let thinking = match value.get("thinking") {
        Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        _ => return Err("expected output 'thinking' must be a string or null".into()),
    };
    let text = required_str(value, "text")?.to_string();
    let mut calls = Vec::new();
    for call in required_array(value, "calls")? {
        calls.push(ExpectedCall {
            name: required_str(call, "name")?.to_string(),
            input: call
                .get("input")
                .cloned()
                .ok_or_else(|| "expected call is missing 'input'".to_string())?,
        });
    }
    Ok(ExpectedOutput {
        thinking,
        text,
        calls,
    })
}

fn load_corpus() -> Result<Corpus, String> {
    let root: Value = serde_json::from_str(CORPUS_JSON)
        .map_err(|e| format!("protocol_corpus.json is invalid JSON: {e}"))?;
    if root.get("version").and_then(Value::as_u64) != Some(1) {
        return Err("protocol_corpus.json version must be 1".into());
    }

    let mut outputs = Vec::new();
    for value in required_array(&root, "outputs")? {
        let input = required_str(value, "input")?.to_string();
        if input.len() > MAX_INPUT_BYTES {
            return Err(format!("output control exceeds {MAX_INPUT_BYTES} bytes"));
        }
        outputs.push(OutputCase {
            name: required_str(value, "name")?.to_string(),
            input,
            started_in_thinking: value
                .get("started_in_thinking")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            expected: value.get("expect").map(parse_expected_output).transpose()?,
        });
    }

    let mut requests = Vec::new();
    for value in required_array(&root, "requests")? {
        let name = required_str(value, "name")?.to_string();
        let targets = required_array(value, "targets")?
            .iter()
            .map(|target| {
                let target = target
                    .as_str()
                    .ok_or_else(|| format!("request '{name}' target must be a string"))?;
                if target != "anthropic" && target != "openai" {
                    return Err(format!("request '{name}' has unknown target '{target}'"));
                }
                Ok(target.to_string())
            })
            .collect::<Result<Vec<_>, String>>()?;
        if targets.is_empty() {
            return Err(format!("request '{name}' has no targets"));
        }
        let request = value
            .get("request")
            .cloned()
            .ok_or_else(|| format!("request '{name}' is missing request JSON"))?;
        if request.to_string().len() > MAX_INPUT_BYTES {
            return Err(format!("request '{name}' exceeds {MAX_INPUT_BYTES} bytes"));
        }
        let default_max_tokens = value
            .get("default_max_tokens")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("request '{name}' default_max_tokens is invalid"))?;
        let expect_ok = match required_str(value, "expect")? {
            "ok" => true,
            "error" => false,
            other => return Err(format!("request '{name}' has unknown expect '{other}'")),
        };
        let expected_max_tokens = value
            .get("expected_max_tokens")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok());
        let prompt_order = required_array(value, "prompt_order")?
            .iter()
            .map(|marker| {
                marker
                    .as_str()
                    .filter(|marker| !marker.is_empty())
                    .map(ToString::to_string)
                    .ok_or_else(|| format!("request '{name}' has an empty prompt marker"))
            })
            .collect::<Result<Vec<_>, String>>()?;
        requests.push(RequestCase {
            name,
            targets,
            request,
            default_max_tokens,
            expect_ok,
            expected_max_tokens,
            prompt_order,
        });
    }

    let mut streams = Vec::new();
    for value in required_array(&root, "streams")? {
        let input = required_str(value, "input")?.to_string();
        if input.len() > MAX_INPUT_BYTES {
            return Err(format!("stream control exceeds {MAX_INPUT_BYTES} bytes"));
        }
        streams.push(StreamCase {
            name: required_str(value, "name")?.to_string(),
            input,
            expected: required_str(value, "expected")?.to_string(),
        });
    }

    if outputs.is_empty() || requests.is_empty() || streams.is_empty() {
        return Err("protocol corpus categories must not be empty".into());
    }
    let mut names = HashSet::new();
    for (kind, name) in outputs
        .iter()
        .map(|case| ("output", case.name.as_str()))
        .chain(requests.iter().map(|case| ("request", case.name.as_str())))
        .chain(streams.iter().map(|case| ("stream", case.name.as_str())))
    {
        if !names.insert((kind, name)) {
            return Err(format!("duplicate {kind} corpus name '{name}'"));
        }
    }
    for required in [
        "empty",
        "plain_ascii",
        "thinking_explicit_terminated",
        "thinking_explicit_unterminated",
        "json_call",
        "xml_call_typed_values",
        "malformed_tool_closer_truncated",
        "unicode_nul_json_call",
        "crlf_beside_xml_markers",
        "multiple_json_calls_preserve_order",
        "elided_function_open_regression",
    ] {
        if !outputs.iter().any(|case| case.name == required) {
            return Err(format!("required output control '{required}' is absent"));
        }
    }

    Ok(Corpus {
        outputs,
        requests,
        streams,
    })
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CaseInput {
    bytes: Vec<u8>,
    text: String,
}

impl CaseInput {
    fn original(text: &str) -> Self {
        Self {
            bytes: text.as_bytes().to_vec(),
            text: text.to_string(),
        }
    }

    fn from_bytes(bytes: Vec<u8>) -> Self {
        let text = String::from_utf8_lossy(&bytes).into_owned();
        Self { bytes, text }
    }
}

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next() % upper as u64) as usize
    }
}

fn case_seed(corpus_index: usize, case_index: usize) -> u64 {
    let corpus = (corpus_index as u64).wrapping_add(1);
    let case = (case_index as u64).wrapping_add(1);
    FIXED_SEED
        ^ corpus.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ case.wrapping_mul(0xD1B5_4A32_D192_ED03).rotate_left(23)
}

fn generate_case(original: &str, corpus_index: usize, case_index: usize) -> CaseInput {
    if case_index == 0 {
        return CaseInput::original(original);
    }

    let mut rng = SplitMix64::new(case_seed(corpus_index, case_index));
    let mut bytes = original.as_bytes().to_vec();
    let operations = 1 + rng.below(4);
    for _ in 0..operations {
        match rng.below(6) {
            0 if !bytes.is_empty() => {
                let index = rng.below(bytes.len());
                bytes[index] = rng.next() as u8;
            }
            1 if !bytes.is_empty() => {
                let index = rng.below(bytes.len());
                bytes[index] ^= 1 << rng.below(8);
            }
            2 => {
                if bytes.len() < MAX_INPUT_BYTES {
                    let index = rng.below(bytes.len() + 1);
                    bytes.insert(index, rng.next() as u8);
                } else if !bytes.is_empty() {
                    let index = rng.below(bytes.len());
                    bytes[index] = rng.next() as u8;
                }
            }
            3 if !bytes.is_empty() => {
                let index = rng.below(bytes.len());
                bytes.remove(index);
            }
            4 if !bytes.is_empty() => {
                let new_len = rng.below(bytes.len() + 1);
                bytes.truncate(new_len);
            }
            5 if !bytes.is_empty() => {
                let start = rng.below(bytes.len());
                let max_len = 16.min(bytes.len() - start);
                let len = 1 + rng.below(max_len);
                let duplicated = bytes[start..start + len].to_vec();
                let at = rng.below(bytes.len() + 1);
                let allowed = MAX_INPUT_BYTES - bytes.len();
                let copied = allowed.min(duplicated.len());
                bytes.splice(at..at, duplicated[..copied].iter().copied());
            }
            _ => {}
        }
    }
    bytes.truncate(MAX_INPUT_BYTES);

    // A mutation that happens to select the original byte is still made non-vacuous.
    if bytes == original.as_bytes() {
        if bytes.is_empty() {
            bytes.push(rng.next() as u8);
        } else {
            let index = rng.below(bytes.len());
            bytes[index] ^= 1 << rng.below(8);
        }
    }
    CaseInput::from_bytes(bytes)
}

fn parse_case_count(raw: Option<&str>) -> usize {
    raw.and_then(|raw| raw.trim().parse::<i128>().ok())
        .map(|count| count.clamp(1, MAX_FUZZ_CASES as i128) as usize)
        .unwrap_or(DEFAULT_FUZZ_CASES)
}

fn fuzz_case_count() -> usize {
    parse_case_count(std::env::var("ASKEL_PARSER_FUZZ_CASES").ok().as_deref())
}

#[derive(Debug)]
struct CaseFailure {
    property: String,
    detail: String,
    panic: bool,
}

impl CaseFailure {
    fn new(property: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            property: property.into(),
            detail: detail.into(),
            panic: false,
        }
    }
}

type CaseResult = Result<(), CaseFailure>;

fn require(condition: bool, property: &str, detail: impl Into<String>) -> CaseResult {
    if condition {
        Ok(())
    } else {
        Err(CaseFailure::new(property, detail))
    }
}

fn panic_detail(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn catch_case<F>(panic_property: &str, case: F) -> Result<(), CaseFailure>
where
    F: FnOnce() -> CaseResult,
{
    match catch_unwind(AssertUnwindSafe(case)) {
        Ok(result) => result,
        Err(payload) => Err(CaseFailure {
            property: format!("{panic_property}.panic"),
            detail: panic_detail(payload),
            panic: true,
        }),
    }
}

struct CaseContext<'a> {
    target: &'a str,
    corpus_name: &'a str,
    corpus_index: usize,
    case_index: usize,
    input: &'a CaseInput,
}

fn input_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn receipt_directory() -> Result<PathBuf, String> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest
        .parent()
        .and_then(|path| path.parent())
        .ok_or_else(|| "CARGO_MANIFEST_DIR has no workspace-root ancestor".to_string())?;
    Ok(workspace.join("target/ci-logs/parser-fuzz"))
}

fn write_receipt(context: &CaseContext<'_>, failure: &CaseFailure) -> Result<PathBuf, String> {
    let directory = receipt_directory()?;
    fs::create_dir_all(&directory)
        .map_err(|e| format!("create receipt directory {}: {e}", directory.display()))?;
    let sequence = RECEIPT_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let path = directory.join(format!(
        "protocol-c{:04}-m{:04}-p{}-r{}.json",
        context.corpus_index,
        context.case_index,
        std::process::id(),
        sequence
    ));
    let receipt = json!({
        "version": 1,
        "target": context.target,
        "property": failure.property,
        "seed": FIXED_SEED,
        "seed_hex": format!("0x{FIXED_SEED:016x}"),
        "corpus_name": context.corpus_name,
        "corpus_index": context.corpus_index,
        "case_index": context.case_index,
        "case_kind": if context.case_index == 0 { "original" } else { "mutation" },
        "input_byte_len": context.input.bytes.len(),
        "input_hex": input_hex(&context.input.bytes),
        "input_utf8_lossy": context.input.text,
        "error_kind": if failure.panic { "panic" } else { "property" },
        "error": failure.detail,
        "receipt_path": path,
    });
    let mut encoded = serde_json::to_string_pretty(&receipt)
        .map_err(|e| format!("serialize failure receipt: {e}"))?;
    encoded.push('\n');
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options
        .open(&path)
        .map_err(|e| format!("create failure receipt {}: {e}", path.display()))?;
    file.write_all(encoded.as_bytes())
        .map_err(|e| format!("write failure receipt {}: {e}", path.display()))?;
    #[cfg(unix)]
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("set failure receipt permissions {}: {e}", path.display()))?;
    Ok(path)
}

fn run_real_case<F>(context: &CaseContext<'_>, panic_property: &str, case: F) -> Result<(), String>
where
    F: FnOnce() -> CaseResult,
{
    match catch_case(panic_property, case) {
        Ok(()) => Ok(()),
        Err(failure) => {
            let summary = format!(
                "{} corpus={} corpus_index={} case_index={} property={}: {}",
                context.target,
                context.corpus_name,
                context.corpus_index,
                context.case_index,
                failure.property,
                failure.detail
            );
            match write_receipt(context, &failure) {
                Ok(path) => Err(format!("{summary}; receipt={}", path.display())),
                Err(receipt_error) => Err(format!("{summary}; receipt_error={receipt_error}")),
            }
        }
    }
}

fn parsed_snapshot(parsed: &ParsedAssistantOutput) -> Value {
    json!({
        "thinking": parsed.thinking,
        "text": parsed.text,
        "tool_calls": parsed.tool_calls.iter().map(|call| json!({
            "id": call.id,
            "name": call.name,
            "input": call.input,
        })).collect::<Vec<_>>(),
    })
}

fn check_expected_output(
    case: &OutputCase,
    started_in_thinking: bool,
    parsed: &ParsedAssistantOutput,
) -> CaseResult {
    if started_in_thinking != case.started_in_thinking {
        return Ok(());
    }
    let Some(expected) = &case.expected else {
        return Ok(());
    };
    require(
        parsed.thinking == expected.thinking,
        "corpus.expected.thinking",
        format!(
            "expected {:?}, got {:?}",
            expected.thinking, parsed.thinking
        ),
    )?;
    require(
        parsed.text == expected.text,
        "corpus.expected.text",
        format!("expected {:?}, got {:?}", expected.text, parsed.text),
    )?;
    require(
        parsed.tool_calls.len() == expected.calls.len(),
        "corpus.expected.call_count",
        format!(
            "expected {} calls, got {}",
            expected.calls.len(),
            parsed.tool_calls.len()
        ),
    )?;
    for (index, expected_call) in expected.calls.iter().enumerate() {
        let call = parsed.tool_calls.get(index).ok_or_else(|| {
            CaseFailure::new("corpus.expected.call", format!("missing call {index}"))
        })?;
        require(
            call.name == expected_call.name,
            "corpus.expected.call_name",
            format!(
                "call {index}: expected name {:?}, got {:?}",
                expected_call.name, call.name
            ),
        )?;
        require(
            call.input == expected_call.input,
            "corpus.expected.call_input",
            format!(
                "call {index}: expected input {}, got {}",
                expected_call.input, call.input
            ),
        )?;
    }
    Ok(())
}

fn check_json_adapters(
    parsed: &ParsedAssistantOutput,
    anthropic: &Value,
    openai: &Value,
    hit_max_tokens: bool,
    input_tokens: usize,
    output_tokens: usize,
) -> CaseResult {
    let content = anthropic
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| CaseFailure::new("anthropic.content", "content is not an array"))?;
    let anthropic_calls = content
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
        .collect::<Vec<_>>();
    let choice = openai
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| CaseFailure::new("openai.choice", "choices[0] is absent"))?;
    let message = choice
        .get("message")
        .and_then(Value::as_object)
        .ok_or_else(|| CaseFailure::new("openai.message", "message is not an object"))?;
    let empty_calls = Vec::new();
    let openai_calls = match message.get("tool_calls") {
        Some(value) => value
            .as_array()
            .ok_or_else(|| CaseFailure::new("openai.tool_calls", "tool_calls is not an array"))?,
        None => &empty_calls,
    };
    require(
        anthropic_calls.len() == parsed.tool_calls.len()
            && openai_calls.len() == parsed.tool_calls.len(),
        "json.call_count",
        format!(
            "parsed={}, anthropic={}, openai={}",
            parsed.tool_calls.len(),
            anthropic_calls.len(),
            openai_calls.len()
        ),
    )?;

    for (index, expected) in parsed.tool_calls.iter().enumerate() {
        let anthropic_call = anthropic_calls[index];
        let openai_call = &openai_calls[index];
        require(
            anthropic_call.get("id").and_then(Value::as_str) == Some(expected.id.as_str())
                && openai_call.get("id").and_then(Value::as_str) == Some(expected.id.as_str()),
            "json.call_id",
            format!("call {index} id differs across adapters"),
        )?;
        let function = openai_call
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                CaseFailure::new(
                    "openai.function",
                    format!("call {index} function is absent"),
                )
            })?;
        require(
            anthropic_call.get("name").and_then(Value::as_str) == Some(expected.name.as_str())
                && function.get("name").and_then(Value::as_str) == Some(expected.name.as_str()),
            "json.call_name_order",
            format!("call {index} name/order differs across adapters"),
        )?;
        require(
            anthropic_call.get("input") == Some(&expected.input),
            "anthropic.call_input",
            format!("call {index} input differs from parsed input"),
        )?;
        let arguments = function
            .get("arguments")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                CaseFailure::new(
                    "openai.arguments",
                    format!("call {index} function.arguments is not a string"),
                )
            })?;
        let reparsed: Value = serde_json::from_str(arguments).map_err(|e| {
            CaseFailure::new(
                "openai.arguments_reparse",
                format!("call {index} arguments are invalid JSON: {e}"),
            )
        })?;
        require(
            reparsed == expected.input,
            "openai.arguments_roundtrip",
            format!("call {index}: expected {}, got {reparsed}", expected.input),
        )?;
    }

    let expected_anthropic_stop = if !parsed.tool_calls.is_empty() {
        "tool_use"
    } else if hit_max_tokens {
        "max_tokens"
    } else {
        "end_turn"
    };
    let expected_openai_finish = if !parsed.tool_calls.is_empty() {
        "tool_calls"
    } else if hit_max_tokens {
        "length"
    } else {
        "stop"
    };
    require(
        anthropic.get("stop_reason").and_then(Value::as_str) == Some(expected_anthropic_stop),
        "anthropic.stop_precedence",
        format!(
            "expected {expected_anthropic_stop}, got {}",
            anthropic["stop_reason"]
        ),
    )?;
    require(
        choice.get("finish_reason").and_then(Value::as_str) == Some(expected_openai_finish),
        "openai.finish_precedence",
        format!(
            "expected {expected_openai_finish}, got {}",
            choice["finish_reason"]
        ),
    )?;
    require(
        anthropic["usage"]["input_tokens"] == json!(input_tokens)
            && anthropic["usage"]["output_tokens"] == json!(output_tokens)
            && openai["usage"]["prompt_tokens"] == json!(input_tokens)
            && openai["usage"]["completion_tokens"] == json!(output_tokens)
            && openai["usage"]["total_tokens"] == json!(input_tokens + output_tokens),
        "json.usage",
        "response token usage differs from the fixed synthetic counts",
    )?;
    Ok(())
}

#[derive(Debug)]
struct SseFrame {
    event: String,
    data: Value,
}

fn parse_sse(sse: &str) -> Result<Vec<SseFrame>, CaseFailure> {
    let body = sse
        .strip_suffix("\n\n")
        .ok_or_else(|| CaseFailure::new("sse.framing", "stream does not end with an empty line"))?;
    let mut frames = Vec::new();
    for (index, frame) in body.split("\n\n").enumerate() {
        let mut lines = frame.split('\n');
        let event = lines
            .next()
            .and_then(|line| line.strip_prefix("event: "))
            .ok_or_else(|| {
                CaseFailure::new("sse.framing", format!("frame {index} has no event line"))
            })?
            .to_string();
        let data = lines
            .next()
            .and_then(|line| line.strip_prefix("data: "))
            .ok_or_else(|| {
                CaseFailure::new("sse.framing", format!("frame {index} has no data line"))
            })?;
        require(
            lines.next().is_none(),
            "sse.framing",
            format!("frame {index} has unexpected extra lines"),
        )?;
        let data: Value = serde_json::from_str(data).map_err(|e| {
            CaseFailure::new(
                "sse.data_json",
                format!("frame {index} data is not JSON: {e}"),
            )
        })?;
        require(
            data.get("type").and_then(Value::as_str) == Some(event.as_str()),
            "sse.event_type_match",
            format!("frame {index} event and payload type differ"),
        )?;
        frames.push(SseFrame { event, data });
    }
    Ok(frames)
}

#[derive(Debug)]
struct BlockState {
    kind: String,
    active: bool,
    accumulated: String,
}

fn check_sse(
    sse: &str,
    parsed: &ParsedAssistantOutput,
    anthropic: &Value,
    msg_id: &str,
    model: &str,
    input_tokens: usize,
    output_tokens: usize,
) -> CaseResult {
    let frames = parse_sse(sse)?;
    require(
        frames.first().map(|frame| frame.event.as_str()) == Some("message_start"),
        "sse.message_start_first",
        "first event is not message_start",
    )?;
    require(
        frames.last().map(|frame| frame.event.as_str()) == Some("message_stop"),
        "sse.message_stop_last",
        "last event is not message_stop",
    )?;
    require(
        frames
            .iter()
            .filter(|frame| frame.event == "message_start")
            .count()
            == 1
            && frames
                .iter()
                .filter(|frame| frame.event == "message_stop")
                .count()
                == 1
            && frames
                .iter()
                .filter(|frame| frame.event == "message_delta")
                .count()
                == 1,
        "sse.message_lifecycle",
        "message_start, message_delta, or message_stop count is not one",
    )?;
    require(
        frames.len() >= 3 && frames[frames.len() - 2].event == "message_delta",
        "sse.message_delta_order",
        "message_delta is not immediately before message_stop",
    )?;

    let start_message = frames[0]
        .data
        .get("message")
        .and_then(Value::as_object)
        .ok_or_else(|| CaseFailure::new("sse.message_start", "message is absent"))?;
    require(
        start_message.get("id").and_then(Value::as_str) == Some(msg_id)
            && start_message.get("model").and_then(Value::as_str) == Some(model)
            && start_message["usage"]["input_tokens"] == json!(input_tokens)
            && start_message["usage"]["output_tokens"] == json!(0),
        "sse.message_start_fields",
        "message_start id/model/usage does not match the response inputs",
    )?;

    let mut expected_kinds = Vec::new();
    if parsed.thinking.is_some() {
        expected_kinds.push("thinking");
    }
    if !parsed.text.is_empty() || (parsed.tool_calls.is_empty() && parsed.thinking.is_none()) {
        expected_kinds.push("text");
    }
    expected_kinds.extend(std::iter::repeat("tool_use").take(parsed.tool_calls.len()));

    let mut blocks: Vec<BlockState> = Vec::new();
    let mut active_index = None;
    for (frame_index, frame) in frames.iter().enumerate().take(frames.len() - 1).skip(1) {
        match frame.event.as_str() {
            "content_block_start" => {
                require(
                    active_index.is_none(),
                    "sse.block_order",
                    format!("frame {frame_index} starts a block before the prior block stops"),
                )?;
                let index = frame
                    .data
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|index| index as usize)
                    .ok_or_else(|| {
                        CaseFailure::new("sse.block_index", "block start index is absent")
                    })?;
                require(
                    index == blocks.len(),
                    "sse.block_indices_contiguous",
                    format!("expected start index {}, got {index}", blocks.len()),
                )?;
                let content = frame
                    .data
                    .get("content_block")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        CaseFailure::new("sse.block_start", "content_block is absent")
                    })?;
                let kind = content
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| CaseFailure::new("sse.block_start", "block type is absent"))?;
                require(
                    expected_kinds.get(index) == Some(&kind),
                    "sse.block_order",
                    format!("block {index} has unexpected type {kind}"),
                )?;
                if kind == "tool_use" {
                    let tool_index = blocks
                        .iter()
                        .filter(|block| block.kind == "tool_use")
                        .count();
                    let expected = &parsed.tool_calls[tool_index];
                    require(
                        content.get("id").and_then(Value::as_str) == Some(expected.id.as_str())
                            && content.get("name").and_then(Value::as_str)
                                == Some(expected.name.as_str())
                            && content.get("input") == Some(&json!({})),
                        "sse.tool_start",
                        format!("tool block {index} id/name/initial input differs"),
                    )?;
                }
                blocks.push(BlockState {
                    kind: kind.to_string(),
                    active: true,
                    accumulated: String::new(),
                });
                active_index = Some(index);
            }
            "content_block_delta" => {
                let index = frame
                    .data
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|index| index as usize)
                    .ok_or_else(|| {
                        CaseFailure::new("sse.block_index", "block delta index is absent")
                    })?;
                require(
                    active_index == Some(index)
                        && blocks.get(index).is_some_and(|block| block.active),
                    "sse.block_balance",
                    format!("delta for inactive or out-of-order block {index}"),
                )?;
                let delta = frame
                    .data
                    .get("delta")
                    .and_then(Value::as_object)
                    .ok_or_else(|| CaseFailure::new("sse.delta", "delta object is absent"))?;
                let block = &mut blocks[index];
                let (expected_delta, field) = match block.kind.as_str() {
                    "thinking" => ("thinking_delta", "thinking"),
                    "text" => ("text_delta", "text"),
                    "tool_use" => ("input_json_delta", "partial_json"),
                    other => {
                        return Err(CaseFailure::new(
                            "sse.block_type",
                            format!("unknown block type {other}"),
                        ))
                    }
                };
                require(
                    delta.get("type").and_then(Value::as_str) == Some(expected_delta),
                    "sse.delta_type",
                    format!("block {index} expected delta type {expected_delta}"),
                )?;
                let piece = delta.get(field).and_then(Value::as_str).ok_or_else(|| {
                    CaseFailure::new("sse.delta_payload", format!("block {index} lacks {field}"))
                })?;
                block.accumulated.push_str(piece);
            }
            "content_block_stop" => {
                let index = frame
                    .data
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|index| index as usize)
                    .ok_or_else(|| {
                        CaseFailure::new("sse.block_index", "block stop index is absent")
                    })?;
                require(
                    active_index == Some(index)
                        && blocks.get(index).is_some_and(|block| block.active),
                    "sse.block_balance",
                    format!("stop for inactive or out-of-order block {index}"),
                )?;
                blocks[index].active = false;
                active_index = None;
            }
            "message_delta" => {
                require(
                    frame_index == frames.len() - 2 && active_index.is_none(),
                    "sse.message_delta_order",
                    "message_delta precedes an open block or is misplaced",
                )?;
            }
            other => {
                return Err(CaseFailure::new(
                    "sse.event_order",
                    format!("unexpected event '{other}' at frame {frame_index}"),
                ))
            }
        }
    }
    require(
        active_index.is_none()
            && blocks.iter().all(|block| !block.active)
            && blocks.len() == expected_kinds.len(),
        "sse.block_balance",
        "blocks are unbalanced or their count differs from parsed content",
    )?;

    let mut tool_index = 0usize;
    for (index, block) in blocks.iter().enumerate() {
        match block.kind.as_str() {
            "thinking" => require(
                parsed.thinking.as_deref() == Some(block.accumulated.as_str()),
                "sse.thinking_reassembly",
                format!("thinking block {index} differs from parsed thinking"),
            )?,
            "text" => require(
                parsed.text == block.accumulated,
                "sse.text_reassembly",
                format!("text block {index} differs from parsed text"),
            )?,
            "tool_use" => {
                let expected = &parsed.tool_calls[tool_index];
                let reparsed: Value = serde_json::from_str(&block.accumulated).map_err(|e| {
                    CaseFailure::new(
                        "sse.partial_json_reparse",
                        format!("tool block {index} partial_json is invalid: {e}"),
                    )
                })?;
                require(
                    reparsed == expected.input,
                    "sse.partial_json_match",
                    format!(
                        "tool block {index}: expected {}, got {reparsed}",
                        expected.input
                    ),
                )?;
                tool_index += 1;
            }
            _ => {}
        }
    }

    let message_delta = &frames[frames.len() - 2].data;
    require(
        message_delta["usage"]["output_tokens"] == anthropic["usage"]["output_tokens"]
            && message_delta["usage"]["output_tokens"] == json!(output_tokens)
            && message_delta["delta"]["stop_reason"] == anthropic["stop_reason"],
        "sse.final_usage_stop",
        "message_delta usage/stop reason differs from the Anthropic JSON response",
    )?;
    Ok(())
}

fn check_protocol_case(case: &OutputCase, input: &CaseInput, original: bool) -> CaseResult {
    require(
        input.bytes.len() <= MAX_INPUT_BYTES,
        "fuzz.input_cap",
        format!("input is {} bytes", input.bytes.len()),
    )?;
    for started_in_thinking in [false, true] {
        let parsed = parse_assistant_output(&input.text, started_in_thinking);
        let parsed_again = parse_assistant_output(&input.text, started_in_thinking);
        require(
            parsed_snapshot(&parsed) == parsed_snapshot(&parsed_again),
            "parse.deterministic_output_and_ids",
            "two parses of identical input differ",
        )?;
        if original {
            check_expected_output(case, started_in_thinking, &parsed)?;
        }

        for hit_max_tokens in [false, true] {
            let msg_id = "msg_protocol_fuzz";
            let chat_id = "chatcmpl_protocol_fuzz";
            let model = "synthetic-qwen";
            let input_tokens = 37usize;
            let output_tokens = 13usize;
            let created = 1_700_000_000u64;

            let anthropic = build_anthropic_json_response(
                msg_id,
                model,
                &parsed,
                input_tokens,
                output_tokens,
                hit_max_tokens,
            );
            let anthropic_again = build_anthropic_json_response(
                msg_id,
                model,
                &parsed,
                input_tokens,
                output_tokens,
                hit_max_tokens,
            );
            require(
                anthropic == anthropic_again,
                "anthropic.deterministic_json",
                "identical Anthropic JSON builds differ",
            )?;
            let openai = build_openai_json_response(
                chat_id,
                created,
                model,
                &parsed,
                input_tokens,
                output_tokens,
                hit_max_tokens,
            );
            let openai_again = build_openai_json_response(
                chat_id,
                created,
                model,
                &parsed,
                input_tokens,
                output_tokens,
                hit_max_tokens,
            );
            require(
                openai == openai_again,
                "openai.deterministic_json",
                "identical OpenAI JSON builds differ",
            )?;
            check_json_adapters(
                &parsed,
                &anthropic,
                &openai,
                hit_max_tokens,
                input_tokens,
                output_tokens,
            )?;

            let sse = build_anthropic_sse_events(
                msg_id,
                model,
                &parsed,
                input_tokens,
                output_tokens,
                hit_max_tokens,
            );
            let sse_again = build_anthropic_sse_events(
                msg_id,
                model,
                &parsed,
                input_tokens,
                output_tokens,
                hit_max_tokens,
            );
            require(
                sse == sse_again,
                "anthropic.deterministic_sse",
                "identical Anthropic SSE builds differ",
            )?;
            check_sse(
                &sse,
                &parsed,
                &anthropic,
                msg_id,
                model,
                input_tokens,
                output_tokens,
            )?;
        }
    }
    Ok(())
}

fn formatted_snapshot(formatted: &FormattedPrompt) -> Value {
    json!({
        "system_prefix_text": formatted.system_prefix_text,
        "history_prefix_text": formatted.history_prefix_text,
        "full_prompt_text": formatted.full_prompt_text,
        "enable_thinking": formatted.enable_thinking,
        "max_tokens": formatted.max_tokens,
        "stream": formatted.stream,
        "model": formatted.model,
        "stop_sequences": formatted.stop_sequences,
    })
}

fn check_request_case(
    case: &RequestCase,
    target: &str,
    input: &CaseInput,
    original: bool,
) -> CaseResult {
    require(
        input.bytes.len() <= MAX_INPUT_BYTES,
        "request.input_cap",
        format!("input is {} bytes", input.bytes.len()),
    )?;
    let value = match serde_json::from_str::<Value>(&input.text) {
        Ok(value) => value,
        Err(error) if original => {
            return Err(CaseFailure::new(
                "request.corpus_json",
                format!("original request is not JSON: {error}"),
            ))
        }
        Err(_) => Value::String(input.text.clone()),
    };
    let shape_valid = value
        .as_object()
        .and_then(|object| object.get("messages"))
        .is_some_and(Value::is_array);
    let expect_ok = if original {
        case.expect_ok
    } else {
        shape_valid
    };
    if original {
        require(
            case.expect_ok == shape_valid,
            "request.control_shape",
            "corpus expect and request shape disagree",
        )?;
    }

    let formatted = match target {
        "anthropic" => format_anthropic_request(&value, case.default_max_tokens),
        "openai" => format_openai_request(&value, case.default_max_tokens),
        _ => {
            return Err(CaseFailure::new(
                "request.target",
                format!("unknown target {target}"),
            ))
        }
    };
    let formatted = match (formatted, expect_ok) {
        (Ok(formatted), true) => formatted,
        (Err(_), false) => return Ok(()),
        (Err(error), true) => {
            return Err(CaseFailure::new(
                "request.valid_shape",
                format!("valid request returned Err: {error}"),
            ))
        }
        (Ok(_), false) => {
            return Err(CaseFailure::new(
                "request.invalid_shape",
                "non-object or missing/non-array messages request returned Ok",
            ))
        }
    };

    let repeated = match target {
        "anthropic" => format_anthropic_request(&value, case.default_max_tokens),
        "openai" => format_openai_request(&value, case.default_max_tokens),
        _ => unreachable!(),
    }
    .map_err(|error| CaseFailure::new("request.repeat", error))?;
    require(
        formatted_snapshot(&formatted) == formatted_snapshot(&repeated),
        "request.deterministic",
        "identical request formatting calls differ",
    )?;
    require(
        (1..=2048).contains(&formatted.max_tokens),
        "request.max_tokens_clamp",
        format!("max_tokens {} is outside 1..=2048", formatted.max_tokens),
    )?;
    if original {
        if let Some(expected) = case.expected_max_tokens {
            require(
                formatted.max_tokens == expected,
                "request.max_tokens_control",
                format!(
                    "expected max_tokens {expected}, got {}",
                    formatted.max_tokens
                ),
            )?;
        }
    }
    require(
        formatted
            .history_prefix_text
            .starts_with(&formatted.system_prefix_text)
            && formatted
                .full_prompt_text
                .starts_with(&formatted.history_prefix_text),
        "request.prefix_order",
        "system/history/full prompt prefix relationship is broken",
    )?;

    if original {
        let mut cursor = 0usize;
        for marker in &case.prompt_order {
            let found = formatted.full_prompt_text[cursor..]
                .find(marker)
                .map(|position| cursor + position)
                .ok_or_else(|| {
                    CaseFailure::new(
                        "request.prompt_order",
                        format!("marker {marker:?} is absent or out of order"),
                    )
                })?;
            cursor = found + marker.len();
        }
    }
    Ok(())
}

fn run_filter_chunks(chunks: &[&str]) -> String {
    let mut filter = ToolCallStreamFilter::new();
    let mut output = String::new();
    for chunk in chunks {
        filter.push(chunk, &mut |piece| output.push_str(piece));
    }
    filter.finish(&mut |piece| output.push_str(piece));
    output
}

fn stream_boundaries(input: &str) -> Vec<usize> {
    if input.is_ascii() {
        return (0..=input.len()).collect();
    }
    let mut boundaries = input
        .char_indices()
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    if boundaries.last().copied() != Some(input.len()) {
        boundaries.push(input.len());
    }
    boundaries
}

fn check_stream_case(case: &StreamCase, input: &CaseInput, original: bool) -> CaseResult {
    require(
        input.bytes.len() <= MAX_INPUT_BYTES,
        "stream.input_cap",
        format!("input is {} bytes", input.bytes.len()),
    )?;
    let whole = run_filter_chunks(&[input.text.as_str()]);
    let whole_again = run_filter_chunks(&[input.text.as_str()]);
    require(
        whole == whole_again,
        "stream.deterministic",
        "whole-input filtering is not deterministic",
    )?;
    if original {
        require(
            whole == case.expected,
            "stream.expected_output",
            format!("expected {:?}, got {:?}", case.expected, whole),
        )?;
    }

    let boundaries = stream_boundaries(&input.text);
    let split_kind = if input.text.is_ascii() {
        "ASCII byte"
    } else {
        "Unicode character"
    };
    for split in boundaries.iter().copied() {
        let actual = run_filter_chunks(&[&input.text[..split], &input.text[split..]]);
        require(
            actual == whole,
            "stream.split_invariance",
            format!("{split_kind} split {split}: whole={whole:?}, split={actual:?}"),
        )?;
    }

    let mut chunks = Vec::new();
    for pair in boundaries.windows(2) {
        chunks.push(&input.text[pair[0]..pair[1]]);
    }
    let characterwise = run_filter_chunks(&chunks);
    require(
        characterwise == whole,
        "stream.characterwise_invariance",
        format!("whole={whole:?}, characterwise={characterwise:?}"),
    )?;
    Ok(())
}

fn run_output_at(case: &OutputCase, corpus_index: usize, case_index: usize) -> Result<(), String> {
    let input = generate_case(&case.input, corpus_index, case_index);
    let context = CaseContext {
        target: "protocol.assistant_output",
        corpus_name: &case.name,
        corpus_index,
        case_index,
        input: &input,
    };
    run_real_case(&context, "protocol.assistant_output", || {
        check_protocol_case(case, &input, case_index == 0)
    })
}

fn run_request_at(
    case: &RequestCase,
    target: &str,
    corpus_index: usize,
    case_index: usize,
) -> Result<(), String> {
    let original = case.request.to_string();
    let input = generate_case(&original, corpus_index, case_index);
    let target_name = format!("protocol.request.{target}");
    let context = CaseContext {
        target: &target_name,
        corpus_name: &case.name,
        corpus_index,
        case_index,
        input: &input,
    };
    run_real_case(&context, &target_name, || {
        check_request_case(case, target, &input, case_index == 0)
    })
}

fn run_stream_at(case: &StreamCase, corpus_index: usize, case_index: usize) -> Result<(), String> {
    let input = generate_case(&case.input, corpus_index, case_index);
    let context = CaseContext {
        target: "resident_tools.stream_filter",
        corpus_name: &case.name,
        corpus_index,
        case_index,
        input: &input,
    };
    run_real_case(&context, "resident_tools.stream_filter", || {
        check_stream_case(case, &input, case_index == 0)
    })
}

#[test]
fn mutation_generation_is_stable_count_independent_and_bounded() -> Result<(), String> {
    let corpus = load_corpus()?;
    require(
        parse_case_count(None) == 64
            && parse_case_count(Some("invalid")) == 64
            && parse_case_count(Some("-8")) == 1
            && parse_case_count(Some("0")) == 1
            && parse_case_count(Some("1")) == 1
            && parse_case_count(Some("256")) == 256
            && parse_case_count(Some("4096")) == 4096
            && parse_case_count(Some("4097")) == 4096,
        "harness.case_count",
        "ASKEL_PARSER_FUZZ_CASES default/clamp control failed",
    )
    .map_err(|failure| failure.detail)?;

    for (corpus_index, case) in corpus.outputs.iter().enumerate() {
        let short = (0..=3)
            .map(|case_index| generate_case(&case.input, corpus_index, case_index))
            .collect::<Vec<_>>();
        let long = (0..=12)
            .map(|case_index| generate_case(&case.input, corpus_index, case_index))
            .collect::<Vec<_>>();
        require(
            short == long[..short.len()] && short.iter().all(|input| input.bytes.len() <= 512),
            "harness.count_independence",
            format!("case prefix or byte cap changed for {}", case.name),
        )
        .map_err(|failure| failure.detail)?;
        let replay = (0..=12)
            .map(|case_index| generate_case(&case.input, corpus_index, case_index))
            .collect::<Vec<_>>();
        require(
            replay == long,
            "harness.deterministic_mutation",
            format!("same seed/indices differ for {}", case.name),
        )
        .map_err(|failure| failure.detail)?;
        require(
            long.iter()
                .skip(1)
                .any(|input| input.bytes != case.input.as_bytes()),
            "harness.non_vacuous_mutation",
            format!("no mutant changed {}", case.name),
        )
        .map_err(|failure| failure.detail)?;
    }
    Ok(())
}

#[test]
fn harness_controls_catch_injected_err_and_panic_without_receipts() -> Result<(), String> {
    let injected_error = catch_case("harness.injected_err", || {
        Err(CaseFailure::new(
            "harness.injected_err",
            "injected Err control",
        ))
    })
    .expect_err("injected Err was not reported");
    require(
        !injected_error.panic && injected_error.detail == "injected Err control",
        "harness.injected_err",
        "injected Err was not preserved",
    )
    .map_err(|failure| failure.detail)?;

    let injected_panic = catch_case("harness.injected_panic", || -> CaseResult {
        panic!("injected panic control")
    })
    .expect_err("injected panic was not caught");
    require(
        injected_panic.panic && injected_panic.detail.contains("injected panic control"),
        "harness.injected_panic",
        "injected panic detail was not preserved",
    )
    .map_err(|failure| failure.detail)?;

    // Neither control calls run_real_case, so neither can create a CI failure receipt.
    Ok(())
}

#[test]
fn protocol_corpus_replays_originals_then_bounded_mutations() -> Result<(), String> {
    let corpus = load_corpus()?;
    let mutation_count = fuzz_case_count();
    for (corpus_index, case) in corpus.outputs.iter().enumerate() {
        run_output_at(case, corpus_index, 0)?;
    }
    for (corpus_index, case) in corpus.outputs.iter().enumerate() {
        for case_index in 1..=mutation_count {
            run_output_at(case, corpus_index, case_index)?;
        }
    }
    println!(
        "assistant-output controls: {} originals + {} deterministic mutations",
        corpus.outputs.len(),
        corpus.outputs.len() * mutation_count
    );
    Ok(())
}

#[test]
fn request_corpus_replays_originals_then_bounded_mutations() -> Result<(), String> {
    let corpus = load_corpus()?;
    let mutation_count = fuzz_case_count();
    for (corpus_index, case) in corpus.requests.iter().enumerate() {
        for target in &case.targets {
            run_request_at(case, target, corpus_index, 0)?;
        }
    }
    for (corpus_index, case) in corpus.requests.iter().enumerate() {
        for case_index in 1..=mutation_count {
            for target in &case.targets {
                run_request_at(case, target, corpus_index, case_index)?;
            }
        }
    }
    println!(
        "request controls: {} originals + {} deterministic mutations per selected API target",
        corpus.requests.len(),
        corpus.requests.len() * mutation_count
    );
    Ok(())
}

#[test]
fn stream_filter_corpus_replays_originals_then_bounded_split_mutations() -> Result<(), String> {
    let corpus = load_corpus()?;
    let mutation_count = fuzz_case_count();
    for (corpus_index, case) in corpus.streams.iter().enumerate() {
        run_stream_at(case, corpus_index, 0)?;
    }
    for (corpus_index, case) in corpus.streams.iter().enumerate() {
        for case_index in 1..=mutation_count {
            run_stream_at(case, corpus_index, case_index)?;
        }
    }
    println!(
        "stream-filter controls: {} originals + {} deterministic mutations; whole, every two-way boundary split, and characterwise",
        corpus.streams.len(),
        corpus.streams.len() * mutation_count
    );
    Ok(())
}
