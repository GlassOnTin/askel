//! Anthropic `/v1/messages` and OpenAI `/v1/chat/completions` wire protocol adapter for
//! `Qwen3.8-Flash-Next` (`crucible-serve`, V18 Deliverable 2).
//!
//! - Formats Qwen3.8 ChatML (`<|im_start|>`, `<|im_end|>`, `<tools>`, `<tool_call>`,
//!   `<tool_response>`, `<think>`).
//! - Deterministically compacts verbose client tool descriptions & oversized `<system-reminder>`
//!   blocks so real `claude-code` (`2.1.291`) fits cleanly inside `--max-ctx 4096` while keeping
//!   Turn 1 and Turn 2 token prefixes 100% identical for `O(1)` CoW `36×SSM + 12×KV` prefix hits.
//! - Parses both Qwen3.8 native XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
//!   and JSON `<tool_call>{"name":...,"arguments":...}</tool_call>` into valid Anthropic `tool_use`
//!   and OpenAI `tool_calls` blocks.

use serde_json::{json, Map, Value};

pub const EOS_IM_END: u32 = 248_046;
pub const EOS_ENDOFTEXT: u32 = 248_044;

#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub input: Value,
}

#[derive(Debug, Clone)]
pub struct ParsedAssistantOutput {
    pub thinking: Option<String>,
    pub text: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone)]
pub struct FormattedPrompt {
    /// System + tool declarations prefix (`<|im_start|>system...<|im_end|>\n`) shared across sessions.
    pub system_prefix_text: String,
    /// Prompt tokens up to the end of the last non-assistant message (before `<|im_start|>assistant\n`).
    pub history_prefix_text: String,
    /// Full prompt including `<|im_start|>assistant\n...` generation header.
    pub full_prompt_text: String,
    pub enable_thinking: bool,
    pub max_tokens: usize,
    pub stream: bool,
    pub model: String,
    pub stop_sequences: Vec<String>,
}

fn compact_sentence(s: &str, max_chars: usize) -> String {
    let clean = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let first = clean
        .split_once(". ")
        .map(|(a, _)| a)
        .unwrap_or(&clean);
    if first.chars().count() <= max_chars {
        first.to_string()
    } else {
        first.chars().take(max_chars).collect()
    }
}

/// Deterministically strip oversized `<system-reminder>...</system-reminder>` blocks (`> 500` chars)
/// injected by CLI wrappers (such as repo-wide CLAUDE.md walls) while preserving short reminders
/// and 100% of the user's prompt and tool results.
fn strip_oversized_system_reminders(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<system-reminder>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<system-reminder>".len()..];
        if let Some(end) = after_open.find("</system-reminder>") {
            let inner = &after_open[..end];
            if inner.len() <= 500 {
                out.push_str("<system-reminder>");
                out.push_str(inner);
                out.push_str("</system-reminder>");
            }
            rest = &after_open[end + "</system-reminder>".len()..];
        } else {
            // Unclosed tag: keep as-is
            out.push_str(&rest[start..]);
            return out;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Compact a tool schema (Anthropic `{name, description, input_schema}` or OpenAI
/// `{type:"function", function:{name, description, parameters}}`) to a concise Qwen3.8 JSON
/// declaration that preserves EVERY tool name, required field, and parameter type.
fn compact_tool_decl(tool: &Value) -> Option<Value> {
    let obj = tool.as_object()?;
    let (name, desc, schema) = if let Some(func) = obj.get("function").and_then(Value::as_object) {
        (
            func.get("name")?.as_str()?,
            func.get("description").and_then(Value::as_str).unwrap_or(""),
            func.get("parameters"),
        )
    } else {
        (
            obj.get("name")?.as_str()?,
            obj.get("description").and_then(Value::as_str).unwrap_or(""),
            obj.get("input_schema").or_else(|| obj.get("parameters")),
        )
    };

    let mut props_out = Map::new();
    let mut req_out: Vec<Value> = Vec::new();
    if let Some(s_obj) = schema.and_then(Value::as_object) {
        if let Some(props) = s_obj.get("properties").and_then(Value::as_object) {
            for (k, v) in props {
                let mut p = Map::new();
                if let Some(t) = v.get("type") {
                    p.insert("type".into(), t.clone());
                }
                if let Some(d) = v.get("description").and_then(Value::as_str) {
                    let cd = compact_sentence(d, 48);
                    if !cd.is_empty() {
                        p.insert("description".into(), Value::String(cd));
                    }
                }
                props_out.insert(k.clone(), Value::Object(p));
            }
        }
        if let Some(req) = s_obj.get("required").and_then(Value::as_array) {
            req_out = req.clone();
        }
    }

    Some(json!({
        "type": "function",
        "function": {
            "name": name,
            "description": compact_sentence(desc, 96),
            "parameters": {
                "type": "object",
                "properties": Value::Object(props_out),
                "required": req_out,
            }
        }
    }))
}

fn format_qwen_tool_call_xml(name: &str, input: &Value) -> String {
    let mut s = format!("<tool_call>\n<function={name}>\n");
    if let Some(map) = input.as_object() {
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        for k in keys {
            let v = &map[k];
            let v_str = match v {
                Value::String(st) => st.clone(),
                other => other.to_string(),
            };
            s.push_str(&format!("<parameter={k}>\n{v_str}\n</parameter>\n"));
        }
    }
    s.push_str("</function>\n</tool_call>");
    s
}

fn extract_text_content(val: &Value) -> String {
    match val {
        Value::String(s) => strip_oversized_system_reminders(s),
        Value::Array(arr) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(obj) = item.as_object() {
                    if obj.get("type").and_then(Value::as_str) == Some("text") {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            let c = strip_oversized_system_reminders(t);
                            if !c.is_empty() {
                                parts.push(c);
                            }
                        }
                    }
                }
            }
            parts.join("\n")
        }
        _ => String::new(),
    }
}

fn build_system_header(system_raw: &str, tools: &[Value]) -> String {
    let mut out = String::from("<|im_start|>system\n");
    if !tools.is_empty() {
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for t in tools {
            if let Some(compact) = compact_tool_decl(t) {
                out.push('\n');
                out.push_str(&compact.to_string());
            }
        }
        out.push_str(
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
             <tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>\n\n\
             <IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
             - Required parameters MUST be specified\n- Do NOT wrap tool calls in markdown fences\n</IMPORTANT>\n\n",
        );
    }
    let sys_clean = compact_system_text(system_raw, 900);
    if !sys_clean.is_empty() {
        out.push_str(&sys_clean);
    } else if tools.is_empty() {
        out.push_str("You are a helpful, precise assistant.");
    }
    out.push_str("<|im_end|>\n");
    out
}

fn compact_system_text(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    trimmed.chars().take(max_chars).collect()
}

/// Format an Anthropic `/v1/messages` JSON request into Qwen3.8 ChatML.
pub fn format_anthropic_request(req: &Value, default_max_tokens: usize) -> Result<FormattedPrompt, String> {
    let obj = req
        .as_object()
        .ok_or_else(|| "Anthropic request body must be a JSON object".to_string())?;
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("qwen3.8-flash-next")
        .to_string();
    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let max_tokens = obj
        .get("max_tokens")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(default_max_tokens)
        .clamp(1, 2048);
    let enable_thinking = obj
        .get("thinking")
        .and_then(Value::as_object)
        .and_then(|t| t.get("type"))
        .and_then(Value::as_str)
        == Some("enabled");
    let stop_sequences: Vec<String> = obj
        .get("stop_sequences")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();

    let system_raw = obj
        .get("system")
        .map(extract_text_content)
        .unwrap_or_default();
    let tools = obj
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let system_prefix_text = build_system_header(&system_raw, &tools);
    let mut prompt = system_prefix_text.clone();

    let messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "Anthropic request missing 'messages' array".to_string())?;

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = msg.get("content").unwrap_or(&Value::Null);
        match role {
            "user" => {
                if let Some(arr) = content.as_array() {
                    let mut text_parts = Vec::new();
                    let mut tool_results = Vec::new();
                    for blk in arr {
                        let btype = blk.get("type").and_then(Value::as_str).unwrap_or("");
                        if btype == "tool_result" {
                            let body = match blk.get("content") {
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Array(sub)) => extract_text_content(&Value::Array(sub.clone())),
                                Some(other) => other.to_string(),
                                None => String::new(),
                            };
                            tool_results.push(body);
                        } else if btype == "text" {
                            if let Some(t) = blk.get("text").and_then(Value::as_str) {
                                let c = strip_oversized_system_reminders(t);
                                if !c.is_empty() {
                                    text_parts.push(c);
                                }
                            }
                        }
                    }
                    prompt.push_str("<|im_start|>user");
                    for tr in &tool_results {
                        prompt.push_str("\n<tool_response>\n");
                        prompt.push_str(tr.trim());
                        prompt.push_str("\n</tool_response>");
                    }
                    if !text_parts.is_empty() {
                        prompt.push('\n');
                        prompt.push_str(&text_parts.join("\n"));
                    }
                    prompt.push_str("<|im_end|>\n");
                } else {
                    let text = extract_text_content(content);
                    prompt.push_str("<|im_start|>user\n");
                    prompt.push_str(&text);
                    prompt.push_str("<|im_end|>\n");
                }
            }
            "assistant" => {
                prompt.push_str("<|im_start|>assistant\n");
                if let Some(arr) = content.as_array() {
                    let mut think_s = String::new();
                    let mut text_s = String::new();
                    let mut tc_parts = Vec::new();
                    for blk in arr {
                        let btype = blk.get("type").and_then(Value::as_str).unwrap_or("");
                        match btype {
                            "thinking" => {
                                if let Some(t) = blk.get("thinking").and_then(Value::as_str) {
                                    think_s.push_str(t);
                                }
                            }
                            "text" => {
                                if let Some(t) = blk.get("text").and_then(Value::as_str) {
                                    text_s.push_str(t);
                                }
                            }
                            "tool_use" => {
                                if let Some(name) = blk.get("name").and_then(Value::as_str) {
                                    let input = blk.get("input").cloned().unwrap_or_else(|| json!({}));
                                    tc_parts.push(format_qwen_tool_call_xml(name, &input));
                                }
                            }
                            _ => {}
                        }
                    }
                    prompt.push_str("<think>\n");
                    prompt.push_str(think_s.trim());
                    prompt.push_str("\n</think>\n\n");
                    if !text_s.trim().is_empty() {
                        prompt.push_str(text_s.trim());
                        if !tc_parts.is_empty() {
                            prompt.push_str("\n\n");
                        }
                    }
                    for (i, tc) in tc_parts.iter().enumerate() {
                        if i > 0 {
                            prompt.push('\n');
                        }
                        prompt.push_str(tc);
                    }
                } else {
                    let t = extract_text_content(content);
                    prompt.push_str("<think>\n\n</think>\n\n");
                    prompt.push_str(t.trim());
                }
                prompt.push_str("<|im_end|>\n");
            }
            _ => {}
        }
    }

    let history_prefix_text = prompt.clone();
    prompt.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        prompt.push_str("<think>\n");
    } else {
        prompt.push_str("<think>\n\n</think>\n\n");
    }

    Ok(FormattedPrompt {
        system_prefix_text,
        history_prefix_text,
        full_prompt_text: prompt,
        enable_thinking,
        max_tokens,
        stream,
        model,
        stop_sequences,
    })
}

/// Format an OpenAI `/v1/chat/completions` JSON request into Qwen3.8 ChatML.
pub fn format_openai_request(req: &Value, default_max_tokens: usize) -> Result<FormattedPrompt, String> {
    let obj = req
        .as_object()
        .ok_or_else(|| "OpenAI request body must be a JSON object".to_string())?;
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("qwen3.8-flash-next")
        .to_string();
    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let max_tokens = obj
        .get("max_completion_tokens")
        .or_else(|| obj.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(default_max_tokens)
        .clamp(1, 2048);
    let enable_thinking = obj
        .get("enable_thinking")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let stop_sequences: Vec<String> = match obj.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    };

    let messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "OpenAI request missing 'messages' array".to_string())?;
    let tools = obj
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut sys_parts = Vec::new();
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            let t = msg.get("content").map(extract_text_content).unwrap_or_default();
            if !t.is_empty() {
                sys_parts.push(t);
            }
        }
    }
    let system_prefix_text = build_system_header(&sys_parts.join("\n"), &tools);
    let mut prompt = system_prefix_text.clone();

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = msg.get("content").map(extract_text_content).unwrap_or_default();
        match role {
            "system" | "developer" => {}
            "user" => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(&content);
                prompt.push_str("<|im_end|>\n");
            }
            "tool" => {
                prompt.push_str("<|im_start|>user\n<tool_response>\n");
                prompt.push_str(content.trim());
                prompt.push_str("\n</tool_response><|im_end|>\n");
            }
            "assistant" => {
                prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
                if !content.trim().is_empty() {
                    prompt.push_str(content.trim());
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if let Some(func) = tc.get("function").and_then(Value::as_object) {
                            if let Some(name) = func.get("name").and_then(Value::as_str) {
                                let args_val = match func.get("arguments") {
                                    Some(Value::String(s)) => {
                                        serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}))
                                    }
                                    Some(v) => v.clone(),
                                    None => json!({}),
                                };
                                prompt.push('\n');
                                prompt.push_str(&format_qwen_tool_call_xml(name, &args_val));
                            }
                        }
                    }
                }
                prompt.push_str("<|im_end|>\n");
            }
            _ => {}
        }
    }

    let history_prefix_text = prompt.clone();
    prompt.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        prompt.push_str("<think>\n");
    } else {
        prompt.push_str("<think>\n\n</think>\n\n");
    }

    Ok(FormattedPrompt {
        system_prefix_text,
        history_prefix_text,
        full_prompt_text: prompt,
        enable_thinking,
        max_tokens,
        stream,
        model,
        stop_sequences,
    })
}

fn parse_param_value(raw: &str) -> Value {
    let t = raw.trim();
    if t == "true" {
        return Value::Bool(true);
    }
    if t == "false" {
        return Value::Bool(false);
    }
    if t == "null" {
        return Value::Null;
    }
    if (t.starts_with('{') && t.ends_with('}')) || (t.starts_with('[') && t.ends_with(']')) {
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            return v;
        }
    }
    if !t.is_empty() && !t.starts_with('0') || t == "0" {
        if let Ok(i) = t.parse::<i64>() {
            return Value::Number(i.into());
        }
    }
    Value::String(t.to_string())
}

fn parse_single_tool_call_body(body: &str, call_idx: usize) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    // 1. Try native Qwen3.8 XML format: `<function=NAME> <parameter=K>V</parameter> </function>`
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let gt = after_eq.find('>')?;
        let name = after_eq[..gt].trim().to_string();
        let inner = &after_eq[gt + 1..];
        let fn_body = match inner.find("</function>") {
            Some(end) => &inner[..end],
            None => inner,
        };
        let mut params = Map::new();
        let mut rest = fn_body;
        while let Some(p_start) = rest.find("<parameter=") {
            let after_p = &rest[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let p_name = after_p[..p_gt].trim().to_string();
            let val_rest = &after_p[p_gt + 1..];
            let (raw_val, next_rest) = match val_rest.find("</parameter>") {
                Some(p_end) => (&val_rest[..p_end], &val_rest[p_end + "</parameter>".len()..]),
                None => (val_rest, ""),
            };
            let trimmed_val = raw_val
                .strip_prefix('\n')
                .unwrap_or(raw_val)
                .strip_suffix('\n')
                .unwrap_or(raw_val.strip_prefix('\n').unwrap_or(raw_val));
            params.insert(p_name, parse_param_value(trimmed_val));
            rest = next_rest;
        }
        return Some(ParsedToolCall {
            id: format!("toolu_crucible_{call_idx:04}"),
            name,
            input: Value::Object(params),
        });
    }

    // 2. Fallback: JSON format `{"name": "...", "arguments": {...}}`
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        let name = v.get("name")?.as_str()?.to_string();
        let input = match v.get("arguments").or_else(|| v.get("input")) {
            Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
            Some(other) => other.clone(),
            None => json!({}),
        };
        return Some(ParsedToolCall {
            id: format!("toolu_crucible_{call_idx:04}"),
            name,
            input,
        });
    }
    None
}

/// Parse raw Qwen3.8 assistant output into optional `thinking`, plain `text`, and `tool_calls`.
pub fn parse_assistant_output(raw: &str, started_in_thinking: bool) -> ParsedAssistantOutput {
    let mut s = raw
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "");

    let mut thinking: Option<String> = None;
    if started_in_thinking {
        if let Some(end_idx) = s.find("</think>") {
            let th = s[..end_idx].trim().to_string();
            if !th.is_empty() {
                thinking = Some(th);
            }
            s = s[end_idx + "</think>".len()..].to_string();
        }
    } else if let Some(start_idx) = s.find("<think>") {
        let after = &s[start_idx + "<think>".len()..];
        if let Some(end_idx) = after.find("</think>") {
            let th = after[..end_idx].trim().to_string();
            if !th.is_empty() {
                thinking = Some(th);
            }
            let mut combined = String::new();
            combined.push_str(&s[..start_idx]);
            combined.push_str(&after[end_idx + "</think>".len()..]);
            s = combined;
        }
    }

    let mut tool_calls = Vec::new();
    let mut plain = String::new();
    let mut rest = s.as_str();
    let mut idx = 1usize;
    while let Some(tc_start) = rest.find("<tool_call>") {
        plain.push_str(&rest[..tc_start]);
        let after = &rest[tc_start + "<tool_call>".len()..];
        let (body, next_rest) = match after.find("</tool_call>") {
            Some(tc_end) => (&after[..tc_end], &after[tc_end + "</tool_call>".len()..]),
            None => (after, ""),
        };
        if let Some(tc) = parse_single_tool_call_body(body, idx) {
            tool_calls.push(tc);
            idx += 1;
        }
        rest = next_rest;
    }
    plain.push_str(rest);

    ParsedAssistantOutput {
        thinking,
        text: plain.trim().to_string(),
        tool_calls,
    }
}

/// Build an Anthropic `/v1/messages` non-streaming JSON body.
pub fn build_anthropic_json_response(
    msg_id: &str,
    model: &str,
    parsed: &ParsedAssistantOutput,
    input_tokens: usize,
    output_tokens: usize,
    hit_max_tokens: bool,
) -> Value {
    let mut content = Vec::new();
    if let Some(ref th) = parsed.thinking {
        content.push(json!({ "type": "thinking", "thinking": th }));
    }
    if !parsed.text.is_empty() || (parsed.tool_calls.is_empty() && parsed.thinking.is_none()) {
        content.push(json!({ "type": "text", "text": parsed.text }));
    }
    for tc in &parsed.tool_calls {
        content.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": tc.input,
        }));
    }
    let stop_reason = if !parsed.tool_calls.is_empty() {
        "tool_use"
    } else if hit_max_tokens {
        "max_tokens"
    } else {
        "end_turn"
    };
    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
    })
}

/// Render Anthropic `/v1/messages` SSE event stream from a parsed assistant response.
pub fn build_anthropic_sse_events(
    msg_id: &str,
    model: &str,
    parsed: &ParsedAssistantOutput,
    input_tokens: usize,
    output_tokens: usize,
    hit_max_tokens: bool,
) -> String {
    let mut out = String::new();
    let emit = |buf: &mut String, ev: &str, val: Value| {
        buf.push_str("event: ");
        buf.push_str(ev);
        buf.push_str("\ndata: ");
        buf.push_str(&val.to_string());
        buf.push_str("\n\n");
    };

    emit(
        &mut out,
        "message_start",
        json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": 0
                }
            }
        }),
    );

    let mut block_idx = 0usize;
    if let Some(ref th) = parsed.thinking {
        emit(
            &mut out,
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": block_idx,
                "content_block": { "type": "thinking", "thinking": "" }
            }),
        );
        emit(
            &mut out,
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": block_idx,
                "delta": { "type": "thinking_delta", "thinking": th }
            }),
        );
        emit(
            &mut out,
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": block_idx }),
        );
        block_idx += 1;
    }

    if !parsed.text.is_empty() || (parsed.tool_calls.is_empty() && parsed.thinking.is_none()) {
        emit(
            &mut out,
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": block_idx,
                "content_block": { "type": "text", "text": "" }
            }),
        );
        if !parsed.text.is_empty() {
            emit(
                &mut out,
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": { "type": "text_delta", "text": parsed.text }
                }),
            );
        }
        emit(
            &mut out,
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": block_idx }),
        );
        block_idx += 1;
    }

    for tc in &parsed.tool_calls {
        emit(
            &mut out,
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": block_idx,
                "content_block": {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": {}
                }
            }),
        );
        emit(
            &mut out,
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": block_idx,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": tc.input.to_string()
                }
            }),
        );
        emit(
            &mut out,
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": block_idx }),
        );
        block_idx += 1;
    }

    let stop_reason = if !parsed.tool_calls.is_empty() {
        "tool_use"
    } else if hit_max_tokens {
        "max_tokens"
    } else {
        "end_turn"
    };
    emit(
        &mut out,
        "message_delta",
        json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": Value::Null
            },
            "usage": { "output_tokens": output_tokens }
        }),
    );
    emit(&mut out, "message_stop", json!({ "type": "message_stop" }));
    out
}

/// Build an OpenAI `/v1/chat/completions` non-streaming JSON body.
pub fn build_openai_json_response(
    chat_id: &str,
    created: u64,
    model: &str,
    parsed: &ParsedAssistantOutput,
    input_tokens: usize,
    output_tokens: usize,
    hit_max_tokens: bool,
) -> Value {
    let mut msg = Map::new();
    msg.insert("role".into(), Value::String("assistant".into()));
    if parsed.tool_calls.is_empty() {
        msg.insert("content".into(), Value::String(parsed.text.clone()));
    } else {
        msg.insert(
            "content".into(),
            if parsed.text.is_empty() {
                Value::Null
            } else {
                Value::String(parsed.text.clone())
            },
        );
        let tcs: Vec<Value> = parsed
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.input.to_string(),
                    }
                })
            })
            .collect();
        msg.insert("tool_calls".into(), Value::Array(tcs));
    }
    if let Some(ref th) = parsed.thinking {
        msg.insert("reasoning_content".into(), Value::String(th.clone()));
    }
    let finish_reason = if !parsed.tool_calls.is_empty() {
        "tool_calls"
    } else if hit_max_tokens {
        "length"
    } else {
        "stop"
    };
    json!({
        "id": chat_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen38_xml_and_json_tool_calls_and_thinking() {
        let xml = "<think>\nNeed to read file.\n</think>\n\n<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/crucible-v18-canary.txt\n</parameter>\n</function>\n</tool_call><|im_end|>";
        let p = parse_assistant_output(xml, false);
        assert_eq!(p.thinking.as_deref(), Some("Need to read file."));
        assert_eq!(p.text, "");
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].name, "Read");
        assert_eq!(p.tool_calls[0].input["file_path"], "/tmp/crucible-v18-canary.txt");

        let json_tc = "<tool_call>{\"name\":\"Read\",\"arguments\":{\"file_path\":\"/tmp/x.txt\"}}</tool_call>";
        let p2 = parse_assistant_output(json_tc, false);
        assert_eq!(p2.tool_calls.len(), 1);
        assert_eq!(p2.tool_calls[0].name, "Read");
        assert_eq!(p2.tool_calls[0].input["file_path"], "/tmp/x.txt");
    }

    #[test]
    fn multi_turn_anthropic_formatting_preserves_exact_prefix_for_cow_cache() {
        let req1 = json!({
            "model": "qwen3.8-flash-next",
            "system": "Be concise.",
            "tools": [{
                "name": "Read",
                "description": "Read a file from disk. Long extra docs here.",
                "input_schema": {
                    "type": "object",
                    "properties": { "file_path": { "type": "string" } },
                    "required": ["file_path"]
                }
            }],
            "messages": [{ "role": "user", "content": "Read /tmp/canary.txt" }]
        });
        let f1 = format_anthropic_request(&req1, 256).unwrap();

        let req2 = json!({
            "model": "qwen3.8-flash-next",
            "system": "Be concise.",
            "tools": [{
                "name": "Read",
                "description": "Read a file from disk. Long extra docs here.",
                "input_schema": {
                    "type": "object",
                    "properties": { "file_path": { "type": "string" } },
                    "required": ["file_path"]
                }
            }],
            "messages": [
                { "role": "user", "content": "Read /tmp/canary.txt" },
                { "role": "assistant", "content": [{ "type": "tool_use", "id": "toolu_1", "name": "Read", "input": { "file_path": "/tmp/canary.txt" } }] },
                { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "toolu_1", "content": "SECRET-123" }] }
            ]
        });
        let f2 = format_anthropic_request(&req2, 256).unwrap();
        assert!(f2.full_prompt_text.starts_with(&f1.history_prefix_text));
        assert!(f2.full_prompt_text.starts_with(&f1.full_prompt_text));
    }

    #[test]
    fn openai_request_formatting_handles_system_messages_stop_and_stream() {
        let req = json!({
            "model": "qwen3.8-flash-next",
            "stream": true,
            "max_tokens": 128,
            "stop": ["END", "STOP"],
            "messages": [
                {"role": "system", "content": "Answer in MPa."},
                {"role": "user", "content": "Yield of 6061-T6?"}
            ]
        });
        let fp = format_openai_request(&req, 512).unwrap();
        assert_eq!(fp.model, "qwen3.8-flash-next");
        assert!(fp.stream);
        assert_eq!(fp.max_tokens, 128);
        assert_eq!(fp.stop_sequences, vec!["END", "STOP"]);
        assert!(fp.full_prompt_text.contains("Answer in MPa."));
        assert!(fp.full_prompt_text.contains("Yield of 6061-T6?"));
    }

    #[test]
    fn openai_request_rejects_missing_messages() {
        let bad = json!({"model": "qwen3.8-flash-next"});
        assert!(format_openai_request(&bad, 256).is_err());
    }

    #[test]
    fn parse_assistant_output_handles_plain_text_and_thinking_toggle() {
        let raw = "<think>Compute 6061 yield</think>\n276 MPa<|im_end|>";
        let p_no_think = parse_assistant_output(raw, false);
        assert_eq!(p_no_think.text, "276 MPa");
        assert_eq!(p_no_think.thinking.as_deref(), Some("Compute 6061 yield"));
        assert!(p_no_think.tool_calls.is_empty());

        let p_plain = parse_assistant_output("Paris<|endoftext|>", false);
        assert_eq!(p_plain.text, "Paris");
        assert!(p_plain.thinking.is_none());
    }

    #[test]
    fn anthropic_json_response_emits_tool_use_and_stop_reason() {
        let parsed = parse_assistant_output(
            "<tool_call>{\"name\":\"Read\",\"arguments\":{\"file_path\":\"/tmp/a.txt\"}}</tool_call>",
            false,
        );
        let resp = build_anthropic_json_response("msg_1", "qwen3.8-flash-next", &parsed, 100, 20, false);
        assert_eq!(resp["id"], "msg_1");
        assert_eq!(resp["stop_reason"], "tool_use");
        assert_eq!(resp["content"][0]["type"], "tool_use");
        assert_eq!(resp["content"][0]["name"], "Read");
        assert_eq!(resp["usage"]["input_tokens"], 100);
        assert_eq!(resp["usage"]["output_tokens"], 20);
    }

    #[test]
    fn anthropic_sse_events_emit_ordered_lifecycle_frames() {
        let parsed = parse_assistant_output("276 MPa", false);
        let sse = build_anthropic_sse_events("msg_sse", "qwen3.8-flash-next", &parsed, 40, 5, false);
        assert!(sse.contains("event: message_start\n"));
        assert!(sse.contains("event: content_block_start\n"));
        assert!(sse.contains("event: content_block_delta\n"));
        assert!(sse.contains("276 MPa"));
        assert!(sse.contains("event: content_block_stop\n"));
        assert!(sse.contains("event: message_delta\n"));
        assert!(sse.contains("\"stop_reason\":\"end_turn\""));
        assert!(sse.ends_with("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"));
    }

    #[test]
    fn openai_json_response_emits_tool_calls_and_finish_reason() {
        let parsed = parse_assistant_output(
            "<tool_call>{\"name\":\"Read\",\"arguments\":{\"file_path\":\"/tmp/b.txt\"}}</tool_call>",
            false,
        );
        let resp = build_openai_json_response("chatcmpl_1", 1700000000, "qwen3.8-flash-next", &parsed, 50, 12, false);
        assert_eq!(resp["object"], "chat.completion");
        assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "Read");
        assert_eq!(resp["usage"]["total_tokens"], 62);

        let plain = parse_assistant_output("Done", false);
        let resp_len = build_openai_json_response("chatcmpl_2", 1700000001, "qwen3.8-flash-next", &plain, 10, 64, true);
        assert_eq!(resp_len["choices"][0]["finish_reason"], "length");
    }
}
