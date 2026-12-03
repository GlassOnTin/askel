//! Resident Multi-Step Interactive Tool Stream Filter & Executor (`V37`).
//!
//! Keeps `workspace_mux.rs` and `cpu_mux.rs` modular by centralizing:
//! - [`ToolCallStreamFilter`]: streams prose tokens live while holding back only partial
//!   `<tool_call` prefixes and suppressing `<tool_call>...</tool_call>` XML completely.
//! - [`execute_resident_tool_call`]: executes the minimal native workspace capability floor
//!   (`read_file`, `list_files`, `grep_files`, `edit_file`, `run_cargo_test`) plus the shared
//!   `W^X` `WASIp2` tool store primitives (`list_wasm_tools`, `invoke_wasm_tool`, `forge_wasm_tool`)
//!   with defense-in-depth taint and `O_NOFOLLOW` enforcement.

use std::path::Path;

use serde_json::{json, Value};

use crate::agent_loop::{
    grep_workspace_files, list_workspace_files, read_workspace_file_ranged,
    run_workspace_cargo_test_with_opts,
};
use crate::protocol::ParsedToolCall;
use crate::sandbox_exec::{
    is_immutable_rel_path, read_workspace_file_nofollow, write_workspace_file_nofollow,
};
use crate::wasm_orchestrator::WasmTurnOrchestrator;
use crate::wasm_tool_store::WasmToolStore;
use crate::workspace_mux::WorkspaceTaint;

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";

/// Streaming filter that passes normal prose (including Rust generics like `Vec<u8>`) through
/// immediately while holding back only partial `<tool_call` prefixes and suppressing every
/// `<tool_call>...</tool_call>` block so zero raw XML leaks to user output.
#[derive(Debug, Default)]
pub struct ToolCallStreamFilter {
    in_tool_call: bool,
    suppress_post_close_ws: bool,
    buf: String,
}

impl ToolCallStreamFilter {
    pub fn new() -> Self {
        Self::default()
    }

    fn trailing_open_prefix_len(s: &str) -> usize {
        let max_k = (OPEN_TAG.len() - 1).min(s.len());
        let bytes = s.as_bytes();
        let tag_bytes = OPEN_TAG.as_bytes();
        for k in (1..=max_k).rev() {
            if &bytes[bytes.len() - k..] == &tag_bytes[..k] {
                return k;
            }
        }
        0
    }

    pub fn push<F: FnMut(&str)>(&mut self, piece: &str, emit: &mut F) {
        if piece.is_empty() {
            return;
        }
        self.buf.push_str(piece);
        loop {
            if !self.in_tool_call {
                if self.suppress_post_close_ws {
                    let trimmed_len = self.buf.len() - self.buf.trim_start_matches(['\n', '\r', ' ', '\t']).len();
                    if trimmed_len > 0 {
                        self.buf.drain(..trimmed_len);
                    }
                    if self.buf.is_empty() {
                        break;
                    }
                    self.suppress_post_close_ws = false;
                }
                if let Some(idx) = self.buf.find(OPEN_TAG) {
                    if idx > 0 {
                        emit(&self.buf[..idx]);
                    }
                    self.buf.drain(..idx + OPEN_TAG.len());
                    self.in_tool_call = true;
                    continue;
                }
                let hold = Self::trailing_open_prefix_len(&self.buf);
                let flush_len = self.buf.len() - hold;
                if flush_len > 0 {
                    emit(&self.buf[..flush_len]);
                    self.buf.drain(..flush_len);
                }
                break;
            } else if let Some(idx) = self.buf.find(CLOSE_TAG) {
                self.buf.drain(..idx + CLOSE_TAG.len());
                self.in_tool_call = false;
                self.suppress_post_close_ws = true;
                continue;
            } else {
                // Keep only enough tail bytes to catch a split `</tool_call>` closing tag.
                let keep = CLOSE_TAG.len() - 1;
                if self.buf.len() > keep {
                    let mut cut = self.buf.len() - keep;
                    while cut < self.buf.len() && !self.buf.is_char_boundary(cut) {
                        cut += 1;
                    }
                    if cut > 0 && cut <= self.buf.len() {
                        self.buf.drain(..cut);
                    }
                }
                break;
            }
        }
    }

    pub fn finish<F: FnMut(&str)>(&mut self, emit: &mut F) {
        if !self.in_tool_call && !self.buf.is_empty() {
            // Do not flush a dangling partial `<tool_call` prefix right at stream end.
            if !OPEN_TAG.starts_with(self.buf.as_str()) || self.buf == "<" {
                emit(&self.buf);
            }
        }
        self.buf.clear();
        self.in_tool_call = false;
        self.suppress_post_close_ws = false;
    }
}

/// Metrics returned by a resident multi-step interactive `ask_streaming_with_tools` turn.
#[derive(Debug, Clone)]
pub struct ToolAskMetrics {
    pub workspace: String,
    pub answer: String,
    pub out_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub tool_steps: usize,
    pub tool_calls_executed: Vec<String>,
    pub edited_files: Vec<String>,
    pub wasm_tool_exec_us: Vec<(String, f64)>,
    pub orchestrator_latencies_us: Vec<f64>,
    pub policy_denied: Option<String>,
}

/// Outcome of executing a single validated native or `WASIp2` tool call.
#[derive(Debug, Clone)]
pub struct SingleToolOutcome {
    pub tool_name: String,
    pub output: String,
    pub edited_file: Option<String>,
    pub wasm_exec_us: Option<(String, f64)>,
    pub forged_tool: Option<String>,
}

/// Build the interactive resident system prompt from `agent-orchestrator.wasm` (`init_interactive`),
/// including any registered shared `WASIp2` tools from `tool_store`.
pub fn build_interactive_system_prompt(
    orchestrator: Option<&WasmTurnOrchestrator>,
    tool_store: Option<&WasmToolStore>,
) -> String {
    let tools = tool_store
        .map(WasmToolStore::list_name_descriptions)
        .unwrap_or_default();
    let refs: Vec<(&str, &str)> = tools
        .iter()
        .map(|(n, d)| (n.as_str(), d.as_str()))
        .collect();
    if let Some(orch) = orchestrator {
        if let Ok((prompt, _)) = orch.init_interactive(&refs) {
            return prompt;
        }
    }
    if let Ok(orch) = WasmTurnOrchestrator::load_default() {
        if let Ok((prompt, _)) = orch.init_interactive(&refs) {
            return prompt;
        }
    }
    crate::cli_ux::INTERACTIVE_CHAT_SYSTEM_PROMPT.to_string()
}

/// Format a concise 1-line trace describing a batch of executed tool calls.
pub fn format_tool_trace(calls: &[ParsedToolCall]) -> String {
    let mut parts = Vec::with_capacity(calls.len());
    for c in calls {
        let arg = match c.name.as_str() {
            "read_file" | "edit_file" => c
                .input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            "grep_files" => c
                .input
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            "invoke_wasm_tool" => {
                let tn = c.input.get("name").and_then(Value::as_str).unwrap_or("");
                match c.input.get("path").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                    Some(p) => format!("{tn}, path={p}"),
                    None => tn.to_string(),
                }
            }
            "forge_wasm_tool" => c
                .input
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        };
        if arg.is_empty() {
            parts.push(format!("{}()", c.name));
        } else {
            parts.push(format!("{}({arg})", c.name));
        }
    }
    parts.join(", ")
}

fn parse_opt_usize(v: Option<&Value>) -> Option<usize> {
    let val = v?;
    val.as_u64()
        .map(|n| n as usize)
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<usize>().ok()))
}

fn is_readonly_or_pure_wasm(name: &str) -> bool {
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

/// Execute one orchestrator-approved tool call against `workspace_root` and the shared
/// `WasmToolStore`, with defense-in-depth taint, immutability, and `O_NOFOLLOW` checks.
pub fn execute_resident_tool_call(
    call: &ParsedToolCall,
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    taint: WorkspaceTaint,
    tool_store: Option<&WasmToolStore>,
) -> SingleToolOutcome {
    if taint == WorkspaceTaint::UntrustedExternal && !is_readonly_or_pure_wasm(&call.name) {
        return SingleToolOutcome {
            tool_name: call.name.clone(),
            output: format!(
                "ERROR: TaintEscalationDenied: UntrustedExternal workspace cannot execute '{}'",
                call.name
            ),
            edited_file: None,
            wasm_exec_us: None,
            forged_tool: None,
        };
    }

    match call.name.as_str() {
        "read_file" => {
            let path = call
                .input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let start = parse_opt_usize(call.input.get("start_line"));
            let end = parse_opt_usize(call.input.get("end_line"));
            let output = match read_workspace_file_ranged(workspace_root, path, start, end) {
                Ok(s) => s,
                Err(e) => format!("ERROR: {e}"),
            };
            SingleToolOutcome {
                tool_name: call.name.clone(),
                output,
                edited_file: None,
                wasm_exec_us: None,
                forged_tool: None,
            }
        }
        "list_files" => {
            let output = match list_workspace_files(workspace_root) {
                Ok(files) if files.is_empty() => "(workspace has 0 visible files)".to_string(),
                Ok(files) => {
                    if files.len() > 200 {
                        let mut s = files[..200].join("\n");
                        s.push_str(&format!("\n... ({} total files)", files.len()));
                        s
                    } else {
                        files.join("\n")
                    }
                }
                Err(e) => format!("ERROR: {e}"),
            };
            SingleToolOutcome {
                tool_name: call.name.clone(),
                output,
                edited_file: None,
                wasm_exec_us: None,
                forged_tool: None,
            }
        }
        "grep_files" => {
            let pat = call
                .input
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or("");
            let output = match grep_workspace_files(workspace_root, pat) {
                Ok(s) => s,
                Err(e) => format!("ERROR: {e}"),
            };
            SingleToolOutcome {
                tool_name: call.name.clone(),
                output,
                edited_file: None,
                wasm_exec_us: None,
                forged_tool: None,
            }
        }
        "edit_file" => {
            let path = call
                .input
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let old_text = call
                .input
                .get("old_text")
                .and_then(Value::as_str)
                .unwrap_or("");
            let new_text = call
                .input
                .get("new_text")
                .and_then(Value::as_str)
                .unwrap_or("");
            if is_immutable_rel_path(path, immutable_rel_paths) {
                return SingleToolOutcome {
                    tool_name: call.name.clone(),
                    output: format!("ERROR: ImmutablePathDenied: '{path}' cannot be modified"),
                    edited_file: None,
                    wasm_exec_us: None,
                    forged_tool: None,
                };
            }
            let (output, edited) = match read_workspace_file_nofollow(workspace_root, path) {
                Err(e) => (format!("ERROR: {e}"), None),
                Ok(content) => {
                    if old_text.is_empty() {
                        ("ERROR: edit_file requires non-empty old_text".to_string(), None)
                    } else {
                        let count = content.matches(old_text).count();
                        if count == 0 {
                            (
                                format!(
                                    "ERROR: old_text not found in '{path}'; re-read the exact lines with read_file"
                                ),
                                None,
                            )
                        } else if count > 1 {
                            (
                                format!(
                                    "ERROR: old_text matched {count} times in '{path}'; provide more surrounding context"
                                ),
                                None,
                            )
                        } else {
                            let updated = content.replacen(old_text, new_text, 1);
                            match write_workspace_file_nofollow(
                                workspace_root,
                                path,
                                updated.as_bytes(),
                                immutable_rel_paths,
                            ) {
                                Ok(()) => (
                                    format!(
                                        "OK: updated '{path}' ({} -> {} bytes)",
                                        content.len(),
                                        updated.len()
                                    ),
                                    Some(path.to_string()),
                                ),
                                Err(e) => (format!("ERROR: {e}"), None),
                            }
                        }
                    }
                }
            };
            SingleToolOutcome {
                tool_name: call.name.clone(),
                output,
                edited_file: edited,
                wasm_exec_us: None,
                forged_tool: None,
            }
        }
        "run_cargo_test" => {
            let output = match run_workspace_cargo_test_with_opts(
                workspace_root,
                immutable_rel_paths,
                &[],
                60,
            ) {
                Ok(res) => res.summary,
                Err(e) => format!("ERROR: {e}"),
            };
            SingleToolOutcome {
                tool_name: call.name.clone(),
                output,
                edited_file: None,
                wasm_exec_us: None,
                forged_tool: None,
            }
        }
        "list_wasm_tools" => {
            let output = match tool_store {
                None => "Shared WASIp2 tool store is not initialized.".to_string(),
                Some(store) => match store.list_tools() {
                    Ok(tools) if tools.is_empty() => {
                        "No shared WASIp2 tools registered yet. Use forge_wasm_tool to create one."
                            .to_string()
                    }
                    Ok(tools) => tools
                        .into_iter()
                        .map(|t| {
                            let short = &t.sha256[..t.sha256.len().min(12)];
                            format!(
                                "- {} ({short}, {} B): {}",
                                t.name, t.byte_len, t.description
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                    Err(e) => format!("ERROR: {e}"),
                },
            };
            SingleToolOutcome {
                tool_name: call.name.clone(),
                output,
                edited_file: None,
                wasm_exec_us: None,
                forged_tool: None,
            }
        }
        "invoke_wasm_tool" => {
            let Some(store) = tool_store else {
                return SingleToolOutcome {
                    tool_name: call.name.clone(),
                    output: "ERROR: shared WASIp2 tool store is not initialized".into(),
                    edited_file: None,
                    wasm_exec_us: None,
                    forged_tool: None,
                };
            };
            let tool_name = call
                .input
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let raw_input = call
                .input
                .get("input")
                .and_then(Value::as_str)
                .unwrap_or("");
            let opt_path = call
                .input
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());

            let stdin_bytes = if let Some(rel) = opt_path {
                match read_workspace_file_nofollow(workspace_root, rel) {
                    Ok(content) => json!({
                        "input": raw_input,
                        "path": rel,
                        "content": content,
                    })
                    .to_string()
                    .into_bytes(),
                    Err(e) => {
                        return SingleToolOutcome {
                            tool_name: call.name.clone(),
                            output: format!("ERROR: failed reading path '{rel}': {e}"),
                            edited_file: None,
                            wasm_exec_us: None,
                            forged_tool: None,
                        };
                    }
                }
            } else {
                raw_input.as_bytes().to_vec()
            };

            match store.invoke_tool(tool_name, &stdin_bytes) {
                Ok(res) if res.ok => SingleToolOutcome {
                    tool_name: call.name.clone(),
                    output: format!(
                        "{}\n[wasm:{tool_name} sha256={} exec={:.1}us]",
                        res.stdout.trim_end(),
                        &res.sha256[..res.sha256.len().min(12)],
                        res.exec_us
                    ),
                    edited_file: None,
                    wasm_exec_us: Some((tool_name.to_string(), res.exec_us)),
                    forged_tool: None,
                },
                Ok(res) => SingleToolOutcome {
                    tool_name: call.name.clone(),
                    output: format!(
                        "ERROR: WASIp2 tool '{tool_name}' trapped/failed: trap={:?} stderr={}",
                        res.trap,
                        res.stderr.trim()
                    ),
                    edited_file: None,
                    wasm_exec_us: Some((tool_name.to_string(), res.exec_us)),
                    forged_tool: None,
                },
                Err(e) => SingleToolOutcome {
                    tool_name: call.name.clone(),
                    output: format!("ERROR: {e}"),
                    edited_file: None,
                    wasm_exec_us: None,
                    forged_tool: None,
                },
            }
        }
        "forge_wasm_tool" => {
            let Some(store) = tool_store else {
                return SingleToolOutcome {
                    tool_name: call.name.clone(),
                    output: "ERROR: shared WASIp2 tool store is not initialized".into(),
                    edited_file: None,
                    wasm_exec_us: None,
                    forged_tool: None,
                };
            };
            let name = call
                .input
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let description = call
                .input
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let rust_source = call
                .input
                .get("rust_source")
                .and_then(Value::as_str)
                .unwrap_or("");
            let test_input = call
                .input
                .get("test_input")
                .and_then(Value::as_str)
                .unwrap_or("");
            let expected = call
                .input
                .get("expected_output_substr")
                .and_then(Value::as_str)
                .unwrap_or("");

            match store.forge_tool(name, description, rust_source, test_input, expected) {
                Ok(f) => SingleToolOutcome {
                    tool_name: call.name.clone(),
                    output: format!(
                        "OK: forged and signed shared WASIp2 tool '{}' (sha256={}, {} B, 0 net/FS imports, compile={:.1}ms, selftest={:.1}us, selftest_stdout={:?}). It is now available via invoke_wasm_tool across all workspaces.",
                        f.entry.name,
                        &f.entry.sha256[..f.entry.sha256.len().min(12)],
                        f.entry.byte_len,
                        f.compile_ms,
                        f.selftest_us,
                        f.selftest_stdout.trim()
                    ),
                    edited_file: None,
                    wasm_exec_us: Some((f.entry.name.clone(), f.selftest_us)),
                    forged_tool: Some(f.entry.name),
                },
                Err(e) => SingleToolOutcome {
                    tool_name: call.name.clone(),
                    output: format!("ERROR: {e}"),
                    edited_file: None,
                    wasm_exec_us: None,
                    forged_tool: None,
                },
            }
        }
        "run_wasm_check" => {
            let csv = call.input.get("csv").and_then(Value::as_str).unwrap_or("");
            if let Some(store) = tool_store {
                match store.invoke_tool("statement-parse", csv.as_bytes()) {
                    Ok(res) if res.ok => {
                        return SingleToolOutcome {
                            tool_name: call.name.clone(),
                            output: res.stdout,
                            edited_file: None,
                            wasm_exec_us: Some(("statement-parse".into(), res.exec_us)),
                            forged_tool: None,
                        };
                    }
                    Ok(res) => {
                        return SingleToolOutcome {
                            tool_name: call.name.clone(),
                            output: format!("ERROR: statement-parse failed: {}", res.stderr.trim()),
                            edited_file: None,
                            wasm_exec_us: None,
                            forged_tool: None,
                        };
                    }
                    Err(e) => {
                        return SingleToolOutcome {
                            tool_name: call.name.clone(),
                            output: format!("ERROR: {e}"),
                            edited_file: None,
                            wasm_exec_us: None,
                            forged_tool: None,
                        };
                    }
                }
            }
            SingleToolOutcome {
                tool_name: call.name.clone(),
                output: "ERROR: statement-parse WASIp2 tool not available".into(),
                edited_file: None,
                wasm_exec_us: None,
                forged_tool: None,
            }
        }
        other => SingleToolOutcome {
            tool_name: other.to_string(),
            output: format!("ERROR: unknown tool '{other}'"),
            edited_file: None,
            wasm_exec_us: None,
            forged_tool: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_filter_chunks(chunks: &[&str]) -> String {
        let mut f = ToolCallStreamFilter::new();
        let mut out = String::new();
        for c in chunks {
            f.push(c, &mut |s| out.push_str(s));
        }
        f.finish(&mut |s| out.push_str(s));
        out
    }

    #[test]
    fn stream_filter_passes_rust_generics_and_suppresses_tool_calls() {
        // Rust generics with `<` flush cleanly across arbitrary token boundaries
        let generics = run_filter_chunks(&["Use ", "Vec<", "u8>", " and Option<", "String>."]);
        assert_eq!(generics, "Use Vec<u8> and Option<String>.");

        // Partial `<to` non-matching tag flushes immediately once diverged
        let non_match = run_filter_chunks(&["Check ", "<to", "ken>", " ok"]);
        assert_eq!(non_match, "Check <token> ok");

        // Split `<tool_call>...</tool_call>` leaks 0 bytes
        let hidden = run_filter_chunks(&[
            "<to",
            "ol_call>\n<function=read_file>\n<parameter=path>\nVISION.md\n</parameter>\n</function>\n</tool_",
            "call>\n",
        ]);
        assert_eq!(hidden, "");

        // Prose before and after tool calls is preserved, 0 XML leaks
        let mixed = run_filter_chunks(&[
            "Checking files.",
            "<tool_",
            "call><function=list_files></function></tool_call>\n",
            "<tool_call><function=read_file><parameter=path>a.rs</parameter></function></tool_call>\n",
            "Done!",
        ]);
        assert_eq!(mixed, "Checking files.Done!");
        assert!(!mixed.contains("<tool_call>"));
        assert!(!mixed.contains("<function="));

        // Unclosed `<tool_call>` at token cutoff leaks 0 bytes
        let unclosed = run_filter_chunks(&["Start ", "<tool_call><function=read_file>partial"]);
        assert_eq!(unclosed, "Start ");
    }

    #[test]
    fn stream_filter_flushes_vec_generics_before_end_of_stream() {
        let mut f = ToolCallStreamFilter::new();
        let mut emitted = Vec::new();
        f.push("Vec<", &mut |s| emitted.push(s.to_string()));
        assert_eq!(emitted.join(""), "Vec");
        f.push("u8>", &mut |s| emitted.push(s.to_string()));
        assert_eq!(emitted.join(""), "Vec<u8>");
        f.finish(&mut |s| emitted.push(s.to_string()));
        assert_eq!(emitted.join(""), "Vec<u8>");
    }
}
