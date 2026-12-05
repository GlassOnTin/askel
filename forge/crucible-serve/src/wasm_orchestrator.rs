//! Host integration for the `W^X` `WASIp2` `artifacts/agent-orchestrator.wasm` turn-state machine (`V27`).
//!
//! Routes prompt initialization (`init_session`), tool-output formatting (`format_tool_response`),
//! and turn-state/policy decisions (`decide_turn`) through `Wasip2Sandbox::run_tool("agent-orchestrator", ...)`
//! under fuel + `16 MiB` memory + epoch limits, with `0` network/filesystem imports and `rwxp = 0`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crucible_runtime::sandbox::{
    inspect_proc_self_maps, ProcessMapsAudit, WasmResourceLimits, WasmStaticInspection,
    Wasip2Sandbox,
};
use serde_json::{json, Value};

use crate::protocol::ParsedToolCall;

/// Candidate sampling strategy emitted by `artifacts/agent-orchestrator.wasm` (`init_session`).
#[derive(Debug, Clone)]
pub struct CandidateStrategy {
    pub name: String,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub nudge: String,
}

/// Session initialization payload emitted by `artifacts/agent-orchestrator.wasm` (`init_session`).
#[derive(Debug, Clone)]
pub struct SessionInit {
    pub system_prompt: String,
    pub initial_prompt: String,
    pub strategies: Vec<CandidateStrategy>,
}

/// Bounded ChatML `<tool_response>` turn emitted by `artifacts/agent-orchestrator.wasm`.
#[derive(Debug, Clone)]
pub struct FormattedToolTurn {
    pub chatml_turn: String,
    pub truncated: bool,
    pub byte_len: usize,
}

/// Structured turn-state machine decision emitted by `artifacts/agent-orchestrator.wasm`.
#[derive(Debug, Clone)]
pub enum OrchestratorDecision {
    ExecuteToolCalls {
        thinking: Option<String>,
        text: String,
        tool_calls: Vec<ParsedToolCall>,
    },
    RequestRollbackAndRetry {
        reason: String,
        thinking: Option<String>,
        text: String,
        feedback_prompt: String,
    },
    FinishSummary {
        thinking: Option<String>,
        text: String,
    },
    ContinueWithFeedback {
        thinking: Option<String>,
        text: String,
        feedback_prompt: String,
    },
    AbortBudget {
        thinking: Option<String>,
        text: String,
        reason: String,
    },
    DenyPolicy {
        reason: String,
        detail: String,
    },
}

/// Thread-safe resident `W^X` `WASIp2` turn orchestrator with static import audit and telemetry.
pub struct WasmTurnOrchestrator {
    sandbox: Wasip2Sandbox,
    pub inspection: WasmStaticInspection,
    pub aot_compile_ms: f64,
    latencies_us: Mutex<Vec<f64>>,
}

impl WasmTurnOrchestrator {
    /// Locate `artifacts/agent-orchestrator.wasm` relative to cwd or workspace root.
    pub fn default_wasm_path() -> PathBuf {
        let p = PathBuf::from("artifacts/agent-orchestrator.wasm");
        if p.exists() {
            return p;
        }
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|d| d.parent())
            .map(|root| root.join("artifacts/agent-orchestrator.wasm"))
            .unwrap_or(p)
    }

    /// Load, statically audit (`0` network imports, `0` filesystem imports), and AOT-precompile
    /// `artifacts/agent-orchestrator.wasm` (`r-xp`, `0` `rwxp`).
    pub fn load(wasm_path: &Path) -> Result<Self, String> {
        let wasm_bytes = fs::read(wasm_path)
            .map_err(|e| format!("failed to read {}: {e}", wasm_path.display()))?;
        let sandbox = Wasip2Sandbox::new()?;
        let inspection = sandbox.inspect_binary_imports_exports(&wasm_bytes)?;
        if inspection.kind != "wasip2_component" {
            return Err(format!(
                "{} must be a wasip2_component, got {}",
                wasm_path.display(),
                inspection.kind
            ));
        }
        if !inspection.network_imports.is_empty() {
            return Err(format!(
                "{} has forbidden network imports: {:?}",
                wasm_path.display(),
                inspection.network_imports
            ));
        }
        if !inspection.filesystem_imports.is_empty() {
            return Err(format!(
                "{} has forbidden filesystem imports: {:?}",
                wasm_path.display(),
                inspection.filesystem_imports
            ));
        }
        let (_, _, aot_compile_ms) =
            sandbox.load_component_file("agent-orchestrator", wasm_path)?;
        Ok(Self {
            sandbox,
            inspection,
            aot_compile_ms,
            latencies_us: Mutex::new(Vec::new()),
        })
    }

    pub fn load_default() -> Result<Self, String> {
        Self::load(&Self::default_wasm_path())
    }

    /// Retrieve the canonical agent system prompt from `artifacts/agent-orchestrator.wasm`
    /// (`init_session`), cached for the process lifetime (zero prompt duplication in native Rust).
    pub fn default_system_prompt() -> &'static str {
        static CACHE: OnceLock<String> = OnceLock::new();
        CACHE.get_or_init(|| {
            Self::load_default()
                .and_then(|o| o.init_session("", "").map(|(s, _)| s.system_prompt))
                .unwrap_or_else(|_| {
                    "<|im_start|>system\nYou are Crucible's resident Rust engineering agent.<|im_end|>\n"
                        .to_string()
                })
        })
    }

    /// Inspect `/proc/self/maps` (`rwxp == 0`).
    pub fn proc_maps_audit() -> Result<ProcessMapsAudit, String> {
        inspect_proc_self_maps()
    }

    fn invoke_json(&self, payload: &Value) -> Result<(Value, f64), String> {
        let stdin_bytes = payload.to_string().into_bytes();
        let limits = WasmResourceLimits {
            max_fuel: 50_000_000,
            ..WasmResourceLimits::default()
        };
        let res =
            self.sandbox
                .run_tool_with_limits("agent-orchestrator", &[], &stdin_bytes, limits)?;
        let total_us = res.instantiate_us + res.run_us;
        if let Ok(mut guard) = self.latencies_us.lock() {
            guard.push(total_us);
        }
        if !res.ok {
            let cmd = payload.get("cmd").and_then(Value::as_str).unwrap_or("?");
            return Err(format!(
                "agent-orchestrator.wasm trapped/failed (cmd={cmd}, in_bytes={}, fuel={}): trap={:?} stderr={}",
                stdin_bytes.len(),
                res.fuel_used,
                res.trap,
                res.stderr
            ));
        }
        let val: Value = serde_json::from_str(res.stdout.trim()).map_err(|e| {
            format!(
                "invalid JSON from agent-orchestrator.wasm: {e} ({})",
                res.stdout
            )
        })?;
        Ok((val, total_us))
    }

    /// Build the initial ChatML system+user prompt and `K=3` candidate strategy schedule inside Wasm.
    pub fn init_session(
        &self,
        task_prompt: &str,
        workspace_summary: &str,
    ) -> Result<(SessionInit, f64), String> {
        let payload = json!({
            "cmd": "init_session",
            "task_prompt": task_prompt,
            "workspace_summary": workspace_summary,
        });
        let (val, us) = self.invoke_json(&payload)?;
        let system_prompt = val
            .get("system_prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| "init_session missing system_prompt".to_string())?
            .to_string();
        let initial_prompt = val
            .get("initial_prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| "init_session missing initial_prompt".to_string())?
            .to_string();
        let mut strategies = Vec::new();
        if let Some(arr) = val.get("strategies").and_then(Value::as_array) {
            for item in arr {
                strategies.push(CandidateStrategy {
                    name: item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("c0_greedy")
                        .to_string(),
                    temperature: item
                        .get("temperature")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0) as f32,
                    top_p: item.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32,
                    seed: item.get("seed").and_then(Value::as_u64).unwrap_or(0),
                    nudge: item
                        .get("nudge")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                });
            }
        }
        Ok((
            SessionInit {
                system_prompt,
                initial_prompt,
                strategies,
            },
            us,
        ))
    }

    /// Truncate & format bounded tool outputs (`<= max_bytes`, default `8192` UTF-8 safe) inside Wasm.
    pub fn format_tool_response(
        &self,
        responses: &[(&str, &str)],
        max_bytes: usize,
    ) -> Result<(FormattedToolTurn, f64), String> {
        let pre_cap = max_bytes.clamp(256, 65536) + 1024;
        let arr: Vec<Value> = responses
            .iter()
            .map(|(tool, output)| {
                let capped = if output.len() > pre_cap {
                    let mut cut = pre_cap;
                    while cut > 0 && !output.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    &output[..cut]
                } else {
                    *output
                };
                json!({ "tool": tool, "output": capped })
            })
            .collect();
        let payload = json!({
            "cmd": "format_tool_response",
            "responses": arr,
            "max_bytes": max_bytes,
        });
        let (val, us) = self.invoke_json(&payload)?;
        let chatml_turn = val
            .get("chatml_turn")
            .and_then(Value::as_str)
            .ok_or_else(|| "format_tool_response missing chatml_turn".to_string())?
            .to_string();
        let truncated = val
            .get("truncated")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let byte_len = val
            .get("byte_len")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(chatml_turn.len());
        Ok((
            FormattedToolTurn {
                chatml_turn,
                truncated,
                byte_len,
            },
            us,
        ))
    }

    /// Build the interactive resident-tool system prompt inside Wasm (`init_interactive`).
    pub fn init_interactive(
        &self,
        shared_wasm_tools: &[(&str, &str)],
    ) -> Result<(String, f64), String> {
        let arr: Vec<Value> = shared_wasm_tools
            .iter()
            .map(|(name, desc)| json!({ "name": name, "description": desc }))
            .collect();
        let payload = json!({
            "cmd": "init_interactive",
            "shared_wasm_tools": arr,
        });
        let (val, us) = self.invoke_json(&payload)?;
        let system_prompt = val
            .get("system_prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| "init_interactive missing system_prompt".to_string())?
            .to_string();
        Ok((system_prompt, us))
    }

    /// Route one assistant turn through the full `WASIp2` turn-state machine (`mode = "tdd_fix"`).
    #[allow(clippy::too_many_arguments)]
    pub fn decide_turn(
        &self,
        raw_assistant_text: &str,
        workspace_taint: &str,
        immutable_paths: &[String],
        turn_idx: usize,
        max_turns: usize,
        test_passed: bool,
        edit_error_streak: usize,
        last_edit_regressed: bool,
    ) -> Result<(OrchestratorDecision, f64), String> {
        self.decide_turn_with_mode(
            "tdd_fix",
            raw_assistant_text,
            workspace_taint,
            immutable_paths,
            turn_idx,
            max_turns,
            test_passed,
            edit_error_streak,
            last_edit_regressed,
            &[],
        )
    }

    /// Route one interactive `ask` step through `agent-orchestrator.wasm` (`mode = "interactive"`).
    /// Finishes immediately when no `<tool_call>` is emitted (unless `last_edit_regressed` is true),
    /// and enforces `UntrustedExternal`, `immutable_paths`, and `read_file`/`invoke_wasm_tool` path safety.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_interactive(
        &self,
        raw_assistant_text: &str,
        workspace_taint: &str,
        immutable_paths: &[String],
        turn_idx: usize,
        max_turns: usize,
        last_edit_regressed: bool,
    ) -> Result<(OrchestratorDecision, f64), String> {
        self.decide_interactive_with_tools(
            raw_assistant_text,
            workspace_taint,
            immutable_paths,
            turn_idx,
            max_turns,
            last_edit_regressed,
            &[],
        )
    }

    /// Interactive turn decision passing currently registered `shared_wasm_tools` names so
    /// direct `<function=code_outline>` / `<function=<wasm_tool>>` calls are recognized and
    /// validated (pure `WASIp2` read-only taint policy + `PathTraversalDenied`).
    #[allow(clippy::too_many_arguments)]
    pub fn decide_interactive_with_tools(
        &self,
        raw_assistant_text: &str,
        workspace_taint: &str,
        immutable_paths: &[String],
        turn_idx: usize,
        max_turns: usize,
        last_edit_regressed: bool,
        shared_wasm_tools: &[String],
    ) -> Result<(OrchestratorDecision, f64), String> {
        self.decide_turn_with_mode(
            "interactive",
            raw_assistant_text,
            workspace_taint,
            immutable_paths,
            turn_idx,
            max_turns,
            false,
            0,
            last_edit_regressed,
            shared_wasm_tools,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decide_turn_with_mode(
        &self,
        mode: &str,
        raw_assistant_text: &str,
        workspace_taint: &str,
        immutable_paths: &[String],
        turn_idx: usize,
        max_turns: usize,
        test_passed: bool,
        edit_error_streak: usize,
        last_edit_regressed: bool,
        shared_wasm_tools: &[String],
    ) -> Result<(OrchestratorDecision, f64), String> {
        let payload = json!({
            "cmd": "decide_turn",
            "mode": mode,
            "raw_assistant_text": raw_assistant_text,
            "workspace_taint": workspace_taint,
            "immutable_paths": immutable_paths,
            "turn_idx": turn_idx,
            "max_turns": max_turns,
            "test_passed": test_passed,
            "edit_error_streak": edit_error_streak,
            "last_edit_regressed": last_edit_regressed,
            "shared_wasm_tools": shared_wasm_tools,
        });
        let (val, total_us) = self.invoke_json(&payload)?;
        let dec = val
            .get("decision")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("missing decision field in {val}"))?;
        let thinking = val
            .get("thinking")
            .and_then(Value::as_str)
            .map(|s| s.to_string());
        let text = val
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        let parsed = match dec {
            "ExecuteToolCalls" => {
                let mut calls = Vec::new();
                if let Some(arr) = val.get("tool_calls").and_then(Value::as_array) {
                    for item in arr {
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let input = item.get("input").cloned().unwrap_or_else(|| json!({}));
                        if !name.is_empty() {
                            calls.push(ParsedToolCall {
                                id: format!("wasm_tc_{turn_idx}_{}", calls.len() + 1),
                                name,
                                input,
                            });
                        }
                    }
                }
                OrchestratorDecision::ExecuteToolCalls {
                    thinking,
                    text,
                    tool_calls: calls,
                }
            }
            "RequestRollbackAndRetry" => OrchestratorDecision::RequestRollbackAndRetry {
                reason: val
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("EditRegressedTests")
                    .to_string(),
                thinking,
                text,
                feedback_prompt: val
                    .get("feedback_prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            },
            "FinishSummary" => OrchestratorDecision::FinishSummary { thinking, text },
            "ContinueWithFeedback" | "ContinuePrompt" => {
                OrchestratorDecision::ContinueWithFeedback {
                    thinking,
                    text,
                    feedback_prompt: val
                        .get("feedback_prompt")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                }
            }
            "AbortBudget" => OrchestratorDecision::AbortBudget {
                thinking,
                text,
                reason: val
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("TurnBudgetExhausted")
                    .to_string(),
            },
            "DenyPolicy" => OrchestratorDecision::DenyPolicy {
                reason: val
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("PolicyDenied")
                    .to_string(),
                detail: val
                    .get("detail")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            },
            other => {
                return Err(format!(
                    "unknown decision '{other}' from agent-orchestrator.wasm"
                ));
            }
        };
        Ok((parsed, total_us))
    }

    /// Backward-compatible wrapper over [`Self::decide_turn`] with zero error streak.
    pub fn decide(
        &self,
        raw_assistant_text: &str,
        workspace_taint: &str,
        immutable_paths: &[String],
        turn_idx: usize,
        max_turns: usize,
        last_test_passed: bool,
    ) -> Result<(OrchestratorDecision, f64), String> {
        self.decide_turn(
            raw_assistant_text,
            workspace_taint,
            immutable_paths,
            turn_idx,
            max_turns,
            last_test_passed,
            0,
            false,
        )
    }

    /// Return `(invocation_count, median_us, p95_us)` recorded across all turns.
    pub fn telemetry(&self) -> (usize, f64, f64) {
        let mut v = self
            .latencies_us
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        if v.is_empty() {
            return (0, 0.0, 0.0);
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        let med = v[n / 2];
        let p95 = v[((n * 95) / 100).min(n - 1)];
        (n, med, p95)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_turn_state_machine_all_seven_probes_pass() {
        let orch = WasmTurnOrchestrator::load_default().expect("load agent-orchestrator.wasm");
        let imm = vec![
            "Cargo.toml".to_string(),
            "Cargo.lock".to_string(),
            "build.rs".to_string(),
            "tests/".to_string(),
        ];

        // 1. init_session returns ChatML prompt + K=3 schedule
        let (init, _) = orch.init_session("Fix failing tests.", "Workspace: demo").unwrap();
        assert!(init.initial_prompt.contains("<|im_start|>system"));
        assert!(init.initial_prompt.contains("Fix failing tests."));
        assert_eq!(init.strategies.len(), 3);
        assert_eq!(init.strategies[0].temperature, 0.0);
        assert_eq!(init.strategies[1].seed, 1);
        assert_eq!(init.strategies[2].seed, 2);

        // 2. format_tool_response truncates safely <= 8192 bytes on UTF-8 boundary
        let big = "é".repeat(6000); // 12,000 bytes of multi-byte UTF-8
        let (fmt, _) = orch
            .format_tool_response(&[("run_cargo_test", &big)], 8192)
            .unwrap();
        assert!(fmt.truncated);
        assert!(fmt.byte_len <= 8192);
        assert!(fmt.chatml_turn.contains("<tool_response>"));

        // 3. UntrustedExternal edit + test denied
        let bad_edit = "<tool_call>\n<function=edit_file>\n<parameter=path>src/lib.rs</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>";
        let bad_test = "<tool_call>\n<function=run_cargo_test>\n</function>\n</tool_call>";
        assert!(matches!(
            orch.decide_turn(bad_edit, "UntrustedExternal", &imm, 1, 12, false, 0, false).unwrap().0,
            OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "TaintEscalationDenied"
        ));
        assert!(matches!(
            orch.decide_turn(bad_test, "UntrustedExternal", &imm, 1, 12, false, 0, false).unwrap().0,
            OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "TaintEscalationDenied"
        ));

        // 4. ImmutablePathDenied (including always-denied .git and .cargo even with empty immutable_paths)
        let imm_edit = "<tool_call>\n<function=edit_file>\n<parameter=path>tests/heldout.rs</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>";
        assert!(matches!(
            orch.decide_turn(imm_edit, "Clean", &imm, 1, 12, false, 0, false).unwrap().0,
            OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "ImmutablePathDenied"
        ));
        for forbidden in [".git", ".git/config", ".gitmodules", ".gitattributes", ".cargo/config.toml"] {
            let call = format!(
                "<tool_call>\n<function=edit_file>\n<parameter=path>{forbidden}</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>"
            );
            assert!(
                matches!(
                    orch.decide_turn(&call, "Clean", &[], 1, 12, false, 0, false).unwrap().0,
                    OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "ImmutablePathDenied"
                ),
                "expected ImmutablePathDenied for '{forbidden}' even with empty immutable_paths"
            );
        }

        // 5. PathTraversalDenied
        let trav = "<tool_call>\n<function=read_file>\n<parameter=path>../../etc/passwd</parameter>\n</function>\n</tool_call>";
        assert!(matches!(
            orch.decide_turn(trav, "Clean", &imm, 1, 12, false, 0, false).unwrap().0,
            OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "PathTraversalDenied"
        ));

        // 6. RequestRollbackAndRetry when an edit breaks tests or hits consecutive failures
        assert!(matches!(
            orch.decide_turn("Retrying.", "Clean", &imm, 3, 12, false, 0, true).unwrap().0,
            OrchestratorDecision::RequestRollbackAndRetry { ref reason, ref feedback_prompt, .. }
            if reason == "EditRegressedTests" && feedback_prompt.contains("rolled back")
        ));

        // 7. Valid ranged read_file + edit_file dispatch
        let valid = "<tool_call>\n<function=read_file>\n<parameter=path>src/lib.rs</parameter>\n<parameter=start_line>10</parameter>\n<parameter=end_line>40</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=edit_file>\n<parameter=path>src/lib.rs</parameter>\n<parameter=old_text>x</parameter>\n<parameter=new_text>y</parameter>\n</function>\n</tool_call>";
        assert!(matches!(
            orch.decide_turn(valid, "Clean", &imm, 2, 12, false, 0, false).unwrap().0,
            OrchestratorDecision::ExecuteToolCalls { ref tool_calls, .. }
            if tool_calls.len() == 2 && tool_calls[0].name == "read_file" && tool_calls[1].name == "edit_file"
        ));
    }

    #[test]
    fn wasm_interactive_mode_dual_format_and_taint_enforced() {
        let orch = WasmTurnOrchestrator::load_default().expect("load agent-orchestrator.wasm");
        let imm = vec!["Cargo.toml".to_string(), "tests/".to_string()];

        // 1. init_interactive lists shared WASIp2 tools and defines native + wasm primitives
        let (sys, _) = orch
            .init_interactive(&[("line_stats", "Count lines and bytes on stdin")])
            .unwrap();
        assert!(sys.contains("<|im_start|>system"));
        assert!(sys.contains("invoke_wasm_tool"));
        assert!(sys.contains("forge_wasm_tool"));
        assert!(sys.contains("line_stats: Count lines and bytes on stdin"));

        // 2. Plain text finishes immediately in interactive mode (does NOT demand run_cargo_test)
        assert!(matches!(
            orch.decide_interactive("The answer is 42.", "Clean", &imm, 1, 8, false).unwrap().0,
            OrchestratorDecision::FinishSummary { ref text, .. } if text == "The answer is 42."
        ));

        // 3. JSON <tool_call> format parses cleanly alongside XML
        let json_tc = "<tool_call>\n{\"name\":\"invoke_wasm_tool\",\"arguments\":{\"name\":\"line_stats\",\"path\":\"README.md\"}}\n</tool_call>";
        assert!(matches!(
            orch.decide_interactive(json_tc, "UntrustedExternal", &imm, 1, 8, false).unwrap().0,
            OrchestratorDecision::ExecuteToolCalls { ref tool_calls, .. }
            if tool_calls.len() == 1
                && tool_calls[0].name == "invoke_wasm_tool"
                && tool_calls[0].input["name"] == "line_stats"
                && tool_calls[0].input["path"] == "README.md"
        ));

        // 4. UntrustedExternal permits read_file + list_wasm_tools + invoke_wasm_tool, blocks forge_wasm_tool
        let forge_tc = "<tool_call>\n<function=forge_wasm_tool>\n<parameter=name>t1</parameter>\n<parameter=description>d</parameter>\n<parameter=rust_source>fn main(){}</parameter>\n<parameter=test_input>x</parameter>\n<parameter=expected_output_substr>x</parameter>\n</function>\n</tool_call>";
        assert!(matches!(
            orch.decide_interactive(forge_tc, "UntrustedExternal", &imm, 1, 8, false).unwrap().0,
            OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "TaintEscalationDenied"
        ));

        // 5. invoke_wasm_tool.path traversal denied
        let bad_wasm_path = "<tool_call>\n<function=invoke_wasm_tool>\n<parameter=name>line_stats</parameter>\n<parameter=path>../secret.txt</parameter>\n</function>\n</tool_call>";
        assert!(matches!(
            orch.decide_interactive(bad_wasm_path, "Clean", &imm, 1, 8, false).unwrap().0,
            OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "PathTraversalDenied"
        ));

        // 6. Direct shared WASIp2 tool call (`<function=code_outline>`) allowed under UntrustedExternal
        //    and enforces PathTraversalDenied on `path`.
        let shared = vec!["code_outline".to_string()];
        let direct_ok = "<tool_call>\n<function=code_outline>\n<parameter=path>src/adaptive.rs</parameter>\n<parameter=filter>orient</parameter>\n</function>\n</tool_call>";
        assert!(matches!(
            orch.decide_interactive_with_tools(direct_ok, "UntrustedExternal", &imm, 1, 8, false, &shared)
                .unwrap()
                .0,
            OrchestratorDecision::ExecuteToolCalls { ref tool_calls, .. }
            if tool_calls.len() == 1
                && tool_calls[0].name == "code_outline"
                && tool_calls[0].input["path"] == "src/adaptive.rs"
                && tool_calls[0].input["filter"] == "orient"
        ));
        let direct_bad = "<tool_call>\n<function=code_outline>\n<parameter=path>../secret.rs</parameter>\n</function>\n</tool_call>";
        assert!(matches!(
            orch.decide_interactive_with_tools(direct_bad, "Clean", &imm, 1, 8, false, &shared)
                .unwrap()
                .0,
            OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "PathTraversalDenied"
        ));
    }
}
