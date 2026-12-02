//! Host integration for the `W^X` `WASIp2` `artifacts/agent-orchestrator.wasm` component (`V24`).
//!
//! Routes live agent turns through `Wasip2Sandbox::run_tool("agent-orchestrator", ...)` under
//! fuel + `16 MiB` memory + epoch limits, enforcing `UntrustedExternal` taint policy and
//! `immutable_paths` policy inside zero-authority Wasm BEFORE touching the host filesystem.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crucible_runtime::sandbox::{
    inspect_proc_self_maps, ProcessMapsAudit, WasmStaticInspection, Wasip2Sandbox,
};
use serde_json::{json, Value};

use crate::protocol::ParsedToolCall;

/// Structured decision emitted by `artifacts/agent-orchestrator.wasm`.
#[derive(Debug, Clone)]
pub enum OrchestratorDecision {
    ExecuteToolCalls {
        thinking: Option<String>,
        text: String,
        tool_calls: Vec<ParsedToolCall>,
    },
    FinishSummary {
        thinking: Option<String>,
        text: String,
    },
    DenyPolicy {
        reason: String,
        detail: String,
    },
    ContinuePrompt {
        thinking: Option<String>,
        text: String,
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

    /// Inspect `/proc/self/maps` (`rwxp == 0`).
    pub fn proc_maps_audit() -> Result<ProcessMapsAudit, String> {
        inspect_proc_self_maps()
    }

    /// Route one assistant turn through `artifacts/agent-orchestrator.wasm`.
    pub fn decide(
        &self,
        raw_assistant_text: &str,
        workspace_taint: &str,
        immutable_paths: &[String],
        turn_idx: usize,
        max_turns: usize,
        last_test_passed: bool,
    ) -> Result<(OrchestratorDecision, f64), String> {
        let payload = json!({
            "raw_assistant_text": raw_assistant_text,
            "workspace_taint": workspace_taint,
            "immutable_paths": immutable_paths,
            "turn_idx": turn_idx,
            "max_turns": max_turns,
            "last_test_passed": last_test_passed,
        });
        let stdin_bytes = payload.to_string().into_bytes();
        let res = self
            .sandbox
            .run_tool("agent-orchestrator", &[], &stdin_bytes)?;
        let total_us = res.instantiate_us + res.run_us;
        if let Ok(mut guard) = self.latencies_us.lock() {
            guard.push(total_us);
        }
        if !res.ok {
            return Err(format!(
                "agent-orchestrator.wasm trapped/failed: trap={:?} stderr={}",
                res.trap, res.stderr
            ));
        }
        let val: Value = serde_json::from_str(res.stdout.trim())
            .map_err(|e| format!("invalid JSON from agent-orchestrator.wasm: {e} ({})", res.stdout))?;
        let dec = val
            .get("decision")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("missing decision field in {}", res.stdout))?;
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
            "FinishSummary" => OrchestratorDecision::FinishSummary { thinking, text },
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
            "ContinuePrompt" => OrchestratorDecision::ContinuePrompt { thinking, text },
            other => {
                return Err(format!(
                    "unknown decision '{other}' from agent-orchestrator.wasm"
                ));
            }
        };
        Ok((parsed, total_us))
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
