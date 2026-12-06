//! Ephemeral CoW `forge_wasm_tool` Context Folding & Model-Driven CoW Design Branching (`V55`).
//!
//! 1. **Ephemeral CoW Forge Folding:** Snapshots an `O(1)` CoW KV+SSM checkpoint right before
//!    decoding a `forge_wasm_tool` episode. When the tool (or batch of tools) passes compilation
//!    and its monotonic regression ratchet (even after failed compile/test retries), the host
//!    rewinds the live KV+SSM branch to the pre-forge checkpoint, releases all scratch slabs,
//!    and commits ONLY the compact verified interface receipt (`~70` tokens instead of `600..2,000+`
//!    tokens of Rust source and compiler diagnostics).
//! 2. **Model-Driven CoW Design Branches (`cow_branch`):** Lets the model fork up to `4` named
//!    copy-on-write candidate design branches (`op = "fork" | "select" | "rewind" | "list"`),
//!    snapshotting KV+SSM state (parked in DDR5 at `0` GPU VRAM slabs while inactive), workspace
//!    files, and signed `WasmToolStore` tool pins so losing designs discard their state, dead
//!    experimental tools, and model memory cleanly.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use crate::mux_types::{capture_snapshot_or_empty, LedgerEntry, WorkspaceTaint};
use crate::protocol::ParsedToolCall;
use crate::sandbox_exec::WorkspaceSnapshot;
use crate::wasm_tool_store::{WasmToolEntry, WasmToolStore};

/// Maximum named model-driven CoW branches open simultaneously inside a turn (plus `"base"`).
pub const MAX_IN_TURN_COW_BRANCHES: usize = 4;

/// Active scratch CoW checkpoint spanning a 1-or-more-attempt `forge_wasm_tool` episode.
pub struct ForgeEpisode<B> {
    pub base_branch: B,
    pub base_ledger_len: usize,
    pub base_seq: usize,
    pub raw_tokens: usize,
    pub visible_prose: String,
    pub attempts: usize,
}

/// Parked in-turn CoW design checkpoint (`0` GPU VRAM or `SlabStore` slabs held while parked).
#[derive(Clone)]
pub struct SavedCowCheckpoint<P> {
    pub name: String,
    pub parked: P,
    pub new_ledger: Vec<LedgerEntry>,
    pub ws_snapshot: WorkspaceSnapshot,
    pub tool_pins: Option<BTreeMap<String, WasmToolEntry>>,
    pub note: Option<String>,
}

/// Validated model-callable `cow_branch(...)` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CowBranchCmd {
    Fork {
        name: String,
        from: Option<String>,
        summary: Option<String>,
    },
    Select {
        name: String,
        summary: Option<String>,
    },
    Rewind {
        name: String,
        summary: Option<String>,
    },
    List,
}

pub fn validate_cow_branch_name(raw: &str) -> Result<String, String> {
    let t = raw.trim();
    if t.is_empty() || t.len() > 32 {
        return Err(format!(
            "InvalidBranchName: '{raw}' must be 1..=32 ASCII [a-zA-Z0-9_-] characters"
        ));
    }
    if !t
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "InvalidBranchName: '{raw}' may only contain [a-zA-Z0-9_-]"
        ));
    }
    Ok(t.to_string())
}

pub fn parse_cow_branch_call(
    call: &ParsedToolCall,
    taint: WorkspaceTaint,
) -> Result<CowBranchCmd, String> {
    if taint != WorkspaceTaint::Clean {
        return Err(
            "TaintEscalationDenied: UntrustedExternal workspace cannot manipulate CoW design branches"
                .into(),
        );
    }
    let op = call
        .input
        .get("op")
        .or_else(|| call.input.get("action"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let summary = call
        .input
        .get("summary")
        .or_else(|| call.input.get("note"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let mut cut = s.len().min(240);
            while cut > 0 && !s.is_char_boundary(cut) {
                cut -= 1;
            }
            s[..cut].to_string()
        });

    match op.as_str() {
        "list" | "status" => Ok(CowBranchCmd::List),
        "fork" => {
            let raw_name = call
                .input
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| "cow_branch(op=\"fork\") requires `name`".to_string())?;
            let name = validate_cow_branch_name(raw_name)?;
            if name == "base" {
                return Err("InvalidBranchName: 'base' is reserved for the pre-branch anchor".into());
            }
            let from = match call
                .input
                .get("from")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(f) => Some(validate_cow_branch_name(f)?),
                None => None,
            };
            Ok(CowBranchCmd::Fork {
                name,
                from,
                summary,
            })
        }
        "select" | "keep" | "commit" => {
            let raw_name = call
                .input
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| "cow_branch(op=\"select\") requires `name`".to_string())?;
            let name = validate_cow_branch_name(raw_name)?;
            Ok(CowBranchCmd::Select { name, summary })
        }
        "rewind" | "reset" => {
            let raw_name = call
                .input
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("base");
            let name = validate_cow_branch_name(raw_name)?;
            Ok(CowBranchCmd::Rewind { name, summary })
        }
        other => Err(format!(
            "InvalidCowBranchOp: unknown op '{other}' (expected fork | select | rewind | list)"
        )),
    }
}

/// Build a compact synthetic `<tool_call>` stub for `cow_branch` rewinds/selections so
/// `ledger.jsonl` and live KV+SSM stay 100% valid ChatML.
pub fn build_cow_branch_stub_call(op: &str, name: &str) -> String {
    format!(
        "<tool_call>\n<function=cow_branch>\n<parameter=op>\n{op}\n</parameter>\n<parameter=name>\n{name}\n</parameter>\n</function>\n</tool_call>"
    )
}

/// Format a concise 1-line summary of sibling notes across `checkpoints` and `notes`.
pub fn format_branch_notes_summary<P>(
    checkpoints: &BTreeMap<String, SavedCowCheckpoint<P>>,
    notes: &BTreeMap<String, String>,
) -> String {
    let mut parts = Vec::new();
    for (k, v) in notes {
        parts.push(format!("{k}: {v}"));
    }
    for (k, cp) in checkpoints {
        if !notes.contains_key(k) {
            if let Some(ref n) = cp.note {
                parts.push(format!("{k}: {n}"));
            }
        }
    }
    if parts.is_empty() {
        "none".into()
    } else {
        parts.join(" | ")
    }
}

/// Capture workspace files + signed `WasmToolStore` pins for a `SavedCowCheckpoint`.
pub fn capture_world_state(
    ws_root: &Path,
    tool_store: Option<&WasmToolStore>,
) -> (WorkspaceSnapshot, Option<BTreeMap<String, WasmToolEntry>>) {
    let snap = capture_snapshot_or_empty(ws_root);
    let pins = tool_store.and_then(|s| s.snapshot_tool_pins().ok());
    (snap, pins)
}

/// Restore workspace files + signed `WasmToolStore` pins from a `SavedCowCheckpoint`.
pub fn restore_world_state<P>(
    cp: &SavedCowCheckpoint<P>,
    ws_root: &Path,
    tool_store: Option<&WasmToolStore>,
) -> Result<(), String> {
    if ws_root.exists() {
        cp.ws_snapshot.restore_to(ws_root)?;
    }
    if let (Some(store), Some(pins)) = (tool_store, cp.tool_pins.as_ref()) {
        store.restore_tool_pins(pins)?;
    }
    Ok(())
}

/// Shared backend-agnostic state machine for in-turn model-driven `cow_branch(...)` tournaments.
pub struct CowBranchSession<P> {
    pub branches: BTreeMap<String, SavedCowCheckpoint<P>>,
    pub notes: BTreeMap<String, String>,
    pub current: Option<String>,
    pub ops: Vec<String>,
}

impl<P> Default for CowBranchSession<P> {
    fn default() -> Self {
        Self {
            branches: BTreeMap::new(),
            notes: BTreeMap::new(),
            current: None,
            ops: Vec::new(),
        }
    }
}

impl<P: Clone> CowBranchSession<P> {
    pub fn clear(&mut self) {
        self.branches.clear();
    }

    /// Execute one standalone `cow_branch` call, returning `(tool_output, Some(stub_assistant_if_rewound))`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_call<Ctx, B, FPark, FWake, FRelease>(
        &mut self,
        ctx: &mut Ctx,
        call: &ParsedToolCall,
        taint: WorkspaceTaint,
        pre_br: B,
        pre_ledger_slice: Vec<LedgerEntry>,
        pre_ledger_base_len: usize,
        ws_root: &Path,
        tool_store: Option<&WasmToolStore>,
        new_ledger: &mut Vec<LedgerEntry>,
        next_seq: &mut usize,
        mut park_fn: FPark,
        mut wake_fn: FWake,
        mut release_fn: FRelease,
        woke_out: &mut Option<B>,
    ) -> Result<(String, Option<String>), String>
    where
        FPark: FnMut(&mut Ctx, B) -> Result<P, String>,
        FWake: FnMut(&mut Ctx, &P) -> Result<B, String>,
        FRelease: FnMut(&mut Ctx, B),
    {
        match parse_cow_branch_call(call, taint) {
            Err(e) => {
                release_fn(ctx, pre_br);
                Ok((format!("ERROR: {e}"), None))
            }
            Ok(CowBranchCmd::List) => {
                release_fn(ctx, pre_br);
                self.ops.push("list".into());
                let saved: Vec<String> = self.branches.keys().cloned().collect();
                Ok((
                    format!(
                        "ACTIVE branch={:?}, saved_checkpoints={saved:?}, notes={}",
                        self.current,
                        format_branch_notes_summary(&self.branches, &self.notes)
                    ),
                    None,
                ))
            }
            Ok(CowBranchCmd::Fork {
                name,
                from,
                summary,
            }) => {
                let non_base = self
                    .branches
                    .keys()
                    .filter(|k| k.as_str() != "base")
                    .count();
                if !self.branches.contains_key(&name) && non_base >= MAX_IN_TURN_COW_BRANCHES {
                    release_fn(ctx, pre_br);
                    return Ok((
                        format!(
                            "ERROR: CowBranchLimitExceeded: max {MAX_IN_TURN_COW_BRANCHES} concurrent design branches"
                        ),
                        None,
                    ));
                }
                let parked_pre = park_fn(ctx, pre_br)?;
                let (ws_snap, pins) = capture_world_state(ws_root, tool_store);
                if !self.branches.contains_key("base") {
                    self.branches.insert(
                        "base".into(),
                        SavedCowCheckpoint {
                            name: "base".into(),
                            parked: parked_pre.clone(),
                            new_ledger: pre_ledger_slice.clone(),
                            ws_snapshot: ws_snap.clone(),
                            tool_pins: pins.clone(),
                            note: None,
                        },
                    );
                }
                if let Some(ref prev_b) = self.current {
                    if let Some(ref note_s) = summary {
                        self.notes.insert(prev_b.clone(), note_s.clone());
                    }
                    self.branches.insert(
                        prev_b.clone(),
                        SavedCowCheckpoint {
                            name: prev_b.clone(),
                            parked: parked_pre,
                            new_ledger: pre_ledger_slice,
                            ws_snapshot: ws_snap,
                            tool_pins: pins,
                            note: summary.clone(),
                        },
                    );
                } else if let Some(ref note_s) = summary {
                    self.notes.insert(name.clone(), note_s.clone());
                }

                if let Some(ref src_name) = from {
                    if let Some(src_cp) = self.branches.get(src_name).cloned() {
                        restore_world_state(&src_cp, ws_root, tool_store)?;
                        let woke = wake_fn(ctx, &src_cp.parked)?;
                        *woke_out = Some(woke);
                        *new_ledger = src_cp.new_ledger;
                        *next_seq = pre_ledger_base_len + new_ledger.len();
                        let stub = build_cow_branch_stub_call("fork", &name);
                        let prev_lbl = self.current.replace(name.clone());
                        self.ops.push(format!("fork:{name}<-{src_name}"));
                        Ok((
                            format!(
                                "ACTIVE CoW branch '{name}' forked from '{src_name}' (rewound {:?} context & state; sibling notes: {})",
                                prev_lbl,
                                format_branch_notes_summary(&self.branches, &self.notes)
                            ),
                            Some(stub),
                        ))
                    } else {
                        Ok((
                            format!("ERROR: unknown source CoW checkpoint '{src_name}'"),
                            None,
                        ))
                    }
                } else {
                    self.current = Some(name.clone());
                    self.ops.push(format!("fork:{name}"));
                    Ok((
                        format!(
                            "ACTIVE CoW branch '{name}' forked (anchor 'base' saved; sibling notes: {})",
                            format_branch_notes_summary(&self.branches, &self.notes)
                        ),
                        None,
                    ))
                }
            }
            Ok(CowBranchCmd::Select { name, summary }) => {
                release_fn(ctx, pre_br);
                if let Some(ref s) = summary {
                    if let Some(ref cur_b) = self.current {
                        self.notes.insert(cur_b.clone(), s.clone());
                    }
                }
                if self.current.as_deref() == Some(name.as_str()) {
                    self.branches.clear();
                    self.current = None;
                    self.ops.push(format!("select:{name}"));
                    Ok((
                        format!(
                            "SELECTED winning CoW branch '{name}' (active state & verified tools kept; losing sibling branches discarded; notes: {})",
                            format_branch_notes_summary(&self.branches, &self.notes)
                        ),
                        None,
                    ))
                } else if let Some(win_cp) = self.branches.get(&name).cloned() {
                    restore_world_state(&win_cp, ws_root, tool_store)?;
                    let woke = wake_fn(ctx, &win_cp.parked)?;
                    *woke_out = Some(woke);
                    *new_ledger = win_cp.new_ledger;
                    *next_seq = pre_ledger_base_len + new_ledger.len();
                    let stub = build_cow_branch_stub_call("select", &name);
                    self.branches.clear();
                    self.current = None;
                    self.ops.push(format!("select:{name}"));
                    Ok((
                        format!(
                            "SELECTED winning CoW branch '{name}' (restored its verified tools, files, and CoW state; discarded losing branches; notes: {})",
                            format_branch_notes_summary(&self.branches, &self.notes)
                        ),
                        Some(stub),
                    ))
                } else {
                    Ok((format!("ERROR: unknown CoW branch '{name}'"), None))
                }
            }
            Ok(CowBranchCmd::Rewind { name, summary }) => {
                release_fn(ctx, pre_br);
                if let Some(ref s) = summary {
                    if let Some(ref cur_b) = self.current {
                        self.notes.insert(cur_b.clone(), s.clone());
                    }
                }
                if let Some(cp) = self.branches.get(&name).cloned() {
                    restore_world_state(&cp, ws_root, tool_store)?;
                    let woke = wake_fn(ctx, &cp.parked)?;
                    *woke_out = Some(woke);
                    *new_ledger = cp.new_ledger;
                    *next_seq = pre_ledger_base_len + new_ledger.len();
                    let stub = build_cow_branch_stub_call("rewind", &name);
                    self.current = if name == "base" { None } else { Some(name.clone()) };
                    self.ops.push(format!("rewind:{name}"));
                    Ok((
                        format!(
                            "REWOUND CoW state, files, and tool pins to '{name}' (notes: {})",
                            format_branch_notes_summary(&self.branches, &self.notes)
                        ),
                        Some(stub),
                    ))
                } else {
                    Ok((format!("ERROR: unknown CoW checkpoint '{name}'"), None))
                }
            }
        }
    }
}

/// Build the compact verified `(folded_assistant, folded_tool_outputs, forged_names)` representation
/// for a completed `forge_wasm_tool` episode, stripping `rust_source` and failed compiler retries.
pub fn build_folded_forge_exchange(
    visible_prose: &str,
    tool_calls: &[ParsedToolCall],
    tool_store: Option<&WasmToolStore>,
) -> (String, Vec<(String, String)>, Vec<String>) {
    let mut folded_assistant = String::new();
    let trimmed_prose = visible_prose.trim();
    if !trimmed_prose.is_empty() {
        folded_assistant.push_str(trimmed_prose);
        folded_assistant.push('\n');
    }

    let mut outputs = Vec::with_capacity(tool_calls.len());
    let mut names = Vec::with_capacity(tool_calls.len());

    for (idx, tc) in tool_calls.iter().enumerate() {
        if idx > 0 {
            folded_assistant.push('\n');
        }
        let name = tc
            .input
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("tool")
            .trim();
        let desc = tc
            .input
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let mut short_desc_end = desc.len().min(160);
        while short_desc_end > 0 && !desc.is_char_boundary(short_desc_end) {
            short_desc_end -= 1;
        }
        let short_desc = &desc[..short_desc_end];

        folded_assistant.push_str(&format!(
            "<tool_call>\n<function=forge_wasm_tool>\n<parameter=name>\n{name}\n</parameter>\n<parameter=description>\n{short_desc}\n</parameter>\n</function>\n</tool_call>"
        ));

        let receipt = if let Some(insp) = tool_store.and_then(|s| s.inspect_tool(name).ok()) {
            let sha12 = &insp.entry.sha256[..insp.entry.sha256.len().min(12)];
            let mut caps = Vec::new();
            if !insp.static_inspection.compose_imports.is_empty() {
                caps.push("compose");
            }
            if !insp.static_inspection.blob_imports.is_empty() {
                caps.push("cas");
            }
            if !insp.static_inspection.hw_imports.is_empty() {
                caps.push("hw");
            }
            let cap_str = if caps.is_empty() {
                "pure".to_string()
            } else {
                caps.join("+")
            };
            format!(
                "VERIFIED & REGISTERED WASIp2 tool '{name}' v{} (sha256={sha12}, {} B, caps={cap_str}, {} test(s) passed; source & retry internals folded from active context; call via <function={name}> or crucible_tools::call(\"{name}\", ...))",
                insp.entry.version,
                insp.entry.byte_len,
                insp.entry.test_cases.len()
            )
        } else {
            format!(
                "VERIFIED & REGISTERED WASIp2 tool '{name}' (internals folded from active context; call via <function={name}> or crucible_tools::call(\"{name}\", ...))"
            )
        };

        names.push(name.to_string());
        outputs.push(("forge_wasm_tool".to_string(), receipt));
    }

    (folded_assistant, outputs, names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_cow_branch_enforces_clean_taint_and_valid_names() {
        let fork_call = ParsedToolCall {
            id: "1".into(),
            name: "cow_branch".into(),
            input: json!({"op": "fork", "name": "fir_4tap", "from": "base", "summary": "-14 dB"}),
        };
        assert!(
            parse_cow_branch_call(&fork_call, WorkspaceTaint::UntrustedExternal)
                .unwrap_err()
                .contains("TaintEscalationDenied")
        );
        let parsed = parse_cow_branch_call(&fork_call, WorkspaceTaint::Clean).unwrap();
        assert_eq!(
            parsed,
            CowBranchCmd::Fork {
                name: "fir_4tap".into(),
                from: Some("base".into()),
                summary: Some("-14 dB".into()),
            }
        );

        let bad_base = ParsedToolCall {
            id: "2".into(),
            name: "cow_branch".into(),
            input: json!({"op": "fork", "name": "base"}),
        };
        assert!(parse_cow_branch_call(&bad_base, WorkspaceTaint::Clean).is_err());

        let bad_chars = ParsedToolCall {
            id: "3".into(),
            name: "cow_branch".into(),
            input: json!({"op": "fork", "name": "../escape"}),
        };
        assert!(parse_cow_branch_call(&bad_chars, WorkspaceTaint::Clean).is_err());
    }

    #[test]
    fn folded_forge_exchange_strips_rust_source_body() {
        let big_src = "fn main() {\n".to_string() + &"    let x = 1 + 2;\n".repeat(80) + "}\n";
        let tc = ParsedToolCall {
            id: "f1".into(),
            name: "forge_wasm_tool".into(),
            input: json!({
                "name": "sig_gen",
                "description": "Generate 1 kHz test wave",
                "rust_source": big_src,
                "test_input": "",
                "expected_output_substr": "OK"
            }),
        };
        let (folded_asst, outs, names) = build_folded_forge_exchange("", &[tc], None);
        assert_eq!(names, vec!["sig_gen".to_string()]);
        assert!(!folded_asst.contains("fn main()"));
        assert!(folded_asst.contains("<function=forge_wasm_tool>"));
        assert!(outs[0].1.contains("VERIFIED & REGISTERED WASIp2 tool 'sig_gen'"));
    }
}
