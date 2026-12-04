//! Shared Resident Context Lifecycle Management (`V39`).
//!
//! Centralizes normalized ChatML ledger rendering, dangling `<tool_call>` healing, live
//! system-prompt / `WASIp2` tool-catalog refresh, deterministic structural compaction,
//! automatic pre-turn context threshold resolution, and active GPU branch memory calculation
//! so `workspace_mux.rs` and `cpu_mux.rs` share 100% of context-management logic.

use std::env;

use crucible_engine::paged_kv::compute_context_memory_plan;
use crucible_runtime::gguf::QwenBpeTokenizer;
use serde_json::Value;

use crate::protocol::{parse_assistant_output, ParsedToolCall};
use crate::resident_tools::format_tool_trace;
use crate::workspace_mux::LedgerEntry;

/// Default automatic pre-turn compaction threshold for GPU (`262,144`-token context).
pub const DEFAULT_GPU_AUTO_COMPACT_TOKENS: usize = 49_152;
/// Default automatic pre-turn compaction threshold for CPU (`32,768`-token context).
pub const DEFAULT_CPU_AUTO_COMPACT_TOKENS: usize = 12_288;

/// Maximum byte length for each folded tool-step summary line inside a compacted assistant turn.
const MAX_FOLDED_SUMMARY_BYTES: usize = 510;

/// Telemetry returned by in-place `compact_workspace_context`.
#[derive(Debug, Clone)]
pub struct CompactMetrics {
    pub workspace: String,
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub before_entries: usize,
    pub after_entries: usize,
    pub folded_tool_steps: usize,
    pub prefill_ms: f64,
    pub wasm_tools_preserved: usize,
}

/// Resolve the automatic pre-turn compaction token threshold.
///
/// Reads `CRUCIBLE_AUTO_COMPACT_TOKENS`:
/// - `"0"` disables auto-compaction (`None`).
/// - Positive integer overrides the default threshold (`Some(n)`).
/// - Unset or invalid falls back to `49_152` on GPU and `12_288` on CPU.
pub fn resolve_auto_compact_threshold(is_gpu: bool) -> Option<usize> {
    if let Ok(raw) = env::var("CRUCIBLE_AUTO_COMPACT_TOKENS") {
        let t = raw.trim();
        if let Ok(val) = t.parse::<usize>() {
            return if val == 0 { None } else { Some(val) };
        }
    }
    Some(if is_gpu {
        DEFAULT_GPU_AUTO_COMPACT_TOKENS
    } else {
        DEFAULT_CPU_AUTO_COMPACT_TOKENS
    })
}

/// Compute active GPU branch KV+SSM+QSA memory footprint in MiB from `committed_tokens`.
pub fn active_gpu_branch_mem_mib(committed_tokens: usize) -> f64 {
    let plan = compute_context_memory_plan(committed_tokens);
    let total_bytes = plan.ssm_state_bytes
        + plan.ssm_conv_bytes
        + plan.kv_fp16_bytes
        + plan.qsa_indexer_fp16_bytes
        + plan.qsa_raw_tail_bytes;
    (total_bytes as f64) / (1024.0 * 1024.0)
}

/// Returns `true` when `entry` is a `<tool_response>` ledger entry (under either the V39
/// normalized `role == "raw"` or legacy `role == "user"` representation).
pub fn is_tool_response_entry(entry: &LedgerEntry) -> bool {
    (entry.role == "raw" || entry.role == "user") && entry.content.contains("<tool_response>")
}

/// Returns `true` when `entry` is an assistant turn that emitted a `<tool_call>`.
pub fn is_tool_call_entry(entry: &LedgerEntry) -> bool {
    entry.role == "assistant" && entry.content.contains("<tool_call>")
}

/// Strip any trailing `<|im_start|>assistant...` prompt primer that `format_tool_response`
/// appends for live inference, keeping only the closed `<|im_start|>user\n...<|im_end|>\n`
/// ChatML block so ledger replay never duplicates `<|im_start|>assistant` or `<|im_start|>user`.
pub fn normalize_tool_response_chatml(content: &str) -> String {
    let trimmed = content.trim_start();
    if trimmed.starts_with("<|im_start|>") {
        let block = if let Some(end_pos) = trimmed.find("<|im_end|>") {
            &trimmed[..end_pos + "<|im_end|>".len()]
        } else {
            trimmed.trim_end()
        };
        let mut out = block.to_string();
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out
    } else {
        let mut out = format!("<|im_start|>user\n{}<|im_end|>\n", content.trim_end());
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out
    }
}

/// Build the exact ChatML prompt string represented by a Canonical Replay Ledger, normalizing
/// both legacy (`role == "user"` with embedded `<|im_start|>`) and V39 (`role == "raw"`)
/// `<tool_response>` entries with zero double-wrapping.
pub fn render_ledger_prompt(entries: &[LedgerEntry]) -> String {
    let mut prompt = String::new();
    for e in entries {
        if e.role == "raw" {
            let trimmed = e.content.trim_start();
            if trimmed.starts_with("<|im_start|>user") && trimmed.contains("<tool_response>") {
                prompt.push_str(&normalize_tool_response_chatml(&e.content));
            } else {
                prompt.push_str(&e.content);
                if !e.content.is_empty() && !e.content.ends_with('\n') {
                    prompt.push('\n');
                }
            }
        } else if e.content.trim_start().starts_with("<|im_start|>") {
            // Legacy compatibility: older ledgers stored `format_tool_response` ChatML under
            // `role: "user"`. Emit once without double-wrapping `<|im_start|>user\n`.
            prompt.push_str(&normalize_tool_response_chatml(&e.content));
        } else {
            prompt.push_str(&format!(
                "<|im_start|>{}\n{}<|im_end|>\n",
                e.role, e.content
            ));
        }
    }
    prompt
}

/// Self-heal a saved session ledger by truncating any dangling `assistant` `<tool_call>` that
/// lacks a subsequent `<tool_response>` turn (under either `role == "raw"` or `role == "user"`),
/// along with any incomplete trailing tool turn. Returns `(healed_entries, removed_count)`.
pub fn heal_dangling_tool_call_ledger(entries: &[LedgerEntry]) -> (Vec<LedgerEntry>, usize) {
    let mut cut_at = entries.len();
    for (i, e) in entries.iter().enumerate() {
        if is_tool_call_entry(e) {
            let has_response = entries
                .get(i + 1)
                .map(is_tool_response_entry)
                .unwrap_or(false);
            if !has_response {
                cut_at = i;
                break;
            }
        }
    }
    let mut healed = entries[..cut_at].to_vec();
    let had_dangling = cut_at < entries.len();
    while let Some(last) = healed.last() {
        if is_tool_response_entry(last) || is_tool_call_entry(last) {
            healed.pop();
        } else {
            break;
        }
    }
    if had_dangling && healed.len() > 2 {
        if let Some(last) = healed.last() {
            if last.role == "user" && !is_tool_response_entry(last) {
                healed.pop();
            }
        }
    }
    let removed = entries.len().saturating_sub(healed.len());
    for (idx, e) in healed.iter_mut().enumerate() {
        e.seq = idx;
    }
    (healed, removed)
}

/// Normalize any legacy double-wrapped `<tool_response>` entries on disk (`role == "user"` with
/// `<|im_start|>` prefix, or `role == "raw"` carrying a trailing `<|im_start|>assistant` primer)
/// into clean single-wrapped `role: "raw"` entries. Returns `(updated_entries, migrated)`.
pub fn normalize_legacy_ledger_entries(
    entries: &[LedgerEntry],
    tok: &QwenBpeTokenizer,
) -> (Vec<LedgerEntry>, bool) {
    let mut out = entries.to_vec();
    let mut changed = false;
    for e in &mut out {
        let is_legacy_user_wrapped =
            e.role == "user" && e.content.trim_start().starts_with("<|im_start|>");
        let is_raw_with_trailing_assistant = e.role == "raw"
            && e.content.contains("<tool_response>")
            && e.content.contains("<|im_start|>assistant");
        if is_legacy_user_wrapped || is_raw_with_trailing_assistant {
            let norm = normalize_tool_response_chatml(&e.content);
            e.role = "raw".to_string();
            e.token_count = tok.encode(&norm, true).len();
            e.content = norm;
            changed = true;
        }
    }
    (out, changed)
}

/// Update `ledger_entries[0]` (`role == "raw"`) when the live system prompt / shared `WASIp2`
/// tool catalog has changed since the session was saved, preserving all conversation turns
/// (`seq=1..N`). Returns `(updated_entries, refreshed)`.
pub fn refresh_ledger_system_prompt(
    entries: &[LedgerEntry],
    current_system_prompt: &str,
    tok: &QwenBpeTokenizer,
) -> (Vec<LedgerEntry>, bool) {
    if let Some(first) = entries.first() {
        if first.role == "raw" && first.content != current_system_prompt {
            let mut updated = entries.to_vec();
            updated[0].content = current_system_prompt.to_string();
            updated[0].token_count = tok.encode(current_system_prompt, true).len();
            return (updated, true);
        }
    }
    (entries.to_vec(), false)
}

fn truncate_utf8_at(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut cut = max_bytes;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    &s[..cut]
}

fn format_folded_group_entries(
    folded_assistant_contents: &[&str],
    tok: &QwenBpeTokenizer,
) -> (LedgerEntry, LedgerEntry) {
    let step_count = folded_assistant_contents.len();
    let mut raw_traces: Vec<String> = Vec::new();
    let mut forged_wasm: Vec<String> = Vec::new();
    let mut invoked_wasm: Vec<String> = Vec::new();

    for content in folded_assistant_contents {
        let parsed = parse_assistant_output(content, false);
        for call in &parsed.tool_calls {
            let single = format_tool_trace(std::slice::from_ref(call));
            if !single.is_empty() {
                raw_traces.push(single);
            }
            record_wasm_breadcrumb(call, &mut forged_wasm, &mut invoked_wasm);
        }
    }

    // Deduplicate consecutive identical traces with `xN`
    let mut dedup_traces: Vec<String> = Vec::new();
    let mut idx = 0usize;
    while idx < raw_traces.len() {
        let cur = &raw_traces[idx];
        let mut run = 1usize;
        while idx + run < raw_traces.len() && &raw_traces[idx + run] == cur {
            run += 1;
        }
        if run > 1 {
            dedup_traces.push(format!("{cur} x{run}"));
        } else {
            dedup_traces.push(cur.clone());
        }
        idx += run;
    }

    let mut wasm_note = String::new();
    if !forged_wasm.is_empty() {
        wasm_note.push_str("; forged WASIp2: ");
        wasm_note.push_str(&forged_wasm.join(", "));
    }
    if !invoked_wasm.is_empty() {
        wasm_note.push_str("; invoked WASIp2: ");
        wasm_note.push_str(&invoked_wasm.join(", "));
    }

    let prefix = format!("[compacted {step_count} tool step(s): ");
    let suffix = format!("{wasm_note}]");
    let traces_joined = if dedup_traces.is_empty() {
        "tool calls".to_string()
    } else {
        dedup_traces.join(", ")
    };

    let assistant_text = if prefix.len() + traces_joined.len() + suffix.len() <= MAX_FOLDED_SUMMARY_BYTES {
        format!("{prefix}{traces_joined}{suffix}")
    } else {
        let budget = MAX_FOLDED_SUMMARY_BYTES
            .saturating_sub(prefix.len() + suffix.len() + 3);
        let clipped = truncate_utf8_at(&traces_joined, budget);
        let clipped_clean = clipped.trim_end_matches([',', ' ']);
        let candidate = format!("{prefix}{clipped_clean}...{suffix}");
        if candidate.len() <= MAX_FOLDED_SUMMARY_BYTES {
            candidate
        } else {
            format!(
                "{}]",
                truncate_utf8_at(&candidate, MAX_FOLDED_SUMMARY_BYTES - 1)
            )
        }
    };

    let user_text = format!(
        "[compacted tool context: {step_count} raw tool output(s) elided to save context; re-run code_outline or read_file if exact lines are needed]"
    );

    let assistant_entry = LedgerEntry {
        seq: 0,
        role: "assistant".into(),
        token_count: tok.encode(&assistant_text, false).len(),
        content: assistant_text,
    };
    let user_entry = LedgerEntry {
        seq: 0,
        role: "user".into(),
        token_count: tok.encode(&user_text, false).len(),
        content: user_text,
    };
    (assistant_entry, user_entry)
}

fn is_native_host_tool(name: &str) -> bool {
    matches!(
        name,
        "read_file"
            | "list_files"
            | "grep_files"
            | "edit_file"
            | "write_file"
            | "delete_file"
            | "run_cargo_test"
            | "list_wasm_tools"
            | "invoke_wasm_tool"
            | "forge_wasm_tool"
            | "run_wasm_check"
    )
}

fn record_wasm_breadcrumb(
    call: &ParsedToolCall,
    forged_wasm: &mut Vec<String>,
    invoked_wasm: &mut Vec<String>,
) {
    let name = call
        .input
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match call.name.as_str() {
        "forge_wasm_tool" => {
            if let Some(n) = name {
                if !forged_wasm.iter().any(|x| x == n) {
                    forged_wasm.push(n.to_string());
                }
            }
        }
        "invoke_wasm_tool" => {
            if let Some(n) = name {
                if !invoked_wasm.iter().any(|x| x == n) {
                    invoked_wasm.push(n.to_string());
                }
            }
        }
        other if !other.is_empty() && !is_native_host_tool(other) => {
            if !invoked_wasm.iter().any(|x| x == other) {
                invoked_wasm.push(other.to_string());
            }
        }
        _ => {}
    }
}

/// Deterministic structural compaction of a workspace ledger:
/// 1. Refreshes `seq=0` (`role: "raw"`) to `fresh_sys_prompt` (live `WasmToolStore` catalog).
/// 2. Refreshes `seq=1` (`role: "user"`) to `fresh_repo_context`.
/// 3. Heals any dangling `<tool_call>` entries and keeps every human user prompt and final
///    assistant synthesis verbatim.
/// 4. Keeps the last `keep_recent_tool_steps` `(assistant <tool_call>, <tool_response>)` pairs
///    verbatim (normalized to `role: "raw"` for `<tool_response>`), and folds consecutive older
///    tool pairs into a compact alternating assistant/user summary (`< 512` B per group) with
///    explicit `WASIp2` forge/invoke breadcrumbs.
/// 5. Re-indexes `seq = 0..N` and returns `(compacted_entries, folded_tool_steps)`.
pub fn compact_ledger_entries(
    entries: &[LedgerEntry],
    fresh_sys_prompt: &str,
    fresh_repo_context: &str,
    keep_recent_tool_steps: usize,
    tok: &QwenBpeTokenizer,
) -> (Vec<LedgerEntry>, usize) {
    let mut out = Vec::with_capacity(entries.len().min(32) + 2);
    out.push(LedgerEntry {
        seq: 0,
        role: "raw".into(),
        content: fresh_sys_prompt.to_string(),
        token_count: tok.encode(fresh_sys_prompt, true).len(),
    });
    out.push(LedgerEntry {
        seq: 1,
        role: "user".into(),
        content: fresh_repo_context.to_string(),
        token_count: tok.encode(fresh_repo_context, false).len(),
    });

    let (healed, _) = heal_dangling_tool_call_ledger(entries);
    if healed.len() <= 2 {
        return (out, 0);
    }
    let tail = &healed[2..];

    // Identify all paired `(assistant <tool_call>, <tool_response>)` steps in `tail`.
    let mut pair_starts: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i < tail.len() {
        if is_tool_call_entry(&tail[i]) && tail.get(i + 1).is_some_and(is_tool_response_entry) {
            pair_starts.push(i);
            i += 2;
        } else {
            i += 1;
        }
    }

    let fold_count = pair_starts.len().saturating_sub(keep_recent_tool_steps);
    let mut is_folded_pair_start = vec![false; tail.len()];
    let mut is_kept_pair_start = vec![false; tail.len()];
    for (p_idx, &start_idx) in pair_starts.iter().enumerate() {
        if p_idx < fold_count {
            is_folded_pair_start[start_idx] = true;
        } else {
            is_kept_pair_start[start_idx] = true;
        }
    }

    let mut folded_total = 0usize;
    let mut pending_folded: Vec<&str> = Vec::new();

    let mut flush_pending = |pending: &mut Vec<&str>, dest: &mut Vec<LedgerEntry>| {
        if pending.is_empty() {
            return;
        }
        let (a_ent, u_ent) = format_folded_group_entries(pending, tok);
        dest.push(a_ent);
        dest.push(u_ent);
        folded_total += pending.len();
        pending.clear();
    };

    let mut idx = 0usize;
    while idx < tail.len() {
        if is_folded_pair_start[idx] {
            pending_folded.push(tail[idx].content.as_str());
            idx += 2;
        } else if is_kept_pair_start[idx] {
            flush_pending(&mut pending_folded, &mut out);
            out.push(tail[idx].clone());
            // Normalize kept `<tool_response>` to `role: "raw"` single-wrapped ChatML.
            let norm = normalize_tool_response_chatml(&tail[idx + 1].content);
            let norm_toks = tok.encode(&norm, true).len();
            out.push(LedgerEntry {
                seq: 0,
                role: "raw".into(),
                content: norm,
                token_count: norm_toks,
            });
            idx += 2;
        } else {
            flush_pending(&mut pending_folded, &mut out);
            if is_tool_response_entry(&tail[idx]) {
                let norm = normalize_tool_response_chatml(&tail[idx].content);
                let norm_toks = tok.encode(&norm, true).len();
                out.push(LedgerEntry {
                    seq: 0,
                    role: "raw".into(),
                    content: norm,
                    token_count: norm_toks,
                });
            } else {
                out.push(tail[idx].clone());
            }
            idx += 1;
        }
    }
    flush_pending(&mut pending_folded, &mut out);

    for (seq_idx, e) in out.iter_mut().enumerate() {
        e.seq = seq_idx;
    }
    (out, folded_total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(seq: usize, role: &str, content: &str) -> LedgerEntry {
        LedgerEntry {
            seq,
            role: role.into(),
            content: content.into(),
            token_count: content.len() / 4,
        }
    }

    #[test]
    fn render_ledger_prompt_eliminates_double_wrap_for_legacy_and_raw_tool_responses() {
        let legacy = vec![
            mk(0, "raw", "<|im_start|>system\nSYS<|im_end|>\n"),
            mk(1, "user", "Workspace ctx"),
            mk(2, "user", "Check lib.rs"),
            mk(
                3,
                "assistant",
                "<tool_call>\n<function=read_file>\n<parameter=path>src/lib.rs</parameter>\n</function>\n</tool_call>",
            ),
            mk(
                4,
                "user",
                "<|im_start|>user\n<tool_response>\n[read_file]\nfn a(){}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ),
            mk(5, "assistant", "lib.rs defines fn a."),
        ];

        let rendered = render_ledger_prompt(&legacy);
        assert!(
            !rendered.contains("<|im_start|>user\n<|im_start|>user"),
            "double-wrapped user tag found:\n{rendered}"
        );
        assert!(
            !rendered.contains("<|im_start|>assistant\n<think>\n\n</think>\n\n<|im_start|>assistant"),
            "double-wrapped assistant tag found:\n{rendered}"
        );
        assert!(rendered.contains("<|im_start|>user\n<tool_response>\n[read_file]\nfn a(){}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\nlib.rs defines fn a.<|im_end|>\n"));

        // Raw normalized entry produces the exact same prompt!
        let mut normalized = legacy.clone();
        normalized[4] = mk(
            4,
            "raw",
            &normalize_tool_response_chatml(&legacy[4].content),
        );
        assert_eq!(render_ledger_prompt(&normalized), rendered);
    }

    #[test]
    fn heal_dangling_tool_call_recognizes_both_raw_and_user_tool_responses() {
        let entries = vec![
            mk(0, "raw", "<|im_start|>system\nSYS<|im_end|>\n"),
            mk(1, "user", "Workspace"),
            mk(2, "user", "Inspect"),
            mk(3, "assistant", "<tool_call><function=list_files></function></tool_call>"),
            mk(
                4,
                "raw",
                "<|im_start|>user\n<tool_response>\n[list_files]\nsrc/lib.rs\n</tool_response>\n<|im_end|>\n",
            ),
            mk(5, "assistant", "Done."),
            mk(6, "user", "Next Q"),
            mk(7, "assistant", "<tool_call><function=read_file><parameter=path>a</parameter></function></tool_call>"),
        ];
        let (healed, removed) = heal_dangling_tool_call_ledger(&entries);
        assert_eq!(removed, 2);
        assert_eq!(healed.len(), 6);
        assert_eq!(healed[5].content, "Done.");
    }

    #[test]
    fn active_gpu_branch_mem_mib_is_positive_and_monotonic() {
        let m0 = active_gpu_branch_mem_mib(1_024);
        let m1 = active_gpu_branch_mem_mib(39_411);
        assert!(m0 > 100.0, "expected >100 MiB (SSM+KV), got {m0}");
        assert!(m1 > m0 + 500.0, "expected 39K KV >> 1K KV: m0={m0}, m1={m1}");
    }

    #[test]
    fn auto_compact_threshold_defaults_are_expected() {
        // Only check pure defaults when env var is not explicitly set in test env
        if env::var_os("CRUCIBLE_AUTO_COMPACT_TOKENS").is_none() {
            assert_eq!(resolve_auto_compact_threshold(true), Some(49_152));
            assert_eq!(resolve_auto_compact_threshold(false), Some(12_288));
        }
    }
}
