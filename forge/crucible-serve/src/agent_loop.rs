//! Crucible V27 Thin Host Agent Executor (`< 1,000` LOC).
//!
//! Prompt construction (`init_session`), tool-output truncation/ChatML formatting
//! (`format_tool_response`), XML parsing, taint/immutable-path policy enforcement, and turn/rollback
//! state transitions (`decide_turn`) all execute inside `W^X` `WASIp2`
//! (`artifacts/agent-orchestrator.wasm`). This native module owns only workspace tools,
//! `bwrap` test execution, `CowStateApi` fork/rollback, and token decoding.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crucible_engine::decode::SeededSampler;
use crucible_engine::prefix_cache::{CowPrefixCache, ServerBranch, ServerEngine, ServerPools};
use crucible_engine::state_tree::CowStateApi;
use crucible_runtime::gguf::QwenBpeTokenizer;
use crucible_runtime::sandbox::Wasip2Sandbox;
use serde_json::{json, Value};

use crate::git_worktree::{
    git_worktree_rollback, git_worktree_rollback_verified, is_git_repo, GitWorktreeMeta,
};
use crate::protocol::ParsedToolCall;
use crate::sandbox_exec::{
    is_immutable_rel_path, read_workspace_file_nofollow, resolve_workspace_path_no_symlinks,
    run_contained_cargo_test, write_workspace_file_nofollow, WorkspaceSnapshot,
    DEFAULT_IMMUTABLE_PATHS,
};
use crate::wasm_orchestrator::{CandidateStrategy, OrchestratorDecision, WasmTurnOrchestrator};

/// Fail-closed workspace rollback helper: verifies git worktree metadata (when present), rolls back
/// files cleanly, and marks `git_wt` poisoned on any failure so callers abort and refuse promotion.
pub fn fail_closed_workspace_rollback(
    workspace_root: &Path,
    git_wt: Option<&mut GitWorktreeMeta>,
    snap: Option<&WorkspaceSnapshot>,
) -> Result<(), String> {
    if let Some(meta) = git_wt {
        if let Err(e) = git_worktree_rollback_verified(meta) {
            meta.poisoned = true;
            return Err(format!("RollbackFailed (worktree poisoned): {e}"));
        }
        return Ok(());
    }
    if is_git_repo(workspace_root) {
        return git_worktree_rollback(workspace_root)
            .map_err(|e| format!("RollbackFailed (git rollback failed): {e}"));
    }
    if let Some(s) = snap {
        return s
            .restore_to(workspace_root)
            .map_err(|e| format!("RollbackFailed (snapshot restore failed): {e}"));
    }
    Err("RollbackFailed: no verified git worktree or baseline WorkspaceSnapshot available".into())
}

pub const EOS_IM_END: u32 = 248046;
pub const EOS_ENDOFTEXT: u32 = 248044;

/// Recursively list relative file paths under `workspace_root`, skipping `target/` and `.git/`.
pub fn list_workspace_files(workspace_root: &Path) -> Result<Vec<String>, String> {
    let root_canon = fs::canonicalize(workspace_root)
        .map_err(|e| format!("canonicalize workspace {}: {e}", workspace_root.display()))?;
    let mut out = Vec::new();
    let mut stack = vec![root_canon.clone()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?.flatten() {
            let path = entry.path();
            let name_s = entry.file_name().to_string_lossy().into_owned();
            if name_s == "target" || name_s == ".git" || name_s.starts_with('.') {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                if let Ok(rel) = path.strip_prefix(&root_canon) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Search workspace text files for substring `pattern`, returning up to `40` bounded hits.
pub fn grep_workspace_files(workspace_root: &Path, pattern: &str) -> Result<String, String> {
    let pat = pattern.trim();
    if pat.is_empty() {
        return Err("empty grep pattern".into());
    }
    let mut hits = Vec::new();
    for rel in list_workspace_files(workspace_root)? {
        let fp = resolve_workspace_path(workspace_root, &rel)?;
        if fs::metadata(&fp).map(|m| m.len() > 256 * 1024).unwrap_or(true) {
            continue;
        }
        let Ok(content) = fs::read_to_string(&fp) else { continue };
        for (idx, line) in content.lines().enumerate() {
            if line.contains(pat) {
                let snippet: String = line.trim().chars().take(160).collect();
                hits.push(format!("{rel}:{}: {snippet}", idx + 1));
                if hits.len() >= 40 {
                    hits.push("... (truncated at 40 matches)".into());
                    return Ok(hits.join("\n"));
                }
            }
        }
    }
    Ok(if hits.is_empty() { format!("No matches for '{pat}'.") } else { hits.join("\n") })
}

/// Resolve `rel` strictly inside `workspace_root`, rejecting absolute paths, `..`, and symlinks.
pub fn resolve_workspace_path(workspace_root: &Path, rel: &str) -> Result<PathBuf, String> {
    resolve_workspace_path_no_symlinks(workspace_root, rel)
}

/// Read a 1-indexed line range `[start_line..=end_line]` (`O_NOFOLLOW`, capped at `200` lines).
pub fn read_workspace_file_ranged(
    workspace_root: &Path,
    rel: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<String, String> {
    const MAX_LINES: usize = 200;
    let s = read_workspace_file_nofollow(workspace_root, rel)?;
    let lines: Vec<&str> = s.lines().collect();
    let total = lines.len();
    if total == 0 {
        return Ok(format!("[{rel}: lines 0..0 of 0 (empty file)]"));
    }
    let start = start_line.unwrap_or(1).max(1);
    if start > total {
        return Ok(format!("[{rel}: requested start_line={start} exceeds total {total} lines]"));
    }
    let end = end_line.unwrap_or(start + MAX_LINES - 1).max(start).min(start + MAX_LINES - 1).min(total);
    let body = lines[(start - 1)..end].join("\n");
    if end < total {
        Ok(format!(
            "[{rel}: lines {start}..{end} of {total}]\n{body}\n[truncated; pass start_line={} end_line={} to read more]",
            end + 1, (end + MAX_LINES).min(total)
        ))
    } else {
        Ok(format!("[{rel}: lines {start}..{end} of {total}]\n{body}"))
    }
}

#[derive(Debug, Clone)]
pub struct CargoTestResult {
    pub exit_code: i32,
    pub passed: usize,
    pub failed: usize,
    pub duration_ms: f64,
    pub summary: String,
}

/// Run `cargo test --offline` inside unprivileged `bwrap` with read-only `immutable_rel_paths`.
pub fn run_workspace_cargo_test_with_opts(
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    timeout_secs: u64,
) -> Result<CargoTestResult, String> {
    let out = run_contained_cargo_test(workspace_root, immutable_rel_paths, extra_cargo_args, timeout_secs)?;
    let mut summary = format!(
        "exit_code={} passed={} failed={} ({:.0} ms, bwrap=isolated)\n",
        out.exit_code, out.passed, out.failed, out.wall_ms
    );
    const MAX_CHARS: usize = 2400;
    if out.output.chars().count() > MAX_CHARS {
        let tail: String = out.output.chars().rev().take(MAX_CHARS).collect::<String>().chars().rev().collect();
        summary.push_str(&tail);
    } else {
        summary.push_str(&out.output);
    }
    Ok(CargoTestResult {
        exit_code: out.exit_code,
        passed: out.passed,
        failed: out.failed,
        duration_ms: out.wall_ms,
        summary,
    })
}

/// Run `cargo test --offline` inside `bwrap` with default immutable paths and `60 s` timeout.
pub fn run_workspace_cargo_test(workspace_root: &Path) -> Result<CargoTestResult, String> {
    let imm: Vec<String> = DEFAULT_IMMUTABLE_PATHS.iter().map(|s| s.to_string()).collect();
    run_workspace_cargo_test_with_opts(workspace_root, &imm, &[], 60)
}

#[derive(Debug, Clone)]
pub struct AgentTurnMetrics {
    pub turn: usize,
    pub prompt_tokens: usize,
    pub prefix_hit_tokens: usize,
    pub delta_tokens: usize,
    pub cow_fork_us: f64,
    pub ttft_ms: f64,
    pub output_tokens: usize,
    pub decode_tps: f64,
    pub mtp_drafts: u64,
    pub mtp_accepted: u64,
    pub tool_calls: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct AgentRunOutcome {
    pub solved: bool,
    pub final_test: Option<CargoTestResult>,
    pub turns: Vec<AgentTurnMetrics>,
    pub final_assistant_text: String,
    pub transcript_messages: Vec<Value>,
    pub wasm_check_output: Option<String>,
    pub edited_files: Vec<String>,
    pub total_wall_ms: f64,
    pub total_mtp_drafts: u64,
    pub total_mtp_accepted: u64,
}

#[derive(Debug, Clone)]
pub struct CowCandidateResult {
    pub candidate_idx: usize,
    pub strategy_name: String,
    pub fork_us: f64,
    pub delta_prefill_tokens: usize,
    pub turns: usize,
    pub edited_files: Vec<String>,
    pub heldout_passed: bool,
    pub test_passed: usize,
    pub test_failed: usize,
    pub wall_ms: f64,
    pub assistant_summary: String,
    pub transcript_messages: Vec<Value>,
}

#[derive(Debug, Clone)]
pub struct CowBranchRaceOutcome {
    pub task_id: String,
    pub parent_prompt_tokens: usize,
    pub parent_prefill_ms: f64,
    pub explore_turns: usize,
    pub cow_fork_total_us: f64,
    pub prefill_tokens_saved: usize,
    pub linear_solved: bool,
    pub race_solved: bool,
    pub winning_candidate: Option<usize>,
    pub candidates: Vec<CowCandidateResult>,
    pub final_test: Option<CargoTestResult>,
    pub edited_files: Vec<String>,
    pub slabs_before: (usize, usize),
    pub slabs_after: (usize, usize),
    pub total_wall_ms: f64,
}

fn parse_optional_usize(v: Option<&Value>) -> Option<usize> {
    let val = v?;
    val.as_u64()
        .map(|n| n as usize)
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<usize>().ok()))
}

fn append_turn_tail_tokens(
    tok: &QwenBpeTokenizer,
    out_toks: &[u32],
    committed_out: &[u32],
    next_chatml_block: &str,
) -> Vec<u32> {
    let mut tail = Vec::new();
    let committed_has_eos = committed_out.last().copied() == Some(EOS_IM_END);
    if !committed_has_eos {
        if out_toks.len() > committed_out.len() {
            tail.extend_from_slice(&out_toks[committed_out.len()..]);
        }
        tail.push(EOS_IM_END);
    }
    tail.extend(tok.encode(&format!("\n{next_chatml_block}"), true));
    tail
}

fn decode_turn_k2<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    branch: &mut ServerBranch,
    first_tok: u32,
    max_tokens: usize,
) -> Result<(Vec<u32>, Vec<u32>, u64, u64), String> {
    let mut out_toks = Vec::with_capacity(max_tokens.min(512));
    let mut committed_toks = Vec::with_capacity(max_tokens.min(512));
    let mut cur = first_tok;
    let mut last_res_slot = 0usize;
    let mut drafts = 0u64;
    let mut accepted = 0u64;
    if cur == EOS_IM_END || cur == EOS_ENDOFTEXT {
        return Ok((out_toks, committed_toks, drafts, accepted));
    }
    out_toks.push(cur);
    while out_toks.len() < max_tokens {
        let trunk_pos = branch.tokens_committed().saturating_sub(1);
        let d = engine.run_mtp_draft(cur, last_res_slot, trunk_pos, pools, branch)?;
        drafts += 1;
        let (k2, mut mid) = engine.forward_k2_with_mid(cur, d.draft_token, pools, branch)?;
        if k2.target_1 == d.draft_token {
            accepted += 1;
            mid.release(pools);
            committed_toks.push(cur);
            committed_toks.push(d.draft_token);
            if k2.target_1 == EOS_IM_END || k2.target_1 == EOS_ENDOFTEXT {
                break;
            }
            out_toks.push(k2.target_1);
            if out_toks.len() >= max_tokens {
                break;
            }
            if k2.bonus_2 == EOS_IM_END || k2.bonus_2 == EOS_ENDOFTEXT {
                break;
            }
            out_toks.push(k2.bonus_2);
            cur = k2.bonus_2;
            last_res_slot = 1;
        } else {
            branch.release(pools);
            *branch = mid;
            committed_toks.push(cur);
            if k2.target_1 == EOS_IM_END || k2.target_1 == EOS_ENDOFTEXT {
                break;
            }
            out_toks.push(k2.target_1);
            cur = k2.target_1;
            last_res_slot = 0;
        }
    }
    Ok((out_toks, committed_toks, drafts, accepted))
}

fn decode_turn_sampled<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    branch: &mut ServerBranch,
    first_logits: &[f32],
    sampler: &mut SeededSampler,
    max_tokens: usize,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut out_toks = Vec::with_capacity(max_tokens.min(512));
    let mut committed_toks = Vec::with_capacity(max_tokens.min(512));
    let mut cur = sampler.sample_logits(first_logits);
    if cur == EOS_IM_END || cur == EOS_ENDOFTEXT {
        return Ok((out_toks, committed_toks));
    }
    out_toks.push(cur);
    while out_toks.len() < max_tokens {
        let (_, lo_opt) = engine.forward_token_with_logits(cur, true, true, pools, branch)?;
        committed_toks.push(cur);
        let logits = lo_opt.ok_or("missing logits for seeded sampling")?;
        let next_t = sampler.sample_logits(&logits);
        if next_t == EOS_IM_END || next_t == EOS_ENDOFTEXT {
            break;
        }
        out_toks.push(next_t);
        cur = next_t;
    }
    Ok((out_toks, committed_toks))
}

struct ToolExecCtx<'a> {
    workspace_root: &'a Path,
    immutable_paths: &'a [String],
    extra_cargo_args: &'a [&'a str],
    wasm_tool: Option<&'a Wasip2Sandbox>,
    cargo_timeout_secs: u64,
}

#[derive(Default)]
struct ToolExecOutcome {
    output: String,
    edited_path: Option<String>,
    edit_failed: bool,
    cargo_test: Option<CargoTestResult>,
    wasm_output: Option<String>,
}

impl ToolExecOutcome {
    fn msg(output: String) -> Self {
        Self { output, ..Self::default() }
    }
    fn edit_err(output: String) -> Self {
        Self { output, edit_failed: true, ..Self::default() }
    }
}

fn execute_host_tool(tc: &ParsedToolCall, ctx: &ToolExecCtx<'_>) -> ToolExecOutcome {
    let str_arg = |k: &str| tc.input.get(k).and_then(Value::as_str).unwrap_or("");
    match tc.name.as_str() {
        "list_files" => ToolExecOutcome::msg(
            list_workspace_files(ctx.workspace_root)
                .map(|f| f.join("\n"))
                .unwrap_or_else(|e| format!("ERROR: {e}")),
        ),
        "grep_files" => ToolExecOutcome::msg(
            grep_workspace_files(ctx.workspace_root, str_arg("pattern"))
                .unwrap_or_else(|e| format!("ERROR: {e}")),
        ),
        "read_file" => ToolExecOutcome::msg(
            read_workspace_file_ranged(
                ctx.workspace_root,
                str_arg("path"),
                parse_optional_usize(tc.input.get("start_line")),
                parse_optional_usize(tc.input.get("end_line")),
            )
            .unwrap_or_else(|e| format!("ERROR: {e}")),
        ),
        "edit_file" => {
            let (rel, old_text, new_text) = (str_arg("path"), str_arg("old_text"), str_arg("new_text"));
            if is_immutable_rel_path(rel, ctx.immutable_paths) {
                return ToolExecOutcome::edit_err(format!("ERROR: ImmutablePathDenied: '{rel}' is read-only"));
            }
            let cur = match read_workspace_file_nofollow(ctx.workspace_root, rel) {
                Ok(s) => s,
                Err(e) => return ToolExecOutcome::edit_err(format!("ERROR: read {rel}: {e}")),
            };
            if old_text.is_empty() || !cur.contains(old_text) {
                return ToolExecOutcome::edit_err(format!(
                    "ERROR: old_text not found verbatim in '{rel}'; re-read target lines with read_file."
                ));
            }
            let updated = cur.replacen(old_text, new_text, 1);
            match write_workspace_file_nofollow(ctx.workspace_root, rel, updated.as_bytes(), ctx.immutable_paths) {
                Ok(()) => ToolExecOutcome {
                    output: format!("OK: updated {rel}"),
                    edited_path: Some(rel.to_string()),
                    ..ToolExecOutcome::default()
                },
                Err(e) => ToolExecOutcome::edit_err(format!("ERROR: write {rel}: {e}")),
            }
        }
        "run_cargo_test" => match run_workspace_cargo_test_with_opts(
            ctx.workspace_root,
            ctx.immutable_paths,
            ctx.extra_cargo_args,
            ctx.cargo_timeout_secs,
        ) {
            Ok(res) => ToolExecOutcome {
                output: res.summary.clone(),
                cargo_test: Some(res),
                ..ToolExecOutcome::default()
            },
            Err(e) => ToolExecOutcome::msg(format!("ERROR: run_cargo_test: {e}")),
        },
        "run_wasm_check" => match ctx.wasm_tool {
            Some(sb) => match sb.run_tool("statement-parse", &["--format", "csv"], str_arg("csv").as_bytes()) {
                Ok(r) if r.ok => {
                    let s = r.stdout.trim().to_string();
                    ToolExecOutcome { output: s.clone(), wasm_output: Some(s), ..ToolExecOutcome::default() }
                }
                Ok(r) => ToolExecOutcome::msg(format!("ERROR: wasm trap={:?} stderr={}", r.trap, r.stderr)),
                Err(e) => ToolExecOutcome::msg(format!("ERROR: wasm exec: {e}")),
            },
            None => ToolExecOutcome::msg("ERROR: run_wasm_check unavailable".into()),
        },
        other => ToolExecOutcome::msg(format!("ERROR: unknown tool '{other}'")),
    }
}

struct LoopRunResult {
    turns: Vec<AgentTurnMetrics>,
    solved: bool,
    final_test: Option<CargoTestResult>,
    edited_files: Vec<String>,
    wasm_check_output: Option<String>,
    final_assistant_text: String,
    transcript_messages: Vec<Value>,
    rejected_transcripts: Vec<Vec<Value>>,
    rollback_retry_count: usize,
    total_mtp_drafts: u64,
    total_mtp_accepted: u64,
    delta_prefill_tokens: usize,
    resume_pending_ids: Vec<u32>,
}

/// Unified `WASIp2`-driven turn loop executing `decide_turn`, `format_tool_response`, and
/// `RequestRollbackAndRetry` CoW rollback on a single live `ServerBranch`.
#[allow(clippy::too_many_arguments)]
fn run_wasip2_turn_loop<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    orchestrator: &WasmTurnOrchestrator,
    branch: &mut ServerBranch,
    initial_delta_ids: &[u32],
    initial_transcript: Vec<Value>,
    ctx: &ToolExecCtx<'_>,
    strategy: &CandidateStrategy,
    max_turns: usize,
    max_tokens_per_turn: usize,
    stop_before_first_edit: bool,
) -> Result<LoopRunResult, String> {
    let mut transcript = initial_transcript;
    let mut rejected_transcripts: Vec<Vec<Value>> = Vec::new();
    let mut rollback_retry_count = 0usize;
    let mut turns_metrics = Vec::new();
    let mut edited_files: Vec<String> = Vec::new();
    let mut final_test: Option<CargoTestResult> = None;
    let mut wasm_check_output: Option<String> = None;
    let mut final_assistant_text = String::new();
    let mut total_mtp_drafts = 0u64;
    let mut total_mtp_accepted = 0u64;
    let mut delta_prefill_tokens = 0usize;

    let mut sampler = if strategy.temperature > 0.0 {
        Some(SeededSampler::new(
            strategy.temperature,
            strategy.top_p,
            strategy.seed,
        ))
    } else {
        None
    };

    let mut pending_ids = initial_delta_ids.to_vec();
    let asst_hdr_ids = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    let mut test_passed = false;
    let mut edit_error_streak = 0usize;
    let mut last_edit_regressed = false;
    let mut best_failed_count: Option<usize> = None;
    let mut last_good_snap: Option<WorkspaceSnapshot> = None;
    let mut last_good_branch: Option<ServerBranch> = None;
    let mut last_good_transcript_len: Option<usize> = None;

    for turn_idx in 1..=max_turns {
        if stop_before_first_edit
            && pending_ids.len() > asst_hdr_ids.len()
            && pending_ids.ends_with(&asst_hdr_ids)
        {
            let split = pending_ids.len() - asst_hdr_ids.len();
            let _ = engine.prefill_tokens_batched(&pending_ids[..split], false, false, pools, branch)?;
            delta_prefill_tokens += split;
            pending_ids = asst_hdr_ids.clone();
        }
        let mut pre_turn_fork = if stop_before_first_edit {
            Some(engine.cow_fork(branch, pools))
        } else {
            None
        };

        let t_turn = Instant::now();
        let need_logits = sampler.is_some();
        let prompt_before = branch.tokens_committed();
        let delta_len = pending_ids.len();
        delta_prefill_tokens += delta_len;
        let (st, first_logits_opt) =
            engine.prefill_tokens_batched(&pending_ids, true, need_logits, pools, branch)?;
        let ttft_ms = t_turn.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let (out_toks, committed_toks, drafts, accepted) = if let Some(ref mut smp) = sampler {
            let logits = first_logits_opt
                .as_deref()
                .ok_or("missing logits for seeded sampling")?;
            let (o, c) = decode_turn_sampled(engine, pools, branch, logits, smp, max_tokens_per_turn)?;
            (o, c, 0, 0)
        } else {
            decode_turn_k2(engine, pools, branch, st.next_token, max_tokens_per_turn)?
        };
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
        total_mtp_drafts += drafts;
        total_mtp_accepted += accepted;
        let raw_text = tok.decode(&out_toks);

        // Route EVERY assistant turn through W^X WASIp2 (`artifacts/agent-orchestrator.wasm`)
        let (decision, _) = orchestrator.decide_turn(
            &raw_text,
            "Clean",
            ctx.immutable_paths,
            turn_idx,
            max_turns,
            test_passed,
            edit_error_streak,
            last_edit_regressed,
        )?;
        last_edit_regressed = false;

        let should_stop_explore = stop_before_first_edit
            && match &decision {
                OrchestratorDecision::ExecuteToolCalls { tool_calls, .. } => {
                    tool_calls.iter().any(|c| c.name == "edit_file")
                }
                OrchestratorDecision::ContinueWithFeedback { .. }
                | OrchestratorDecision::FinishSummary { .. }
                | OrchestratorDecision::AbortBudget { .. } => true,
                _ => false,
            };
        if should_stop_explore {
            if let Some(prev) = pre_turn_fork.take() {
                engine.cow_rollback(branch, pools);
                *branch = prev;
            }
            break;
        }
        if let Some(mut prev) = pre_turn_fork.take() {
            engine.cow_rollback(&mut prev, pools);
        }

        match decision {
            OrchestratorDecision::ExecuteToolCalls { thinking, text, tool_calls } => {
                let has_edit = tool_calls.iter().any(|c| c.name == "edit_file");
                if has_edit {
                    if let Some(mut old_b) = last_good_branch.take() {
                        engine.cow_rollback(&mut old_b, pools);
                    }
                    last_good_snap = WorkspaceSnapshot::capture(ctx.workspace_root).ok();
                    last_good_branch = Some(engine.cow_fork(branch, pools));
                    last_good_transcript_len = Some(transcript.len());
                }

                let tc_names: Vec<String> = tool_calls.iter().map(|c| c.name.clone()).collect();
                let tc_json: Vec<Value> = tool_calls
                    .iter()
                    .map(|c| json!({"id": c.id, "name": c.name, "arguments": c.input.to_string()}))
                    .collect();
                let reasoning = thinking
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("Turn {turn_idx} via WASIp2 ({}): {}", strategy.name, tc_names.join(", ")));
                transcript.push(json!({"role": "assistant", "content": text, "reasoning": reasoning, "tool_calls": tc_json}));

                let mut raw_outputs: Vec<(String, String)> = Vec::with_capacity(tool_calls.len());
                let mut any_edit_failed = false;
                for tc in &tool_calls {
                    let res = execute_host_tool(tc, ctx);
                    if let Some(ep) = res.edited_path {
                        if !edited_files.contains(&ep) {
                            edited_files.push(ep);
                        }
                    }
                    any_edit_failed |= res.edit_failed;
                    if let Some(w) = res.wasm_output {
                        wasm_check_output = Some(w);
                    }
                    if let Some(ct) = res.cargo_test {
                        test_passed = ct.exit_code == 0 && ct.failed == 0;
                        if let Some(prev_f) = best_failed_count {
                            if !edited_files.is_empty()
                                && (ct.failed > prev_f || (ct.exit_code != 0 && ct.passed == 0 && ct.failed == 0))
                            {
                                last_edit_regressed = true;
                            }
                        }
                        if ct.passed > 0 || ct.failed > 0 {
                            best_failed_count = Some(best_failed_count.map_or(ct.failed, |b| b.min(ct.failed)));
                        }
                        final_test = Some(ct);
                    }
                    transcript.push(json!({"role": "tool", "tool_call_id": tc.id, "content": res.output}));
                    raw_outputs.push((tc.name.clone(), res.output));
                }
                if any_edit_failed {
                    edit_error_streak += 1;
                } else if has_edit {
                    edit_error_streak = 0;
                }

                turns_metrics.push(AgentTurnMetrics {
                    turn: turn_idx,
                    prompt_tokens: prompt_before + delta_len,
                    prefix_hit_tokens: prompt_before,
                    delta_tokens: delta_len,
                    cow_fork_us: 0.0,
                    ttft_ms,
                    output_tokens: out_toks.len(),
                    decode_tps: (out_toks.len() as f64) / dec_s,
                    mtp_drafts: drafts,
                    mtp_accepted: accepted,
                    tool_calls: tc_names,
                });

                if !stop_before_first_edit && test_passed && !edited_files.is_empty() {
                    final_assistant_text = format!(
                        "Patched {:?}; cargo test passed ({} passed, 0 failed).",
                        edited_files,
                        final_test.as_ref().map(|t| t.passed).unwrap_or(0)
                    );
                    transcript.push(json!({"role": "assistant", "content": final_assistant_text}));
                    break;
                }

                let pairs: Vec<(&str, &str)> = raw_outputs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                let (fmt, _) = orchestrator.format_tool_response(&pairs, 8192)?;
                pending_ids = append_turn_tail_tokens(tok, &out_toks, &committed_toks, &fmt.chatml_turn);
            }
            OrchestratorDecision::RequestRollbackAndRetry { reason, feedback_prompt, .. } => {
                rollback_retry_count += 1;
                let mut rej = transcript.clone();
                rej.push(json!({"role": "assistant", "content": format!("Speculative edit regressed tests ({reason}); rolled back via WASIp2 RequestRollbackAndRetry.")}));
                rejected_transcripts.push(rej);
                if let Err(rb_err) = fail_closed_workspace_rollback(
                    ctx.workspace_root,
                    None,
                    last_good_snap.as_ref(),
                ) {
                    if let Some(mut old_b) = last_good_branch.take() {
                        engine.cow_rollback(&mut old_b, pools);
                    }
                    return Err(format!(
                        "AbortRollbackDiverged ({reason}): {rb_err}; aborting generation and refusing promote"
                    ));
                }
                if let Some(good_br) = last_good_branch.take() {
                    engine.cow_rollback(branch, pools);
                    *branch = good_br;
                }
                if let Some(tlen) = last_good_transcript_len.take() {
                    transcript.truncate(tlen);
                }
                edited_files.clear();
                edit_error_streak = 0;
                transcript.push(json!({"role": "user", "content": format!("Rollback applied ({reason}): workspace and CoW branch restored. Re-read target lines and apply a minimal fix.")}));
                let mut rb_ids = vec![EOS_IM_END];
                rb_ids.extend(tok.encode(&format!("\n{feedback_prompt}"), true));
                pending_ids = rb_ids;
            }
            OrchestratorDecision::DenyPolicy { reason, detail } => {
                let msg = format!("POLICY_DENIED ({reason}): {detail}");
                let (fmt, _) = orchestrator.format_tool_response(&[("policy", &msg)], 8192)?;
                pending_ids = append_turn_tail_tokens(tok, &out_toks, &committed_toks, &fmt.chatml_turn);
            }
            OrchestratorDecision::ContinueWithFeedback { text, feedback_prompt, .. } => {
                if !text.is_empty() {
                    final_assistant_text = text;
                }
                pending_ids = append_turn_tail_tokens(tok, &out_toks, &committed_toks, &feedback_prompt);
            }
            OrchestratorDecision::FinishSummary { text, .. } | OrchestratorDecision::AbortBudget { text, .. } => {
                final_assistant_text = if text.is_empty() { raw_text } else { text };
                transcript.push(json!({"role": "assistant", "content": final_assistant_text}));
                break;
            }
        }
    }

    if stop_before_first_edit
        && pending_ids.len() > asst_hdr_ids.len()
        && pending_ids.ends_with(&asst_hdr_ids)
    {
        let split = pending_ids.len() - asst_hdr_ids.len();
        let _ = engine.prefill_tokens_batched(&pending_ids[..split], false, false, pools, branch)?;
        delta_prefill_tokens += split;
        pending_ids = asst_hdr_ids;
    }

    if let Some(mut old_b) = last_good_branch.take() {
        engine.cow_rollback(&mut old_b, pools);
    }

    Ok(LoopRunResult {
        turns: turns_metrics,
        solved: test_passed,
        final_test,
        edited_files,
        wasm_check_output,
        final_assistant_text,
        transcript_messages: transcript,
        rejected_transcripts,
        rollback_retry_count,
        total_mtp_drafts,
        total_mtp_accepted,
        delta_prefill_tokens,
        resume_pending_ids: pending_ids,
    })
}

fn default_greedy_strategy(strategies: &[CandidateStrategy]) -> CandidateStrategy {
    strategies.first().cloned().unwrap_or(CandidateStrategy {
        name: "c0_greedy".into(),
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        nudge: String::new(),
    })
}

fn finish_agent_outcome(res: LoopRunResult, post_test: Option<CargoTestResult>, t_total: Instant) -> AgentRunOutcome {
    let solved = post_test.as_ref().map(|t| t.exit_code == 0 && t.failed == 0).unwrap_or(res.solved);
    AgentRunOutcome {
        solved, final_test: post_test.or(res.final_test), turns: res.turns,
        final_assistant_text: res.final_assistant_text, transcript_messages: res.transcript_messages,
        wasm_check_output: res.wasm_check_output, edited_files: res.edited_files,
        total_wall_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        total_mtp_drafts: res.total_mtp_drafts, total_mtp_accepted: res.total_mtp_accepted,
    }
}

/// Execute Crucible's single-branch `WASIp2`-orchestrated native Rust engineering loop.
#[allow(clippy::too_many_arguments)]
pub fn run_native_agent_task<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>, pools: &mut ServerPools<'c0, 'c1>,
    _prefix_cache: &mut CowPrefixCache, tok: &QwenBpeTokenizer, workspace_root: &Path,
    task_prompt: &str, wasm_tool_path: Option<&Path>, max_turns: usize,
    max_tokens_per_turn: usize, _max_seq_len: usize,
) -> Result<AgentRunOutcome, String> {
    let t_total = Instant::now();
    let orchestrator = WasmTurnOrchestrator::load_default()?;
    let wasm_sandbox = if let Some(wp) = wasm_tool_path {
        let sb = Wasip2Sandbox::new()?;
        let _ = sb.load_component_file("statement-parse", wp)?;
        Some(sb)
    } else {
        None
    };
    let (init, _) = orchestrator.init_session(task_prompt, "")?;
    let init_ids = tok.encode(&init.initial_prompt, true);
    let init_transcript = vec![
        json!({"role": "system", "content": init.system_prompt.trim()}),
        json!({"role": "user", "content": task_prompt.trim()}),
    ];
    let imm: Vec<String> = DEFAULT_IMMUTABLE_PATHS.iter().map(|s| s.to_string()).collect();
    let ctx = ToolExecCtx { workspace_root, immutable_paths: &imm, extra_cargo_args: &[], wasm_tool: wasm_sandbox.as_ref(), cargo_timeout_secs: 120 };
    let strat = default_greedy_strategy(&init.strategies);
    let mut branch = engine.cow_new_branch(pools)?;
    let res = run_wasip2_turn_loop(engine, pools, tok, &orchestrator, &mut branch, &init_ids, init_transcript, &ctx, &strat, max_turns, max_tokens_per_turn, false)?;
    engine.cow_rollback(&mut branch, pools);
    Ok(finish_agent_outcome(res, run_workspace_cargo_test(workspace_root).ok(), t_total))
}

/// Continue an existing restored `ServerBranch` inside the `WASIp2` turn loop (used after live
/// `RequestRollbackAndRetry` CoW + `git worktree` rollback recovery).
#[allow(clippy::too_many_arguments)]
pub fn continue_branch_wasip2_recovery<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>, pools: &mut ServerPools<'c0, 'c1>, tok: &QwenBpeTokenizer,
    orchestrator: &WasmTurnOrchestrator, branch: &mut ServerBranch, delta_ids: &[u32],
    initial_transcript: Vec<Value>, workspace_root: &Path, immutable_rel_paths: &[String],
    extra_cargo_args: &[&str], max_turns: usize, max_tokens_per_turn: usize,
) -> Result<AgentRunOutcome, String> {
    let t_total = Instant::now();
    let ctx = ToolExecCtx { workspace_root, immutable_paths: immutable_rel_paths, extra_cargo_args, wasm_tool: None, cargo_timeout_secs: 120 };
    let strat = default_greedy_strategy(&[]);
    let res = run_wasip2_turn_loop(engine, pools, tok, orchestrator, branch, delta_ids, initial_transcript, &ctx, &strat, max_turns, max_tokens_per_turn, false)?;
    let post = run_workspace_cargo_test_with_opts(workspace_root, immutable_rel_paths, extra_cargo_args, 120).ok();
    Ok(finish_agent_outcome(res, post, t_total))
}

/// Unified `WASIp2`-orchestrated Seeded `K = 3` `O(1)` CoW Branch Racing.
#[allow(clippy::too_many_arguments)]
pub fn run_cow_branch_race<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    orchestrator: &WasmTurnOrchestrator,
    task_id: &str,
    workspace_root: &Path,
    task_prompt: &str,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    max_explore_turns: usize,
    max_candidate_turns: usize,
    max_tokens_per_turn: usize,
) -> Result<CowBranchRaceOutcome, String> {
    let t_total = Instant::now();
    let slabs_before = engine.cow_live_slabs(pools);
    let baseline_snap = WorkspaceSnapshot::capture(workspace_root)?;

    let (init, _) = orchestrator.init_session(task_prompt, "")?;
    let init_ids = tok.encode(&init.initial_prompt, true);
    let init_transcript = vec![
        json!({"role": "system", "content": init.system_prompt.trim()}),
        json!({"role": "user", "content": task_prompt.trim()}),
    ];
    let explore_ctx = ToolExecCtx {
        workspace_root,
        immutable_paths: immutable_rel_paths,
        extra_cargo_args,
        wasm_tool: None,
        cargo_timeout_secs: 120,
    };
    let explore_strat = default_greedy_strategy(&init.strategies);

    let t_parent = Instant::now();
    let mut parent_branch = engine.cow_new_branch(pools)?;
    let explore_res = run_wasip2_turn_loop(
        engine, pools, tok, orchestrator, &mut parent_branch, &init_ids, init_transcript,
        &explore_ctx, &explore_strat, max_explore_turns, max_tokens_per_turn, true,
    )?;
    let parent_prefill_ms = t_parent.elapsed().as_secs_f64() * 1000.0;
    let parent_prompt_tokens = parent_branch.tokens_committed();
    let explore_turns = explore_res.turns.len();
    baseline_snap.restore_to(workspace_root)?;

    let strategies = if init.strategies.len() >= 3 {
        init.strategies[..3].to_vec()
    } else {
        vec![explore_strat]
    };
    let mut candidates = Vec::with_capacity(strategies.len());
    let mut winning_candidate: Option<usize> = None;
    let mut winning_snap: Option<WorkspaceSnapshot> = None;
    let mut final_test: Option<CargoTestResult> = None;
    let mut cow_fork_total_us = 0.0f64;

    for (cand_idx, strat) in strategies.iter().enumerate() {
        let cand_dir = std::env::temp_dir().join(format!("crucible-race-{task_id}-c{cand_idx}-{}", std::process::id()));
        baseline_snap.materialize_into(&cand_dir)?;
        if workspace_root.join("target").is_dir() {
            let _ = std::process::Command::new("cp")
                .args(["-a", "--reflink=auto"])
                .arg(workspace_root.join("target"))
                .arg(cand_dir.join("target"))
                .status();
        }

        let t_f = Instant::now();
        let mut cand_branch = engine.cow_fork(&parent_branch, pools);
        let fork_us = t_f.elapsed().as_secs_f64() * 1e6;
        cow_fork_total_us += fork_us;

        let asst_hdr = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let cand_delta = if !strat.nudge.is_empty() {
            tok.encode(
                &format!("<|im_start|>user\n{}<|im_end|>\n{asst_hdr}", strat.nudge),
                true,
            )
        } else if explore_res.resume_pending_ids.is_empty() {
            tok.encode(asst_hdr, true)
        } else {
            explore_res.resume_pending_ids.clone()
        };

        let cand_ctx = ToolExecCtx {
            workspace_root: &cand_dir,
            immutable_paths: immutable_rel_paths,
            extra_cargo_args,
            wasm_tool: None,
            cargo_timeout_secs: 120,
        };
        let t_c = Instant::now();
        let cand_res = run_wasip2_turn_loop(
            engine, pools, tok, orchestrator, &mut cand_branch, &cand_delta,
            explore_res.transcript_messages.clone(), &cand_ctx, strat,
            max_candidate_turns, max_tokens_per_turn, false,
        )?;
        engine.cow_rollback(&mut cand_branch, pools);

        let heldout = run_workspace_cargo_test_with_opts(&cand_dir, immutable_rel_paths, extra_cargo_args, 120)?;
        let heldout_passed = heldout.exit_code == 0 && heldout.failed == 0;
        let cand_wall_ms = t_c.elapsed().as_secs_f64() * 1000.0;

        let mut messages = cand_res.transcript_messages;
        if messages.last().and_then(|m| m.get("role")).and_then(Value::as_str) != Some("assistant") {
            messages.push(json!({
                "role": "assistant",
                "content": format!("Candidate {} finished: heldout_passed={} ({} passed, {} failed).", strat.name, heldout_passed, heldout.passed, heldout.failed)
            }));
        }
        if heldout_passed && winning_candidate.is_none() {
            winning_candidate = Some(cand_idx);
            winning_snap = Some(WorkspaceSnapshot::capture(&cand_dir)?);
            final_test = Some(heldout.clone());
        }
        candidates.push(CowCandidateResult {
            candidate_idx: cand_idx,
            strategy_name: strat.name.clone(),
            fork_us,
            delta_prefill_tokens: cand_res.delta_prefill_tokens,
            turns: cand_res.turns.len(),
            edited_files: cand_res.edited_files,
            heldout_passed,
            test_passed: heldout.passed,
            test_failed: heldout.failed,
            wall_ms: cand_wall_ms,
            assistant_summary: cand_res.final_assistant_text,
            transcript_messages: messages,
        });
        let _ = fs::remove_dir_all(&cand_dir);
    }

    engine.cow_rollback(&mut parent_branch, pools);
    let slabs_after = engine.cow_live_slabs(pools);
    let edited_files = if let (Some(w_idx), Some(w_snap)) = (winning_candidate, winning_snap) {
        w_snap.restore_to(workspace_root)?;
        candidates[w_idx].edited_files.clone()
    } else {
        Vec::new()
    };

    Ok(CowBranchRaceOutcome {
        task_id: task_id.to_string(),
        parent_prompt_tokens,
        parent_prefill_ms,
        explore_turns,
        cow_fork_total_us,
        prefill_tokens_saved: parent_prompt_tokens * strategies.len().saturating_sub(1),
        linear_solved: candidates.first().map(|c| c.heldout_passed).unwrap_or(false),
        race_solved: winning_candidate.is_some(),
        winning_candidate,
        candidates,
        final_test,
        edited_files,
        slabs_before,
        slabs_after,
        total_wall_ms: t_total.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_path_guard_rejects_traversal_and_absolute_paths() {
        let tmp = std::env::temp_dir().join("crucible-v27-path-test");
        let _ = fs::create_dir_all(&tmp);
        assert!(resolve_workspace_path(&tmp, "../etc/passwd").is_err());
        assert!(resolve_workspace_path(&tmp, "/etc/passwd").is_err());
        assert!(resolve_workspace_path(&tmp, "").is_err());
        let ok = resolve_workspace_path(&tmp, "src/lib.rs").unwrap();
        assert!(ok.ends_with("src/lib.rs"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ranged_read_file_defaults_to_200_lines_and_slices_exact_range() {
        let tmp = std::env::temp_dir().join(format!("crucible-v27-ranged-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("src")).unwrap();
        let big: String = (1..=350).map(|i| format!("line_{i:03}\n")).collect();
        fs::write(tmp.join("src/big.rs"), &big).unwrap();

        let def = read_workspace_file_ranged(&tmp, "src/big.rs", None, None).unwrap();
        assert!(def.starts_with("[src/big.rs: lines 1..200 of 350]\n"));
        assert!(def.contains("line_200"));
        assert!(!def.contains("line_201"));

        let mid = read_workspace_file_ranged(&tmp, "src/big.rs", Some(75), Some(90)).unwrap();
        assert!(mid.starts_with("[src/big.rs: lines 75..90 of 350]\n"));
        assert!(mid.contains("line_075"));
        assert!(mid.contains("line_090"));
        assert!(!mid.contains("line_091"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
