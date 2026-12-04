//! Crucible V39 Canonical Verification Harness (`crucible-v39-verify`, `0 MiB` VRAM CPU-only).
//!
//! Pre-registered gates:
//! - Gate 1: Real-scale `39K`-token (`46`-entry) structural compaction, ChatML single-wrap
//!   normalization on legacy & V39 ledgers, `> 12x` token reduction (`~39K -> < 3K`), verbatim
//!   preservation of human turns + final syntheses, `seq=0` live `WASIp2` catalog preservation
//!   (`code_outline` + `tet_orient_check`), and `< 512` B folded breadcrumbs naming `tet_orient_check`.
//! - Gate 2: Live CPU workspace `/fork feat-ctx` + `forge_wasm_tool("v39_line_counter")` +
//!   `/compact` + `/clear` (`reset_workspace_context`) preserving the `/fork` git worktree,
//!   `crucible/feat-ctx` branch, uncommitted file edit, and live `WASIp2` tools with `0` leaked
//!   CPU slabs (`rwxp = 0`, `libcuda = 0`).
//! - Gate 3: Live Linux PTY `/status`, `CRUCIBLE_AUTO_COMPACT_TOKENS=2200` automatic pre-turn
//!   compaction before `Ask`, manual `/compact`, manual `/clear`, and clean `/quit`.

use std::env;
use std::fs;
use std::io::Read;
use std::os::unix::io::FromRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen_engine::QwenModel;
use crucible_runtime::sandbox::inspect_proc_self_maps;
use crucible_runtime::sha256::sha256_bytes;
use crucible_serve::cli_ux::{build_compact_repo_context, discover_model};
use crucible_serve::context_mgmt::{
    active_gpu_branch_mem_mib, compact_ledger_entries, normalize_tool_response_chatml,
    render_ledger_prompt,
};
use crucible_serve::cpu_mux::CpuWorkspaceManager;
use crucible_serve::resident_tools::build_interactive_system_prompt;
use crucible_serve::sandbox_exec::default_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::workspace_mux::{LedgerEntry, WorkspaceTaint};

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn posix_openpt(flags: i32) -> i32;
    fn grantpt(fd: i32) -> i32;
    fn unlockpt(fd: i32) -> i32;
    fn ptsname_r(fd: i32, buf: *mut u8, buflen: usize) -> i32;
    fn open(path: *const i8, oflag: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn setsid() -> i32;
    fn ioctl(fd: i32, req: usize, ...) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn read(fd: i32, buf: *mut u8, count: usize) -> isize;
    fn write(fd: i32, buf: *const u8, count: usize) -> isize;
}

#[cfg(target_os = "linux")]
const O_RDWR: i32 = 2;
#[cfg(target_os = "linux")]
const O_NOCTTY: i32 = 0x100;
#[cfg(target_os = "linux")]
const F_GETFL: i32 = 3;
#[cfg(target_os = "linux")]
const F_SETFL: i32 = 4;
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0x800;
#[cfg(target_os = "linux")]
const TIOCSCTTY: usize = 0x540E;

fn sha256_file_head4m(path: &Path) -> Result<[u8; 32], String> {
    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(sha256_bytes(&buf))
}

fn run_git_clean(dir: &Path, args: &[&str]) -> Result<(), String> {
    let out = Command::new("git")
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .current_dir(dir)
        .args(args)
        .output()
        .map_err(|e| format!("git {:?}: {e}", args))?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

fn make_bulky_tool_payload(step_id: usize, lines_n: usize) -> String {
    let mut s = format!("[src/adaptive.rs: lines {}..{} of 2576]\n", step_id * 100 + 1, step_id * 100 + lines_n);
    for j in 0..lines_n {
        s.push_str(&format!(
            "    let orient_det_{step_id}_{j} = compute_tet_volume(v0[{j}], v1[{j}], v2[{j}], v3[{j}]) * scale_factor_{j};\n"
        ));
    }
    s
}

fn assert_strict_alternating_chatml(rendered: &str) -> Result<(), String> {
    if rendered.contains("<|im_start|>user\n<|im_start|>user") {
        return Err("ChatML violation: double-wrapped <|im_start|>user detected".into());
    }
    if rendered.contains("<|im_end|>\n<|im_end|>") {
        return Err("ChatML violation: double <|im_end|> detected".into());
    }
    if rendered.contains("<|im_start|>assistant\n<think>\n\n</think>\n\n<|im_start|>assistant") {
        return Err("ChatML violation: double-wrapped <|im_start|>assistant detected".into());
    }
    // Extract role sequence after seq=0 system and seq=1 repo context.
    let mut roles: Vec<&str> = Vec::new();
    for part in rendered.split("<|im_start|>").skip(1) {
        let role = part.lines().next().unwrap_or("");
        if !part.contains("<|im_end|>") {
            return Err(format!("ChatML block missing <|im_end|> for role '{role}'"));
        }
        roles.push(role);
    }
    if roles.first() != Some(&"system") || roles.get(1) != Some(&"user") {
        return Err(format!("Expected leading system + user blocks, got {:?}", &roles[..roles.len().min(3)]));
    }
    // From block 2 onward (conversation turns), no two consecutive assistant blocks may occur.
    for w in roles[2..].windows(2) {
        if w[0] == "assistant" && w[1] == "assistant" {
            return Err(format!("Consecutive assistant blocks in ChatML: {roles:?}"));
        }
    }
    Ok(())
}

fn run_gate1(tok: &QwenBpeTokenizer, orch: &WasmTurnOrchestrator) -> Result<(), String> {
    println!("======================================================================");
    println!("V39 Gate 1: Real-Scale 39K-Token Compaction, Single-Wrap & WASIp2 Preservation");
    println!("======================================================================");

    let (old_sys_prompt, _) = orch.init_interactive(&[(
        "code_outline",
        "Extract exact 1-indexed start..end symbol ranges",
    )])?;
    let (fresh_sys_prompt, _) = orch.init_interactive(&[
        (
            "code_outline",
            "Extract exact 1-indexed start..end symbol ranges",
        ),
        (
            "tet_orient_check",
            "Check tetrahedron orientation determinant signs on stdin",
        ),
    ])?;
    let repo_ctx = "Workspace: synth-mesh (branch main)\nFiles: Cargo.toml, src/lib.rs, src/adaptive.rs\n";

    let mut entries: Vec<LedgerEntry> = Vec::with_capacity(46);
    let mut push_entry = |role: &str, content: String, special: bool| {
        let seq = entries.len();
        let token_count = tok.encode(&content, special).len();
        entries.push(LedgerEntry {
            seq,
            role: role.to_string(),
            content,
            token_count,
        });
    };

    push_entry("raw", old_sys_prompt, true);
    push_entry("user", repo_ctx.to_string(), false);

    // Turn 1: Human prompt + 8 tool steps (including legacy `role: "user"` wrapped tool responses
    // AND `forge_wasm_tool(tet_orient_check)` + `invoke_wasm_tool(tet_orient_check)`).
    let human_q1 = "Audit adaptive.rs orientation checks and forge a reusable WASIp2 tet_orient_check tool.";
    let synth_a1 = "Completed audit of adaptive.rs: orient_tetrahedra uses signed determinant at lines 1174..1267 and tet_orient_check is forged and verified.";
    push_entry("user", human_q1.to_string(), false);
    for step in 0..8usize {
        let (call_xml, resp_body) = match step {
            5 => (
                "<tool_call>\n<function=forge_wasm_tool>\n<parameter=name>tet_orient_check</parameter>\n<parameter=description>Check tet orientation</parameter>\n<parameter=rust_source>fn main(){println!(\"ok\");}</parameter>\n<parameter=test_input>1</parameter>\n<parameter=expected_output_substr>ok</parameter>\n</function>\n</tool_call>".to_string(),
                format!("OK: forged and signed shared WASIp2 tool 'tet_orient_check'\n{}", make_bulky_tool_payload(step, 46)),
            ),
            6 => (
                "<tool_call>\n<function=invoke_wasm_tool>\n<parameter=name>tet_orient_check</parameter>\n<parameter=path>src/adaptive.rs</parameter>\n</function>\n</tool_call>".to_string(),
                format!("orient_ok=128\n{}", make_bulky_tool_payload(step, 46)),
            ),
            _ => (
                format!(
                    "<tool_call>\n<function=read_file>\n<parameter=path>src/adaptive.rs</parameter>\n<parameter=start_line>{}</parameter>\n<parameter=end_line>{}</parameter>\n</function>\n</tool_call>",
                    step * 200 + 1,
                    (step + 1) * 200
                ),
                make_bulky_tool_payload(step, 52),
            ),
        };
        push_entry("assistant", call_xml, false);
        // Legacy format (`role: "user"` containing `<|im_start|>user\n<tool_response>...<|im_start|>assistant...`)
        let legacy_wrapped = format!(
            "<|im_start|>user\n<tool_response>\n[tool]\n{resp_body}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        push_entry("user", legacy_wrapped, true);
    }
    push_entry("assistant", synth_a1.to_string(), false);

    // Turn 2: Human prompt + 12 tool steps (normalized V39 `role: "raw"` tool responses).
    let human_q2 = "Check grep_files for flip_edge and run_cargo_test on crate mesh-core before summarizing.";
    let synth_a2 = "Verified flip_edge call sites and targeted mesh-core tests: 12 passed, 0 failed.";
    push_entry("user", human_q2.to_string(), false);
    for step in 8..20usize {
        let (call_xml, resp_body) = if step == 18 {
            (
                "<tool_call>\n<function=grep_files>\n<parameter=pattern>flip_edge</parameter>\n</function>\n</tool_call>".to_string(),
                make_bulky_tool_payload(step, 52),
            )
        } else if step == 19 {
            (
                "<tool_call>\n<function=run_cargo_test>\n<parameter=package>mesh-core</parameter>\n<parameter=filter>test_orient</parameter>\n</function>\n</tool_call>".to_string(),
                format!("exit_code=0 passed=12 failed=0\n{}", make_bulky_tool_payload(step, 52)),
            )
        } else {
            (
                format!(
                    "<tool_call>\n<function=read_file>\n<parameter=path>src/adaptive.rs</parameter>\n<parameter=start_line>{}</parameter>\n<parameter=end_line>{}</parameter>\n</function>\n</tool_call>",
                    step * 100 + 1,
                    (step + 1) * 100
                ),
                make_bulky_tool_payload(step, 52),
            )
        };
        push_entry("assistant", call_xml, false);
        let raw_turn = normalize_tool_response_chatml(&format!(
            "<|im_start|>user\n<tool_response>\n[tool]\n{resp_body}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ));
        push_entry("raw", raw_turn, true);
    }
    push_entry("assistant", synth_a2.to_string(), false);

    if entries.len() != 46 {
        return Err(format!("expected 46 synthetic ledger entries, got {}", entries.len()));
    }

    let before_prompt = render_ledger_prompt(&entries);
    assert_strict_alternating_chatml(&before_prompt)?;
    let before_tokens = tok.encode(&before_prompt, true).len();
    if before_tokens < 35_000 {
        return Err(format!(
            "expected ~39K-token synthetic ledger (>= 35,000 tok), got {before_tokens}"
        ));
    }

    // Compact with keep_recent_tool_steps = 0 (manual `/compact`)
    let (compacted_0, folded_0) =
        compact_ledger_entries(&entries, &fresh_sys_prompt, repo_ctx, 0, tok);
    let after_prompt_0 = render_ledger_prompt(&compacted_0);
    assert_strict_alternating_chatml(&after_prompt_0)?;
    let after_tokens_0 = tok.encode(&after_prompt_0, true).len();
    let ratio_0 = (before_tokens as f64) / (after_tokens_0.max(1) as f64);

    if folded_0 != 20 {
        return Err(format!("expected 20 folded tool steps for keep=0, got {folded_0}"));
    }
    if after_tokens_0 >= 3_000 || ratio_0 <= 12.0 {
        return Err(format!(
            "compaction keep=0 missed target: {before_tokens} -> {after_tokens_0} tok ({ratio_0:.1}x)"
        ));
    }
    for required in [human_q1, synth_a1, human_q2, synth_a2] {
        if !after_prompt_0.contains(required) {
            return Err(format!("compacted prompt lost verbatim turn: {required}"));
        }
    }
    if !compacted_0[0].content.contains("code_outline")
        || !compacted_0[0].content.contains("tet_orient_check")
    {
        return Err("compacted seq=0 missing code_outline or tet_orient_check".into());
    }
    let has_wasm_crumb = compacted_0.iter().any(|e| {
        e.role == "assistant"
            && e.content.contains("tet_orient_check")
            && e.content.contains("forged WASIp2:")
            && e.content.len() < 512
    });
    if !has_wasm_crumb {
        return Err("compacted breadcrumb missing tet_orient_check or >= 512 B".into());
    }

    // Compact with keep_recent_tool_steps = 2 (auto-compact default)
    let (compacted_2, folded_2) =
        compact_ledger_entries(&entries, &fresh_sys_prompt, repo_ctx, 2, tok);
    let after_prompt_2 = render_ledger_prompt(&compacted_2);
    assert_strict_alternating_chatml(&after_prompt_2)?;
    let after_tokens_2 = tok.encode(&after_prompt_2, true).len();
    if folded_2 != 18 {
        return Err(format!("expected 18 folded steps for keep=2, got {folded_2}"));
    }
    if !after_prompt_2.contains("exit_code=0 passed=12 failed=0") {
        return Err("keep=2 did not retain the final run_cargo_test tool output verbatim".into());
    }

    // Verify honest GPU active branch memory telemetry (`active_gpu_branch_mem_mib`)
    let gpu_mem_39k = active_gpu_branch_mem_mib(before_tokens);
    let gpu_mem_after = active_gpu_branch_mem_mib(after_tokens_0);
    if gpu_mem_39k <= gpu_mem_after + 500.0 {
        return Err(format!(
            "active_gpu_branch_mem_mib did not reflect 39K vs compacted KV footprint ({gpu_mem_39k:.1} vs {gpu_mem_after:.1} MiB)"
        ));
    }

    println!(
        "[Gate 1] PASS | entries=46 -> {} (keep=0) / {} (keep=2) | tokens={before_tokens} -> {after_tokens_0} ({ratio_0:.1}x reduction, keep=2 -> {after_tokens_2}) | 0 double-wrapped ChatML | human turns & syntheses 100% verbatim | seq=0 & breadcrumb preserve code_outline + tet_orient_check | GPU active mem plan: {gpu_mem_39k:.1} -> {gpu_mem_after:.1} MiB",
        compacted_0.len(),
        compacted_2.len()
    );
    Ok(())
}

fn run_gate2(
    tmp_root: &Path,
    model: &QwenModel,
    tok: &QwenBpeTokenizer,
    orch: &WasmTurnOrchestrator,
) -> Result<(), String> {
    println!("======================================================================");
    println!("V39 Gate 2: Live CPU /fork + forge_wasm_tool + /compact + /clear Preservation");
    println!("======================================================================");

    let repo = tmp_root.join("gate2-repo");
    let state = tmp_root.join("gate2-state");
    let tools_dir = tmp_root.join("gate2-tools");
    fs::create_dir_all(repo.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        repo.join("Cargo.toml"),
        "[package]\nname = \"gate2-repo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(repo.join("src/lib.rs"), "pub fn version() -> u32 { 1 }\n")
        .map_err(|e| e.to_string())?;

    run_git_clean(&repo, &["init", "-q"])?;
    run_git_clean(&repo, &["config", "user.email", "verify@crucible.local"])?;
    run_git_clean(&repo, &["config", "user.name", "Crucible Verify"])?;
    run_git_clean(&repo, &["add", "."])?;
    run_git_clean(&repo, &["commit", "-q", "-m", "initial commit"])?;

    let tool_store = WasmToolStore::open(tools_dir)?;
    let init_sys = build_interactive_system_prompt(Some(orch), Some(&tool_store));
    let init_ctx = build_compact_repo_context(&repo);

    let mut mgr = CpuWorkspaceManager::new(state)?;
    mgr.open_workspace_with_system_prompt(
        "ws-root",
        repo.clone(),
        default_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        &init_ctx,
        &init_sys,
        model,
        tok,
    )?;

    // 1. `/fork feat-ctx` creates a real git worktree on branch `crucible/feat-ctx`
    let fm = mgr.fork_sub_branch("ws-root", "feat-ctx")?;
    if fm.git_branch.as_deref() != Some("crucible/feat-ctx") {
        return Err(format!("unexpected fork branch: {:?}", fm.git_branch));
    }
    let fork_name = fm.child;
    let fork_root = mgr
        .get(&fork_name)
        .ok_or("forked workspace missing")?
        .workspace_root
        .clone();
    if fork_root == repo {
        return Err("expected isolated git worktree root for forked branch".into());
    }

    // 2. Edit a file inside the forked worktree (must survive both `/compact` AND `/clear`!)
    fs::write(fork_root.join("src/lib.rs"), "pub fn version() -> u32 { 42 }\n")
        .map_err(|e| e.to_string())?;
    let diff_before = mgr.diff_workspace(Some(&fork_name))?;
    if diff_before.total_dirty() == 0 {
        return Err("expected dirty src/lib.rs in forked worktree before compaction".into());
    }

    // 3. Forge a real WASIp2 tool (`v39_line_counter`) into the shared WasmToolStore
    let counter_src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    println!("LINES={}", s.lines().count());
}
"#;
    let forged = tool_store.forge_tool(
        "v39_line_counter",
        "Count lines on stdin for V39 Gate 2",
        counter_src,
        "a\nb\nc\n",
        "LINES=3",
    )?;

    // 4. Append bulky multi-step tool turns (> 4,000 tokens) directly onto the forked workspace
    mgr.append_turn_text(
        "user",
        "Inspect src/lib.rs and verify v39_line_counter.",
        model,
        tok,
    )?;
    for step in 0..4usize {
        let call_xml = if step == 3 {
            "<tool_call>\n<function=invoke_wasm_tool>\n<parameter=name>v39_line_counter</parameter>\n<parameter=path>src/lib.rs</parameter>\n</function>\n</tool_call>".to_string()
        } else {
            format!(
                "<tool_call>\n<function=read_file>\n<parameter=path>src/lib.rs</parameter>\n<parameter=start_line>{}</parameter>\n</function>\n</tool_call>",
                step * 50 + 1
            )
        };
        mgr.append_turn_text("assistant", &call_xml, model, tok)?;
        let resp = normalize_tool_response_chatml(&format!(
            "<|im_start|>user\n<tool_response>\n[step_{step}]\n{}\n</tool_response>\n<|im_end|>\n",
            make_bulky_tool_payload(step, 24)
        ));
        mgr.append_turn_text("raw", &resp, model, tok)?;
    }
    mgr.append_turn_text(
        "assistant",
        "Verified src/lib.rs returns 42 and v39_line_counter is active.",
        model,
        tok,
    )?;

    let before_compact_toks = mgr.get(&fork_name).unwrap().committed_tokens;
    let before_compact_slabs = mgr.live_slab_count();
    if before_compact_toks <= 4_000 {
        return Err(format!(
            "expected > 4,000 tokens before compaction, got {before_compact_toks}"
        ));
    }

    // 5. Run in-place `/compact` (`keep_recent_tool_steps = 0`)
    let fresh_sys = build_interactive_system_prompt(Some(orch), Some(&tool_store));
    let fresh_ctx = build_compact_repo_context(&fork_root);
    let n_tools = tool_store.list_tools()?.len();
    let cm = mgr.compact_workspace_context(
        &fork_name,
        &fresh_sys,
        &fresh_ctx,
        0,
        n_tools,
        model,
        tok,
    )?;
    let after_compact_slabs = mgr.live_slab_count();
    let compact_ratio = (cm.before_tokens as f64) / (cm.after_tokens.max(1) as f64);
    if compact_ratio <= 3.0 {
        return Err(format!(
            "expected > 3x reduction on live CPU /compact, got {} -> {} ({compact_ratio:.1}x)",
            cm.before_tokens, cm.after_tokens
        ));
    }
    if after_compact_slabs >= before_compact_slabs {
        return Err(format!(
            "expected CPU live slabs to drop after /compact: before={before_compact_slabs}, after={after_compact_slabs}"
        ));
    }
    let diff_after_compact = mgr.diff_workspace(Some(&fork_name))?;
    if !fork_root.is_dir() || diff_after_compact.total_dirty() == 0 {
        return Err("/compact damaged forked git worktree or uncommitted edits".into());
    }
    let seq0_compact = &mgr.get(&fork_name).unwrap().ledger_entries[0].content;
    if !seq0_compact.contains("v39_line_counter") || !seq0_compact.contains("code_outline") {
        return Err("seq=0 after /compact missing v39_line_counter or code_outline".into());
    }

    // Verify forged tool still executes fast (< 200 us warm) under W^X
    let _warm = tool_store.invoke_tool("v39_line_counter", b"one\ntwo\n")?;
    let invoked = tool_store.invoke_tool("v39_line_counter", b"one\ntwo\nthree\n")?;
    if !invoked.ok || invoked.stdout.trim() != "LINES=3" || invoked.exec_us >= 200.0 {
        return Err(format!(
            "v39_line_counter post-compact check failed: ok={} out={:?} exec_us={:.1}",
            invoked.ok, invoked.stdout, invoked.exec_us
        ));
    }

    // 6. Run in-place `/clear` (`reset_workspace_context`) on the forked worktree!
    let (clear_before, clear_after, clear_ms) =
        mgr.reset_workspace_context(&fork_name, &fresh_sys, &fresh_ctx, model, tok)?;
    if !fork_root.is_dir() {
        return Err("/clear deleted the /fork git worktree directory!".into());
    }
    let diff_after_clear = mgr.diff_workspace(Some(&fork_name))?;
    if diff_after_clear.total_dirty() == 0 {
        return Err("/clear lost the uncommitted file edit in the /fork worktree!".into());
    }
    let lib_after_clear =
        fs::read_to_string(fork_root.join("src/lib.rs")).map_err(|e| e.to_string())?;
    if !lib_after_clear.contains("42") {
        return Err(format!("src/lib.rs content altered by /clear: {lib_after_clear}"));
    }
    let cleared_entry = mgr.get(&fork_name).unwrap();
    if cleared_entry.ledger_entries.len() != 2 {
        return Err(format!(
            "expected 2 ledger entries after /clear, got {}",
            cleared_entry.ledger_entries.len()
        ));
    }
    if !cleared_entry.ledger_entries[0]
        .content
        .contains("v39_line_counter")
        || !cleared_entry.ledger_entries[0]
            .content
            .contains("code_outline")
    {
        return Err("seq=0 after /clear missing v39_line_counter or code_outline".into());
    }

    // Verify live ask on the cleared forked workspace works cleanly!
    let mut streamed = String::new();
    let ask_res = mgr.ask_streaming(
        "Reply with the word OK.",
        model,
        tok,
        16,
        |p| streamed.push_str(p),
    )?;
    if ask_res.out_tokens == 0 {
        return Err("live ask_streaming after /clear emitted 0 tokens".into());
    }

    // Drop/close all workspaces and assert 0 leaked CPU slabs!
    mgr.close_all();
    let final_slabs = mgr.live_slab_count();
    if final_slabs != 0 {
        return Err(format!("CPU slab leak detected after close_all: {final_slabs} live slabs"));
    }

    let maps = inspect_proc_self_maps()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "process hygiene failed: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    println!(
        "[Gate 2] PASS | fork='{fork_name}' worktree & edit preserved across /compact ({} -> {} tok, {compact_ratio:.1}x, slabs {before_compact_slabs} -> {after_compact_slabs}) & /clear ({clear_before} -> {clear_after} tok in {clear_ms:.0} ms) | forged '{}' ({:.1} ms, warm={:.1} us) preserved in seq=0 | post-clear ask={} tok | close_all slabs=0 | rwxp=0 libcuda=0",
        cm.before_tokens,
        cm.after_tokens,
        forged.entry.name,
        forged.compile_ms,
        invoked.exec_us,
        ask_res.out_tokens
    );
    Ok(())
}

#[cfg(target_os = "linux")]
struct PtySession {
    master_fd: i32,
    child: std::process::Child,
    buf: String,
}

#[cfg(target_os = "linux")]
unsafe fn dup_fd(fd: i32) -> Result<i32, String> {
    unsafe extern "C" {
        fn dup(oldfd: i32) -> i32;
    }
    let n = unsafe { dup(fd) };
    if n < 0 {
        Err("dup failed".into())
    } else {
        Ok(n)
    }
}

#[cfg(target_os = "linux")]
impl PtySession {
    fn spawn(bin: &Path, args: &[String], envs: &[(&str, String)]) -> Result<Self, String> {
        unsafe {
            let mfd = posix_openpt(O_RDWR | O_NOCTTY);
            if mfd < 0 {
                return Err("posix_openpt failed".into());
            }
            if grantpt(mfd) != 0 || unlockpt(mfd) != 0 {
                close(mfd);
                return Err("grantpt/unlockpt failed".into());
            }
            let mut name_buf = [0u8; 128];
            if ptsname_r(mfd, name_buf.as_mut_ptr(), name_buf.len()) != 0 {
                close(mfd);
                return Err("ptsname_r failed".into());
            }
            let sfd = open(name_buf.as_ptr() as *const i8, O_RDWR | O_NOCTTY);
            if sfd < 0 {
                close(mfd);
                return Err("open slave pty failed".into());
            }
            let flags = fcntl(mfd, F_GETFL);
            if flags >= 0 {
                let _ = fcntl(mfd, F_SETFL, flags | O_NONBLOCK);
            }

            let mut cmd = Command::new(bin);
            cmd.args(args);
            for (k, v) in envs {
                cmd.env(k, v);
            }
            cmd.stdin(Stdio::from_raw_fd(sfd));
            cmd.stdout(Stdio::from_raw_fd(dup_fd(sfd)?));
            cmd.stderr(Stdio::from_raw_fd(dup_fd(sfd)?));
            cmd.pre_exec(move || {
                if setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if ioctl(0, TIOCSCTTY, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                close(mfd);
                Ok(())
            });
            let child = cmd
                .spawn()
                .map_err(|e| format!("spawn {} in PTY: {e}", bin.display()))?;
            Ok(Self {
                master_fd: mfd,
                child,
                buf: String::new(),
            })
        }
    }

    fn drain_available(&mut self) {
        let mut tmp = [0u8; 4096];
        loop {
            let n = unsafe { read(self.master_fd, tmp.as_mut_ptr(), tmp.len()) };
            if n > 0 {
                self.buf
                    .push_str(&String::from_utf8_lossy(&tmp[..n as usize]));
            } else {
                break;
            }
        }
    }

    fn send_bytes(&self, data: &[u8]) -> Result<(), String> {
        let mut off = 0usize;
        while off < data.len() {
            let n = unsafe {
                write(
                    self.master_fd,
                    data.as_ptr().add(off),
                    data.len() - off,
                )
            };
            if n > 0 {
                off += n as usize;
            } else {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        Ok(())
    }

    fn wait_for(
        &mut self,
        needle: &str,
        from_offset: usize,
        timeout: Duration,
    ) -> Result<usize, String> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            self.drain_available();
            if from_offset <= self.buf.len() {
                if let Some(rel) = self.buf[from_offset..].find(needle) {
                    return Ok(from_offset + rel + needle.len());
                }
            }
            if let Ok(Some(st)) = self.child.try_wait() {
                self.drain_available();
                return Err(format!(
                    "child exited early ({st}) waiting for '{needle}'. Output:\n{}",
                    self.buf
                ));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(format!(
            "timed out waiting for '{needle}'. Output:\n{}",
            self.buf
        ))
    }
}

#[cfg(target_os = "linux")]
impl Drop for PtySession {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        unsafe {
            close(self.master_fd);
        }
    }
}

fn run_gate3(
    tmp_root: &Path,
    model_sha: [u8; 32],
    model: &QwenModel,
    tok: &QwenBpeTokenizer,
    orch: &WasmTurnOrchestrator,
) -> Result<(), String> {
    println!("======================================================================");
    println!("V39 Gate 3: Live PTY /status, Auto-Compact (2200 tok), /compact & /clear");
    println!("======================================================================");

    let crucible_bin = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("crucible")))
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = PathBuf::from("target/release/crucible");
            p.is_file().then_some(p)
        })
        .ok_or("crucible binary not found (build release workspace first)")?;

    let ws_dir = tmp_root.join("ws-ctx");
    let state_dir = tmp_root.join("state-ctx");
    let tools_dir = tmp_root.join("tools-ctx");
    fs::create_dir_all(ws_dir.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        ws_dir.join("Cargo.toml"),
        "[package]\nname = \"ws-ctx\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(ws_dir.join("src/lib.rs"), "pub fn ping() -> u32 { 7 }\n")
        .map_err(|e| e.to_string())?;

    // Pre-seed a saved session > 2,200 tokens (including 3 bulky tool steps) so live PTY
    // triggers `auto-compact:` automatically on the very first `Ask`!
    {
        let tool_store = WasmToolStore::open(tools_dir.clone())?;
        let sys_p = build_interactive_system_prompt(Some(orch), Some(&tool_store));
        let repo_c = build_compact_repo_context(&ws_dir);
        let mut mgr = CpuWorkspaceManager::new(state_dir.clone())?;
        mgr.open_workspace_with_system_prompt(
            "ws-ctx",
            ws_dir.clone(),
            default_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            &repo_c,
            &sys_p,
            model,
            tok,
        )?;
        mgr.append_turn_text("user", "Inspect src/lib.rs across 3 steps.", model, tok)?;
        for s in 0..3usize {
            let call_xml = format!(
                "<tool_call>\n<function=read_file>\n<parameter=path>src/lib.rs</parameter>\n<parameter=start_line>{}</parameter>\n</function>\n</tool_call>",
                s * 20 + 1
            );
            mgr.append_turn_text("assistant", &call_xml, model, tok)?;
            let resp = normalize_tool_response_chatml(&format!(
                "<|im_start|>user\n<tool_response>\n[read_file]\n{}\n</tool_response>\n<|im_end|>\n",
                make_bulky_tool_payload(s, 18)
            ));
            mgr.append_turn_text("raw", &resp, model, tok)?;
        }
        mgr.append_turn_text("assistant", "src/lib.rs returns 7.", model, tok)?;
        let seeded_toks = mgr.get("ws-ctx").unwrap().committed_tokens;
        if seeded_toks < 2_300 {
            return Err(format!("seeded PTY session too small ({seeded_toks} < 2300 tok)"));
        }
        mgr.auto_save_all(&state_dir, model_sha)?;
        mgr.close_all();
    }

    let mut pty = PtySession::spawn(
        &crucible_bin,
        &[
            "--state-dir".into(),
            state_dir.to_string_lossy().into_owned(),
            ws_dir.to_string_lossy().into_owned(),
        ],
        &[
            ("CUDA_VISIBLE_DEVICES", String::new()),
            ("CRUCIBLE_AUTO_COMPACT_TOKENS", "2200".into()),
            (
                "CRUCIBLE_TOOLS_DIR",
                tools_dir.to_string_lossy().into_owned(),
            ),
            ("TERM", "xterm-256color".into()),
        ],
    )?;

    let p0 = pty.wait_for("ws-ctx> ", 0, Duration::from_secs(30))?;

    // 1. `/status` prints `context:` + `auto-compact=2200 tok` + `wasm_tools=`
    pty.send_bytes(b"/status\r")?;
    let p_ctx = pty.wait_for("context:", p0, Duration::from_secs(10))?;
    let p_wt = pty.wait_for("wasm_tools=", p_ctx, Duration::from_secs(10))?;
    let p1 = pty.wait_for("ws-ctx> ", p_wt, Duration::from_secs(10))?;
    let status_out = &pty.buf[p0..p1];
    if !status_out.contains("auto-compact=2200 tok") {
        return Err(format!("/status missing auto-compact=2200 tok:\n{status_out}"));
    }

    // 2. Ask triggers automatic pre-turn compaction (`auto-compact:`)!
    pty.send_bytes(b"Reply with only OK.\r")?;
    let p_ac = pty.wait_for("auto-compact:", p1, Duration::from_secs(30))?;
    let p_ac_w = pty.wait_for("wasm tool(s) preserved)", p_ac, Duration::from_secs(10))?;
    let p_tok = pty.wait_for("tok/s)", p_ac_w, Duration::from_secs(30))?;
    let p2 = pty.wait_for("ws-ctx> ", p_tok, Duration::from_secs(10))?;

    // 3. Manual `/compact`
    pty.send_bytes(b"/compact\r")?;
    let p_cmp = pty.wait_for("compacted ws-ctx", p2, Duration::from_secs(20))?;
    let p_cmp_w = pty.wait_for("wasm tool(s) preserved", p_cmp, Duration::from_secs(10))?;
    let p3 = pty.wait_for("ws-ctx> ", p_cmp_w, Duration::from_secs(10))?;

    // 4. Manual `/clear`
    pty.send_bytes(b"/clear\r")?;
    let p_clr = pty.wait_for("cleared ws-ctx", p3, Duration::from_secs(20))?;
    let p_clr_w = pty.wait_for("wasm tool(s) preserved", p_clr, Duration::from_secs(10))?;
    let _p4 = pty.wait_for("ws-ctx> ", p_clr_w, Duration::from_secs(10))?;

    // 5. Clean `/quit`
    pty.send_bytes(b"/quit\r")?;
    let exit_deadline = Instant::now() + Duration::from_secs(15);
    let st = loop {
        pty.drain_available();
        if let Some(st) = pty.child.try_wait().map_err(|e| e.to_string())? {
            break st;
        }
        if Instant::now() >= exit_deadline {
            return Err(format!("crucible did not exit on /quit:\n{}", pty.buf));
        }
        std::thread::sleep(Duration::from_millis(30));
    };
    if !st.success() {
        return Err(format!("crucible exited non-zero: {st}"));
    }

    println!(
        "[Gate 3] PASS | PTY /status reported context + auto-compact=2200 tok + wasm_tools | Ask triggered automatic pre-turn auto-compact | manual /compact & /clear preserved wasm tools | /quit exited 0"
    );
    Ok(())
}

fn main() {
    let t0 = Instant::now();
    let tmp_root = env::temp_dir().join(format!("crucible-v39-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    if let Err(e) = fs::create_dir_all(&tmp_root) {
        eprintln!("FATAL: mkdir {}: {e}", tmp_root.display());
        std::process::exit(1);
    }

    let res = (|| -> Result<(), String> {
        let disc = discover_model(false, None)?;
        let model_sha = sha256_file_head4m(&disc.path)?;
        let gguf = Arc::new(GgufFile::open(&disc.path)?);
        let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
        let model = QwenModel::from_gguf(gguf, 16)?;
        let orch = WasmTurnOrchestrator::load_default()?;

        run_gate1(&tok, &orch)?;
        run_gate2(&tmp_root, &model, &tok, &orch)?;
        run_gate3(&tmp_root, model_sha, &model, &tok, &orch)?;
        Ok(())
    })();

    let _ = fs::remove_dir_all(&tmp_root);

    match res {
        Ok(()) => {
            println!("======================================================================");
            println!(
                "ALL V39 VERIFICATION GATES PASSED IN {:.2} s (0 MiB VRAM)!",
                t0.elapsed().as_secs_f64()
            );
            println!("======================================================================");
        }
        Err(e) => {
            eprintln!("V39 VERIFICATION FAILED: {e}");
            std::process::exit(1);
        }
    }
}
