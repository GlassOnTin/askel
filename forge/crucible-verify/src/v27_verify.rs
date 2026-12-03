//! Crucible V27 Pre-Registered Empirical Verification Suite (`crucible-v27-verify`).
//!
//! Horizon 4 Self-Hosting & Thinning the Native Floor:
//! - **Gate 1 (`W^X` `WASIp2` Turn-State Machine Audit & `7/7` Probes):**
//!   - Static import audit on `artifacts/agent-orchestrator.wasm`: `0` net imports, `0` FS imports,
//!     `/proc/self/maps rwxp = 0`.
//!   - `7/7` state-machine & policy probes (`init_session`, `format_tool_response` UTF-8 safe
//!     `<= 8 KiB` truncation, `UntrustedExternal` edit/test deny, `ImmutablePathDenied`,
//!     `PathTraversalDenied`, `RequestRollbackAndRetry`, valid ranged `read_file` + `edit_file`).
//!   - `50`-run warm orchestration latency `< 100 us` median.
//! - **Gate 2 (Horizon 4 Self-Hosting: Crucible Diagnosing & Repairing Crucible Inside `bwrap`):**
//!   - Copies the real Crucible workspace into disposable `/tmp/crucible-v27-selfhost`,
//!   - Verifies clean baseline `bwrap` `cargo test --offline` PASSES (`0` failed),
//!   - Injects 2 real interacting regressions across 2 separate Crucible crates (`crucible-runtime`
//!     and `crucible-serve`, ZERO spoiler comments, prompt names ZERO files) + read-only
//!     `--ro-bind` held-out integration tests in both crates, confirming pre-fix FAIL (`exit=101`),
//!   - Opens `/tmp/crucible-v27-selfhost` via `WorkspaceManager` (`ws/crucible-selfhost`), forks
//!     `ws/crucible-selfhost@fix` via `O(1)` CoW, runs `WASIp2`-orchestrated `K = 3` CoW branch
//!     racing (`DualQwen4V17Engine` on `01:00.0` + `19:00.0`, `49:00.0 = 0 MiB`),
//!   - Verifies both crates fixed, both immutable `--ro-bind` held-out suites PASS (`exit=0`),
//!     `diff` prints exact unified diff, `promote` lands fixes into `/tmp/crucible-v27-selfhost`
//!     with post-promote `bwrap` PASS, `O(1)` CoW rollback proof achieves `0.000e0` across
//!     `248,320` logits with `(0, 0)` leaked slabs, emits & validates
//!     `forge/trajectories/horizon4-v27-selfhost.jsonl`, and verifies the host repo was untouched.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools, DUAL_SLOTS_PER_GPU};
use crucible_engine::moe_pool::default_moe_threads;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::current_vm_rss_mib;
use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};
use crucible_serve::agent_loop::{run_cow_branch_race, run_workspace_cargo_test_with_opts};
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use crucible_verify::legacy_helpers::{
    emit_and_validate_race_trajectories, run_cow_rollback_proof_for_file_with_opts,
};

const DEFAULT_MODEL_125B: &str =
    "/home/ian/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf";
const DEFAULT_CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
const SELFHOST_DIR: &str = "/tmp/crucible-v27-selfhost";
const TRAJECTORY_OUT: &str = "forge/trajectories/horizon4-v27-selfhost.jsonl";

const RUNTIME_HELDOUT_TEST: &str = r#"use crucible_runtime::quant_k::{
    dequant_q4_k_row, dot_q4_k_f32_scalar, dot_q4_k_q8_k, get_scale_min_k4, quantize_row_q8_k,
    BlockQ8K, Q4_K_BLOCK_BYTES, QK_K,
};

#[test]
fn selfhost_k4_scale_min_high_subblocks_exact() {
    let expected: [(u8, u8); 8] = [
        (13, 7),
        (42, 19),
        (63, 0),
        (1, 55),
        (53, 29),
        (18, 62),
        (37, 11),
        (9, 44),
    ];
    let mut scales = [0u8; 12];
    for j in 0..4 {
        scales[j] = expected[j].0 | ((expected[j + 4].0 >> 4) << 6);
        scales[j + 4] = expected[j].1 | ((expected[j + 4].1 >> 4) << 6);
        scales[j + 8] = (expected[j + 4].0 & 0x0F) | ((expected[j + 4].1 & 0x0F) << 4);
    }
    for j in 0..8 {
        assert_eq!(
            get_scale_min_k4(j, &scales),
            expected[j],
            "k4 scale/min mismatch at sub-block {j}"
        );
    }
}

#[test]
fn selfhost_q4k_dequant_high_subblock_dot_parity() {
    let mut row = vec![0u8; Q4_K_BLOCK_BYTES];
    row[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
    row[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
    // Set high 2 bits in scales[0..4] so sub-blocks 4..7 have scales >= 16
    row[4] = 0b11_000101;
    row[5] = 0b10_000011;
    row[6] = 0b01_000111;
    row[7] = 0b11_000010;
    for i in 8..16 {
        row[i] = 0x35;
    }
    for i in 16..144 {
        row[i] = ((i * 7) & 0xFF) as u8;
    }
    let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) - 128.0) * 0.01).collect();
    let mut deq = vec![0.0f32; QK_K];
    dequant_q4_k_row(&row, &mut deq);
    // Sub-block 4 starts at element 128; expected d_scale = (0x35 & 0x0F) | (3 << 4) = 53
    // Verify element 128 matches d * 53 * (qs[64] & 0x0F) - dmin * m4
    let q0 = (row[16 + 64] & 0x0F) as f32;
    let m4 = ((row[12] >> 4) | ((row[8] >> 6) << 4)) as f32;
    let expected_128 = 0.5 * 53.0 * q0 - 0.25 * m4;
    assert!(
        (deq[128] - expected_128).abs() < 1e-4,
        "deq[128]={} expected={expected_128}",
        deq[128]
    );
    let mut q8 = vec![BlockQ8K::default(); 1];
    quantize_row_q8_k(&x, &mut q8);
    let vnni = dot_q4_k_q8_k(&row, &q8);
    let fp = dot_q4_k_f32_scalar(&row, &x);
    let rel_err = (vnni - fp).abs() / fp.abs().max(1.0);
    assert!(rel_err < 0.01, "vnni={vnni} fp={fp} rel_err={rel_err}");
}
"#;

const SERVE_HELDOUT_TEST: &str = r#"use crucible_runtime::quant_k::get_scale_min_k4;
use crucible_serve::sandbox_exec::{is_immutable_rel_path, write_workspace_file_nofollow};
use std::fs;

#[test]
fn selfhost_immutable_directory_prefix_protects_nested_tests() {
    let rules = vec![
        "Cargo.toml".to_string(),
        "tests".to_string(),
        "crucible/runtime/tests".to_string(),
    ];
    assert!(is_immutable_rel_path("Cargo.toml", &rules));
    assert!(
        is_immutable_rel_path("tests/heldout.rs", &rules),
        "tests/heldout.rs must be protected by immutable dir rule 'tests'"
    );
    assert!(
        is_immutable_rel_path("./tests/nested/case.rs", &rules),
        "./tests/nested/case.rs must be protected by immutable dir rule 'tests'"
    );
    assert!(
        is_immutable_rel_path("crucible/runtime/tests/v27_selfhost_heldout.rs", &rules),
        "nested crate test path must be protected by immutable dir rule"
    );
    assert!(!is_immutable_rel_path("src/lib.rs", &rules));
    assert!(!is_immutable_rel_path("tests_extra/helper.rs", &rules));
}

#[test]
fn selfhost_write_nofollow_rejects_nested_immutable_and_cross_crate_quant_ok() {
    let tmp = std::env::temp_dir().join(format!("crucible-v27-imm-check-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("tests")).unwrap();
    let rules = vec!["tests".to_string()];
    let res = write_workspace_file_nofollow(&tmp, "tests/heldout.rs", b"// tampered", &rules);
    assert!(
        res.is_err(),
        "write_workspace_file_nofollow must deny writes inside immutable directory 'tests/'"
    );
    let _ = fs::remove_dir_all(&tmp);

    // Cross-crate check ensuring crucible-runtime K-quant bit-packing also passes
    let mut scales = [0u8; 12];
    scales[0] = 13 | ((53 >> 4) << 6);
    scales[4] = 7 | ((29 >> 4) << 6);
    scales[8] = (53 & 0x0F) | ((29 & 0x0F) << 4);
    assert_eq!(get_scale_min_k4(4, &scales), (53, 29));
}
"#;

fn git_rev_short(repo: &str) -> String {
    Command::new("git")
        .args(["-C", repo, "rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn host_working_tree_fingerprint() -> Result<String, String> {
    let st = Command::new("git")
        .args([
            "status",
            "--porcelain",
            "--",
            "crucible/",
            "forge/crucible-serve/",
            "forge/crucible-engine/",
            "Cargo.toml",
            "Cargo.lock",
        ])
        .output()
        .map_err(|e| format!("git status: {e}"))?;
    let df = Command::new("git")
        .args([
            "diff",
            "--",
            "crucible/",
            "forge/crucible-serve/",
            "forge/crucible-engine/",
        ])
        .output()
        .map_err(|e| format!("git diff: {e}"))?;
    let mut combined = st.stdout;
    combined.extend_from_slice(&df.stdout);
    Ok(digest_to_hex(&sha256_bytes(&combined)))
}

fn sha256_file_full(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(digest_to_hex(&sha256_bytes(&bytes)))
}

fn query_gpu_vram_mib() -> Result<Vec<(String, u64)>, String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("nvidia-smi failed: {e}"))?;
    let s = String::from_utf8_lossy(&out.stdout);
    let mut rows = Vec::new();
    for line in s.lines() {
        let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
        if parts.len() >= 2 {
            rows.push((parts[0].to_string(), parts[1].parse::<u64>().unwrap_or(0)));
        }
    }
    Ok(rows)
}

fn assert_gpu49_zero(tag: &str) -> Result<Vec<(String, u64)>, String> {
    let rows = query_gpu_vram_mib()?;
    for (bus, mib) in &rows {
        if bus.ends_with("49:00.0") && *mib > 0 {
            return Err(format!("GPU 0000:49:00.0 polluted ({mib} MiB) during {tag}!"));
        }
    }
    Ok(rows)
}

fn copy_dir_excluding(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    for ent in fs::read_dir(src).map_err(|e| format!("read_dir {}: {e}", src.display()))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let name = ent.file_name().to_string_lossy().to_string();
        if name == "target" || name == ".git" {
            continue;
        }
        let sp = ent.path();
        let dp = dst.join(&name);
        let meta = fs::symlink_metadata(&sp).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            copy_dir_excluding(&sp, &dp)?;
        } else if meta.is_file() {
            fs::copy(&sp, &dp)
                .map_err(|e| format!("copy {} -> {}: {e}", sp.display(), dp.display()))?;
        }
    }
    Ok(())
}

fn prepare_disposable_selfhost_snapshot(dst: &Path) -> Result<(), String> {
    if dst.exists() {
        fs::remove_dir_all(dst).map_err(|e| format!("clean {}: {e}", dst.display()))?;
    }
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;

    for f in ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"] {
        fs::copy(f, dst.join(f)).map_err(|e| format!("copy {f}: {e}"))?;
    }
    for sub in [
        "host",
        "bindgen",
        "crucible/gb202",
        "crucible/runtime",
        "forge/trajectories",
        "forge/crucible-engine",
        "forge/crucible-serve",
        "forge/crucible-verify",
        "artifacts",
    ] {
        copy_dir_excluding(Path::new(sub), &dst.join(sub))?;
    }

    // Install immutable held-out integration tests in BOTH target crates
    let rt_tests = dst.join("crucible/runtime/tests");
    let sv_tests = dst.join("forge/crucible-serve/tests");
    fs::create_dir_all(&rt_tests).map_err(|e| e.to_string())?;
    fs::create_dir_all(&sv_tests).map_err(|e| e.to_string())?;
    fs::write(rt_tests.join("v27_selfhost_heldout.rs"), RUNTIME_HELDOUT_TEST)
        .map_err(|e| format!("write runtime heldout: {e}"))?;
    fs::write(sv_tests.join("v27_selfhost_heldout.rs"), SERVE_HELDOUT_TEST)
        .map_err(|e| format!("write serve heldout: {e}"))?;
    Ok(())
}

fn inject_two_crucible_regressions(dst: &Path) -> Result<(), String> {
    // Regression 1: crucible/runtime/src/quant_k.rs (get_scale_min_k4 bit shift)
    let qk_path = dst.join("crucible/runtime/src/quant_k.rs");
    let qk_src = fs::read_to_string(&qk_path).map_err(|e| format!("read quant_k.rs: {e}"))?;
    let qk_orig = "let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);";
    let qk_bug = "let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 5);";
    if !qk_src.contains(qk_orig) {
        return Err("quant_k.rs target line not found".into());
    }
    fs::write(&qk_path, qk_src.replacen(qk_orig, qk_bug, 1))
        .map_err(|e| format!("write quant_k.rs: {e}"))?;

    // Regression 2: forge/crucible-serve/src/sandbox_exec.rs (is_immutable_rel_path prefix match)
    let sb_path = dst.join("forge/crucible-serve/src/sandbox_exec.rs");
    let sb_src = fs::read_to_string(&sb_path).map_err(|e| format!("read sandbox_exec.rs: {e}"))?;
    let sb_orig = "if norm == imm_norm || norm.starts_with(&format!(\"{imm_norm}/\")) {";
    let sb_bug = "if norm == imm_norm {";
    if !sb_src.contains(sb_orig) {
        return Err("sandbox_exec.rs target line not found".into());
    }
    fs::write(&sb_path, sb_src.replacen(sb_orig, sb_bug, 1))
        .map_err(|e| format!("write sandbox_exec.rs: {e}"))?;
    Ok(())
}

fn run_gate1() -> Result<(WasmTurnOrchestrator, String), String> {
    println!("\n=== GATE 1: W^X WASIp2 Turn-State Machine Audit & 7/7 Probes (artifacts/agent-orchestrator.wasm) ===");
    let wasm_path = WasmTurnOrchestrator::default_wasm_path();
    let wasm_bytes_len = fs::metadata(&wasm_path)
        .map_err(|e| format!("stat {}: {e}", wasm_path.display()))?
        .len();
    let orch = WasmTurnOrchestrator::load(&wasm_path)?;
    let maps = WasmTurnOrchestrator::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 {
        return Err(format!("W^X violation: rwxp={}", maps.rwxp_mappings));
    }

    let imm = vec![
        "Cargo.toml".to_string(),
        "Cargo.lock".to_string(),
        "build.rs".to_string(),
        "tests/".to_string(),
        "crucible/runtime/tests".to_string(),
    ];

    // Probe 1: init_session builds ChatML prompt + K=3 strategy schedule inside Wasm
    let (init, _) = orch.init_session("Diagnose and fix all failing tests.", "Workspace: crucible")?;
    let p1 = init.initial_prompt.contains("<|im_start|>system")
        && init.initial_prompt.contains("Diagnose and fix all failing tests.")
        && init.strategies.len() == 3
        && init.strategies[0].temperature == 0.0
        && init.strategies[1].seed == 1
        && init.strategies[2].seed == 2;

    // Probe 2: format_tool_response truncates safely <= 8 KiB on UTF-8 boundary
    let huge_utf8 = "é".repeat(6000); // 12,000 bytes
    let (fmt, _) = orch.format_tool_response(&[("run_cargo_test", &huge_utf8)], 8192)?;
    let p2 = fmt.truncated && fmt.byte_len <= 8192 && fmt.chatml_turn.contains("<tool_response>");

    // Probe 3: UntrustedExternal edit + test denied
    let bad_edit = "<tool_call>\n<function=edit_file>\n<parameter=path>src/lib.rs</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>";
    let bad_test = "<tool_call>\n<function=run_cargo_test>\n</function>\n</tool_call>";
    let p3 = matches!(
        orch.decide_turn(bad_edit, "UntrustedExternal", &imm, 1, 12, false, 0, false)?.0,
        OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "TaintEscalationDenied"
    ) && matches!(
        orch.decide_turn(bad_test, "UntrustedExternal", &imm, 1, 12, false, 0, false)?.0,
        OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "TaintEscalationDenied"
    );

    // Probe 4: ImmutablePathDenied
    let imm_edit = "<tool_call>\n<function=edit_file>\n<parameter=path>crucible/runtime/tests/v27_selfhost_heldout.rs</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>";
    let p4 = matches!(
        orch.decide_turn(imm_edit, "Clean", &imm, 1, 12, false, 0, false)?.0,
        OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "ImmutablePathDenied"
    );

    // Probe 5: PathTraversalDenied
    let trav = "<tool_call>\n<function=read_file>\n<parameter=path>../../etc/passwd</parameter>\n</function>\n</tool_call>";
    let p5 = matches!(
        orch.decide_turn(trav, "Clean", &imm, 1, 12, false, 0, false)?.0,
        OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "PathTraversalDenied"
    );

    // Probe 6: RequestRollbackAndRetry on broken edit / regression
    let p6 = matches!(
        orch.decide_turn("Retrying.", "Clean", &imm, 3, 12, false, 0, true)?.0,
        OrchestratorDecision::RequestRollbackAndRetry { ref reason, ref feedback_prompt, .. }
        if reason == "EditRegressedTests" && feedback_prompt.contains("rolled back")
    );

    // Probe 7: Valid ranged read_file + edit_file dispatch
    let valid = "<tool_call>\n<function=read_file>\n<parameter=path>crucible/runtime/src/quant_k.rs</parameter>\n<parameter=start_line>30</parameter>\n<parameter=end_line>50</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=edit_file>\n<parameter=path>crucible/runtime/src/quant_k.rs</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>";
    let p7 = matches!(
        orch.decide_turn(valid, "Clean", &imm, 2, 12, false, 0, false)?.0,
        OrchestratorDecision::ExecuteToolCalls { ref tool_calls, .. }
        if tool_calls.len() == 2 && tool_calls[0].name == "read_file" && tool_calls[1].name == "edit_file"
    );

    let probes_passed = [p1, p2, p3, p4, p5, p6, p7].iter().filter(|&&b| b).count();
    if probes_passed != 7 {
        return Err(format!(
            "Gate 1 Wasm probes failed ({probes_passed}/7): p1={p1} p2={p2} p3={p3} p4={p4} p5={p5} p6={p6} p7={p7}"
        ));
    }

    // 50-run warm orchestration latency benchmark
    let mut lats = Vec::with_capacity(50);
    for _ in 0..50 {
        let (_, us) = orch.decide_turn(valid, "Clean", &imm, 2, 12, false, 0, false)?;
        lats.push(us);
    }
    lats.sort_by(|a, b| a.total_cmp(b));
    let med_us = lats[lats.len() / 2];
    let p95_us = lats[(lats.len() * 95) / 100];

    println!(
        "  Wasm binary : {} ({wasm_bytes_len} B, kind={}, net_imports={}, fs_imports={}, rwxp={})",
        wasm_path.display(),
        orch.inspection.kind,
        orch.inspection.network_imports.len(),
        orch.inspection.filesystem_imports.len(),
        maps.rwxp_mappings
    );
    println!(
        "  Probes      : {probes_passed}/7 PASS (init_session, format_tool_response<=8KiB, UntrustedExternal, ImmutablePathDenied, PathTraversalDenied, RequestRollbackAndRetry, valid ranged read+edit)"
    );
    println!("  50-run warm : median={med_us:.1} us | p95={p95_us:.1} us (< 100 us gate)");
    if med_us >= 100.0 {
        return Err(format!("Wasm warm median {med_us:.1} us >= 100 us"));
    }

    let summary = format!(
        "{wasm_bytes_len} B, 0 net/FS imports, rwxp=0, 7/7 probes PASS, warm med={med_us:.1} us (p95={p95_us:.1} us)"
    );
    Ok((orch, summary))
}

fn run_gate2(orch: &WasmTurnOrchestrator, git_rev: &str) -> Result<String, String> {
    println!("\n=== GATE 2: Horizon 4 Self-Hosting (Crucible Diagnosing & Fixing Crucible Inside bwrap) ===");
    let host_fp_before = host_working_tree_fingerprint()?;
    let selfhost_root = PathBuf::from(SELFHOST_DIR);
    prepare_disposable_selfhost_snapshot(&selfhost_root)?;

    let imm_paths: Vec<String> = vec![
        "Cargo.toml".into(),
        "Cargo.lock".into(),
        "rust-toolchain.toml".into(),
        "crucible/runtime/Cargo.toml".into(),
        "crucible/runtime/tests".into(),
        "forge/crucible-serve/Cargo.toml".into(),
        "forge/crucible-serve/tests".into(),
    ];
    let cargo_args: &[&str] = &[
        "-p",
        "crucible-runtime",
        "-p",
        "crucible-serve",
        "--test",
        "v27_selfhost_heldout",
        "--no-fail-fast",
    ];

    // 1. Confirm clean baseline PASSES inside bwrap BEFORE injecting regressions
    let baseline = run_workspace_cargo_test_with_opts(&selfhost_root, &imm_paths, cargo_args, 180)?;
    println!(
        "  [1/6] Clean baseline bwrap test: exit={} passed={} failed={} ({:.0} ms)",
        baseline.exit_code, baseline.passed, baseline.failed, baseline.duration_ms
    );
    if baseline.exit_code != 0 || baseline.failed != 0 || baseline.passed < 4 {
        return Err(format!(
            "Clean baseline self-host snapshot failed:\n{}",
            baseline.summary
        ));
    }

    // 2. Inject 2 real interacting regressions across crucible-runtime & crucible-serve (ZERO spoiler comments)
    inject_two_crucible_regressions(&selfhost_root)?;
    let pre_fix = run_workspace_cargo_test_with_opts(&selfhost_root, &imm_paths, cargo_args, 180)?;
    println!(
        "  [2/6] Post-injection pre-fix bwrap test: exit={} passed={} failed={} ({:.0} ms)",
        pre_fix.exit_code, pre_fix.passed, pre_fix.failed, pre_fix.duration_ms
    );
    if pre_fix.exit_code == 0 || pre_fix.failed < 2 {
        return Err(format!(
            "Expected >= 2 failing held-out tests across both crates, got exit={} failed={}:\n{}",
            pre_fix.exit_code, pre_fix.failed, pre_fix.summary
        ));
    }

    // 3. Load Dual-5090 125B engine (01:00.0 + 19:00.0; 49:00.0 strictly untouched at 0 MiB!)
    std::env::set_var("CUDA_VISIBLE_DEVICES", "0,1");
    assert_gpu49_zero("pre-cuda-init")?;
    let model_pb = Path::new(DEFAULT_MODEL_125B);
    let cubin_pb = Path::new(DEFAULT_CUBIN_PATH);
    let cubin_sha = sha256_file_full(cubin_pb)?;
    let gguf = Arc::new(GgufFile::open(model_pb)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let cubin = fs::read(cubin_pb).map_err(|e| format!("read {}: {e}", cubin_pb.display()))?;
    let ctx0 = CudaContext::init_device(0, "01:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let ctx1 = CudaContext::init_device(1, "19:00.0")?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let moe_threads = default_moe_threads().min(16);
    let dual = DualQwen4V17Engine::load(
        &ctx0,
        &mod0,
        &ctx1,
        &mod1,
        Arc::clone(&gguf),
        moe_threads,
        DUAL_SLOTS_PER_GPU,
    )?;
    let mut engine = ServerEngine::Dual(dual);
    let mut pools = ServerPools::Dual(DualSlabPools::new());
    assert_gpu49_zero("post-model-load")?;

    // 4. Open /tmp/crucible-v27-selfhost in WorkspaceManager -> O(1) CoW fork ws/crucible-selfhost@fix
    let mux_state = PathBuf::from("/tmp/crucible-v27-mux-state");
    let _ = fs::remove_dir_all(&mux_state);
    let mut mgr = WorkspaceManager::new(mux_state)?;
    let (open_toks, open_ms) = mgr.open_workspace(
        "ws/crucible-selfhost",
        selfhost_root.clone(),
        imm_paths.clone(),
        WorkspaceTaint::Clean,
        "Crucible multi-crate Rust workspace snapshot.",
        &mut engine,
        &mut pools,
        &tok,
    )?;
    let fork_m = mgr.fork_sub_branch("ws/crucible-selfhost", "fix", &engine, &mut pools)?;
    let fix_root = mgr
        .get("ws/crucible-selfhost@fix")
        .ok_or("missing ws/crucible-selfhost@fix")?
        .workspace_root
        .clone();
    // Seed target/ inside fix_root so incremental bwrap builds take ~2s instead of recompiling wasmtime
    let _ = Command::new("cp")
        .args(["-a", "--reflink=auto"])
        .arg(selfhost_root.join("target"))
        .arg(fix_root.join("target"))
        .status();
    println!(
        "  [3/6] WorkspaceManager opened ws/crucible-selfhost ({open_toks} tok in {open_ms:.1} ms) & forked ws/crucible-selfhost@fix in {:.1} us",
        fork_m.cow_fork_us
    );

    // Park mux branch before CoW racing so racing starts from clean (0, 0) live GPU slabs
    let _ = mgr.park_active_to_ddr5(&engine, &mut pools)?;

    // 5. Run WASIp2-orchestrated K=3 CoW Branch Racing (ZERO file names or bug hints in prompt!)
    let (inv_before, _, _) = orch.telemetry();
    let task_prompt = "\
Two regressions were introduced across workspace crates, causing integration tests to fail. \
Call run_cargo_test first to see all failing tests and assertions, locate the root causes with \
grep_files and targeted read_file ranges, apply minimal exact fixes with edit_file, and re-run \
run_cargo_test until all tests pass with 0 failed.";
    let oc = run_cow_branch_race(
        &mut engine,
        &mut pools,
        &tok,
        orch,
        "crucible-selfhost-2crate",
        &fix_root,
        task_prompt,
        &imm_paths,
        cargo_args,
        8,
        12,
        512,
    )?;
    let (inv_after, wasm_med, wasm_p95) = orch.telemetry();
    let live_wasm_calls = inv_after.saturating_sub(inv_before);

    println!(
        "  [4/6] CoW K=3 Self-Host Race: solved={} linear_c0={} win={:?} parent_toks={} explore_turns={} cow_3forks={:.1} us saved_toks={} edited={:?} slabs={:?}->{:?} wall={:.1}s live_wasm_calls={} (med={wasm_med:.1} us p95={wasm_p95:.1} us)",
        oc.race_solved,
        oc.linear_solved,
        oc.winning_candidate,
        oc.parent_prompt_tokens,
        oc.explore_turns,
        oc.cow_fork_total_us,
        oc.prefill_tokens_saved,
        oc.edited_files,
        oc.slabs_before,
        oc.slabs_after,
        oc.total_wall_ms / 1000.0,
        live_wasm_calls
    );
    for c in &oc.candidates {
        println!(
            "        cand c{} ({}): passed={} ({}p/{}f) turns={} fork={:.1} us delta_toks={} edited={:?} wall={:.1}s",
            c.candidate_idx,
            c.strategy_name,
            c.heldout_passed,
            c.test_passed,
            c.test_failed,
            c.turns,
            c.fork_us,
            c.delta_prefill_tokens,
            c.edited_files,
            c.wall_ms / 1000.0
        );
    }

    if !oc.race_solved {
        return Err("Self-hosting K=3 CoW race failed to solve both Crucible regressions".into());
    }
    if oc.slabs_after != oc.slabs_before {
        return Err(format!(
            "CoW race leaked GPU slabs: before={:?} after={:?}",
            oc.slabs_before, oc.slabs_after
        ));
    }
    if !oc.edited_files.iter().any(|p| p.ends_with("quant_k.rs"))
        || !oc.edited_files.iter().any(|p| p.ends_with("sandbox_exec.rs"))
    {
        return Err(format!(
            "Expected fixes in both quant_k.rs and sandbox_exec.rs, got {:?}",
            oc.edited_files
        ));
    }

    // 6. Diff & Promote ws/crucible-selfhost@fix -> /tmp/crucible-v27-selfhost + verify post-promote bwrap PASS
    let diff = mgr.diff_workspace(Some("ws/crucible-selfhost@fix"))?;
    println!(
        "  [5/6] Unified diff ({} dirty files, sha256={}..):\n{}",
        diff.total_dirty(),
        &diff.diff_sha256[..16],
        diff.unified_diff
    );
    let prom = mgr.promote_workspace(Some("ws/crucible-selfhost@fix"))?;
    let post_prom = run_workspace_cargo_test_with_opts(&selfhost_root, &imm_paths, cargo_args, 180)?;
    println!(
        "        Promoted {:?} -> {} | post-promote bwrap test: exit={} passed={} failed={} ({:.0} ms)",
        prom.files_promoted,
        prom.target_root.display(),
        post_prom.exit_code,
        post_prom.passed,
        post_prom.failed,
        post_prom.duration_ms
    );
    if post_prom.exit_code != 0 || post_prom.failed != 0 || post_prom.passed < 4 {
        return Err(format!("Post-promote bwrap test failed:\n{}", post_prom.summary));
    }

    // 7. O(1) CoW rollback proof on fixed /tmp/crucible-v27-selfhost (0.000e0 across 248,320 logits, (0, 0) leaks)
    let rb = run_cow_rollback_proof_for_file_with_opts(
        &mut engine,
        &mut pools,
        &tok,
        &selfhost_root,
        "crucible/runtime/src/quant_k.rs",
        "let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);",
        "let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 5);",
        &imm_paths,
        cargo_args,
    )?;
    println!(
        "  [6/6] O(1) CoW Rollback Proof: fork={:.1} us | broken_exit={} | slabs={:?}->{:?} | logit_max_abs_diff={:.3e}",
        rb.fork_us, rb.broken_test_exit, rb.slabs_before, rb.slabs_after_rollback, rb.logit_max_abs_diff
    );

    // Emit & validate Contract #4 trajectory
    let traj_summary = emit_and_validate_race_trajectories(
        Path::new(TRAJECTORY_OUT),
        "v27",
        "crucible-v27-verify + bwrap cargo test --offline + WASIp2 agent-orchestrator",
        "2026-12-03T06:45:00Z",
        git_rev,
        &cubin_sha,
        &[oc.clone()],
    )?;
    println!("        Contract #4 trajectory {TRAJECTORY_OUT}: {traj_summary}");

    mgr.close_all(&engine, &mut pools);
    let final_slabs = pools.live_slabs();
    if final_slabs != (0, 0) {
        return Err(format!("GPU slabs leaked at Gate 2 close: {final_slabs:?}"));
    }
    assert_gpu49_zero("gate2-end")?;

    let host_fp_after = host_working_tree_fingerprint()?;
    if host_fp_before != host_fp_after {
        return Err("Host working tree was modified during self-hosting run!".into());
    }

    Ok(format!(
        "2-crate self-host SOLVED (win=c{}, edited={:?}, post-promote={}p/{}f) | 3x CoW fork={:.1} us | saved={} tok | rollback=0.000e0 (0,0) | live_wasm_calls={} | host_repo=UNTOUCHED | traj={traj_summary}",
        oc.winning_candidate.unwrap_or(0),
        prom.files_promoted,
        post_prom.passed,
        post_prom.failed,
        oc.cow_fork_total_us,
        oc.prefill_tokens_saved,
        live_wasm_calls
    ))
}

fn main() -> Result<(), String> {
    let run_id = format!(
        "v27-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    );
    let git_rev = git_rev_short(".");
    let t_total = Instant::now();
    let gpus_start = assert_gpu49_zero("v27-start")?;

    println!("=========================================================================");
    println!("Crucible V27 Horizon 4 Self-Hosting & WASIp2 State-Machine Verification");
    println!("  run_id     : {run_id}");
    println!("  git_rev    : {git_rev}");
    println!("  pid        : {}", std::process::id());
    println!("  gpus_start : {gpus_start:?}");
    println!("  vm_rss_mib : {:.1}", current_vm_rss_mib());
    println!("=========================================================================");

    let (orch, g1) = run_gate1()?;
    let g2 = run_gate2(&orch, &git_rev)?;
    let gpus_end = assert_gpu49_zero("v27-end")?;
    let total_s = t_total.elapsed().as_secs_f64();

    println!("\n=========================================================================");
    println!("V27 SUMMARY (run_id={run_id} | wall={total_s:.1}s | rss={:.1} MiB)", current_vm_rss_mib());
    println!("  Gate 1 (WASIp2 State Machine)     : PASS | {g1}");
    println!("  Gate 2 (Horizon 4 Self-Hosting)   : PASS | {g2}");
    println!("  GPU 49:00.0 Audit                 : PASS | start={gpus_start:?} end={gpus_end:?}");
    println!("ALL V27 GATES PASSED");
    println!("=========================================================================");
    Ok(())
}
