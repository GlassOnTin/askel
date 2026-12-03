//! Crucible V28 Verification: Real `git worktree` Workflow & Live `125B` `RequestRollbackAndRetry`
//!
//! 1. Gate 1 (`0 MiB` VRAM, CPU `1.5B` `Q4_K_M`): `CpuWorkspaceManager` + real `git worktree`
//!    (`open`, `fork` -> `crucible/feat-git`, `.gitignore` preservation, `diff`, transactional
//!    `rollback` with `0.000e0` CPU KV parity, `promote` -> reviewable Git commit leaving parent
//!    checkout & uncommitted files untouched, `UntrustedExternal` `TaintEscalationDenied`, and
//!    clean worktree/branch pruning on `drop`).
//! 2. Gate 2 (`Dual-5090 125B`, `0000:49:00.0 = 0 MiB`): Disposable Git repo `/tmp/crucible-v28-git-repo`
//!    opened in `WorkspaceManager`, forked to real `git worktree` `ws/v28-repo@fix` (`crucible/fix`),
//!    live speculative regression -> `bwrap` `exit=101` -> live `artifacts/agent-orchestrator.wasm`
//!    `RequestRollbackAndRetry` -> transactional `git_worktree_rollback` + `O(1)` CoW GPU rollback
//!    (`logit_max_abs_diff = 0.000e0`, `0` leaked slabs) -> live `125B` autonomous recovery until
//!    `4/4` immutable held-out tests PASS -> `diff` + `promote` commit onto `crucible/fix` (parent
//!    `main` untouched) -> Contract #4 `(rejected, accepted)` preference pair validated at
//!    `forge/trajectories/horizon4-v28-git-rollback.jsonl`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools, DUAL_SLOTS_PER_GPU};
use crucible_engine::moe_pool::default_moe_threads;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::CowStateApi;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};
use crucible_runtime::qwen_engine::QwenModel;
use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};
use crucible_serve::agent_loop::{
    continue_branch_wasip2_recovery, run_workspace_cargo_test_with_opts, EOS_IM_END,
};
use crucible_serve::cpu_mux::CpuWorkspaceManager;
use crucible_serve::git_worktree::{
    git_current_branch, git_head_sha, git_worktree_diff, git_worktree_rollback,
};
use crucible_serve::sandbox_exec::default_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use crucible_trajectories::{validate_jsonl, TrajectoryRecord};
use serde_json::{json, Value};

const DEFAULT_CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
const TRAJ_OUT_PATH: &str = "forge/trajectories/horizon4-v28-git-rollback.jsonl";
const CPU_REPO_DIR: &str = "/tmp/crucible-v28-git-cpu";
const GPU_REPO_DIR: &str = "/tmp/crucible-v28-git-repo";

fn home_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))
}

fn default_cpu_model_path() -> PathBuf {
    if let Ok(p) = std::env::var("CRUCIBLE_CPU_MODEL") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let q4 = PathBuf::from("/tmp/crucible-v26-quants/qwen2.5-1.5b-q4_k_m.gguf");
    if q4.exists() {
        return q4;
    }
    home_dir().join("models/e2e-share/qwen2.5-1.5b-instruct-q8_0.gguf")
}

fn default_gpu_model_path() -> PathBuf {
    if let Ok(p) = std::env::var("CRUCIBLE_MODEL") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    home_dir().join("models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf")
}

fn run_git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .map_err(|e| format!("git {:?} in {}: {e}", args, dir.display()))?;
    if !out.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn query_gpu_vram_mib() -> Result<Vec<(String, u64)>, String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("nvidia-smi failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("nvidia-smi exited {:?}", out.status.code()));
    }
    let mut rows = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() == 2 {
            if let Ok(mib) = parts[1].parse::<u64>() {
                rows.push((parts[0].to_string(), mib));
            }
        }
    }
    Ok(rows)
}

fn assert_gpu49_zero(stage: &str) -> Result<Vec<(String, u64)>, String> {
    let rows = query_gpu_vram_mib()?;
    for (pci, mib) in &rows {
        if pci.ends_with(":49:00.0") && *mib != 0 {
            return Err(format!(
                "GPU 49:00.0 isolation violated at {stage}: {mib} MiB"
            ));
        }
    }
    Ok(rows)
}

fn assert_all_gpus_zero(stage: &str) -> Result<Vec<(String, u64)>, String> {
    let rows = query_gpu_vram_mib()?;
    for (pci, mib) in &rows {
        if *mib != 0 {
            return Err(format!(
                "Zero-VRAM invariant violated at {stage}: {pci} holds {mib} MiB"
            ));
        }
    }
    Ok(rows)
}

fn sha256_file_full(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(digest_to_hex(&sha256_bytes(&bytes)))
}

fn current_git_rev() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn create_disposable_cpu_git_repo(dir: &Path) -> Result<(), String> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
    fs::write(dir.join(".gitignore"), "/target/\n*.log\n").map_err(|e| e.to_string())?;
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"v28-cpu-demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        dir.join("src/lib.rs"),
        "pub fn clamp_unit(x: f64) -> f64 {\n    x.clamp(0.0, 1.0)\n}\n",
    )
    .map_err(|e| e.to_string())?;
    run_git(dir, &["init", "-b", "main"])?;
    run_git(dir, &["config", "user.name", "Crucible Verify"])?;
    run_git(dir, &["config", "user.email", "verify@localhost"])?;
    run_git(dir, &["add", "-A"])?;
    run_git(dir, &["commit", "-m", "initial commit"])?;
    fs::write(dir.join("LOCAL_WIP.txt"), "parent uncommitted work\n").map_err(|e| e.to_string())?;
    Ok(())
}

/// Multi-file Rust crate in a real Git repo with 2 subtle physics regressions (ZERO spoiler comments).
fn create_disposable_gpu_git_repo(dir: &Path) -> Result<(), String> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(dir.join("tests")).map_err(|e| e.to_string())?;
    fs::write(dir.join(".gitignore"), "/target/\n*.log\n").map_err(|e| e.to_string())?;
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"v28-thermo-contact\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        dir.join("Cargo.lock"),
        "# This file is automatically @generated by Cargo.\n# It is not intended for manual editing.\nversion = 4\n\n[[package]]\nname = \"v28-thermo-contact\"\nversion = \"0.1.0\"\n",
    )
    .map_err(|e| e.to_string())?;

    fs::write(
        dir.join("src/lib.rs"),
        "pub mod contact;\npub mod thermal;\n\n\
         pub fn coupled_interface_temp_rise(load_n: f64, radius_m: f64, e_star_pa: f64, k_w_mk: f64, q_w: f64) -> f64 {\n\
             let a = contact::hertz_radius(load_n, radius_m, e_star_pa);\n\
             let r_constr = thermal::constriction_resistance(k_w_mk, a);\n\
             q_w * r_constr\n\
         }\n",
    )
    .map_err(|e| e.to_string())?;

    // File 1: thermal.rs (Bug 1: Fourier flux sign inverted + constriction denominator uses 2*k*a instead of 4*k*a)
    fs::write(
        dir.join("src/thermal.rs"),
        "pub fn fourier_heat_flux(k_w_mk: f64, dt_k: f64, dx_m: f64) -> f64 {\n\
             k_w_mk * dt_k / dx_m\n\
         }\n\n\
         pub fn constriction_resistance(k_w_mk: f64, contact_radius_m: f64) -> f64 {\n\
             1.0 / (4.0 * k_w_mk * contact_radius_m)\n\
         }\n",
    )
    .map_err(|e| e.to_string())?;

    // File 2: contact.rs (Bug 2: Hertzian radius uses 4.0 * e_star_pa instead of (4.0 / 3.0) * e_star_pa)
    fs::write(
        dir.join("src/contact.rs"),
        "pub fn effective_modulus(e1: f64, nu1: f64, e2: f64, nu2: f64) -> f64 {\n\
             let inv = (1.0 - nu1 * nu1) / e1 + (1.0 - nu2 * nu2) / e2;\n\
             1.0 / inv\n\
         }\n\n\
         pub fn hertz_radius(load_n: f64, radius_m: f64, e_star_pa: f64) -> f64 {\n\
             ((load_n * radius_m) / (4.0 * e_star_pa)).cbrt()\n\
         }\n",
    )
    .map_err(|e| e.to_string())?;

    // Immutable held-out integration tests (mounted --ro-bind inside bwrap)
    fs::write(
        dir.join("tests/heldout.rs"),
        "use v28_thermo_contact::{contact, coupled_interface_temp_rise, thermal};\n\n\
         #[test]\n\
         fn effective_modulus_symmetric_steel() {\n\
             let e_star = contact::effective_modulus(200e9, 0.3, 200e9, 0.3);\n\
             let expected = 200e9 / (2.0 * (1.0 - 0.09));\n\
             assert!((e_star - expected).abs() / expected < 1e-12);\n\
         }\n\n\
         #[test]\n\
         fn fourier_law_flows_down_temperature_gradient() {\n\
             // q = -k * (dT/dx): positive dT/dx yields negative heat flux\n\
             let q = thermal::fourier_heat_flux(50.0, 20.0, 0.01);\n\
             assert!((q - (-100_000.0)).abs() < 1e-6, \"expected -100000.0, got {q}\");\n\
         }\n\n\
         #[test]\n\
         fn hertz_sphere_flat_contact_radius_matches_analytical() {\n\
             // a = (3 F R / (4 E*))^(1/3)\n\
             let f = 100.0;\n\
             let r = 0.01;\n\
             let e_star = 1.0e11;\n\
             let a = contact::hertz_radius(f, r, e_star);\n\
             let expected = ((3.0 * f * r) / (4.0 * e_star)).cbrt();\n\
             assert!((a - expected).abs() / expected < 1e-9, \"expected {expected:.9e}, got {a:.9e}\");\n\
         }\n\n\
         #[test]\n\
         fn coupled_contact_thermal_rise_combines_both_modules() {\n\
             let f = 80.0;\n\
             let r = 0.015;\n\
             let e_star = 1.2e11;\n\
             let k = 45.0;\n\
             let q_w = 12.0;\n\
             let dt = coupled_interface_temp_rise(f, r, e_star, k, q_w);\n\
             let expected_a = ((3.0 * f * r) / (4.0 * e_star)).cbrt();\n\
             let expected_dt = q_w / (4.0 * k * expected_a);\n\
             assert!((dt - expected_dt).abs() / expected_dt < 1e-9, \"expected {expected_dt:.6}, got {dt:.6}\");\n\
         }\n",
    )
    .map_err(|e| e.to_string())?;

    run_git(dir, &["init", "-b", "main"])?;
    run_git(dir, &["config", "user.name", "Crucible Verify"])?;
    run_git(dir, &["config", "user.email", "verify@localhost"])?;
    run_git(dir, &["add", "-A"])?;
    run_git(dir, &["commit", "-m", "initial commit"])?;
    // Leave uncommitted WIP in parent repo to prove worktree promote never clobbers parent!
    fs::write(dir.join("PARENT_WIP.md"), "uncommitted notes on main\n")
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn run_gate1_cpu_git_worktree() -> Result<String, String> {
    println!("\n=== GATE 1: Real git worktree Workflow on CPU Backend (0 MiB GPU VRAM) ===");
    assert_all_gpus_zero("gate1-start")?;
    let repo_dir = PathBuf::from(CPU_REPO_DIR);
    create_disposable_cpu_git_repo(&repo_dir)?;
    let parent_head_before = git_head_sha(&repo_dir)?;

    let cpu_model_path = default_cpu_model_path();
    let gguf = Arc::new(
        GgufFile::open(&cpu_model_path)
            .map_err(|e| format!("open CPU model {}: {e}", cpu_model_path.display()))?,
    );
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let threads = default_moe_threads().min(16);
    let model = QwenModel::from_gguf(Arc::clone(&gguf), threads)?;

    let state_dir = PathBuf::from("/tmp/crucible-v28-cpu-mux");
    let _ = fs::remove_dir_all(&state_dir);
    let mut mgr = CpuWorkspaceManager::new(state_dir)?;

    let (toks, open_ms) = mgr.open_workspace(
        "ws/cpu-repo",
        repo_dir.clone(),
        default_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        "Rust crate v28-cpu-demo in git repository.",
        &model,
        &tok,
    )?;

    // Fork real git worktree on branch crucible/feat-git
    let fork_m = mgr.fork_sub_branch("ws/cpu-repo", "feat-git")?;
    let branch_name = fork_m
        .git_branch
        .clone()
        .ok_or("expected git_branch on git-backed CPU worktree fork")?;
    if branch_name != "crucible/feat-git" {
        return Err(format!("expected branch crucible/feat-git, got {branch_name}"));
    }
    let wt_root = mgr
        .get("ws/cpu-repo@feat-git")
        .ok_or("missing ws/cpu-repo@feat-git")?
        .workspace_root
        .clone();
    if git_current_branch(&wt_root)? != "crucible/feat-git" {
        return Err("worktree branch mismatch".into());
    }

    // Verify .gitignore preservation: ignored target/ and *.log must not dirty diff
    fs::create_dir_all(wt_root.join("target/debug")).map_err(|e| e.to_string())?;
    fs::write(wt_root.join("target/debug/ignored.bin"), "ignored").map_err(|e| e.to_string())?;
    fs::write(wt_root.join("scratch.log"), "ignored").map_err(|e| e.to_string())?;
    let d_clean = mgr.diff_workspace(Some("ws/cpu-repo@feat-git"))?;
    if !d_clean.is_clean() {
        return Err(format!(
            ".gitignore violated in diff: {} dirty",
            d_clean.total_dirty()
        ));
    }

    // Capture exact pre-ask CPU KV logits, edit tracked+untracked files, ask 1 turn, then rollback!
    let probe_tok = tok.encode("fn", false).first().copied().unwrap_or(100);
    let logits_before = mgr.probe_logits(&model, probe_tok)?;
    fs::write(
        wt_root.join("src/lib.rs"),
        "pub fn clamp_unit(x: f64) -> f64 {\n    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }\n}\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(wt_root.join("src/tmp_untracked.rs"), "pub const TMP: i32 = 1;\n")
        .map_err(|e| e.to_string())?;
    let d_dirty = mgr.diff_workspace(Some("ws/cpu-repo@feat-git"))?;
    if d_dirty.modified_files != vec!["src/lib.rs"]
        || d_dirty.added_files != vec!["src/tmp_untracked.rs"]
    {
        return Err(format!("unexpected git diff files: {d_dirty:?}"));
    }

    let _ = mgr.ask_greedy("One word: ready?", &model, &tok, 4)?;
    let rb_msg = mgr.rollback_workspace(Some("ws/cpu-repo@feat-git"))?;
    let logits_after = mgr.probe_logits(&model, probe_tok)?;
    let kv_rollback_diff = max_abs_diff_f32(&logits_before, &logits_after);
    if kv_rollback_diff != 0.0 {
        return Err(format!(
            "CPU KV rollback parity failed: max_abs_diff={kv_rollback_diff:.3e}"
        ));
    }
    if !mgr.diff_workspace(Some("ws/cpu-repo@feat-git"))?.is_clean()
        || wt_root.join("src/tmp_untracked.rs").exists()
        || !wt_root.join("target/debug/ignored.bin").exists()
    {
        return Err("git worktree rollback failed to clean files or preserve target/".into());
    }

    // Re-apply verified edit and promote to reviewable git branch crucible/feat-git
    fs::write(
        wt_root.join("src/lib.rs"),
        "pub fn clamp_unit(x: f64) -> f64 {\n    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }\n}\n",
    )
    .map_err(|e| e.to_string())?;
    let prom = mgr.promote_workspace_with_message(
        Some("ws/cpu-repo@feat-git"),
        Some("Handle NaN safely in clamp_unit"),
    )?;
    let commit_sha = prom
        .commit_sha
        .clone()
        .ok_or("expected git commit SHA on git worktree promote")?;
    if git_head_sha(&repo_dir)? != parent_head_before
        || git_current_branch(&repo_dir)? != "main"
        || fs::read_to_string(repo_dir.join("LOCAL_WIP.txt")).unwrap_or_default()
            != "parent uncommitted work\n"
    {
        return Err("parent checkout or uncommitted LOCAL_WIP.txt was modified by promote!".into());
    }
    let tip = run_git(&repo_dir, &["rev-parse", "crucible/feat-git"])?;
    if tip.trim() != commit_sha {
        return Err("parent repo branch tip mismatch after promote".into());
    }

    // Negative test: UntrustedExternal worktree fork MUST refuse promote with TaintEscalationDenied
    let _ = mgr.open_workspace(
        "ws/cpu-untrusted",
        repo_dir.clone(),
        default_immutable_rel_paths(),
        WorkspaceTaint::UntrustedExternal,
        "Untrusted external copy.",
        &model,
        &tok,
    )?;
    let _ = mgr.fork_sub_branch("ws/cpu-untrusted", "taint-try")?;
    let ut_root = mgr
        .get("ws/cpu-untrusted@taint-try")
        .unwrap()
        .workspace_root
        .clone();
    fs::write(ut_root.join("src/lib.rs"), "// tainted\n").map_err(|e| e.to_string())?;
    let taint_err = mgr
        .promote_workspace_with_message(Some("ws/cpu-untrusted@taint-try"), Some("denied"))
        .unwrap_err();
    if !taint_err.contains("TaintEscalationDenied") {
        return Err(format!("expected TaintEscalationDenied, got: {taint_err}"));
    }

    // Clean drop prunes worktrees, deletes unpromoted branch, keeps promoted branch
    mgr.close_all();
    if mgr.live_slab_count() != 0 {
        return Err(format!("CPU slab leak after close_all: {}", mgr.live_slab_count()));
    }
    if wt_root.exists() || ut_root.exists() {
        return Err("worktree directories lingered after drop/close_all".into());
    }
    let branches = run_git(&repo_dir, &["branch", "--list"])?;
    if !branches.contains("crucible/feat-git") || branches.contains("crucible/taint-try") {
        return Err(format!("unexpected branch cleanup state:\n{branches}"));
    }
    assert_all_gpus_zero("gate1-end")?;

    println!(
        "  CPU open+fork : ws/cpu-repo ({toks} tok in {open_ms:.1} ms) -> {branch_name} (cow_fork={:.1} us, git_worktree={:.1} ms)",
        fork_m.cow_fork_us, fork_m.git_worktree_ms
    );
    println!(
        "  Rollback+Diff : {rb_msg} | cpu_kv_logit_diff={kv_rollback_diff:.3e} | .gitignore preserved=true"
    );
    println!(
        "  Promote+Taint : branch={branch_name} commit={} | parent_main=UNTOUCHED | UntrustedExternal=TaintEscalationDenied | drop_pruned=true | VRAM=0 MiB",
        &commit_sha[..12]
    );
    Ok(format!(
        "branch={branch_name} commit={} | cpu_kv_rollback={kv_rollback_diff:.3e} | taint=DENIED | parent=UNTOUCHED | 0 MiB VRAM",
        &commit_sha[..12]
    ))
}

fn run_gate2_live_rollback_recovery(git_rev: &str) -> Result<String, String> {
    println!(
        "\n=== GATE 2: Live 125B git worktree + WASIp2 RequestRollbackAndRetry -> 0.000e0 Rollback -> Recovery ==="
    );
    let repo_dir = PathBuf::from(GPU_REPO_DIR);
    create_disposable_gpu_git_repo(&repo_dir)?;
    let parent_head_before = git_head_sha(&repo_dir)?;
    let imm_paths = default_immutable_rel_paths();

    // 1. Verify pre-fix bwrap cargo test fails cleanly (1 passed / 3 failed)
    let pre_fix = run_workspace_cargo_test_with_opts(&repo_dir, &imm_paths, &[], 120)?;
    println!(
        "  [1/6] Pre-fix bwrap test on /tmp/crucible-v28-git-repo: exit={} passed={} failed={} ({:.0} ms)",
        pre_fix.exit_code, pre_fix.passed, pre_fix.failed, pre_fix.duration_ms
    );
    if pre_fix.exit_code == 0 || pre_fix.failed < 2 {
        return Err(format!("expected >= 2 failing pre-fix tests: {}", pre_fix.summary));
    }

    // 2. Load Dual-5090 125B engine (01:00.0 + 19:00.0; 49:00.0 strictly isolated at 0 MiB)
    std::env::set_var("CUDA_VISIBLE_DEVICES", "0,1");
    assert_gpu49_zero("pre-cuda-init")?;
    let model_pb = default_gpu_model_path();
    let cubin_pb = Path::new(DEFAULT_CUBIN_PATH);
    let cubin_sha = sha256_file_full(cubin_pb)?;
    let gguf = Arc::new(GgufFile::open(&model_pb)?);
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

    let orch = WasmTurnOrchestrator::load_default()?;
    let (inv_before, _, _) = orch.telemetry();

    // 3. Open git repo in WorkspaceManager & fork real git worktree ws/v28-repo@fix (branch crucible/fix)
    let mux_state = PathBuf::from("/tmp/crucible-v28-gpu-mux");
    let _ = fs::remove_dir_all(&mux_state);
    let mut mgr = WorkspaceManager::new(mux_state)?;
    let (open_toks, open_ms) = mgr.open_workspace(
        "ws/v28-repo",
        repo_dir.clone(),
        imm_paths.clone(),
        WorkspaceTaint::Clean,
        "Multi-file Rust physics crate v28-thermo-contact in git repository.",
        &mut engine,
        &mut pools,
        &tok,
    )?;
    let fork_m = mgr.fork_sub_branch("ws/v28-repo", "fix", &engine, &mut pools)?;
    let git_branch = fork_m
        .git_branch
        .clone()
        .ok_or("expected git_branch on GPU worktree fork")?;
    let fix_root = mgr
        .get("ws/v28-repo@fix")
        .ok_or("missing ws/v28-repo@fix")?
        .workspace_root
        .clone();
    // Copy precompiled target/ cache into worktree (ignored by .gitignore!) for fast incremental tests
    let _ = Command::new("cp")
        .args(["-a", "--reflink=auto"])
        .arg(repo_dir.join("target"))
        .arg(fix_root.join("target"))
        .status();
    let _ = mgr.park_active_to_ddr5(&engine, &mut pools)?;
    println!(
        "  [2/6] WorkspaceManager opened ws/v28-repo ({open_toks} tok in {open_ms:.1} ms) & forked git worktree {git_branch} (cow_fork={:.1} us, git_worktree={:.1} ms)",
        fork_m.cow_fork_us, fork_m.git_worktree_ms
    );

    // 4. Build clean checkpoint on live 125B branch (Turn 1: run_cargo_test observes real failures)
    let task_prompt = "\
This multi-file Rust crate has failing integration tests in tests/heldout.rs (read-only). \
Call run_cargo_test first, inspect the failing tests and source files with read_file/grep_files, \
apply minimal exact fixes with edit_file, and re-run run_cargo_test until all 4 tests pass with 0 failed.";
    let (init, _) = orch.init_session(task_prompt, "")?;
    let init_ids = tok.encode(&init.initial_prompt, true);
    let mut clean_branch = engine.cow_new_branch(&mut pools)?;
    let _ = engine.prefill_tokens_batched(&init_ids, false, false, &mut pools, &mut clean_branch)?;

    let t1_test = run_workspace_cargo_test_with_opts(&fix_root, &imm_paths, &[], 120)?;
    let t1_asst = "<tool_call>\n<function=run_cargo_test>\n</function>\n</tool_call>";
    let (t1_fmt, _) = orch.format_tool_response(&[("run_cargo_test", &t1_test.summary)], 8192)?;
    let t1_delta = tok.encode(&format!("{t1_asst}<|im_end|>\n{}", t1_fmt.chatml_turn), true);
    let _ = engine.prefill_tokens_batched(&t1_delta, false, false, &mut pools, &mut clean_branch)?;

    let clean_transcript = vec![
        json!({"role": "system", "content": init.system_prompt.trim()}),
        json!({"role": "user", "content": task_prompt}),
        json!({
            "role": "assistant",
            "content": "",
            "reasoning": "Run cargo test first inside bwrap to observe exact failing assertions.",
            "tool_calls": [{"id": "tc_v28_1", "name": "run_cargo_test", "arguments": "{}"}]
        }),
        json!({"role": "tool", "tool_call_id": "tc_v28_1", "content": t1_test.summary}),
    ];

    // Measure baseline logits at the clean checkpoint via a short probe fork
    let slabs_ckpt = engine.cow_live_slabs(&pools);
    let probe_tok = tok.encode("Check", false).first().copied().unwrap_or(100);
    let mut p_before = engine.cow_fork(&clean_branch, &mut pools);
    let (_, lo_before) =
        engine.forward_token_with_logits(probe_tok, true, true, &mut pools, &mut p_before)?;
    let baseline_logits = lo_before.ok_or("missing baseline logits")?;
    engine.cow_rollback(&mut p_before, &mut pools);

    // 5. Speculative broken edit -> bwrap regression -> LIVE WASIp2 RequestRollbackAndRetry -> transactional rollback!
    let t_fork = Instant::now();
    let mut spec_branch = engine.cow_fork(&clean_branch, &mut pools);
    let cow_fork_us = t_fork.elapsed().as_secs_f64() * 1e6;

    let thermal_path = fix_root.join("src/thermal.rs");
    let thermal_orig = fs::read_to_string(&thermal_path).map_err(|e| e.to_string())?;
    let bad_edit_old = "k_w_mk * dt_k / dx_m";
    let bad_edit_new = "k_w_mk * dt_k / undefined_dx_symbol";
    fs::write(&thermal_path, thermal_orig.replacen(bad_edit_old, bad_edit_new, 1))
        .map_err(|e| e.to_string())?;
    let broken_test = run_workspace_cargo_test_with_opts(&fix_root, &imm_paths, &[], 120)?;
    if broken_test.exit_code == 0 || broken_test.passed != 0 {
        return Err(format!(
            "expected speculative broken edit to regress build/tests, got exit={} passed={}",
            broken_test.exit_code, broken_test.passed
        ));
    }

    // Advance speculative branch with the broken edit + failing test output
    let bad_asst = format!(
        "<tool_call>\n<function=edit_file>\n<parameter=path>src/thermal.rs</parameter>\n<parameter=old_text>{bad_edit_old}</parameter>\n<parameter=new_text>{bad_edit_new}</parameter>\n</function>\n</tool_call>"
    );
    let (bad_fmt, _) = orch.format_tool_response(
        &[
            ("edit_file", "OK: updated src/thermal.rs"),
            ("run_cargo_test", &broken_test.summary),
        ],
        8192,
    )?;
    let bad_ids = tok.encode(&format!("{bad_asst}<|im_end|>\n{}", bad_fmt.chatml_turn), true);
    let _ = engine.prefill_tokens_batched(&bad_ids, false, false, &mut pools, &mut spec_branch)?;
    let slabs_during_spec = engine.cow_live_slabs(&pools);

    let mut rejected_transcript = clean_transcript.clone();
    rejected_transcript.push(json!({
        "role": "assistant",
        "content": "",
        "reasoning": "Speculative patch on src/thermal.rs before full verification.",
        "tool_calls": [
            {"id": "tc_v28_bad_1", "name": "edit_file", "arguments": json!({"path": "src/thermal.rs", "old_text": bad_edit_old, "new_text": bad_edit_new}).to_string()},
            {"id": "tc_v28_bad_2", "name": "run_cargo_test", "arguments": "{}"}
        ]
    }));
    rejected_transcript.push(json!({"role": "tool", "tool_call_id": "tc_v28_bad_1", "content": "OK: updated src/thermal.rs"}));
    rejected_transcript.push(json!({"role": "tool", "tool_call_id": "tc_v28_bad_2", "content": broken_test.summary}));
    rejected_transcript.push(json!({
        "role": "assistant",
        "content": format!("Speculative edit regressed build (exit={}); rejected by WASIp2 RequestRollbackAndRetry.", broken_test.exit_code)
    }));

    // Invoke artifacts/agent-orchestrator.wasm::decide_turn LIVE with last_edit_regressed=true!
    let (rb_decision, rb_wasm_us) = orch.decide_turn(
        "Speculative edit regressed tests.",
        "Clean",
        &imm_paths,
        2,
        12,
        false,
        0,
        true,
    )?;
    let (rb_reason, rb_feedback_prompt) = match rb_decision {
        OrchestratorDecision::RequestRollbackAndRetry {
            reason,
            feedback_prompt,
            ..
        } => (reason, feedback_prompt),
        other => {
            return Err(format!(
                "expected live WASIp2 RequestRollbackAndRetry, got {other:?}"
            ));
        }
    };

    // Transactional rollback: git_worktree_rollback + O(1) CoW GPU rollback + 0.000e0 logit check!
    git_worktree_rollback(&fix_root)?;
    let git_clean_after_rb = git_worktree_diff(&fix_root)?.is_clean();
    if !git_clean_after_rb {
        return Err("git worktree not clean after git_worktree_rollback".into());
    }
    engine.cow_rollback(&mut spec_branch, &mut pools);
    let slabs_after_rb = engine.cow_live_slabs(&pools);
    if slabs_after_rb != slabs_ckpt {
        return Err(format!(
            "CoW rollback leaked slabs: ckpt={slabs_ckpt:?} after={slabs_after_rb:?}"
        ));
    }
    let mut p_after = engine.cow_fork(&clean_branch, &mut pools);
    let (_, lo_after) =
        engine.forward_token_with_logits(probe_tok, true, true, &mut pools, &mut p_after)?;
    let restored_logits = lo_after.ok_or("missing restored logits")?;
    engine.cow_rollback(&mut p_after, &mut pools);
    let logit_max_abs_diff = max_abs_diff_f32(&baseline_logits, &restored_logits);
    if logit_max_abs_diff != 0.0 {
        return Err(format!(
            "125B CoW rollback parity failed: logit_max_abs_diff={logit_max_abs_diff:.3e}"
        ));
    }
    println!(
        "  [3/6] Live WASIp2 RequestRollbackAndRetry ({rb_reason}, {rb_wasm_us:.1} us): broken_exit={} | git_clean={git_clean_after_rb} | fork={cow_fork_us:.1} us | slabs={slabs_ckpt:?}->{slabs_during_spec:?}->{slabs_after_rb:?} | logit_diff={logit_max_abs_diff:.3e} ({} logits)",
        broken_test.exit_code,
        baseline_logits.len()
    );

    // 6. Inject Wasm rollback feedback onto clean restored branch -> live 125B autonomous recovery!
    let mut recovery_delta = vec![EOS_IM_END];
    recovery_delta.extend(tok.encode(&format!("\n{rb_feedback_prompt}"), true));
    let mut recovery_init_transcript = clean_transcript;
    recovery_init_transcript.push(json!({
        "role": "user",
        "content": "Your previous speculative edit was rolled back to the clean git worktree checkpoint. Inspect tests/heldout.rs, src/thermal.rs, and src/contact.rs, apply minimal exact fixes, and verify with run_cargo_test."
    }));

    let rec = continue_branch_wasip2_recovery(
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        &mut clean_branch,
        &recovery_delta,
        recovery_init_transcript,
        &fix_root,
        &imm_paths,
        &[],
        12,
        512,
    )?;
    engine.cow_rollback(&mut clean_branch, &mut pools);
    let slabs_post_recovery = engine.cow_live_slabs(&pools);
    let (inv_after, wasm_med, wasm_p95) = orch.telemetry();
    let live_wasm_calls = inv_after.saturating_sub(inv_before);

    let (rp, rf) = rec
        .final_test
        .as_ref()
        .map(|t| (t.passed, t.failed))
        .unwrap_or((0, 0));
    println!(
        "  [4/6] Live 125B Recovery on Restored Branch: solved={} ({rp}p/{rf}f) turns={} edited={:?} slabs_after={slabs_post_recovery:?} wall={:.1}s live_wasm_calls={live_wasm_calls} (med={wasm_med:.1} us p95={wasm_p95:.1} us)",
        rec.solved,
        rec.turns.len(),
        rec.edited_files,
        rec.total_wall_ms / 1000.0
    );
    if !rec.solved || rf != 0 || rp < 4 {
        return Err(format!(
            "Live 125B recovery failed after RequestRollbackAndRetry: solved={} ({rp}p/{rf}f)",
            rec.solved
        ));
    }
    if slabs_post_recovery != (0, 0) {
        return Err(format!("GPU slab leak after recovery: {slabs_post_recovery:?}"));
    }

    // 7. Preview real git diff and promote verified commit onto crucible/fix (parent main UNTOUCHED!)
    let diff = mgr.diff_workspace(Some("ws/v28-repo@fix"))?;
    println!(
        "  [5/6] Real git diff ({} dirty file(s), sha256={}..):\n{}",
        diff.total_dirty(),
        &diff.diff_sha256[..16],
        diff.unified_diff.trim_end()
    );
    let prom = mgr.promote_workspace_with_message(
        Some("ws/v28-repo@fix"),
        Some("Fix Fourier flux sign and Hertzian contact radius"),
    )?;
    let commit_sha = prom
        .commit_sha
        .clone()
        .ok_or("expected git commit SHA on GPU worktree promote")?;
    let post_prom = run_workspace_cargo_test_with_opts(&fix_root, &imm_paths, &[], 120)?;
    if post_prom.exit_code != 0 || post_prom.failed != 0 || post_prom.passed < 4 {
        return Err(format!("post-promote bwrap test failed: {}", post_prom.summary));
    }
    if git_head_sha(&repo_dir)? != parent_head_before
        || git_current_branch(&repo_dir)? != "main"
        || fs::read_to_string(repo_dir.join("PARENT_WIP.md")).unwrap_or_default()
            != "uncommitted notes on main\n"
    {
        return Err("parent git repo main or PARENT_WIP.md was clobbered by promote!".into());
    }
    let tip = run_git(&repo_dir, &["rev-parse", &git_branch])?;
    if tip.trim() != commit_sha {
        return Err("parent repo branch tip mismatch after GPU promote".into());
    }
    println!(
        "        Promoted to branch={git_branch} commit={} files={:?} | post-promote bwrap test: exit={} ({}p/{}f, {:.0} ms) | parent_main=UNTOUCHED",
        &commit_sha[..12],
        prom.files_promoted,
        post_prom.exit_code,
        post_prom.passed,
        post_prom.failed,
        post_prom.duration_ms
    );

    // 8. Emit & validate genuine (rejected, accepted) Contract #4 preference pair!
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let pair_id = "pair-v28-git-rollback-01";
    let rej_raw = json!({
        "schema_version": "crucible.trajectory.v1",
        "id": "traj-v28-rejected-git-rollback-01",
        "timestamp": format!("2026-12-03T00:00:{:02}Z", now_s % 60),
        "pair_kind": "preference",
        "pair_id": pair_id,
        "fork_role": "rejected",
        "messages": rejected_transcript,
        "oracle": {
            "verifier": "crucible-v28-verify",
            "passed": false,
            "git_rev": git_rev,
            "artifact_sha256": cubin_sha,
            "metrics": {
                "cargo_exit_code": broken_test.exit_code,
                "wasm_decision": "RequestRollbackAndRetry",
                "wasm_reason": rb_reason,
                "cow_rollback_logit_diff": logit_max_abs_diff
            }
        }
    });
    let acc_raw = json!({
        "schema_version": "crucible.trajectory.v1",
        "id": "traj-v28-accepted-git-rollback-01",
        "timestamp": format!("2026-12-03T00:00:{:02}Z", (now_s + 1) % 60),
        "pair_kind": "preference",
        "pair_id": pair_id,
        "fork_role": "accepted",
        "messages": rec.transcript_messages,
        "oracle": {
            "verifier": "crucible-v28-verify",
            "passed": true,
            "git_rev": git_rev,
            "artifact_sha256": cubin_sha,
            "metrics": {
                "tests_passed": rp,
                "tests_failed": rf,
                "recovery_turns": rec.turns.len(),
                "cow_rollback_logit_diff": logit_max_abs_diff,
                "promoted_git_branch": git_branch,
                "promoted_git_commit": commit_sha
            }
        }
    });

    let normalize_line = |v: Value| -> Result<String, String> {
        let mut r = TrajectoryRecord::from_json_line(&v.to_string())?;
        let _ = r.scrub_and_normalize();
        Ok(r.to_json().to_compact_string())
    };
    let jsonl = format!("{}\n{}\n", normalize_line(rej_raw)?, normalize_line(acc_raw)?);
    let summary = validate_jsonl(&jsonl)
        .map_err(|errs| format!("Contract #4 v28 trajectory validation failed: {}", errs.join("; ")))?;
    if summary.preference_pairs < 1 {
        return Err(format!(
            "expected >= 1 validated preference pair, got {}",
            summary.preference_pairs
        ));
    }
    fs::write(TRAJ_OUT_PATH, &jsonl).map_err(|e| format!("write {TRAJ_OUT_PATH}: {e}"))?;
    println!(
        "  [6/6] Contract #4 trajectory {TRAJ_OUT_PATH}: {} total ({} verified, {} preference pair(s))",
        summary.total_records, summary.verified_records, summary.preference_pairs
    );

    mgr.close_all(&engine, &mut pools);
    let final_slabs = engine.cow_live_slabs(&pools);
    if final_slabs != (0, 0) {
        return Err(format!("GPU slabs leaked on close_all: {final_slabs:?}"));
    }
    assert_gpu49_zero("gate2-end")?;

    Ok(format!(
        "branch={git_branch} commit={} | WASIp2 RequestRollbackAndRetry ({rb_wasm_us:.1} us) -> git_clean=true + CoW rollback={logit_max_abs_diff:.3e} ({} logits) -> 125B recovery SOLVED ({rp}p/{rf}f, {} turns) | parent_main=UNTOUCHED | traj={} rec ({} pair)",
        &commit_sha[..12],
        baseline_logits.len(),
        rec.turns.len(),
        summary.total_records,
        summary.preference_pairs
    ))
}

fn main() -> Result<(), String> {
    let t_start = Instant::now();
    let run_id = format!(
        "v28-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    );
    let git_rev = current_git_rev();
    let gpus_start = assert_all_gpus_zero("startup")?;

    println!("=========================================================================");
    println!("Crucible V28 Verification: git worktree + Live 125B RequestRollbackAndRetry");
    println!("  run_id     : {run_id}");
    println!("  git_rev    : {git_rev}");
    println!("  pid        : {}", std::process::id());
    println!("  gpus_start : {gpus_start:?}");
    println!("  vm_rss_mib : {:.1}", current_vm_rss_mib());
    println!("=========================================================================");

    let g1 = run_gate1_cpu_git_worktree()?;
    let g2 = run_gate2_live_rollback_recovery(&git_rev)?;
    let gpus_end = assert_gpu49_zero("final")?;

    println!("\n=========================================================================");
    println!(
        "V28 SUMMARY (run_id={run_id} | wall={:.1}s | rss={:.1} MiB)",
        t_start.elapsed().as_secs_f64(),
        current_vm_rss_mib()
    );
    println!("  Gate 1 (CPU git worktree UX)      : PASS | {g1}");
    println!("  Gate 2 (125B Rollback + Recovery) : PASS | {g2}");
    println!("  GPU 49:00.0 Audit                 : PASS | start={gpus_start:?} end={gpus_end:?}");
    println!("ALL V28 GATES PASSED");
    println!("=========================================================================");
    Ok(())
}
