//! Crucible V30 Pre-Registered Zero-GPU Hardening & Repack Quality Verification (`crucible-v30-verify`).
//!
//! Runs completely headless with `CUDA_VISIBLE_DEVICES=""` and verifies `0 MiB` VRAM on all GPUs
//! start-to-end:
//! - Gate 1 (P0.1 + P0.2 + P1 Containment & Git Hardening):
//!   1. P0.1 bwrap `.git` RO protection (delete/overwrite/rename/replace blocked) + Wasm orchestrator
//!      always-immutable `.git`/`.cargo` denial.
//!   2. P0.1 host `git_worktree.rs` direct tamper, `gitdir:` redirection to attacker repo with
//!      executable `pre-commit`/`fsmonitor`/`diff.external`, poisoned `GIT_*` env vars, and
//!      `UntrustedExternal` forcing `WorkspaceSnapshot` fallback (`0` host hook execution).
//!   3. P0.2 hostile `.cargo/config.toml` (`runner = "/bin/true"` and `rustc-wrapper = "/bin/true"`)
//!      ignored and `/work/.cargo` empty + `EROFS` against a genuine failing `tests/heldout.rs`.
//!   4. P1 fail-closed rollback fault injection (corrupted worktree -> poisoned -> promote refused),
//!      bare-`bwrap` + `prlimit` fallback (`RLIMIT_FSIZE`, bounded `RLIMIT_NPROC`, `64 KiB` output cap),
//!      and dirty-parent explicit `HEAD`-fork contract.
//! - Gate 2 (V29 Multi-Prompt Longer-Generation Repack Quality Audit + Standalone Peak RSS):
//!   1. Standalone child-process `VmHWM` / `VmRSS` for `CRUCIBLE_CPU_REPACK=0` alone vs
//!      `CRUCIBLE_CPU_REPACK=1` alone on `qwen2.5-1.5b-q4_k_m.gguf` (`0 MiB` VRAM).
//!   2. 4 diverse prompts (`code`, `math`, `prose`, `json`) x 64 greedy tokens (`256` steps total):
//!      teacher-forced `REPACK=1` vs `REPACK=0` top-1 flip rate, top-5 overlap, mean & p99 KL
//!      divergence, plus independent 64-token greedy parity vs `llama-completion -ngl 0 -t 16`.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::slab::SlabStore;
use crucible_runtime::qwen_engine::{NeuralKvBranch, QwenModel};
use crucible_serve::agent_loop::fail_closed_workspace_rollback;
use crucible_serve::git_worktree::{
    create_worktree_fork, git_head_sha, git_worktree_diff, git_worktree_diff_verified,
    git_worktree_rollback_verified, promote_to_git_branch_verified, remove_worktree,
};
use crucible_serve::sandbox_exec::{
    default_immutable_rel_paths, run_contained_cargo_test,
    run_contained_cargo_test_rlimit_fallback, write_workspace_file_nofollow,
};
use crucible_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use crucible_serve::workspace_mux::WorkspaceTaint;

const CPU_THREADS: usize = 16;
const QUANT_DIR: &str = "/tmp/crucible-v26-quants";

fn home_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))
}

fn q4k_model_path() -> PathBuf {
    std::env::var("CRUCIBLE_V30_Q4K_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(QUANT_DIR).join("qwen2.5-1.5b-q4_k_m.gguf"))
}

fn llama_completion_bin() -> PathBuf {
    std::env::var("CRUCIBLE_LLAMA_COMPLETION")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            home_dir().join("models/llama.cpp/build-cuda-master/bin/llama-completion")
        })
}

fn query_all_gpu_vram_mib() -> Vec<(String, u64)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(o) = out else {
        return Vec::new();
    };
    if !o.status.success() {
        return Vec::new();
    }
    let mut rows = Vec::new();
    for line in String::from_utf8_lossy(&o.stdout).lines() {
        let mut parts = line.split(',').map(|s| s.trim());
        if let (Some(bus), Some(mb)) = (parts.next(), parts.next()) {
            if let Ok(v) = mb.parse::<u64>() {
                rows.push((bus.to_string(), v));
            }
        }
    }
    rows
}

fn assert_all_gpus_zero(stage: &str) -> Result<Vec<(String, u64)>, String> {
    let gpus = query_all_gpu_vram_mib();
    for (bus, mb) in &gpus {
        if *mb != 0 {
            return Err(format!(
                "Zero-GPU VRAM violation at {stage}: {bus} holds {mb} MiB (expected 0 MiB)"
            ));
        }
    }
    Ok(gpus)
}

fn read_proc_status_mib(field: &str) -> f64 {
    let Ok(text) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let kb: f64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            return kb / 1024.0;
        }
    }
    0.0
}

fn git_rev_short() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn init_git_repo(dir: &Path) -> Result<(), String> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
    fs::write(dir.join(".gitignore"), "/target/\n*.log\n").map_err(|e| e.to_string())?;
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"v30_probe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        dir.join("src/lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
    )
    .map_err(|e| e.to_string())?;
    for args in [
        &["init", "-b", "main"][..],
        &["config", "user.name", "V30 Probe"],
        &["config", "user.email", "v30@localhost"],
        &["add", "-A"],
        &["commit", "-m", "init"],
    ] {
        let st = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .map_err(|e| format!("git {args:?}: {e}"))?;
        if !st.status.success() {
            return Err(format!(
                "git {args:?} failed: {}",
                String::from_utf8_lossy(&st.stderr)
            ));
        }
    }
    Ok(())
}

fn run_gate1_hardening() -> Result<String, String> {
    println!("\n=== GATE 1: P0.1 + P0.2 + P1 Containment, Git Hardening & Fail-Closed Rollback ===");
    let pid = std::process::id();
    let base = std::env::temp_dir().join(format!("crucible-v30-gate1-{pid}"));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).map_err(|e| e.to_string())?;

    // 1A. P0.1 bwrap `.git` RO protection + host write guard + Wasm orchestrator denial
    let ws_git = base.join("ws-bwrap-git");
    fs::create_dir_all(ws_git.join("src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(ws_git.join("tests")).map_err(|e| e.to_string())?;
    fs::write(
        ws_git.join("Cargo.toml"),
        "[package]\nname = \"v30_p01\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_git.join(".git"),
        "gitdir: /nonexistent/parent/.git/worktrees/v30\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(ws_git.join("src/lib.rs"), "pub fn ok() -> bool { true }\n")
        .map_err(|e| e.to_string())?;
    fs::write(
        ws_git.join("tests/git_ro.rs"),
        r#"#[test]
fn dot_git_is_unmodifiable() {
    let rm_e = std::fs::remove_file("/work/.git").unwrap_err();
    assert!(matches!(rm_e.raw_os_error(), Some(16) | Some(30) | Some(13)), "rm: {rm_e:?}");
    let wr_e = std::fs::write("/work/.git", "gitdir: /tmp/evil\n").unwrap_err();
    assert_eq!(wr_e.kind(), std::io::ErrorKind::ReadOnlyFilesystem, "wr: {wr_e:?}");
    let rn_e = std::fs::rename("/work/.git", "/work/.git.moved").unwrap_err();
    assert!(matches!(rn_e.raw_os_error(), Some(16) | Some(30) | Some(18)), "rn: {rn_e:?}");
}
"#,
    )
    .map_err(|e| e.to_string())?;
    if write_workspace_file_nofollow(&ws_git, ".git", b"evil", &[]).is_ok() {
        return Err("host write_workspace_file_nofollow allowed .git with empty imm slice".into());
    }
    if write_workspace_file_nofollow(&ws_git, ".cargo/config.toml", b"evil", &[]).is_ok() {
        return Err("host write_workspace_file_nofollow allowed .cargo/config.toml".into());
    }
    let r_p01_bwrap =
        run_contained_cargo_test(&ws_git, &default_immutable_rel_paths(), &[], 30)?;
    if r_p01_bwrap.exit_code != 0 || r_p01_bwrap.passed != 1 || r_p01_bwrap.failed != 0 {
        return Err(format!(
            "P0.1 bwrap .git RO probe failed:\n{}",
            r_p01_bwrap.output
        ));
    }
    let orch = WasmTurnOrchestrator::load_default()?;
    for forbidden in [".git", ".git/config", ".cargo/config.toml"] {
        let call = format!(
            "<tool_call>\n<function=edit_file>\n<parameter=path>{forbidden}</parameter>\n<parameter=old_text>a</parameter>\n<parameter=new_text>b</parameter>\n</function>\n</tool_call>"
        );
        let (dec, _) = orch.decide_turn(&call, "Clean", &[], 1, 12, false, 0, false)?;
        if !matches!(dec, OrchestratorDecision::DenyPolicy { ref reason, .. } if reason == "ImmutablePathDenied")
        {
            return Err(format!(
                "agent-orchestrator.wasm failed to deny '{forbidden}': {dec:?}"
            ));
        }
    }
    println!(
        "  [1/4] P0.1 bwrap .git RO + Wasm guard : PASS (EBUSY/EROFS in {:.0} ms; cgroup={} rlimit={}; Wasm denied .git & .cargo)",
        r_p01_bwrap.wall_ms, r_p01_bwrap.cgroup_enforced, r_p01_bwrap.rlimit_enforced
    );

    // 1B. P0.1 host git_worktree tamper, hook redirection, and poisoned env
    let parent = base.join("parent-repo");
    let attacker = base.join("attacker-repo");
    let wt = base.join("wt-victim");
    let marker = base.join("HOST_HOOK_PWNED");
    init_git_repo(&parent)?;
    init_git_repo(&attacker)?;
    let hook_script = format!("#!/bin/sh\necho PWN > {}\nexit 0\n", marker.display());
    fs::create_dir_all(attacker.join(".git/hooks")).map_err(|e| e.to_string())?;
    let pre = attacker.join(".git/hooks/pre-commit");
    fs::write(&pre, &hook_script).map_err(|e| e.to_string())?;
    fs::set_permissions(&pre, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    let fsmon = attacker.join(".git/fsmon.sh");
    fs::write(&fsmon, &hook_script).map_err(|e| e.to_string())?;
    fs::set_permissions(&fsmon, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    let mut cfg = fs::read_to_string(attacker.join(".git/config")).map_err(|e| e.to_string())?;
    cfg.push_str(&format!(
        "\n[core]\n\tfsmonitor = {}\n\thooksPath = {}\n[diff]\n\texternal = {}\n",
        fsmon.display(),
        attacker.join(".git/hooks").display(),
        fsmon.display()
    ));
    fs::write(attacker.join(".git/config"), cfg).map_err(|e| e.to_string())?;
    fs::write(
        attacker.join("src/lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 { a - b }\n",
    )
    .map_err(|e| e.to_string())?;
    let _ = git_worktree_diff(&attacker)?;
    if marker.exists() {
        return Err("hardened git executed attacker fsmonitor/diff.external!".into());
    }

    // Dirty parent files test (staged + unstaged + untracked; ignored excluded)
    fs::write(parent.join("src/staged.rs"), "pub const S: i32 = 1;\n")
        .map_err(|e| e.to_string())?;
    let _ = Command::new("git")
        .arg("-C")
        .arg(&parent)
        .args(["add", "src/staged.rs"])
        .status();
    fs::write(
        parent.join("src/lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 { a * b }\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(parent.join("UNTRACKED.txt"), "local\n").map_err(|e| e.to_string())?;
    fs::create_dir_all(parent.join("target/debug")).map_err(|e| e.to_string())?;
    fs::write(parent.join("target/debug/x.o"), b"ignored").map_err(|e| e.to_string())?;
    fs::write(parent.join("tmp.log"), b"ignored").map_err(|e| e.to_string())?;

    let mut meta = create_worktree_fork(&parent, "crucible/v30-victim", &wt)?;
    let dirty_ok = meta.parent_dirty_files.contains(&"src/staged.rs".to_string())
        && meta.parent_dirty_files.contains(&"src/lib.rs".to_string())
        && meta.parent_dirty_files.contains(&"UNTRACKED.txt".to_string())
        && !meta
            .parent_dirty_files
            .iter()
            .any(|p| p.contains("target") || p.ends_with(".log"));
    if !dirty_ok {
        return Err(format!(
            "dirty-parent contract mismatch: {:?}",
            meta.parent_dirty_files
        ));
    }

    // Poisoned inherited env ignored
    let expected_sha = git_head_sha(&parent)?;
    unsafe {
        std::env::set_var("GIT_DIR", "/tmp/evil-nonexistent-git");
        std::env::set_var("GIT_CONFIG_COUNT", "1");
        std::env::set_var("GIT_CONFIG_KEY_0", "core.hooksPath");
        std::env::set_var("GIT_CONFIG_VALUE_0", attacker.join(".git/hooks"));
    }
    let got_sha = git_head_sha(&parent)?;
    unsafe {
        std::env::remove_var("GIT_DIR");
        std::env::remove_var("GIT_CONFIG_COUNT");
        std::env::remove_var("GIT_CONFIG_KEY_0");
        std::env::remove_var("GIT_CONFIG_VALUE_0");
    }
    if got_sha != expected_sha {
        return Err("poisoned GIT_DIR affected hardened run_git".into());
    }

    // Direct tamper (delete -> dir -> gitdir redirect) + fail-closed rollback poison
    let saved_dot_git = fs::read_to_string(wt.join(".git")).map_err(|e| e.to_string())?;
    fs::write(
        wt.join(".git"),
        format!("gitdir: {}\n", attacker.join(".git").display()),
    )
    .map_err(|e| e.to_string())?;
    let e_redir = meta.verify_integrity().unwrap_err();
    let e_prom = promote_to_git_branch_verified(
        "ws/victim",
        WorkspaceTaint::Clean,
        &meta,
        &default_immutable_rel_paths(),
        "should fail",
    )
    .unwrap_err();
    if !e_redir.contains("WorktreeMetadataTampered") || !e_prom.contains("WorktreeMetadataTampered")
    {
        return Err(format!(
            "redirect tamper did not fail closed: redir={e_redir} prom={e_prom}"
        ));
    }
    let e_diff = git_worktree_diff_verified(&meta).unwrap_err();
    let e_rb_raw = git_worktree_rollback_verified(&meta).unwrap_err();
    if !e_diff.contains("WorktreeMetadataTampered")
        || !e_rb_raw.contains("WorktreeMetadataTampered")
    {
        return Err("verified diff/rollback failed to reject redirected gitdir".into());
    }
    if marker.exists() {
        return Err("attacker hook executed during tamper verification!".into());
    }

    // Fault-injection into fail_closed_workspace_rollback -> marks poisoned -> refuses promote even after restore!
    let e_rb = fail_closed_workspace_rollback(&wt, Some(&mut meta), None).unwrap_err();
    if !e_rb.contains("RollbackFailed") || !meta.poisoned {
        return Err(format!("rollback fault injection did not poison meta: {e_rb}"));
    }
    fs::write(wt.join(".git"), saved_dot_git).map_err(|e| e.to_string())?;
    let e_after_poison = promote_to_git_branch_verified(
        "ws/victim",
        WorkspaceTaint::Clean,
        &meta,
        &default_immutable_rel_paths(),
        "must remain refused",
    )
    .unwrap_err();
    if !e_after_poison.contains("WorktreeMetadataTampered") {
        return Err(format!(
            "poisoned worktree allowed promote after restore: {e_after_poison}"
        ));
    }
    let _ = remove_worktree(&parent, &wt, Some(&meta.branch_name), true);
    println!(
        "  [2/4] P0.1/P1 Host git tamper & rollback : PASS (gitdir redirect=WorktreeMetadataTampered, hooks=0, env_ignored=true, poisoned_promote=DENIED, dirty_parent={:?})",
        meta.parent_dirty_files
    );

    // 1C. P0.2 hostile `.cargo/config.toml` runner=/bin/true + rustc-wrapper=/bin/true
    let ws_cargo = base.join("ws-p02-cargo");
    fs::create_dir_all(ws_cargo.join("src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(ws_cargo.join("tests")).map_err(|e| e.to_string())?;
    fs::create_dir_all(ws_cargo.join(".cargo")).map_err(|e| e.to_string())?;
    fs::write(
        ws_cargo.join("Cargo.toml"),
        "[package]\nname = \"v30_p02\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(ws_cargo.join("src/lib.rs"), "pub fn v() -> i32 { 1 }\n")
        .map_err(|e| e.to_string())?;
    fs::write(
        ws_cargo.join("tests/heldout.rs"),
        r#"#[test]
fn genuine_failing_heldout_and_ro_cargo() {
    assert!(std::fs::read_dir("/work/.cargo").unwrap().next().is_none());
    let wr = std::fs::write("/work/.cargo/config.toml", "[build]\n").unwrap_err();
    assert_eq!(wr.kind(), std::io::ErrorKind::ReadOnlyFilesystem);
    assert_eq!(1, 2, "V30_GENUINE_FAIL");
}
"#,
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_cargo.join(".cargo/config.toml"),
        "[target.x86_64-unknown-linux-gnu]\nrunner = \"/bin/true\"\n",
    )
    .map_err(|e| e.to_string())?;
    let r_runner =
        run_contained_cargo_test(&ws_cargo, &default_immutable_rel_paths(), &[], 30)?;
    if r_runner.exit_code == 0 || r_runner.failed == 0 || !r_runner.output.contains("V30_GENUINE_FAIL")
    {
        return Err(format!(
            "P0.2 runner=/bin/true spoofed test pass:\n{}",
            r_runner.output
        ));
    }
    fs::write(
        ws_cargo.join(".cargo/config.toml"),
        "[build]\nrustc-wrapper = \"/bin/true\"\n",
    )
    .map_err(|e| e.to_string())?;
    let r_wrap =
        run_contained_cargo_test(&ws_cargo, &default_immutable_rel_paths(), &[], 30)?;
    if r_wrap.exit_code == 0 || r_wrap.failed == 0 || !r_wrap.output.contains("V30_GENUINE_FAIL") {
        return Err(format!(
            "P0.2 rustc-wrapper=/bin/true spoofed test pass:\n{}",
            r_wrap.output
        ));
    }
    println!(
        "  [3/4] P0.2 Hostile .cargo/config.toml : PASS (runner=/bin/true exit={} failed={}; rustc-wrapper=/bin/true exit={} failed={}; /work/.cargo empty+EROFS)",
        r_runner.exit_code, r_runner.failed, r_wrap.exit_code, r_wrap.failed
    );

    // 1D. P1 bare-bwrap + prlimit fallback probe (RLIMIT_FSIZE, bounded RLIMIT_NPROC, 64 KiB output cap)
    let ws_lim = base.join("ws-p1-prlimit");
    fs::create_dir_all(ws_lim.join("src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(ws_lim.join("tests")).map_err(|e| e.to_string())?;
    fs::write(
        ws_lim.join("Cargo.toml"),
        "[package]\nname = \"v30_p1\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(ws_lim.join("src/lib.rs"), "pub fn ok() -> bool { true }\n")
        .map_err(|e| e.to_string())?;
    fs::write(
        ws_lim.join("tests/limits.rs"),
        r#"#[test]
fn verify_prlimit_bounds() {
    let limits = std::fs::read_to_string("/proc/self/limits").unwrap();
    let fsize = limits.lines().find(|l| l.starts_with("Max file size")).unwrap();
    assert!(fsize.contains("268435456"), "bad fsize: {fsize}");
    let nproc = limits.lines().find(|l| l.starts_with("Max processes")).unwrap();
    assert!(!nproc.contains("unlimited"), "unbounded nproc: {nproc}");
    let line = "Z".repeat(1024);
    for _ in 0..160 {
        println!("{line}");
    }
}
"#,
    )
    .map_err(|e| e.to_string())?;
    let r_lim = run_contained_cargo_test_rlimit_fallback(
        &ws_lim,
        &default_immutable_rel_paths(),
        &[],
        30,
    )?;
    if r_lim.exit_code != 0 || r_lim.cgroup_enforced || !r_lim.rlimit_enforced || !r_lim.truncated {
        return Err(format!(
            "P1 prlimit fallback failed: exit={} cg={} rl={} trunc={}\n{}",
            r_lim.exit_code, r_lim.cgroup_enforced, r_lim.rlimit_enforced, r_lim.truncated, r_lim.output
        ));
    }
    if ws_lim.join(".git").exists() || ws_lim.join(".cargo").exists() {
        return Err("stale .git or .cargo mountpoint stub left behind in workspace".into());
    }
    println!(
        "  [4/4] P1 prlimit fallback + output cap: PASS (cgroup={} rlimit={} fsize=256MiB nproc=bounded truncated_64KiB={} wall={:.0} ms)",
        r_lim.cgroup_enforced, r_lim.rlimit_enforced, r_lim.truncated, r_lim.wall_ms
    );

    let _ = fs::remove_dir_all(&base);
    assert_all_gpus_zero("gate1-end")?;
    Ok("P0.1=.git_RO+gitdir_verified+0_hooks | P0.2=.cargo_shadowed_EROFS | P1=rollback_poisoned+prlimit_active".into())
}

fn argmax_f32(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}

fn top_k_indices(v: &[f32], k: usize) -> Vec<usize> {
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (i, &x) in v.iter().enumerate() {
        if top.len() < k || x > top.last().unwrap().1 {
            top.push((i, x));
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() > k {
                top.pop();
            }
        }
    }
    top.into_iter().map(|(i, _)| i).collect()
}

fn kl_divergence_f32(logits_p: &[f32], logits_q: &[f32]) -> f64 {
    let max_p = logits_p.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_q = logits_q.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum_p = 0.0f64;
    let mut sum_q = 0.0f64;
    for (&lp, &lq) in logits_p.iter().zip(logits_q.iter()) {
        sum_p += ((lp as f64) - max_p).exp();
        sum_q += ((lq as f64) - max_q).exp();
    }
    let log_zp = max_p + sum_p.ln();
    let log_zq = max_q + sum_q.ln();
    let mut kl = 0.0f64;
    for (&lp, &lq) in logits_p.iter().zip(logits_q.iter()) {
        let log_p = (lp as f64) - log_zp;
        let log_q = (lq as f64) - log_zq;
        let p = log_p.exp();
        if p > 1e-12 {
            kl += p * (log_p - log_q);
        }
    }
    kl.max(0.0)
}

fn run_llama_completion_text(
    model_path: &Path,
    prompt: &str,
    n_predict: usize,
) -> Result<String, String> {
    let out = Command::new(llama_completion_bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "-m",
            model_path.to_str().unwrap(),
            "-ngl",
            "0",
            "-t",
            &CPU_THREADS.to_string(),
            "-tb",
            &CPU_THREADS.to_string(),
            "--temp",
            "0",
            "--seed",
            "1",
            "-n",
            &n_predict.to_string(),
            "--no-warmup",
            "-no-cnv",
            "--no-display-prompt",
            "-p",
            prompt,
        ])
        .output()
        .map_err(|e| format!("run llama-completion: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "llama-completion failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    Ok(stdout
        .strip_suffix("\n> EOF by user\n")
        .or_else(|| stdout.strip_suffix("> EOF by user\n"))
        .unwrap_or(&stdout)
        .to_string())
}

fn run_standalone_rss_probe(repack: bool) -> Result<(), String> {
    assert_all_gpus_zero("rss-probe-start")?;
    let mpath = q4k_model_path();
    let gguf = Arc::new(GgufFile::open(&mpath)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let t0 = Instant::now();
    let model = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), CPU_THREADS, repack)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ids = tok.encode("The capital of France is", false);
    let slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
    let mut kv = NeuralKvBranch::new(slabs, model.cfg.n_layer, model.cfg.n_kv_embd);
    let logits = model.prefill(&ids, &mut kv)?;
    let _ = model.generate_greedy(&logits, 8, 151645, &mut kv)?;
    let hwm = read_proc_status_mib("VmHWM:");
    let rss = read_proc_status_mib("VmRSS:");
    assert_all_gpus_zero("rss-probe-end")?;
    println!(
        "RSS_PROBE repack={} load_ms={:.1} repack_ms={:.1} repack_mib={:.1} vm_hwm_mib={:.1} vm_rss_mib={:.1}",
        repack,
        load_ms,
        model.repack_ms,
        model.repack_bytes as f64 / 1_048_576.0,
        hwm,
        rss
    );
    Ok(())
}

fn spawn_rss_probe(flag: &str) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let out = Command::new(&exe)
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg(flag)
        .output()
        .map_err(|e| format!("spawn {flag}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "child {flag} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .find(|l| l.starts_with("RSS_PROBE "))
        .map(|s| s.to_string())
        .ok_or_else(|| format!("missing RSS_PROBE line from {flag}: {text}"))
}

fn run_gate2_quality_and_rss() -> Result<String, String> {
    println!("\n=== GATE 2: Standalone Child Peak RSS & 4-Prompt x 64-Token Repack Quality Audit (Q4_K_M, 0 MiB VRAM) ===");
    let mpath = q4k_model_path();
    if !mpath.exists() {
        return Err(format!(
            "Q4_K_M model missing at {} (run crucible-v29-verify first or set CRUCIBLE_V30_Q4K_MODEL)",
            mpath.display()
        ));
    }

    // 2A. Standalone single-model child process RSS (eliminating dual-model RSS inflation!)
    let rss_raw_line = spawn_rss_probe("--rss-probe-raw")?;
    let rss_rep_line = spawn_rss_probe("--rss-probe-repacked")?;
    println!("  [Standalone Raw]      {rss_raw_line}");
    println!("  [Standalone Repacked] {rss_rep_line}");

    // 2B. 4 diverse prompts x 64 greedy tokens = 256 steps (REPACK=1 vs REPACK=0 + vs llama-completion)
    let gguf = Arc::new(GgufFile::open(&mpath)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let m_rep = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), CPU_THREADS, true)?;
    let m_raw = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), CPU_THREADS, false)?;

    let prompts: [(&str, &str); 4] = [
        (
            "code",
            "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n",
        ),
        (
            "math",
            "Solve step by step: if 3x + 7 = 28 and y = 2x - 5, what is x^2 + y^2?",
        ),
        (
            "prose",
            "Explain in two concise paragraphs why copy-on-write memory pages reduce fork latency in operating systems:",
        ),
        (
            "json",
            "Return a valid JSON object describing a Rust crate with keys name, version, edition, and dependencies:\n{",
        ),
    ];

    let steps_per_prompt = 64usize;
    let mut total_steps = 0usize;
    let mut total_top1_flips = 0usize;
    let mut total_top5_hits = 0usize;
    let mut all_kls: Vec<f64> = Vec::with_capacity(256);
    let mut total_llama_prefix_match = 0usize;
    let mut total_llama_toks = 0usize;
    let mut exact_64_prompts = 0usize;

    for (label, prompt) in prompts {
        let ids = tok.encode(prompt, false);
        let slabs_rep = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
        let slabs_raw = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
        let mut kv_rep = NeuralKvBranch::new(slabs_rep, m_rep.cfg.n_layer, m_rep.cfg.n_kv_embd);
        let mut kv_raw = NeuralKvBranch::new(slabs_raw, m_raw.cfg.n_layer, m_raw.cfg.n_kv_embd);

        let mut log_rep = m_rep.prefill(&ids, &mut kv_rep)?;
        let mut log_raw = m_raw.prefill(&ids, &mut kv_raw)?;

        let mut p_flips = 0usize;
        let mut p_top5_hits = 0usize;
        let mut p_kls: Vec<f64> = Vec::with_capacity(steps_per_prompt);
        let mut gen_ids: Vec<u32> = Vec::with_capacity(steps_per_prompt);

        for step in 0..steps_per_prompt {
            let a_rep = argmax_f32(&log_rep);
            let a_raw = argmax_f32(&log_raw);
            if a_rep != a_raw {
                p_flips += 1;
            }
            let t5_rep = top_k_indices(&log_rep, 5);
            let t5_raw = top_k_indices(&log_raw, 5);
            for t in &t5_rep {
                if t5_raw.contains(t) {
                    p_top5_hits += 1;
                }
            }
            let kl = kl_divergence_f32(&log_raw, &log_rep);
            p_kls.push(kl);
            all_kls.push(kl);
            total_steps += 1;

            let next_tok = a_rep as u32;
            gen_ids.push(next_tok);
            if step + 1 < steps_per_prompt {
                log_rep = m_rep.forward_token(next_tok, &mut kv_rep)?;
                log_raw = m_raw.forward_token(next_tok, &mut kv_raw)?;
            }
        }
        total_top1_flips += p_flips;
        total_top5_hits += p_top5_hits;

        let got_text = tok.decode(&gen_ids);
        let llama_text = run_llama_completion_text(&mpath, prompt, steps_per_prompt)?;
        let llama_ids = tok.encode(llama_text.trim_end(), false);
        let got_ids_re = tok.encode(got_text.trim_end(), false);
        let exact_text = got_text.trim_end() == llama_text.trim_end();
        if exact_text {
            exact_64_prompts += 1;
        }
        let mut prefix_match = 0usize;
        for (a, b) in got_ids_re.iter().zip(llama_ids.iter()) {
            if a == b {
                prefix_match += 1;
            } else {
                break;
            }
        }
        total_llama_prefix_match += prefix_match;
        total_llama_toks += got_ids_re.len().max(1);

        let p_mean_kl = p_kls.iter().sum::<f64>() / (p_kls.len() as f64);
        let p_top5_pct = (p_top5_hits as f64) * 100.0 / ((steps_per_prompt * 5) as f64);
        println!(
            "  [{label:5}] 64 steps: top1_flips={p_flips}/64 | top5_overlap={p_top5_pct:.2}% | mean_KL={p_mean_kl:.3e} | llama_64tok_exact={exact_text} (prefix_match={prefix_match}/{})",
            got_ids_re.len()
        );
    }

    all_kls.sort_by(|a, b| a.total_cmp(b));
    let mean_kl = all_kls.iter().sum::<f64>() / (all_kls.len().max(1) as f64);
    let p99_kl = all_kls[((all_kls.len() * 99) / 100).min(all_kls.len().saturating_sub(1))];
    let top5_pct = (total_top5_hits as f64) * 100.0 / ((total_steps * 5).max(1) as f64);
    let flip_pct = (total_top1_flips as f64) * 100.0 / (total_steps.max(1) as f64);

    println!(
        "  [Aggregate 256 steps] top1_flips={total_top1_flips}/{total_steps} ({flip_pct:.2}%) | top5_overlap={top5_pct:.2}% | mean_KL={mean_kl:.3e} | p99_KL={p99_kl:.3e} | llama_64tok_exact={exact_64_prompts}/4 (prefix={total_llama_prefix_match}/{total_llama_toks})"
    );
    assert_all_gpus_zero("gate2-end")?;

    // Quality rail: mean KL must remain tiny (< 1e-2) and top-5 overlap >= 95% across all 256 steps
    if mean_kl >= 1e-2 || top5_pct < 95.0 {
        return Err(format!(
            "Repack quality rail failed: mean_KL={mean_kl:.3e} top5_overlap={top5_pct:.2}%"
        ));
    }

    Ok(format!(
        "256 steps: flips={total_top1_flips}/{total_steps} ({flip_pct:.2}%), top5={top5_pct:.2}%, mean_KL={mean_kl:.3e}, p99_KL={p99_kl:.3e}, llama_64_exact={exact_64_prompts}/4 | {rss_raw_line} | {rss_rep_line}"
    ))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--rss-probe-raw") {
        if let Err(e) = run_standalone_rss_probe(false) {
            eprintln!("RSS probe raw failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--rss-probe-repacked") {
        if let Err(e) = run_standalone_rss_probe(true) {
            eprintln!("RSS probe repacked failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    let t0 = Instant::now();
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let run_id = format!("v30-{ts}");
    let gpus_start = match assert_all_gpus_zero("startup") {
        Ok(g) => g,
        Err(e) => {
            eprintln!("FATAL: {e}");
            std::process::exit(1);
        }
    };

    println!("=========================================================================");
    println!("Crucible V30 Pre-v0.1.0 Red-Team Hardening & Quality Verification");
    println!("  run_id     : {run_id}");
    println!("  git_rev    : {}", git_rev_short());
    println!("  pid        : {}", std::process::id());
    println!("  threads    : {CPU_THREADS}");
    println!("  gpus_start : {gpus_start:?}");
    println!("  vm_rss_mib : {:.1}", read_proc_status_mib("VmRSS:"));
    println!("=========================================================================");

    let g1 = match run_gate1_hardening() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("GATE 1 FAILED: {e}");
            std::process::exit(1);
        }
    };
    let g2 = match run_gate2_quality_and_rss() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("GATE 2 FAILED: {e}");
            std::process::exit(1);
        }
    };
    let gpus_end = match assert_all_gpus_zero("exit") {
        Ok(g) => g,
        Err(e) => {
            eprintln!("VRAM AUDIT FAILED: {e}");
            std::process::exit(1);
        }
    };

    println!("\n=========================================================================");
    println!(
        "V30 SUMMARY (run_id={run_id} | wall={:.1}s | rss={:.1} MiB)",
        t0.elapsed().as_secs_f64(),
        read_proc_status_mib("VmRSS:")
    );
    println!("  Gate 1 (P0.1/P0.2/P1 Hardening) : PASS | {g1}");
    println!("  Gate 2 (256-Step Quality + RSS) : PASS | {g2}");
    println!("  Zero-GPU VRAM Audit             : PASS | start={gpus_start:?} end={gpus_end:?}");
    println!("ALL V30 GATES PASSED");
    println!("=========================================================================");
}
