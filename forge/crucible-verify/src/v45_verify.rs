//! Crucible V45 Verification: Hardware-Aware Qwen Model Advisor, Dynamic Per-GPU
//! Topology Sizing, Curated 14-Preset Pull Planner, Cross-Backend `--model` Routing,
//! In-Place CPU `swap_model_in_place` (`0` Slab Leaks), and Live `CPU -> GPU Qwen4 -> CPU`
//! Interactive `/model` Session Transition (`crucible-v45-verify`).

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::nvml::NvmlProbe;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen_engine::QwenModel;
use crucible_runtime::sha256::sha256_bytes;
use crucible_serve::cli_ux::{
    build_compact_repo_context, discover_all_models, discover_artifact, is_auxiliary_gguf,
    parse_interactive_line, resolve_any_model_spec_in_dirs, DiscoveredModel, GpuTopology,
    SlashCommand,
};
use crucible_serve::cpu_mux::CpuWorkspaceManager;
use crucible_serve::model_catalog::{
    auto_select_model_and_backend, build_pull_plan, evaluate_model_fit,
    format_models_catalog_report, resolve_gpu_topology_for_hardware, FitTier, GpuCardInfo,
    HardwareProfile, QWEN_CATALOG,
};
use crucible_serve::resident_tools::build_interactive_system_prompt;
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::workspace_mux::WorkspaceTaint;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

fn mk_hw(ram_avail_mib: u64, gpus: Vec<GpuCardInfo>, cubin: bool) -> HardwareProfile {
    HardwareProfile {
        cpu_model: "Synthetic CPU".into(),
        logical_threads: 16,
        avx512_vnni: true,
        avx2: true,
        ram_total_mib: ram_avail_mib + 2_048,
        ram_avail_mib,
        cgroup_mem_max_mib: None,
        gpus,
        cubin_available: cubin,
    }
}

fn mk_gpu(idx: u32, name: &str, vram_mib: u64, sm120: bool) -> GpuCardInfo {
    GpuCardInfo {
        index: idx,
        pci_bus_id: format!("0000:0{}:00.0", idx + 1),
        name: name.into(),
        vram_total_mib: vram_mib,
        vram_used_mib: 0,
        sm_120_capable: sm120,
        pcie_link_width: Some(16),
    }
}

fn mk_disc(name: &str, arch: &str, bytes: u64, quant: &str) -> DiscoveredModel {
    DiscoveredModel {
        path: PathBuf::from(format!("/models/{name}.gguf")),
        arch: arch.into(),
        file_bytes: bytes,
        display_name: name.into(),
        quant_hint: quant.into(),
        source: "xdg-cache",
    }
}

fn write_tiny_gguf(path: &Path, arch: &str) -> Result<(), String> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    let key = b"general.architecture";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    let val = arch.as_bytes();
    buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
    buf.extend_from_slice(val);
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    fs::write(path, &buf).map_err(|e| e.to_string())
}

fn create_tiny_git_repo(dir: &Path) -> Result<(), String> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
    fs::write(dir.join(".gitignore"), "/target\nCargo.lock\n").map_err(|e| e.to_string())?;
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"v45_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        dir.join("src/lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n",
    )
    .map_err(|e| e.to_string())?;
    for args in [
        &["init", "-b", "main"][..],
        &["add", "."][..],
        &["commit", "-m", "init"][..],
    ] {
        let out = Command::new("git")
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .args([
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "user.name=Verify",
                "-c",
                "user.email=verify@crucible.local",
                "-C",
            ])
            .arg(dir)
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
    }
    Ok(())
}

fn sha256_head4m(path: &Path) -> Result<[u8; 32], String> {
    use std::io::Read;
    let mut f = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f.read(&mut buf).map_err(|e| e.to_string())?;
    buf.truncate(n);
    Ok(sha256_bytes(&buf))
}

fn run_gate1() -> Result<(), String> {
    let pool = vec![
        mk_disc("qwen2.5-0.5b-instruct-q8_0", "qwen2", 645 * MIB, "q8_0"),
        mk_disc("qwen2.5-1.5b-q4_k_m", "qwen2", 1_080 * MIB, "q4_k"),
        mk_disc("Qwen3-4B-Q4_K_M", "qwen3", 2_560 * MIB, "q4_k"),
        mk_disc("Qwen3-8B-Q4_K_M", "qwen3", 5_150 * MIB, "q4_k"),
        mk_disc("Qwen3-32B-Q4_K_M", "qwen3", 20_275 * MIB, "q4_k"),
        mk_disc("Qwen4-35B-A3B-UD-Q4_K_XL", "qwen4exp", 23_572 * MIB, "q4_k"),
        mk_disc("Qwen4-35B-A3B-UD-Q8_K_XL", "qwen4exp", 38_656 * MIB, "q8_k"),
        mk_disc(
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged",
            "qwen4exp",
            107_980 * MIB,
            "q4_k",
        ),
    ];

    // 1. Verify 7 synthetic hardware profiles (3 GiB VM -> 1x 96 GiB Blackwell Pro -> 3x 32 GiB 5090).
    let hw_3g = mk_hw(3_072, vec![], false);
    let (m1, g1) = auto_select_model_and_backend(&pool, &hw_3g).ok_or("3g none")?;
    if g1 || m1.display_name != "qwen2.5-0.5b-instruct-q8_0" {
        return Err(format!("3 GiB profile picked unexpected {m1:?} gpu={g1}"));
    }

    let hw_6g = mk_hw(6_144, vec![], false);
    let (m2, g2) = auto_select_model_and_backend(&pool, &hw_6g).ok_or("6g none")?;
    if g2 || m2.display_name != "qwen2.5-1.5b-q4_k_m" {
        return Err(format!("6 GiB profile picked unexpected {m2:?} gpu={g2}"));
    }

    let hw_12g = mk_hw(12_288, vec![], false);
    let (m3, g3) = auto_select_model_and_backend(&pool, &hw_12g).ok_or("12g none")?;
    if g3 || m3.display_name != "Qwen3-4B-Q4_K_M" {
        return Err(format!("12 GiB profile picked unexpected {m3:?} gpu={g3}"));
    }

    // Pre-sm_120 RTX 4090 -> honestly routes to CPU Qwen3-8B instead of failing on sm_120 cubin.
    let hw_4090 = mk_hw(
        32_768,
        vec![mk_gpu(0, "NVIDIA GeForce RTX 4090", 24_564, false)],
        true,
    );
    let (m4, g4) = auto_select_model_and_backend(&pool, &hw_4090).ok_or("4090 none")?;
    if g4 || m4.display_name != "Qwen3-8B-Q4_K_M" {
        return Err(format!("RTX 4090 profile picked unexpected {m4:?} gpu={g4}"));
    }

    // Single 16 GiB RTX 5080 (sm_120) -> 23 GiB Qwen4-Q4 exceeds 16 GiB VRAM, falls back cleanly to CPU Qwen3-8B!
    let hw_1x5080 = mk_hw(
        32_768,
        vec![mk_gpu(0, "NVIDIA GeForce RTX 5080", 16_303, true)],
        true,
    );
    let fit_q4_1x5080 = evaluate_model_fit(23_572 * MIB, 11_151 * MIB, true, "35B", &hw_1x5080);
    if fit_q4_1x5080.tier != FitTier::TooLarge {
        return Err(format!(
            "expected Qwen4-Q4 TooLarge on 1x 16 GiB 5080, got {fit_q4_1x5080:?}"
        ));
    }
    let (m5, g5) = auto_select_model_and_backend(&pool, &hw_1x5080).ok_or("1x5080 none")?;
    if g5 || m5.display_name != "Qwen3-8B-Q4_K_M" {
        return Err(format!("1x 5080 profile picked unexpected {m5:?} gpu={g5}"));
    }

    // Dual 16 GiB RTX 5080 (sm_120) -> auto-routes Qwen4-Q4 to Dual (0,1)!
    let hw_2x5080 = mk_hw(
        32_768,
        vec![
            mk_gpu(0, "NVIDIA GeForce RTX 5080", 16_303, true),
            mk_gpu(1, "NVIDIA GeForce RTX 5080", 16_303, true),
        ],
        true,
    );
    let (m6, g6) = auto_select_model_and_backend(&pool, &hw_2x5080).ok_or("2x5080 none")?;
    let topo_2x5080 = resolve_gpu_topology_for_hardware(None, None, m6.file_bytes, &hw_2x5080);
    if !g6
        || m6.display_name != "Qwen4-35B-A3B-UD-Q4_K_XL"
        || topo_2x5080
            != (GpuTopology::Dual {
                cuda_visible: "0,1".into(),
            })
    {
        return Err(format!(
            "2x 5080 profile failed: model={} gpu={g6} topo={topo_2x5080:?}",
            m6.display_name
        ));
    }

    // 1x 96 GiB RTX PRO 6000 Blackwell -> fits even 38 GiB Qwen4-Q8 on Single (0)!
    let hw_pro6000 = mk_hw(
        128_000,
        vec![mk_gpu(0, "NVIDIA RTX PRO 6000 Blackwell", 97_887, true)],
        true,
    );
    let topo_pro_q8 = resolve_gpu_topology_for_hardware(None, None, 38_656 * MIB, &hw_pro6000);
    if topo_pro_q8
        != (GpuTopology::Single {
            cuda_visible: "0".into(),
        })
    {
        return Err(format!(
            "expected Single(0) on 96 GiB RTX PRO 6000 for 38 GiB Q8, got {topo_pro_q8:?}"
        ));
    }

    // 2. Verify all 14 curated Qwen presets + dry-run pull planner + cross-backend selector + 4-shard stub filter.
    let tmp_root = env::temp_dir().join(format!("crucible-v45-g1-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).map_err(|e| e.to_string())?;

    if QWEN_CATALOG.len() < 14 {
        return Err(format!("expected >= 14 Qwen presets, got {}", QWEN_CATALOG.len()));
    }
    for preset in QWEN_CATALOG {
        let plan = build_pull_plan(preset.id, Some(&tmp_root), &hw_pro6000)?;
        if plan.items.is_empty()
            || !plan
                .items
                .iter()
                .all(|i| i.url.starts_with("https://") && i.url.ends_with(".gguf"))
        {
            return Err(format!("invalid pull plan for {}: {:?}", preset.id, plan.items));
        }
    }

    // Unmerged 4-shard `-00001-of-00004.gguf` stub is rejected, 2-shard `-00001-of-00002.gguf` is kept.
    if !is_auxiliary_gguf(Path::new("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf")) {
        return Err("expected 4-shard -00001-of-00004.gguf stub to be filtered".into());
    }
    if is_auxiliary_gguf(Path::new("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")) {
        return Err("2-shard -00001-of-00002.gguf must NOT be filtered".into());
    }

    let synth_dir = tmp_root.join("models");
    write_tiny_gguf(
        &synth_dir.join("Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
        "qwen4exp",
    )?;
    write_tiny_gguf(&synth_dir.join("qwen2.5-1.5b-q4_k_m.gguf"), "qwen2")?;
    let dirs = vec![(synth_dir.clone(), "xdg-cache", true)];
    let cross_gpu =
        resolve_any_model_spec_in_dirs(Path::new("qwen4"), "explicit", false, None, &dirs)?;
    let cross_cpu =
        resolve_any_model_spec_in_dirs(Path::new("1.5b"), "explicit", true, None, &dirs)?;
    let by_idx = resolve_any_model_spec_in_dirs(Path::new("#2"), "explicit", false, None, &dirs)?;
    if !cross_gpu.is_gpu_compatible() || !cross_cpu.is_cpu_compatible() || by_idx.display_name.is_empty() {
        return Err("cross-backend or #index resolution failed".into());
    }
    let report_txt = format_models_catalog_report("0.1.0", &pool, &hw_2x5080, Some(&pool[5].path), true);
    if !report_txt.contains("[loaded, best-for-hw, default-gpu]")
        || !report_txt.contains("crucible pull qwen2.5-7b-coder")
        || !report_txt.contains("2x GPU (0,1)")
    {
        return Err(format!("unexpected catalog report:\n{report_txt}"));
    }
    if parse_interactive_line("/models") != Some(SlashCommand::Models)
        || parse_interactive_line("/model qwen4") != Some(SlashCommand::Model("qwen4".into()))
    {
        return Err("slash parser /models or /model failed".into());
    }

    // 3. Real-weights CPU in-place `swap_model_in_place` test when >= 2 local CPU models exist!
    let cpu_models: Vec<DiscoveredModel> = discover_all_models()
        .into_iter()
        .filter(|m| m.is_cpu_compatible() && m.file_bytes <= 3 * GIB)
        .collect();
    let swap_note = if cpu_models.len() >= 2 {
        let mut sorted = cpu_models;
        sorted.sort_by_key(|m| m.file_bytes);
        let m_small = &sorted[0];
        let m_next = sorted
            .iter()
            .find(|m| m.path != m_small.path)
            .unwrap();

        let state_dir = tmp_root.join("cpu_state");
        let demo_repo = tmp_root.join("v45_demo");
        create_tiny_git_repo(&demo_repo)?;

        let sha_a = sha256_head4m(&m_small.path)?;
        let gguf_a = Arc::new(GgufFile::open(&m_small.path)?);
        let tok_a = QwenBpeTokenizer::from_gguf(&gguf_a)?;
        let model_a = QwenModel::from_gguf(gguf_a, 8)?;
        let sys_prompt = build_interactive_system_prompt(None, None);

        let mut mgr = CpuWorkspaceManager::new(state_dir)?;
        let ctx_text = build_compact_repo_context(&demo_repo);
        let _ = mgr.open_workspace_with_system_prompt(
            "v45_demo",
            demo_repo.clone(),
            interactive_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            &ctx_text,
            &sys_prompt,
            &model_a,
            &tok_a,
        )?;
        let ask1 = mgr.ask_streaming(
            "In one short sentence, what does add(a, b) return?",
            &model_a,
            &tok_a,
            24,
            |_| {},
        )?;
        if ask1.out_tokens == 0 {
            return Err("0 output tokens on model_a".into());
        }
        let fk = mgr.fork_sub_branch("v45_demo", "exp")?;
        let entries_before = mgr
            .get(&fk.child)
            .ok_or("missing forked child")?
            .ledger_entries
            .len();

        let sha_b = sha256_head4m(&m_next.path)?;
        let gguf_b = Arc::new(GgufFile::open(&m_next.path)?);
        let tok_b = QwenBpeTokenizer::from_gguf(&gguf_b)?;
        let model_b = QwenModel::from_gguf(gguf_b, 8)?;

        let (rebuilt_n, swap_ms) =
            mgr.swap_model_in_place(sha_a, sha_b, &model_b, &tok_b, &sys_prompt)?;
        if rebuilt_n != 2 {
            return Err(format!("expected 2 rebuilt workspaces, got {rebuilt_n}"));
        }
        let child_after = mgr.get(&fk.child).ok_or("forked child lost across swap")?;
        if child_after.git_worktree.is_none() || child_after.ledger_entries.len() != entries_before {
            return Err("forked worktree or ledger entries lost across swap".into());
        }
        let ask2 = mgr.ask_streaming(
            "Reply with the single word READY.",
            &model_b,
            &tok_b,
            16,
            |_| {},
        )?;
        if ask2.out_tokens == 0 {
            return Err("0 output tokens after CPU swap".into());
        }
        mgr.close_all();
        if mgr.live_slab_count() != 0 {
            return Err(format!("CPU slab leak after swap: {}", mgr.live_slab_count()));
        }
        format!(
            "cpu_live_swap={}->{}(2 ws, {swap_ms:.0}ms, slabs=0)",
            m_small.display_name, m_next.display_name
        )
    } else {
        "cpu_live_swap=skipped(<2 local CPU GGUFs)".into()
    };

    let _ = fs::remove_dir_all(&tmp_root);
    println!(
        "[Gate 1 PASS] profiles=7/7 | presets={} | cross_backend_and_index=ok | {swap_note}",
        QWEN_CATALOG.len()
    );
    Ok(())
}

fn find_crucible_bin() -> Option<PathBuf> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cand = dir.join("crucible");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn run_gate2() -> Result<(), String> {
    let cvd = env::var("CUDA_VISIBLE_DEVICES").ok();
    if cvd.as_deref() == Some("") || cvd.as_deref() == Some("-1") {
        println!("[Gate 2 SKIP] CUDA_VISIBLE_DEVICES={cvd:?} (headless CPU-CI mode)");
        return Ok(());
    }
    let cubin = discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin");
    let hw = HardwareProfile::detect(cubin.is_some());
    if !hw.can_run_gpu_engine() {
        println!("[Gate 2 SKIP] no sm_120 GPU + cubin available on this host");
        return Ok(());
    }
    let all = discover_all_models();
    let Some(cpu_small) = all
        .iter()
        .filter(|m| m.is_cpu_compatible() && m.file_bytes <= 2 * GIB)
        .min_by_key(|m| m.file_bytes)
    else {
        println!("[Gate 2 SKIP] no small local CPU GGUF installed");
        return Ok(());
    };
    let Some(gpu_q4) = all
        .iter()
        .find(|m| m.is_gpu_compatible() && m.file_bytes <= 26 * GIB)
    else {
        println!("[Gate 2 SKIP] no single-GPU Qwen4 GGUF installed");
        return Ok(());
    };
    let Some(crucible_bin) = find_crucible_bin() else {
        return Err("crucible binary not found next to crucible-v45-verify (build crucible first)".into());
    };

    // Verify 0 MiB VRAM before launching `crucible`!
    for g in NvmlProbe::doctor_snapshot() {
        if g.used_mib > 0 {
            return Err(format!(
                "pre-Gate2 GPU {} ({}) already using {} MiB VRAM",
                g.index, g.pci_bus_id, g.used_mib
            ));
        }
    }

    let tmp_root = env::temp_dir().join(format!("crucible-v45-g2-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    let demo_repo = tmp_root.join("live_repo");
    let state_dir = tmp_root.join("state");
    create_tiny_git_repo(&demo_repo)?;

    // Drive the real `crucible` CLI binary across:
    //   1) CPU boot (`cpu_small`, 0 MiB VRAM) + ask turn
    //   2) `/model <gpu_q4>` live transition `cpu -> gpu` (1x RTX 5090, rebuilds ledger!) + ask turn
    //   3) `/model <cpu_small>` live transition `gpu -> cpu` (destroys CUDA context -> 0 MiB VRAM!) + `/status`
    let t0 = Instant::now();
    let mut child = Command::new(&crucible_bin)
        .args(["--no-save", "--state-dir"])
        .arg(&state_dir)
        .arg("--model")
        .arg(&cpu_small.display_name)
        .arg(&demo_repo)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn crucible: {e}"))?;

    let script = format!(
        "In one short sentence, what does add(a, b) in src/lib.rs compute?\n\
         /models\n\
         /model {}\n\
         In one short sentence, name the Rust function in src/lib.rs.\n\
         /model {}\n\
         /status\n\
         /quit\n",
        gpu_q4.display_name, cpu_small.display_name
    );
    if let Some(mut sin) = child.stdin.take() {
        sin.write_all(script.as_bytes())
            .map_err(|e| format!("write stdin: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait crucible: {e}"))?;
    let wall_s = t0.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = fs::remove_dir_all(&tmp_root);

    if !out.status.success() {
        return Err(format!(
            "crucible exited with {:?}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
            out.status.code()
        ));
    }

    for needle in [
        &format!("cpu · {} · 0 MiB VRAM", cpu_small.display_name),
        &format!("switching session backend: cpu ({}) -> gpu ({})", cpu_small.display_name, gpu_q4.display_name),
        &format!("gpu · {} · single-GPU", gpu_q4.display_name),
        &format!("switching model: gpu ({}) -> cpu ({})", gpu_q4.display_name, cpu_small.display_name),
    ] {
        if !stdout.contains(needle) {
            return Err(format!(
                "missing expected transition '{needle}' in crucible stdout:\n{stdout}\nstderr:\n{stderr}"
            ));
        }
    }

    // Verify 0 MiB post-exit VRAM across ALL GPUs!
    let post_gpus = NvmlProbe::snapshot().unwrap_or_else(|_| NvmlProbe::doctor_snapshot());
    let mut vram_used: Vec<u64> = Vec::new();
    for g in &post_gpus {
        vram_used.push(g.used_mib);
        if g.used_mib > 0 {
            return Err(format!(
                "post-Gate2 VRAM leak on GPU {} ({}): {} MiB used",
                g.index, g.pci_bus_id, g.used_mib
            ));
        }
    }

    println!(
        "[Gate 2 PASS] live_cli_swap={} -> {} (single-GPU) -> {} | wall={wall_s:.2}s | post_exit_vram_mib={vram_used:?}",
        cpu_small.display_name, gpu_q4.display_name, cpu_small.display_name
    );
    Ok(())
}

fn main() {
    if let Err(e) = run_gate1().and_then(|()| run_gate2()) {
        eprintln!("crucible-v45-verify FAILED: {e}");
        std::process::exit(1);
    }
}
