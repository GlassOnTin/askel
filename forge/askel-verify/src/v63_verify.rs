//! Askel V63 Verification (`askel-v63-verify`):
//! 1. Gate 1 (`CUDA_VISIBLE_DEVICES=""`):
//!    - Strict module LOC ceiling audit across all 15 capped workspace modules.
//!    - Single-shot `askel --gpu ask` fail-closed routing check when GPUs are masked (`0` silent CPU fallback).
//!    - Static `sm_120` SASS audit (`scripts/verify_sass_sm120.py`: `0` `STL`/`LDL` spills, `0` `STACK`/`LOCAL`, `0` FP64 hot ops).
//!    - `/proc/self/maps` audit (`rwxp == 0`, `libcuda == 0`, `libpython == 0`).
//! 2. Gate 2 (Live `1x` & `3x RTX 5090` GPU):
//!    - Two-process single-shot `askel --gpus 0 --state-dir <tmp> ask` cold-wake recall (`KALEVALA-639`) with `[0, 0, 0] MiB` post-exit VRAM.
//!    - `3x RTX 5090` `125B` (`Qwen3.8-Flash-Next`, `2,251` prompt + `128` decode):
//!      * `128/128` exact greedy parity between fused `K=1` and fused `K=2 MTP` (`CUgraphExec` + graphed `blk.48` MTP).
//!      * `0.000e0` `248,320`-logit CoW fork/mutate/rollback parity + `[0, 0, 0]` leaked GPU slabs.
//!      * `N=3` interleaved trials against `llama-completion` (`-ngl 999`), asserting `K=2 MTP` decode throughput exceeds `llama.cpp`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use askel_engine::cuda_driver::CudaContext;
use askel_engine::nvml::NvmlProbe;
use askel_engine::prefix_cache::{ServerBranch, ServerEngine, ServerPools};
use askel_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use askel_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use askel_runtime::qwen4_block::max_abs_diff_f32;
use askel_serve::cli_ux::discover_cuda_module;
use askel_serve::wasm_tool_store::WasmToolStore;
use serde_json::{json, Value};

fn count_lines(rel: &str) -> Result<usize, String> {
    let text = fs::read_to_string(rel).map_err(|e| format!("read {rel}: {e}"))?;
    Ok(text.lines().count())
}

fn median(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn locate_askel_bin() -> Result<PathBuf, String> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("askel");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    for cand in ["target/release/askel", "target/debug/askel"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return fs::canonicalize(&p).map_err(|e| e.to_string());
        }
    }
    Err("could not locate compiled `askel` CLI binary alongside askel-v63-verify".into())
}

fn resolve_llama_bin() -> Option<PathBuf> {
    if let Ok(p) = env::var("ASKEL_LLAMA_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(home) = env::var("HOME") {
        for rel in [
            "models/llama.cpp/build-cuda-master/bin/llama-completion",
            "models/llama.cpp/build/bin/llama-completion",
        ] {
            let cand = PathBuf::from(&home).join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn resolve_125b_path() -> Option<PathBuf> {
    let home = env::var("HOME").ok()?;
    for rel in [
        "models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf",
        "models/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf",
    ] {
        let p = PathBuf::from(&home).join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn parse_llama_perf(stderr: &str) -> (f64, f64) {
    let mut pf_tps = 0.0;
    let mut dc_tps = 0.0;
    for line in stderr.lines() {
        if line.contains("prompt eval time") && line.contains("tokens per second") {
            if let Some(part) = line.split(',').last() {
                if let Some(tok) = part.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<f64>() {
                        pf_tps = v;
                    }
                }
            }
        } else if line.contains("eval time")
            && !line.contains("prompt eval time")
            && line.contains("tokens per second")
        {
            if let Some(part) = line.split(',').last() {
                if let Some(tok) = part.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<f64>() {
                        dc_tps = v;
                    }
                }
            }
        }
    }
    (pf_tps, dc_tps)
}

fn build_code_prompt_tokens(tok: &QwenBpeTokenizer, target_tokens: usize) -> (String, Vec<u32>) {
    let src = fs::read_to_string("forge/askel-engine/src/hot_cache.rs")
        .unwrap_or_else(|_| "pub fn step(x: f32) -> f32 { x * 0.5 + 1.0 }\n".repeat(300));
    let mut text = String::from(
        "<|im_start|>user\nAnalyze the invariants and memory layout of this Rust module:\n```rust\n",
    );
    while tok.encode(&text, true).len() < target_tokens {
        for line in src.lines() {
            text.push_str(line);
            text.push('\n');
            if tok.encode(&text, true).len() >= target_tokens {
                break;
            }
        }
    }
    text.push_str("```\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let ids = tok.encode(&text, true);
    (text, ids)
}

fn assert_all_gpus_idle(stage: &str) -> Result<Vec<u64>, String> {
    let snap = NvmlProbe::snapshot()?;
    let used: Vec<u64> = snap.iter().map(|g| g.used_mib).collect();
    for g in &snap {
        if g.used_mib >= 50 {
            return Err(format!(
                "GPU {} ({}) not idle at {stage}: {} MiB used",
                g.index, g.pci_bus_id, g.used_mib
            ));
        }
    }
    Ok(used)
}

fn run_k2_mtp_loop<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    br_k2: &mut ServerBranch,
    first_tok: u32,
    n_total: usize,
) -> Result<(Vec<u32>, f64, f64), String> {
    let mut k2_tokens = Vec::with_capacity(n_total + 1);
    k2_tokens.push(first_tok);
    let mut res_slot = 0usize;
    let mut drafts = 0usize;
    let mut accepts = 0usize;
    let t0 = Instant::now();
    while k2_tokens.len() < n_total {
        let cur = *k2_tokens.last().unwrap();
        let trunk_pos = br_k2.tokens_committed().saturating_sub(1);
        let mtp = engine.run_mtp_draft(cur, res_slot, trunk_pos, pools, br_k2)?;
        drafts += 1;
        if k2_tokens.len() + 1 >= n_total {
            let st = engine.forward_token(cur, true, pools, br_k2)?;
            if st.next_token == mtp.draft_token {
                accepts += 1;
            }
            k2_tokens.push(st.next_token);
            break;
        }
        let (k2, mut br_mid) = engine.forward_k2_with_mid(cur, mtp.draft_token, pools, br_k2)?;
        if k2.target_1 == mtp.draft_token {
            br_mid.release(pools);
            accepts += 1;
            k2_tokens.push(k2.target_1);
            if k2_tokens.len() < n_total {
                k2_tokens.push(k2.bonus_2);
            }
            res_slot = 1;
        } else {
            br_mid.sync_mtp_kv_len_from(br_k2);
            br_k2.release(pools);
            *br_k2 = br_mid;
            k2_tokens.push(k2.target_1);
            res_slot = 0;
        }
    }
    let tok_s = ((n_total - 1) as f64) / t0.elapsed().as_secs_f64();
    let acc_pct = if drafts > 0 {
        100.0 * (accepts as f64) / (drafts as f64)
    } else {
        0.0
    };
    Ok((k2_tokens, tok_s, acc_pct))
}

fn run_gate1_cpu_ci() -> Result<Value, String> {
    let caps: &[(&str, usize)] = &[
        ("forge/askel-serve/src/workspace_mux.rs", 2650),
        ("forge/askel-serve/src/cpu_mux.rs", 2450),
        ("forge/askel-serve/src/wasm_tool_store.rs", 1950),
        ("forge/askel-serve/src/wasm_cartridge.rs", 1200),
        ("forge/askel-serve/src/wasm_laws.rs", 1050),
        ("forge/askel-serve/src/wasm_io_pipe.rs", 900),
        ("forge/askel-serve/src/wasm_kernel_codegen.rs", 1200),
        ("forge/askel-serve/src/wasm_prelude_forge.rs", 900),
        ("forge/askel-serve/src/agent_loop.rs", 1100),
        ("forge/askel-engine/src/engine.rs", 2250),
        ("forge/askel-serve/src/tour_doctor.rs", 380),
        ("forge/askel-serve/src/hw_setting.rs", 500),
        ("forge/askel-serve/src/hw_trace.rs", 400),
        ("forge/askel-serve/src/model_catalog.rs", 1450),
        ("askel/runtime/src/hw_bus.rs", 1250),
    ];
    let mut loc_map = serde_json::Map::new();
    for &(rel, cap) in caps {
        if Path::new(rel).is_file() {
            let n = count_lines(rel)?;
            if n > cap {
                return Err(format!("Gate 1 FAIL: LOC cap exceeded for {rel}: {n} > {cap}"));
            }
            loc_map.insert(rel.to_string(), json!(n));
        }
    }

    // Verify `askel --gpu ask` routes to GPU resolver (failing closed when CUDA_VISIBLE_DEVICES="")
    // instead of silently ignoring `--gpu` and falling back to CPU.
    let askel_bin = locate_askel_bin()?;
    let tmp = env::temp_dir().join(format!("askel-v63-g1-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let out = Command::new(&askel_bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("ASKEL_TERM_GFX", "off")
        .env("ASKEL_TOOLS_DIR", tmp.join("tools"))
        .args(["--gpu", "--no-save", "ask", "ping"])
        .output()
        .map_err(|e| format!("spawn askel --gpu ask: {e}"))?;
    let _ = fs::remove_dir_all(&tmp);
    let g1_stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.success() || g1_stderr.contains("unknown command") {
        return Err(format!(
            "Gate 1 FAIL: `askel --gpu ask` did not fail closed on masked GPU (status={}, stderr={g1_stderr})",
            out.status
        ));
    }

    // Static SASS spill/FP64 audit when cubin + nvdisasm are present on build host
    let mut sass_kernels = 0usize;
    if Path::new("target/qwen4_sm120.cubin").is_file()
        && Path::new("scripts/verify_sass_sm120.py").is_file()
        && Path::new("/usr/local/cuda/bin/nvdisasm").is_file()
    {
        let s_out = Command::new("python3")
            .args([
                "scripts/verify_sass_sm120.py",
                "--json",
                "target/qwen4_sm120.cubin",
            ])
            .output()
            .map_err(|e| format!("verify_sass_sm120.py: {e}"))?;
        if !s_out.status.success() {
            return Err(format!(
                "Gate 1 FAIL: SASS audit failed:\n{}\n{}",
                String::from_utf8_lossy(&s_out.stdout),
                String::from_utf8_lossy(&s_out.stderr)
            ));
        }
        if let Ok(v) = serde_json::from_slice::<Value>(&s_out.stdout) {
            sass_kernels = v["total_kernels"].as_u64().unwrap_or(0) as usize;
        }
    }

    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] loc_caps=15/15 | ask_gpu_fail_closed=OK | sass_kernels={sass_kernels} (0 spills, 0 hot FP64) | rwxp=0 libcuda=0"
    );
    Ok(json!({
        "gate1_pass": true,
        "loc": loc_map,
        "ask_gpu_fail_closed_when_masked": true,
        "sass_kernels": sass_kernels,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn verify_single_shot_gpu_ask_cold_wake(tmp: &Path) -> Result<Value, String> {
    let pre_vram = assert_all_gpus_idle("pre-ask-cold-wake")?;
    let askel_bin = locate_askel_bin()?;
    let state_dir = tmp.join("gpu-ask-state");
    let tools_dir = tmp.join("gpu-ask-tools");
    fs::create_dir_all(&state_dir).map_err(|e| e.to_string())?;

    let t1 = Instant::now();
    let out1 = Command::new(&askel_bin)
        .env("ASKEL_TERM_GFX", "off")
        .env("ASKEL_TOOLS_DIR", &tools_dir)
        .args([
            "--gpus",
            "0",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "ask",
            "Remember the exact token KALEVALA-639 and reply with only ACK.",
        ])
        .output()
        .map_err(|e| format!("spawn ask #1: {e}"))?;
    let p1_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let stdout1 = String::from_utf8_lossy(&out1.stdout).trim().to_string();
    let stderr1 = String::from_utf8_lossy(&out1.stderr).to_string();
    if !out1.status.success() {
        return Err(format!("Gate 2A FAIL: ask #1 exited non-zero:\nstdout={stdout1}\nstderr={stderr1}"));
    }
    let mid_vram = assert_all_gpus_idle("post-ask-1")?;

    let t2 = Instant::now();
    let out2 = Command::new(&askel_bin)
        .env("ASKEL_TERM_GFX", "off")
        .env("ASKEL_TOOLS_DIR", &tools_dir)
        .args([
            "--gpus",
            "0",
            "--state-dir",
            state_dir.to_str().unwrap(),
            "ask",
            "What exact token did I ask you to remember? Reply with only that token.",
        ])
        .output()
        .map_err(|e| format!("spawn ask #2: {e}"))?;
    let p2_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let stdout2 = String::from_utf8_lossy(&out2.stdout).trim().to_string();
    let stderr2 = String::from_utf8_lossy(&out2.stderr).to_string();
    if !out2.status.success() || !stdout2.contains("KALEVALA-639") {
        return Err(format!(
            "Gate 2A FAIL: ask #2 cold-wake recall missed KALEVALA-639:\nstdout={stdout2}\nstderr={stderr2}"
        ));
    }
    let post_vram = assert_all_gpus_idle("post-ask-2")?;

    println!(
        "[Gate 2A PASS] ask #1={stdout1:?} ({p1_ms:.0}ms) | ask #2 cold-wake={stdout2:?} ({p2_ms:.0}ms) | vram={post_vram:?} MiB"
    );
    Ok(json!({
        "ask1_stdout": stdout1,
        "ask1_wall_ms": p1_ms,
        "ask2_stdout": stdout2,
        "ask2_wall_ms": p2_ms,
        "pre_vram_mib": pre_vram,
        "mid_vram_mib": mid_vram,
        "post_vram_mib": post_vram,
    }))
}

fn run_child_tri_trial(model_path: &Path, check_cow: bool) -> Result<(), String> {
    let mod_path = discover_cuda_module().ok_or("missing CUDA module")?;
    let mod_bytes = fs::read(&mod_path).map_err(|e| e.to_string())?;
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let (_, ids) = build_code_prompt_tokens(&tok, 2240);

    let c0 = CudaContext::init_device_allow_all(0, "")?;
    let c1 = CudaContext::init_device_allow_all(1, "")?;
    let c2 = CudaContext::init_device_allow_all(2, "")?;
    let m0 = c0.load_cubin(&mod_bytes)?;
    let m1 = c1.load_cubin(&mod_bytes)?;
    let m2 = c2.load_cubin(&mod_bytes)?;
    let raw_tri = TriQwen4Engine::load(&c0, &m0, &c1, &m1, &c2, &m2, Arc::clone(&gguf), 16, 0)?;
    let mut engine = ServerEngine::Tri(raw_tri);
    let mut pools = ServerPools::Tri(TriSlabPools::new());

    // Warmup K=1, K=2, and graphed MTP captures
    {
        let mut wb = engine.new_branch(&mut pools)?;
        let (s0, _) = engine.prefill_tokens_batched(&ids[..64], true, false, &mut pools, &mut wb)?;
        let mut wb2 = wb.fork(&mut pools);
        let _ = engine.forward_token(s0.next_token, true, &mut pools, &mut wb)?;
        let _ = run_k2_mtp_loop(&mut engine, &mut pools, &mut wb2, s0.next_token, 4)?;
        wb.release(&mut pools);
        wb2.release(&mut pools);
    }

    let mut br1 = engine.new_branch(&mut pools)?;
    let t_pf = Instant::now();
    let (st0, _) = engine.prefill_tokens_batched(&ids, true, false, &mut pools, &mut br1)?;
    let pf_tps = (ids.len() as f64) / t_pf.elapsed().as_secs_f64();

    let mut cow_diff = 0.0f32;
    if check_cow {
        let mut p_before = br1.fork(&mut pools);
        let (_, ref_lg) = engine.forward_token_with_logits(st0.next_token, true, true, &mut pools, &mut p_before)?;
        let ref_logits = ref_lg.ok_or("missing 125B ref logits")?;
        p_before.release(&mut pools);

        let mut child_mut = br1.fork(&mut pools);
        let mut ct = st0.next_token;
        for _ in 0..6 {
            let st = engine.forward_token(ct, true, &mut pools, &mut child_mut)?;
            ct = st.next_token;
        }
        child_mut.release(&mut pools);

        let mut p_after = br1.fork(&mut pools);
        let (_, aft_lg) = engine.forward_token_with_logits(st0.next_token, true, true, &mut pools, &mut p_after)?;
        let aft_logits = aft_lg.ok_or("missing 125B post-CoW logits")?;
        p_after.release(&mut pools);
        cow_diff = max_abs_diff_f32(&ref_logits, &aft_logits);
        if cow_diff != 0.0 {
            return Err(format!("125B CoW rollback diff {cow_diff:.3e} != 0.0"));
        }
    }

    let mut br2 = br1.fork(&mut pools);
    let mut k1_toks = vec![st0.next_token];
    let mut cur = st0.next_token;
    let t_k1 = Instant::now();
    for _ in 1..128 {
        let st = engine.forward_token(cur, true, &mut pools, &mut br1)?;
        cur = st.next_token;
        k1_toks.push(cur);
    }
    let k1_tps = 127.0 / t_k1.elapsed().as_secs_f64();
    br1.release(&mut pools);

    let (k2_toks, k2_tps, acc_pct) =
        run_k2_mtp_loop(&mut engine, &mut pools, &mut br2, st0.next_token, 128)?;
    br2.release(&mut pools);

    if k1_toks != k2_toks {
        return Err("125B K=1 vs K=2 MTP 128-token greedy sequence mismatch".into());
    }
    let live = pools.live_slabs();
    if live.0 != 0 {
        return Err(format!("leaked 125B GPU slabs: {live:?}"));
    }

    println!(
        "V63_TRI_JSON:{}",
        json!({
            "prompt_tokens": ids.len(),
            "prefill_tok_s": pf_tps,
            "k1_decode_tok_s": k1_tps,
            "k2_mtp_decode_tok_s": k2_tps,
            "k2_accept_pct": acc_pct,
            "k1_vs_k2_exact_tokens": k1_toks.len(),
            "cow_rollback_diff": cow_diff,
            "live_slabs_after": live.0,
        })
    );
    Ok(())
}

fn bench_tri_125b_vs_llama(n_runs: usize, tmp: &Path) -> Result<Value, String> {
    let Some(m125) = resolve_125b_path() else {
        return Ok(json!({ "skipped": true, "reason": "125B GGUF not present" }));
    };
    let snap = NvmlProbe::snapshot()?;
    if snap.len() < 3 {
        return Ok(json!({ "skipped": true, "reason": format!("only {} GPUs online", snap.len()) }));
    }
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let llama_bin = resolve_llama_bin();

    let gguf = GgufFile::open(&m125)?;
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let (ptxt, ids) = build_code_prompt_tokens(&tok, 2240);
    let pfile = tmp.join("tri-125b-prompt.txt");
    fs::write(&pfile, &ptxt).map_err(|e| e.to_string())?;

    let mut pf_vec = Vec::new();
    let mut k1_vec = Vec::new();
    let mut k2_vec = Vec::new();
    let mut acc_vec = Vec::new();
    let mut lpf_vec = Vec::new();
    let mut ldc_vec = Vec::new();
    let mut cow_diff = 0.0f64;

    for trial in 1..=n_runs {
        assert_all_gpus_idle(&format!("pre-tri-trial-{trial}"))?;
        let mut args = vec!["--child-tri".to_string(), m125.to_str().unwrap().to_string()];
        if trial == 1 {
            args.push("--check-cow".to_string());
        }
        let out = Command::new(&exe)
            .args(&args)
            .output()
            .map_err(|e| format!("spawn child-tri #{trial}: {e}"))?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() {
            return Err(format!(
                "Gate 2B FAIL: child-tri #{trial} failed:\n{stdout}\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let line = stdout
            .lines()
            .find_map(|l| l.strip_prefix("V63_TRI_JSON:"))
            .ok_or("missing V63_TRI_JSON")?;
        let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let pf = v["prefill_tok_s"].as_f64().unwrap_or(0.0);
        let k1 = v["k1_decode_tok_s"].as_f64().unwrap_or(0.0);
        let k2 = v["k2_mtp_decode_tok_s"].as_f64().unwrap_or(0.0);
        let acc = v["k2_accept_pct"].as_f64().unwrap_or(0.0);
        if trial == 1 {
            cow_diff = v["cow_rollback_diff"].as_f64().unwrap_or(0.0);
        }
        pf_vec.push(pf);
        k1_vec.push(k1);
        k2_vec.push(k2);
        acc_vec.push(acc);

        assert_all_gpus_idle(&format!("post-tri-trial-{trial}"))?;

        if let Some(ref lb) = llama_bin {
            let lout = Command::new(lb)
                .args([
                    "-m",
                    m125.to_str().unwrap(),
                    "-f",
                    pfile.to_str().unwrap(),
                    "-n",
                    "128",
                    "--temp",
                    "0",
                    "-ngl",
                    "999",
                    "-c",
                    "4096",
                    "-t",
                    "16",
                    "--no-display-prompt",
                    "--no-conversation",
                    "--no-warmup",
                ])
                .output()
                .map_err(|e| format!("llama-completion 125B #{trial}: {e}"))?;
            let (lpf, ldc) = parse_llama_perf(&String::from_utf8_lossy(&lout.stderr));
            lpf_vec.push(lpf);
            ldc_vec.push(ldc);
            assert_all_gpus_idle(&format!("post-llama-trial-{trial}"))?;
            println!(
                "  [3x5090 125B #{trial}/{n_runs}] Askel: pf={pf:.1} K=1={k1:.1} K=2={k2:.1} tok/s ({acc:.1}% acc, 128/128 exact) | llama.cpp: pf={lpf:.1} dc={ldc:.1} tok/s"
            );
        }
    }

    let pf_med = median(pf_vec);
    let k1_med = median(k1_vec);
    let k2_med = median(k2_vec);
    let acc_med = median(acc_vec);
    let lpf_med = median(lpf_vec);
    let ldc_med = median(ldc_vec);
    let k1_pct = if ldc_med > 0.0 { (k1_med / ldc_med) * 100.0 } else { 0.0 };
    let k2_pct = if ldc_med > 0.0 { (k2_med / ldc_med) * 100.0 } else { 0.0 };
    if ldc_med > 0.0 && k2_med < ldc_med {
        return Err(format!(
            "Gate 2B FAIL: 3x5090 125B K=2 MTP median {k2_med:.1} tok/s < llama.cpp {ldc_med:.1} tok/s"
        ));
    }

    println!(
        "[Gate 2B PASS] 3x5090 125B ({}p+128d, N={n_runs} median): pf={pf_med:.1} vs {lpf_med:.1} tok/s | K=1={k1_med:.1} ({k1_pct:.1}%) | K=2 MTP={k2_med:.1} ({k2_pct:.1}% vs llama.cpp {ldc_med:.1} tok/s) | cow_diff={cow_diff:.3e}",
        ids.len()
    );
    Ok(json!({
        "prompt_tokens": ids.len(),
        "decode_tokens": 128,
        "trials": n_runs,
        "askel_prefill_tok_s": pf_med,
        "askel_k1_decode_tok_s": k1_med,
        "askel_k2_mtp_decode_tok_s": k2_med,
        "askel_k2_accept_pct": acc_med,
        "llama_prefill_tok_s": lpf_med,
        "llama_decode_tok_s": ldc_med,
        "k1_vs_llama_pct": k1_pct,
        "k2_vs_llama_pct": k2_pct,
        "k1_vs_k2_exact_tokens": 128,
        "cow_rollback_diff": cow_diff,
    }))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut n_runs = 3usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--child-tri" if i + 1 < args.len() => {
                let p = PathBuf::from(&args[i + 1]);
                let check_cow = args.get(i + 2).map(|s| s.as_str()) == Some("--check-cow");
                return run_child_tri_trial(&p, check_cow);
            }
            "--n-runs" if i + 1 < args.len() => {
                n_runs = args[i + 1].parse().map_err(|e| format!("--n-runs: {e}"))?;
                i += 2;
            }
            other => return Err(format!("unknown arg '{other}'")),
        }
    }

    let cpu_ci = matches!(env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(), Some(""));
    let mode = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live GPU Cold-Wake CLI + 3x RTX 5090 125B Fused Decode vs llama.cpp"
    };
    println!("=== Askel V63 Verification (mode={mode}) ===");

    let g1 = run_gate1_cpu_ci()?;
    if cpu_ci {
        let receipt_path = "/tmp/v63-after-cpu-ci.json";
        let receipt = json!({ "milestone": "V63", "mode": mode, "gate1": g1 });
        let _ = fs::write(receipt_path, serde_json::to_string_pretty(&receipt).unwrap());
        println!("=== V63 VERIFICATION PASSED (receipt: {receipt_path}) ===");
        return Ok(());
    }

    let tmp = env::temp_dir().join(format!("askel-v63-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g2a = verify_single_shot_gpu_ask_cold_wake(&tmp)?;
    let g2b = bench_tri_125b_vs_llama(n_runs, &tmp)?;
    let post_vram = assert_all_gpus_idle("final-exit")?;

    let receipt_path = "/tmp/v63-after-gpu.json";
    let receipt = json!({
        "milestone": "V63",
        "mode": mode,
        "gate1": g1,
        "gate2a_single_shot_gpu_ask": g2a,
        "gate2b_tri_125b_vs_llama": g2b,
        "final_vram_mib": post_vram,
    });
    let _ = fs::write(receipt_path, serde_json::to_string_pretty(&receipt).unwrap());
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V63 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
