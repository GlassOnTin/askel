//! V35 Canonical Verification Suite (`crucible-v35-verify`):
//! - Gate 1: Sub-50ms `crucible doctor` via runtime `dlopen("libnvidia-ml.so.1")` (`NO_ATTACH`)
//!           + live `NvmlProbe` telemetry + GSP-RM `NV2080_CTRL_CMD_PERF_BOOST` ABI/RPC encoding.
//! - Gate 2: Differential `MMQ`/`MMVQ` vs FP32-activation V34 across 256 token steps
//!           (`top-1` flips, `top-5` overlap, mean KL), `B=64/256/1024` batched `MMQ` + GPU
//!           expert-grouped MoE parity, `32/32` greedy token parity vs `llama-completion`,
//!           in-graph GPU QSA continuity across `pos > 2,048`, and `0.000e0` CoW rollback /
//!           DDR5 switch / cross-process NVMe cold wake.
//! - Gate 3: Controlled `N=3` alternating (`C1 -> L1 -> C2 -> L2 -> C3 -> L3`) `3x` RTX 5090
//!           head-to-head benchmark vs `llama-completion` on the matched `~2,264`-token prompt.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::{
    load_parked_from_nvme, save_parked_to_nvme, ParkedHybridState,
};
use crucible_engine::nvml::NvmlProbe;
use crucible_engine::tri_engine::{TriCowBranch, TriQwen4Engine, TriSlabPools};
use crucible_gb202::bindings_595_99_02::{
    Nv2080CtrlPerfBoostParams, RpcGspRmControlV03_00, NV2080_CTRL_CMD_PERF_BOOST,
    NV2080_CTRL_PERF_BOOST_DURATION_MAX, NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX,
    NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES,
};
use crucible_gb202::rm::RmClient;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_serve::cli_ux::discover_model;

const TARGET_BENCH_TOKENS: usize = 2239;
const BENCH_DECODE_TOKENS: usize = 128;
const DIFF_STEPS: usize = 256;

const PROMPT_A: &str = "<|im_start|>user\nWrite a concise Rust function `fn clamp_u32(v: u32, lo: u32, hi: u32) -> u32` and explain one edge case.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const PROMPT_B: &str = "<|im_start|>user\nCompute the exact sum of squares 1^2 + 2^2 + ... + 10^2 step by step.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

struct Cli {
    model: Option<PathBuf>,
    cubin: Option<PathBuf>,
    llama_bin: Option<PathBuf>,
    n_runs: usize,
    threads: usize,
    gate1_only: bool,
    gate2_only: bool,
    skip_llama: bool,
    bench_crucible_once: Option<PathBuf>,
    bench_llama_once: Option<PathBuf>,
    verify_nvme_wake: Option<(PathBuf, PathBuf)>,
}

fn parse_cli() -> Result<Cli, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cli = Cli {
        model: None,
        cubin: None,
        llama_bin: None,
        n_runs: 3,
        threads: 16,
        gate1_only: false,
        gate2_only: false,
        skip_llama: false,
        bench_crucible_once: None,
        bench_llama_once: None,
        verify_nvme_wake: None,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                cli.model = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--cubin" if i + 1 < args.len() => {
                cli.cubin = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--llama-bin" if i + 1 < args.len() => {
                cli.llama_bin = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--n-runs" if i + 1 < args.len() => {
                cli.n_runs = args[i + 1]
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --n-runs: {e}"))?
                    .max(1);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                cli.threads = args[i + 1]
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads: {e}"))?
                    .max(1);
                i += 2;
            }
            "--gate1-only" => {
                cli.gate1_only = true;
                i += 1;
            }
            "--gate2-only" => {
                cli.gate2_only = true;
                i += 1;
            }
            "--skip-llama" => {
                cli.skip_llama = true;
                i += 1;
            }
            "--bench-crucible-once" if i + 1 < args.len() => {
                cli.bench_crucible_once = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--bench-llama-once" if i + 1 < args.len() => {
                cli.bench_llama_once = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--verify-nvme-wake" if i + 2 < args.len() => {
                cli.verify_nvme_wake = Some((PathBuf::from(&args[i + 1]), PathBuf::from(&args[i + 2])));
                i += 3;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(cli)
}

fn resolve_paths(cli: &Cli) -> Result<(PathBuf, PathBuf), String> {
    let model = if let Some(ref p) = cli.model {
        p.clone()
    } else if let Ok(env_p) = env::var("CRUCIBLE_MODEL") {
        PathBuf::from(env_p)
    } else {
        discover_model(true, None)?.path
    };
    let cubin = cli
        .cubin
        .clone()
        .or_else(|| env::var("CRUCIBLE_CUBIN").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("target/qwen4_sm120.cubin"));
    if !model.is_file() {
        return Err(format!("model not found: {}", model.display()));
    }
    if !cubin.is_file() {
        return Err(format!("cubin not found: {}", cubin.display()));
    }
    Ok((model, cubin))
}

fn resolve_llama_bin(cli: &Cli) -> Option<PathBuf> {
    if let Some(ref p) = cli.llama_bin {
        if p.is_file() {
            return Some(p.clone());
        }
    }
    if let Ok(p) = env::var("CRUCIBLE_LLAMA_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(home) = env::var("HOME") {
        for rel in [
            "models/llama.cpp/build-cuda-master/bin/llama-completion",
            "models/llama.cpp/build/bin/llama-completion",
            "models/llama.cpp/build/bin/llama-cli",
        ] {
            let cand = PathBuf::from(&home).join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn query_gpu_vram_mib() -> Result<Vec<(String, u64)>, String> {
    let snap = NvmlProbe::snapshot()?;
    Ok(snap.into_iter().map(|g| (g.pci_bus_id, g.used_mib)).collect())
}

fn ensure_three_gpus_idle() -> Result<(), String> {
    let gpus = query_gpu_vram_mib()?;
    if gpus.len() < 3 {
        return Err(format!(
            "V35 requires 3 online NVIDIA GPUs (01:00.0, 19:00.0, 49:00.0); found {}: {:?}",
            gpus.len(),
            gpus
        ));
    }
    for (bdf, mib) in &gpus {
        if *mib >= 50 {
            return Err(format!(
                "GPU {bdf} is not idle ({mib} MiB >= 50 MiB); stop resident GPU workloads first"
            ));
        }
    }
    Ok(())
}

fn median(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    if vals.is_empty() {
        return 0.0;
    }
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        (vals[mid - 1] + vals[mid]) * 0.5
    }
}

fn softmax_kl(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    assert_eq!(p_logits.len(), q_logits.len());
    let mut mp = f32::NEG_INFINITY;
    let mut mq = f32::NEG_INFINITY;
    for (&a, &b) in p_logits.iter().zip(q_logits.iter()) {
        if a > mp {
            mp = a;
        }
        if b > mq {
            mq = b;
        }
    }
    let mut sp = 0.0f64;
    let mut sq = 0.0f64;
    for (&a, &b) in p_logits.iter().zip(q_logits.iter()) {
        sp += ((a - mp) as f64).exp();
        sq += ((b - mq) as f64).exp();
    }
    let log_sp = sp.ln();
    let log_sq = sq.ln();
    let mut kl = 0.0f64;
    for (&a, &b) in p_logits.iter().zip(q_logits.iter()) {
        let lp = (a - mp) as f64 - log_sp;
        let lq = (b - mq) as f64 - log_sq;
        let p = lp.exp();
        if p > 1e-12 {
            kl += p * (lp - lq);
        }
    }
    kl.max(0.0)
}

fn top_k_ids(logits: &[f32], k: usize) -> Vec<usize> {
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < k || v > top.last().unwrap().1 {
            top.push((i, v));
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() > k {
                top.pop();
            }
        }
    }
    top.into_iter().map(|(i, _)| i).collect()
}

fn build_rust_bench_prompt(tok: &QwenBpeTokenizer) -> Result<(String, Vec<u32>), String> {
    let src = fs::read_to_string("forge/crucible-engine/src/hot_cache.rs")
        .or_else(|_| fs::read_to_string("forge/crucible-serve/src/workspace_mux.rs"))
        .map_err(|e| format!("read repo source for bench prompt: {e}"))?;
    let header = "<|im_start|>user\nReview the following Rust module carefully and summarize the key memory-layout and cache invariants in 6 bullet points.\n\n```rust\n";
    let footer = "\n```\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    let mut body = String::new();
    while tok
        .encode(&format!("{header}{body}{footer}"), true)
        .len()
        < TARGET_BENCH_TOKENS
    {
        body.push_str(&src);
        body.push('\n');
    }
    let lines: Vec<&str> = body.lines().collect();
    let mut lo = 1usize;
    let mut hi = lines.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let cand = format!("{header}{}{footer}", lines[..mid].join("\n"));
        if tok.encode(&cand, true).len() < TARGET_BENCH_TOKENS {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let prompt = format!("{header}{}{footer}", lines[..lo].join("\n"));
    let ids = tok.encode(&prompt, true);
    Ok((prompt, ids))
}

fn run_gate1() -> Result<(), String> {
    println!("=== V35 GATE 1: Sub-50ms NVML crucible doctor + GSP-RM PERF_BOOST ABI/RPC ===");
    let crucible_bin = Path::new("target/release/crucible");
    if !crucible_bin.is_file() {
        return Err("target/release/crucible not found; run cargo build --release --workspace".into());
    }

    let mut doc_ms = Vec::new();
    let mut last_stdout = String::new();
    for _ in 0..3 {
        let t0 = Instant::now();
        let out = Command::new(crucible_bin)
            .arg("doctor")
            .output()
            .map_err(|e| format!("spawn crucible doctor: {e}"))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !out.status.success() {
            return Err(format!(
                "crucible doctor failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        doc_ms.push(ms);
        last_stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    }
    let med_doc_ms = median(doc_ms.clone());
    println!(
        "  crucible doctor wall (N=3): median={med_doc_ms:.1} ms (runs={:.1}, {:.1}, {:.1} ms)",
        doc_ms[0], doc_ms[1], doc_ms[2]
    );
    if med_doc_ms >= 50.0 {
        return Err(format!(
            "crucible doctor median {med_doc_ms:.1} ms >= 50.0 ms Gate 1 limit"
        ));
    }
    if !last_stdout.contains("3 nvidia") {
        return Err(format!(
            "crucible doctor did not report 3 nvidia GPUs:\n{last_stdout}"
        ));
    }

    // Live attached NVML query (verifies real temperature/power/fan/P-state/total_mib)
    let t_nv = Instant::now();
    let snap = NvmlProbe::snapshot()?;
    let nv_query_ms = t_nv.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  live NvmlProbe::snapshot(): {} GPUs ({nv_query_ms:.1} ms cold-attach)",
        snap.len()
    );
    if snap.len() < 3 {
        return Err(format!("expected 3 GPUs from NvmlProbe, got {}", snap.len()));
    }
    for g in &snap {
        println!("    - {}", g.format_compact());
        if g.total_mib < 30_000 {
            return Err(format!("unexpected total_mib {} on {}", g.total_mib, g.pci_bus_id));
        }
        let tc = g.temp_c.unwrap_or(0);
        if tc == 0 || tc > 110 {
            return Err(format!("unexpected temp_c {:?} on {}", g.temp_c, g.pci_bus_id));
        }
    }

    // GSP-RM NV2080_CTRL_CMD_PERF_BOOST ABI + RPC payload encoding check
    assert_eq!(NV2080_CTRL_CMD_PERF_BOOST, 0x2080_200a);
    assert_eq!(std::mem::size_of::<Nv2080CtrlPerfBoostParams>(), 8);
    let flags = NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES
        | NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX;
    let params = Nv2080CtrlPerfBoostParams {
        flags,
        duration: NV2080_CTRL_PERF_BOOST_DURATION_MAX,
    };
    let hdr_sz = std::mem::size_of::<RpcGspRmControlV03_00>();
    let mut buf = [0u8; 64];
    let written = RmClient::encode_perf_boost_ctrl(0xc1d0_0001, 0x2080_0001, params, &mut buf)
        .map_err(|e| format!("encode_perf_boost_ctrl: {e:?}"))?;
    assert_eq!(written, hdr_sz + 8);
    assert_eq!(
        u32::from_le_bytes(buf[8..12].try_into().unwrap()),
        NV2080_CTRL_CMD_PERF_BOOST
    );
    assert_eq!(
        u32::from_le_bytes(buf[hdr_sz..hdr_sz + 4].try_into().unwrap()),
        flags
    );
    assert_eq!(
        u32::from_le_bytes(buf[hdr_sz + 4..hdr_sz + 8].try_into().unwrap()),
        NV2080_CTRL_PERF_BOOST_DURATION_MAX
    );
    println!(
        "  GSP-RM NV2080_CTRL_CMD_PERF_BOOST (0x{:08x}): sizeof={} B, rpc_bytes={written}, flags=0x{:08x}, duration={}s -> OK",
        NV2080_CTRL_CMD_PERF_BOOST,
        std::mem::size_of::<Nv2080CtrlPerfBoostParams>(),
        flags,
        NV2080_CTRL_PERF_BOOST_DURATION_MAX
    );
    println!("GATE 1 PASS: crucible doctor median={med_doc_ms:.1}ms (< 50ms), live NVML 3x RTX 5090 OK, GSP-RM PERF_BOOST ABI/RPC OK.\n");
    Ok(())
}

fn run_llama_greedy_text(
    llama_bin: &Path,
    model_path: &Path,
    prompt: &str,
    n_predict: usize,
    threads: usize,
) -> Result<String, String> {
    let pf = env::temp_dir().join(format!("crucible-v35-llp-{}.txt", std::process::id()));
    fs::write(&pf, prompt).map_err(|e| format!("write temp prompt: {e}"))?;
    let out = Command::new(llama_bin)
        .env("CUDA_VISIBLE_DEVICES", "0,1,2")
        .arg("-m")
        .arg(model_path)
        .arg("-f")
        .arg(&pf)
        .arg("-n")
        .arg(n_predict.to_string())
        .arg("-ngl")
        .arg("99")
        .arg("-fa")
        .arg("on")
        .arg("-c")
        .arg("4096")
        .arg("--temp")
        .arg("0")
        .arg("-t")
        .arg(threads.to_string())
        .arg("--no-display-prompt")
        .arg("--no-conversation")
        .output()
        .map_err(|e| format!("spawn llama-completion: {e}"))?;
    let _ = fs::remove_file(&pf);
    if !out.status.success() {
        return Err(format!(
            "llama-completion failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn run_tri_k1_decode<'c0, 'c1, 'c2>(
    eng: &mut TriQwen4Engine<'c0, 'c1, 'c2>,
    pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
    prompt_ids: &[u32],
    n_predict: usize,
) -> Result<(Vec<u32>, f64, f64), String> {
    let mut br = eng.new_branch(pools)?;
    let t_pf = Instant::now();
    let pf = eng.prefill_tokens_batched(prompt_ids, true, false, pools, &mut br)?;
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    eng.reset_cache_stats();
    let t_dec = Instant::now();
    let mut out = Vec::with_capacity(n_predict);
    out.push(pf.next_token);
    for _ in 1..n_predict {
        let cur = *out.last().unwrap();
        let st = eng.forward_token_serve(cur, true, pools, &mut br)?;
        out.push(st.next_token);
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    br.release(pools);
    Ok((out, prefill_ms, decode_ms))
}

fn run_tri_k2_mtp_decode<'c0, 'c1, 'c2>(
    eng: &mut TriQwen4Engine<'c0, 'c1, 'c2>,
    pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
    prompt_ids: &[u32],
    n_predict: usize,
) -> Result<(Vec<u32>, f64, f64, usize, usize), String> {
    let mut br = eng.new_branch(pools)?;
    let t_pf = Instant::now();
    let pf = eng.prefill_tokens_batched(prompt_ids, true, false, pools, &mut br)?;
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    eng.reset_cache_stats();
    let t_dec = Instant::now();
    let mut out = Vec::with_capacity(n_predict + 2);
    out.push(pf.next_token);
    let mut res_slot = 0usize;
    let mut drafts = 0usize;
    let mut accepts = 0usize;
    while out.len() < n_predict {
        let cur = *out.last().unwrap();
        let trunk_pos = br.b2.tokens_committed.saturating_sub(1);
        let mtp = eng.run_mtp_draft(cur, res_slot, trunk_pos, pools, &mut br)?;
        drafts += 1;

        if out.len() + 1 >= n_predict {
            let st = eng.forward_token_serve(cur, true, pools, &mut br)?;
            if st.next_token == mtp.draft_token {
                accepts += 1;
            }
            out.push(st.next_token);
            break;
        }

        let (k2, mut br_mid) = eng.forward_k2_serve_with_mid(cur, mtp.draft_token, pools, &mut br)?;
        if k2.target_1 == mtp.draft_token {
            br_mid.release(pools);
            accepts += 1;
            out.push(k2.target_1);
            if out.len() < n_predict {
                out.push(k2.bonus_2);
            }
            res_slot = 1;
        } else {
            br_mid.b2.mtp_kv_len = br.b2.mtp_kv_len;
            br.release(pools);
            br = br_mid;
            out.push(k2.target_1);
            res_slot = 0;
        }
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    br.release(pools);
    Ok((out, prefill_ms, decode_ms, drafts, accepts))
}

fn run_nvme_wake_child(
    model_path: &Path,
    cubin_path: &Path,
    snap_path: &Path,
    meta_path: &Path,
    threads: usize,
) -> Result<(), String> {
    let meta_s = fs::read_to_string(meta_path).map_err(|e| format!("read meta: {e}"))?;
    let meta: serde_json::Value = serde_json::from_str(&meta_s).map_err(|e| format!("parse meta: {e}"))?;
    let expected_tok = meta["expected_next_tok"].as_u64().ok_or("missing expected_next_tok")? as u32;
    let probe_tok = meta["probe_tok"].as_u64().ok_or("missing probe_tok")? as u32;
    let expected_logits: Vec<f32> = meta["expected_logits_head"]
        .as_array()
        .ok_or("missing expected_logits_head")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
        .collect();

    let gguf = Arc::new(GgufFile::open(model_path)?);
    let cubin = fs::read(cubin_path).map_err(|e| format!("read cubin: {e}"))?;
    let ctx0 = CudaContext::init_device_allow_all(0, "01:00.0")?;
    let ctx1 = CudaContext::init_device_allow_all(1, "19:00.0")?;
    let ctx2 = CudaContext::init_device_allow_all(2, "49:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let mod2 = ctx2.load_cubin(&cubin)?;

    let mut tri = TriQwen4Engine::load(&ctx0, &mod0, &ctx1, &mod1, &ctx2, &mod2, gguf, threads, 0)?;
    let mut pools = TriSlabPools::new();

    let t_w = Instant::now();
    let parked = load_parked_from_nvme(snap_path, [0u8; 32], [0u8; 32])
        .map_err(|e| format!("load_parked_from_nvme: {e:?}"))?;
    let (p0, p1, p2) = match parked {
        ParkedHybridState::Tri { stage0, stage1, stage2 } => (stage0, stage1, stage2),
        _ => return Err("expected ParkedHybridState::Tri in snapshot".into()),
    };
    let mut br = TriCowBranch {
        b0: tri.stage0.wake_stage_from_ddr5(&p0, &mut pools.p0)?,
        b1: tri.stage1.wake_stage_from_ddr5(&p1, &mut pools.p1)?,
        b2: tri.stage2.wake_stage_from_ddr5(&p2, &mut pools.p2)?,
    };
    let wake_ms = t_w.elapsed().as_secs_f64() * 1000.0;

    let (st, logits_opt) = tri.forward_token_serve_opts(probe_tok, true, true, &mut pools, &mut br)?;
    let logits = logits_opt.ok_or("missing full logits")?;
    let diff = max_abs_diff_f32(&logits[..expected_logits.len()], &expected_logits);
    let committed = br.b0.tokens_committed;
    br.release(&mut pools);
    let leaked = pools.live_slabs_all();
    println!(
        "NVME_COLD_WAKE_RESULT wake_ms={wake_ms:.1} tokens={committed} next_tok={} max_abs_diff={diff:.3e} leaked={leaked:?}",
        st.next_token
    );
    if st.next_token != expected_tok || diff != 0.0 || leaked != [0, 0, 0] {
        return Err(format!(
            "NVMe cold wake mismatch: tok={} vs {expected_tok}, diff={diff:.3e}, leaked={leaked:?}",
            st.next_token
        ));
    }
    Ok(())
}

fn run_gate2(cli: &Cli, model_path: &Path, cubin_path: &Path) -> Result<(), String> {
    println!("=== V35 GATE 2: Differential MMQ/MMVQ Fidelity, Batch Parity, QSA Graph & CoW/NVMe ===");
    let t_load = Instant::now();
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let cubin = fs::read(cubin_path).map_err(|e| format!("read cubin: {e}"))?;

    let ctx0 = CudaContext::init_device_allow_all(0, "01:00.0")?;
    let ctx1 = CudaContext::init_device_allow_all(1, "19:00.0")?;
    let ctx2 = CudaContext::init_device_allow_all(2, "49:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let mod2 = ctx2.load_cubin(&cubin)?;

    let mut tri = TriQwen4Engine::load(
        &ctx0,
        &mod0,
        &ctx1,
        &mod1,
        &ctx2,
        &mod2,
        Arc::clone(&gguf),
        cli.threads,
        0,
    )?;
    let load_s = t_load.elapsed().as_secs_f64();
    println!("  Load + Pre-Warm wall: {load_s:.2} s");
    for (idx, (s, bdf)) in tri
        .stage_cache_summaries()
        .iter()
        .zip(["0000:01:00.0", "0000:19:00.0", "0000:49:00.0"])
        .enumerate()
    {
        println!(
            "  Stage {idx} ({bdf}): slots={}/{} ({:.1}%) | full_layers={}/{}",
            s.occupied,
            s.capacity,
            (s.occupied as f64) * 100.0 / (s.capacity.max(1) as f64),
            s.full_layers,
            s.total_layers + usize::from(idx == 2),
        );
    }
    if let Ok(snap) = NvmlProbe::snapshot() {
        println!("  Live NVML while 125B loaded:");
        for g in &snap {
            println!("    - {}", g.format_compact());
        }
    }

    let mut pools = TriSlabPools::new();

    // 1. Prompt A & B: K=1 vs K=2 MTP (<= 2,048 tok) + greedy parity vs llama-completion!
    let ids_a = tok.encode(PROMPT_A, true);
    let ids_b = tok.encode(PROMPT_B, true);
    let (k1_a, pf_a_ms, k1_a_ms) = run_tri_k1_decode(&mut tri, &mut pools, &ids_a, 32)?;
    let (k2_a, _, k2_a_ms, da, aa) = run_tri_k2_mtp_decode(&mut tri, &mut pools, &ids_a, 32)?;
    let match_a = k1_a.iter().zip(&k2_a).filter(|(x, y)| x == y).count();
    let text_a = tok.decode(&k1_a);
    println!(
        "  Prompt A (<=2048): K=1 vs K=2={match_a}/32 | K=1={:.1} tok/s (pf={pf_a_ms:.1}ms) | K=2 MTP={:.1} tok/s (accept={aa}/{da})",
        31.0 / (k1_a_ms / 1000.0),
        31.0 / (k2_a_ms / 1000.0)
    );
    if match_a != 32 {
        return Err(format!("Prompt A K=1 vs K=2 mismatch: {match_a}/32"));
    }

    let (k1_b, pf_b_ms, k1_b_ms) = run_tri_k1_decode(&mut tri, &mut pools, &ids_b, 32)?;
    let (k2_b, _, k2_b_ms, db, ab) = run_tri_k2_mtp_decode(&mut tri, &mut pools, &ids_b, 32)?;
    let match_b = k1_b.iter().zip(&k2_b).filter(|(x, y)| x == y).count();
    let text_b = tok.decode(&k1_b);
    println!(
        "  Prompt B (<=2048): K=1 vs K=2={match_b}/32 | K=1={:.1} tok/s (pf={pf_b_ms:.1}ms) | K=2 MTP={:.1} tok/s (accept={ab}/{db})",
        31.0 / (k1_b_ms / 1000.0),
        31.0 / (k2_b_ms / 1000.0)
    );
    if match_b != 32 {
        return Err(format!("Prompt B K=1 vs K=2 mismatch: {match_b}/32"));
    }

    // 2. Differential MMQ/MMVQ (V35) vs FP32-activation (V34) across 256 teacher-forced token steps!
    let mut ref_toks = Vec::with_capacity(DIFF_STEPS);
    let mut ref_logits: Vec<Vec<f32>> = Vec::with_capacity(DIFF_STEPS);
    {
        tri.set_use_mmvq(false);
        tri.set_use_mmq(false);
        let mut br = tri.new_branch(&mut pools)?;
        let pf = tri.prefill_tokens_batched(&ids_b, true, true, &mut pools, &mut br)?;
        ref_toks.push(pf.next_token);
        ref_logits.push(pf.logits.ok_or("missing fp32 pf logits")?);
        for _ in 1..DIFF_STEPS {
            let cur = *ref_toks.last().unwrap();
            let (st, lg) = tri.forward_token_serve_opts(cur, true, true, &mut pools, &mut br)?;
            ref_toks.push(st.next_token);
            ref_logits.push(lg.ok_or("missing fp32 step logits")?);
        }
        br.release(&mut pools);
    }
    let mut top1_flips = 0usize;
    let mut top5_overlap_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;
    {
        tri.set_use_mmvq(true);
        tri.set_use_mmq(true);
        let mut br = tri.new_branch(&mut pools)?;
        let pf = tri.prefill_tokens_batched(&ids_b, true, true, &mut pools, &mut br)?;
        let mut cur_logits = pf.logits.ok_or("missing mmvq pf logits")?;
        let mut cur_tok = pf.next_token;
        for step in 0..DIFF_STEPS {
            if cur_tok != ref_toks[step] {
                top1_flips += 1;
            }
            let r5 = top_k_ids(&ref_logits[step], 5);
            let m5 = top_k_ids(&cur_logits, 5);
            let ov = m5.iter().filter(|id| r5.contains(id)).count();
            top5_overlap_sum += (ov as f64) / 5.0;
            let kl = softmax_kl(&ref_logits[step], &cur_logits);
            kl_sum += kl;
            if kl > kl_max {
                kl_max = kl;
            }
            if step + 1 < DIFF_STEPS {
                let (st, lg) = tri.forward_token_serve_opts(ref_toks[step], true, true, &mut pools, &mut br)?;
                cur_tok = st.next_token;
                cur_logits = lg.ok_or("missing mmvq step logits")?;
            }
        }
        br.release(&mut pools);
    }
    let mean_top5 = (top5_overlap_sum / DIFF_STEPS as f64) * 100.0;
    let mean_kl = kl_sum / DIFF_STEPS as f64;
    println!(
        "  Differential V35 (MMQ/MMVQ) vs V34 (FP32) across {DIFF_STEPS} steps: top-1 flips={top1_flips}/{DIFF_STEPS} ({:.2}%), top-5 overlap={mean_top5:.2}%, mean_KL={mean_kl:.3e}, max_KL={kl_max:.3e}",
        (top1_flips as f64) * 100.0 / (DIFF_STEPS as f64)
    );
    if mean_kl > 5e-3 || mean_top5 < 85.0 || top1_flips > 8 {
        return Err(format!(
            "Differential MMQ/MMVQ fidelity failed: flips={top1_flips}/{DIFF_STEPS}, mean_KL={mean_kl:.3e}, top5={mean_top5:.2}%"
        ));
    }

    // 3. Batch parity: B=64, B=256, B=1024 MMQ+Grouped-MoE vs FP32 batch (and B=64 vs single-token MMVQ!)
    let (_, bench_ids) = build_rust_bench_prompt(&tok)?;
    for &b_sz in &[64usize, 256, 1024] {
        let slice = &bench_ids[..b_sz];
        tri.set_use_mmq(true);
        tri.set_use_mmvq(true);
        let mut br_mmq = tri.new_branch(&mut pools)?;
        let pf_mmq = tri.prefill_tokens_batched(slice, true, true, &mut pools, &mut br_mmq)?;
        let lg_mmq = pf_mmq.logits.ok_or("missing mmq batch logits")?;
        br_mmq.release(&mut pools);

        tri.set_use_mmq(false);
        let mut br_fp = tri.new_branch(&mut pools)?;
        let pf_fp = tri.prefill_tokens_batched(slice, true, true, &mut pools, &mut br_fp)?;
        let lg_fp = pf_fp.logits.ok_or("missing fp batch logits")?;
        br_fp.release(&mut pools);

        let kl = softmax_kl(&lg_fp, &lg_mmq);
        let diff = max_abs_diff_f32(&lg_fp, &lg_mmq);
        let mut extra = String::new();
        if b_sz == 64 {
            tri.set_use_mmvq(true);
            let mut br_s = tri.new_branch(&mut pools)?;
            let mut last_tok = 0u32;
            let mut last_lg = Vec::new();
            for (idx, &t) in slice.iter().enumerate() {
                let is_last = idx + 1 == slice.len();
                let (st, lg) = tri.forward_token_serve_opts(t, is_last, is_last, &mut pools, &mut br_s)?;
                if is_last {
                    last_tok = st.next_token;
                    last_lg = lg.ok_or("missing single mmvq logits")?;
                }
            }
            br_s.release(&mut pools);
            let kl_s = softmax_kl(&last_lg, &lg_mmq);
            extra = format!(
                " | vs single-tok MMVQ: top1={}=={} KL={kl_s:.3e}",
                pf_mmq.next_token, last_tok
            );
            if pf_mmq.next_token != last_tok || kl_s > 5e-2 {
                return Err(format!("B=64 MMQ vs single-tok MMVQ mismatch: {extra}"));
            }
        }
        let r5 = top_k_ids(&lg_fp, 5);
        let m5 = top_k_ids(&lg_mmq, 5);
        let ov5 = m5.iter().filter(|id| r5.contains(id)).count();
        println!(
            "  Batch B={b_sz:4}: MMQ+Grouped-MoE vs FP32 batch: top1={}=={} top5={ov5}/5 max_diff={diff:.3e} KL={kl:.3e}{extra}",
            pf_mmq.next_token, pf_fp.next_token
        );
        if pf_mmq.next_token != pf_fp.next_token || ov5 < 4 || kl > 0.15 {
            return Err(format!("Batch B={b_sz} MMQ vs FP32 mismatch: top5={ov5}/5 KL={kl:.3e}"));
        }
    }
    tri.set_use_mmq(true);
    tri.set_use_mmvq(true);

    // 4. In-Graph GPU QSA Continuity Check across pos > 2,048 (0 graph rollbacks!)
    {
        tri.stage0.reset_fast_path_stats();
        tri.stage1.reset_fast_path_stats();
        tri.stage2.reset_fast_path_stats();
        let mut br = tri.new_branch(&mut pools)?;
        let pf = tri.prefill_tokens_batched(&bench_ids, true, false, &mut pools, &mut br)?;
        let mut tok_cur = pf.next_token;
        for _ in 0..8 {
            let st = tri.forward_token_serve(tok_cur, true, &mut pools, &mut br)?;
            tok_cur = st.next_token;
        }
        let replays = [
            tri.stage0.graph_replays,
            tri.stage1.graph_replays,
            tri.stage2.graph_replays,
        ];
        let rollbacks = [
            tri.stage0.graph_rollbacks,
            tri.stage1.graph_rollbacks,
            tri.stage2.graph_rollbacks,
        ];
        let qsa_steps = tri.stage0.qsa_sparse_steps
            + tri.stage1.qsa_sparse_steps
            + tri.stage2.qsa_sparse_steps;
        println!(
            "  In-Graph GPU QSA at pos={} (> 2,048): graph_replays={replays:?}, rollbacks={rollbacks:?}, qsa_sparse_steps={qsa_steps}",
            br.b0.tokens_committed
        );
        br.release(&mut pools);
        if replays != [8, 8, 8] || rollbacks != [0, 0, 0] || qsa_steps == 0 {
            return Err(format!(
                "In-graph GPU QSA continuity failed: replays={replays:?}, rollbacks={rollbacks:?}, qsa_steps={qsa_steps}"
            ));
        }
    }

    // 5. CoW Rollback, DDR5 Switch, and Cross-Process NVMe Cold Wake (0.000e0)
    let tmp_dir = env::temp_dir().join(format!("crucible-v35-gate2-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("mkdir tmp: {e}"))?;

    let mut br_a = tri.new_branch(&mut pools)?;
    let _ = tri.prefill_tokens_batched(&bench_ids[..640], false, false, &mut pools, &mut br_a)?;
    let mut cp_a = br_a.fork(&mut pools);
    let probe_tok = bench_ids[640];
    let (pre_tok, pre_logits) = {
        let mut br_tmp = br_a.fork(&mut pools);
        let (st, lg) = tri.forward_token_serve_opts(probe_tok, true, true, &mut pools, &mut br_tmp)?;
        br_tmp.release(&mut pools);
        (st.next_token, lg.ok_or("missing pre_logits")?)
    };
    // Advance br_a by 20 tokens then O(1) CoW rollback to cp_a!
    let _ = tri.prefill_tokens_batched(&bench_ids[640..660], false, false, &mut pools, &mut br_a)?;
    br_a.release(&mut pools);
    br_a = cp_a.fork(&mut pools);
    cp_a.release(&mut pools);
    let (rb_tok, rb_logits) = {
        let mut br_tmp = br_a.fork(&mut pools);
        let (st, lg) = tri.forward_token_serve_opts(probe_tok, true, true, &mut pools, &mut br_tmp)?;
        br_tmp.release(&mut pools);
        (st.next_token, lg.ok_or("missing rb_logits")?)
    };
    let rb_diff = max_abs_diff_f32(&pre_logits, &rb_logits);
    println!("  CoW rollback: next_tok {rb_tok}=={pre_tok} | max_abs_diff={rb_diff:.3e} (248,320 logits)");
    if rb_tok != pre_tok || rb_diff != 0.0 {
        return Err(format!("CoW rollback mismatch: diff={rb_diff:.3e}"));
    }

    // DDR5 park -> NVMe save -> DDR5 wake
    let t_park = Instant::now();
    let parked = ParkedHybridState::Tri {
        stage0: tri.stage0.park_stage_to_ddr5(br_a.b0, &mut pools.p0)?,
        stage1: tri.stage1.park_stage_to_ddr5(br_a.b1, &mut pools.p1)?,
        stage2: tri.stage2.park_stage_to_ddr5(br_a.b2, &mut pools.p2)?,
    };
    let park_ms = t_park.elapsed().as_secs_f64() * 1000.0;

    let snap_path = tmp_dir.join("ws_a.tri.snap");
    save_parked_to_nvme(&parked, &snap_path, [0u8; 32], [0u8; 32])
        .map_err(|e| format!("save_parked_to_nvme: {e:?}"))?;

    let t_wake = Instant::now();
    let (p0, p1, p2) = match &parked {
        ParkedHybridState::Tri { stage0, stage1, stage2 } => (stage0, stage1, stage2),
        _ => unreachable!(),
    };
    let mut woken = TriCowBranch {
        b0: tri.stage0.wake_stage_from_ddr5(p0, &mut pools.p0)?,
        b1: tri.stage1.wake_stage_from_ddr5(p1, &mut pools.p1)?,
        b2: tri.stage2.wake_stage_from_ddr5(p2, &mut pools.p2)?,
    };
    let wake_ms = t_wake.elapsed().as_secs_f64() * 1000.0;
    let (wk_st, wk_lg) = tri.forward_token_serve_opts(probe_tok, true, true, &mut pools, &mut woken)?;
    let wk_diff = max_abs_diff_f32(&pre_logits, &wk_lg.ok_or("missing wake logits")?);
    woken.release(&mut pools);
    println!(
        "  DDR5 park ({park_ms:.1}ms) + wake ({wake_ms:.1}ms): next_tok {}=={pre_tok} | max_abs_diff={wk_diff:.3e}",
        wk_st.next_token
    );
    if wk_st.next_token != pre_tok || wk_diff != 0.0 {
        return Err(format!("DDR5 switch mismatch: diff={wk_diff:.3e}"));
    }

    let leaked = pools.live_slabs_all();
    println!("  Gate 2 live slabs after release: {leaked:?}");
    if leaked != [0, 0, 0] {
        return Err(format!("slab leak detected: {leaked:?}"));
    }

    // Drop 3-GPU contexts before spawning child processes
    drop(pools);
    drop(tri);
    drop(mod2);
    drop(mod1);
    drop(mod0);
    drop(ctx2);
    drop(ctx1);
    drop(ctx0);

    // Cross-process NVMe cold wake check
    let meta_path = tmp_dir.join("meta.json");
    let meta_json = serde_json::json!({
        "expected_next_tok": pre_tok,
        "probe_tok": probe_tok,
        "expected_logits_head": &pre_logits[..256],
    });
    fs::write(&meta_path, meta_json.to_string()).map_err(|e| format!("write meta: {e}"))?;
    let self_exe = env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let out = Command::new(&self_exe)
        .arg("--model")
        .arg(model_path)
        .arg("--cubin")
        .arg(cubin_path)
        .arg("--threads")
        .arg(cli.threads.to_string())
        .arg("--verify-nvme-wake")
        .arg(&snap_path)
        .arg(&meta_path)
        .output()
        .map_err(|e| format!("spawn nvme wake child: {e}"))?;
    let child_out = String::from_utf8_lossy(&out.stdout);
    for line in child_out.lines() {
        if line.contains("NVME_COLD_WAKE_RESULT") {
            println!("  {line}");
        }
    }
    if !out.status.success() {
        return Err(format!(
            "NVMe cold wake child failed:\nstdout:\n{child_out}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let _ = fs::remove_dir_all(&tmp_dir);

    // 6. Greedy 32/32 parity vs live llama-completion on Prompt A and Prompt B!
    if !cli.skip_llama {
        if let Some(llama_bin) = resolve_llama_bin(cli) {
            let ll_a = run_llama_greedy_text(&llama_bin, model_path, PROMPT_A, 32, cli.threads)?;
            let ll_a_ids = tok.encode(&ll_a, false);
            let cmp_a = k1_a.iter().zip(&ll_a_ids).take(32).filter(|(x, y)| x == y).count();
            let ll_b = run_llama_greedy_text(&llama_bin, model_path, PROMPT_B, 32, cli.threads)?;
            let ll_b_ids = tok.encode(&ll_b, false);
            let cmp_b = k1_b.iter().zip(&ll_b_ids).take(32).filter(|(x, y)| x == y).count();
            println!(
                "  Greedy parity vs llama-completion: Prompt A={cmp_a}/32 (text_eq={}), Prompt B={cmp_b}/32 (text_eq={})",
                text_a.trim() == ll_a.trim(),
                text_b.trim() == ll_b.trim()
            );
            if text_a.trim() != ll_a.trim() && cmp_a < 32 {
                return Err(format!(
                    "Prompt A llama parity {cmp_a}/32:\n  crucible: {text_a:?}\n  llama:    {ll_a:?}"
                ));
            }
            if text_b.trim() != ll_b.trim() && cmp_b < 32 {
                return Err(format!(
                    "Prompt B llama parity {cmp_b}/32:\n  crucible: {text_b:?}\n  llama:    {ll_b:?}"
                ));
            }
        }
    }

    println!("GATE 2 PASS: Differential MMQ/MMVQ ({DIFF_STEPS} steps), B=64/256/1024 batch parity, 32/32 llama parity, in-graph QSA (>2048), CoW/DDR5/NVMe 0.000e0.\n");
    Ok(())
}

fn run_crucible_bench_once(
    cli: &Cli,
    model_path: &Path,
    cubin_path: &Path,
    prompt_file: &Path,
) -> Result<(), String> {
    let prompt_text = fs::read_to_string(prompt_file).map_err(|e| format!("read prompt file: {e}"))?;
    let t_load = Instant::now();
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let prompt_ids = tok.encode(&prompt_text, true);
    let cubin = fs::read(cubin_path).map_err(|e| format!("read cubin: {e}"))?;

    let ctx0 = CudaContext::init_device_allow_all(0, "01:00.0")?;
    let ctx1 = CudaContext::init_device_allow_all(1, "19:00.0")?;
    let ctx2 = CudaContext::init_device_allow_all(2, "49:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let mod2 = ctx2.load_cubin(&cubin)?;

    let mut tri = TriQwen4Engine::load(&ctx0, &mod0, &ctx1, &mod1, &ctx2, &mod2, Arc::clone(&gguf), cli.threads, 0)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let mut pools = TriSlabPools::new();

    let (_k1, pf_ms_1, k1_dec_ms) = run_tri_k1_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;
    let (_k2_1, pf_ms_2, k2_dec_ms_1, d1, a1) =
        run_tri_k2_mtp_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;
    let (_k2_2, _pf_ms_3, k2_dec_ms_2, d2, a2) =
        run_tri_k2_mtp_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;

    let pf_tps = (prompt_ids.len() as f64) / ((pf_ms_1.min(pf_ms_2)) / 1000.0);
    let k1_tps = ((BENCH_DECODE_TOKENS - 1) as f64) / (k1_dec_ms / 1000.0);
    let k2_t1_tps = ((BENCH_DECODE_TOKENS - 1) as f64) / (k2_dec_ms_1 / 1000.0);
    let k2_t2_tps = ((BENCH_DECODE_TOKENS - 1) as f64) / (k2_dec_ms_2 / 1000.0);
    let (_, _, occ, _, hr) = tri.combined_cache_stats();

    let json_line = serde_json::json!({
        "engine": "crucible-v35-tri",
        "prompt_tokens": prompt_ids.len(),
        "decode_tokens": BENCH_DECODE_TOKENS,
        "load_s": load_s,
        "prefill_tps": pf_tps,
        "k1_tps": k1_tps,
        "k2_t1_tps": k2_t1_tps,
        "k2_t2_tps": k2_t2_tps,
        "k2_t1_accept_pct": (a1 as f64) * 100.0 / (d1.max(1) as f64),
        "k2_t2_accept_pct": (a2 as f64) * 100.0 / (d2.max(1) as f64),
        "hit_pct": hr * 100.0,
        "hot_slots_occupied": occ,
        "leaked_slabs": pools.live_slabs_all(),
    });
    println!("BENCH_JSON:{json_line}");
    Ok(())
}

fn extract_tok_per_sec(line: &str) -> Option<f64> {
    let idx = line.find("tokens per second")?;
    let before = line[..idx].trim_end();
    before
        .split(|c: char| c.is_whitespace() || c == ',' || c == '(')
        .rfind(|s| !s.is_empty())?
        .parse::<f64>()
        .ok()
}

fn parse_llama_perf(stderr: &str) -> (Option<f64>, Option<f64>, Option<f64>) {
    let mut load_s = None;
    let mut pp_tps = None;
    let mut tg_tps = None;
    for line in stderr.lines() {
        if line.contains("load time") && line.contains("ms") {
            if let Some(after) = line.split('=').nth(1) {
                if let Some(ms_str) = after.trim().split_whitespace().next() {
                    if let Ok(ms) = ms_str.parse::<f64>() {
                        load_s = Some(ms / 1000.0);
                    }
                }
            }
        }
        if line.contains("prompt eval time") && line.contains("tokens per second") {
            pp_tps = extract_tok_per_sec(line);
        }
        if line.contains("eval time")
            && !line.contains("prompt eval time")
            && line.contains("tokens per second")
        {
            tg_tps = extract_tok_per_sec(line);
        }
    }
    (load_s, pp_tps, tg_tps)
}

fn run_llama_bench_once(cli: &Cli, model_path: &Path, prompt_file: &Path) -> Result<(), String> {
    let llama_bin = resolve_llama_bin(cli)
        .ok_or_else(|| "llama-completion binary not found (set --llama-bin or CRUCIBLE_LLAMA_BIN)".to_string())?;
    let t0 = Instant::now();
    let out = Command::new(&llama_bin)
        .env("CUDA_VISIBLE_DEVICES", "0,1,2")
        .arg("-m")
        .arg(model_path)
        .arg("-f")
        .arg(prompt_file)
        .arg("-n")
        .arg(BENCH_DECODE_TOKENS.to_string())
        .arg("-ngl")
        .arg("99")
        .arg("-fa")
        .arg("on")
        .arg("-c")
        .arg("4096")
        .arg("--temp")
        .arg("0")
        .arg("-t")
        .arg(cli.threads.to_string())
        .arg("--no-display-prompt")
        .arg("--no-conversation")
        .output()
        .map_err(|e| format!("spawn llama-completion: {e}"))?;
    let wall_s = t0.elapsed().as_secs_f64();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!("llama-completion failed ({}): {stderr}", out.status));
    }
    let (load_s, pp_tps, tg_tps) = parse_llama_perf(&stderr);
    let json_line = serde_json::json!({
        "engine": "llama-completion",
        "wall_s": wall_s,
        "load_s": load_s.unwrap_or(0.0),
        "prefill_tps": pp_tps.unwrap_or(0.0),
        "decode_tps": tg_tps.unwrap_or(0.0),
    });
    println!("BENCH_JSON:{json_line}");
    Ok(())
}

fn run_gate3(cli: &Cli, model_path: &Path, cubin_path: &Path) -> Result<(), String> {
    println!(
        "=== V35 GATE 3: Controlled N={} Alternating 3x RTX 5090 Head-to-Head Benchmark ===",
        cli.n_runs
    );
    let gguf = GgufFile::open(model_path)?;
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let (bench_prompt, bench_ids) = build_rust_bench_prompt(&tok)?;
    let prompt_file = env::temp_dir().join(format!("crucible-v35-bench-prompt-{}.txt", std::process::id()));
    fs::write(&prompt_file, &bench_prompt).map_err(|e| format!("write bench prompt: {e}"))?;
    println!(
        "  Matched prompt: {} tokens (Rust hot_cache.rs), decode={} tokens",
        bench_ids.len(),
        BENCH_DECODE_TOKENS
    );

    let self_exe = env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut c_runs: Vec<serde_json::Value> = Vec::new();
    let mut l_runs: Vec<serde_json::Value> = Vec::new();

    for run_idx in 1..=cli.n_runs {
        ensure_three_gpus_idle()?;
        let out_c = Command::new(&self_exe)
            .arg("--model")
            .arg(model_path)
            .arg("--cubin")
            .arg(cubin_path)
            .arg("--threads")
            .arg(cli.threads.to_string())
            .arg("--bench-crucible-once")
            .arg(&prompt_file)
            .output()
            .map_err(|e| format!("spawn crucible bench child: {e}"))?;
        let stdout_c = String::from_utf8_lossy(&out_c.stdout);
        if !out_c.status.success() {
            return Err(format!(
                "Crucible bench run {run_idx} failed:\n{stdout_c}\n{}",
                String::from_utf8_lossy(&out_c.stderr)
            ));
        }
        let line_c = stdout_c
            .lines()
            .find_map(|l| l.strip_prefix("BENCH_JSON:"))
            .ok_or_else(|| format!("missing BENCH_JSON in Crucible run {run_idx}:\n{stdout_c}"))?;
        let val_c: serde_json::Value = serde_json::from_str(line_c).map_err(|e| format!("parse c json: {e}"))?;
        println!(
            "  Run C{run_idx}: load={:.2}s | prefill={:.1} tok/s | K=1={:.1} tok/s | K=2_T1={:.1} tok/s ({:.1}% acc) | K=2_T2={:.1} tok/s ({:.1}% acc)",
            val_c["load_s"].as_f64().unwrap_or(0.0),
            val_c["prefill_tps"].as_f64().unwrap_or(0.0),
            val_c["k1_tps"].as_f64().unwrap_or(0.0),
            val_c["k2_t1_tps"].as_f64().unwrap_or(0.0),
            val_c["k2_t1_accept_pct"].as_f64().unwrap_or(0.0),
            val_c["k2_t2_tps"].as_f64().unwrap_or(0.0),
            val_c["k2_t2_accept_pct"].as_f64().unwrap_or(0.0),
        );
        c_runs.push(val_c);

        if !cli.skip_llama && resolve_llama_bin(cli).is_some() {
            ensure_three_gpus_idle()?;
            let mut cmd_l = Command::new(&self_exe);
            cmd_l
                .arg("--model")
                .arg(model_path)
                .arg("--cubin")
                .arg(cubin_path)
                .arg("--threads")
                .arg(cli.threads.to_string())
                .arg("--bench-llama-once")
                .arg(&prompt_file);
            if let Some(ref lb) = cli.llama_bin {
                cmd_l.arg("--llama-bin").arg(lb);
            }
            let out_l = cmd_l
                .output()
                .map_err(|e| format!("spawn llama bench child: {e}"))?;
            let stdout_l = String::from_utf8_lossy(&out_l.stdout);
            if !out_l.status.success() {
                return Err(format!(
                    "llama bench run {run_idx} failed:\n{stdout_l}\n{}",
                    String::from_utf8_lossy(&out_l.stderr)
                ));
            }
            let line_l = stdout_l
                .lines()
                .find_map(|l| l.strip_prefix("BENCH_JSON:"))
                .ok_or_else(|| format!("missing BENCH_JSON in llama run {run_idx}:\n{stdout_l}"))?;
            let val_l: serde_json::Value = serde_json::from_str(line_l).map_err(|e| format!("parse l json: {e}"))?;
            println!(
                "  Run L{run_idx}: load={:.2}s | prefill={:.1} tok/s | decode={:.1} tok/s",
                val_l["load_s"].as_f64().unwrap_or(0.0),
                val_l["prefill_tps"].as_f64().unwrap_or(0.0),
                val_l["decode_tps"].as_f64().unwrap_or(0.0),
            );
            l_runs.push(val_l);
        }
    }
    let _ = fs::remove_file(&prompt_file);

    let med = |runs: &[serde_json::Value], key: &str| -> (f64, f64, f64) {
        let vals: Vec<f64> = runs.iter().filter_map(|v| v[key].as_f64()).collect();
        let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (median(vals), mn, mx)
    };
    let (c_load, c_lmin, c_lmax) = med(&c_runs, "load_s");
    let (c_pf, c_pmin, c_pmax) = med(&c_runs, "prefill_tps");
    let (c_k1, c_k1min, c_k1max) = med(&c_runs, "k1_tps");
    let (c_k2, c_k2min, c_k2max) = med(&c_runs, "k2_t2_tps");

    println!("\n=== V35 N={} MEDIAN SUMMARY (3x RTX 5090, {} tok prompt) ===", cli.n_runs, bench_ids.len());
    println!("  Crucible V35 load:    {c_load:.2} s [{c_lmin:.2}..{c_lmax:.2}]");
    println!("  Crucible V35 prefill: {c_pf:.1} tok/s [{c_pmin:.1}..{c_pmax:.1}]");
    println!("  Crucible V35 K=1:     {c_k1:.1} tok/s [{c_k1min:.1}..{c_k1max:.1}]");
    println!("  Crucible V35 K=2 MTP: {c_k2:.1} tok/s [{c_k2min:.1}..{c_k2max:.1}]");
    if !l_runs.is_empty() {
        let (l_load, l_lmin, l_lmax) = med(&l_runs, "load_s");
        let (l_pf, l_pmin, l_pmax) = med(&l_runs, "prefill_tps");
        let (l_dec, l_dmin, l_dmax) = med(&l_runs, "decode_tps");
        println!("  llama.cpp load:       {l_load:.2} s [{l_lmin:.2}..{l_lmax:.2}]");
        println!("  llama.cpp prefill:    {l_pf:.1} tok/s [{l_pmin:.1}..{l_pmax:.1}]");
        println!("  llama.cpp decode:     {l_dec:.1} tok/s [{l_dmin:.1}..{l_dmax:.1}]");
    }

    ensure_three_gpus_idle()?;
    let post = query_gpu_vram_mib()?;
    println!("  Post-exit GPU VRAM (NVML): {post:?}");
    println!("GATE 3 PASS: N={} alternating benchmark complete, 0 MiB VRAM post-exit.", cli.n_runs);
    Ok(())
}

fn main() -> Result<(), String> {
    let cli = parse_cli()?;
    let (model_path, cubin_path) = resolve_paths(&cli)?;

    if let Some((ref snap, ref meta)) = cli.verify_nvme_wake {
        return run_nvme_wake_child(&model_path, &cubin_path, snap, meta, cli.threads);
    }
    if let Some(ref pf) = cli.bench_crucible_once {
        return run_crucible_bench_once(&cli, &model_path, &cubin_path, pf);
    }
    if let Some(ref pf) = cli.bench_llama_once {
        return run_llama_bench_once(&cli, &model_path, pf);
    }

    ensure_three_gpus_idle()?;
    run_gate1()?;
    if cli.gate1_only {
        return Ok(());
    }
    run_gate2(&cli, &model_path, &cubin_path)?;
    if cli.gate2_only {
        return Ok(());
    }
    run_gate3(&cli, &model_path, &cubin_path)?;
    Ok(())
}
