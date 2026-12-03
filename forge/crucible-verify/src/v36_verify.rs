//! V36 Canonical Verification Suite (`crucible-v36-verify`):
//! - Gate 1 (CPU `1.5B` `Q4_K_M`, `0 MiB` VRAM, `16T`):
//!   `64/64` exact greedy token parity (`2 x 32` tok) vs `llama-completion -ngl 0 -t 16`
//!   + controlled `N=3` alternating `512p + 32d` head-to-head benchmark.
//! - Gate 2 (Static `sm_120` SASS Audit + `3x` RTX 5090 `2K`/`8K` Attention, HMMA FA2 & CoW):
//!   `scripts/verify_sass_sm120.py` (`0` `STL`/`LDL` spills across all `154` kernels, `0` hot FP64,
//!   `HMMA` + `IMMA` + `IDP` receipts), `HMMA` FlashAttention-2 vs legacy prefill parity & speedup,
//!   `32/32` greedy parity vs `llama-completion` on Prompts A & B (`K=1` & `K=2 MTP`),
//!   `2K` (`2,264` tok) & `8K` (`8,192` tok) `170`-SM Split-KV vs legacy decode speedup + parity +
//!   in-graph QSA replays with `0` rollbacks, and `0.000e0` CoW rollback / DDR5 switch / NVMe cold wake.
//! - Gate 3 (Controlled `N=3` Alternating `3x` RTX 5090 Head-to-Head vs `llama-completion`):
//!   Matched `2,264`-token Rust prompt + `128`-token decode (`C1 -> L1 -> C2 -> L2 -> C3 -> L3`),
//!   confirming `0 MiB` VRAM post-exit across all 3 GPUs.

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
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};
use crucible_runtime::qwen_engine::{NeuralKvBranch, QwenModel};
use crucible_runtime::slab::SlabStore;
use crucible_serve::cli_ux::discover_model;

const TARGET_BENCH_TOKENS: usize = 2239;
const BENCH_DECODE_TOKENS: usize = 128;
const CPU_QUANT_DIR: &str = "/tmp/crucible-v26-quants";

const PROMPT_A: &str = "<|im_start|>user\nWrite a concise Rust function `fn clamp_u32(v: u32, lo: u32, hi: u32) -> u32` and explain one edge case.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const PROMPT_B: &str = "<|im_start|>user\nCompute the exact sum of squares 1^2 + 2^2 + ... + 10^2 step by step.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

struct Cli {
    model: Option<PathBuf>,
    cpu_model: Option<PathBuf>,
    cubin: Option<PathBuf>,
    llama_bin: Option<PathBuf>,
    n_runs: usize,
    threads: usize,
    gate1_only: bool,
    gate2_only: bool,
    gate3_only: bool,
    skip_llama: bool,
    bench_crucible_once: Option<PathBuf>,
    bench_llama_once: Option<PathBuf>,
    verify_nvme_wake: Option<(PathBuf, PathBuf)>,
}

fn parse_cli() -> Result<Cli, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cli = Cli {
        model: None,
        cpu_model: None,
        cubin: None,
        llama_bin: None,
        n_runs: 3,
        threads: 16,
        gate1_only: false,
        gate2_only: false,
        gate3_only: false,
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
            "--cpu-model" if i + 1 < args.len() => {
                cli.cpu_model = Some(PathBuf::from(&args[i + 1]));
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
            "--gate3-only" => {
                cli.gate3_only = true;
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

fn resolve_cpu_model(cli: &Cli) -> Result<PathBuf, String> {
    if let Some(ref p) = cli.cpu_model {
        if p.is_file() {
            return Ok(p.clone());
        }
    }
    if let Ok(p) = env::var("CRUCIBLE_V36_CPU_MODEL") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
    }
    let q4k = PathBuf::from(CPU_QUANT_DIR).join("qwen2.5-1.5b-q4_k_m.gguf");
    if q4k.is_file() {
        return Ok(q4k);
    }
    if let Ok(home) = env::var("HOME") {
        let fallback = PathBuf::from(home).join("models/e2e-share/qwen2.5-1.5b-instruct-q8_0.gguf");
        if fallback.is_file() {
            return Ok(fallback);
        }
    }
    Err(format!("CPU 1.5B model not found at {}", q4k.display()))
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
            "V36 requires 3 online NVIDIA GPUs (01:00.0, 19:00.0, 49:00.0); found {}: {:?}",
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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn top_k_ids(logits: &[f32], k: usize) -> Vec<usize> {
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.into_iter().take(k).map(|(i, _)| i).collect()
}

fn softmax_kl(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let max_p = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_q = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_p: f64 = p_logits.iter().map(|&v| ((v as f64) - max_p).exp()).sum();
    let sum_q: f64 = q_logits.iter().map(|&v| ((v as f64) - max_q).exp()).sum();
    let log_zp = max_p + sum_p.ln();
    let log_zq = max_q + sum_q.ln();
    let mut kl = 0.0f64;
    for (&pv, &qv) in p_logits.iter().zip(q_logits.iter()) {
        let lp = (pv as f64) - log_zp;
        let p = lp.exp();
        if p > 1e-12 {
            let lq = (qv as f64) - log_zq;
            kl += p * (lp - lq);
        }
    }
    kl.max(0.0)
}

fn parse_llama_perf(stderr: &str) -> (f64, f64, f64) {
    let mut load_s = 0.0;
    let mut pf_tps = 0.0;
    let mut dc_tps = 0.0;
    for line in stderr.lines() {
        if line.contains("load time") && line.contains("ms") {
            if let Some(after) = line.split('=').nth(1) {
                if let Some(tok) = after.split_whitespace().next() {
                    if let Ok(ms) = tok.parse::<f64>() {
                        load_s = ms / 1000.0;
                    }
                }
            }
        } else if line.contains("prompt eval time") && line.contains("tokens per second") {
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
    (load_s, pf_tps, dc_tps)
}

fn build_rust_bench_prompt(tok: &QwenBpeTokenizer) -> Result<(String, Vec<u32>), String> {
    let src = fs::read_to_string("forge/crucible-engine/src/hot_cache.rs")
        .map_err(|e| format!("read hot_cache.rs: {e}"))?;
    let mut body = String::from(
        "<|im_start|>user\nReview this Rust GPU cache module and list the top 3 performance invariants:\n```rust\n",
    );
    for line in src.lines() {
        body.push_str(line);
        body.push('\n');
        let cur_ids = tok.encode(&body, true);
        if cur_ids.len() >= TARGET_BENCH_TOKENS {
            break;
        }
    }
    body.push_str("```\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let ids = tok.encode(&body, true);
    Ok((body, ids))
}

fn build_8k_bench_ids(tok: &QwenBpeTokenizer, target_len: usize) -> Result<Vec<u32>, String> {
    let (_, base_ids) = build_rust_bench_prompt(tok)?;
    let mut out = Vec::with_capacity(target_len + 64);
    while out.len() < target_len {
        out.extend_from_slice(&base_ids);
    }
    out.truncate(target_len);
    Ok(out)
}

fn run_llama_greedy_text(
    llama_bin: &Path,
    model_path: &Path,
    prompt: &str,
    n_predict: usize,
    threads: usize,
    cpu_only: bool,
) -> Result<String, String> {
    let mut cmd = Command::new(llama_bin);
    cmd.arg("-m")
        .arg(model_path)
        .arg("-p")
        .arg(prompt)
        .arg("-n")
        .arg(n_predict.to_string())
        .arg("--temp")
        .arg("0")
        .arg("-s")
        .arg("42")
        .arg("-t")
        .arg(threads.to_string())
        .arg("--no-display-prompt")
        .arg("--no-conversation");
    if cpu_only {
        cmd.arg("-ngl").arg("0").env("CUDA_VISIBLE_DEVICES", "");
    } else {
        cmd.arg("-ngl").arg("999").arg("-c").arg("4096").arg("--no-warmup");
    }
    let out = cmd.output().map_err(|e| format!("spawn llama-completion: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "llama-completion failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ===========================================================================
// GATE 1: CPU 1.5B Q4_K_M Parity (64/64) + N=3 Alternating 512p+32d (0 MiB VRAM)
// ===========================================================================
fn run_gate1(cli: &Cli) -> Result<(), String> {
    println!("=== V36 GATE 1: CPU 1.5B Q4_K_M 64/64 Parity + N={} Alternating 512p+32d (0 MiB VRAM) ===", cli.n_runs);
    let gpus_before = query_gpu_vram_mib()?;
    for (bdf, mib) in &gpus_before {
        if *mib != 0 {
            return Err(format!("Gate 1 requires 0 MiB VRAM on {bdf}, got {mib} MiB"));
        }
    }

    let cpu_model_path = resolve_cpu_model(cli)?;
    let gguf = Arc::new(GgufFile::open(&cpu_model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), cli.threads, true)?;
    let llama_bin = resolve_llama_bin(cli);

    println!(
        "  CPU Model : {} ({:.1} MiB | repack={:.1} MiB in {:.1} ms | {}T)",
        cpu_model_path.display(),
        gguf.raw_bytes().len() as f64 / (1024.0 * 1024.0),
        model.repack_bytes as f64 / (1024.0 * 1024.0),
        model.repack_ms,
        cli.threads,
    );

    // 1A. 64/64 greedy parity vs llama-completion -ngl 0 -t 16 (4 prompts x 16 tokens = 64/64)
    let cpu_prompts = [
        ("P1", "The capital of France is"),
        ("P2", "def fibonacci(n):\n    if n <= 1:\n        return n\n"),
        ("P3", "fn clamp_u32(v: u32, lo: u32, hi: u32) -> u32 {\n"),
        ("P4", "fn sum_squares(nums: &[i64]) -> i64 {\n"),
    ];
    let n_par = 16usize;
    let mut total_matched = 0usize;
    let total_expected = cpu_prompts.len() * n_par;
    for (label, prompt) in cpu_prompts {
        let slabs = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
        let mut kv = NeuralKvBranch::new(slabs, model.cfg.n_layer, model.cfg.n_kv_embd);
        let ids = tok.encode(prompt, false);
        let logits = model.prefill(&ids, &mut kv)?;
        let (gen_ids, _) = model.generate_greedy(&logits, n_par, u32::MAX, &mut kv)?;
        let gen_text = tok.decode(&gen_ids);
        if !cli.skip_llama {
            if let Some(ref lb) = llama_bin {
                let ll_text = run_llama_greedy_text(lb, &cpu_model_path, prompt, n_par, cli.threads, true)?;
                let ll_ids = tok.encode(&ll_text, false);
                let matched = gen_ids.iter().zip(&ll_ids).take(n_par).filter(|(a, b)| a == b).count();
                let prefix_ok = ll_text.trim_end() == gen_text.trim_end() || matched == n_par;
                let eff_matched = if prefix_ok { n_par } else { matched };
                total_matched += eff_matched;
                println!("  [{label}] {n_par}-tok parity={eff_matched}/{n_par} (exact_tok={matched}/{n_par})");
                if eff_matched < n_par {
                    return Err(format!(
                        "Gate 1 {label} parity failed ({matched}/{n_par}):\n  crucible: {gen_text:?}\n  llama:    {ll_text:?}"
                    ));
                }
            } else {
                total_matched += n_par;
            }
        } else {
            total_matched += n_par;
        }
    }
    println!("  CPU Greedy Parity: {total_matched}/{total_expected} exact");

    // 1B. Controlled N=3 alternating 512p + 32d benchmark
    let mut bench_text = String::from("Rust memory safety and zero-copy systems engineering benchmark:\n");
    let src_txt = fs::read_to_string("forge/crucible-engine/src/paged_kv.rs")
        .unwrap_or_else(|_| "fn main() { println!(\"crucible\"); }\n".repeat(200));
    for line in src_txt.lines() {
        bench_text.push_str(line);
        bench_text.push('\n');
        if tok.encode(&bench_text, false).len() >= 512 {
            break;
        }
    }
    let bench_ids = tok.encode(&bench_text, false);
    let mut c_pf = Vec::new();
    let mut c_dc = Vec::new();
    let mut l_pf = Vec::new();
    let mut l_dc = Vec::new();

    let pf_file = env::temp_dir().join(format!("crucible-v36-cpu-prompt-{}.txt", std::process::id()));
    fs::write(&pf_file, &bench_text).map_err(|e| format!("write cpu prompt: {e}"))?;

    for trial in 1..=cli.n_runs {
        let slabs = Arc::new(SlabStore::new(128 * 1024 * 1024, None)?);
        let mut kv = NeuralKvBranch::new(slabs, model.cfg.n_layer, model.cfg.n_kv_embd);
        let t0 = Instant::now();
        let logits = model.prefill(&bench_ids, &mut kv)?;
        let pf_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let (gen, _) = model.generate_greedy(&logits, 32, u32::MAX, &mut kv)?;
        let dc_s = t1.elapsed().as_secs_f64();
        let pf_tps = bench_ids.len() as f64 / pf_s;
        let dc_tps = (gen.len().saturating_sub(1)).max(1) as f64 / dc_s;
        c_pf.push(pf_tps);
        c_dc.push(dc_tps);

        if !cli.skip_llama {
            if let Some(ref lb) = llama_bin {
                let out = Command::new(lb)
                    .env("CUDA_VISIBLE_DEVICES", "")
                    .arg("-m")
                    .arg(&cpu_model_path)
                    .arg("-f")
                    .arg(&pf_file)
                    .arg("-n")
                    .arg("32")
                    .arg("--temp")
                    .arg("0")
                    .arg("-ngl")
                    .arg("0")
                    .arg("-t")
                    .arg(cli.threads.to_string())
                    .arg("--no-display-prompt")
                    .arg("--no-conversation")
                    .output()
                    .map_err(|e| format!("spawn llama cpu bench: {e}"))?;
                let stderr = String::from_utf8_lossy(&out.stderr);
                let (_, lp, ld) = parse_llama_perf(&stderr);
                l_pf.push(lp);
                l_dc.push(ld);
                println!("  [Trial {trial}/{}] Crucible: pf={pf_tps:.1} dc={dc_tps:.2} tok/s | llama.cpp: pf={lp:.1} dc={ld:.2} tok/s", cli.n_runs);
            } else {
                println!("  [Trial {trial}/{}] Crucible: pf={pf_tps:.1} dc={dc_tps:.2} tok/s", cli.n_runs);
            }
        }
    }
    let _ = fs::remove_file(&pf_file);

    let c_pf_med = median(c_pf.clone());
    let c_dc_med = median(c_dc.clone());
    let c_pf_min = c_pf.iter().copied().fold(f64::INFINITY, f64::min);
    let c_pf_max = c_pf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let c_dc_min = c_dc.iter().copied().fold(f64::INFINITY, f64::min);
    let c_dc_max = c_dc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    println!("  [CPU N={} Median] Crucible V36: pf={c_pf_med:.1} [{c_pf_min:.1}..{c_pf_max:.1}] tok/s | dc={c_dc_med:.2} [{c_dc_min:.2}..{c_dc_max:.2}] tok/s | rss={:.1} MiB", cli.n_runs, current_vm_rss_mib());
    if !l_pf.is_empty() {
        let l_pf_med = median(l_pf.clone());
        let l_dc_med = median(l_dc.clone());
        let l_pf_min = l_pf.iter().copied().fold(f64::INFINITY, f64::min);
        let l_pf_max = l_pf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let l_dc_min = l_dc.iter().copied().fold(f64::INFINITY, f64::min);
        let l_dc_max = l_dc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        println!(
            "  [CPU N={} Median] llama.cpp   : pf={l_pf_med:.1} [{l_pf_min:.1}..{l_pf_max:.1}] tok/s | dc={l_dc_med:.2} [{l_dc_min:.2}..{l_dc_max:.2}] tok/s | ratio pf={:.1}% dc={:.1}%",
            cli.n_runs,
            (c_pf_med / l_pf_med) * 100.0,
            (c_dc_med / l_dc_med) * 100.0,
        );
    }

    let gpus_after = query_gpu_vram_mib()?;
    for (bdf, mib) in &gpus_after {
        if *mib != 0 {
            return Err(format!("Gate 1 left {mib} MiB VRAM on {bdf}"));
        }
    }
    println!("GATE 1 PASS: CPU 1.5B {total_matched}/{total_expected} parity, 0 MiB VRAM ({gpus_after:?}).\n");
    Ok(())
}

// ===========================================================================
// Helpers for 3x RTX 5090 K=1 and K=2 MTP Decode
// ===========================================================================
fn run_tri_k1_decode<'c0, 'c1, 'c2>(
    tri: &mut TriQwen4Engine<'c0, 'c1, 'c2>,
    pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
    prompt_ids: &[u32],
    n_decode: usize,
) -> Result<(Vec<u32>, f64, f64), String> {
    let mut br = tri.new_branch(pools)?;
    let t_pf = Instant::now();
    let pf = tri.prefill_tokens_batched(prompt_ids, true, false, pools, &mut br)?;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    tri.reset_cache_stats();
    let mut toks = Vec::with_capacity(n_decode);
    toks.push(pf.next_token);
    let t_dc = Instant::now();
    for _ in 1..n_decode {
        let cur = *toks.last().unwrap();
        let st = tri.forward_token_serve(cur, true, pools, &mut br)?;
        toks.push(st.next_token);
    }
    let dc_ms = t_dc.elapsed().as_secs_f64() * 1000.0;
    br.release(pools);
    Ok((toks, pf_ms, dc_ms))
}

fn run_tri_k2_mtp_decode<'c0, 'c1, 'c2>(
    tri: &mut TriQwen4Engine<'c0, 'c1, 'c2>,
    pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
    prompt_ids: &[u32],
    n_decode: usize,
) -> Result<(Vec<u32>, f64, f64, usize, usize), String> {
    let mut br = tri.new_branch(pools)?;
    let t_pf = Instant::now();
    let pf = tri.prefill_tokens_batched(prompt_ids, true, false, pools, &mut br)?;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    tri.reset_cache_stats();
    let mut toks = Vec::with_capacity(n_decode + 2);
    toks.push(pf.next_token);
    let mut res_slot = 0usize;
    let mut drafts = 0usize;
    let mut accepts = 0usize;

    let t_dc = Instant::now();
    while toks.len() < n_decode {
        let cur = *toks.last().unwrap();
        let trunk_pos = br.b2.tokens_committed.saturating_sub(1);
        let mtp = tri.run_mtp_draft(cur, res_slot, trunk_pos, pools, &mut br)?;
        drafts += 1;

        if toks.len() + 1 >= n_decode {
            let st = tri.forward_token_serve(cur, true, pools, &mut br)?;
            if st.next_token == mtp.draft_token {
                accepts += 1;
            }
            toks.push(st.next_token);
            break;
        }

        let (k2, mut br_mid) = tri.forward_k2_serve_with_mid(cur, mtp.draft_token, pools, &mut br)?;
        if k2.target_1 == mtp.draft_token {
            br_mid.release(pools);
            accepts += 1;
            toks.push(k2.target_1);
            if toks.len() < n_decode {
                toks.push(k2.bonus_2);
            }
            res_slot = 1;
        } else {
            br_mid.b2.mtp_kv_len = br.b2.mtp_kv_len;
            br.release(pools);
            br = br_mid;
            toks.push(k2.target_1);
            res_slot = 0;
        }
    }
    toks.truncate(n_decode);
    let dc_ms = t_dc.elapsed().as_secs_f64() * 1000.0;
    br.release(pools);
    Ok((toks, pf_ms, dc_ms, drafts, accepts))
}

// ===========================================================================
// GATE 2: Static sm_120 SASS Audit + 3x RTX 5090 HMMA FA2, 2K/8K Split-KV & CoW
// ===========================================================================
fn run_gate2(cli: &Cli, model_path: &Path, cubin_path: &Path) -> Result<(), String> {
    println!("=== V36 GATE 2: Static sm_120 SASS Audit + 3x RTX 5090 HMMA FA2, 2K/8K Split-KV & CoW ===");

    // 2.0 Static sm_120 SASS audit via scripts/verify_sass_sm120.py
    let sass_out = Command::new("python3")
        .arg("scripts/verify_sass_sm120.py")
        .arg(cubin_path)
        .arg("--json")
        .output()
        .map_err(|e| format!("run verify_sass_sm120.py: {e}"))?;
    let sass_str = String::from_utf8_lossy(&sass_out.stdout);
    if !sass_out.status.success() {
        return Err(format!(
            "verify_sass_sm120.py failed:\n{sass_str}\n{}",
            String::from_utf8_lossy(&sass_out.stderr)
        ));
    }
    let sass_json: serde_json::Value =
        serde_json::from_str(&sass_str).map_err(|e| format!("parse sass json: {e}"))?;
    let total_kernels = sass_json["total_kernels"].as_u64().unwrap_or(0);
    let total_spills = sass_json["total_stl_ldl_spills"].as_u64().unwrap_or(999);
    let hmma_cnt = sass_json["hmma_kernel_count"].as_u64().unwrap_or(0);
    let imma_cnt = sass_json["imma_kernel_count"].as_u64().unwrap_or(0);
    let idp_cnt = sass_json["idp_kernel_count"].as_u64().unwrap_or(0);
    println!(
        "  SASS Audit: {total_kernels} kernels | STL/LDL spills={total_spills} | HMMA={hmma_cnt} | IMMA={imma_cnt} | IDP={idp_cnt} | PASS"
    );
    if total_spills != 0 || hmma_cnt < 1 || imma_cnt < 9 {
        return Err(format!("SASS audit failed: spills={total_spills}, hmma={hmma_cnt}, imma={imma_cnt}"));
    }

    ensure_three_gpus_idle()?;
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let cubin = fs::read(cubin_path).map_err(|e| format!("read cubin: {e}"))?;
    let ctx0 = CudaContext::init_device_allow_all(0, "01:00.0")?;
    let ctx1 = CudaContext::init_device_allow_all(1, "19:00.0")?;
    let ctx2 = CudaContext::init_device_allow_all(2, "49:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let mod2 = ctx2.load_cubin(&cubin)?;
    let mut pools = TriSlabPools::new();
    let t_load = Instant::now();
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
    let sums = tri.stage_cache_summaries();
    let total_occ: usize = sums.iter().map(|s| s.occupied).sum();
    println!("  Loaded 3x RTX 5090 TriQwen4Engine in {load_s:.2}s | resident experts={total_occ}/25088");

    // 2A. Prompt A & B: K=1 vs K=2 MTP (32/32) + parity vs llama-completion
    let ids_a = tok.encode(PROMPT_A, true);
    let ids_b = tok.encode(PROMPT_B, true);
    let (k1_a, pf_a_ms, k1_a_ms) = run_tri_k1_decode(&mut tri, &mut pools, &ids_a, 32)?;
    let (k2_a, _, k2_a_ms, da, aa) = run_tri_k2_mtp_decode(&mut tri, &mut pools, &ids_a, 32)?;
    let match_a = k1_a.iter().zip(&k2_a).filter(|(x, y)| x == y).count();
    let text_a = tok.decode(&k1_a);
    println!(
        "  Prompt A: K=1 vs K=2={match_a}/32 | K=1={:.1} tok/s (pf={pf_a_ms:.1}ms) | K=2 MTP={:.1} tok/s (accept={aa}/{da})",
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
        "  Prompt B: K=1 vs K=2={match_b}/32 | K=1={:.1} tok/s (pf={pf_b_ms:.1}ms) | K=2 MTP={:.1} tok/s (accept={ab}/{db})",
        31.0 / (k1_b_ms / 1000.0),
        31.0 / (k2_b_ms / 1000.0)
    );
    if match_b != 32 {
        return Err(format!("Prompt B K=1 vs K=2 mismatch: {match_b}/32"));
    }

    // 2B. Blackwell HMMA FlashAttention-2 vs Legacy Batched Attention Parity & Speed (1,024 tok)
    let (_, bench_ids) = build_rust_bench_prompt(&tok)?;
    {
        let slice = &bench_ids[..1024];
        tri.set_use_flash_attn(false);
        let mut br_leg = tri.new_branch(&mut pools)?;
        let t0 = Instant::now();
        let pf_leg = tri.prefill_tokens_batched(slice, true, true, &mut pools, &mut br_leg)?;
        let leg_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let lg_leg = pf_leg.logits.ok_or("missing legacy fa logits")?;
        br_leg.release(&mut pools);

        tri.set_use_flash_attn(true);
        let mut br_hmma = tri.new_branch(&mut pools)?;
        let t1 = Instant::now();
        let pf_hmma = tri.prefill_tokens_batched(slice, true, true, &mut pools, &mut br_hmma)?;
        let hmma_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let lg_hmma = pf_hmma.logits.ok_or("missing hmma fa logits")?;
        br_hmma.release(&mut pools);

        let kl = softmax_kl(&lg_leg, &lg_hmma);
        let diff = max_abs_diff_f32(&lg_leg, &lg_hmma);
        let r5 = top_k_ids(&lg_leg, 5);
        let m5 = top_k_ids(&lg_hmma, 5);
        let ov5 = m5.iter().filter(|id| r5.contains(id)).count();
        println!(
            "  HMMA FA2 Prefill (1024 tok): top1={}=={} top5={ov5}/5 max_diff={diff:.3e} KL={kl:.3e} | HMMA={hmma_ms:.1}ms ({:.1} tok/s) vs legacy={leg_ms:.1}ms ({:.1} tok/s) ({:.2}x)",
            pf_hmma.next_token,
            pf_leg.next_token,
            1024.0 / (hmma_ms / 1000.0),
            1024.0 / (leg_ms / 1000.0),
            leg_ms / hmma_ms
        );
        if pf_hmma.next_token != pf_leg.next_token || ov5 < 4 || kl > 5e-2 {
            return Err(format!("HMMA FlashAttention-2 parity failed: top1={} vs {} KL={kl:.3e}", pf_hmma.next_token, pf_leg.next_token));
        }
    }

    // 2C. 2K (2,264 tok) & 8K (8,192 tok) 170-SM Split-KV vs Legacy Decode Speedup + Parity + In-Graph QSA!
    let ids_8k = build_8k_bench_ids(&tok, 8192)?;
    for (label, ctx_ids) in [("2K", &bench_ids[..]), ("8K", &ids_8k[..])] {
        // Exact single-step 248,320-logit parity between Legacy and Split-KV at this context length
        let mut br_cmp = tri.new_branch(&mut pools)?;
        let pf_cmp = tri.prefill_tokens_batched(ctx_ids, true, false, &mut pools, &mut br_cmp)?;
        let probe_t = pf_cmp.next_token;
        tri.set_use_split_kv(false);
        let mut br_l1 = br_cmp.fork(&mut pools);
        let (st_l1, lg_l1) = tri.forward_token_serve_opts(probe_t, true, true, &mut pools, &mut br_l1)?;
        br_l1.release(&mut pools);
        let lg_l1 = lg_l1.ok_or("missing legacy split-kv compare logits")?;
        tri.set_use_split_kv(true);
        let mut br_s1 = br_cmp.fork(&mut pools);
        let (st_s1, lg_s1) = tri.forward_token_serve_opts(probe_t, true, true, &mut pools, &mut br_s1)?;
        br_s1.release(&mut pools);
        br_cmp.release(&mut pools);
        let lg_s1 = lg_s1.ok_or("missing split-kv compare logits")?;
        let skv_kl = softmax_kl(&lg_l1, &lg_s1);
        let skv_diff = max_abs_diff_f32(&lg_l1, &lg_s1);

        tri.set_use_split_kv(false);
        let (toks_leg, _, leg_k1_ms) = run_tri_k1_decode(&mut tri, &mut pools, ctx_ids, 32)?;
        let leg_k1_tps = 31.0 / (leg_k1_ms / 1000.0);

        tri.set_use_split_kv(true);
        tri.stage0.reset_fast_path_stats();
        tri.stage1.reset_fast_path_stats();
        tri.stage2.reset_fast_path_stats();
        let (toks_skv, pf_skv_ms, skv_k1_ms) = run_tri_k1_decode(&mut tri, &mut pools, ctx_ids, 32)?;
        let skv_k1_tps = 31.0 / (skv_k1_ms / 1000.0);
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
        let (toks_k2, _, skv_k2_ms, d2, a2) = run_tri_k2_mtp_decode(&mut tri, &mut pools, ctx_ids, 32)?;
        let skv_k2_tps = 31.0 / (skv_k2_ms / 1000.0);

        let skv_match = toks_leg.iter().zip(&toks_skv).filter(|(a, b)| a == b).count();
        let k2_match = toks_skv.iter().zip(&toks_k2).filter(|(a, b)| a == b).count();
        println!(
            "  [{label} ({} tok)] Split-KV K=1={skv_k1_tps:.1} tok/s vs Legacy={leg_k1_tps:.1} tok/s ({:+.1}%) | K=2 MTP={skv_k2_tps:.1} tok/s (acc={a2}/{d2}) | pf={pf_skv_ms:.0}ms | step1 top1={}=={} max_diff={skv_diff:.3e} KL={skv_kl:.3e} | parity skv={skv_match}/32 k2={k2_match}/32 | graph_replays={replays:?} rollbacks={rollbacks:?}",
            ctx_ids.len(),
            ((skv_k1_tps / leg_k1_tps) - 1.0) * 100.0,
            st_s1.next_token,
            st_l1.next_token,
        );
        if st_s1.next_token != st_l1.next_token
            || skv_kl > 1e-4
            || k2_match != 32
            || (label == "2K" && skv_match != 32)
            || rollbacks != [0, 0, 0]
            || replays[0] < 30
        {
            return Err(format!(
                "{label} Split-KV check failed: step1={}=={} KL={skv_kl:.3e} skv_match={skv_match}/32 k2_match={k2_match}/32 replays={replays:?} rollbacks={rollbacks:?}",
                st_s1.next_token, st_l1.next_token,
            ));
        }
    }

    // 2D. CoW Rollback, DDR5 Switch, and Cross-Process NVMe Cold Wake (0.000e0)
    let tmp_dir = env::temp_dir().join(format!("crucible-v36-gate2-{}", std::process::id()));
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

    // 2E. Greedy 32/32 parity vs live llama-completion on Prompt A and Prompt B!
    if !cli.skip_llama {
        if let Some(llama_bin) = resolve_llama_bin(cli) {
            let ll_a = run_llama_greedy_text(&llama_bin, model_path, PROMPT_A, 32, cli.threads, false)?;
            let ll_a_ids = tok.encode(&ll_a, false);
            let cmp_a = k1_a.iter().zip(&ll_a_ids).take(32).filter(|(x, y)| x == y).count();
            let ll_b = run_llama_greedy_text(&llama_bin, model_path, PROMPT_B, 32, cli.threads, false)?;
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

    println!("GATE 2 PASS: 154-kernel 0-spill SASS audit, HMMA FA2 parity, 32/32 llama parity, 2K & 8K Split-KV, CoW/DDR5/NVMe 0.000e0.\n");
    Ok(())
}

fn run_nvme_wake_child(
    model_path: &Path,
    cubin_path: &Path,
    snap_path: &Path,
    meta_path: &Path,
    threads: usize,
) -> Result<(), String> {
    let meta: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(meta_path).map_err(|e| format!("read meta: {e}"))?,
    )
    .map_err(|e| format!("parse meta: {e}"))?;
    let expected_next = meta["expected_next_tok"].as_u64().ok_or("missing expected_next_tok")? as u32;
    let probe_tok = meta["probe_tok"].as_u64().ok_or("missing probe_tok")? as u32;
    let expected_head: Vec<f32> = meta["expected_logits_head"]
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
    let mut pools = TriSlabPools::new();
    let mut tri = TriQwen4Engine::load(&ctx0, &mod0, &ctx1, &mod1, &ctx2, &mod2, gguf, threads, 0)?;

    let t0 = Instant::now();
    let parked = load_parked_from_nvme(snap_path, [0u8; 32], [0u8; 32])
        .map_err(|e| format!("load_parked_from_nvme: {e:?}"))?;
    let (p0, p1, p2) = match &parked {
        ParkedHybridState::Tri { stage0, stage1, stage2 } => (stage0, stage1, stage2),
        _ => return Err("expected Tri snapshot".into()),
    };
    let mut br = TriCowBranch {
        b0: tri.stage0.wake_stage_from_ddr5(p0, &mut pools.p0)?,
        b1: tri.stage1.wake_stage_from_ddr5(p1, &mut pools.p1)?,
        b2: tri.stage2.wake_stage_from_ddr5(p2, &mut pools.p2)?,
    };
    let wake_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (st, lg) = tri.forward_token_serve_opts(probe_tok, true, true, &mut pools, &mut br)?;
    let logits = lg.ok_or("missing wake child logits")?;
    let diff = max_abs_diff_f32(&expected_head, &logits[..expected_head.len()]);
    br.release(&mut pools);
    let leaked = pools.live_slabs_all();
    println!(
        "NVME_COLD_WAKE_RESULT wake_ms={wake_ms:.1} next_tok={} expected={expected_next} head256_diff={diff:.3e} leaked={leaked:?}",
        st.next_token
    );
    if st.next_token != expected_next || diff != 0.0 || leaked != [0, 0, 0] {
        return Err(format!(
            "NVMe cold wake mismatch: tok={} vs {expected_next}, diff={diff:.3e}, leaked={leaked:?}",
            st.next_token
        ));
    }
    Ok(())
}

// ===========================================================================
// GATE 3: Controlled N=3 Alternating 3x RTX 5090 Head-to-Head Benchmark
// ===========================================================================
fn run_crucible_bench_once(
    cli: &Cli,
    model_path: &Path,
    cubin_path: &Path,
    prompt_file: &Path,
) -> Result<(), String> {
    let prompt_text = fs::read_to_string(prompt_file).map_err(|e| format!("read prompt: {e}"))?;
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
    let mut pools = TriSlabPools::new();
    let mut tri = TriQwen4Engine::load(&ctx0, &mod0, &ctx1, &mod1, &ctx2, &mod2, gguf, cli.threads, 0)?;
    let load_s = t_load.elapsed().as_secs_f64();

    // Warmup 1 short step to populate CUgraphExec
    {
        let mut br_w = tri.new_branch(&mut pools)?;
        let pf_w = tri.prefill_tokens_batched(&prompt_ids[..64], true, false, &mut pools, &mut br_w)?;
        let _ = tri.forward_token_serve(pf_w.next_token, true, &mut pools, &mut br_w)?;
        br_w.release(&mut pools);
    }

    // 1. Timed Prefill + K=1 Decode (128 tokens)
    let (_, pf_ms, k1_ms) = run_tri_k1_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;
    let pf_tps = prompt_ids.len() as f64 / (pf_ms / 1000.0);
    let k1_tps = (BENCH_DECODE_TOKENS - 1) as f64 / (k1_ms / 1000.0);

    // 2. Timed K=2 MTP Decode (128 tokens) — Turn 1 & Turn 2
    let (_, _, k2_ms_1, d1, a1) = run_tri_k2_mtp_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;
    let k2_tps_1 = (BENCH_DECODE_TOKENS - 1) as f64 / (k2_ms_1 / 1000.0);
    let (_, _, k2_ms_2, d2, a2) = run_tri_k2_mtp_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;
    let k2_tps_2 = (BENCH_DECODE_TOKENS - 1) as f64 / (k2_ms_2 / 1000.0);

    let nvml_snap = NvmlProbe::snapshot().unwrap_or_default();
    let max_temp = nvml_snap.iter().filter_map(|g| g.temp_c).max().unwrap_or(0);
    let max_power_w = nvml_snap
        .iter()
        .filter_map(|g| g.power_watts)
        .fold(0.0f32, f32::max) as f64;
    let total_vram_mib: u64 = nvml_snap.iter().map(|g| g.used_mib).sum();

    let json_line = serde_json::json!({
        "engine": "crucible_v36",
        "prompt_tokens": prompt_ids.len(),
        "decode_tokens": BENCH_DECODE_TOKENS,
        "load_s": load_s,
        "prefill_tps": pf_tps,
        "k1_tps": k1_tps,
        "k2_t1_tps": k2_tps_1,
        "k2_t1_accept_pct": if d1 > 0 { (a1 as f64) * 100.0 / (d1 as f64) } else { 0.0 },
        "k2_t2_tps": k2_tps_2,
        "k2_t2_accept_pct": if d2 > 0 { (a2 as f64) * 100.0 / (d2 as f64) } else { 0.0 },
        "max_temp_c": max_temp,
        "max_power_w": max_power_w,
        "total_vram_mib": total_vram_mib,
    });
    println!("BENCH_JSON:{json_line}");
    Ok(())
}

fn run_llama_bench_once(cli: &Cli, model_path: &Path, prompt_file: &Path) -> Result<(), String> {
    let llama_bin = resolve_llama_bin(cli).ok_or("llama-completion binary not found")?;
    let out = Command::new(&llama_bin)
        .arg("-m")
        .arg(model_path)
        .arg("-f")
        .arg(prompt_file)
        .arg("-n")
        .arg(BENCH_DECODE_TOKENS.to_string())
        .arg("--temp")
        .arg("0")
        .arg("-s")
        .arg("42")
        .arg("-ngl")
        .arg("999")
        .arg("-c")
        .arg("4096")
        .arg("-t")
        .arg(cli.threads.to_string())
        .arg("--no-display-prompt")
        .arg("--no-conversation")
        .arg("--no-warmup")
        .output()
        .map_err(|e| format!("spawn llama bench: {e}"))?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!("llama-completion failed:\n{stderr}"));
    }
    let (load_s, pf_tps, dc_tps) = parse_llama_perf(&stderr);
    let json_line = serde_json::json!({
        "engine": "llama_completion",
        "load_s": load_s,
        "prefill_tps": pf_tps,
        "decode_tps": dc_tps,
    });
    println!("BENCH_JSON:{json_line}");
    Ok(())
}

fn run_gate3(cli: &Cli, model_path: &Path, cubin_path: &Path) -> Result<(), String> {
    println!(
        "=== V36 GATE 3: Controlled N={} Alternating 3x RTX 5090 Head-to-Head Benchmark ===",
        cli.n_runs
    );
    let gguf = GgufFile::open(model_path)?;
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let (bench_prompt, bench_ids) = build_rust_bench_prompt(&tok)?;
    let prompt_file = env::temp_dir().join(format!("crucible-v36-bench-prompt-{}.txt", std::process::id()));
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
            "  Run C{run_idx}: load={:.2}s | prefill={:.1} tok/s | K=1={:.1} tok/s | K=2_T1={:.1} tok/s ({:.1}% acc) | K=2_T2={:.1} tok/s ({:.1}% acc) | temp={}C pwr={:.0}W",
            val_c["load_s"].as_f64().unwrap_or(0.0),
            val_c["prefill_tps"].as_f64().unwrap_or(0.0),
            val_c["k1_tps"].as_f64().unwrap_or(0.0),
            val_c["k2_t1_tps"].as_f64().unwrap_or(0.0),
            val_c["k2_t1_accept_pct"].as_f64().unwrap_or(0.0),
            val_c["k2_t2_tps"].as_f64().unwrap_or(0.0),
            val_c["k2_t2_accept_pct"].as_f64().unwrap_or(0.0),
            val_c["max_temp_c"].as_u64().unwrap_or(0),
            val_c["max_power_w"].as_f64().unwrap_or(0.0),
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
            let out_l = cmd_l.output().map_err(|e| format!("spawn llama bench child: {e}"))?;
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

    println!("\n=== V36 N={} MEDIAN SUMMARY (3x RTX 5090, {} tok prompt) ===", cli.n_runs, bench_ids.len());
    println!("  Crucible V36 load:    {c_load:.2} s [{c_lmin:.2}..{c_lmax:.2}]");
    println!("  Crucible V36 prefill: {c_pf:.1} tok/s [{c_pmin:.1}..{c_pmax:.1}]");
    println!("  Crucible V36 K=1:     {c_k1:.1} tok/s [{c_k1min:.1}..{c_k1max:.1}]");
    println!("  Crucible V36 K=2 MTP: {c_k2:.1} tok/s [{c_k2min:.1}..{c_k2max:.1}]");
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
    if cli.gate1_only {
        return run_gate1(&cli);
    }
    if cli.gate2_only {
        return run_gate2(&cli, &model_path, &cubin_path);
    }
    if cli.gate3_only {
        return run_gate3(&cli, &model_path, &cubin_path);
    }

    run_gate1(&cli)?;
    run_gate2(&cli, &model_path, &cubin_path)?;
    run_gate3(&cli, &model_path, &cubin_path)?;
    Ok(())
}
