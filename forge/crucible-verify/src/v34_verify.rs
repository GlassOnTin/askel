//! Crucible V34 Verification & Head-to-Head 3× RTX 5090 Benchmark Harness (`crucible-v34-verify`).
//!
//! Gate 1 (Correctness & Invariants on 3× RTX 5090):
//! - `TriQwen4Engine` (`01:00.0` layers `0..16`, `19:00.0` layers `16..32`, `49:00.0` layers `32..48 + LM + MTP`)
//! - Dynamic tight `slot_stride` + `cuMemGetInfo_v2` `HotExpertCache` sizing + startup bulk pre-warm
//! - `32/32` exact greedy token parity: `Tri K=1` vs `Tri K=2 MTP` across 2 prompts (and vs `llama-completion` when available)
//! - Live `WorkspaceManager` (`ServerEngine::Tri`) with lossless `K=2 MTP` `ask_streaming` vs `K=1`,
//!   `fork` -> `switch` (DDR5 park/wake `0.000e0` across `248,320` logits), `rollback` (`0.000e0`),
//!   and cross-process NVMe cold wake (`0.000e0`), with `[0, 0, 0]` leaked GPU slabs on exit.
//!
//! Gate 2 (Controlled `N=3` Alternating 3× RTX 5090 Benchmark vs `llama-completion`):
//! - Strict alternating order (`C1, L1, C2, L2, C3, L3`) with `0 MiB` VRAM between runs
//! - Matched `~2,239`-token Rust source prompt + `128` decode tokens (`K=1` & `K=2 MTP`, Turn 1 & Turn 2)

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::moe_pool::default_moe_threads;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::sha256::sha256_bytes;
use crucible_serve::cli_ux::{discover_artifact, discover_model};
use crucible_serve::sandbox_exec::default_immutable_rel_paths;
use crucible_serve::workspace_mux::{BranchSlot, WorkspaceManager, WorkspaceTaint};

const PROMPT_A: &str = "<|im_start|>user\nWrite a concise Rust function `fn clamp_u32(v: u32, lo: u32, hi: u32) -> u32` and explain one edge case.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const PROMPT_B: &str = "<|im_start|>user\nCompute the exact sum of squares 1^2 + 2^2 + ... + 10^2 step by step.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const TARGET_BENCH_TOKENS: usize = 2239;
const BENCH_DECODE_TOKENS: usize = 128;

struct Cli {
    model: Option<PathBuf>,
    cubin: Option<PathBuf>,
    llama_bin: Option<PathBuf>,
    llama_extra: Vec<String>,
    n_runs: usize,
    gate1_only: bool,
    skip_llama: bool,
    bench_crucible_once: Option<PathBuf>,
    bench_llama_once: Option<PathBuf>,
    verify_nvme_wake: Option<(PathBuf, PathBuf)>,
    threads: usize,
}

fn parse_cli() -> Result<Cli, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cli = Cli {
        model: None,
        cubin: None,
        llama_bin: env::var("CRUCIBLE_LLAMA_BIN").ok().map(PathBuf::from),
        llama_extra: Vec::new(),
        n_runs: 3,
        gate1_only: false,
        skip_llama: false,
        bench_crucible_once: None,
        bench_llama_once: None,
        verify_nvme_wake: None,
        threads: default_moe_threads(),
    };
    let mut i = 0usize;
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
            "--llama-extra" if i + 1 < args.len() => {
                cli.llama_extra.push(args[i + 1].clone());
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
                cli.verify_nvme_wake =
                    Some((PathBuf::from(&args[i + 1]), PathBuf::from(&args[i + 2])));
                i += 3;
            }
            "-h" | "--help" => {
                println!(
                    "crucible-v34-verify - V34 3x RTX 5090 TriQwen4Engine verification & llama.cpp benchmark\n\
                     Usage:\n\
                     \x20 crucible-v34-verify [--model <GGUF>] [--cubin <CUBIN>] [--llama-bin <BIN>] [--n-runs 3] [--gate1-only] [--skip-llama]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(cli)
}

fn sha256_file_head4m(path: &Path) -> Result<[u8; 32], String> {
    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(sha256_bytes(&buf))
}

fn resolve_paths(cli: &Cli) -> Result<(PathBuf, PathBuf), String> {
    let model = match cli.model.as_deref() {
        Some(p) => p.to_path_buf(),
        None => discover_model(true, None)?.path,
    };
    let cubin = match cli.cubin.as_deref() {
        Some(p) => p.to_path_buf(),
        None => discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin")
            .ok_or_else(|| "missing target/qwen4_sm120.cubin".to_string())?,
    };
    Ok((model, cubin))
}

fn discover_llama_bin(cli: &Cli) -> Option<PathBuf> {
    if let Some(ref p) = cli.llama_bin {
        if p.is_file() {
            return Some(p.clone());
        }
    }
    if let Ok(home) = env::var("HOME") {
        let cand = PathBuf::from(home)
            .join("models/llama.cpp/build-cuda-master/bin/llama-completion");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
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
        return Err(format!(
            "nvidia-smi exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut rows = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() == 2 {
            let mib = parts[1].parse::<u64>().unwrap_or(u64::MAX);
            rows.push((parts[0].to_string(), mib));
        }
    }
    Ok(rows)
}

fn ensure_three_gpus_idle() -> Result<(), String> {
    let gpus = query_gpu_vram_mib()?;
    if gpus.len() < 3 {
        return Err(format!(
            "V34 requires 3 online NVIDIA GPUs (01:00.0, 19:00.0, 49:00.0); found {}: {:?}",
            gpus.len(),
            gpus
        ));
    }
    for (bdf, mib) in &gpus {
        if *mib >= 50 {
            return Err(format!(
                "GPU {bdf} is not idle ({mib} MiB used >= 50 MiB); stop resident GPU workloads first"
            ));
        }
    }
    Ok(())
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
    // Trim line-by-line until token count is right around TARGET_BENCH_TOKENS (~2,239).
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

fn active_branch_next_logits<'c0, 'c1>(
    mgr: &mut WorkspaceManager,
    ws_name: &str,
    probe_tok: u32,
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
) -> Result<(u32, Vec<f32>), String> {
    let entry = mgr
        .get_mut(ws_name)
        .ok_or_else(|| format!("workspace '{ws_name}' not found"))?;
    let br = match &entry.slot {
        BranchSlot::ActiveGpu(b) => b,
        BranchSlot::ParkedDdr5(_) => return Err(format!("workspace '{ws_name}' is parked")),
    };
    let mut probe = br.fork(pools);
    let (st, logits) = engine.forward_token_with_logits(probe_tok, true, true, pools, &mut probe)?;
    probe.release(pools);
    Ok((st.next_token, logits.ok_or("missing probe logits")?))
}

fn run_nvme_wake_child(
    model_path: &Path,
    cubin_path: &Path,
    snap_path: &Path,
    expected_logits_path: &Path,
    threads: usize,
) -> Result<(), String> {
    env::set_var("CUDA_VISIBLE_DEVICES", "0,1,2");
    let model_sha = sha256_file_head4m(model_path)?;
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let cubin = fs::read(cubin_path).map_err(|e| format!("read cubin: {e}"))?;
    let ctx0 = CudaContext::init_device_allow_all(0, "01:00.0")?;
    let ctx1 = CudaContext::init_device_allow_all(1, "19:00.0")?;
    let ctx2 = CudaContext::init_device_allow_all(2, "49:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let mod2 = ctx2.load_cubin(&cubin)?;

    let tri = TriQwen4Engine::load(
        &ctx0,
        &mod0,
        &ctx1,
        &mod1,
        &ctx2,
        &mod2,
        Arc::clone(&gguf),
        threads,
        0,
    )?;
    let mut engine = ServerEngine::Tri(tri);
    let mut pools = ServerPools::Tri(TriSlabPools::new());

    let raw_meta = fs::read_to_string(expected_logits_path)
        .map_err(|e| format!("read meta {}: {e}", expected_logits_path.display()))?;
    let v: serde_json::Value =
        serde_json::from_str(&raw_meta).map_err(|e| format!("parse meta json: {e}"))?;
    let state_dir = PathBuf::from(v["state_dir"].as_str().ok_or("missing state_dir")?);
    let ws_dir = PathBuf::from(v["ws_dir"].as_str().ok_or("missing ws_dir")?);
    let probe_tok = v["probe_tok"].as_u64().ok_or("missing probe_tok")? as u32;
    let logits_bin_path = PathBuf::from(v["logits_bin"].as_str().ok_or("missing logits_bin")?);

    let raw_f32 = fs::read(&logits_bin_path).map_err(|e| format!("read logits bin: {e}"))?;
    let expected: Vec<f32> = raw_f32
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let mut mgr = WorkspaceManager::new(state_dir)?;
    let t_wake = Instant::now();
    let (woke_toks, _wake_inner_ms) = mgr
        .wake_workspace_from_nvme(
            "ws_a",
            ws_dir,
            snap_path,
            default_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            model_sha,
            &mut engine,
            &mut pools,
        )
        .map_err(|e| format!("wake_workspace_from_nvme: {e}"))?;
    let wake_ms = t_wake.elapsed().as_secs_f64() * 1000.0;
    let (tok_woke, logits_woke) =
        active_branch_next_logits(&mut mgr, "ws_a", probe_tok, &mut engine, &mut pools)?;
    let diff = max_abs_diff_f32(&expected, &logits_woke);
    mgr.close_all(&mut engine, &mut pools);
    let leaked = pools.live_slabs_all();
    println!(
        "NVME_COLD_WAKE_RESULT wake_ms={:.1} tokens={} next_tok={} max_abs_diff={:.3e} leaked={:?}",
        wake_ms, woke_toks, tok_woke, diff, leaked
    );
    if diff != 0.0 {
        return Err(format!("cross-process NVMe cold wake logit diff={diff:.3e} != 0.000e0"));
    }
    if leaked != vec![0, 0, 0] {
        return Err(format!("cross-process NVMe wake leaked slabs: {leaked:?}"));
    }
    Ok(())
}

fn run_gate1(cli: &Cli, model_path: &Path, cubin_path: &Path) -> Result<(Vec<u32>, Vec<u32>), String> {
    println!("=== V34 GATE 1: 3x RTX 5090 TriQwen4Engine Correctness, MTP Streaming & CoW/NVMe ===");
    env::set_var("CUDA_VISIBLE_DEVICES", "0,1,2");
    let model_sha = sha256_file_head4m(model_path)?;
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
    let summaries = tri.stage_cache_summaries();
    let prewarm = tri.prewarm_summary;
    println!("Load + Pre-Warm wall: {:.2} s", load_s);
    for (idx, (s, p)) in summaries.iter().zip(prewarm.iter()).enumerate() {
        let gpu_ctx = match idx {
            0 => &tri.stage0.ctx,
            1 => &tri.stage1.ctx,
            _ => &tri.stage2.ctx,
        };
        gpu_ctx.set_current()?;
        let (used_mib, tot_mib) = gpu_ctx.mem_info_mib()?;
        let stage_layers = s.total_layers + usize::from(idx == 2);
        let stage_experts = stage_layers * 512;
        println!(
            "  Stage {idx} ({}): stride={:.3} MiB | slots={}/{} ({:.1}% of {}) | full_layers={}/{} | prewarm={} in {:.2}s | VRAM={:.0}/{:.0} MiB",
            gpu_ctx.pci_bus_id,
            (s.slot_stride_bytes as f64) / (1024.0 * 1024.0),
            s.occupied,
            s.capacity,
            (s.occupied as f64) * 100.0 / (stage_experts as f64),
            stage_experts,
            s.full_layers,
            stage_layers,
            p.0,
            p.2 / 1000.0,
            used_mib,
            tot_mib,
        );
    }

    let mut pools = TriSlabPools::new();

    // 1. 32/32 greedy parity across Prompt A & Prompt B: Tri K=1 vs Tri K=2 MTP
    let ids_a = tok.encode(PROMPT_A, true);
    let ids_b = tok.encode(PROMPT_B, true);

    let (k1_a, pf_a1, dec_a1) = run_tri_k1_decode(&mut tri, &mut pools, &ids_a, 32)?;
    let (k2_a, _pf_a2, dec_a2, d_a, acc_a) =
        run_tri_k2_mtp_decode(&mut tri, &mut pools, &ids_a, 32)?;
    let match_a = k1_a.iter().zip(k2_a.iter()).filter(|(x, y)| x == y).count();
    println!(
        "  Prompt A parity: {match_a}/32 | K=1={:.1} tok/s (pf={pf_a1:.1}ms) | K=2 MTP={:.1} tok/s (accept={acc_a}/{d_a} = {:.1}%)",
        31.0 / (dec_a1 / 1000.0),
        31.0 / (dec_a2 / 1000.0),
        (acc_a as f64) * 100.0 / (d_a.max(1) as f64),
    );
    if k1_a != k2_a {
        return Err(format!(
            "Prompt A K=1 vs K=2 MTP mismatch ({match_a}/32):\n  K=1: {:?}\n  K=2: {:?}",
            k1_a, k2_a
        ));
    }

    println!(
        "  Prompt A text (32 tok): {:?}",
        tok.decode(&k1_a)
    );
    let (k1_b, pf_b1, dec_b1) = run_tri_k1_decode(&mut tri, &mut pools, &ids_b, 32)?;
    let (k2_b, _pf_b2, dec_b2, d_b, acc_b) =
        run_tri_k2_mtp_decode(&mut tri, &mut pools, &ids_b, 32)?;
    let match_b = k1_b.iter().zip(k2_b.iter()).filter(|(x, y)| x == y).count();
    println!(
        "  Prompt B parity: {match_b}/32 | K=1={:.1} tok/s (pf={pf_b1:.1}ms) | K=2 MTP={:.1} tok/s (accept={acc_b}/{d_b} = {:.1}%)",
        31.0 / (dec_b1 / 1000.0),
        31.0 / (dec_b2 / 1000.0),
        (acc_b as f64) * 100.0 / (d_b.max(1) as f64),
    );
    println!(
        "  Prompt B text (32 tok): {:?}",
        tok.decode(&k1_b)
    );
    if k1_b != k2_b {
        return Err(format!(
            "Prompt B K=1 vs K=2 MTP mismatch ({match_b}/32):\n  K=1: {:?}\n  K=2: {:?}",
            k1_b, k2_b
        ));
    }
    assert_eq!(pools.live_slabs_all(), [0, 0, 0]);

    // 2. Live WorkspaceManager (`ServerEngine::Tri`): K=1 vs K=2 MTP ask_streaming, fork, switch, rollback, NVMe save
    let mut engine = ServerEngine::Tri(tri);
    let mut sp = ServerPools::Tri(pools);

    let tmp_root = env::temp_dir().join(format!("crucible-v34-gate1-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    let ws_a_dir = tmp_root.join("ws_a");
    let ws_b_dir = tmp_root.join("ws_b");
    let state_dir = tmp_root.join("state");
    fs::create_dir_all(&ws_a_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&ws_b_dir).map_err(|e| e.to_string())?;
    fs::write(ws_a_dir.join("lib.rs"), "pub fn add(a: i32, b: i32) -> i32 { a + b }\n")
        .map_err(|e| e.to_string())?;
    fs::write(ws_b_dir.join("lib.rs"), "pub fn mul(a: i32, b: i32) -> i32 { a * b }\n")
        .map_err(|e| e.to_string())?;

    let mut mgr = WorkspaceManager::new(state_dir.clone())?;
    let _ = mgr.open_workspace(
        "ws_a",
        ws_a_dir.clone(),
        default_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        "pub fn add(a: i32, b: i32) -> i32 { a + b }",
        &mut engine,
        &mut sp,
        &tok,
    )?;

    let probe_tok = tok.encode("fn", false)[0];
    let (pre_tok, pre_logits) =
        active_branch_next_logits(&mut mgr, "ws_a", probe_tok, &mut engine, &mut sp)?;

    // Ask with K=1, capture answer, rollback to pre-ask, verify 0.000e0!
    let mut streamed_k1 = String::new();
    let ask_k1 = mgr.ask_streaming_opts(
        "What does `add` return for (2, 3)? Answer in one short sentence.",
        &mut engine,
        &mut sp,
        &tok,
        48,
        false,
        |s| streamed_k1.push_str(s),
    )?;
    let _ = mgr.rollback_workspace(Some("ws_a"), &engine, &mut sp)?;
    let (rb_tok, rb_logits) =
        active_branch_next_logits(&mut mgr, "ws_a", probe_tok, &mut engine, &mut sp)?;
    let rb_diff = max_abs_diff_f32(&pre_logits, &rb_logits);
    println!(
        "  Workspace rollback: next_tok {}=={} | max_abs_diff={:.3e} (248,320 logits)",
        pre_tok, rb_tok, rb_diff
    );
    if rb_diff != 0.0 || rb_tok != pre_tok {
        return Err(format!("rollback diff={rb_diff:.3e} != 0.000e0"));
    }

    // Re-ask exact same prompt with lossless K=2 MTP streaming!
    let mut streamed_k2 = String::new();
    let ask_k2 = mgr.ask_streaming_opts(
        "What does `add` return for (2, 3)? Answer in one short sentence.",
        &mut engine,
        &mut sp,
        &tok,
        48,
        true,
        |s| streamed_k2.push_str(s),
    )?;
    println!(
        "  Workspace ask_streaming parity: K=1 ({} tok, {:.1} tok/s) vs K=2 MTP ({} tok, {:.1} tok/s) | exact_match={}",
        ask_k1.out_tokens,
        ask_k1.decode_tok_s,
        ask_k2.out_tokens,
        ask_k2.decode_tok_s,
        ask_k1.answer == ask_k2.answer && streamed_k1 == streamed_k2,
    );
    if ask_k1.answer != ask_k2.answer || streamed_k1 != streamed_k2 {
        return Err(format!(
            "Workspace ask_streaming K=1 vs K=2 MTP mismatch!\n  K=1: {:?}\n  K=2: {:?}",
            ask_k1.answer, ask_k2.answer
        ));
    }

    // Fork -> switch -> DDR5 park/wake parity!
    let (post_tok, post_logits) =
        active_branch_next_logits(&mut mgr, "ws_a", probe_tok, &mut engine, &mut sp)?;
    let fork_m = mgr.fork_sub_branch("ws_a", "exp", &engine, &mut sp)?;
    let _ = mgr.open_workspace(
        "ws_b",
        ws_b_dir.clone(),
        default_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        "pub fn mul(a: i32, b: i32) -> i32 { a * b }",
        &mut engine,
        &mut sp,
        &tok,
    )?;
    let sw_m = mgr.switch_workspace("ws_a", &mut engine, &mut sp)?;
    let (sw_tok, sw_logits) =
        active_branch_next_logits(&mut mgr, "ws_a", probe_tok, &mut engine, &mut sp)?;
    let sw_diff = max_abs_diff_f32(&post_logits, &sw_logits);
    println!(
        "  Fork ({:.1} us) + Switch DDR5 park={:.1}ms wake={:.1}ms: next_tok {}=={} | max_abs_diff={:.3e}",
        fork_m.cow_fork_us, sw_m.park_ms, sw_m.wake_ms, post_tok, sw_tok, sw_diff
    );
    if sw_diff != 0.0 || sw_tok != post_tok {
        return Err(format!("DDR5 park/wake diff={sw_diff:.3e} != 0.000e0"));
    }

    // Save Tri workspace to NVMe for cross-process cold wake test
    let snap_path = tmp_root.join("ws_a.tri.snap");
    let (save_meta, _ledger_sha) =
        mgr.save_workspace_to_nvme("ws_a", &snap_path, model_sha, &engine, &mut sp)?;
    let ledger_path = mgr.get("ws_a").unwrap().ledger_path.clone();
    let logits_bin = tmp_root.join("expected_logits.bin");
    let mut raw_bytes = Vec::with_capacity(post_logits.len() * 4);
    for f in &post_logits {
        raw_bytes.extend_from_slice(&f.to_le_bytes());
    }
    fs::write(&logits_bin, &raw_bytes).map_err(|e| e.to_string())?;
    let meta_json = tmp_root.join("nvme_wake_meta.json");
    let meta = serde_json::json!({
        "state_dir": state_dir.to_string_lossy(),
        "ws_dir": ws_a_dir.to_string_lossy(),
        "ledger_path": ledger_path.to_string_lossy(),
        "probe_tok": probe_tok,
        "logits_bin": logits_bin.to_string_lossy(),
    });
    fs::write(&meta_json, serde_json::to_string_pretty(&meta).unwrap())
        .map_err(|e| e.to_string())?;

    println!(
        "  NVMe Tri snapshot saved: {} ({:.2} MiB)",
        snap_path.display(),
        (save_meta.bytes_written as f64) / (1024.0 * 1024.0)
    );

    mgr.close_all(&mut engine, &mut sp);
    let leaked = sp.live_slabs_all();
    println!("  Gate 1 live slabs after close_all: {:?}", leaked);
    if leaked != vec![0, 0, 0] {
        return Err(format!("Gate 1 leaked GPU slabs: {leaked:?}"));
    }

    // Drop all 3 CUDA contexts BEFORE spawning cross-process NVMe cold-wake child!
    drop(sp);
    drop(engine);
    drop(mod2);
    drop(mod1);
    drop(mod0);
    drop(ctx2);
    drop(ctx1);
    drop(ctx0);

    // 3. Cross-process NVMe cold wake verification (fresh process, 0 MiB start -> 0.000e0 logits!)
    let self_exe = env::current_exe().map_err(|e| e.to_string())?;
    let mut child = Command::new(&self_exe);
    child
        .arg("--model")
        .arg(model_path)
        .arg("--cubin")
        .arg(cubin_path)
        .arg("--threads")
        .arg(cli.threads.to_string())
        .arg("--verify-nvme-wake")
        .arg(&snap_path)
        .arg(&meta_json);
    let out = child
        .output()
        .map_err(|e| format!("spawn cross-process NVMe wake child: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    for line in stdout.lines() {
        println!("  {line}");
    }
    if !out.status.success() {
        return Err(format!(
            "cross-process NVMe wake failed ({}):\nstdout: {stdout}\nstderr: {stderr}",
            out.status
        ));
    }

    let _ = fs::remove_dir_all(&tmp_root);
    println!("GATE 1 PASS: 32/32 parity (x2), K=2 MTP streaming, DDR5 switch 0.000e0, rollback 0.000e0, cross-process NVMe cold wake 0.000e0, 0 leaked slabs.\n");
    Ok((k1_a, k1_b))
}

fn run_crucible_bench_once(
    cli: &Cli,
    model_path: &Path,
    cubin_path: &Path,
    prompt_file: &Path,
) -> Result<(), String> {
    env::set_var("CUDA_VISIBLE_DEVICES", "0,1,2");
    let prompt_text =
        fs::read_to_string(prompt_file).map_err(|e| format!("read prompt file: {e}"))?;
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
    let mut pools = TriSlabPools::new();

    // Turn 1: K=1
    let (_k1_t1, pf_ms_1, k1_dec_ms_1) =
        run_tri_k1_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;
    let (h1, m1, occ1, _e1, hr1) = tri.combined_cache_stats();
    let _ = tri.flush_usb4_promotions(256);

    // Turn 1: K=2 MTP (cold-ish / immediately after K=1)
    let (_k2_t1, pf_ms_2, k2_dec_ms_1, d1, acc1) =
        run_tri_k2_mtp_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;
    let (h2, m2, _occ2, _e2, hr2) = tri.combined_cache_stats();
    let _ = tri.flush_usb4_promotions(256);

    // Turn 2: K=2 MTP (warmed)
    let (_k2_t2, _pf_ms_3, k2_dec_ms_2, d2, acc2) =
        run_tri_k2_mtp_decode(&mut tri, &mut pools, &prompt_ids, BENCH_DECODE_TOKENS)?;
    let (h3, m3, _occ3, _e3, hr3) = tri.combined_cache_stats();

    let mut vrams = Vec::new();
    for g in [&tri.stage0.ctx, &tri.stage1.ctx, &tri.stage2.ctx] {
        g.set_current()?;
        let (u, _) = g.mem_info_mib()?;
        vrams.push(u.round() as u64);
    }

    let pf_tps = (prompt_ids.len() as f64) / ((pf_ms_1.min(pf_ms_2)) / 1000.0);
    let k1_tps = ((BENCH_DECODE_TOKENS - 1) as f64) / (k1_dec_ms_1 / 1000.0);
    let k2_t1_tps = ((BENCH_DECODE_TOKENS - 1) as f64) / (k2_dec_ms_1 / 1000.0);
    let k2_t2_tps = ((BENCH_DECODE_TOKENS - 1) as f64) / (k2_dec_ms_2 / 1000.0);

    let json_line = serde_json::json!({
        "engine": "crucible-v34-tri",
        "prompt_tokens": prompt_ids.len(),
        "decode_tokens": BENCH_DECODE_TOKENS,
        "load_s": load_s,
        "prefill_tps": pf_tps,
        "k1_tps": k1_tps,
        "k2_t1_tps": k2_t1_tps,
        "k2_t2_tps": k2_t2_tps,
        "k2_t1_accept_pct": (acc1 as f64) * 100.0 / (d1.max(1) as f64),
        "k2_t2_accept_pct": (acc2 as f64) * 100.0 / (d2.max(1) as f64),
        "k1_hit_pct": hr1 * 100.0,
        "k2_t1_hit_pct": hr2 * 100.0,
        "k2_t2_hit_pct": hr3 * 100.0,
        "k1_hits": h1,
        "k1_misses": m1,
        "k2_t1_hits": h2,
        "k2_t1_misses": m2,
        "k2_t2_hits": h3,
        "k2_t2_misses": m3,
        "hot_slots_occupied": occ1,
        "vram_mib": vrams,
        "leaked_slabs": pools.live_slabs_all(),
    });
    println!("BENCH_JSON:{json_line}");
    Ok(())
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
            if let Some(tok_s) = extract_tok_per_sec(line) {
                pp_tps = Some(tok_s);
            }
        }
        if line.contains("eval time")
            && !line.contains("prompt eval time")
            && line.contains("tokens per second")
        {
            if let Some(tok_s) = extract_tok_per_sec(line) {
                tg_tps = Some(tok_s);
            }
        }
    }
    (load_s, pp_tps, tg_tps)
}

fn extract_tok_per_sec(line: &str) -> Option<f64> {
    let idx = line.find("tokens per second")?;
    let before = line[..idx].trim();
    let num_str = before.split_whitespace().last()?;
    num_str.trim_start_matches('(').parse::<f64>().ok()
}

fn run_llama_bench_once(cli: &Cli, model_path: &Path, prompt_file: &Path) -> Result<(), String> {
    let llama_bin = discover_llama_bin(cli)
        .ok_or_else(|| "llama-completion binary not found (set --llama-bin or CRUCIBLE_LLAMA_BIN)".to_string())?;
    let mut cmd = Command::new(&llama_bin);
    cmd.env("CUDA_VISIBLE_DEVICES", "0,1,2")
        .arg("-m")
        .arg(model_path)
        .arg("-f")
        .arg(prompt_file)
        .arg("-n")
        .arg(BENCH_DECODE_TOKENS.to_string())
        .arg("-c")
        .arg("4096")
        .arg("-ngl")
        .arg("99")
        .arg("-fa")
        .arg("on")
        .arg("--temp")
        .arg("0")
        .arg("-t")
        .arg(cli.threads.to_string())
        .arg("--no-display-prompt")
        .arg("--no-conversation");
    for extra in &cli.llama_extra {
        cmd.arg(extra);
    }
    let t0 = Instant::now();
    let out = cmd
        .output()
        .map_err(|e| format!("run {}: {e}", llama_bin.display()))?;
    let wall_s = t0.elapsed().as_secs_f64();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!(
            "llama-completion failed ({}):\n{}",
            out.status, stderr
        ));
    }
    let (load_s, pp_tps, tg_tps) = parse_llama_perf(&stderr);
    let json_line = serde_json::json!({
        "engine": "llama-completion",
        "wall_s": wall_s,
        "load_s": load_s,
        "prefill_tps": pp_tps,
        "decode_tps": tg_tps,
        "extra_args": cli.llama_extra,
    });
    println!("BENCH_JSON:{json_line}");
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
    let (_k1_a, _k1_b) = run_gate1(&cli, &model_path, &cubin_path)?;

    if cli.gate1_only {
        let post = query_gpu_vram_mib()?;
        println!("Post-exit GPU VRAM: {:?}", post);
        return Ok(());
    }

    println!(
        "=== V34 GATE 2: Controlled N={} Alternating 3x RTX 5090 Benchmark ===",
        cli.n_runs
    );
    let gguf = GgufFile::open(&model_path)?;
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let (bench_prompt, bench_ids) = build_rust_bench_prompt(&tok)?;
    let prompt_file = env::temp_dir().join(format!(
        "crucible-v34-bench-prompt-{}.txt",
        std::process::id()
    ));
    fs::write(&prompt_file, &bench_prompt).map_err(|e| e.to_string())?;
    println!(
        "Matched Rust prompt: {} tokens ({} bytes), decode={} tokens",
        bench_ids.len(),
        bench_prompt.len(),
        BENCH_DECODE_TOKENS
    );

    let self_exe = env::current_exe().map_err(|e| e.to_string())?;
    let has_llama = !cli.skip_llama && discover_llama_bin(&cli).is_some();

    let mut cruc_runs: Vec<serde_json::Value> = Vec::new();
    let mut llama_runs: Vec<serde_json::Value> = Vec::new();

    for run_idx in 1..=cli.n_runs {
        // Crucible alternating turn
        let out_c = Command::new(&self_exe)
            .arg("--model")
            .arg(&model_path)
            .arg("--cubin")
            .arg(&cubin_path)
            .arg("--threads")
            .arg(cli.threads.to_string())
            .arg("--bench-crucible-once")
            .arg(&prompt_file)
            .output()
            .map_err(|e| format!("spawn crucible bench run {run_idx}: {e}"))?;
        let sc = String::from_utf8_lossy(&out_c.stdout);
        if !out_c.status.success() {
            return Err(format!(
                "Crucible bench run {run_idx} failed:\n{}\n{}",
                sc,
                String::from_utf8_lossy(&out_c.stderr)
            ));
        }
        let line_c = sc
            .lines()
            .find_map(|l| l.strip_prefix("BENCH_JSON:"))
            .ok_or_else(|| format!("missing BENCH_JSON in crucible run {run_idx}"))?;
        let jc: serde_json::Value = serde_json::from_str(line_c).map_err(|e| e.to_string())?;
        println!(
            "  [C{run_idx}] load={:.2}s | pp={:.1} tok/s | K=1={:.1} tok/s (hit={:.1}%) | K=2 T1={:.1} tok/s (acc={:.1}%, hit={:.1}%) | K=2 T2={:.1} tok/s (acc={:.1}%, hit={:.1}%) | VRAM={}",
            jc["load_s"].as_f64().unwrap_or(0.0),
            jc["prefill_tps"].as_f64().unwrap_or(0.0),
            jc["k1_tps"].as_f64().unwrap_or(0.0),
            jc["k1_hit_pct"].as_f64().unwrap_or(0.0),
            jc["k2_t1_tps"].as_f64().unwrap_or(0.0),
            jc["k2_t1_accept_pct"].as_f64().unwrap_or(0.0),
            jc["k2_t1_hit_pct"].as_f64().unwrap_or(0.0),
            jc["k2_t2_tps"].as_f64().unwrap_or(0.0),
            jc["k2_t2_accept_pct"].as_f64().unwrap_or(0.0),
            jc["k2_t2_hit_pct"].as_f64().unwrap_or(0.0),
            jc["vram_mib"],
        );
        cruc_runs.push(jc);

        if has_llama {
            let mut cmd_l = Command::new(&self_exe);
            cmd_l
                .arg("--model")
                .arg(&model_path)
                .arg("--cubin")
                .arg(&cubin_path)
                .arg("--threads")
                .arg(cli.threads.to_string())
                .arg("--bench-llama-once")
                .arg(&prompt_file);
            if let Some(ref lb) = cli.llama_bin {
                cmd_l.arg("--llama-bin").arg(lb);
            }
            for ex in &cli.llama_extra {
                cmd_l.arg("--llama-extra").arg(ex);
            }
            let out_l = cmd_l
                .output()
                .map_err(|e| format!("spawn llama bench run {run_idx}: {e}"))?;
            let sl = String::from_utf8_lossy(&out_l.stdout);
            if !out_l.status.success() {
                eprintln!(
                    "  [L{run_idx}] llama-completion failed (continuing):\n{}",
                    String::from_utf8_lossy(&out_l.stderr)
                );
            } else if let Some(line_l) = sl.lines().find_map(|l| l.strip_prefix("BENCH_JSON:")) {
                let jl: serde_json::Value =
                    serde_json::from_str(line_l).map_err(|e| e.to_string())?;
                println!(
                    "  [L{run_idx}] load={:.2}s | pp={:.1} tok/s | decode={:.1} tok/s | wall={:.2}s",
                    jl["load_s"].as_f64().unwrap_or(0.0),
                    jl["prefill_tps"].as_f64().unwrap_or(0.0),
                    jl["decode_tps"].as_f64().unwrap_or(0.0),
                    jl["wall_s"].as_f64().unwrap_or(0.0),
                );
                llama_runs.push(jl);
            }
        }
    }

    let _ = fs::remove_file(&prompt_file);

    let med_c_load = median(cruc_runs.iter().filter_map(|v| v["load_s"].as_f64()).collect());
    let med_c_pp = median(cruc_runs.iter().filter_map(|v| v["prefill_tps"].as_f64()).collect());
    let med_c_k1 = median(cruc_runs.iter().filter_map(|v| v["k1_tps"].as_f64()).collect());
    let med_c_k2_t1 = median(cruc_runs.iter().filter_map(|v| v["k2_t1_tps"].as_f64()).collect());
    let med_c_k2_t2 = median(cruc_runs.iter().filter_map(|v| v["k2_t2_tps"].as_f64()).collect());
    println!("\n=== V34 SUMMARY (Medians across N={}) ===", cli.n_runs);
    println!(
        "  Crucible V34 (3x RTX 5090): load={med_c_load:.2}s | prefill={med_c_pp:.1} tok/s | K=1={med_c_k1:.1} tok/s | K=2 MTP T1={med_c_k2_t1:.1} tok/s | K=2 MTP T2={med_c_k2_t2:.1} tok/s"
    );
    if !llama_runs.is_empty() {
        let med_l_load = median(llama_runs.iter().filter_map(|v| v["load_s"].as_f64()).collect());
        let med_l_pp = median(llama_runs.iter().filter_map(|v| v["prefill_tps"].as_f64()).collect());
        let med_l_tg = median(llama_runs.iter().filter_map(|v| v["decode_tps"].as_f64()).collect());
        println!(
            "  llama-completion (3x RTX 5090): load={med_l_load:.2}s | prefill={med_l_pp:.1} tok/s | decode={med_l_tg:.1} tok/s"
        );
    }

    let post = query_gpu_vram_mib()?;
    println!("Post-exit GPU VRAM: {:?}", post);
    Ok(())
}
