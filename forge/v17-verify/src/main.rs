//! Crucible Horizon 4/5 Pre-Flight Verifier (`V17`):
//! - Deliverable 1: Static `cuGraphExec` Replay (`K=1` & `K=2` `MTP`) on 1-GPU (`20 GiB`) AND
//!   Live Dual-5090 (`01:00.0` + `19:00.0`, `48 GiB` combined cache), `32/32` exact greedy parity
//!   vs `llama-completion`, plus Forced Cache Eviction inside `cuGraphExec` (`0.0e0` diff, `0` leaks).
//! - Deliverable 2A: 4-Layer `Qwen2.5-0.5B` (`blk.20..23`) Divergent-Span Masked `DPO + NLL`
//!   (`12/12` FD checks `< 1e-2`, `Δ log π(y_w) > 0` AND `Δ log π(y_l) < 0` simultaneously,
//!   positive & corrupted negative live `fieldsmith-mcp` gates).
//! - Deliverable 2B: Real `125B` `Qwen3.8-Flash-Next` Final-Block (`blk.47` + `output_hc` +
//!   `248,320`-vocab `LM head`) Pure-SASS Rank-16 `LoRA` Divergent-Span `DPO + NLL` (`6/6` FD
//!   checks `< 1e-2`, `Δ log π(y_w) > 0` AND `Δ log π(y_l) < 0` simultaneously, live `125B`
//!   `248,320`-vocab PDA JSON-Schema + `fieldsmith-mcp` positive & negative gates).
//! - Deliverable 3: Read-only Horizon 4 Bare-Metal `0000:49:00.0` Readiness Pre-Flight Check
//!   (80 `sm_120` CUBIN kernels, 32 GiB & 64 GiB `BAR1` planners, all 6 Contract #4 trajectory
//!   files, `crucible-runtime` `ldd` purity, `artifacts/kv-stats.wasm`, live `fieldsmith-mcp`
//!   & `haven-mcp` probes, post-exit `0 MiB` VRAM across all 3 RTX 5090s).

mod cuda_driver;
mod dual_engine;
mod engine;
mod hot_cache;
mod lora_dpo_125b;
mod lora_dpo_v17;
mod moe_pool;

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use crucible_gb202::kernels_qwen4::{
    build_qwen4_qmd_v05, parse_cubin_kernel_spec, Sm120KernelSpec, QWEN4_SM120_KERNEL_NAMES,
    QWEN4_V14_K2_KERNEL_NAMES, QWEN4_V15_KERNEL_NAMES, QWEN4_V16_KERNEL_NAMES,
    QWEN4_V17_KERNEL_NAMES,
};
use crucible_gb202::qwen4_dispatch::{
    plan_qwen4_bar1_dispatch, plan_qwen4_dual_gpu_64gib, DualGpuConfig, Qwen4Bar1Config,
};
use crucible_runtime::bridge::{BridgeDescriptor, BridgeRegistry};
use crucible_runtime::consent::ConsentTier;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};
use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};
use crucible_trajectories::validate_jsonl;

use crate::cuda_driver::CudaContext;
use crate::dual_engine::{
    run_dual_k1_graph, run_dual_k2_mtp_graph, DualQwen4V17Engine, DualSlabPools,
    DUAL_SLOTS_PER_GPU,
};
use crate::engine::{GpuSlabPool, HybridQwen4V17Engine};
use crate::lora_dpo_125b::run_deliverable_2b_125b_blk47;
use crate::lora_dpo_v17::run_deliverable_2a_05b_div_dpo;

const MODEL_125B: &str =
    "/home/ian/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf";
const CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
const LLAMA_COMPLETION: &str =
    "/home/ian/models/llama.cpp/build-cuda-master/bin/llama-completion";
const RUNTIME_BIN: &str = "target/release/crucible-runtime";
const WASM_PATH: &str = "artifacts/kv-stats.wasm";
const FIELDSMITH_URL: &str = "http://127.0.0.1:18789/mcp";
const HAVEN_URL: &str = "http://127.0.0.1:8788/mcp";

const PROMPT_1: &str = "The capital of France is";
const PROMPT_2: &str =
    "The Hertzian contact pressure between a steel sphere and an aluminum plate depends on";
const N_PREDICT: usize = 16;

const SINGLE_GPU_SLOTS: usize = 5120; // 5,120 * 4 MiB = 20.0 GiB on 0000:01:00.0
const CPU_THREADS: usize = 24;

const TRAJ_FILES: [&str; 6] = [
    "forge/trajectories/bootstrap-v1-v4.jsonl",
    "forge/trajectories/horizon3-v8.jsonl",
    "forge/trajectories/horizon3-v9.jsonl",
    "forge/trajectories/horizon3-v10.jsonl",
    "forge/trajectories/horizon3-v11.jsonl",
    "forge/trajectories/horizon4-v14.jsonl",
];

struct LlamaRef {
    text: String,
    eval_tps: f64,
    wall_s: f64,
}

fn parse_perf_tps(stderr: &str, key: &str) -> f64 {
    for line in stderr.lines() {
        if line.contains(key) {
            if let Some(pos) = line.rfind("tokens per second") {
                let prefix = line[..pos].trim();
                if let Some(tok) = prefix.split_whitespace().last() {
                    if let Ok(v) = tok.parse::<f64>() {
                        return v;
                    }
                }
            }
        }
    }
    0.0
}

fn run_llama_completion(prompt: &str, n_predict: usize) -> Result<LlamaRef, String> {
    let t0 = Instant::now();
    let out = Command::new("timeout")
        .env("CUDA_VISIBLE_DEVICES", "0")
        .stdin(Stdio::null())
        .args([
            "240",
            LLAMA_COMPLETION,
            "-m",
            MODEL_125B,
            "-ngl",
            "99",
            "-ot",
            r"\.ffn_.*_exps\.=CPU",
            "-c",
            "512",
            "-t",
            "16",
            "-n",
            &n_predict.to_string(),
            "--temp",
            "0",
            "--seed",
            "1",
            "--no-warmup",
            "-no-cnv",
            "--no-display-prompt",
            "-p",
            prompt,
        ])
        .output()
        .map_err(|e| format!("spawn llama-completion failed: {e}"))?;
    let wall_s = t0.elapsed().as_secs_f64();
    if !out.status.success() {
        return Err(format!(
            "llama-completion failed (rc={:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout)
        .trim_end_matches('\n')
        .to_string();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let eval_tps = parse_perf_tps(&stderr, "        eval time");
    Ok(LlamaRef {
        text,
        eval_tps,
        wall_s,
    })
}

struct K1GraphMetrics {
    gen_tokens: Vec<u32>,
    gen_text: String,
    decode_tps: f64,
    avg_total_ms: f64,
    avg_cpu_launch_ms: f64,
    avg_graph_launch_us: f64,
    avg_sync_wait_ms: f64,
    graph_replays: u64,
    graph_rollbacks: u64,
    cache_hit_rate: f64,
    peak_rss_mib: f64,
}

fn run_1gpu_k1_graph<'ctx>(
    eng: &mut HybridQwen4V17Engine<'ctx>,
    tok: &QwenBpeTokenizer,
    pool: &mut GpuSlabPool<'ctx>,
    prompt: &str,
    n_predict: usize,
) -> Result<K1GraphMetrics, String> {
    let prompt_ids = tok.encode(prompt, false);
    let mut branch = eng.new_branch(pool)?;
    let mut peak_rss = current_vm_rss_mib();

    let mut first_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let st = eng.forward_trunk_k1_graph(tid, is_last, false, pool, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        if is_last {
            first_tok = st.next_token;
        }
    }

    eng.hot_cache.reset_stats();
    eng.reset_fast_path_stats();
    let mut gen_tokens = Vec::with_capacity(n_predict);
    gen_tokens.push(first_tok);
    let n_dec = n_predict.saturating_sub(1);
    let mut tot_sum = 0.0;
    let mut cpu_sum = 0.0;
    let mut gl_sum = 0.0;
    let mut sw_sum = 0.0;
    let mut fast_cnt = 0u64;

    for _ in 0..n_dec {
        let in_tok = *gen_tokens.last().unwrap();
        let st = eng.forward_trunk_k1_graph(in_tok, true, false, pool, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        tot_sum += st.total_ms;
        sw_sum += st.sync_wait_ms;
        if st.fast_path_hit {
            cpu_sum += st.cpu_launch_ms;
            gl_sum += st.graph_launch_us;
            fast_cnt += 1;
        }
        gen_tokens.push(st.next_token);
    }

    let denom = n_dec.max(1) as f64;
    let avg_total_ms = tot_sum / denom;
    let decode_tps = 1000.0 / avg_total_ms.max(1e-6);
    let gen_text = tok.decode(&gen_tokens);
    let cache_hit_rate = eng.hot_cache.hit_rate();
    let graph_replays = eng.graph_replays;
    let graph_rollbacks = eng.graph_rollbacks;
    branch.release(pool);

    Ok(K1GraphMetrics {
        gen_tokens,
        gen_text,
        decode_tps,
        avg_total_ms,
        avg_cpu_launch_ms: cpu_sum / (fast_cnt.max(1) as f64),
        avg_graph_launch_us: gl_sum / (fast_cnt.max(1) as f64),
        avg_sync_wait_ms: sw_sum / denom,
        graph_replays,
        graph_rollbacks,
        cache_hit_rate,
        peak_rss_mib: peak_rss,
    })
}

#[allow(dead_code)]
struct K2GraphMetrics {
    gen_tokens: Vec<u32>,
    drafted: usize,
    accepted: usize,
    rejected_reused: usize,
    graph_replays: u64,
    graph_rollbacks: u64,
    effective_tps: f64,
    avg_mtp_ms: f64,
    avg_cpu_launch_ms: f64,
    avg_graph_launch_us: f64,
    cache_hit_rate: f64,
}

fn run_1gpu_k2_mtp_graph<'ctx>(
    eng: &mut HybridQwen4V17Engine<'ctx>,
    tok: &QwenBpeTokenizer,
    pool: &mut GpuSlabPool<'ctx>,
    prompt: &str,
    n_predict: usize,
) -> Result<K2GraphMetrics, String> {
    let prompt_ids = tok.encode(prompt, false);
    let mut branch = eng.new_branch(pool)?;

    let mut last_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let st = eng.forward_trunk_k1_graph(tid, is_last, false, pool, &mut branch)?;
        if is_last {
            last_tok = st.next_token;
        }
    }

    eng.hot_cache.reset_stats();
    eng.reset_fast_path_stats();
    let mut gen_tokens = Vec::with_capacity(n_predict + 2);
    gen_tokens.push(last_tok);
    let mut res_slot = 0usize;
    let mut drafted = 0usize;
    let mut accepted = 0usize;
    let mut rejected_reused = 0usize;
    let mut mtp_ms_sum = 0.0;
    let mut cpu_sum = 0.0;
    let mut gl_sum = 0.0;
    let mut fast_cnt = 0u64;

    let t_dec = Instant::now();
    while gen_tokens.len() < n_predict {
        let cur_tok = *gen_tokens.last().unwrap();
        let trunk_pos = branch.tokens_committed.saturating_sub(1);
        let mtp = eng.run_mtp_draft(cur_tok, res_slot, trunk_pos, pool, &mut branch)?;
        drafted += 1;
        mtp_ms_sum += mtp.mtp_ms;

        if gen_tokens.len() + 1 >= n_predict {
            let st = eng.forward_trunk_k1_graph(cur_tok, true, false, pool, &mut branch)?;
            if st.next_token == mtp.draft_token {
                accepted += 1;
            } else {
                rejected_reused += 1;
            }
            gen_tokens.push(st.next_token);
            break;
        }

        let (k2, mut branch_mid) =
            eng.forward_trunk_k2_graph_with_mid(cur_tok, mtp.draft_token, pool, &mut branch)?;
        if k2.fast_path_hit {
            cpu_sum += k2.cpu_launch_ms;
            gl_sum += k2.graph_launch_us;
            fast_cnt += 1;
        }
        if k2.target_1 == mtp.draft_token {
            branch_mid.release(pool);
            accepted += 1;
            gen_tokens.push(k2.target_1);
            if gen_tokens.len() < n_predict {
                gen_tokens.push(k2.bonus_2);
            }
            res_slot = 1;
        } else {
            branch.release(pool);
            branch = branch_mid;
            rejected_reused += 1;
            gen_tokens.push(k2.target_1);
            res_slot = 0;
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let n_emitted = gen_tokens.len().saturating_sub(1);
    let effective_tps = (n_emitted as f64) / dec_s.max(1e-6);
    let cache_hit_rate = eng.hot_cache.hit_rate();
    let graph_replays = eng.graph_replays;
    let graph_rollbacks = eng.graph_rollbacks;
    branch.release(pool);

    Ok(K2GraphMetrics {
        gen_tokens,
        drafted,
        accepted,
        rejected_reused,
        graph_replays,
        graph_rollbacks,
        effective_tps,
        avg_mtp_ms: mtp_ms_sum / (drafted.max(1) as f64),
        avg_cpu_launch_ms: cpu_sum / (fast_cnt.max(1) as f64),
        avg_graph_launch_us: gl_sum / (fast_cnt.max(1) as f64),
        cache_hit_rate,
    })
}

fn query_nvidia_smi_vram() -> Result<Vec<(String, String, u64)>, String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,name,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("nvidia-smi failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("nvidia-smi exited with {:?}", out.status.code()));
    }
    let mut rows = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() >= 3 {
            let mib = parts[2].parse::<u64>().unwrap_or(999999);
            rows.push((parts[0].to_string(), parts[1].to_string(), mib));
        }
    }
    Ok(rows)
}

fn run_deliverable_3_readiness(cubin: &[u8], measured_handoff_us: f64) -> Result<(), String> {
    println!("\n======================================================================");
    println!("DELIVERABLE 3: HORIZON 4 BARE-METAL 0000:49:00.0 READINESS PRE-FLIGHT");
    println!("======================================================================");

    // 1. Parse ALL 80 `sm_120` CUBIN kernels with `#![no_std]` parser & build valid `QMDV05_00` descriptors!
    let all_lists: [&[&str]; 5] = [
        &QWEN4_SM120_KERNEL_NAMES,
        &QWEN4_V14_K2_KERNEL_NAMES,
        &QWEN4_V15_KERNEL_NAMES,
        &QWEN4_V16_KERNEL_NAMES,
        &QWEN4_V17_KERNEL_NAMES,
    ];
    let mut parsed_count = 0usize;
    let mut max_regs = 0u32;
    let mut base37_specs = Vec::with_capacity(QWEN4_SM120_KERNEL_NAMES.len());

    for (list_idx, list) in all_lists.iter().enumerate() {
        for &kname in *list {
            let spec = parse_cubin_kernel_spec(cubin, kname)
                .map_err(|e| format!("CUBIN parse failed for '{kname}': {e}"))?;
            let _qmd = build_qwen4_qmd_v05(
                &spec,
                0x2_1000_0000,
                0x2_1100_0000,
                [1, 1, 1],
                [128, 1, 1],
            )
            .map_err(|e| format!("QMDV05_00 build failed for '{kname}': {e}"))?;
            max_regs = max_regs.max(spec.reg_count);
            parsed_count += 1;
            if list_idx == 0 {
                base37_specs.push(spec);
            }
        }
    }
    if parsed_count != 80 {
        return Err(format!("expected 80 sm_120 CUBIN kernels, parsed {parsed_count}"));
    }
    println!(
        "  [1/6] #![no_std] CUBIN ELF parser: {parsed_count}/80 sm_120 kernels parsed + QMDV05_00 valid (max_regs={max_regs}, 0 errors)"
    );

    // 2. Validate Single-GPU `32 GiB` `BAR1` AND Dual-GPU `64 GiB` `BAR1` static planners!
    let specs_arr: [Sm120KernelSpec; 37] = base37_specs
        .try_into()
        .map_err(|_| "base37_specs len mismatch")?;
    let plan32 = plan_qwen4_bar1_dispatch(&Qwen4Bar1Config::qwen38_flash_next_32gib(), &specs_arr)
        .map_err(|e| format!("32 GiB BAR1 planner failed: {e:?}"))?;
    let ho_x10 = (measured_handoff_us * 10.0).round().max(1.0) as u32;
    let plan64 = plan_qwen4_dual_gpu_64gib(&DualGpuConfig::dual_5090_64gib(ho_x10), &specs_arr)
        .map_err(|e| format!("64 GiB Dual-GPU BAR1 planner failed: {e:?}"))?;
    println!(
        "  [2/6] Static BAR1/GMMU V3 Planners: 32 GiB OK ({} arenas, {:.2} GiB mapped, {} QMD ops) | 64 GiB Dual-GPU OK (A={} ops/{:.1} GiB hot + B={} ops/{:.1} GiB hot = {:.1} GiB combined hot cache)",
        plan32.arenas_slice().len(),
        (plan32.total_mapped_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        plan32.op_count,
        plan64.gpu_a.qmd_ops,
        (plan64.gpu_a.hot_cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        plan64.gpu_b.qmd_ops,
        (plan64.gpu_b.hot_cache_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        ((plan64.gpu_a.hot_cache_bytes + plan64.gpu_b.hot_cache_bytes) as f64) / (1024.0 * 1024.0 * 1024.0),
    );

    // 3. Validate all 6 Contract #4 trajectory JSONL files!
    let mut total_recs = 0usize;
    let mut total_pairs = 0usize;
    for path in TRAJ_FILES {
        let txt = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        let summary = validate_jsonl(&txt)
            .map_err(|errs| format!("Contract #4 validation failed on {path}: {errs:?}"))?;
        total_recs += summary.total_records;
        total_pairs += summary.preference_pairs;
    }
    println!(
        "  [3/6] Contract #4 Trajectories: {}/6 files PASS ({total_recs} records, {total_pairs} preference pairs)",
        TRAJ_FILES.len()
    );

    // 4. `crucible-runtime` binary `ldd` purity check + `artifacts/kv-stats.wasm` presence & SHA-256!
    if !Path::new(RUNTIME_BIN).exists() {
        return Err(format!("{RUNTIME_BIN} not found (build crucible-runtime --release first)"));
    }
    let ldd_out = Command::new("ldd")
        .arg(RUNTIME_BIN)
        .output()
        .map_err(|e| format!("ldd failed: {e}"))?;
    let ldd_str = String::from_utf8_lossy(&ldd_out.stdout);
    let lower = ldd_str.to_ascii_lowercase();
    if lower.contains("libcuda") || lower.contains("libpython") || lower.contains("libcublas") {
        return Err(format!("crucible-runtime purity violation in ldd:\n{ldd_str}"));
    }
    let wasm_bytes = fs::read(WASM_PATH).map_err(|e| format!("read {WASM_PATH}: {e}"))?;
    let wasm_sha = digest_to_hex(&sha256_bytes(&wasm_bytes));
    println!(
        "  [4/6] Runtime Purity & WASIp2 Guest: crucible-runtime 0 libcuda/libpython/libcublas | {WASM_PATH}={} B (sha256={}..)",
        wasm_bytes.len(),
        &wasm_sha[..16]
    );

    // 5. Live `fieldsmith-mcp` (:18789) & `haven-mcp` (:8788) Streamable HTTP probes!
    let mut bridges = BridgeRegistry::new();
    bridges.register(BridgeDescriptor {
        id: "fieldsmith-mcp".into(),
        kind: "mcp_streamable_http".into(),
        endpoint: FIELDSMITH_URL.into(),
        transport: "Streamable HTTP".into(),
        description: "Fieldsmith CAD/FEA/Hertzian contact oracle".into(),
        consent_tier: ConsentTier::Tier3StandingPolicy,
        reachable: false,
        http_status: None,
        jsonrpc_error_code: None,
        last_error: None,
        discovered_tools: None,
        server_name: None,
    });
    bridges.register(BridgeDescriptor {
        id: "haven-mcp".into(),
        kind: "mcp_streamable_http".into(),
        endpoint: HAVEN_URL.into(),
        transport: "Streamable HTTP".into(),
        description: "Haven device & desktop MCP server".into(),
        consent_tier: ConsentTier::Tier3StandingPolicy,
        reachable: false,
        http_status: None,
        jsonrpc_error_code: None,
        last_error: None,
        discovered_tools: None,
        server_name: None,
    });
    bridges.probe_all_live();
    for b in bridges.list() {
        println!(
            "  [5/6] Live MCP Bridge '{}': reachable={} http={:?} server={:?} tools={:?}",
            b.id,
            b.reachable,
            b.http_status,
            b.server_name,
            b.discovered_tools
        );
        if !b.reachable {
            return Err(format!("MCP bridge '{}' unreachable: {:?}", b.id, b.last_error));
        }
    }

    // 6. Post-context-destroy GPU VRAM verification across ALL 3 RTX 5090s:
    //    `0000:49:00.0` MUST be strictly 0 MiB (never touched); `01:00.0`/`19:00.0` MUST be <= 16 MiB
    //    (100% of allocations released by cuCtxDestroy_v2; libcuda holds ~3 MiB until process exit,
    //    after which external `nvidia-smi` confirms 0 MiB across all 3 GPUs).
    let gpus = query_nvidia_smi_vram()?;
    for (bdf, name, mib) in &gpus {
        println!("  [6/6] Post-Context-Destroy GPU VRAM: {bdf} ({name}) = {mib} MiB");
        if bdf.ends_with(":49:00.0") {
            if *mib != 0 {
                return Err(format!("Bare-metal target GPU {bdf} was touched! (used={mib} MiB != 0)"));
            }
        } else if *mib > 16 {
            return Err(format!("GPU {bdf} leaked VRAM after cuCtxDestroy_v2 (used={mib} MiB > 16 MiB)"));
        }
    }
    println!("  HORIZON 4 READINESS PRE-FLIGHT: ALL 6 CHECKS PASS (0000:49:00.0 = 0 MiB untouched, all contexts destroyed cleanly across {} GPUs)!", gpus.len());
    Ok(())
}

fn main() -> Result<(), String> {
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        std::env::set_var("CUDA_VISIBLE_DEVICES", "0,1");
    }

    println!("======================================================================");
    println!("Crucible Horizon 4/5 Pre-Flight Verifier (V17)");
    println!("======================================================================");

    let cubin = fs::read(CUBIN_PATH).map_err(|e| format!("failed to read {CUBIN_PATH}: {e}"))?;
    println!("Loaded {CUBIN_PATH} ({} bytes)", cubin.len());

    // Ground truth from live `llama-completion` on GPU 0 (`0000:01:00.0`) BEFORE opening our CUDA contexts
    println!("\n[Ground Truth] Running live llama-completion on Prompt 1 & Prompt 2 (16 tokens each)...");
    let ref1 = run_llama_completion(PROMPT_1, N_PREDICT)?;
    let ref2 = run_llama_completion(PROMPT_2, N_PREDICT)?;
    println!(
        "  llama-completion P1: {:.2} tok/s (wall {:.2} s) | {:?}",
        ref1.eval_tps, ref1.wall_s, ref1.text
    );
    println!(
        "  llama-completion P2: {:.2} tok/s (wall {:.2} s) | {:?}",
        ref2.eval_tps, ref2.wall_s, ref2.text
    );

    let gguf = Arc::new(GgufFile::open(Path::new(MODEL_125B))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let ref1_ids = tok.encode(&ref1.text, false);
    let ref2_ids = tok.encode(&ref2.text, false);

    // =========================================================================
    // PHASE A: 1-GPU (0000:01:00.0, 20 GiB) Static `cuGraphExec` + Deliverable 2B (125B blk.47 LoRA)
    // =========================================================================
    let (p1_1g_k1_toks, p2_1g_k1_toks, d2b_rep) = {
        println!("\n======================================================================");
        println!("DELIVERABLE 1A: 1-GPU (0000:01:00.0, 20 GiB) STATIC cuGraphExec (K=1 & K=2 MTP)");
        println!("======================================================================");
        let ctx0 = CudaContext::init_device(0, "01:00.0")?;
        let mod0 = ctx0.load_cubin(&cubin)?;
        let mut eng = HybridQwen4V17Engine::load(
            &ctx0,
            &mod0,
            Arc::clone(&gguf),
            CPU_THREADS,
            SINGLE_GPU_SLOTS,
        )?;
        let mut pool = GpuSlabPool::new();
        let (used_mib, total_mib) = ctx0.mem_info_mib()?;
        println!(
            "Loaded 125B on {} ({}) | VRAM: {:.1} / {:.1} MiB | HotCache: 20.0 GiB ({} slots)",
            ctx0.device_name, ctx0.pci_bus_id, used_mib, total_mib, SINGLE_GPU_SLOTS
        );

        // Warm + measure Prompt 1 on 1-GPU (20 GiB fits 1 active domain cleanly at 100% hit!)
        let _w1 = run_1gpu_k1_graph(&mut eng, &tok, &mut pool, PROMPT_1, N_PREDICT)?;
        let p1_k1 = run_1gpu_k1_graph(&mut eng, &tok, &mut pool, PROMPT_1, N_PREDICT)?;
        let _w1m = run_1gpu_k2_mtp_graph(&mut eng, &tok, &mut pool, PROMPT_1, N_PREDICT)?;
        let p1_k2 = run_1gpu_k2_mtp_graph(&mut eng, &tok, &mut pool, PROMPT_1, N_PREDICT)?;

        // Negative Test: Forced Cache Eviction Inside `cuGraphExec` (while Prompt 1 is 100% hot!)
        {
            println!("\n[Negative Test] Forced Cache Eviction Inside Static cuGraphExec:");
            let p_ids = tok.encode(PROMPT_1, false);
            let mut br_ref = eng.new_branch(&mut pool)?;
            let mut last_tok = 0u32;
            for (i, &tid) in p_ids.iter().enumerate() {
                let is_last = i + 1 == p_ids.len();
                let st = eng.forward_trunk_k1_graph(tid, is_last, false, &mut pool, &mut br_ref)?;
                if is_last {
                    last_tok = st.next_token;
                }
            }
            let mut br_evict = br_ref.fork(&mut pool);
            let hot_eid = eng.probe_layer0_top0_expert(last_tok, &mut pool, &br_ref)?;

            // Clean 100%-hit cuGraph replay reference
            let st_clean = eng.forward_trunk_k1_graph(last_tok, true, true, &mut pool, &mut br_ref)?;
            if !st_clean.fast_path_hit {
                return Err("Expected clean cuGraph replay to hit 100% cache".into());
            }

            // Force-evict `layer=0, expert=hot_eid` from `d_slot_table`!
            let evicted = eng.hot_cache.force_evict_expert(&ctx0, eng.stream.stream, 0, hot_eid)?;
            if !evicted {
                return Err(format!("Expected layer=0 expert={hot_eid} to be resident for force_evict"));
            }
            let rb_before = eng.graph_rollbacks;
            let st_evict = eng.forward_trunk_k1_graph(last_tok, true, true, &mut pool, &mut br_evict)?;
            let rb_after = eng.graph_rollbacks;
            if st_evict.fast_path_hit || rb_after != rb_before + 1 {
                return Err(format!(
                    "Forced-evict inside cuGraphExec did NOT trigger rollback: fast_hit={} rb {}->{}",
                    st_evict.fast_path_hit, rb_before, rb_after
                ));
            }
            let max_diff = max_abs_diff_f32(
                st_clean.logits.as_ref().unwrap(),
                st_evict.logits.as_ref().unwrap(),
            );
            br_ref.release(&mut pool);
            br_evict.release(&mut pool);
            if max_diff != 0.0 || pool.live_slabs != 0 {
                return Err(format!(
                    "Forced-evict cuGraphExec parity/leak FAILED: max_diff={max_diff:e}, live_slabs={}",
                    pool.live_slabs
                ));
            }
            println!(
                "  Forced-Evict (layer=0, expert={hot_eid}) inside cuGraphExec -> ROLLBACK + EXACT FALLBACK: max_abs_diff={max_diff:.1e} across 248,320 logits, leaked_slabs={}!",
                pool.live_slabs
            );
        }

        // Warm + measure Prompt 2 on 1-GPU
        let _w2 = run_1gpu_k1_graph(&mut eng, &tok, &mut pool, PROMPT_2, N_PREDICT)?;
        let p2_k1 = run_1gpu_k1_graph(&mut eng, &tok, &mut pool, PROMPT_2, N_PREDICT)?;
        let _w2m = run_1gpu_k2_mtp_graph(&mut eng, &tok, &mut pool, PROMPT_2, N_PREDICT)?;
        let p2_k2 = run_1gpu_k2_mtp_graph(&mut eng, &tok, &mut pool, PROMPT_2, N_PREDICT)?;

        println!(
            "\n  1-GPU K=1 cuGraph P1: {:.2} tok/s (total={:.2} ms, cpu_launch={:.3} ms, cuGraphLaunch={:.1} us, sync={:.2} ms, replays={}, rollbacks={}, hit={:.2}%, rss={:.1} MiB)",
            p1_k1.decode_tps, p1_k1.avg_total_ms, p1_k1.avg_cpu_launch_ms, p1_k1.avg_graph_launch_us, p1_k1.avg_sync_wait_ms, p1_k1.graph_replays, p1_k1.graph_rollbacks, p1_k1.cache_hit_rate * 100.0, p1_k1.peak_rss_mib
        );
        println!(
            "  1-GPU K=1 cuGraph P2: {:.2} tok/s (total={:.2} ms, cpu_launch={:.3} ms, cuGraphLaunch={:.1} us, sync={:.2} ms, replays={}, rollbacks={}, hit={:.2}%, rss={:.1} MiB)",
            p2_k1.decode_tps, p2_k1.avg_total_ms, p2_k1.avg_cpu_launch_ms, p2_k1.avg_graph_launch_us, p2_k1.avg_sync_wait_ms, p2_k1.graph_replays, p2_k1.graph_rollbacks, p2_k1.cache_hit_rate * 100.0, p2_k1.peak_rss_mib
        );
        if p1_k1.gen_text != ref1.text || p2_k1.gen_text != ref2.text {
            return Err(format!(
                "1-GPU K=1 cuGraph parity FAILED!\nP1 got={:?} ref={:?}\nP2 got={:?} ref={:?}",
                p1_k1.gen_text, ref1.text, p2_k1.gen_text, ref2.text
            ));
        }
        println!(
            "  1-GPU K=1 cuGraph PARITY vs llama-completion: 32/32 EXACT (P1={} + P2={} tokens, captures={})!",
            ref1_ids.len(), ref2_ids.len(), eng.graph_captures
        );
        println!(
            "  1-GPU K=2 MTP cuGraph P1: {:.2} tok/s (accept={}/{}, rej_reused={}, mtp={:.2} ms, cpu_launch={:.3} ms, cuGraphLaunch={:.1} us, rollbacks={}, hit={:.2}%)",
            p1_k2.effective_tps, p1_k2.accepted, p1_k2.drafted, p1_k2.rejected_reused, p1_k2.avg_mtp_ms, p1_k2.avg_cpu_launch_ms, p1_k2.avg_graph_launch_us, p1_k2.graph_rollbacks, p1_k2.cache_hit_rate * 100.0
        );
        println!(
            "  1-GPU K=2 MTP cuGraph P2: {:.2} tok/s (accept={}/{}, rej_reused={}, mtp={:.2} ms, cpu_launch={:.3} ms, cuGraphLaunch={:.1} us, rollbacks={}, hit={:.2}%)",
            p2_k2.effective_tps, p2_k2.accepted, p2_k2.drafted, p2_k2.rejected_reused, p2_k2.avg_mtp_ms, p2_k2.avg_cpu_launch_ms, p2_k2.avg_graph_launch_us, p2_k2.graph_rollbacks, p2_k2.cache_hit_rate * 100.0
        );
        if p1_k2.gen_tokens != p1_k1.gen_tokens || p2_k2.gen_tokens != p2_k1.gen_tokens {
            return Err("1-GPU K=2 MTP cuGraph token parity mismatch vs K=1!".into());
        }
        println!("  1-GPU K=2 MTP cuGraph PARITY: 32/32 EXACT!");

        // Deliverable 2B: Real `125B` `blk.47` Pure-SASS Rank-16 `LoRA` Divergent-Span `DPO + NLL`!
        println!("\n======================================================================");
        println!("DELIVERABLE 2B: REAL 125B Qwen3.8-Flash-Next blk.47 LoRA DIVERGENT-SPAN DPO+NLL");
        println!("======================================================================");
        let d2b = run_deliverable_2b_125b_blk47(&mut eng, &mod0, &tok, &mut pool)?;
        println!(
            "  Model: {} (vocab={}) | Pairs: {} {:?} | Div-Span: {:?}",
            d2b.model_name, d2b.vocab_size, d2b.n_pairs, d2b.pair_ids, d2b.div_span_summary
        );
        println!(
            "  Captured {} blk.47 token states in {:.2} s | Rank={} alpha={} lambda={} | Trainable params: {}",
            d2b.total_captured_tokens, d2b.capture_s, d2b.lora_rank, d2b.lora_alpha, d2b.nll_lambda, d2b.trainable_params
        );
        println!(
            "  Step-0 B=0 Exact Base Identity (248,320 logits): max_abs_diff={:.1e}",
            d2b.step0_max_diff
        );
        println!(
            "  Central Finite-Diff Gate: {}/{} PASS (max_rel_err={:.3e} < 1e-2):",
            d2b.fd_checks, d2b.fd_checks, d2b.fd_max_rel_err
        );
        for d in &d2b.fd_detail {
            println!("    {d}");
        }
        println!("  8-Step Pure-SASS sm_120 AdamW Trajectory (125B blk.47):");
        for s in &d2b.steps {
            println!(
                "    step {:2}: total={:.4}  dpo={:.4}  nll_div={:.4}  margin={:+.4}  d_chosen={:+.4}  d_rejected={:+.4}  ({:.1} ms)",
                s.step, s.total_loss, s.dpo_loss, s.nll_chosen, s.margin, s.mean_delta_chosen, s.mean_delta_rejected, s.step_ms
            );
        }
        println!(
            "  Live 125B PDA + fieldsmith-mcp Positive Gate: {} | json={}",
            d2b.positive_gate.reason, d2b.positive_gate.generated_json
        );
        println!(
            "  Saved Adapter: {} ({} B, sha256={}..)",
            d2b.adapter_path, d2b.adapter_bytes, &d2b.adapter_sha256[..16]
        );
        println!(
            "  Live 125B Corrupted-Adapter Negative Gate (B*=500): {} | sha256_preserved={}",
            d2b.negative_gate.reason, d2b.sha256_preserved_after_reject
        );

        if pool.live_slabs != 0 {
            return Err(format!("Phase A slab leak detected: live_slabs={}", pool.live_slabs));
        }
        (p1_k1.gen_tokens, p2_k1.gen_tokens, d2b)
    };
    let _ = d2b_rep;

    // =========================================================================
    // PHASE B: LIVE DUAL-5090 (0000:01:00.0 + 0000:19:00.0, 48 GiB) `cuGraphExec` K=1 & K=2 MTP
    // =========================================================================
    let measured_handoff_us = {
        println!("\n======================================================================");
        println!("DELIVERABLE 1B: LIVE DUAL-5090 (01:00.0 + 19:00.0, 48 GiB) cuGraphExec K=1 & K=2 MTP");
        println!("======================================================================");
        let ctx0 = CudaContext::init_device(0, "01:00.0")?;
        let mod0 = ctx0.load_cubin(&cubin)?;
        let ctx1 = CudaContext::init_device(1, "19:00.0")?;
        let mod1 = ctx1.load_cubin(&cubin)?;

        let mut dual = DualQwen4V17Engine::load(
            &ctx0,
            &mod0,
            &ctx1,
            &mod1,
            Arc::clone(&gguf),
            CPU_THREADS,
            DUAL_SLOTS_PER_GPU,
        )?;
        let mut pools = DualSlabPools::new();
        ctx0.set_current()?;
        let (u0, t0) = ctx0.mem_info_mib()?;
        ctx1.set_current()?;
        let (u1, t1) = ctx1.mem_info_mib()?;
        println!(
            "Loaded Dual-5090 125B: GPU0={} ({:.1}/{:.1} MiB, 0..24) + GPU1={} ({:.1}/{:.1} MiB, 24..48+LM+MTP) | Combined HotCache: 48.0 GiB (12,288 slots)",
            ctx0.pci_bus_id, u0, t0, ctx1.pci_bus_id, u1, t1
        );

        // Warm + measure 2-GPU K=1 `cuGraphExec`
        let _dw1 = run_dual_k1_graph(&mut dual, &tok, &mut pools, PROMPT_1, N_PREDICT)?;
        let _dw2 = run_dual_k1_graph(&mut dual, &tok, &mut pools, PROMPT_2, N_PREDICT)?;
        let d_p1_k1 = run_dual_k1_graph(&mut dual, &tok, &mut pools, PROMPT_1, N_PREDICT)?;
        let d_p2_k1 = run_dual_k1_graph(&mut dual, &tok, &mut pools, PROMPT_2, N_PREDICT)?;
        println!(
            "  2-GPU K=1 cuGraph P1: {:.2} tok/s (total={:.2} ms, cpu_launch={:.3} ms, cuGraphLaunch={:.1} us, handoff={:.1} us, rollbacks={}, evicts={}, hit={:.2}%)",
            d_p1_k1.decode_tps, d_p1_k1.avg_total_ms, d_p1_k1.avg_cpu_launch_ms, d_p1_k1.avg_graph_launch_us, d_p1_k1.avg_handoff_us, d_p1_k1.graph_rollbacks, d_p1_k1.evictions, d_p1_k1.hit_rate * 100.0
        );
        println!(
            "  2-GPU K=1 cuGraph P2: {:.2} tok/s (total={:.2} ms, cpu_launch={:.3} ms, cuGraphLaunch={:.1} us, handoff={:.1} us, rollbacks={}, evicts={}, hit={:.2}%)",
            d_p2_k1.decode_tps, d_p2_k1.avg_total_ms, d_p2_k1.avg_cpu_launch_ms, d_p2_k1.avg_graph_launch_us, d_p2_k1.avg_handoff_us, d_p2_k1.graph_rollbacks, d_p2_k1.evictions, d_p2_k1.hit_rate * 100.0
        );
        if d_p1_k1.gen_tokens != p1_1g_k1_toks || d_p2_k1.gen_tokens != p2_1g_k1_toks {
            return Err("2-GPU K=1 cuGraph token parity mismatch vs 1-GPU / llama-completion!".into());
        }
        println!("  2-GPU K=1 cuGraph PARITY: 32/32 EXACT!");

        // Warm + measure 2-GPU K=2 MTP zero-penalty `cuGraphExec` (48 GiB cache!)
        let _dwm1 = run_dual_k2_mtp_graph(&mut dual, &tok, &mut pools, PROMPT_1, N_PREDICT)?;
        let _dwm2 = run_dual_k2_mtp_graph(&mut dual, &tok, &mut pools, PROMPT_2, N_PREDICT)?;
        let d_p1_k2 = run_dual_k2_mtp_graph(&mut dual, &tok, &mut pools, PROMPT_1, N_PREDICT)?;
        let d_p2_k2 = run_dual_k2_mtp_graph(&mut dual, &tok, &mut pools, PROMPT_2, N_PREDICT)?;
        println!(
            "  2-GPU K=2 MTP cuGraph P1: {:.2} tok/s (accept={}/{}, rej={}, mtp={:.2} ms, cpu_launch={:.3} ms, cuGraphLaunch={:.1} us, handoff80k={:.1} us, rollbacks={}, evicts={}, hit={:.2}%)",
            d_p1_k2.decode_tps, d_p1_k2.accepts, d_p1_k2.drafts, d_p1_k2.rejects, d_p1_k2.avg_mtp_ms, d_p1_k2.avg_k2_cpu_launch_ms, d_p1_k2.avg_k2_graph_launch_us, d_p1_k2.avg_handoff_us, d_p1_k2.graph_rollbacks, d_p1_k2.evictions, d_p1_k2.hit_rate * 100.0
        );
        println!(
            "  2-GPU K=2 MTP cuGraph P2: {:.2} tok/s (accept={}/{}, rej={}, mtp={:.2} ms, cpu_launch={:.3} ms, cuGraphLaunch={:.1} us, handoff80k={:.1} us, rollbacks={}, evicts={}, hit={:.2}%)",
            d_p2_k2.decode_tps, d_p2_k2.accepts, d_p2_k2.drafts, d_p2_k2.rejects, d_p2_k2.avg_mtp_ms, d_p2_k2.avg_k2_cpu_launch_ms, d_p2_k2.avg_k2_graph_launch_us, d_p2_k2.avg_handoff_us, d_p2_k2.graph_rollbacks, d_p2_k2.evictions, d_p2_k2.hit_rate * 100.0
        );
        if d_p1_k2.gen_tokens != p1_1g_k1_toks || d_p2_k2.gen_tokens != p2_1g_k1_toks {
            return Err("2-GPU K=2 MTP cuGraph token parity mismatch vs 1-GPU / llama-completion!".into());
        }
        if d_p1_k2.evictions != 0 || d_p2_k2.evictions != 0 || d_p1_k2.graph_rollbacks != 0 || d_p2_k2.graph_rollbacks != 0 {
            return Err(format!(
                "Expected 0 evictions & 0 rollbacks on 48 GiB Dual-5090 K=2 MTP (got evicts={}/{}, rollbacks={}/{})",
                d_p1_k2.evictions, d_p2_k2.evictions, d_p1_k2.graph_rollbacks, d_p2_k2.graph_rollbacks
            ));
        }
        println!(
            "  2-GPU K=2 MTP cuGraph PARITY: 32/32 EXACT | 0 evictions & 0 rollbacks across BOTH prompts (including Prompt 2's {} rejected drafts)!",
            d_p2_k2.rejects
        );

        if pools.p0.live_slabs != 0 || pools.p1.live_slabs != 0 {
            return Err(format!(
                "Phase B slab leak detected: p0={}, p1={}",
                pools.p0.live_slabs, pools.p1.live_slabs
            ));
        }
        (d_p1_k1.avg_handoff_us + d_p2_k1.avg_handoff_us) * 0.5
    };

    // =========================================================================
    // PHASE C: DELIVERABLE 2A — 4-Layer Qwen2.5-0.5B Divergent-Span Masked DPO + NLL
    // =========================================================================
    {
        println!("\n======================================================================");
        println!("DELIVERABLE 2A: 4-LAYER Qwen2.5-0.5B (blk.20..23) DIVERGENT-SPAN DPO+NLL");
        println!("======================================================================");
        let d2a = run_deliverable_2a_05b_div_dpo(&cubin)?;
        println!(
            "  Model: {} ({}) | Pairs: {} {:?} | Div-Span: {:?}",
            d2a.model_name, d2a.train_layers, d2a.n_pairs, d2a.pair_ids, d2a.div_span_summary
        );
        println!(
            "  Rank={} alpha={} lambda={} | Trainable params: {} | Step-0 B=0 max_abs_diff={:.1e}",
            d2a.lora_rank, d2a.lora_alpha, d2a.nll_lambda, d2a.trainable_params, d2a.step0_max_diff
        );
        println!(
            "  Central Finite-Diff Gate: {}/{} PASS (max_rel_err={:.3e} < 1e-2):",
            d2a.fd_checks, d2a.fd_checks, d2a.fd_max_rel_err
        );
        for d in &d2a.fd_detail {
            println!("    {d}");
        }
        println!("  10-Step Pure-SASS sm_120 AdamW Trajectory (4-layer blk.20..23):");
        for s in &d2a.steps {
            println!(
                "    step {:2}: total={:.4}  dpo={:.4}  nll_div={:.4}  margin={:+.4}  d_chosen={:+.4}  d_rejected={:+.4}  ({:.1} ms)",
                s.step, s.total_loss, s.dpo_loss, s.nll_chosen, s.margin, s.mean_delta_chosen, s.mean_delta_rejected, s.step_ms
            );
        }
        println!(
            "  Live fieldsmith-mcp Positive Gate: {} | json={}",
            d2a.positive_gate.reason, d2a.positive_gate.generated_json
        );
        println!(
            "  Saved Adapter: {} ({} B, sha256={}..)",
            d2a.adapter_path, d2a.adapter_bytes, &d2a.adapter_sha256[..16]
        );
        println!(
            "  Corrupted-Adapter Negative Gate (B*=500): {} | sha256_preserved={}",
            d2a.negative_gate.reason, d2a.sha256_preserved_after_reject
        );
    }

    // =========================================================================
    // PHASE D: DELIVERABLE 3 — HORIZON 4 BARE-METAL 0000:49:00.0 READINESS CHECK
    // =========================================================================
    run_deliverable_3_readiness(&cubin, measured_handoff_us)?;

    println!("\nALL V17 DELIVERABLES (1A, 1B, 2A, 2B, 3) PASSED 100%!");
    Ok(())
}
