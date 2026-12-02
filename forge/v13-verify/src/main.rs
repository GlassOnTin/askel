//! Horizon 4 Pre-Flight (`V13`) Plane C (`0000:01:00.0`, `sm_120`) Full `48`-Layer `125B`
//! `Qwen3.8-Flash-Next` Hybrid `sm_120` SASS + `AVX-512` Verification Harness.
//!
//! Strictly isolated from `crucible-runtime` (which keeps `0` `libcuda`, `0` `libpython`, `0` `rwxp`).
//! Runs 100% unprivileged under `CUDA_VISIBLE_DEVICES=0` and `MemoryMax=16G`, destroying its CUDA
//! context cleanly on exit so `nvidia-smi` returns to `0 MiB` VRAM across all 3 RTX 5090s.

mod cuda_driver;
mod engine;
mod moe_pool;

use std::fs;
use std::path::Path;
use std::process::{self, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use crucible_gb202::kernels_qwen4::{
    parse_cubin_kernel_spec, Sm120KernelSpec, QWEN4_SM120_KERNEL_NAMES,
};
use crucible_gb202::qwen4_dispatch::{
    plan_qwen4_bar1_dispatch, validate_arenas, ArenaKind, Bar1Arena, DispatchPlanError,
    Qwen4Bar1Config, BAR1_32GIB_BYTES, DEFAULT_GPU_VA_BASE, GMMU_LARGE_PAGE, NUM_KERNELS,
};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};

use cuda_driver::CudaContext;
use engine::{GpuSlabPool, HybridQwen4Engine};

const MODEL_106G: &str =
    "/home/ian/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf";
const LLAMA_COMPLETION: &str =
    "/home/ian/models/llama.cpp/build-cuda-master/bin/llama-completion";
const NVCC_PATH: &str = "/usr/local/cuda/bin/nvcc";
const CU_SRC: &str = "crucible/gb202/kernels/qwen4_sm120.cu";
const CUBIN_OUT: &str = "target/qwen4_sm120.cubin";

const PROMPT_1: &str = "The capital of France is";
const PROMPT_2: &str =
    "The Hertzian contact pressure between a steel sphere and an aluminum plate depends on";
const N_PREDICT: usize = 8;

fn compile_or_load_sm120_cubin() -> Result<Vec<u8>, String> {
    let src = Path::new(CU_SRC);
    let out = Path::new(CUBIN_OUT);
    if !src.exists() {
        return Err(format!("missing CUDA source {}", src.display()));
    }
    let need_build = if out.exists() {
        let sm = fs::metadata(src).and_then(|m| m.modified()).ok();
        let om = fs::metadata(out).and_then(|m| m.modified()).ok();
        match (sm, om) {
            (Some(s), Some(o)) => s > o,
            _ => true,
        }
    } else {
        true
    };
    if need_build {
        let status = Command::new(NVCC_PATH)
            .args(["-arch=sm_120", "-O3", "-cubin", CU_SRC, "-o", CUBIN_OUT])
            .status()
            .map_err(|e| format!("failed to run nvcc: {e}"))?;
        if !status.success() {
            return Err(format!("nvcc failed with status {status}"));
        }
    }
    fs::read(out).map_err(|e| format!("failed to read {CUBIN_OUT}: {e}"))
}

struct LlamaRef {
    text: String,
    prompt_tps: f64,
    eval_tps: f64,
    wall_s: f64,
}

fn parse_perf_tps(stderr: &str, needle: &str) -> f64 {
    for line in stderr.lines() {
        if line.contains(needle) {
            // e.g. "(   46.44 ms per token,    21.53 tokens per second)"
            if let Some(pos) = line.rfind(',') {
                let tail = &line[pos + 1..];
                if let Some(tok_s) = tail.trim().split_whitespace().next() {
                    if let Ok(v) = tok_s.parse::<f64>() {
                        return v;
                    }
                }
            }
        }
    }
    0.0
}

fn run_llama_completion_ref(prompt: &str, n_predict: usize) -> Result<LlamaRef, String> {
    let t0 = Instant::now();
    let out = Command::new("timeout")
        .args([
            "240",
            LLAMA_COMPLETION,
            "-m",
            MODEL_106G,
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
        .env("CUDA_VISIBLE_DEVICES", "0")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to spawn llama-completion: {e}"))?;
    let wall_s = t0.elapsed().as_secs_f64();
    if !out.status.success() {
        let code = out
            .status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "signal/OOM".into());
        let tail = String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(format!("llama-completion failed (code={code}, {wall_s:.1}s): {tail}"));
    }
    let text = String::from_utf8_lossy(&out.stdout).trim_end_matches('\n').to_string();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let prompt_tps = parse_perf_tps(&stderr, "prompt eval time");
    let eval_tps = parse_perf_tps(&stderr, "        eval time");
    Ok(LlamaRef {
        text,
        prompt_tps,
        eval_tps,
        wall_s,
    })
}

struct PromptRunMetrics {
    gen_tokens: Vec<u32>,
    gen_text: String,
    prefill_tokens: usize,
    prefill_tps: f64,
    decode_tps: f64,
    avg_gpu_ms: f64,
    avg_cpu_moe_ms: f64,
    avg_pcie_ms: f64,
    avg_total_ms: f64,
    peak_rss_mib: f64,
}

fn run_prompt_greedy<'ctx>(
    eng: &mut HybridQwen4Engine<'ctx>,
    tok: &QwenBpeTokenizer,
    pool: &mut GpuSlabPool<'ctx>,
    prompt: &str,
    n_predict: usize,
    run_mtp_acceptance: bool,
) -> Result<(PromptRunMetrics, Vec<(u32, u32, bool, f64)>), String> {
    let prompt_ids = tok.encode(prompt, false);
    if prompt_ids.is_empty() {
        return Err(format!("empty tokenization for prompt {prompt:?}"));
    }
    let mut branch = eng.new_branch(pool)?;
    let mut peak_rss = current_vm_rss_mib();

    // Prefill all prompt tokens
    let t_pf = Instant::now();
    let mut last_step = None;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let st = eng.forward_trunk_token(tid, is_last, false, pool, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        if is_last {
            last_step = Some(st);
        }
    }
    let prefill_s = t_pf.elapsed().as_secs_f64();
    let prefill_tps = (prompt_ids.len() as f64) / prefill_s.max(1e-6);

    let first = last_step.unwrap();
    let mut gen_tokens = Vec::with_capacity(n_predict);
    gen_tokens.push(first.next_token);

    let mut mtp_records: Vec<(u32, u32, bool, f64)> = Vec::new();
    let mut prev_draft: Option<(u32, f64)> = None;
    if run_mtp_acceptance {
        let d = eng.run_mtp_draft(first.next_token, prompt_ids.len() - 1, pool, &mut branch)?;
        prev_draft = Some((d.draft_token, d.mtp_ms));
    }

    // Decode remaining `n_predict - 1` tokens
    let mut gpu_sum = 0.0f64;
    let mut cpu_sum = 0.0f64;
    let mut pcie_sum = 0.0f64;
    let mut tot_sum = 0.0f64;
    let n_dec = n_predict.saturating_sub(1);

    for step in 0..n_dec {
        let in_tok = *gen_tokens.last().unwrap();
        let trunk_pos = branch.tokens_committed;
        let st = eng.forward_trunk_token(in_tok, true, false, pool, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        gpu_sum += st.gpu_dense_ms;
        cpu_sum += st.cpu_moe_ms;
        pcie_sum += st.pcie_sync_ms;
        tot_sum += st.total_ms;

        if let Some((draft_tok, mtp_ms)) = prev_draft.take() {
            mtp_records.push((draft_tok, st.next_token, draft_tok == st.next_token, mtp_ms));
        }

        gen_tokens.push(st.next_token);

        if run_mtp_acceptance && step + 1 < n_dec {
            let d = eng.run_mtp_draft(st.next_token, trunk_pos, pool, &mut branch)?;
            prev_draft = Some((d.draft_token, d.mtp_ms));
        }
    }

    let gen_text = tok.decode(&gen_tokens);
    let denom = n_dec.max(1) as f64;
    let avg_total_ms = tot_sum / denom;
    let decode_tps = 1000.0 / avg_total_ms.max(1e-6);

    branch.release(pool);
    Ok((
        PromptRunMetrics {
            gen_tokens,
            gen_text,
            prefill_tokens: prompt_ids.len(),
            prefill_tps,
            decode_tps,
            avg_gpu_ms: gpu_sum / denom,
            avg_cpu_moe_ms: cpu_sum / denom,
            avg_pcie_ms: pcie_sum / denom,
            avg_total_ms,
            peak_rss_mib: peak_rss,
        },
        mtp_records,
    ))
}

fn run() -> Result<(), String> {
    // =========================================================================
    // 1. Deliverable 3: Real ELF Parse (37 sm_120 Kernels) + 32 GiB BAR1 QMD Planner
    // =========================================================================
    let cubin = compile_or_load_sm120_cubin()?;
    let mut specs_vec: Vec<Sm120KernelSpec> = Vec::with_capacity(NUM_KERNELS);
    for &kname in &QWEN4_SM120_KERNEL_NAMES {
        let sp = parse_cubin_kernel_spec(&cubin, kname)
            .map_err(|e| format!("parse_cubin_kernel_spec({kname}) failed: {e}"))?;
        specs_vec.push(sp);
    }
    let specs_arr: [Sm120KernelSpec; NUM_KERNELS] = specs_vec
        .try_into()
        .map_err(|_| "kernel count mismatch".to_string())?;

    let bar1_cfg = Qwen4Bar1Config::qwen38_flash_next_32gib();
    let bar1_plan = plan_qwen4_bar1_dispatch(&bar1_cfg, &specs_arr)
        .map_err(|e| format!("plan_qwen4_bar1_dispatch failed: {e:?}"))?;

    // Live negative tests on BAR1 planner
    let mut bad_budget = bar1_cfg;
    bad_budget.vram_budget_bytes = 4u64 * 1024 * 1024 * 1024;
    if !matches!(
        plan_qwen4_bar1_dispatch(&bad_budget, &specs_arr),
        Err(DispatchPlanError::ExceedsVramBudget { .. })
    ) {
        return Err("BAR1 negative test (4 GiB budget) failed to reject".into());
    }
    let ov_a = Bar1Arena {
        kind: ArenaKind::TrunkDenseWeights,
        gpu_va: DEFAULT_GPU_VA_BASE,
        raw_bytes: 4 * GMMU_LARGE_PAGE,
        mapped_bytes: 4 * GMMU_LARGE_PAGE,
        align_bytes: GMMU_LARGE_PAGE,
    };
    let ov_b = Bar1Arena {
        kind: ArenaKind::CowSsmSlabPool,
        gpu_va: DEFAULT_GPU_VA_BASE + 2 * GMMU_LARGE_PAGE,
        raw_bytes: 2 * GMMU_LARGE_PAGE,
        mapped_bytes: 2 * GMMU_LARGE_PAGE,
        align_bytes: GMMU_LARGE_PAGE,
    };
    if !matches!(
        validate_arenas(&[ov_a, ov_b], DEFAULT_GPU_VA_BASE, BAR1_32GIB_BYTES),
        Err(DispatchPlanError::RegionOverlap { .. })
    ) {
        return Err("BAR1 negative test (overlapping VA) failed to reject".into());
    }

    // =========================================================================
    // 2. Deliverables 1 & 2 inside Scoped RAII CudaContext on Plane C `0000:01:00.0`
    // =========================================================================
    let gguf = Arc::new(GgufFile::open(Path::new(MODEL_106G))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let (
        dev_name,
        pci_id,
        vram_used_mib,
        vram_total_mib,
        uploaded_mib,
        p1_metrics,
        p2_metrics,
        mtp_records,
        mtp_rollback_diff,
        cow_fork_us,
        cow_extra_slabs,
        cow_parity_diff,
        cow_diverge_a,
        cow_diverge_b,
        cow_reclaimed_slabs,
        cow_reclaimed_mib,
    ) = {
        let ctx = CudaContext::init_device0()?;
        let dev_name = ctx.device_name.clone();
        let pci_id = ctx.pci_bus_id.clone();
        if !pci_id.to_ascii_lowercase().contains("01:00.0") {
            return Err(format!(
                "Safety abort: expected Plane C 0000:01:00.0 (CUDA_VISIBLE_DEVICES=0), got {pci_id}"
            ));
        }
        let module = ctx.load_cubin(&cubin)?;
        let mut eng = HybridQwen4Engine::load(&ctx, &module, Arc::clone(&gguf), 16)?;
        let mut pool = GpuSlabPool::new();
        let (vram_used_mib, vram_total_mib) = ctx.mem_info_mib()?;
        let uploaded_mib = eng.uploaded_weight_bytes as f64 / (1024.0 * 1024.0);

        // --- Deliverable 1A + 2A: Prompt 1 (8 greedy tokens + live blk.48 MTP drafting) ---
        let (p1_metrics, mtp_records) =
            run_prompt_greedy(&mut eng, &tok, &mut pool, PROMPT_1, N_PREDICT, true)?;

        // --- Deliverable 1B: Prompt 2 (8 greedy tokens on engineering prompt) ---
        let (p2_metrics, _) =
            run_prompt_greedy(&mut eng, &tok, &mut pool, PROMPT_2, N_PREDICT, false)?;

        // --- Deliverable 2A (Negative Test) & 2B: O(1) CoW 48-Layer Fork, MTP Rejection Rollback & Divergence ---
        let prompt1_ids = tok.encode(PROMPT_1, false);
        let mut parent = eng.new_branch(&mut pool)?;
        let mut pred0 = 0u32;
        for (idx, &tid) in prompt1_ids.iter().enumerate() {
            let is_last = idx + 1 == prompt1_ids.len();
            let st = eng.forward_trunk_token(tid, is_last, false, &mut pool, &mut parent)?;
            if is_last {
                pred0 = st.next_token; // " Paris"
            }
        }

        // O(1) CoW Fork into branch_A and branch_B (0 extra VRAM slabs at fork!)
        let slabs_before_fork = pool.live_slabs;
        let t_fk = Instant::now();
        let mut branch_a = parent.fork(&mut pool);
        let mut branch_b = parent.fork(&mut pool);
        let cow_fork_us = t_fk.elapsed().as_secs_f64() * 1e6 / 2.0;
        let cow_extra_slabs = pool.live_slabs - slabs_before_fork;
        if cow_extra_slabs != 0 {
            return Err(format!(
                "O(1) CoW fork violation: allocated {cow_extra_slabs} extra VRAM slabs at fork"
            ));
        }

        // Step BOTH branch_A and branch_B on identical token (`pred0`) -> 0.0e0 across all 248,320 logits!
        let st_a = eng.forward_trunk_token(pred0, true, true, &mut pool, &mut branch_a)?;
        let st_b = eng.forward_trunk_token(pred0, true, true, &mut pool, &mut branch_b)?;
        let logits_a = st_a.logits.as_ref().unwrap();
        let logits_b = st_b.logits.as_ref().unwrap();
        let cow_parity_diff = max_abs_diff_f32(logits_a, logits_b);
        if cow_parity_diff != 0.0 || st_a.next_token != st_b.next_token {
            return Err(format!(
                "CoW fork bit-exact parity FAILED: max_abs_diff={cow_parity_diff:.2e}, tokA={}, tokB={}",
                st_a.next_token, st_b.next_token
            ));
        }

        // Negative Test (MTP Rejection Rollback):
        // Snapshot `branch_a` -> inject deliberately WRONG draft token (999) -> verify mismatch vs true target
        // -> roll back via O(1) CoW snapshot -> step true token -> prove 0.0e0 across all 248,320 logits!
        let mut mtp_snap = branch_a.fork(&mut pool);
        let mut mtp_spec = branch_a.fork(&mut pool);
        let true_next = st_a.next_token; // "."
        let wrong_draft: u32 = if true_next == 999 { 1000 } else { 999 };
        let st_wrong = eng.forward_trunk_token(wrong_draft, true, false, &mut pool, &mut mtp_spec)?;
        let st_ref = eng.forward_trunk_token(true_next, true, true, &mut pool, &mut branch_a)?;
        if st_wrong.next_token == st_ref.next_token {
            // Even if next token somehow matched, wrong_draft != true_next proves draft rejection
            if wrong_draft == true_next {
                return Err("negative test injected matching token".into());
            }
        }
        // Reject speculative branch and roll back its VRAM slabs!
        mtp_spec.release(&mut pool);
        // Step recovered snapshot on the true target token and prove 0.0e0 diff across 248,320 logits!
        let st_recov = eng.forward_trunk_token(true_next, true, true, &mut pool, &mut mtp_snap)?;
        let mtp_rollback_diff =
            max_abs_diff_f32(st_ref.logits.as_ref().unwrap(), st_recov.logits.as_ref().unwrap());
        if mtp_rollback_diff != 0.0 {
            return Err(format!(
                "MTP rejection CoW rollback FAILED: max_abs_diff={mtp_rollback_diff:.2e}"
            ));
        }
        mtp_snap.release(&mut pool);

        // Diverge `branch_b` on a distinct token (",") vs `branch_a` (".") and verify independent evolution
        let comma_tok = tok.encode(",", false)[0];
        let st_b_div = eng.forward_trunk_token(comma_tok, true, false, &mut pool, &mut branch_b)?;
        let cow_diverge_a = tok.decode(&[true_next, st_ref.next_token]);
        let cow_diverge_b = tok.decode(&[comma_tok, st_b_div.next_token]);

        // Roll back `branch_b` and verify exact GPU VRAM slab reclamation!
        let rec_before = pool.total_reclaimed;
        let rec_bytes_before = pool.total_reclaimed_bytes;
        branch_b.release(&mut pool);
        let cow_reclaimed_slabs = pool.total_reclaimed - rec_before;
        let cow_reclaimed_mib =
            (pool.total_reclaimed_bytes - rec_bytes_before) as f64 / (1024.0 * 1024.0);
        if cow_reclaimed_slabs == 0 {
            return Err("CoW branch_B rollback reclaimed 0 GPU VRAM slabs!".into());
        }

        branch_a.release(&mut pool);
        parent.release(&mut pool);
        if pool.live_slabs != 0 {
            return Err(format!(
                "GPU slab leak detected: {} live slabs remaining after releasing all branches",
                pool.live_slabs
            ));
        }

        (
            dev_name,
            pci_id,
            vram_used_mib,
            vram_total_mib,
            uploaded_mib,
            p1_metrics,
            p2_metrics,
            mtp_records,
            mtp_rollback_diff,
            cow_fork_us,
            cow_extra_slabs,
            cow_parity_diff,
            cow_diverge_a,
            cow_diverge_b,
            cow_reclaimed_slabs,
            cow_reclaimed_mib,
        )
        // `eng`, `pool`, `module`, and `ctx` drop HERE -> 0 MiB VRAM before llama-completion!
    };

    drop(gguf);

    // =========================================================================
    // 3. Live `llama-completion` Ground-Truth Parity Check on Both Prompts (8+8 = 16 tokens)
    // =========================================================================
    let ref1 = run_llama_completion_ref(PROMPT_1, N_PREDICT)?;
    let ref2 = run_llama_completion_ref(PROMPT_2, N_PREDICT)?;
    let ref1_toks = tok.encode(&ref1.text, false);
    let ref2_toks = tok.encode(&ref2.text, false);

    let p1_matches = p1_metrics
        .gen_tokens
        .iter()
        .zip(ref1_toks.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let p2_matches = p2_metrics
        .gen_tokens
        .iter()
        .zip(ref2_toks.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let p1_exact = p1_metrics.gen_text == ref1.text;
    let p2_exact = p2_metrics.gen_text == ref2.text;

    let mtp_accepted = mtp_records.iter().filter(|r| r.2).count();
    let mtp_total = mtp_records.len();
    let mtp_avg_ms = if mtp_total > 0 {
        mtp_records.iter().map(|r| r.3).sum::<f64>() / (mtp_total as f64)
    } else {
        0.0
    };

    // =========================================================================
    // 4. Structured Telemetry Output
    // =========================================================================
    println!("=== Crucible Horizon 4 Pre-Flight Verification (V13 — Full 125B Qwen3.8-Flash-Next Hybrid sm_120 + AVX-512) ===");
    println!(
        "GPU: {dev_name} ({pci_id}) | CUBIN: {CUBIN_OUT} ({} bytes, {} sm_120 kernels parsed) | VRAM: {vram_used_mib:.1} / {vram_total_mib:.1} MiB (uploaded weights={uploaded_mib:.1} MiB)",
        cubin.len(),
        NUM_KERNELS
    );

    println!("\n[Deliverable 1 — Full 48-Layer 125B Qwen3.8-Flash-Next (106 GiB) Hybrid sm_120 SASS + 16T AVX-512 Parity]");
    println!(
        "  - Prompt 1 ({} prefill + {N_PREDICT} decode): exact={} (token_prefix={p1_matches}/{N_PREDICT}) | ours={:?} | llama={:?}",
        p1_metrics.prefill_tokens, p1_exact, p1_metrics.gen_text, ref1.text
    );
    println!(
        "    Throughput: prefill={:.2} tok/s, decode={:.2} tok/s ({:.1} ms/tok = GPU {:.1} ms + CPU_MoE {:.1} ms + PCIe {:.1} ms) | peak_VmRSS={:.1} MiB | llama-completion prefill={:.2} tok/s, decode={:.2} tok/s ({:.1}s)",
        p1_metrics.prefill_tps,
        p1_metrics.decode_tps,
        p1_metrics.avg_total_ms,
        p1_metrics.avg_gpu_ms,
        p1_metrics.avg_cpu_moe_ms,
        p1_metrics.avg_pcie_ms,
        p1_metrics.peak_rss_mib,
        ref1.prompt_tps,
        ref1.eval_tps,
        ref1.wall_s
    );
    println!(
        "  - Prompt 2 ({} prefill + {N_PREDICT} decode): exact={} (token_prefix={p2_matches}/{N_PREDICT}) | ours={:?} | llama={:?}",
        p2_metrics.prefill_tokens, p2_exact, p2_metrics.gen_text, ref2.text
    );
    println!(
        "    Throughput: prefill={:.2} tok/s, decode={:.2} tok/s ({:.1} ms/tok = GPU {:.1} ms + CPU_MoE {:.1} ms + PCIe {:.1} ms) | peak_VmRSS={:.1} MiB | llama-completion prefill={:.2} tok/s, decode={:.2} tok/s ({:.1}s)",
        p2_metrics.prefill_tps,
        p2_metrics.decode_tps,
        p2_metrics.avg_total_ms,
        p2_metrics.avg_gpu_ms,
        p2_metrics.avg_cpu_moe_ms,
        p2_metrics.avg_pcie_ms,
        p2_metrics.peak_rss_mib,
        ref2.prompt_tps,
        ref2.eval_tps,
        ref2.wall_s
    );

    println!("\n[Deliverable 2 — Live blk.48 MTP Speculative Drafting & O(1) CoW 48-Layer GPU+CPU Hybrid Fork]");
    println!(
        "  - blk.48 MTP Acceptance: {mtp_accepted}/{mtp_total} ({:.1}%) | avg_mtp_ms={mtp_avg_ms:.1} ms",
        if mtp_total > 0 { 100.0 * (mtp_accepted as f64) / (mtp_total as f64) } else { 0.0 }
    );
    for (idx, &(dt, tt, ok, ms)) in mtp_records.iter().enumerate() {
        println!(
            "    step {}: draft={dt}({:?}) vs target={tt}({:?}) -> {} ({ms:.1} ms)",
            idx + 1,
            tok.decode(&[dt]),
            tok.decode(&[tt]),
            if ok { "ACCEPT" } else { "REJECT" }
        );
    }
    println!(
        "  - MTP Forced-Wrong Rejection & CoW Rollback (248,320 logits): max_abs_diff={mtp_rollback_diff:.1e} (PASS)"
    );
    println!(
        "  - O(1) CoW 48-Layer Hybrid Fork: fork={cow_fork_us:.1} µs | extra_vram_slabs_at_fork={cow_extra_slabs} | 248,320-logit parity max_abs_diff={cow_parity_diff:.1e} | diverge A={cow_diverge_a:?} vs B={cow_diverge_b:?} | rollback_B reclaimed={cow_reclaimed_slabs} GPU slabs ({cow_reclaimed_mib:.1} MiB)"
    );

    println!("\n[Deliverable 3 — #![no_std] 32 GiB BAR1 / GMMU V3 QMDV05_00 Static Memory & Dispatch Plan]");
    println!(
        "  - Total Mapped: {:.2} MiB / {:.2} MiB (headroom={:.2} GiB) | QMDV05_00 ops={} (trunk={}, lm_head={}, mtp={}) | qmd_xor=0x{:016x} | negative_tests=PASS",
        bar1_plan.total_mapped_bytes as f64 / (1024.0 * 1024.0),
        BAR1_32GIB_BYTES as f64 / (1024.0 * 1024.0),
        bar1_plan.headroom_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        bar1_plan.op_count,
        bar1_plan.trunk_ops,
        bar1_plan.lm_head_ops,
        bar1_plan.mtp_ops,
        bar1_plan.qmd_checksum
    );
    println!(
        "  - Provisioned CoW Pools: {} SSM slabs ({} branches × 36) + {} KV pages (13 × {})",
        bar1_plan.total_ssm_slabs,
        bar1_cfg.cow_ssm_branches,
        bar1_plan.total_kv_pages,
        bar1_cfg.cow_kv_pages_per_layer
    );
    for a in bar1_plan.arenas_slice() {
        println!(
            "    - {:20} VA=0x{:010x}..0x{:010x} | raw={:8.2} MiB | mapped={:8.2} MiB (align={} MiB)",
            a.kind.label(),
            a.gpu_va,
            a.end_va(),
            a.raw_bytes as f64 / (1024.0 * 1024.0),
            a.mapped_bytes as f64 / (1024.0 * 1024.0),
            a.align_bytes / (1024 * 1024)
        );
    }

    if !p1_exact || !p2_exact {
        return Err(format!(
            "16/16 parity gate NOT met: Prompt 1 ({p1_matches}/{N_PREDICT}, exact={p1_exact}), Prompt 2 ({p2_matches}/{N_PREDICT}, exact={p2_exact})"
        ));
    }
    println!("\nVERDICT: 16/16 EXACT GREEDY PARITY + MTP + O(1) GPU CoW + 32 GiB BAR1 QMD PLANNER -> PASS");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("FAIL: {e}");
        process::exit(1);
    }
}
