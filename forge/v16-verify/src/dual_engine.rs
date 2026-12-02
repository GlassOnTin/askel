//! V16 Deliverable 2: Live Dual-RTX-5090 Pipeline-Parallel `125B` `Qwen3.8-Flash-Next`
//! across `0000:01:00.0` (Gen5×16, layers `0..24`, `24.0 GiB` `HotExpertCache`) and
//! `0000:19:00.0` (USB4/TB5, layers `24..48` + `LM head` + `blk.48` `MTP`, `24.0 GiB` `HotExpertCache`).
//!
//! Total combined GDDR7 hot-expert cache: **`48.0 GiB` (`12,288` × `4 MiB` slots = `50.0%` of all `24,576` experts)**!
//! Transfers a single `40 KiB` (`4 × 2,560` FP32 `res_hc`) pinned-host handoff from GPU 0 -> GPU 1 per token.
//! Leaves `0000:49:00.0` completely untouched.

use std::sync::Arc;
use std::time::Instant;

use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};

use crate::cuda_driver::{CudaContext, CudaModule, PinnedBuf};
use crate::engine::{GpuSlabPool, HybridCowBranch, HybridQwen4V16Engine};

/// `6,144` × `4 MiB` = `24.0 GiB` per RTX 5090 (`48.0 GiB` / `12,288` slots combined!).
pub const DUAL_SLOTS_PER_GPU: usize = 6144;
pub const SPLIT_LAYER: usize = 24;

pub struct DualSlabPools<'c0, 'c1> {
    pub p0: GpuSlabPool<'c0>,
    pub p1: GpuSlabPool<'c1>,
}

impl<'c0, 'c1> DualSlabPools<'c0, 'c1> {
    pub fn new() -> Self {
        Self {
            p0: GpuSlabPool::new(),
            p1: GpuSlabPool::new(),
        }
    }
}

pub struct DualCowBranch {
    pub b0: HybridCowBranch,
    pub b1: HybridCowBranch,
}

impl DualCowBranch {
    pub fn fork(&self, pools: &mut DualSlabPools<'_, '_>) -> Self {
        Self {
            b0: self.b0.fork(&mut pools.p0),
            b1: self.b1.fork(&mut pools.p1),
        }
    }

    pub fn release(&mut self, pools: &mut DualSlabPools<'_, '_>) {
        self.b0.release(&mut pools.p0);
        self.b1.release(&mut pools.p1);
    }
}

pub struct DualStepResult {
    pub next_token: u32,
    pub total_ms: f64,
    pub handoff_us: f64,
    pub peak_rss_mib: f64,
    pub logits: Option<Vec<f32>>,
}

pub struct DualQwen4Engine<'c0, 'c1> {
    pub stage0: HybridQwen4V16Engine<'c0>,
    pub stage1: HybridQwen4V16Engine<'c1>,
    pin_handoff: PinnedBuf<'c0, f32>,
}

impl<'c0, 'c1> DualQwen4Engine<'c0, 'c1> {
    pub fn load(
        ctx0: &'c0 CudaContext,
        mod0: &CudaModule<'c0>,
        ctx1: &'c1 CudaContext,
        mod1: &CudaModule<'c1>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        slots_per_gpu: usize,
    ) -> Result<Self, String> {
        ctx0.set_current()?;
        let stage0 = HybridQwen4V16Engine::load_stage(
            ctx0,
            mod0,
            Arc::clone(&gguf),
            cpu_threads,
            slots_per_gpu,
            0,
            SPLIT_LAYER,
            false,
        )?;
        let hc_dim = stage0.hc_mult * stage0.cfg.n_embd;
        let pin_handoff = ctx0.alloc_pinned::<f32>(hc_dim)?;

        ctx1.set_current()?;
        let stage1 = HybridQwen4V16Engine::load_stage(
            ctx1,
            mod1,
            gguf,
            cpu_threads,
            slots_per_gpu,
            SPLIT_LAYER,
            48,
            true,
        )?;

        Ok(Self {
            stage0,
            stage1,
            pin_handoff,
        })
    }

    pub fn new_branch(&self, pools: &mut DualSlabPools<'c0, 'c1>) -> Result<DualCowBranch, String> {
        let b0 = self.stage0.new_branch(&mut pools.p0)?;
        let b1 = self.stage1.new_branch(&mut pools.p1)?;
        Ok(DualCowBranch { b0, b1 })
    }

    pub fn reset_cache_stats(&mut self) {
        self.stage0.hot_cache.reset_stats();
        self.stage1.hot_cache.reset_stats();
        self.stage0.reset_fast_path_stats();
        self.stage1.reset_fast_path_stats();
    }

    pub fn combined_cache_stats(&self) -> (u64, u64, usize, u64, f64) {
        let hits = self.stage0.hot_cache.hits + self.stage1.hot_cache.hits;
        let misses = self.stage0.hot_cache.misses + self.stage1.hot_cache.misses;
        let occ = self.stage0.hot_cache.occupied() + self.stage1.hot_cache.occupied();
        let evicts = self.stage0.hot_cache.evictions + self.stage1.hot_cache.evictions;
        let tot = hits + misses;
        let rate = if tot == 0 { 0.0 } else { (hits as f64) / (tot as f64) };
        (hits, misses, occ, evicts, rate)
    }

    /// Execute 1 full `48`-layer `125B` token across GPU 0 (`0..24`) -> `40 KiB` pinned handoff -> GPU 1 (`24..48` + LM).
    pub fn forward_token(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        download_full_logits: bool,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<DualStepResult, String> {
        let t0 = Instant::now();
        let st0 = self.stage0.forward_stage_k1_fast(
            token_id,
            None,
            None,
            false,
            false,
            &mut pools.p0,
            &mut branch.b0,
        )?;

        // Timed `40 KiB` (`4 × 2,560` FP32 `res_hc`) cross-GPU activation handoff (`01:00.0 -> host -> 19:00.0`)
        let t_h = Instant::now();
        self.stage0.copy_res_hc_dtoh_sync(self.pin_handoff.as_mut_slice())?;
        self.stage1.copy_res_hc_htod_sync(self.pin_handoff.as_slice())?;
        let handoff_us = t_h.elapsed().as_secs_f64() * 1e6;

        let st1 = self.stage1.forward_stage_k1_fast(
            token_id,
            Some(self.pin_handoff.as_slice()),
            None,
            compute_lm_head,
            download_full_logits,
            &mut pools.p1,
            &mut branch.b1,
        )?;

        Ok(DualStepResult {
            next_token: st1.next_token,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            handoff_us,
            peak_rss_mib: st0.peak_rss_mib.max(st1.peak_rss_mib).max(current_vm_rss_mib()),
            logits: st1.logits,
        })
    }
}

pub struct DualRunMetrics {
    pub gen_tokens: Vec<u32>,
    pub gen_text: String,
    pub decode_tps: f64,
    pub avg_total_ms: f64,
    pub avg_handoff_us: f64,
    pub hit_rate: f64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub peak_rss_mib: f64,
}

pub fn run_dual_greedy<'c0, 'c1>(
    eng: &mut DualQwen4Engine<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    pools: &mut DualSlabPools<'c0, 'c1>,
    prompt: &str,
    n_predict: usize,
) -> Result<DualRunMetrics, String> {
    let prompt_ids = tok.encode(prompt, false);
    let mut branch = eng.new_branch(pools)?;
    let mut peak_rss = current_vm_rss_mib();

    let mut first_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let st = eng.forward_token(tid, is_last, false, pools, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        if is_last {
            first_tok = st.next_token;
        }
    }

    eng.reset_cache_stats();
    let mut gen_tokens = Vec::with_capacity(n_predict);
    gen_tokens.push(first_tok);
    let n_dec = n_predict.saturating_sub(1);
    let mut tot_ms_sum = 0.0;
    let mut ho_us_sum = 0.0;

    for _ in 0..n_dec {
        let in_tok = *gen_tokens.last().unwrap();
        let st = eng.forward_token(in_tok, true, false, pools, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        tot_ms_sum += st.total_ms;
        ho_us_sum += st.handoff_us;
        gen_tokens.push(st.next_token);
    }

    let denom = n_dec.max(1) as f64;
    let avg_total_ms = tot_ms_sum / denom;
    let decode_tps = 1000.0 / avg_total_ms.max(1e-6);
    let (hits, misses, _occ, evictions, hit_rate) = eng.combined_cache_stats();
    let gen_text = tok.decode(&gen_tokens);
    branch.release(pools);

    Ok(DualRunMetrics {
        gen_tokens,
        gen_text,
        decode_tps,
        avg_total_ms,
        avg_handoff_us: ho_us_sum / denom,
        hit_rate,
        hits,
        misses,
        evictions,
        peak_rss_mib: peak_rss,
    })
}

pub struct DualCowProof {
    pub fork_us: f64,
    pub extra_slabs_gpu0_at_fork: usize,
    pub extra_slabs_gpu1_at_fork: usize,
    pub identical_step_max_diff: f32,
    pub diverged_tok_a: u32,
    pub diverged_tok_b: u32,
    pub reclaimed_slabs_gpu0: usize,
    pub reclaimed_slabs_gpu1: usize,
    pub leaked_slabs_gpu0: usize,
    pub leaked_slabs_gpu1: usize,
}

/// Distributed 2-GPU `O(1)` CoW `48`-layer fork, parity, divergence, and rollback proof!
pub fn verify_dual_cow_fork_and_rollback<'c0, 'c1>(
    eng: &mut DualQwen4Engine<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    pools: &mut DualSlabPools<'c0, 'c1>,
    prompt: &str,
) -> Result<DualCowProof, String> {
    let pids = tok.encode(prompt, false);
    let mut parent = eng.new_branch(pools)?;
    let mut next_tok = 0u32;
    for (idx, &tid) in pids.iter().enumerate() {
        let is_last = idx + 1 == pids.len();
        let st = eng.forward_token(tid, is_last, false, pools, &mut parent)?;
        if is_last {
            next_tok = st.next_token;
        }
    }

    let live0_pre = pools.p0.live_slabs;
    let live1_pre = pools.p1.live_slabs;
    let t_fk = Instant::now();
    let mut branch_a = parent.fork(pools);
    let mut branch_b = parent.fork(pools);
    let fork_us = t_fk.elapsed().as_secs_f64() * 1e6 / 2.0;
    let extra_slabs_gpu0_at_fork = pools.p0.live_slabs - live0_pre;
    let extra_slabs_gpu1_at_fork = pools.p1.live_slabs - live1_pre;
    if extra_slabs_gpu0_at_fork != 0 || extra_slabs_gpu1_at_fork != 0 {
        return Err(format!(
            "Dual CoW fork allocated extra slabs: gpu0={extra_slabs_gpu0_at_fork}, gpu1={extra_slabs_gpu1_at_fork}"
        ));
    }

    // Advance both branches on the identical token -> require bit-exact `0.0e0` across all 248,320 logits!
    let step_a = eng.forward_token(next_tok, true, true, pools, &mut branch_a)?;
    let step_b = eng.forward_token(next_tok, true, true, pools, &mut branch_b)?;
    let identical_step_max_diff = max_abs_diff_f32(
        step_a.logits.as_ref().unwrap(),
        step_b.logits.as_ref().unwrap(),
    );
    if identical_step_max_diff != 0.0 {
        return Err(format!(
            "Dual CoW identical-step parity FAILED: max_abs_diff={identical_step_max_diff:e} != 0.0"
        ));
    }

    // Diverge `branch_a` and `branch_b` on different tokens
    let alt_tok_a = step_a.next_token;
    let alt_tok_b = if alt_tok_a == 999 { 1000 } else { 999 };
    let div_a = eng.forward_token(alt_tok_a, true, false, pools, &mut branch_a)?;
    let div_b = eng.forward_token(alt_tok_b, true, false, pools, &mut branch_b)?;

    // Roll back `branch_b` and verify slab reclamation on BOTH GPU 0 and GPU 1!
    let live0_before_rb = pools.p0.live_slabs;
    let live1_before_rb = pools.p1.live_slabs;
    branch_b.release(pools);
    let reclaimed_slabs_gpu0 = live0_before_rb.saturating_sub(pools.p0.live_slabs);
    let reclaimed_slabs_gpu1 = live1_before_rb.saturating_sub(pools.p1.live_slabs);

    branch_a.release(pools);
    parent.release(pools);
    let leaked_slabs_gpu0 = pools.p0.live_slabs;
    let leaked_slabs_gpu1 = pools.p1.live_slabs;
    if leaked_slabs_gpu0 != 0 || leaked_slabs_gpu1 != 0 || reclaimed_slabs_gpu0 == 0 || reclaimed_slabs_gpu1 == 0 {
        return Err(format!(
            "Dual CoW rollback check FAILED: reclaimed=({reclaimed_slabs_gpu0},{reclaimed_slabs_gpu1}), leaked=({leaked_slabs_gpu0},{leaked_slabs_gpu1})"
        ));
    }

    Ok(DualCowProof {
        fork_us,
        extra_slabs_gpu0_at_fork,
        extra_slabs_gpu1_at_fork,
        identical_step_max_diff,
        diverged_tok_a: div_a.next_token,
        diverged_tok_b: div_b.next_token,
        reclaimed_slabs_gpu0,
        reclaimed_slabs_gpu1,
        leaked_slabs_gpu0,
        leaked_slabs_gpu1,
    })
}
