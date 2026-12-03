//! V34 Deliverable: 3-Stage Pipeline-Parallel `125B` `Qwen3.8-Flash-Next` Engine
//! across `3×` RTX 5090 (`96 GiB` GDDR7 combined).
//!
//! - GPU 0 (`0000:01:00.0`, Gen5×16): layers `0..16` (`16` layers, dynamic tight `slot_stride`)
//! - GPU 1 (`0000:19:00.0`, USB4/TB5): layers `16..32` (`16` layers, `100%` expert-resident in GDDR7)
//! - GPU 2 (`0000:49:00.0`, USB4/TB5): layers `32..48` + `LM head` + `blk.48` `MTP`
//! - `K=1` handoff: `2 × 40 KiB` (`4 × 2,560` FP32 `res_hc` per hop)
//! - `K=2` `MTP` handoff: `2 × 80 KiB` (`2 × 40 KiB` `res_hc` per hop), with `MTP` drafting
//!   `100%` local on GPU 2 (`0` cross-GPU traffic for drafting).

use std::sync::Arc;
use std::time::Instant;

use crucible_runtime::gguf::GgufFile;
use crucible_runtime::qwen4_block::current_vm_rss_mib;

use crate::cuda_driver::{CudaContext, CudaModule, PinnedBuf};
use crate::engine::{
    GpuSlabPool, HybridCowBranch, HybridQwen4V17Engine, MtpDraftResult, MAX_PREFILL_BATCH,
};

/// Pipeline stage boundaries for `48`-layer `Qwen3.8-Flash-Next` (`16` + `16` + `16`).
pub const TRI_SPLIT_1: usize = 16;
pub const TRI_SPLIT_2: usize = 32;

pub struct TriSlabPools<'c0, 'c1, 'c2> {
    pub p0: GpuSlabPool<'c0>,
    pub p1: GpuSlabPool<'c1>,
    pub p2: GpuSlabPool<'c2>,
}

impl<'c0, 'c1, 'c2> TriSlabPools<'c0, 'c1, 'c2> {
    pub fn new() -> Self {
        Self {
            p0: GpuSlabPool::new(),
            p1: GpuSlabPool::new(),
            p2: GpuSlabPool::new(),
        }
    }

    pub fn live_slabs_all(&self) -> [usize; 3] {
        [self.p0.live_slabs, self.p1.live_slabs, self.p2.live_slabs]
    }
}

pub struct TriCowBranch {
    pub b0: HybridCowBranch,
    pub b1: HybridCowBranch,
    pub b2: HybridCowBranch,
}

impl TriCowBranch {
    pub fn fork(&self, pools: &mut TriSlabPools<'_, '_, '_>) -> Self {
        Self {
            b0: self.b0.fork(&mut pools.p0),
            b1: self.b1.fork(&mut pools.p1),
            b2: self.b2.fork(&mut pools.p2),
        }
    }

    pub fn release(&mut self, pools: &mut TriSlabPools<'_, '_, '_>) {
        self.b0.release(&mut pools.p0);
        self.b1.release(&mut pools.p1);
        self.b2.release(&mut pools.p2);
    }

    pub fn resident_kv_page_pairs(&self) -> usize {
        self.b0.resident_kv_page_pairs()
            + self.b1.resident_kv_page_pairs()
            + self.b2.resident_kv_page_pairs()
    }

    pub fn spilled_kv_page_pairs(&self) -> usize {
        self.b0.spilled_kv_page_pairs()
            + self.b1.spilled_kv_page_pairs()
            + self.b2.spilled_kv_page_pairs()
    }

    pub fn total_allocated_kv_pages(&self) -> usize {
        self.b0.total_allocated_kv_pages()
            + self.b1.total_allocated_kv_pages()
            + self.b2.total_allocated_kv_pages()
    }
}

pub struct TriStepResult {
    pub next_token: u32,
    pub total_ms: f64,
    pub cpu_launch_ms: f64,
    pub graph_launch_us: f64,
    pub handoff_us: f64,
    pub peak_rss_mib: f64,
    pub fast_path_hit: bool,
}

pub struct TriK2Result {
    pub target_1: u32,
    pub bonus_2: u32,
    pub total_ms: f64,
    pub cpu_launch_ms: f64,
    pub graph_launch_us: f64,
    pub handoff_us: f64,
    pub peak_rss_mib: f64,
    pub fast_path_hit: bool,
}

pub struct TriBatchPrefillResult {
    pub next_token: u32,
    pub total_ms: f64,
    pub handoff_ms: f64,
    pub peak_rss_mib: f64,
    pub chunks: usize,
    pub logits: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy)]
pub struct StageCacheSummary {
    pub capacity: usize,
    pub occupied: usize,
    pub full_layers: usize,
    pub total_layers: usize,
    pub slot_stride_bytes: usize,
    pub hits: u64,
    pub misses: u64,
}

pub struct TriQwen4Engine<'c0, 'c1, 'c2> {
    pub stage0: HybridQwen4V17Engine<'c0>,
    pub stage1: HybridQwen4V17Engine<'c1>,
    pub stage2: HybridQwen4V17Engine<'c2>,
    pin_handoff_k1: PinnedBuf<'c0, f32>,
    pin_handoff_k2: PinnedBuf<'c0, f32>,
    pin_handoff_batch: PinnedBuf<'c0, f32>,
    pub freeze_promotions: bool,
    pub prefill_batch_cap: usize,
    pub prewarm_summary: [(usize, usize, f64); 3],
    last_k1_misses: [u64; 3],
}

#[inline]
fn stage_use_graph_k1(stage: &HybridQwen4V17Engine<'_>, last_misses: u64, freeze: bool) -> bool {
    if stage.hot_cache.full_layer_count() >= stage.layers.len() {
        return true;
    }
    !freeze && stage.hot_cache.occupied() >= 1200 && last_misses == 0
}

#[inline]
fn stage_use_graph_k2(stage: &HybridQwen4V17Engine<'_>, freeze: bool) -> bool {
    if stage.hot_cache.full_layer_count() >= stage.layers.len() {
        return true;
    }
    !freeze && stage.hot_cache.occupied() >= 1200 && stage.last_k2_misses == 0
}

impl<'c0, 'c1, 'c2> TriQwen4Engine<'c0, 'c1, 'c2> {
    /// Load `Qwen3.8-Flash-Next` across 3 RTX 5090 GPUs (`0..16`, `16..32`, `32..48 + LM + MTP`)
    /// with dynamic tight `HotExpertCache` sizing (`slots_per_gpu == 0` fills available GDDR7
    /// leaving `2.2 GiB` margin) and startup bulk pre-warm.
    pub fn load(
        ctx0: &'c0 CudaContext,
        mod0: &CudaModule<'c0>,
        ctx1: &'c1 CudaContext,
        mod1: &CudaModule<'c1>,
        ctx2: &'c2 CudaContext,
        mod2: &CudaModule<'c2>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        slots_per_gpu: usize,
    ) -> Result<Self, String> {
        Self::load_with_prewarm(
            ctx0,
            mod0,
            ctx1,
            mod1,
            ctx2,
            mod2,
            gguf,
            cpu_threads,
            slots_per_gpu,
            true,
        )
    }

    pub fn load_with_prewarm(
        ctx0: &'c0 CudaContext,
        mod0: &CudaModule<'c0>,
        ctx1: &'c1 CudaContext,
        mod1: &CudaModule<'c1>,
        ctx2: &'c2 CudaContext,
        mod2: &CudaModule<'c2>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        slots_per_gpu: usize,
        prewarm: bool,
    ) -> Result<Self, String> {
        ctx0.set_current()?;
        let stage0 = HybridQwen4V17Engine::load_stage(
            ctx0,
            mod0,
            Arc::clone(&gguf),
            cpu_threads,
            slots_per_gpu,
            0,
            TRI_SPLIT_1,
            false,
        )?;
        let hc_dim = stage0.hc_mult * stage0.cfg.n_embd;
        let pin_handoff_k1 = ctx0.alloc_pinned::<f32>(hc_dim)?;
        let pin_handoff_k2 = ctx0.alloc_pinned::<f32>(2 * hc_dim)?;
        let pin_handoff_batch = ctx0.alloc_pinned::<f32>(MAX_PREFILL_BATCH * hc_dim)?;

        ctx1.set_current()?;
        let mut stage1 = HybridQwen4V17Engine::load_stage(
            ctx1,
            mod1,
            Arc::clone(&gguf),
            cpu_threads,
            slots_per_gpu,
            TRI_SPLIT_1,
            TRI_SPLIT_2,
            false,
        )?;
        stage1.usb4_promote_threshold = 2;

        ctx2.set_current()?;
        let mut stage2 = HybridQwen4V17Engine::load_stage(
            ctx2,
            mod2,
            gguf,
            cpu_threads,
            slots_per_gpu,
            TRI_SPLIT_2,
            48,
            true,
        )?;
        stage2.usb4_promote_threshold = 2;

        let mut eng = Self {
            stage0,
            stage1,
            stage2,
            pin_handoff_k1,
            pin_handoff_k2,
            pin_handoff_batch,
            freeze_promotions: false,
            prefill_batch_cap: MAX_PREFILL_BATCH,
            prewarm_summary: [(0, 0, 0.0); 3],
            last_k1_misses: [0; 3],
        };
        if prewarm {
            eng.prewarm_hot_cache()?;
        }
        Ok(eng)
    }

    /// Bulk pre-warm all 3 GPUs' `HotExpertCache` concurrently from host GGUF at load time,
    /// packing complete `512/512` zero-sync layers first before distributing remaining slots.
    pub fn prewarm_hot_cache(&mut self) -> Result<[(usize, usize, f64); 3], String> {
        struct SendEnginePtr<T>(*mut T);
        unsafe impl<T> Send for SendEnginePtr<T> {}

        let p0_ptr = SendEnginePtr(&mut self.stage0 as *mut HybridQwen4V17Engine<'c0>);
        let p1_ptr = SendEnginePtr(&mut self.stage1 as *mut HybridQwen4V17Engine<'c1>);
        let p2_ptr = SendEnginePtr(&mut self.stage2 as *mut HybridQwen4V17Engine<'c2>);

        let (r0, r1, r2) = std::thread::scope(|s| {
            let h0 = s.spawn(move || {
                let ptr = p0_ptr;
                unsafe { (*ptr.0).prewarm_hot_cache() }
            });
            let h1 = s.spawn(move || {
                let ptr = p1_ptr;
                unsafe { (*ptr.0).prewarm_hot_cache() }
            });
            let h2 = s.spawn(move || {
                let ptr = p2_ptr;
                unsafe { (*ptr.0).prewarm_hot_cache() }
            });
            (
                h0.join().unwrap_or_else(|_| Err("stage0 prewarm thread panicked".into())),
                h1.join().unwrap_or_else(|_| Err("stage1 prewarm thread panicked".into())),
                h2.join().unwrap_or_else(|_| Err("stage2 prewarm thread panicked".into())),
            )
        });
        let p0 = r0?;
        let p1 = r1?;
        let p2 = r2?;
        self.prewarm_summary = [p0, p1, p2];
        Ok(self.prewarm_summary)
    }

    pub fn stage_cache_summaries(&self) -> [StageCacheSummary; 3] {
        let mk = |s: &HybridQwen4V17Engine<'_>| StageCacheSummary {
            capacity: s.hot_cache.total_capacity_slots(),
            occupied: s.hot_cache.occupied(),
            full_layers: s.hot_cache.full_layer_count(),
            total_layers: s.layers.len(),
            slot_stride_bytes: s.hot_cache.slot_stride_for_layer(0),
            hits: s.hot_cache.hits,
            misses: s.hot_cache.misses,
        };
        [mk(&self.stage0), mk(&self.stage1), mk(&self.stage2)]
    }

    pub fn set_use_vnni(&mut self, enabled: bool) {
        self.stage0.set_use_vnni(enabled);
        self.stage1.set_use_vnni(enabled);
        self.stage2.set_use_vnni(enabled);
    }

    pub fn use_vnni(&self) -> bool {
        self.stage0.use_vnni() && self.stage1.use_vnni() && self.stage2.use_vnni()
    }

    pub fn new_branch(
        &self,
        pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
    ) -> Result<TriCowBranch, String> {
        let b0 = self.stage0.new_branch(&mut pools.p0)?;
        let b1 = self.stage1.new_branch(&mut pools.p1)?;
        let b2 = self.stage2.new_branch(&mut pools.p2)?;
        Ok(TriCowBranch { b0, b1, b2 })
    }

    /// Park all 3 pipeline stages (`0..16`, `16..32`, `32..48`) completely to host DDR5 RAM
    /// and release EVERY GPU slab on all 3 GPUs (`0` slabs held while parked).
    pub fn park_branch_to_ddr5(
        &self,
        branch: TriCowBranch,
        pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
    ) -> Result<crate::state_tree::ParkedHybridState, String> {
        let stage0 = self.stage0.park_stage_to_ddr5(branch.b0, &mut pools.p0)?;
        let stage1 = self.stage1.park_stage_to_ddr5(branch.b1, &mut pools.p1)?;
        let stage2 = self.stage2.park_stage_to_ddr5(branch.b2, &mut pools.p2)?;
        Ok(crate::state_tree::ParkedHybridState::Tri {
            stage0,
            stage1,
            stage2,
        })
    }

    /// Wake a DDR5-parked 3-GPU hybrid state back onto GPU 0 + GPU 1 + GPU 2.
    pub fn wake_branch_from_ddr5(
        &self,
        parked: &crate::state_tree::ParkedHybridState,
        pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
    ) -> Result<TriCowBranch, String> {
        let crate::state_tree::ParkedHybridState::Tri {
            stage0,
            stage1,
            stage2,
        } = parked
        else {
            return Err("cannot wake non-Tri parked state onto TriQwen4Engine".into());
        };
        let b0 = self.stage0.wake_stage_from_ddr5(stage0, &mut pools.p0)?;
        let b1 = self.stage1.wake_stage_from_ddr5(stage1, &mut pools.p1)?;
        let b2 = self.stage2.wake_stage_from_ddr5(stage2, &mut pools.p2)?;
        Ok(TriCowBranch { b0, b1, b2 })
    }

    pub fn reset_cache_stats(&mut self) {
        self.stage0.hot_cache.reset_stats();
        self.stage1.hot_cache.reset_stats();
        self.stage2.hot_cache.reset_stats();
        self.stage0.reset_fast_path_stats();
        self.stage1.reset_fast_path_stats();
        self.stage2.reset_fast_path_stats();
    }

    pub fn combined_cache_stats(&self) -> (u64, u64, usize, u64, f64) {
        let hits = self.stage0.hot_cache.hits
            + self.stage1.hot_cache.hits
            + self.stage2.hot_cache.hits;
        let misses = self.stage0.hot_cache.misses
            + self.stage1.hot_cache.misses
            + self.stage2.hot_cache.misses;
        let occ = self.stage0.hot_cache.occupied()
            + self.stage1.hot_cache.occupied()
            + self.stage2.hot_cache.occupied();
        let evicts = self.stage0.hot_cache.evictions
            + self.stage1.hot_cache.evictions
            + self.stage2.hot_cache.evictions;
        let tot = hits + misses;
        let rate = if tot == 0 {
            0.0
        } else {
            (hits as f64) / (tot as f64)
        };
        (hits, misses, occ, evicts, rate)
    }

    pub fn set_kv_vram_page_budget(&mut self, page_pairs_per_gpu: usize) {
        self.stage0.kv_vram_page_budget = page_pairs_per_gpu;
        self.stage1.kv_vram_page_budget = page_pairs_per_gpu;
        self.stage2.kv_vram_page_budget = page_pairs_per_gpu;
    }

    pub fn reset_kv_tier_stats(&mut self) {
        self.stage0.kv_pages_spilled_to_ddr5 = 0;
        self.stage0.kv_pages_hydrated_from_ddr5 = 0;
        self.stage1.kv_pages_spilled_to_ddr5 = 0;
        self.stage1.kv_pages_hydrated_from_ddr5 = 0;
        self.stage2.kv_pages_spilled_to_ddr5 = 0;
        self.stage2.kv_pages_hydrated_from_ddr5 = 0;
    }

    pub fn kv_tier_stats(&self) -> (u64, u64) {
        (
            self.stage0.kv_pages_spilled_to_ddr5
                + self.stage1.kv_pages_spilled_to_ddr5
                + self.stage2.kv_pages_spilled_to_ddr5,
            self.stage0.kv_pages_hydrated_from_ddr5
                + self.stage1.kv_pages_hydrated_from_ddr5
                + self.stage2.kv_pages_hydrated_from_ddr5,
        )
    }

    pub fn flush_usb4_promotions(&mut self, max_per_turn: usize) -> Result<usize, String> {
        let f0 = self.stage0.flush_pending_usb4_promotions(max_per_turn)?;
        let f1 = self.stage1.flush_pending_usb4_promotions(max_per_turn)?;
        let f2 = self.stage2.flush_pending_usb4_promotions(max_per_turn)?;
        Ok(f0 + f1 + f2)
    }

    pub fn qsa_eviction_stats(&self) -> (u64, u64) {
        (
            self.stage0.qsa_evicted_blocks_total
                + self.stage1.qsa_evicted_blocks_total
                + self.stage2.qsa_evicted_blocks_total,
            self.stage0.qsa_sparse_steps
                + self.stage1.qsa_sparse_steps
                + self.stage2.qsa_sparse_steps,
        )
    }

    pub fn reset_qsa_eviction_stats(&mut self) {
        self.stage0.qsa_evicted_blocks_total = 0;
        self.stage1.qsa_evicted_blocks_total = 0;
        self.stage2.qsa_evicted_blocks_total = 0;
        self.stage0.qsa_sparse_steps = 0;
        self.stage1.qsa_sparse_steps = 0;
        self.stage2.qsa_sparse_steps = 0;
    }

    /// Batched prompt-chunk prefill across all 3 GPUs (`0..16` -> `16..32` -> `32..48 + LM`).
    pub fn prefill_tokens_batched(
        &mut self,
        tokens: &[u32],
        compute_last_lm_head: bool,
        download_last_logits: bool,
        pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
        branch: &mut TriCowBranch,
    ) -> Result<TriBatchPrefillResult, String> {
        if tokens.is_empty() {
            return Err("prefill_tokens_batched requires at least 1 token".into());
        }
        let t0 = Instant::now();
        let hc_dim = self.stage0.hc_mult * self.stage0.cfg.n_embd;
        let mut handoff_ms = 0.0f64;
        let mut peak_rss = current_vm_rss_mib();
        let mut next_token = 0u32;
        let mut logits = None;
        let mut chunks = 0usize;

        let chunk_cap = self.prefill_batch_cap.clamp(1, MAX_PREFILL_BATCH);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(chunk_cap);
            let chunk = &tokens[offset..offset + chunk_len];
            let is_last = offset + chunk_len == tokens.len();

            if chunk_len == 1 {
                let st = self.forward_token_serve_opts(
                    chunk[0],
                    is_last && compute_last_lm_head,
                    is_last && download_last_logits,
                    pools,
                    branch,
                )?;
                peak_rss = peak_rss.max(st.0.peak_rss_mib);
                handoff_ms += st.0.handoff_us / 1000.0;
                if is_last {
                    next_token = st.0.next_token;
                    logits = st.1;
                }
            } else {
                let slice_len = chunk_len * hc_dim;

                // Stage 0 (0..16)
                self.stage0.promote_on_miss = !self.freeze_promotions;
                let st0 = self.stage0.forward_stage_prefill_batch(
                    chunk,
                    None,
                    None,
                    false,
                    false,
                    &mut pools.p0,
                    &mut branch.b0,
                )?;

                let t_h01 = Instant::now();
                self.stage0.copy_batch_res_hc_dtoh_sync(
                    &mut self.pin_handoff_batch.as_mut_slice()[..slice_len],
                )?;
                self.stage1.copy_batch_res_hc_htod_sync(
                    &self.pin_handoff_batch.as_slice()[..slice_len],
                )?;
                let h01_ms = t_h01.elapsed().as_secs_f64() * 1000.0;
                handoff_ms += h01_ms;

                // Stage 1 (16..32)
                self.stage1.promote_on_miss = !self.freeze_promotions;
                let st1 = self.stage1.forward_stage_prefill_batch(
                    chunk,
                    Some(&self.pin_handoff_batch.as_slice()[..slice_len]),
                    None,
                    false,
                    false,
                    &mut pools.p1,
                    &mut branch.b1,
                )?;

                let t_h12 = Instant::now();
                self.stage1.copy_batch_res_hc_dtoh_sync(
                    &mut self.pin_handoff_batch.as_mut_slice()[..slice_len],
                )?;
                self.stage2.copy_batch_res_hc_htod_sync(
                    &self.pin_handoff_batch.as_slice()[..slice_len],
                )?;
                let h12_ms = t_h12.elapsed().as_secs_f64() * 1000.0;
                handoff_ms += h12_ms;

                // Stage 2 (32..48 + LM)
                self.stage2.promote_on_miss = !self.freeze_promotions;
                let st2 = self.stage2.forward_stage_prefill_batch(
                    chunk,
                    Some(&self.pin_handoff_batch.as_slice()[..slice_len]),
                    None,
                    is_last && compute_last_lm_head,
                    is_last && download_last_logits,
                    &mut pools.p2,
                    &mut branch.b2,
                )?;

                if std::env::var_os("CRUCIBLE_PROFILE").is_some() {
                    eprintln!(
                        "[prof:tri-prefill] chunk={} len={} s0={:.1}ms(cpu={:.1}ms sync={:.1}ms) s1={:.1}ms(cpu={:.1}ms sync={:.1}ms) s2={:.1}ms(cpu={:.1}ms sync={:.1}ms) ho={:.1}ms",
                        chunks,
                        chunk_len,
                        st0.total_ms,
                        st0.cpu_miss_ms,
                        st0.sync_wait_ms,
                        st1.total_ms,
                        st1.cpu_miss_ms,
                        st1.sync_wait_ms,
                        st2.total_ms,
                        st2.cpu_miss_ms,
                        st2.sync_wait_ms,
                        h01_ms + h12_ms,
                    );
                }

                peak_rss = peak_rss
                    .max(st0.peak_rss_mib)
                    .max(st1.peak_rss_mib)
                    .max(st2.peak_rss_mib)
                    .max(current_vm_rss_mib());
                if is_last {
                    next_token = st2.next_token;
                    logits = st2.logits;
                }
            }

            offset += chunk_len;
            chunks += 1;
        }

        Ok(TriBatchPrefillResult {
            next_token,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            handoff_ms,
            peak_rss_mib: peak_rss,
            chunks,
            logits,
        })
    }

    pub fn forward_token_serve(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
        branch: &mut TriCowBranch,
    ) -> Result<TriStepResult, String> {
        let (res, _) =
            self.forward_token_serve_opts(token_id, compute_lm_head, false, pools, branch)?;
        Ok(res)
    }

    pub fn forward_token_serve_opts(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        download_full_logits: bool,
        pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
        branch: &mut TriCowBranch,
    ) -> Result<(TriStepResult, Option<Vec<f32>>), String> {
        let t0 = Instant::now();

        // Stage 0 (0..16)
        self.stage0.promote_on_miss = !self.freeze_promotions;
        let m0_before = self.stage0.hot_cache.misses;
        let st0 = if stage_use_graph_k1(&self.stage0, self.last_k1_misses[0], self.freeze_promotions)
        {
            self.stage0.forward_stage_k1_graph(
                token_id,
                None,
                None,
                false,
                false,
                &mut pools.p0,
                &mut branch.b0,
            )?
        } else {
            self.stage0.forward_stage_k1_slow(
                token_id,
                None,
                None,
                false,
                false,
                &mut pools.p0,
                &mut branch.b0,
            )?
        };
        self.last_k1_misses[0] = self.stage0.hot_cache.misses - m0_before;

        let t_h01 = Instant::now();
        self.stage0
            .copy_res_hc_dtoh_sync(self.pin_handoff_k1.as_mut_slice())?;
        self.stage1
            .copy_res_hc_htod_sync(self.pin_handoff_k1.as_slice())?;
        let mut handoff_us = t_h01.elapsed().as_secs_f64() * 1e6;

        // Stage 1 (16..32)
        self.stage1.promote_on_miss = !self.freeze_promotions;
        let m1_before = self.stage1.hot_cache.misses;
        let st1 = if stage_use_graph_k1(&self.stage1, self.last_k1_misses[1], self.freeze_promotions)
        {
            self.stage1.forward_stage_k1_graph(
                token_id,
                Some(self.pin_handoff_k1.as_slice()),
                None,
                false,
                false,
                &mut pools.p1,
                &mut branch.b1,
            )?
        } else {
            self.stage1.forward_stage_k1_slow(
                token_id,
                Some(self.pin_handoff_k1.as_slice()),
                None,
                false,
                false,
                &mut pools.p1,
                &mut branch.b1,
            )?
        };
        self.last_k1_misses[1] = self.stage1.hot_cache.misses - m1_before;

        let t_h12 = Instant::now();
        self.stage1
            .copy_res_hc_dtoh_sync(self.pin_handoff_k1.as_mut_slice())?;
        self.stage2
            .copy_res_hc_htod_sync(self.pin_handoff_k1.as_slice())?;
        handoff_us += t_h12.elapsed().as_secs_f64() * 1e6;

        // Stage 2 (32..48 + LM)
        self.stage2.promote_on_miss = !self.freeze_promotions;
        let m2_before = self.stage2.hot_cache.misses;
        let st2 = if stage_use_graph_k1(&self.stage2, self.last_k1_misses[2], self.freeze_promotions)
        {
            self.stage2.forward_stage_k1_graph(
                token_id,
                Some(self.pin_handoff_k1.as_slice()),
                None,
                compute_lm_head,
                download_full_logits,
                &mut pools.p2,
                &mut branch.b2,
            )?
        } else {
            self.stage2.forward_stage_k1_slow(
                token_id,
                Some(self.pin_handoff_k1.as_slice()),
                None,
                compute_lm_head,
                download_full_logits,
                &mut pools.p2,
                &mut branch.b2,
            )?
        };
        self.last_k1_misses[2] = self.stage2.hot_cache.misses - m2_before;

        if std::env::var_os("CRUCIBLE_PROFILE").is_some() {
            eprintln!(
                "[prof:tri-k1] s0={:.1}ms(m={} g={}) s1={:.1}ms(m={} g={}) s2={:.1}ms(m={} g={}) ho={:.0}us tot={:.1}ms",
                st0.total_ms,
                self.last_k1_misses[0],
                st0.fast_path_hit as u8,
                st1.total_ms,
                self.last_k1_misses[1],
                st1.fast_path_hit as u8,
                st2.total_ms,
                self.last_k1_misses[2],
                st2.fast_path_hit as u8,
                handoff_us,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }

        Ok((
            TriStepResult {
                next_token: st2.next_token,
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                cpu_launch_ms: st0.cpu_launch_ms + st1.cpu_launch_ms + st2.cpu_launch_ms,
                graph_launch_us: st0.graph_launch_us + st1.graph_launch_us + st2.graph_launch_us,
                handoff_us,
                peak_rss_mib: st0
                    .peak_rss_mib
                    .max(st1.peak_rss_mib)
                    .max(st2.peak_rss_mib)
                    .max(current_vm_rss_mib()),
                fast_path_hit: st0.fast_path_hit && st1.fast_path_hit && st2.fast_path_hit,
            },
            st2.logits,
        ))
    }

    /// Zero-penalty `K=2` `MTP` verification across all 3 stages (`0..16` -> `16..32` -> `32..48 + LM`),
    /// returning exact post-`tok0` `TriCowBranch` for `O(1)` rejection recovery!
    pub fn forward_k2_serve_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
        branch: &mut TriCowBranch,
    ) -> Result<(TriK2Result, TriCowBranch), String> {
        let t0 = Instant::now();

        // Stage 0 (0..16)
        self.stage0.promote_on_miss = !self.freeze_promotions;
        let t_s0 = Instant::now();
        let (st0, mid0) = if stage_use_graph_k2(&self.stage0, self.freeze_promotions) {
            self.stage0.forward_stage_k2_graph_with_mid(
                tok0,
                tok1,
                None,
                None,
                false,
                &mut pools.p0,
                &mut branch.b0,
            )?
        } else {
            self.stage0.forward_stage_k2_slow_with_mid(
                tok0,
                tok1,
                None,
                None,
                false,
                &mut pools.p0,
                &mut branch.b0,
            )?
        };
        let s0_ms = t_s0.elapsed().as_secs_f64() * 1000.0;

        let t_h01 = Instant::now();
        self.stage0
            .copy_res_hc_k2_dtoh_sync(self.pin_handoff_k2.as_mut_slice())?;
        self.stage1
            .copy_res_hc_k2_htod_sync(self.pin_handoff_k2.as_slice())?;
        let mut handoff_us = t_h01.elapsed().as_secs_f64() * 1e6;

        // Stage 1 (16..32)
        self.stage1.promote_on_miss = !self.freeze_promotions;
        let t_s1 = Instant::now();
        let (st1, mid1) = if stage_use_graph_k2(&self.stage1, self.freeze_promotions) {
            self.stage1.forward_stage_k2_graph_with_mid(
                tok0,
                tok1,
                Some(self.pin_handoff_k2.as_slice()),
                None,
                false,
                &mut pools.p1,
                &mut branch.b1,
            )?
        } else {
            self.stage1.forward_stage_k2_slow_with_mid(
                tok0,
                tok1,
                Some(self.pin_handoff_k2.as_slice()),
                None,
                false,
                &mut pools.p1,
                &mut branch.b1,
            )?
        };
        let s1_ms = t_s1.elapsed().as_secs_f64() * 1000.0;

        let t_h12 = Instant::now();
        self.stage1
            .copy_res_hc_k2_dtoh_sync(self.pin_handoff_k2.as_mut_slice())?;
        self.stage2
            .copy_res_hc_k2_htod_sync(self.pin_handoff_k2.as_slice())?;
        handoff_us += t_h12.elapsed().as_secs_f64() * 1e6;

        // Stage 2 (32..48 + LM)
        self.stage2.promote_on_miss = !self.freeze_promotions;
        let t_s2 = Instant::now();
        let (st2, mid2) = if stage_use_graph_k2(&self.stage2, self.freeze_promotions) {
            self.stage2.forward_stage_k2_graph_with_mid(
                tok0,
                tok1,
                Some(self.pin_handoff_k2.as_slice()),
                None,
                true,
                &mut pools.p2,
                &mut branch.b2,
            )?
        } else {
            self.stage2.forward_stage_k2_slow_with_mid(
                tok0,
                tok1,
                Some(self.pin_handoff_k2.as_slice()),
                None,
                true,
                &mut pools.p2,
                &mut branch.b2,
            )?
        };
        let s2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;

        if std::env::var_os("CRUCIBLE_PROFILE").is_some() {
            eprintln!(
                "[prof:tri-k2] s0={:.1}ms(m={} g={}) s1={:.1}ms(m={} g={}) s2={:.1}ms(m={} g={}) ho={:.0}us tot={:.1}ms",
                s0_ms,
                self.stage0.last_k2_misses,
                st0.fast_path_hit as u8,
                s1_ms,
                self.stage1.last_k2_misses,
                st1.fast_path_hit as u8,
                s2_ms,
                self.stage2.last_k2_misses,
                st2.fast_path_hit as u8,
                handoff_us,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }

        Ok((
            TriK2Result {
                target_1: st2.target_1,
                bonus_2: st2.bonus_2,
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                cpu_launch_ms: st0.cpu_launch_ms + st1.cpu_launch_ms + st2.cpu_launch_ms,
                graph_launch_us: st0.graph_launch_us + st1.graph_launch_us + st2.graph_launch_us,
                handoff_us,
                peak_rss_mib: st0
                    .peak_rss_mib
                    .max(st1.peak_rss_mib)
                    .max(st2.peak_rss_mib)
                    .max(current_vm_rss_mib()),
                fast_path_hit: st0.fast_path_hit && st1.fast_path_hit && st2.fast_path_hit,
            },
            TriCowBranch {
                b0: mid0,
                b1: mid1,
                b2: mid2,
            },
        ))
    }

    /// Run `blk.48` `MTP` draft `100%` locally on GPU 2 (`stage2`) — zero cross-GPU traffic!
    pub fn run_mtp_draft(
        &mut self,
        next_tok: u32,
        res_slot: usize,
        trunk_pos: usize,
        pools: &mut TriSlabPools<'c0, 'c1, 'c2>,
        branch: &mut TriCowBranch,
    ) -> Result<MtpDraftResult, String> {
        self.stage2
            .run_mtp_draft(next_tok, res_slot, trunk_pos, &mut pools.p2, &mut branch.b2)
    }
}
