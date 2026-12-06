//! V17 Deliverable 1 (Dual-GPU): Live Dual-RTX-5090 Pipeline-Parallel `125B` `Qwen3.8-Flash-Next`
//! with Static `cuGraphExec` Replay for BOTH `K=1` AND **`K=2` `MTP` Zero-Penalty Speculative Decoding**!
//!
//! - GPU 0 (`0000:01:00.0`, Gen5×16): layers `0..24`, `24.0 GiB` `HotExpertCache` (`6,144` slots)
//! - GPU 1 (`0000:19:00.0`, USB4/TB5): layers `24..48` + `LM head` + `blk.48` `MTP`, `24.0 GiB` `HotExpertCache` (`6,144` slots)
//! - Combined GDDR7 hot-expert cache: **`48.0 GiB` (`12,288` slots = `50.0%` of all `24,576` experts)**
//! - `K=1` handoff: `40 KiB` (`4 × 2,560` FP32 `res_hc`)
//! - `K=2` `MTP` handoff: `80 KiB` (`2 × 40 KiB` `res_hc`), with `MTP` drafting 100% local on GPU 1!
//! - Leaves `0000:49:00.0` completely untouched.

use std::sync::Arc;
use std::time::Instant;

use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::current_vm_rss_mib;

use crate::cuda_driver::{CudaContext, CudaModule, PinnedBuf};
use crate::engine::{
    gguf_trunk_layer_count, partition_layers, GpuSlabPool, HybridCowBranch, HybridQwen4V17Engine,
    MtpDraftResult, MAX_PREFILL_BATCH,
};

/// `5,632` × `4 MiB` = `22.0 GiB` per RTX 5090 (`44.0 GiB` / `11,264` slots combined),
/// leaving `> 6 GiB` headroom per GPU for `MAX_SEQ_LEN = 4096` + `8` LRU CoW prefix cache branches.
pub const DUAL_SLOTS_PER_GPU: usize = 5632;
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
    pub cpu_launch_ms: f64,
    pub graph_launch_us: f64,
    pub handoff_us: f64,
    pub peak_rss_mib: f64,
    pub fast_path_hit: bool,
}

#[allow(dead_code)]
pub struct DualK2Result {
    pub target_1: u32,
    pub bonus_2: u32,
    pub total_ms: f64,
    pub cpu_launch_ms: f64,
    pub graph_launch_us: f64,
    pub handoff_us: f64,
    pub peak_rss_mib: f64,
    pub fast_path_hit: bool,
}

pub struct DualBatchPrefillResult {
    pub next_token: u32,
    pub total_ms: f64,
    pub handoff_ms: f64,
    pub peak_rss_mib: f64,
    pub chunks: usize,
    pub logits: Option<Vec<f32>>,
}

pub struct DualQwen4V17Engine<'c0, 'c1> {
    pub stage0: HybridQwen4V17Engine<'c0>,
    pub stage1: HybridQwen4V17Engine<'c1>,
    pin_handoff_k1: PinnedBuf<'c0, f32>,
    pin_handoff_k2: PinnedBuf<'c0, f32>,
    pin_handoff_batch: PinnedBuf<'c0, f32>,
    pub freeze_promotions: bool,
    pub prefill_batch_cap: usize,
}

impl<'c0, 'c1> DualQwen4V17Engine<'c0, 'c1> {
    pub fn load(
        ctx0: &'c0 CudaContext,
        mod0: &CudaModule<'c0>,
        ctx1: &'c1 CudaContext,
        mod1: &CudaModule<'c1>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        slots_per_gpu: usize,
    ) -> Result<Self, String> {
        let n_trunk = gguf_trunk_layer_count(&gguf)?;
        let parts = partition_layers(n_trunk, 2);
        let (s0_start, s0_end) = parts[0];
        let (s1_start, s1_end) = parts[1];

        ctx0.set_current()?;
        let stage0 = HybridQwen4V17Engine::load_stage(
            ctx0,
            mod0,
            Arc::clone(&gguf),
            cpu_threads,
            slots_per_gpu,
            s0_start,
            s0_end,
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
            gguf,
            cpu_threads,
            slots_per_gpu,
            s1_start,
            s1_end,
            true,
        )?;
        // V21 USB4/TB5 cold-decode stall fix: on GPU 1 (`0000:19:00.0`), evaluate misses via
        // 24-thread AVX-512 `MoeThreadPool` (`< 0.5 ms`, `10 KiB` H2D) and defer promotion until
        // hit count >= 2 (flushed cleanly between turns), eliminating `5.5 ms/expert` USB4 stalls!
        stage1.usb4_promote_threshold = 2;

        Ok(Self {
            stage0,
            stage1,
            pin_handoff_k1,
            pin_handoff_k2,
            pin_handoff_batch,
            freeze_promotions: false,
            prefill_batch_cap: MAX_PREFILL_BATCH,
        })
    }

    pub fn set_use_vnni(&mut self, enabled: bool) {
        self.stage0.set_use_vnni(enabled);
        self.stage1.set_use_vnni(enabled);
    }

    pub fn prewarm_hot_cache(&mut self) -> Result<[(usize, usize, f64); 2], String> {
        struct SendEnginePtr<T>(*mut T);
        unsafe impl<T> Send for SendEnginePtr<T> {}

        let p0_ptr = SendEnginePtr(&mut self.stage0 as *mut HybridQwen4V17Engine<'c0>);
        let p1_ptr = SendEnginePtr(&mut self.stage1 as *mut HybridQwen4V17Engine<'c1>);

        let (r0, r1) = std::thread::scope(|s| {
            let h0 = s.spawn(move || {
                let ptr = p0_ptr;
                unsafe { (*ptr.0).prewarm_hot_cache() }
            });
            let h1 = s.spawn(move || {
                let ptr = p1_ptr;
                unsafe { (*ptr.0).prewarm_hot_cache() }
            });
            (
                h0.join().unwrap_or_else(|_| Err("stage0 prewarm thread panicked".into())),
                h1.join().unwrap_or_else(|_| Err("stage1 prewarm thread panicked".into())),
            )
        });
        Ok([r0?, r1?])
    }

    pub fn use_vnni(&self) -> bool {
        self.stage0.use_vnni() && self.stage1.use_vnni()
    }

    pub fn new_branch(&self, pools: &mut DualSlabPools<'c0, 'c1>) -> Result<DualCowBranch, String> {
        let b0 = self.stage0.new_branch(&mut pools.p0)?;
        let b1 = self.stage1.new_branch(&mut pools.p1)?;
        Ok(DualCowBranch { b0, b1 })
    }

    /// Park both pipeline stages (`0..24` on GPU 0 + `24..48` on GPU 1) completely to host DDR5
    /// RAM and release EVERY GPU slab on both GPUs (`0` slabs held while parked).
    pub fn park_branch_to_ddr5(
        &self,
        branch: DualCowBranch,
        pools: &mut DualSlabPools<'c0, 'c1>,
    ) -> Result<crate::state_tree::ParkedHybridState, String> {
        let stage0 = self.stage0.park_stage_to_ddr5(branch.b0, &mut pools.p0)?;
        let stage1 = self.stage1.park_stage_to_ddr5(branch.b1, &mut pools.p1)?;
        Ok(crate::state_tree::ParkedHybridState::Dual { stage0, stage1 })
    }

    /// Wake a DDR5-parked dual-GPU hybrid state back onto GPU 0 + GPU 1.
    pub fn wake_branch_from_ddr5(
        &self,
        parked: &crate::state_tree::ParkedHybridState,
        pools: &mut DualSlabPools<'c0, 'c1>,
    ) -> Result<DualCowBranch, String> {
        let crate::state_tree::ParkedHybridState::Dual { stage0, stage1 } = parked else {
            return Err("cannot wake Single parked state onto DualQwen4V17Engine".into());
        };
        let b0 = self.stage0.wake_stage_from_ddr5(stage0, &mut pools.p0)?;
        let b1 = self.stage1.wake_stage_from_ddr5(stage1, &mut pools.p1)?;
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

    pub fn set_kv_vram_page_budget(&mut self, page_pairs_per_gpu: usize) {
        self.stage0.kv_vram_page_budget = page_pairs_per_gpu;
        self.stage1.kv_vram_page_budget = page_pairs_per_gpu;
    }

    pub fn reset_kv_tier_stats(&mut self) {
        self.stage0.kv_pages_spilled_to_ddr5 = 0;
        self.stage0.kv_pages_hydrated_from_ddr5 = 0;
        self.stage1.kv_pages_spilled_to_ddr5 = 0;
        self.stage1.kv_pages_hydrated_from_ddr5 = 0;
    }

    /// Returns `(kv_pages_spilled_to_ddr5, kv_pages_hydrated_from_ddr5)` across both GPUs.
    pub fn kv_tier_stats(&self) -> (u64, u64) {
        (
            self.stage0.kv_pages_spilled_to_ddr5 + self.stage1.kv_pages_spilled_to_ddr5,
            self.stage0.kv_pages_hydrated_from_ddr5 + self.stage1.kv_pages_hydrated_from_ddr5,
        )
    }

    /// V21 Batched Prompt-Chunk Prefill (`B <= 64`):
    /// Processes `tokens` in `MAX_PREFILL_BATCH`-token chunks using weight-reuse `sm_120` GEMMs,
    /// batched GPU indirect cached MoE, group-by-expert AVX-512 CPU MoE, and a single `<= 2.5 MiB`
    /// pinned handoff per chunk between GPU 0 (`0..24`) and GPU 1 (`24..48`).
    pub fn prefill_tokens_batched(
        &mut self,
        tokens: &[u32],
        compute_last_lm_head: bool,
        download_last_logits: bool,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<DualBatchPrefillResult, String> {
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

                let t_h = Instant::now();
                let slice_len = chunk_len * hc_dim;
                self.stage0.copy_batch_res_hc_dtoh_sync(
                    &mut self.pin_handoff_batch.as_mut_slice()[..slice_len],
                )?;
                self.stage1.copy_batch_res_hc_htod_sync(
                    &self.pin_handoff_batch.as_slice()[..slice_len],
                )?;
                handoff_ms += t_h.elapsed().as_secs_f64() * 1000.0;

                self.stage1.promote_on_miss = !self.freeze_promotions;
                let st1 = self.stage1.forward_stage_prefill_batch(
                    chunk,
                    Some(&self.pin_handoff_batch.as_slice()[..slice_len]),
                    None,
                    is_last && compute_last_lm_head,
                    is_last && download_last_logits,
                    &mut pools.p1,
                    &mut branch.b1,
                )?;
                if std::env::var_os("CRUCIBLE_PROFILE").is_some() {
                    eprintln!(
                        "[prof:prefill] chunk={} len={} s0_tot={:.1}ms(cpu={:.1}ms sync={:.1}ms occ={}) s1_tot={:.1}ms(cpu={:.1}ms sync={:.1}ms occ={}) handoff={:.1}ms",
                        chunks, chunk_len, st0.total_ms, st0.cpu_miss_ms, st0.sync_wait_ms, self.stage0.hot_cache.occupied(),
                        st1.total_ms, st1.cpu_miss_ms, st1.sync_wait_ms, self.stage1.hot_cache.occupied(),
                        t_h.elapsed().as_secs_f64() * 1000.0
                    );
                }
                peak_rss = peak_rss
                    .max(st0.peak_rss_mib)
                    .max(st1.peak_rss_mib)
                    .max(current_vm_rss_mib());
                if is_last {
                    next_token = st1.next_token;
                    logits = st1.logits;
                }
            }

            offset += chunk_len;
            chunks += 1;
        }

        Ok(DualBatchPrefillResult {
            next_token,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            handoff_ms,
            peak_rss_mib: peak_rss,
            chunks,
            logits,
        })
    }

    pub fn prefill_vision_chunk(
        &mut self,
        vis: &crate::mmproj::EncodedVisionChunk,
        compute_last_lm_head: bool,
        download_last_logits: bool,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<(u32, Option<Vec<f32>>), String> {
        let hc_dim = self.stage0.hc_mult * self.stage0.cfg.n_embd;
        let slice_len = vis.n_tokens() * hc_dim;
        self.stage0.promote_on_miss = !self.freeze_promotions;
        self.stage0.forward_stage_vision_batch(
            vis,
            None,
            None,
            false,
            false,
            &mut pools.p0,
            &mut branch.b0,
        )?;
        self.stage0.copy_batch_res_hc_dtoh_sync(
            &mut self.pin_handoff_batch.as_mut_slice()[..slice_len],
        )?;
        self.stage1.copy_batch_res_hc_htod_sync(
            &self.pin_handoff_batch.as_slice()[..slice_len],
        )?;
        self.stage1.promote_on_miss = !self.freeze_promotions;
        let st1 = self.stage1.forward_stage_vision_batch(
            vis,
            Some(&self.pin_handoff_batch.as_slice()[..slice_len]),
            None,
            compute_last_lm_head,
            download_last_logits,
            &mut pools.p1,
            &mut branch.b1,
        )?;
        Ok((st1.next_token, st1.logits))
    }

    pub fn flush_usb4_promotions(&mut self, max_per_turn: usize) -> Result<usize, String> {
        let f0 = self.stage0.flush_pending_usb4_promotions(max_per_turn)?;
        let f1 = self.stage1.flush_pending_usb4_promotions(max_per_turn)?;
        Ok(f0 + f1)
    }

    pub fn qsa_eviction_stats(&self) -> (u64, u64) {
        (
            self.stage0.qsa_evicted_blocks_total + self.stage1.qsa_evicted_blocks_total,
            self.stage0.qsa_sparse_steps + self.stage1.qsa_sparse_steps,
        )
    }

    pub fn reset_qsa_eviction_stats(&mut self) {
        self.stage0.qsa_evicted_blocks_total = 0;
        self.stage1.qsa_evicted_blocks_total = 0;
        self.stage0.qsa_sparse_steps = 0;
        self.stage1.qsa_sparse_steps = 0;
    }

    /// USB4/TB5-aware serving step (eliminates cold-decode `5.5 ms/expert` USB4 stall!):
    /// - GPU 0 (`Gen5×16`): promotes experts cleanly and runs `cuGraphExec` once warm.
    /// - GPU 1 (`USB4/TB5`): evaluates misses on 24-thread AVX-512 `MoeThreadPool` (`< 0.5 ms`,
    ///   `10 KiB` H2D) and only queues experts hit `>= 2` times for bounded between-turn flushing.
    pub fn forward_token_serve(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<DualStepResult, String> {
        let (res, _) = self.forward_token_serve_opts(token_id, compute_lm_head, false, pools, branch)?;
        Ok(res)
    }

    pub fn forward_token_serve_opts(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        download_full_logits: bool,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<(DualStepResult, Option<Vec<f32>>), String> {
        let t0 = Instant::now();
        self.stage0.promote_on_miss = !self.freeze_promotions;
        let st0 = if self.freeze_promotions || self.stage0.hot_cache.occupied() < 1200 {
            self.stage0.forward_stage_k1_slow(
                token_id,
                None,
                None,
                false,
                false,
                &mut pools.p0,
                &mut branch.b0,
            )?
        } else {
            self.stage0.forward_stage_k1_graph(
                token_id,
                None,
                None,
                false,
                false,
                &mut pools.p0,
                &mut branch.b0,
            )?
        };

        let t_h = Instant::now();
        self.stage0.copy_res_hc_dtoh_sync(self.pin_handoff_k1.as_mut_slice())?;
        self.stage1.copy_res_hc_htod_sync(self.pin_handoff_k1.as_slice())?;
        let handoff_us = t_h.elapsed().as_secs_f64() * 1000.0 * 1000.0;

        self.stage1.promote_on_miss = !self.freeze_promotions;
        let st1 = if self.freeze_promotions || self.stage1.hot_cache.occupied() < 1500 {
            // Avoid speculative graph rollback overhead while GPU 1's USB4 cache is cold;
            // `usb4_promote_threshold = 2` evaluates misses via AVX-512 with 0 USB4 stalls!
            self.stage1.forward_stage_k1_slow(
                token_id,
                Some(self.pin_handoff_k1.as_slice()),
                None,
                compute_lm_head,
                download_full_logits,
                &mut pools.p1,
                &mut branch.b1,
            )?
        } else {
            self.stage1.forward_stage_k1_graph(
                token_id,
                Some(self.pin_handoff_k1.as_slice()),
                None,
                compute_lm_head,
                download_full_logits,
                &mut pools.p1,
                &mut branch.b1,
            )?
        };

        Ok((
            DualStepResult {
                next_token: st1.next_token,
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                cpu_launch_ms: st0.cpu_launch_ms + st1.cpu_launch_ms,
                graph_launch_us: st0.graph_launch_us + st1.graph_launch_us,
                handoff_us,
                peak_rss_mib: st0.peak_rss_mib.max(st1.peak_rss_mib).max(current_vm_rss_mib()),
                fast_path_hit: st0.fast_path_hit && st1.fast_path_hit,
            },
            st1.logits,
        ))
    }

    /// USB4-aware `K=2` `MTP` verification with zero-penalty post-`tok0` `DualCowBranch` reuse!
    pub fn forward_k2_serve_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<(DualK2Result, DualCowBranch), String> {
        let t0 = Instant::now();
        self.stage0.promote_on_miss = !self.freeze_promotions;
        let t_s0 = Instant::now();
        let (st0, mid0) = if self.freeze_promotions
            || self.stage0.hot_cache.occupied() < 1200
            || self.stage0.last_k2_misses > 0
        {
            self.stage0.forward_stage_k2_slow_with_mid(
                tok0,
                tok1,
                None,
                None,
                false,
                &mut pools.p0,
                &mut branch.b0,
            )?
        } else {
            self.stage0.forward_stage_k2_graph_with_mid(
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

        let t_h = Instant::now();
        self.stage0.copy_res_hc_k2_dtoh_sync(self.pin_handoff_k2.as_mut_slice())?;
        self.stage1.copy_res_hc_k2_htod_sync(self.pin_handoff_k2.as_slice())?;
        let handoff_us = t_h.elapsed().as_secs_f64() * 1e6;

        self.stage1.promote_on_miss = !self.freeze_promotions;
        let t_s1 = Instant::now();
        let (st1, mid1) = if self.freeze_promotions
            || self.stage1.hot_cache.occupied() < 1500
            || self.stage1.last_k2_misses > 0
        {
            self.stage1.forward_stage_k2_slow_with_mid(
                tok0,
                tok1,
                Some(self.pin_handoff_k2.as_slice()),
                None,
                true,
                &mut pools.p1,
                &mut branch.b1,
            )?
        } else {
            self.stage1.forward_stage_k2_graph_with_mid(
                tok0,
                tok1,
                Some(self.pin_handoff_k2.as_slice()),
                None,
                true,
                &mut pools.p1,
                &mut branch.b1,
            )?
        };
        let s1_ms = t_s1.elapsed().as_secs_f64() * 1000.0;
        if std::env::var_os("CRUCIBLE_PROFILE").is_some() {
            eprintln!(
                "[prof:k2] s0={:.1}ms(miss={}) s1={:.1}ms(miss={}) ho={:.0}us tot={:.1}ms",
                s0_ms, self.stage0.last_k2_misses, s1_ms, self.stage1.last_k2_misses, handoff_us,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }

        Ok((
            DualK2Result {
                target_1: st1.target_1,
                bonus_2: st1.bonus_2,
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                cpu_launch_ms: st0.cpu_launch_ms + st1.cpu_launch_ms,
                graph_launch_us: st0.graph_launch_us + st1.graph_launch_us,
                handoff_us,
                peak_rss_mib: st0.peak_rss_mib.max(st1.peak_rss_mib).max(current_vm_rss_mib()),
                fast_path_hit: st0.fast_path_hit && st1.fast_path_hit,
            },
            DualCowBranch { b0: mid0, b1: mid1 },
        ))
    }

    pub fn run_mtp_draft(
        &mut self,
        next_tok: u32,
        res_slot: usize,
        trunk_pos: usize,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<MtpDraftResult, String> {
        self.stage1
            .run_mtp_draft(next_tok, res_slot, trunk_pos, &mut pools.p1, &mut branch.b1)
    }

    /// Execute 1 full `48`-layer `125B` token via static `cuGraphExec` across GPU 0 (`0..24`)
    /// -> `40 KiB` pinned handoff -> GPU 1 (`24..48 + LM`).
    pub fn forward_token_graph(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<DualStepResult, String> {
        let t0 = Instant::now();
        let st0 = self.stage0.forward_stage_k1_graph(
            token_id,
            None,
            None,
            false,
            false,
            &mut pools.p0,
            &mut branch.b0,
        )?;

        let t_h = Instant::now();
        self.stage0.copy_res_hc_dtoh_sync(self.pin_handoff_k1.as_mut_slice())?;
        self.stage1.copy_res_hc_htod_sync(self.pin_handoff_k1.as_slice())?;
        let handoff_us = t_h.elapsed().as_secs_f64() * 1e6;

        let st1 = self.stage1.forward_stage_k1_graph(
            token_id,
            Some(self.pin_handoff_k1.as_slice()),
            None,
            compute_lm_head,
            false,
            &mut pools.p1,
            &mut branch.b1,
        )?;

        Ok(DualStepResult {
            next_token: st1.next_token,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            cpu_launch_ms: st0.cpu_launch_ms + st1.cpu_launch_ms,
            graph_launch_us: st0.graph_launch_us + st1.graph_launch_us,
            handoff_us,
            peak_rss_mib: st0.peak_rss_mib.max(st1.peak_rss_mib).max(current_vm_rss_mib()),
            fast_path_hit: st0.fast_path_hit && st1.fast_path_hit,
        })
    }

    /// Execute batched `K=2` (`[tok0, tok1]`) via static `cuGraphExec` across GPU 0 (`0..24`)
    /// -> `80 KiB` pinned handoff -> GPU 1 (`24..48 + LM`), returning exact post-`tok0` `DualCowBranch`!
    pub fn forward_k2_graph_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        pools: &mut DualSlabPools<'c0, 'c1>,
        branch: &mut DualCowBranch,
    ) -> Result<(DualK2Result, DualCowBranch), String> {
        let t0 = Instant::now();
        let (st0, mid0) = self.stage0.forward_stage_k2_graph_with_mid(
            tok0,
            tok1,
            None,
            None,
            false,
            &mut pools.p0,
            &mut branch.b0,
        )?;

        let t_h = Instant::now();
        self.stage0.copy_res_hc_k2_dtoh_sync(self.pin_handoff_k2.as_mut_slice())?;
        self.stage1.copy_res_hc_k2_htod_sync(self.pin_handoff_k2.as_slice())?;
        let handoff_us = t_h.elapsed().as_secs_f64() * 1e6;

        let (st1, mid1) = self.stage1.forward_stage_k2_graph_with_mid(
            tok0,
            tok1,
            Some(self.pin_handoff_k2.as_slice()),
            None,
            true,
            &mut pools.p1,
            &mut branch.b1,
        )?;

        Ok((
            DualK2Result {
                target_1: st1.target_1,
                bonus_2: st1.bonus_2,
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                cpu_launch_ms: st0.cpu_launch_ms + st1.cpu_launch_ms,
                graph_launch_us: st0.graph_launch_us + st1.graph_launch_us,
                handoff_us,
                peak_rss_mib: st0.peak_rss_mib.max(st1.peak_rss_mib).max(current_vm_rss_mib()),
                fast_path_hit: st0.fast_path_hit && st1.fast_path_hit,
            },
            DualCowBranch { b0: mid0, b1: mid1 },
        ))
    }
}

#[allow(dead_code)]
pub struct DualK1GraphMetrics {
    pub gen_tokens: Vec<u32>,
    pub gen_text: String,
    pub decode_tps: f64,
    pub avg_total_ms: f64,
    pub avg_cpu_launch_ms: f64,
    pub avg_graph_launch_us: f64,
    pub avg_handoff_us: f64,
    pub graph_replays: u64,
    pub graph_rollbacks: u64,
    pub hit_rate: f64,
    pub evictions: u64,
    pub peak_rss_mib: f64,
}

pub fn run_dual_k1_graph<'c0, 'c1>(
    eng: &mut DualQwen4V17Engine<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    pools: &mut DualSlabPools<'c0, 'c1>,
    prompt: &str,
    n_predict: usize,
) -> Result<DualK1GraphMetrics, String> {
    let prompt_ids = tok.encode(prompt, false);
    let mut branch = eng.new_branch(pools)?;
    let mut peak_rss = current_vm_rss_mib();

    let mut first_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let st = eng.forward_token_graph(tid, is_last, pools, &mut branch)?;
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
    let mut cpu_ms_sum = 0.0;
    let mut gl_us_sum = 0.0;
    let mut ho_us_sum = 0.0;
    let mut fast_hits = 0u64;

    for _ in 0..n_dec {
        let in_tok = *gen_tokens.last().unwrap();
        let st = eng.forward_token_graph(in_tok, true, pools, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        tot_ms_sum += st.total_ms;
        if st.fast_path_hit {
            cpu_ms_sum += st.cpu_launch_ms;
            gl_us_sum += st.graph_launch_us;
            fast_hits += 1;
        }
        ho_us_sum += st.handoff_us;
        gen_tokens.push(st.next_token);
    }

    let denom = n_dec.max(1) as f64;
    let avg_total_ms = tot_ms_sum / denom;
    let decode_tps = 1000.0 / avg_total_ms.max(1e-6);
    let (_hits, _misses, _occ, evictions, hit_rate) = eng.combined_cache_stats();
    let graph_replays = eng.stage0.graph_replays.min(eng.stage1.graph_replays);
    let graph_rollbacks = eng.stage0.graph_rollbacks + eng.stage1.graph_rollbacks;
    let gen_text = tok.decode(&gen_tokens);
    branch.release(pools);

    Ok(DualK1GraphMetrics {
        gen_tokens,
        gen_text,
        decode_tps,
        avg_total_ms,
        avg_cpu_launch_ms: cpu_ms_sum / (fast_hits.max(1) as f64),
        avg_graph_launch_us: gl_us_sum / (fast_hits.max(1) as f64),
        avg_handoff_us: ho_us_sum / denom,
        graph_replays,
        graph_rollbacks,
        hit_rate,
        evictions,
        peak_rss_mib: peak_rss,
    })
}

#[allow(dead_code)]
pub struct DualK2MtpMetrics {
    pub gen_tokens: Vec<u32>,
    pub gen_text: String,
    pub decode_tps: f64,
    pub drafts: usize,
    pub accepts: usize,
    pub rejects: usize,
    pub accept_rate: f64,
    pub avg_mtp_ms: f64,
    pub avg_k2_cpu_launch_ms: f64,
    pub avg_k2_graph_launch_us: f64,
    pub avg_handoff_us: f64,
    pub graph_rollbacks: u64,
    pub evictions: u64,
    pub hit_rate: f64,
    pub peak_rss_mib: f64,
}

/// Live Dual-5090 (`48 GiB`) `K=2` `MTP` Zero-Penalty Speculative Decoding via static `cuGraphExec`!
pub fn run_dual_k2_mtp_graph<'c0, 'c1>(
    eng: &mut DualQwen4V17Engine<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    pools: &mut DualSlabPools<'c0, 'c1>,
    prompt: &str,
    n_predict: usize,
) -> Result<DualK2MtpMetrics, String> {
    let prompt_ids = tok.encode(prompt, false);
    let mut branch = eng.new_branch(pools)?;
    let mut peak_rss = current_vm_rss_mib();

    let mut first_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let st = eng.forward_token_graph(tid, is_last, pools, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        if is_last {
            first_tok = st.next_token;
        }
    }

    eng.reset_cache_stats();
    let mut gen_tokens = Vec::with_capacity(n_predict + 2);
    gen_tokens.push(first_tok);
    let mut res_slot = 0usize;
    let mut drafts = 0usize;
    let mut accepts = 0usize;
    let mut rejects = 0usize;
    let mut mtp_ms_sum = 0.0f64;
    let mut cpu_ms_sum = 0.0f64;
    let mut gl_us_sum = 0.0f64;
    let mut ho_us_sum = 0.0f64;
    let mut k2_fast_hits = 0u64;
    let mut k2_steps = 0usize;

    let t_dec = Instant::now();
    while gen_tokens.len() < n_predict {
        let cur_tok = *gen_tokens.last().unwrap();
        let trunk_pos = branch.b1.rope_pos.saturating_sub(1);
        // `MTP` draft runs 100% locally on GPU 1 (`0000:19:00.0`) — ZERO cross-GPU traffic!
        let mtp_res = eng.stage1.run_mtp_draft(cur_tok, res_slot, trunk_pos, &mut pools.p1, &mut branch.b1)?;
        drafts += 1;
        mtp_ms_sum += mtp_res.mtp_ms;

        if gen_tokens.len() + 1 >= n_predict {
            // Only 1 token left -> single K=1 graph step
            let st = eng.forward_token_graph(cur_tok, true, pools, &mut branch)?;
            peak_rss = peak_rss.max(st.peak_rss_mib);
            if st.next_token == mtp_res.draft_token {
                accepts += 1;
            } else {
                rejects += 1;
            }
            gen_tokens.push(st.next_token);
            break;
        }

        let (k2, mut branch_mid) = eng.forward_k2_graph_with_mid(cur_tok, mtp_res.draft_token, pools, &mut branch)?;
        peak_rss = peak_rss.max(k2.peak_rss_mib);
        ho_us_sum += k2.handoff_us;
        k2_steps += 1;
        if k2.fast_path_hit {
            cpu_ms_sum += k2.cpu_launch_ms;
            gl_us_sum += k2.graph_launch_us;
            k2_fast_hits += 1;
        }

        if k2.target_1 == mtp_res.draft_token {
            // ACCEPT! Drop `branch_mid`, commit both tokens (`res_slot = 1`)!
            branch_mid.release(pools);
            accepts += 1;
            gen_tokens.push(k2.target_1);
            if gen_tokens.len() < n_predict {
                gen_tokens.push(k2.bonus_2);
            }
            res_slot = 1;
        } else {
            // REJECT! Zero-penalty commit of `branch_mid` on BOTH GPUs — ZERO `K=1` reruns!
            branch_mid.b1.mtp_kv_len = branch.b1.mtp_kv_len;
            branch.release(pools);
            branch = branch_mid;
            rejects += 1;
            gen_tokens.push(k2.target_1);
            res_slot = 0;
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let n_emitted = gen_tokens.len().saturating_sub(1);
    let decode_tps = (n_emitted as f64) / dec_s.max(1e-6);

    let (_hits, _misses, _occ, evictions, hit_rate) = eng.combined_cache_stats();
    let graph_rollbacks = eng.stage0.graph_rollbacks + eng.stage1.graph_rollbacks;
    let gen_text = tok.decode(&gen_tokens);
    branch.release(pools);

    Ok(DualK2MtpMetrics {
        gen_tokens,
        gen_text,
        decode_tps,
        drafts,
        accepts,
        rejects,
        accept_rate: if drafts == 0 { 0.0 } else { (accepts as f64) / (drafts as f64) },
        avg_mtp_ms: mtp_ms_sum / (drafts.max(1) as f64),
        avg_k2_cpu_launch_ms: cpu_ms_sum / (k2_fast_hits.max(1) as f64),
        avg_k2_graph_launch_us: gl_us_sum / (k2_fast_hits.max(1) as f64),
        avg_handoff_us: ho_us_sum / (k2_steps.max(1) as f64),
        graph_rollbacks,
        evictions,
        hit_rate,
        peak_rss_mib: peak_rss,
    })
}
