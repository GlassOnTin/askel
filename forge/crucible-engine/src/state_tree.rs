//! Hybrid `36×SSM + 12×KV` Copy-on-Write State Tree, GPU Slab Pool, Tiered GDDR7<->DDR5
//! KV Paging, and [`CowStateApi`] boundary.
//!
//! Ownership invariant: every mutable GPU slab (`SSM` recurrent state, `SSM` conv buffer,
//! `PLE` conv buffer, paged `FP16` K/V/indexer slabs) is reference-counted in [`GpuSlabPool`].
//! [`HybridCowBranch::fork`] increments refcounts in `O(1)` metadata time without copying
//! tensor memory; writes copy-on-write only when `refcount > 1`.

use std::collections::HashMap;
use std::sync::Arc;

use crucible_runtime::qwen4_block::Qwen4Config;

use crate::cuda_driver::{CUdeviceptr, CUstream, CudaContext, DevBuf};
use crate::paged_kv::{PagedKvSlot, KV_PAGE_TOKENS, QSA_BLOCKS_PER_PAGE, QSA_POOL_RATIO};

/// Documented Copy-on-Write hybrid-state management surface (`V23`).
///
/// Abstracts branch creation, `O(1)` metadata fork, explicit rollback/release, slab leak
/// accounting, and GDDR7<->DDR5 tiered KV budgeting across single-GPU and dual-GPU engines.
pub trait CowStateApi {
    type Branch;
    type Pools;

    /// Allocate a fresh empty root branch (no KV pages allocated yet).
    fn cow_new_branch(&self, pools: &mut Self::Pools) -> Result<Self::Branch, String>;

    /// Fork an existing branch in `O(1)` metadata time (refcount increment only, zero tensor copy).
    fn cow_fork(&self, branch: &Self::Branch, pools: &mut Self::Pools) -> Self::Branch;

    /// Roll back and release a branch, reclaiming exclusively owned GPU slabs immediately.
    fn cow_rollback(&self, branch: &mut Self::Branch, pools: &mut Self::Pools);

    /// Return currently live GPU slab counts `(stage0_slabs, stage1_slabs)`.
    fn cow_live_slabs(&self, pools: &Self::Pools) -> (usize, usize);

    /// Set the per-GPU resident FP16 KV page-pair budget (`usize::MAX` = unbounded).
    fn cow_set_kv_vram_page_budget(&mut self, max_page_pairs_per_gpu: usize);

    /// Return cumulative `(spilled_slabs_to_ddr5, hydrated_slabs_from_ddr5)`.
    fn cow_kv_tier_stats(&self) -> (u64, u64);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuSlabId(pub usize);

struct GpuSlabEntry<'ctx> {
    buf: Option<DevBuf<'ctx>>,
    refcount: usize,
    byte_len: usize,
}

pub struct GpuSlabPool<'ctx> {
    entries: Vec<GpuSlabEntry<'ctx>>,
    free_buckets: HashMap<usize, Vec<DevBuf<'ctx>>>,
    pub live_slabs: usize,
    pub live_bytes: usize,
    pub total_reclaimed: usize,
    pub total_reclaimed_bytes: usize,
}

impl<'ctx> GpuSlabPool<'ctx> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            free_buckets: HashMap::new(),
            live_slabs: 0,
            live_bytes: 0,
            total_reclaimed: 0,
            total_reclaimed_bytes: 0,
        }
    }

    pub fn alloc_zeroed(&mut self, ctx: &'ctx CudaContext, nbytes: usize) -> Result<GpuSlabId, String> {
        let buf = ctx.alloc_zeroed(nbytes)?;
        let len = buf.len;
        let id = self.entries.len();
        self.entries.push(GpuSlabEntry {
            buf: Some(buf),
            refcount: 1,
            byte_len: len,
        });
        self.live_slabs += 1;
        self.live_bytes += len;
        Ok(GpuSlabId(id))
    }

    pub fn alloc_uninit(&mut self, ctx: &'ctx CudaContext, nbytes: usize) -> Result<GpuSlabId, String> {
        let alloc_len = nbytes.max(16);
        let buf = match self.free_buckets.get_mut(&alloc_len).and_then(|v| v.pop()) {
            Some(b) => b,
            None => ctx.alloc_uninit(alloc_len)?,
        };
        let len = buf.len;
        let id = self.entries.len();
        self.entries.push(GpuSlabEntry {
            buf: Some(buf),
            refcount: 1,
            byte_len: len,
        });
        self.live_slabs += 1;
        self.live_bytes += len;
        Ok(GpuSlabId(id))
    }

    #[inline]
    pub fn retain(&mut self, id: GpuSlabId) {
        let e = &mut self.entries[id.0];
        debug_assert!(e.refcount > 0 && e.buf.is_some());
        e.refcount += 1;
    }

    pub fn release(&mut self, id: GpuSlabId) {
        let e = &mut self.entries[id.0];
        if e.refcount == 0 {
            return;
        }
        e.refcount -= 1;
        if e.refcount == 0 {
            if let Some(buf) = e.buf.take() {
                self.live_slabs = self.live_slabs.saturating_sub(1);
                self.live_bytes = self.live_bytes.saturating_sub(e.byte_len);
                self.total_reclaimed += 1;
                self.total_reclaimed_bytes += e.byte_len;
                self.free_buckets.entry(e.byte_len).or_default().push(buf);
            }
        }
    }

    pub fn replace_retained(&mut self, slot: &mut GpuSlabId, new_id: GpuSlabId) {
        if *slot == new_id {
            return;
        }
        let old = *slot;
        self.retain(new_id);
        *slot = new_id;
        self.release(old);
    }

    pub fn ensure_mutable(
        &mut self,
        ctx: &'ctx CudaContext,
        stream: CUstream,
        id: &mut GpuSlabId,
    ) -> Result<CUdeviceptr, String> {
        if self.entries[id.0].refcount == 1 {
            return Ok(self.entries[id.0].buf.as_ref().unwrap().ptr);
        }
        let nbytes = self.entries[id.0].byte_len;
        let new_buf = match self.free_buckets.get_mut(&nbytes).and_then(|v| v.pop()) {
            Some(b) => b,
            None => ctx.alloc_uninit(nbytes)?,
        };
        let src_buf = self.entries[id.0].buf.as_ref().unwrap();
        ctx.copy_dtod_async(&new_buf, src_buf, nbytes, stream)?;
        let new_ptr = new_buf.ptr;
        let new_len = new_buf.len;

        let new_id = GpuSlabId(self.entries.len());
        self.entries.push(GpuSlabEntry {
            buf: Some(new_buf),
            refcount: 1,
            byte_len: new_len,
        });
        self.live_slabs += 1;
        self.live_bytes += new_len;

        let old_id = *id;
        *id = new_id;
        self.release(old_id);
        Ok(new_ptr)
    }

    #[inline]
    pub fn slab_ptr(&self, id: GpuSlabId) -> CUdeviceptr {
        self.entries[id.0].buf.as_ref().unwrap().ptr
    }

    /// Allocate or recycle an uninitialized mutable slab WITHOUT issuing a CPU `cuMemcpyDtoDAsync`
    /// (the in-graph `copy_slab_ind_sm120` kernel performs the copy inside `cuGraphExec`).
    pub fn alloc_recycled_mutable_no_copy(
        &mut self,
        ctx: &'ctx CudaContext,
        id: &mut GpuSlabId,
    ) -> Result<CUdeviceptr, String> {
        let nbytes = self.entries[id.0].byte_len;
        let new_buf = match self.free_buckets.get_mut(&nbytes).and_then(|v| v.pop()) {
            Some(b) => b,
            None => ctx.alloc_uninit(nbytes)?,
        };
        let new_ptr = new_buf.ptr;
        let new_len = new_buf.len;
        let new_id = GpuSlabId(self.entries.len());
        self.entries.push(GpuSlabEntry {
            buf: Some(new_buf),
            refcount: 1,
            byte_len: new_len,
        });
        self.live_slabs += 1;
        self.live_bytes += new_len;

        let old_id = *id;
        *id = new_id;
        self.release(old_id);
        Ok(new_ptr)
    }
}

pub struct HybridCowBranch {
    pub tokens_committed: usize,
    pub mtp_kv_len: usize,
    pub token_history: Vec<u32>,
    pub ssm_state_slabs: Vec<GpuSlabId>,
    pub ssm_conv_slabs: Vec<GpuSlabId>,
    pub ple_conv_slab: GpuSlabId,
    /// Lazy `16`-token `FP16` KV K pages per full-attention layer (`16 KiB`/page, `0` allocated upfront).
    pub kv_k_pages: Vec<Vec<PagedKvSlot>>,
    /// Lazy `16`-token `FP16` KV V pages per full-attention layer (`16 KiB`/page, `0` allocated upfront).
    pub kv_v_pages: Vec<Vec<PagedKvSlot>>,
    /// Constant `4 × 128 × 4 B = 2 KiB` raw QSA pooling tail ring per full-attention layer.
    pub idx_raw_tail_slabs: Vec<GpuSlabId>,
    /// Lazy `16`-token (`4`-block) `FP16` pooled QSA indexer pages (`1 KiB`/page, `0` allocated upfront).
    pub idx_pooled_k_pages: Vec<Vec<PagedKvSlot>>,
    /// Per-KV-layer monotonic LRU access timestamp per page (for live GDDR7 <-> DDR5 eviction).
    pub kv_page_last_used: Vec<Vec<u64>>,
    released: bool,
}

impl HybridCowBranch {
    pub fn new<'ctx>(
        ctx: &'ctx CudaContext,
        pool: &mut GpuSlabPool<'ctx>,
        cfg: &Qwen4Config,
        n_ssm: usize,
        n_kv_total: usize,
        hc_mult: usize,
    ) -> Result<Self, String> {
        let ssm_state_b = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let qkv_dim = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size;
        let ssm_conv_b = cfg.ssm_conv_kernel * qkv_dim * 4;
        let ple_conv_b = 9 * hc_mult * cfg.n_embd * 4;
        let idx_raw_tail_b = QSA_POOL_RATIO * 128 * 4; // Constant 2 KiB/layer regardless of ctx!

        let mut ssm_state_slabs = Vec::with_capacity(n_ssm);
        let mut ssm_conv_slabs = Vec::with_capacity(n_ssm);
        for _ in 0..n_ssm {
            ssm_state_slabs.push(pool.alloc_zeroed(ctx, ssm_state_b)?);
            ssm_conv_slabs.push(pool.alloc_zeroed(ctx, ssm_conv_b)?);
        }
        let ple_conv_slab = pool.alloc_zeroed(ctx, ple_conv_b)?;
        let mut idx_raw_tail_slabs = Vec::with_capacity(n_kv_total);
        for _ in 0..n_kv_total {
            idx_raw_tail_slabs.push(pool.alloc_zeroed(ctx, idx_raw_tail_b)?);
        }

        Ok(Self {
            tokens_committed: 0,
            mtp_kv_len: 0,
            token_history: Vec::new(),
            ssm_state_slabs,
            ssm_conv_slabs,
            ple_conv_slab,
            kv_k_pages: (0..n_kv_total).map(|_| Vec::new()).collect(),
            kv_v_pages: (0..n_kv_total).map(|_| Vec::new()).collect(),
            idx_raw_tail_slabs,
            idx_pooled_k_pages: (0..n_kv_total).map(|_| Vec::new()).collect(),
            kv_page_last_used: (0..n_kv_total).map(|_| Vec::new()).collect(),
            released: false,
        })
    }

    /// Ensure pages `0..=page_idx` exist, hydrate ONLY `page_idx` if spilled, and make ONLY `page_idx`
    /// exclusively mutable (`refcount == 1`). Does NOT blindly hydrate cold spilled pages `0..page_idx`!
    pub fn ensure_page_mutable_kv<'ctx>(
        &mut self,
        ctx: &'ctx CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'ctx>,
        kv_slot: usize,
        page_idx: usize,
        kv_dim: usize,
        idx_dim: usize,
    ) -> Result<(CUdeviceptr, CUdeviceptr, CUdeviceptr), String> {
        let kv_page_b = KV_PAGE_TOKENS * kv_dim * 2; // 16 * 512 * 2 = 16 KiB FP16
        let idx_page_b = QSA_BLOCKS_PER_PAGE * idx_dim * 2; // 4 * 128 * 2 = 1 KiB FP16

        // 1. Lazily allocate missing pages up through `page_idx`.
        while self.kv_k_pages[kv_slot].len() <= page_idx {
            let k_id = pool.alloc_zeroed(ctx, kv_page_b)?;
            let v_id = pool.alloc_zeroed(ctx, kv_page_b)?;
            let i_id = pool.alloc_zeroed(ctx, idx_page_b)?;
            self.kv_k_pages[kv_slot].push(PagedKvSlot::Resident(k_id));
            self.kv_v_pages[kv_slot].push(PagedKvSlot::Resident(v_id));
            self.idx_pooled_k_pages[kv_slot].push(PagedKvSlot::Resident(i_id));
            self.kv_page_last_used[kv_slot].push(0);
        }

        // 2. Hydrate ONLY `page_idx` if spilled (and keep idx page resident).
        //    Keep host `Arc<Vec<u16>>` backing buffers alive until the stream finishes DMA!
        let mut keep_alive: Vec<Arc<Vec<u16>>> = Vec::new();
        if let PagedKvSlot::SpilledHost(ref host_k) = self.kv_k_pages[kv_slot][page_idx] {
            let k_id = pool.alloc_zeroed(ctx, kv_page_b)?;
            let keep = Arc::clone(host_k);
            ctx.copy_htod_async(pool.slab_ptr(k_id), keep.as_slice(), stream)?;
            keep_alive.push(keep);
            self.kv_k_pages[kv_slot][page_idx] = PagedKvSlot::Resident(k_id);
        }
        if let PagedKvSlot::SpilledHost(ref host_v) = self.kv_v_pages[kv_slot][page_idx] {
            let v_id = pool.alloc_zeroed(ctx, kv_page_b)?;
            let keep = Arc::clone(host_v);
            ctx.copy_htod_async(pool.slab_ptr(v_id), keep.as_slice(), stream)?;
            keep_alive.push(keep);
            self.kv_v_pages[kv_slot][page_idx] = PagedKvSlot::Resident(v_id);
        }
        if let PagedKvSlot::SpilledHost(ref host_i) = self.idx_pooled_k_pages[kv_slot][page_idx] {
            let i_id = pool.alloc_zeroed(ctx, idx_page_b)?;
            let keep = Arc::clone(host_i);
            ctx.copy_htod_async(pool.slab_ptr(i_id), keep.as_slice(), stream)?;
            keep_alive.push(keep);
            self.idx_pooled_k_pages[kv_slot][page_idx] = PagedKvSlot::Resident(i_id);
        }
        if !keep_alive.is_empty() {
            ctx.stream_sync(stream)?;
            drop(keep_alive);
        }

        // 3. Ensure ONLY tail page `page_idx` is mutable (`refcount == 1`).
        let mut k_id = self.kv_k_pages[kv_slot][page_idx].resident_id().unwrap();
        let k_ptr = pool.ensure_mutable(ctx, stream, &mut k_id)?;
        self.kv_k_pages[kv_slot][page_idx] = PagedKvSlot::Resident(k_id);

        let mut v_id = self.kv_v_pages[kv_slot][page_idx].resident_id().unwrap();
        let v_ptr = pool.ensure_mutable(ctx, stream, &mut v_id)?;
        self.kv_v_pages[kv_slot][page_idx] = PagedKvSlot::Resident(v_id);

        let mut i_id = self.idx_pooled_k_pages[kv_slot][page_idx].resident_id().unwrap();
        let i_ptr = pool.ensure_mutable(ctx, stream, &mut i_id)?;
        self.idx_pooled_k_pages[kv_slot][page_idx] = PagedKvSlot::Resident(i_id);

        Ok((k_ptr, v_ptr, i_ptr))
    }

    /// Hydrate ONLY the specified `pages` on `kv_slot` from DDR5 `SpilledHost` back into GDDR7,
    /// updating LRU `kv_page_last_used` timestamps and returning the number of K+V page slabs hydrated.
    pub fn hydrate_kv_pages<'ctx>(
        &mut self,
        ctx: &'ctx CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'ctx>,
        kv_slot: usize,
        pages: &[usize],
        kv_dim: usize,
        clock: u64,
    ) -> Result<usize, String> {
        let kv_page_b = KV_PAGE_TOKENS * kv_dim * 2;
        let mut hydrated = 0usize;
        let mut keep_alive: Vec<Arc<Vec<u16>>> = Vec::new();
        let n = self.kv_k_pages[kv_slot].len();
        for &p in pages {
            if p >= n {
                continue;
            }
            self.kv_page_last_used[kv_slot][p] = clock;
            if let PagedKvSlot::SpilledHost(ref host_k) = self.kv_k_pages[kv_slot][p] {
                let k_id = pool.alloc_uninit(ctx, kv_page_b)?;
                let keep = Arc::clone(host_k);
                ctx.copy_htod_async(pool.slab_ptr(k_id), keep.as_slice(), stream)
                    .map_err(|e| format!("hydrate_kv_pages K(kv_slot={kv_slot}, p={p}): {e}"))?;
                keep_alive.push(keep);
                self.kv_k_pages[kv_slot][p] = PagedKvSlot::Resident(k_id);
                hydrated += 1;
            }
            if let PagedKvSlot::SpilledHost(ref host_v) = self.kv_v_pages[kv_slot][p] {
                let v_id = pool.alloc_uninit(ctx, kv_page_b)?;
                let keep = Arc::clone(host_v);
                ctx.copy_htod_async(pool.slab_ptr(v_id), keep.as_slice(), stream)
                    .map_err(|e| format!("hydrate_kv_pages V(kv_slot={kv_slot}, p={p}): {e}"))?;
                keep_alive.push(keep);
                self.kv_v_pages[kv_slot][p] = PagedKvSlot::Resident(v_id);
                hydrated += 1;
            }
        }
        if !keep_alive.is_empty() {
            ctx.stream_sync(stream)
                .map_err(|e| format!("hydrate_kv_pages sync(kv_slot={kv_slot}): {e}"))?;
            drop(keep_alive);
        }
        Ok(hydrated)
    }

    /// Count resident K/V page pairs across all KV layers of this GPU stage (`1` pair = `32 KiB` FP16).
    pub fn resident_kv_page_pairs(&self) -> usize {
        self.kv_k_pages
            .iter()
            .map(|layer| layer.iter().filter(|s| s.resident_id().is_some()).count())
            .sum()
    }

    /// Count spilled host DDR5 K/V page pairs across all KV layers of this GPU stage.
    pub fn spilled_kv_page_pairs(&self) -> usize {
        self.kv_k_pages
            .iter()
            .map(|layer| layer.iter().filter(|s| s.resident_id().is_none()).count())
            .sum()
    }

    /// Enforce `kv_vram_page_budget` (in K+V page pairs across this GPU stage): spills the oldest
    /// LRU non-protected `Resident` K+V pages to host DDR5 (`PagedKvSlot::SpilledHost`) while
    /// preserving `O(1)` CoW refcounting and keeping `idx_pooled_k_pages` resident for fast QSA scoring!
    pub fn spill_lru_to_budget(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'_>,
        kv_dim: usize,
        budget_page_pairs: usize,
        protected_kv_slot: usize,
        protected_pages: &[bool],
        keep_tail_pages_other_layers: usize,
    ) -> Result<usize, String> {
        if budget_page_pairs == usize::MAX {
            return Ok(0);
        }
        let cur_res = self.resident_kv_page_pairs();
        if cur_res <= budget_page_pairs {
            return Ok(0);
        }
        let need_evict = cur_res - budget_page_pairs;
        let mut candidates: Vec<(u64, usize, usize)> = Vec::new();
        for (layer, pages) in self.kv_k_pages.iter().enumerate() {
            let n = pages.len();
            let other_limit = n.saturating_sub(keep_tail_pages_other_layers);
            for (p, slot) in pages.iter().enumerate() {
                if slot.resident_id().is_none() {
                    continue;
                }
                if layer == protected_kv_slot {
                    if p < protected_pages.len() && protected_pages[p] {
                        continue;
                    }
                } else if p >= other_limit {
                    continue;
                }
                let ts = self.kv_page_last_used[layer].get(p).copied().unwrap_or(0);
                candidates.push((ts, layer, p));
            }
        }
        if candidates.is_empty() {
            return Ok(0);
        }
        candidates.sort_unstable_by_key(|&(ts, layer, p)| (ts, p, layer));
        let to_evict = need_evict.min(candidates.len());
        let kv_elems = KV_PAGE_TOKENS * kv_dim;
        let mut pending: Vec<(usize, usize, GpuSlabId, GpuSlabId, Vec<u16>, Vec<u16>)> =
            Vec::with_capacity(to_evict);
        // Ensure prior writes on `stream` have completed before reading K/V pages back to host DDR5.
        for &(_, layer, p) in &candidates[..to_evict] {
            if let (Some(k_id), Some(v_id)) = (
                self.kv_k_pages[layer][p].resident_id(),
                self.kv_v_pages[layer][p].resident_id(),
            ) {
                let mut hk = vec![0u16; kv_elems];
                let mut hv = vec![0u16; kv_elems];
                ctx.copy_dtoh_async(&mut hk, pool.slab_ptr(k_id), stream)
                    .map_err(|e| format!("spill_lru_to_budget K(layer={layer}, p={p}, prot_slot={protected_kv_slot}): {e}"))?;
                ctx.copy_dtoh_async(&mut hv, pool.slab_ptr(v_id), stream)
                    .map_err(|e| format!("spill_lru_to_budget V(layer={layer}, p={p}, prot_slot={protected_kv_slot}): {e}"))?;
                pending.push((layer, p, k_id, v_id, hk, hv));
            }
        }
        if !pending.is_empty() {
            ctx.stream_sync(stream)?;
        }
        let mut spilled_slabs = 0usize;
        for (layer, p, k_id, v_id, hk, hv) in pending {
            self.kv_k_pages[layer][p] = PagedKvSlot::SpilledHost(Arc::new(hk));
            self.kv_v_pages[layer][p] = PagedKvSlot::SpilledHost(Arc::new(hv));
            pool.release(k_id);
            pool.release(v_id);
            spilled_slabs += 2;
        }
        Ok(spilled_slabs)
    }

    /// Ensure pages `0..=end_page` exist and are resident in GDDR7, and ensure pages `start_page..=end_page`
    /// are exclusively mutable (`refcount == 1`). Used once per batched prefill chunk so page tables
    /// are uploaded ONCE per chunk rather than once per token!
    pub fn ensure_pages_mutable_range_kv<'ctx>(
        &mut self,
        ctx: &'ctx CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'ctx>,
        kv_slot: usize,
        start_page: usize,
        end_page: usize,
        kv_dim: usize,
        idx_dim: usize,
    ) -> Result<(), String> {
        for p in start_page..=end_page {
            self.ensure_page_mutable_kv(ctx, stream, pool, kv_slot, p, kv_dim, idx_dim)?;
        }
        Ok(())
    }

    /// Replace one KV layer's page table with retained references from `src` (O(1) per page).
    pub fn copy_kv_layer_from(
        &mut self,
        pool: &mut GpuSlabPool<'_>,
        kv_slot: usize,
        src: &HybridCowBranch,
    ) {
        for s in &src.kv_k_pages[kv_slot] {
            s.retain_gpu(pool);
        }
        for s in &src.kv_v_pages[kv_slot] {
            s.retain_gpu(pool);
        }
        for s in &src.idx_pooled_k_pages[kv_slot] {
            s.retain_gpu(pool);
        }
        for s in self.kv_k_pages[kv_slot].drain(..) {
            s.release_gpu(pool);
        }
        for s in self.kv_v_pages[kv_slot].drain(..) {
            s.release_gpu(pool);
        }
        for s in self.idx_pooled_k_pages[kv_slot].drain(..) {
            s.release_gpu(pool);
        }
        self.kv_k_pages[kv_slot] = src.kv_k_pages[kv_slot].clone();
        self.kv_v_pages[kv_slot] = src.kv_v_pages[kv_slot].clone();
        self.idx_pooled_k_pages[kv_slot] = src.idx_pooled_k_pages[kv_slot].clone();
        self.kv_page_last_used[kv_slot] = src.kv_page_last_used[kv_slot].clone();
        pool.replace_retained(
            &mut self.idx_raw_tail_slabs[kv_slot],
            src.idx_raw_tail_slabs[kv_slot],
        );
    }

    /// Spill cold KV pages older than the last `keep_tail_pages` pages to host DDR5 RAM.
    pub fn spill_cold_pages_to_ddr5(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'_>,
        kv_dim: usize,
        keep_tail_pages: usize,
    ) -> Result<usize, String> {
        let mut spilled = 0usize;
        let kv_elems = KV_PAGE_TOKENS * kv_dim;
        for kv_slot in 0..self.kv_k_pages.len() {
            let n = self.kv_k_pages[kv_slot].len();
            let limit = n.saturating_sub(keep_tail_pages);
            for p in 0..limit {
                if let Some(k_id) = self.kv_k_pages[kv_slot][p].resident_id() {
                    let mut hk = vec![0u16; kv_elems];
                    ctx.copy_dtoh_async(&mut hk, pool.slab_ptr(k_id), stream)?;
                    ctx.stream_sync(stream)?;
                    self.kv_k_pages[kv_slot][p] = PagedKvSlot::SpilledHost(Arc::new(hk));
                    pool.release(k_id);
                    spilled += 1;
                }
                if let Some(v_id) = self.kv_v_pages[kv_slot][p].resident_id() {
                    let mut hv = vec![0u16; kv_elems];
                    ctx.copy_dtoh_async(&mut hv, pool.slab_ptr(v_id), stream)?;
                    ctx.stream_sync(stream)?;
                    self.kv_v_pages[kv_slot][p] = PagedKvSlot::SpilledHost(Arc::new(hv));
                    pool.release(v_id);
                    spilled += 1;
                }
            }
        }
        Ok(spilled)
    }

    pub fn total_allocated_kv_pages(&self) -> usize {
        self.kv_k_pages.iter().map(|v| v.len()).sum()
    }

    pub fn fork(&self, pool: &mut GpuSlabPool<'_>) -> Self {
        for &id in &self.ssm_state_slabs {
            pool.retain(id);
        }
        for &id in &self.ssm_conv_slabs {
            pool.retain(id);
        }
        pool.retain(self.ple_conv_slab);
        for &id in &self.idx_raw_tail_slabs {
            pool.retain(id);
        }
        for layer in &self.kv_k_pages {
            for s in layer {
                s.retain_gpu(pool);
            }
        }
        for layer in &self.kv_v_pages {
            for s in layer {
                s.retain_gpu(pool);
            }
        }
        for layer in &self.idx_pooled_k_pages {
            for s in layer {
                s.retain_gpu(pool);
            }
        }
        Self {
            tokens_committed: self.tokens_committed,
            mtp_kv_len: self.mtp_kv_len,
            token_history: self.token_history.clone(),
            ssm_state_slabs: self.ssm_state_slabs.clone(),
            ssm_conv_slabs: self.ssm_conv_slabs.clone(),
            ple_conv_slab: self.ple_conv_slab,
            kv_k_pages: self.kv_k_pages.clone(),
            kv_v_pages: self.kv_v_pages.clone(),
            idx_raw_tail_slabs: self.idx_raw_tail_slabs.clone(),
            idx_pooled_k_pages: self.idx_pooled_k_pages.clone(),
            kv_page_last_used: self.kv_page_last_used.clone(),
            released: false,
        }
    }

    pub fn release(&mut self, pool: &mut GpuSlabPool<'_>) {
        if self.released {
            return;
        }
        self.released = true;
        for &id in &self.ssm_state_slabs {
            pool.release(id);
        }
        for &id in &self.ssm_conv_slabs {
            pool.release(id);
        }
        pool.release(self.ple_conv_slab);
        for &id in &self.idx_raw_tail_slabs {
            pool.release(id);
        }
        for layer in &mut self.kv_k_pages {
            for s in layer.drain(..) {
                s.release_gpu(pool);
            }
        }
        for layer in &mut self.kv_v_pages {
            for s in layer.drain(..) {
                s.release_gpu(pool);
            }
        }
        for layer in &mut self.idx_pooled_k_pages {
            for s in layer.drain(..) {
                s.release_gpu(pool);
            }
        }
    }
}

