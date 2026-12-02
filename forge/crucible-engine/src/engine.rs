//! V15 Accelerated Full `48`-Layer `125B` `Qwen3.8-Flash-Next` Hybrid Engine:
//! - GPU-Resident `HotExpertCache` `98 KiB` Slot Lookup Table + Fused 2D-Grid Indirect `sm_120` MoE
//!   (all `10` cached experts executed in `2` GPU launches across `1,600` CTAs / `170` SMs!)
//! - Zero-Bubble `CudaEvent` Miss-Flag Sync (`4 bytes` pinned DMA; zero CPU bounce on 100% cache hit!)
//! - Zero-Penalty `K=2` `MTP` Rejection Reuse (preserves exact post-`tok_0` `O(1)` CoW branch inside `K=2`
//!   so `REJECT` commits `tok_0` directly with ZERO `K=1` re-execution!)

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use crucible_runtime::gguf::{GgmlType, GgufFile, GgufValue};
use crucible_runtime::quant_k::{dequant_iq4_nl_row, row_byte_stride};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32, Qwen4Config};
use crucible_runtime::qwen_engine::f16_to_f32;

use crate::cuda_driver::{
    CUdeviceptr, CUfunction, CUstream, CudaContext, CudaEvent, CudaGraphExec, CudaModule,
    CudaStream, DevBuf, PinnedBuf,
};
use crate::hot_cache::{GpuHotExpertCache, EXPERT_SLOT_STRIDE};
use crate::moe_pool::{ExpertTokenGroup, K2ExpertEntry, MoeThreadPool};
use crate::paged_kv::{
    select_top_qsa_blocks, PagedKvSlot, KV_PAGE_TOKENS, NATIVE_MAX_CTX, NATIVE_MAX_PAGES,
    QSA_BLOCKS_PER_PAGE, QSA_POOL_RATIO, QSA_TOP_K_BLOCKS,
};

const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;
const IQ4_NL_BLOCK_ELEMS: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const MAX_SEQ_LEN: usize = NATIVE_MAX_CTX;
pub const MAX_QSA_BLOCKS: usize = MAX_SEQ_LEN / QSA_POOL_RATIO;
pub const MAX_PREFILL_BATCH: usize = 1024;

// Static `cuGraphExec` indirect slab pointer table layout (`121 <= 128` u64s = 1 KiB).
const MAX_GRAPH_SLABS: usize = 128;
const PLE_PTR_IDX: usize = 0;
const SSM_CONV_PTR_BASE: usize = 1; // up to 36 SSM layers: 1..37
const SSM_STATE_PTR_BASE: usize = 37; // up to 36 SSM layers: 37..73
const KV_K_PTR_BASE: usize = 73; // up to 12 KV layers: 73..85
const KV_V_PTR_BASE: usize = 85; // up to 12 KV layers: 85..97
const IDX_RAW_PTR_BASE: usize = 97; // up to 12 KV layers: 97..109
const IDX_POOL_PTR_BASE: usize = 109; // up to 12 KV layers: 109..121

// ===========================================================================
// Recycled Reference-Counted GPU VRAM O(1) Copy-on-Write Slab Pool
// ===========================================================================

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

// ===========================================================================
// GPU Weights & Scratch
// ===========================================================================

struct GpuTensor<'ctx> {
    buf: DevBuf<'ctx>,
    ggml_type: GgmlType,
}

#[derive(Clone, Copy)]
struct HostTensorView {
    off: usize,
    len: usize,
    ggml_type: GgmlType,
    row_bytes: usize,
}

struct GpuHcMixer<'ctx> {
    norm: DevBuf<'ctx>,
    down: GpuTensor<'ctx>,
    up: GpuTensor<'ctx>,
    inject: Option<GpuTensor<'ctx>>,
}

struct HybridMoe<'ctx> {
    gate_inp: GpuTensor<'ctx>,
    shexp_gate_inp: DevBuf<'ctx>,
    shexp_gate: GpuTensor<'ctx>,
    shexp_up: GpuTensor<'ctx>,
    shexp_down: GpuTensor<'ctx>,
    gate_exps: HostTensorView,
    up_exps: HostTensorView,
    down_exps: HostTensorView,
    up_off_in_slot: u64,
    down_off_in_slot: u64,
}

struct GpuSsmWeights<'ctx> {
    attn_qkv: GpuTensor<'ctx>,
    attn_gate: GpuTensor<'ctx>,
    ssm_conv1d: DevBuf<'ctx>,
    ssm_a: DevBuf<'ctx>,
    ssm_dt_bias: DevBuf<'ctx>,
    ssm_alpha: GpuTensor<'ctx>,
    ssm_beta: GpuTensor<'ctx>,
    ssm_norm: DevBuf<'ctx>,
    ssm_out: GpuTensor<'ctx>,
}

struct GpuFullAttnWeights<'ctx> {
    attn_q: GpuTensor<'ctx>,
    attn_k: GpuTensor<'ctx>,
    attn_v: GpuTensor<'ctx>,
    attn_q_norm: DevBuf<'ctx>,
    attn_k_norm: DevBuf<'ctx>,
    attn_output: GpuTensor<'ctx>,
    indexer_q_proj: GpuTensor<'ctx>,
    indexer_k_proj: GpuTensor<'ctx>,
    indexer_q_norm: DevBuf<'ctx>,
    indexer_k_norm: DevBuf<'ctx>,
    compress_ratio: usize,
}

#[derive(Clone, Copy)]
struct FullAttnRefs {
    attn_q: (CUdeviceptr, GgmlType),
    attn_k: (CUdeviceptr, GgmlType),
    attn_v: (CUdeviceptr, GgmlType),
    attn_q_norm: CUdeviceptr,
    attn_k_norm: CUdeviceptr,
    attn_output: (CUdeviceptr, GgmlType),
    indexer_q_proj: (CUdeviceptr, GgmlType),
    indexer_k_proj: (CUdeviceptr, GgmlType),
    indexer_q_norm: CUdeviceptr,
    indexer_k_norm: CUdeviceptr,
    compress_ratio: usize,
}

impl<'ctx> GpuFullAttnWeights<'ctx> {
    fn refs(&self) -> FullAttnRefs {
        FullAttnRefs {
            attn_q: (self.attn_q.buf.ptr, self.attn_q.ggml_type),
            attn_k: (self.attn_k.buf.ptr, self.attn_k.ggml_type),
            attn_v: (self.attn_v.buf.ptr, self.attn_v.ggml_type),
            attn_q_norm: self.attn_q_norm.ptr,
            attn_k_norm: self.attn_k_norm.ptr,
            attn_output: (self.attn_output.buf.ptr, self.attn_output.ggml_type),
            indexer_q_proj: (self.indexer_q_proj.buf.ptr, self.indexer_q_proj.ggml_type),
            indexer_k_proj: (self.indexer_k_proj.buf.ptr, self.indexer_k_proj.ggml_type),
            indexer_q_norm: self.indexer_q_norm.ptr,
            indexer_k_norm: self.indexer_k_norm.ptr,
            compress_ratio: self.compress_ratio,
        }
    }
}

enum GpuMixer<'ctx> {
    Ssm { ssm_slot: usize, w: GpuSsmWeights<'ctx> },
    FullAttn { kv_slot: usize, w: GpuFullAttnWeights<'ctx> },
}

struct HybridLayer<'ctx> {
    hc_attn: GpuHcMixer<'ctx>,
    mixer: GpuMixer<'ctx>,
    hc_ffn: GpuHcMixer<'ctx>,
    moe: HybridMoe<'ctx>,
}

struct HybridPle<'ctx> {
    layer_idx: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    head_dim: usize,
    conv_kernel: usize,
    eos_token_id: u32,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    table_off: usize,
    table_len: usize,
    ple_key: GpuTensor<'ctx>,
    ple_value: GpuTensor<'ctx>,
    ple_norm_key: DevBuf<'ctx>,
    ple_norm_query: DevBuf<'ctx>,
    ple_norm_conv: DevBuf<'ctx>,
    ple_conv1d: DevBuf<'ctx>,
}

struct HybridMtp<'ctx> {
    enorm: DevBuf<'ctx>,
    hnorm: DevBuf<'ctx>,
    eh_proj: GpuTensor<'ctx>,
    block: HybridLayer<'ctx>,
}

struct Kernels {
    gemv_q8_0: CUfunction,
    gemv_q4_k: CUfunction,
    gemv_q5_0: CUfunction,
    gemv_q5_1: CUfunction,
    gemv_q5_k: CUfunction,
    gemv_q6_k: CUfunction,
    gemv_iq4_nl: CUfunction,
    gemv_bf16: CUfunction,
    gemv_f32: CUfunction,
    gemv2_q8_0: CUfunction,
    gemv2_q4_k: CUfunction,
    gemv2_q5_0: CUfunction,
    gemv2_q5_1: CUfunction,
    gemv2_q5_k: CUfunction,
    gemv2_q6_k: CUfunction,
    gemv2_bf16: CUfunction,
    gemv2_f32: CUfunction,
    moe_lookup_slots: CUfunction,
    moe_lookup_slots_accum: CUfunction,
    moe_ind_gu_q4k: CUfunction,
    moe_ind_gu_q5k: CUfunction,
    moe_ind_dn_q51: CUfunction,
    moe_ind_dn_q80: CUfunction,
    hc_norm: CUfunction,
    hc_silu: CUfunction,
    hc_mix: CUfunction,
    hc_combine: CUfunction,
    gdn_rec: CUfunction,
    qsa_score: CUfunction,
    qsa_mask: CUfunction,
    qsa_gqa: CUfunction,
    moe_router: CUfunction,
    rmsnorm: CUfunction,
    swiglu: CUfunction,
    hc_bcast: CUfunction,
    ssm_conv: CUfunction,
    split_q: CUfunction,
    head_rope: CUfunction,
    kv_append: CUfunction,
    qsa_pool4: CUfunction,
    attn_gate: CUfunction,
    moe_merge: CUfunction,
    ple_gate: CUfunction,
    ple_conv: CUfunction,
    mtp_cat: CUfunction,
    argmax1: CUfunction,
    argmax2: CUfunction,
    // V17 static `cuGraphExec` indirect/dynamic kernels + live blk.47 LoRA forward
    ple_conv_ind: CUfunction,
    ssm_conv_ind: CUfunction,
    gdn_rec_ind: CUfunction,
    split_q_dyn: CUfunction,
    head_rope_dyn: CUfunction,
    qsa_pool4_ind: CUfunction,
    kv_append_ind: CUfunction,
    qsa_gqa_ind: CUfunction,
    copy_slab_ind: CUfunction,
    lora_fwd_a: CUfunction,
    lora_fwd_b_add: CUfunction,
    // V21 batched prompt-chunk prefill GEMM, HC/MoE, and lazy paged FP16 KV + QSA Top-2048 kernels
    gemm_b_q8_0: CUfunction,
    gemm_b_q4_k: CUfunction,
    gemm_b_q5_0: CUfunction,
    gemm_b_q5_1: CUfunction,
    gemm_b_q5_k: CUfunction,
    gemm_b_q6_k: CUfunction,
    gemm_b_bf16: CUfunction,
    gemm_b_f32: CUfunction,
    hc_bcast_b: CUfunction,
    hc_norm_b: CUfunction,
    hc_silu_b: CUfunction,
    hc_mix_b: CUfunction,
    hc_combine_b: CUfunction,
    swiglu_b: CUfunction,
    moe_router_b: CUfunction,
    moe_lookup_b: CUfunction,
    moe_ind_gu_b_q4k: CUfunction,
    moe_ind_gu_b_q5k: CUfunction,
    moe_ind_dn_b_q51: CUfunction,
    moe_ind_dn_b_q80: CUfunction,
    moe_merge_b: CUfunction,
    kv_append_pf16: CUfunction,
    kv_append_pf16_ind: CUfunction,
    qsa_pool4_pf16: CUfunction,
    qsa_pool4_pf16_ind: CUfunction,
    qsa_score_pf16: CUfunction,
    qsa_gqa_pf16: CUfunction,
    qsa_gqa_pf16_ind: CUfunction,
    // V22 batched SSM + batched paged FP16 FullAttn/QSA kernels
    ssm_conv_b: CUfunction,
    gdn_rec_b: CUfunction,
    split_q_b: CUfunction,
    head_rope_b: CUfunction,
    kv_append_pf16_b: CUfunction,
    qsa_pool4_pf16_b: CUfunction,
    qsa_score_pf16_b: CUfunction,
    qsa_gqa_pf16_b: CUfunction,
}

struct BatchScratch<'ctx> {
    embd: DevBuf<'ctx>,
    res_hc: DevBuf<'ctx>,
    hc_xn: DevBuf<'ctx>,
    hc_lo: DevBuf<'ctx>,
    hc_gate: DevBuf<'ctx>,
    cur: DevBuf<'ctx>,
    inject: DevBuf<'ctx>,
    qkv: DevBuf<'ctx>,
    z_gate: DevBuf<'ctx>,
    alpha: DevBuf<'ctx>,
    beta: DevBuf<'ctx>,
    y_inner: DevBuf<'ctx>,
    q_and_gate: DevBuf<'ctx>,
    k: DevBuf<'ctx>,
    v: DevBuf<'ctx>,
    attn_out: DevBuf<'ctx>,
    idx_k: DevBuf<'ctx>,
    idx_q: DevBuf<'ctx>,
    idx_scores: DevBuf<'ctx>,
    kept_blocks: DevBuf<'ctx>,
    layer_out: DevBuf<'ctx>,
    router_logits: DevBuf<'ctx>,
    top_ids: DevBuf<'ctx>,
    top_wts: DevBuf<'ctx>,
    hit_slots: DevBuf<'ctx>,
    miss_cnts: DevBuf<'ctx>,
    shexp_g: DevBuf<'ctx>,
    shexp_u: DevBuf<'ctx>,
    shexp_d: DevBuf<'ctx>,
    ind_inter: DevBuf<'ctx>,
    moe_gpu_acc: DevBuf<'ctx>,
    moe_cpu: DevBuf<'ctx>,
    ple_emb: DevBuf<'ctx>,
}

struct DualBuf<'ctx> {
    b: [DevBuf<'ctx>; 2],
}

impl<'ctx> DualBuf<'ctx> {
    fn alloc(ctx: &'ctx CudaContext, nbytes: usize) -> Result<Self, String> {
        Ok(Self {
            b: [ctx.alloc_zeroed(nbytes)?, ctx.alloc_zeroed(nbytes)?],
        })
    }
    #[inline]
    fn ptr(&self, s: usize) -> CUdeviceptr {
        self.b[s].ptr
    }
}

struct Scratch<'ctx> {
    embd: DualBuf<'ctx>,
    res_hc: DualBuf<'ctx>,
    hc_xn: DualBuf<'ctx>,
    hc_lo: DualBuf<'ctx>,
    hc_gate: DualBuf<'ctx>,
    cur: DualBuf<'ctx>,
    inject: DualBuf<'ctx>,
    qkv: DualBuf<'ctx>,
    conv_out: DevBuf<'ctx>,
    z_gate: DualBuf<'ctx>,
    alpha: DualBuf<'ctx>,
    beta: DualBuf<'ctx>,
    y_inner: DualBuf<'ctx>,
    q_and_gate: DualBuf<'ctx>,
    q: DevBuf<'ctx>,
    attn_gate: DevBuf<'ctx>,
    k: DualBuf<'ctx>,
    v: DualBuf<'ctx>,
    attn_out: DualBuf<'ctx>,
    idx_k: DualBuf<'ctx>,
    idx_q: DevBuf<'ctx>,
    idx_scores: DevBuf<'ctx>,
    kept_blocks: DevBuf<'ctx>,
    kv_k_ptrs0: Vec<DevBuf<'ctx>>,
    kv_v_ptrs0: Vec<DevBuf<'ctx>>,
    idx_ptrs0: Vec<DevBuf<'ctx>>,
    kv_k_ptrs1: Vec<DevBuf<'ctx>>,
    kv_v_ptrs1: Vec<DevBuf<'ctx>>,
    idx_ptrs1: Vec<DevBuf<'ctx>>,
    layer_out: DualBuf<'ctx>,
    router_logits: DualBuf<'ctx>,
    top_ids: DualBuf<'ctx>,
    top_wts: DualBuf<'ctx>,
    hit_slots: DualBuf<'ctx>,
    miss_cnt: DualBuf<'ctx>,
    total_misses: DevBuf<'ctx>,
    shexp_g: DualBuf<'ctx>,
    shexp_u: DualBuf<'ctx>,
    shexp_d: DualBuf<'ctx>,
    ind_inter: DualBuf<'ctx>, // [top_k * n_ff] per token slot!
    moe_gpu_acc: DualBuf<'ctx>,
    moe_cpu: DualBuf<'ctx>,
    ple_emb: DualBuf<'ctx>,
    ple_key_raw: DevBuf<'ctx>,
    ple_val_raw: DevBuf<'ctx>,
    ple_key: DevBuf<'ctx>,
    ple_query: DevBuf<'ctx>,
    ple_gated: DevBuf<'ctx>,
    ple_normed: DevBuf<'ctx>,
    step_meta: DevBuf<'ctx>,   // [2] i32 = [pos0, pos1]
    ptrs_snap: DevBuf<'ctx>,   // [MAX_GRAPH_SLABS] u64
    ptrs0: DevBuf<'ctx>,       // [MAX_GRAPH_SLABS] u64
    ptrs1: DevBuf<'ctx>,       // [MAX_GRAPH_SLABS] u64
    lora_mid: DevBuf<'ctx>,    // [64] f32 scratch for live blk.47 LoRA
    logits: DualBuf<'ctx>,
    arg_vals: DevBuf<'ctx>,
    arg_idxs: DevBuf<'ctx>,
    arg_out_v: DualBuf<'ctx>,
    arg_out_i: DualBuf<'ctx>,
    mtp_enorm: DevBuf<'ctx>,
    mtp_hnorm: DevBuf<'ctx>,
    mtp_eh_cat: DevBuf<'ctx>,
    mtp_res_hc: DevBuf<'ctx>,
    batch: BatchScratch<'ctx>,
}

struct PinnedBounce<'ctx> {
    embd: [PinnedBuf<'ctx, f32>; 2],
    ple_emb: [PinnedBuf<'ctx, f32>; 2],
    cur_ffn: [PinnedBuf<'ctx, f32>; 2],
    moe_out: [PinnedBuf<'ctx, f32>; 2],
    top_ids: [PinnedBuf<'ctx, i32>; 2],
    top_wts: [PinnedBuf<'ctx, f32>; 2],
    miss_cnt: [PinnedBuf<'ctx, i32>; 2],
    total_misses: PinnedBuf<'ctx, i32>,
    arg_i: [PinnedBuf<'ctx, i32>; 2],
    logits: PinnedBuf<'ctx, f32>,
    step_meta: PinnedBuf<'ctx, i32>,
    ptrs_snap: PinnedBuf<'ctx, u64>,
    ptrs0: PinnedBuf<'ctx, u64>,
    ptrs1: PinnedBuf<'ctx, u64>,
    kv_k_ptrs0: Vec<PinnedBuf<'ctx, u64>>,
    kv_v_ptrs0: Vec<PinnedBuf<'ctx, u64>>,
    idx_ptrs0: Vec<PinnedBuf<'ctx, u64>>,
    kv_k_ptrs1: Vec<PinnedBuf<'ctx, u64>>,
    kv_v_ptrs1: Vec<PinnedBuf<'ctx, u64>>,
    idx_ptrs1: Vec<PinnedBuf<'ctx, u64>>,
    idx_scores: PinnedBuf<'ctx, f32>,
    kept_blocks: PinnedBuf<'ctx, i32>,
    b_embd: PinnedBuf<'ctx, f32>,
    b_ple_emb: PinnedBuf<'ctx, f32>,
    b_cur_ffn: PinnedBuf<'ctx, f32>,
    b_moe_out: PinnedBuf<'ctx, f32>,
    b_top_ids: PinnedBuf<'ctx, i32>,
    b_top_wts: PinnedBuf<'ctx, f32>,
    b_hit_slots: PinnedBuf<'ctx, i32>,
    b_miss_cnts: PinnedBuf<'ctx, i32>,
    b_kept_blocks: PinnedBuf<'ctx, i32>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct StepTelemetry {
    pub next_token: u32,
    pub total_ms: f64,
    pub cpu_launch_ms: f64,
    pub graph_launch_us: f64,
    pub cpu_miss_ms: f64,
    pub sync_wait_ms: f64,
    pub peak_rss_mib: f64,
    pub fast_path_hit: bool,
    pub logits: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct K2StepTelemetry {
    pub target_1: u32,
    pub bonus_2: u32,
    pub cpu_launch_ms: f64,
    pub graph_launch_us: f64,
    pub peak_rss_mib: f64,
    pub fast_path_hit: bool,
}

#[derive(Debug, Clone)]
pub struct MtpDraftResult {
    pub draft_token: u32,
    pub mtp_ms: f64,
}

/// Captured frozen pre-`blk.47` + routed-MoE activations for a single token (Deliverable 2B).
#[derive(Debug, Clone)]
pub struct Blk47CapturedStep {
    pub res_in: Vec<f32>,      // [10240]
    pub inject_attn: Vec<f32>, // [4]
    pub attn_out: Vec<f32>,    // [6144]
    pub moe_routed: Vec<f32>,  // [2560]
}

/// Live Rank-16 `LoRA` adapter attached to `blk.47.attn_output` and `blk.47.ffn_down_shexp`.
pub struct Blk47LoraWeights<'ctx> {
    pub attn_a: DevBuf<'ctx>,  // [rank * 6144]
    pub attn_b: DevBuf<'ctx>,  // [2560 * rank]
    pub shexp_a: DevBuf<'ctx>, // [rank * 640]
    pub shexp_b: DevBuf<'ctx>, // [2560 * rank]
    pub rank: usize,
    pub scale: f32,
}

/// Raw device pointers to already-uploaded `125B` `blk.47` + `output_hc` + `LM head` weights.
#[derive(Debug, Clone, Copy)]
pub struct Blk47WeightRefs {
    pub attn_output_ptr: CUdeviceptr,
    pub hc_ffn_norm_ptr: CUdeviceptr,
    pub hc_ffn_down_ptr: CUdeviceptr,
    pub hc_ffn_up_ptr: CUdeviceptr,
    pub hc_ffn_inject_ptr: CUdeviceptr,
    pub shexp_gate_inp_ptr: CUdeviceptr,
    pub shexp_gate_ptr: CUdeviceptr,
    pub shexp_up_ptr: CUdeviceptr,
    pub shexp_down_ptr: CUdeviceptr,
    pub output_hc_norm_ptr: CUdeviceptr,
    pub output_hc_down_ptr: CUdeviceptr,
    pub output_hc_up_ptr: CUdeviceptr,
    pub output_weight_ptr: CUdeviceptr,
}

pub struct HybridQwen4V17Engine<'ctx> {
    pub ctx: &'ctx CudaContext,
    pub stream: CudaStream<'ctx>,
    ev_lookup: CudaEvent<'ctx>,
    pub gguf: Arc<GgufFile>,
    pub cfg: Qwen4Config,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub layer_start: usize,
    #[allow(dead_code)]
    pub layer_end: usize,
    pub has_lm_and_mtp: bool,
    pub n_ssm_layers: usize,
    pub n_kv_layers: usize,
    pub hot_cache: GpuHotExpertCache<'ctx>,
    pub fast_path_commits: u64,
    pub fast_path_rollbacks: u64,
    pub graph_captures: u64,
    pub graph_replays: u64,
    pub graph_rollbacks: u64,
    graph_k1_nolm: Option<CudaGraphExec<'ctx>>,
    graph_k1_lm: Option<CudaGraphExec<'ctx>>,
    graph_k2_nolm: Option<CudaGraphExec<'ctx>>,
    graph_k2_lm: Option<CudaGraphExec<'ctx>>,
    token_embd_off: usize,
    k: Kernels,
    sc: Scratch<'ctx>,
    pin: PinnedBounce<'ctx>,
    ple: Option<HybridPle<'ctx>>,
    layers: Vec<HybridLayer<'ctx>>,
    output_hc: Option<GpuHcMixer<'ctx>>,
    output_weight: Option<GpuTensor<'ctx>>,
    mtp: Option<HybridMtp<'ctx>>,
    moe_pool: MoeThreadPool,
    touched_moe_ranges: Vec<(usize, usize)>,
    pub promote_on_miss: bool,
    /// Optional YaRN RoPE scale (`1.0` for native `262,144`-token context).
    pub yarn_scale: f32,
    /// Total QSA blocks evicted by live Top-2048 sparse selection (`seq_len > 2,048`).
    pub qsa_evicted_blocks_total: u64,
    /// Number of attention steps where live QSA Top-2048 sparse eviction was active.
    pub qsa_sparse_steps: u64,
    /// On USB4/TB5 GPUs (`threshold > 0`), evaluate misses on AVX-512 CPU (`10 KiB` H2D)
    /// and defer promotion until hit count `>= usb4_promote_threshold`, eliminating `5.5 ms/expert` stalls!
    pub usb4_promote_threshold: u16,
    usb4_miss_counts: Vec<u16>,
    pending_usb4_promotions: Vec<(u16, u16)>,
    pub last_k2_misses: u64,
    /// Per-GPU live GDDR7 KV page-pair budget (`1` pair = `32 KiB` FP16 K+V). `usize::MAX` = unlimited.
    pub kv_vram_page_budget: usize,
    /// Total K+V page slabs spilled from GDDR7 to host DDR5 (`PagedKvSlot::SpilledHost`).
    pub kv_pages_spilled_to_ddr5: u64,
    /// Total K+V page slabs hydrated back from host DDR5 into GDDR7 on demand.
    pub kv_pages_hydrated_from_ddr5: u64,
    kv_access_clock: u64,
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn read_u64_meta_arr(gguf: &GgufFile, key: &str) -> Result<Vec<u64>, String> {
    match gguf.metadata.get(key) {
        Some(GgufValue::U64Array(v)) => Ok(v.clone()),
        Some(GgufValue::U32Array(v)) => Ok(v.iter().map(|&x| x as u64).collect()),
        Some(GgufValue::I32Array(v)) => Ok(v.iter().map(|&x| x as u64).collect()),
        Some(GgufValue::ArraySummary {
            elem_type,
            len,
            data_offset,
            data_end,
        }) => {
            let slice = &gguf.raw_bytes()[*data_offset..*data_end];
            let n = *len as usize;
            let mut out = Vec::with_capacity(n);
            match *elem_type {
                4 => {
                    for i in 0..n {
                        out.push(u32::from_le_bytes(slice[i * 4..i * 4 + 4].try_into().unwrap()) as u64);
                    }
                }
                5 => {
                    for i in 0..n {
                        out.push(i32::from_le_bytes(slice[i * 4..i * 4 + 4].try_into().unwrap()) as u64);
                    }
                }
                10 => {
                    for i in 0..n {
                        out.push(u64::from_le_bytes(slice[i * 8..i * 8 + 8].try_into().unwrap()));
                    }
                }
                other => return Err(format!("unexpected elem_type {other} for '{key}'")),
            }
            Ok(out)
        }
        _ => Err(format!("missing array metadata '{key}'")),
    }
}

fn upload_gpu_tensor<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    name: &str,
) -> Result<GpuTensor<'ctx>, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let len = slice.len();
    let buf = ctx.upload_bytes(slice)?;
    gguf.evict_range(off, len);
    Ok(GpuTensor {
        buf,
        ggml_type: info.ggml_type,
    })
}

fn upload_f32_tensor<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    name: &str,
) -> Result<DevBuf<'ctx>, String> {
    let (_, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let len = slice.len();
    let buf = ctx.upload_bytes(slice)?;
    gguf.evict_range(off, len);
    Ok(buf)
}

fn host_view(gguf: &GgufFile, name: &str, n_cols: usize) -> Result<HostTensorView, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let row_bytes = row_byte_stride(info.ggml_type, n_cols)?;
    Ok(HostTensorView {
        off,
        len: slice.len(),
        ggml_type: info.ggml_type,
        row_bytes,
    })
}

fn upload_hc_mixer<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    norm_name: &str,
    down_name: &str,
    up_name: &str,
    inject_name: Option<&str>,
) -> Result<GpuHcMixer<'ctx>, String> {
    Ok(GpuHcMixer {
        norm: upload_f32_tensor(ctx, gguf, norm_name)?,
        down: upload_gpu_tensor(ctx, gguf, down_name)?,
        up: upload_gpu_tensor(ctx, gguf, up_name)?,
        inject: match inject_name {
            Some(n) => Some(upload_gpu_tensor(ctx, gguf, n)?),
            None => None,
        },
    })
}

fn upload_moe<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    blk: usize,
    n_embd: usize,
    n_ff: usize,
) -> Result<HybridMoe<'ctx>, String> {
    let gate_exps = host_view(gguf, &format!("blk.{blk}.ffn_gate_exps.weight"), n_embd)?;
    let up_exps = host_view(gguf, &format!("blk.{blk}.ffn_up_exps.weight"), n_embd)?;
    let down_exps = host_view(gguf, &format!("blk.{blk}.ffn_down_exps.weight"), n_ff)?;
    let g_al = align256(n_ff * gate_exps.row_bytes);
    let u_al = align256(n_ff * up_exps.row_bytes);
    Ok(HybridMoe {
        gate_inp: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_gate_inp.weight"))?,
        shexp_gate_inp: upload_f32_tensor(
            ctx,
            gguf,
            &format!("blk.{blk}.ffn_gate_inp_shexp.weight"),
        )?,
        shexp_gate: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_gate_shexp.weight"))?,
        shexp_up: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_up_shexp.weight"))?,
        shexp_down: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_down_shexp.weight"))?,
        gate_exps,
        up_exps,
        down_exps,
        up_off_in_slot: g_al as u64,
        down_off_in_slot: (g_al + u_al) as u64,
    })
}

impl<'ctx> HybridQwen4V17Engine<'ctx> {
    pub fn load(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        hot_cache_slots: usize,
    ) -> Result<Self, String> {
        let block_count = gguf
            .metadata
            .get("qwen4exp.block_count")
            .and_then(GgufValue::as_u64)
            .ok_or("missing qwen4exp.block_count")? as usize;
        let nextn = gguf
            .metadata
            .get("qwen4exp.nextn_predict_layers")
            .and_then(GgufValue::as_u64)
            .unwrap_or(1) as usize;
        let n_trunk = block_count.saturating_sub(nextn);
        Self::load_stage(ctx, module, gguf, cpu_threads, hot_cache_slots, 0, n_trunk, true)
    }

    pub fn load_stage(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        hot_cache_slots: usize,
        layer_start: usize,
        layer_end: usize,
        has_lm_and_mtp: bool,
    ) -> Result<Self, String> {
        ctx.set_current()?;
        let get_u = |k: &str, default: Option<usize>| -> Result<usize, String> {
            match gguf
                .metadata
                .get(&format!("qwen4exp.{k}"))
                .and_then(GgufValue::as_u64)
            {
                Some(v) => Ok(v as usize),
                None => default.ok_or_else(|| format!("missing qwen4exp.{k}")),
            }
        };

        let block_count = get_u("block_count", None)?;
        let nextn_predict_layers = get_u("nextn_predict_layers", Some(1))?;
        let n_trunk = block_count.saturating_sub(nextn_predict_layers);
        let n_embd = get_u("embedding_length", None)?;
        let n_head = get_u("attention.head_count", None)?;
        let n_head_kv = get_u("attention.head_count_kv", None)?;
        let head_dim = get_u("attention.key_length", Some(256))?;
        let rope_dim = get_u("rope.dimension_count", Some(64))?;
        let expert_count = get_u("expert_count", Some(512))?;
        let expert_used_count = get_u("expert_used_count", Some(10))?;
        let n_ff_exp = get_u("expert_feed_forward_length", Some(640))?;
        let n_ff_shexp = get_u("expert_shared_feed_forward_length", Some(640))?;
        let ssm_conv_kernel = get_u("ssm.conv_kernel", Some(4))?;
        let ssm_state_size = get_u("ssm.state_size", Some(128))?;
        let ssm_group_count = get_u("ssm.group_count", Some(16))?;
        let ssm_time_step_rank = get_u("ssm.time_step_rank", Some(48))?;
        let ssm_inner_size = get_u("ssm.inner_size", Some(6144))?;
        let full_attn_interval = get_u("full_attention_interval", Some(4))?;
        let hc_mult = get_u("hyper_connection.count", Some(4))?;
        let hc_low_rank = get_u("hyper_connection.low_rank", Some(320))?;
        let indexer_n_head = get_u("attention.indexer.head_count", Some(4))?;
        let indexer_head_size = get_u("attention.indexer.key_length", Some(128))?;
        let indexer_top_k = get_u("attention.indexer.top_k", Some(2048))?;
        let rope_freq_base = gguf
            .metadata
            .get("qwen4exp.rope.freq_base")
            .and_then(GgufValue::as_f32)
            .unwrap_or(10_000_000.0) as f64;
        let rms_eps = gguf
            .metadata
            .get("qwen4exp.attention.layer_norm_rms_epsilon")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1e-6);
        let name = gguf
            .metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
            .unwrap_or("Qwen3.8-Flash-Next")
            .to_string();
        let compress_ratios = read_u64_meta_arr(&gguf, "qwen4exp.attention.compress_ratios")
            .unwrap_or_else(|_| vec![0; block_count]);

        let (embd_info, embd_slice) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = *embd_info.dims.get(1).ok_or("token_embd missing vocab dim")? as usize;
        let token_embd_off = (embd_slice.as_ptr() as usize) - (gguf.raw_bytes().as_ptr() as usize);

        let stream = ctx.create_stream()?;
        let ev_lookup = ctx.create_event()?;
        let k = Kernels {
            gemv_q8_0: module.get_fn("gemv_q8_0_sm120")?,
            gemv_q4_k: module.get_fn("gemv_q4_k_sm120")?,
            gemv_q5_0: module.get_fn("gemv_q5_0_sm120")?,
            gemv_q5_1: module.get_fn("gemv_q5_1_sm120")?,
            gemv_q5_k: module.get_fn("gemv_q5_k_sm120")?,
            gemv_q6_k: module.get_fn("gemv_q6_k_sm120")?,
            gemv_iq4_nl: module.get_fn("gemv_iq4_nl_sm120")?,
            gemv_bf16: module.get_fn("gemv_bf16_sm120")?,
            gemv_f32: module.get_fn("gemv_f32_sm120")?,
            gemv2_q8_0: module.get_fn("gemv2_q8_0_sm120")?,
            gemv2_q4_k: module.get_fn("gemv2_q4_k_sm120")?,
            gemv2_q5_0: module.get_fn("gemv2_q5_0_sm120")?,
            gemv2_q5_1: module.get_fn("gemv2_q5_1_sm120")?,
            gemv2_q5_k: module.get_fn("gemv2_q5_k_sm120")?,
            gemv2_q6_k: module.get_fn("gemv2_q6_k_sm120")?,
            gemv2_bf16: module.get_fn("gemv2_bf16_sm120")?,
            gemv2_f32: module.get_fn("gemv2_f32_sm120")?,
            moe_lookup_slots: module.get_fn("moe_lookup_slots_sm120")?,
            moe_lookup_slots_accum: module.get_fn("moe_lookup_slots_accum_sm120")?,
            moe_ind_gu_q4k: module.get_fn("moe_indirect_gate_up_swiglu_q4_k_sm120")?,
            moe_ind_gu_q5k: module.get_fn("moe_indirect_gate_up_swiglu_q5_k_sm120")?,
            moe_ind_dn_q51: module.get_fn("moe_indirect_down_reduce_q5_1_sm120")?,
            moe_ind_dn_q80: module.get_fn("moe_indirect_down_reduce_q8_0_sm120")?,
            hc_norm: module.get_fn("hc_4stream_norm_sm120")?,
            hc_silu: module.get_fn("hc_4stream_silu_scale_sm120")?,
            hc_mix: module.get_fn("hc_4stream_mix_sm120")?,
            hc_combine: module.get_fn("hc_4stream_combine_sm120")?,
            gdn_rec: module.get_fn("gdn_recurrence_sm120")?,
            qsa_score: module.get_fn("qsa_score_blocks_sm120")?,
            qsa_mask: module.get_fn("qsa_build_eviction_mask_sm120")?,
            qsa_gqa: module.get_fn("qsa_sparse_gqa_sm120")?,
            moe_router: module.get_fn("moe_router_top10_sm120")?,
            rmsnorm: module.get_fn("rmsnorm_sm120")?,
            swiglu: module.get_fn("swiglu_mul_sm120")?,
            hc_bcast: module.get_fn("hc_broadcast_embd_sm120")?,
            ssm_conv: module.get_fn("ssm_conv1d_silu_sm120")?,
            split_q: module.get_fn("qwen4_split_q_gate_norm_rope_sm120")?,
            head_rope: module.get_fn("head_rmsnorm_partial_rope_sm120")?,
            kv_append: module.get_fn("kv_append_sm120")?,
            qsa_pool4: module.get_fn("qsa_pool4_norm_rope_sm120")?,
            attn_gate: module.get_fn("attn_sigmoid_gate_sm120")?,
            moe_merge: module.get_fn("moe_merge_shexp_sm120")?,
            ple_gate: module.get_fn("ple_gate_sm120")?,
            ple_conv: module.get_fn("ple_dilated_conv_add_sm120")?,
            mtp_cat: module.get_fn("mtp_concat_eh_sm120")?,
            argmax1: module.get_fn("argmax_f32_stage1_sm120")?,
            argmax2: module.get_fn("argmax_f32_stage2_sm120")?,
            ple_conv_ind: module.get_fn("ple_dilated_conv_add_ind_sm120")?,
            ssm_conv_ind: module.get_fn("ssm_conv1d_silu_ind_sm120")?,
            gdn_rec_ind: module.get_fn("gdn_recurrence_ind_sm120")?,
            split_q_dyn: module.get_fn("qwen4_split_q_gate_norm_rope_dyn_sm120")?,
            head_rope_dyn: module.get_fn("head_rmsnorm_partial_rope_dyn_sm120")?,
            qsa_pool4_ind: module.get_fn("qsa_pool4_norm_rope_ind_sm120")?,
            kv_append_ind: module.get_fn("kv_append_ind_sm120")?,
            qsa_gqa_ind: module.get_fn("qsa_sparse_gqa_ind_sm120")?,
            copy_slab_ind: module.get_fn("copy_slab_ind_sm120")?,
            lora_fwd_a: module.get_fn("lora_fwd_a_sm120")?,
            lora_fwd_b_add: module.get_fn("lora_fwd_b_add_sm120")?,
            gemm_b_q8_0: module.get_fn("gemm_batch_q8_0_sm120")?,
            gemm_b_q4_k: module.get_fn("gemm_batch_q4_k_sm120")?,
            gemm_b_q5_0: module.get_fn("gemm_batch_q5_0_sm120")?,
            gemm_b_q5_1: module.get_fn("gemm_batch_q5_1_sm120")?,
            gemm_b_q5_k: module.get_fn("gemm_batch_q5_k_sm120")?,
            gemm_b_q6_k: module.get_fn("gemm_batch_q6_k_sm120")?,
            gemm_b_bf16: module.get_fn("gemm_batch_bf16_sm120")?,
            gemm_b_f32: module.get_fn("gemm_batch_f32_sm120")?,
            hc_bcast_b: module.get_fn("hc_broadcast_embd_batch_sm120")?,
            hc_norm_b: module.get_fn("hc_4stream_norm_batch_sm120")?,
            hc_silu_b: module.get_fn("hc_4stream_silu_scale_batch_sm120")?,
            hc_mix_b: module.get_fn("hc_4stream_mix_batch_sm120")?,
            hc_combine_b: module.get_fn("hc_4stream_combine_batch_sm120")?,
            swiglu_b: module.get_fn("swiglu_mul_batch_sm120")?,
            moe_router_b: module.get_fn("moe_router_top10_batch_sm120")?,
            moe_lookup_b: module.get_fn("moe_lookup_slots_batch_sm120")?,
            moe_ind_gu_b_q4k: module.get_fn("moe_indirect_gate_up_swiglu_batch_q4_k_sm120")?,
            moe_ind_gu_b_q5k: module.get_fn("moe_indirect_gate_up_swiglu_batch_q5_k_sm120")?,
            moe_ind_dn_b_q51: module.get_fn("moe_indirect_down_reduce_batch_q5_1_sm120")?,
            moe_ind_dn_b_q80: module.get_fn("moe_indirect_down_reduce_batch_q8_0_sm120")?,
            moe_merge_b: module.get_fn("moe_merge_shexp_batch_sm120")?,
            kv_append_pf16: module.get_fn("kv_append_paged_f16_sm120")?,
            kv_append_pf16_ind: module.get_fn("kv_append_paged_f16_ind_sm120")?,
            qsa_pool4_pf16: module.get_fn("qsa_pool4_paged_f16_sm120")?,
            qsa_pool4_pf16_ind: module.get_fn("qsa_pool4_paged_f16_ind_sm120")?,
            qsa_score_pf16: module.get_fn("qsa_score_blocks_paged_f16_sm120")?,
            qsa_gqa_pf16: module.get_fn("qsa_sparse_gqa_paged_f16_sm120")?,
            qsa_gqa_pf16_ind: module.get_fn("qsa_sparse_gqa_paged_f16_ind_sm120")?,
            ssm_conv_b: module.get_fn("ssm_conv1d_silu_batch_sm120")?,
            gdn_rec_b: module.get_fn("gdn_recurrence_batch_sm120")?,
            split_q_b: module.get_fn("qwen4_split_q_gate_norm_rope_batch_sm120")?,
            head_rope_b: module.get_fn("head_rmsnorm_partial_rope_batch_sm120")?,
            kv_append_pf16_b: module.get_fn("kv_append_paged_f16_batch_sm120")?,
            qsa_pool4_pf16_b: module.get_fn("qsa_pool4_paged_f16_batch_sm120")?,
            qsa_score_pf16_b: module.get_fn("qsa_score_blocks_paged_f16_batch_sm120")?,
            qsa_gqa_pf16_b: module.get_fn("qsa_sparse_gqa_paged_f16_batch_sm120")?,
        };

        let (output_hc, output_weight) = if has_lm_and_mtp {
            (
                Some(upload_hc_mixer(
                    ctx,
                    &gguf,
                    "output_hc_norm.weight",
                    "output_hc_down.weight",
                    "output_hc_up.weight",
                    None,
                )?),
                Some(upload_gpu_tensor(ctx, &gguf, "output.weight")?),
            )
        } else {
            (None, None)
        };

        let ple = if let Ok(ple_layers) = read_u64_meta_arr(&gguf, "qwen4exp.ple.layers") {
            if let Some(&il_u64) = ple_layers.first() {
                let il = il_u64 as usize;
                if layer_start <= il && il < layer_end {
                    let ngram_size = get_u("ple.ngram_size", Some(3))?;
                    let heads_per_ngram = get_u("ple.heads_per_ngram", Some(8))?;
                    let head_dim_ple = get_u("embedding_length_per_layer_input", Some(160))?;
                    let conv_kernel = get_u("ple.conv_kernel", Some(4))?;
                    let eos_token_id = get_u("ple.eos_token_id", Some(248044))? as u32;
                    let multipliers = read_u64_meta_arr(&gguf, "qwen4exp.ple.layer_multipliers")?;
                    let head_offsets = read_u64_meta_arr(&gguf, "qwen4exp.ple.head_offsets")?;
                    let head_vocab_sizes = read_u64_meta_arr(&gguf, "qwen4exp.ple.head_vocab_sizes")?;
                    let (_, t_sl) = gguf.tensor_bytes("per_layer_token_embd.weight")?;
                    let table_off = (t_sl.as_ptr() as usize) - (gguf.raw_bytes().as_ptr() as usize);
                    let table_len = t_sl.len();
                    Some(HybridPle {
                        layer_idx: il,
                        ngram_size,
                        heads_per_ngram,
                        head_dim: head_dim_ple,
                        conv_kernel,
                        eos_token_id,
                        multipliers,
                        head_offsets,
                        head_vocab_sizes,
                        table_off,
                        table_len,
                        ple_key: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ple_key.weight"))?,
                        ple_value: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ple_value.weight"))?,
                        ple_norm_key: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_key.weight"))?,
                        ple_norm_query: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_query.weight"))?,
                        ple_norm_conv: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_conv.weight"))?,
                        ple_conv1d: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_conv1d.weight"))?,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut layers = Vec::with_capacity(layer_end - layer_start);
        let mut ssm_slot = 0usize;
        let mut kv_slot = 0usize;
        for il in layer_start..layer_end {
            let hc_attn = upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{il}.hc_attn_norm.weight"),
                &format!("blk.{il}.hc_attn_down.weight"),
                &format!("blk.{il}.hc_attn_up.weight"),
                Some(&format!("blk.{il}.hc_attn_inject.weight")),
            )?;
            let hc_ffn = upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{il}.hc_ffn_norm.weight"),
                &format!("blk.{il}.hc_ffn_down.weight"),
                &format!("blk.{il}.hc_ffn_up.weight"),
                Some(&format!("blk.{il}.hc_ffn_inject.weight")),
            )?;
            let is_recr = (il + 1) % full_attn_interval != 0;
            let mixer = if is_recr {
                let w = GpuSsmWeights {
                    attn_qkv: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_qkv.weight"))?,
                    attn_gate: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_gate.weight"))?,
                    ssm_conv1d: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_conv1d.weight"))?,
                    ssm_a: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_a"))?,
                    ssm_dt_bias: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_dt.bias"))?,
                    ssm_alpha: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_alpha.weight"))?,
                    ssm_beta: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_beta.weight"))?,
                    ssm_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_norm.weight"))?,
                    ssm_out: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_out.weight"))?,
                };
                let slot = ssm_slot;
                ssm_slot += 1;
                GpuMixer::Ssm { ssm_slot: slot, w }
            } else {
                let w = GpuFullAttnWeights {
                    attn_q: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_q.weight"))?,
                    attn_k: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_k.weight"))?,
                    attn_v: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_v.weight"))?,
                    attn_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.attn_q_norm.weight"))?,
                    attn_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.attn_k_norm.weight"))?,
                    attn_output: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_output.weight"))?,
                    indexer_q_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.indexer.q_proj.weight"))?,
                    indexer_k_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.indexer.k_proj.weight"))?,
                    indexer_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.indexer.q_norm.weight"))?,
                    indexer_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.indexer.k_norm.weight"))?,
                    compress_ratio: compress_ratios.get(il).copied().unwrap_or(4) as usize,
                };
                let slot = kv_slot;
                kv_slot += 1;
                GpuMixer::FullAttn { kv_slot: slot, w }
            };
            let moe = upload_moe(ctx, &gguf, il, n_embd, n_ff_exp)?;
            layers.push(HybridLayer {
                hc_attn,
                mixer,
                hc_ffn,
                moe,
            });
        }

        let mtp = if has_lm_and_mtp {
            let mtp_idx = n_trunk;
            let mtp_block = HybridLayer {
                hc_attn: upload_hc_mixer(
                    ctx,
                    &gguf,
                    &format!("blk.{mtp_idx}.hc_attn_norm.weight"),
                    &format!("blk.{mtp_idx}.hc_attn_down.weight"),
                    &format!("blk.{mtp_idx}.hc_attn_up.weight"),
                    Some(&format!("blk.{mtp_idx}.hc_attn_inject.weight")),
                )?,
                mixer: GpuMixer::FullAttn {
                    kv_slot,
                    w: GpuFullAttnWeights {
                        attn_q: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_q.weight"))?,
                        attn_k: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_k.weight"))?,
                        attn_v: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_v.weight"))?,
                        attn_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_q_norm.weight"))?,
                        attn_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_k_norm.weight"))?,
                        attn_output: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_output.weight"))?,
                        indexer_q_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.q_proj.weight"))?,
                        indexer_k_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.k_proj.weight"))?,
                        indexer_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.q_norm.weight"))?,
                        indexer_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.k_norm.weight"))?,
                        compress_ratio: compress_ratios.get(mtp_idx).copied().unwrap_or(0) as usize,
                    },
                },
                hc_ffn: upload_hc_mixer(
                    ctx,
                    &gguf,
                    &format!("blk.{mtp_idx}.hc_ffn_norm.weight"),
                    &format!("blk.{mtp_idx}.hc_ffn_down.weight"),
                    &format!("blk.{mtp_idx}.hc_ffn_up.weight"),
                    Some(&format!("blk.{mtp_idx}.hc_ffn_inject.weight")),
                )?,
                moe: upload_moe(ctx, &gguf, mtp_idx, n_embd, n_ff_exp)?,
            };
            Some(HybridMtp {
                enorm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.enorm.weight"))?,
                hnorm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.hnorm.weight"))?,
                eh_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.eh_proj.weight"))?,
                block: mtp_block,
            })
        } else {
            None
        };

        let hot_cache = GpuHotExpertCache::new(ctx, hot_cache_slots)?;

        let hc_dim = hc_mult * n_embd;
        let qkv_dim = 2 * ssm_group_count * ssm_state_size + ssm_inner_size;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let n_kv_total = kv_slot + if has_lm_and_mtp { 1 } else { 0 };
        let bmax = MAX_PREFILL_BATCH;

        let mut kv_k_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut kv_v_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut idx_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut kv_k_ptrs1 = Vec::with_capacity(n_kv_total);
        let mut kv_v_ptrs1 = Vec::with_capacity(n_kv_total);
        let mut idx_ptrs1 = Vec::with_capacity(n_kv_total);
        let page_tbl_bytes = NATIVE_MAX_PAGES * std::mem::size_of::<u64>();
        for _ in 0..n_kv_total {
            kv_k_ptrs0.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            kv_v_ptrs0.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            idx_ptrs0.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            kv_k_ptrs1.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            kv_v_ptrs1.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            idx_ptrs1.push(ctx.alloc_zeroed(page_tbl_bytes)?);
        }

        let batch = BatchScratch {
            embd: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            res_hc: ctx.alloc_zeroed(bmax * hc_dim * 4)?,
            hc_xn: ctx.alloc_zeroed(bmax * hc_dim * 4)?,
            hc_lo: ctx.alloc_zeroed(bmax * hc_low_rank * 4)?,
            hc_gate: ctx.alloc_zeroed(bmax * hc_dim * 4)?,
            cur: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            inject: ctx.alloc_zeroed(bmax * hc_mult * 4)?,
            qkv: ctx.alloc_zeroed(bmax * qkv_dim * 4)?,
            z_gate: ctx.alloc_zeroed(bmax * ssm_inner_size * 4)?,
            alpha: ctx.alloc_zeroed(bmax * ssm_time_step_rank * 4)?,
            beta: ctx.alloc_zeroed(bmax * ssm_time_step_rank * 4)?,
            y_inner: ctx.alloc_zeroed(bmax * ssm_inner_size * 4)?,
            q_and_gate: ctx.alloc_zeroed(bmax * q_dim * 2 * 4)?,
            k: ctx.alloc_zeroed(bmax * kv_dim * 4)?,
            v: ctx.alloc_zeroed(bmax * kv_dim * 4)?,
            attn_out: ctx.alloc_zeroed(bmax * q_dim * 4)?,
            idx_k: ctx.alloc_zeroed(bmax * indexer_head_size * 4)?,
            idx_q: ctx.alloc_zeroed(bmax * indexer_n_head * indexer_head_size * 4)?,
            idx_scores: ctx.alloc_zeroed(128 * 8192 * 4)?, // 128-tok sub-batch x up to 32k ctx (4 MiB)
            kept_blocks: ctx.alloc_zeroed(128 * QSA_TOP_K_BLOCKS * 4)?,
            layer_out: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            router_logits: ctx.alloc_zeroed(bmax * expert_count * 4)?,
            top_ids: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            top_wts: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            hit_slots: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            miss_cnts: ctx.alloc_zeroed(bmax * 4)?,
            shexp_g: ctx.alloc_zeroed(bmax * n_ff_shexp * 4)?,
            shexp_u: ctx.alloc_zeroed(bmax * n_ff_shexp * 4)?,
            shexp_d: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            ind_inter: ctx.alloc_zeroed(bmax * expert_used_count * n_ff_exp * 4)?,
            moe_gpu_acc: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            moe_cpu: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            ple_emb: ctx.alloc_zeroed(bmax * n_embd * 4)?,
        };

        let sc = Scratch {
            embd: DualBuf::alloc(ctx, n_embd * 4)?,
            res_hc: DualBuf::alloc(ctx, hc_dim * 4)?,
            hc_xn: DualBuf::alloc(ctx, hc_dim * 4)?,
            hc_lo: DualBuf::alloc(ctx, hc_low_rank * 4)?,
            hc_gate: DualBuf::alloc(ctx, hc_dim * 4)?,
            cur: DualBuf::alloc(ctx, n_embd * 4)?,
            inject: DualBuf::alloc(ctx, hc_mult * 4)?,
            qkv: DualBuf::alloc(ctx, qkv_dim * 4)?,
            conv_out: ctx.alloc_zeroed(qkv_dim * 4)?,
            z_gate: DualBuf::alloc(ctx, ssm_inner_size * 4)?,
            alpha: DualBuf::alloc(ctx, ssm_time_step_rank * 4)?,
            beta: DualBuf::alloc(ctx, ssm_time_step_rank * 4)?,
            y_inner: DualBuf::alloc(ctx, ssm_inner_size * 4)?,
            q_and_gate: DualBuf::alloc(ctx, q_dim * 2 * 4)?,
            q: ctx.alloc_zeroed(q_dim * 4)?,
            attn_gate: ctx.alloc_zeroed(q_dim * 4)?,
            k: DualBuf::alloc(ctx, kv_dim * 4)?,
            v: DualBuf::alloc(ctx, kv_dim * 4)?,
            attn_out: DualBuf::alloc(ctx, q_dim * 4)?,
            idx_k: DualBuf::alloc(ctx, indexer_head_size * 4)?,
            idx_q: ctx.alloc_zeroed(indexer_n_head * indexer_head_size * 4)?,
            idx_scores: ctx.alloc_zeroed(MAX_QSA_BLOCKS * 4)?,
            kept_blocks: ctx.alloc_zeroed(QSA_TOP_K_BLOCKS * 4)?,
            kv_k_ptrs0,
            kv_v_ptrs0,
            idx_ptrs0,
            kv_k_ptrs1,
            kv_v_ptrs1,
            idx_ptrs1,
            layer_out: DualBuf::alloc(ctx, n_embd * 4)?,
            router_logits: DualBuf::alloc(ctx, expert_count * 4)?,
            top_ids: DualBuf::alloc(ctx, expert_used_count * 4)?,
            top_wts: DualBuf::alloc(ctx, expert_used_count * 4)?,
            hit_slots: DualBuf::alloc(ctx, expert_used_count * 4)?,
            miss_cnt: DualBuf::alloc(ctx, 4)?,
            total_misses: ctx.alloc_zeroed(4)?,
            shexp_g: DualBuf::alloc(ctx, n_ff_shexp * 4)?,
            shexp_u: DualBuf::alloc(ctx, n_ff_shexp * 4)?,
            shexp_d: DualBuf::alloc(ctx, n_embd * 4)?,
            ind_inter: DualBuf::alloc(ctx, expert_used_count * n_ff_exp * 4)?,
            moe_gpu_acc: DualBuf::alloc(ctx, n_embd * 4)?,
            moe_cpu: DualBuf::alloc(ctx, n_embd * 4)?,
            ple_emb: DualBuf::alloc(ctx, n_embd * 4)?,
            ple_key_raw: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_val_raw: ctx.alloc_zeroed(n_embd * 4)?,
            ple_key: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_query: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_gated: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_normed: ctx.alloc_zeroed(hc_dim * 4)?,
            step_meta: ctx.alloc_zeroed(8)?,
            ptrs_snap: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            ptrs0: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            ptrs1: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            lora_mid: ctx.alloc_zeroed(64 * 4)?,
            logits: DualBuf::alloc(ctx, vocab_size * 4)?,
            arg_vals: ctx.alloc_zeroed(256 * 4)?,
            arg_idxs: ctx.alloc_zeroed(256 * 4)?,
            arg_out_v: DualBuf::alloc(ctx, 4)?,
            arg_out_i: DualBuf::alloc(ctx, 4)?,
            mtp_enorm: ctx.alloc_zeroed(n_embd * 4)?,
            mtp_hnorm: ctx.alloc_zeroed(hc_dim * 4)?,
            mtp_eh_cat: ctx.alloc_zeroed(2 * n_embd * 4)?,
            mtp_res_hc: ctx.alloc_zeroed(hc_dim * 4)?,
            batch,
        };

        let mut pin_kv_k_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut pin_kv_v_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut pin_idx_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut pin_kv_k_ptrs1 = Vec::with_capacity(n_kv_total);
        let mut pin_kv_v_ptrs1 = Vec::with_capacity(n_kv_total);
        let mut pin_idx_ptrs1 = Vec::with_capacity(n_kv_total);
        for _ in 0..n_kv_total {
            pin_kv_k_ptrs0.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_kv_v_ptrs0.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_idx_ptrs0.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_kv_k_ptrs1.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_kv_v_ptrs1.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_idx_ptrs1.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
        }

        let pin = PinnedBounce {
            embd: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            ple_emb: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            cur_ffn: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            moe_out: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            top_ids: [ctx.alloc_pinned(expert_used_count)?, ctx.alloc_pinned(expert_used_count)?],
            top_wts: [ctx.alloc_pinned(expert_used_count)?, ctx.alloc_pinned(expert_used_count)?],
            miss_cnt: [ctx.alloc_pinned(1)?, ctx.alloc_pinned(1)?],
            total_misses: ctx.alloc_pinned(1)?,
            arg_i: [ctx.alloc_pinned(1)?, ctx.alloc_pinned(1)?],
            logits: ctx.alloc_pinned(vocab_size)?,
            step_meta: ctx.alloc_pinned(2)?,
            ptrs_snap: ctx.alloc_pinned(MAX_GRAPH_SLABS)?,
            ptrs0: ctx.alloc_pinned(MAX_GRAPH_SLABS)?,
            ptrs1: ctx.alloc_pinned(MAX_GRAPH_SLABS)?,
            kv_k_ptrs0: pin_kv_k_ptrs0,
            kv_v_ptrs0: pin_kv_v_ptrs0,
            idx_ptrs0: pin_idx_ptrs0,
            kv_k_ptrs1: pin_kv_k_ptrs1,
            kv_v_ptrs1: pin_kv_v_ptrs1,
            idx_ptrs1: pin_idx_ptrs1,
            idx_scores: ctx.alloc_pinned(MAX_QSA_BLOCKS)?,
            kept_blocks: ctx.alloc_pinned(QSA_TOP_K_BLOCKS)?,
            b_embd: ctx.alloc_pinned(bmax * n_embd)?,
            b_ple_emb: ctx.alloc_pinned(bmax * n_embd)?,
            b_cur_ffn: ctx.alloc_pinned(bmax * n_embd)?,
            b_moe_out: ctx.alloc_pinned(bmax * n_embd)?,
            b_top_ids: ctx.alloc_pinned(bmax * expert_used_count)?,
            b_top_wts: ctx.alloc_pinned(bmax * expert_used_count)?,
            b_hit_slots: ctx.alloc_pinned(bmax * expert_used_count)?,
            b_miss_cnts: ctx.alloc_pinned(bmax)?,
            b_kept_blocks: ctx.alloc_pinned(128 * QSA_TOP_K_BLOCKS)?,
        };

        let cfg = Qwen4Config {
            name,
            block_count,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_eps,
            vocab_size,
            expert_count,
            expert_used_count,
            n_ff_exp,
            n_ff_shexp,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            nextn_predict_layers,
        };

        Ok(Self {
            ctx,
            stream,
            ev_lookup,
            gguf,
            cfg,
            hc_mult,
            hc_low_rank,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            layer_start,
            layer_end,
            has_lm_and_mtp,
            n_ssm_layers: ssm_slot,
            n_kv_layers: kv_slot,
            hot_cache,
            fast_path_commits: 0,
            fast_path_rollbacks: 0,
            graph_captures: 0,
            graph_replays: 0,
            graph_rollbacks: 0,
            graph_k1_nolm: None,
            graph_k1_lm: None,
            graph_k2_nolm: None,
            graph_k2_lm: None,
            token_embd_off,
            k,
            sc,
            pin,
            ple,
            layers,
            output_hc,
            output_weight,
            mtp,
            moe_pool: MoeThreadPool::new(cpu_threads, expert_used_count, n_ff_exp),
            touched_moe_ranges: Vec::with_capacity(2048),
            promote_on_miss: true,
            yarn_scale: 1.0,
            qsa_evicted_blocks_total: 0,
            qsa_sparse_steps: 0,
            usb4_promote_threshold: 0,
            usb4_miss_counts: vec![0u16; (layer_end - layer_start + 1) * expert_count],
            pending_usb4_promotions: Vec::with_capacity(1024),
            last_k2_misses: 1,
            kv_vram_page_budget: usize::MAX,
            kv_pages_spilled_to_ddr5: 0,
            kv_pages_hydrated_from_ddr5: 0,
            kv_access_clock: 1,
        })
    }

    pub fn new_branch(&self, pool: &mut GpuSlabPool<'ctx>) -> Result<HybridCowBranch, String> {
        self.ctx.set_current()?;
        let n_kv_total = self.n_kv_layers + if self.has_lm_and_mtp { 1 } else { 0 };
        HybridCowBranch::new(
            self.ctx,
            pool,
            &self.cfg,
            self.n_ssm_layers,
            n_kv_total,
            self.hc_mult,
        )
    }

    pub fn reset_fast_path_stats(&mut self) {
        self.fast_path_commits = 0;
        self.fast_path_rollbacks = 0;
        self.graph_replays = 0;
        self.graph_rollbacks = 0;
    }

    pub fn copy_res_hc_dtoh_sync(&self, dst: &mut [f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        self.ctx.copy_dtoh_async(dst, self.sc.res_hc.ptr(0), self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_res_hc_htod_sync(&self, src: &[f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), src, self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_res_hc_k2_dtoh_sync(&self, dst_k2: &mut [f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        let hc_dim = self.hc_mult * self.cfg.n_embd;
        self.ctx.copy_dtoh_async(&mut dst_k2[..hc_dim], self.sc.res_hc.ptr(0), self.stream.stream)?;
        self.ctx.copy_dtoh_async(&mut dst_k2[hc_dim..2 * hc_dim], self.sc.res_hc.ptr(1), self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_res_hc_k2_htod_sync(&self, src_k2: &[f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        let hc_dim = self.hc_mult * self.cfg.n_embd;
        self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), &src_k2[..hc_dim], self.stream.stream)?;
        self.ctx.copy_htod_async(self.sc.res_hc.ptr(1), &src_k2[hc_dim..2 * hc_dim], self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_batch_res_hc_dtoh_sync(&self, dst: &mut [f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        self.ctx.copy_dtoh_async(dst, self.sc.batch.res_hc.ptr, self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_batch_res_hc_htod_sync(&self, src: &[f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        self.ctx.copy_htod_async(self.sc.batch.res_hc.ptr, src, self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    /// Return raw GPU pointers to `blk.47` + `output_hc` + `LM head` weights already in VRAM.
    pub fn blk47_weight_refs(&self) -> Result<Blk47WeightRefs, String> {
        let local_idx = 47usize
            .checked_sub(self.layer_start)
            .ok_or("engine stage does not contain blk.47")?;
        let layer = self.layers.get(local_idx).ok_or("blk.47 out of stage range")?;
        let attn_output_ptr = match &layer.mixer {
            GpuMixer::FullAttn { w, .. } => w.attn_output.buf.ptr,
            _ => return Err("blk.47 is expected to be FullAttn".into()),
        };
        let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
        let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
        Ok(Blk47WeightRefs {
            attn_output_ptr,
            hc_ffn_norm_ptr: layer.hc_ffn.norm.ptr,
            hc_ffn_down_ptr: layer.hc_ffn.down.buf.ptr,
            hc_ffn_up_ptr: layer.hc_ffn.up.buf.ptr,
            hc_ffn_inject_ptr: layer.hc_ffn.inject.as_ref().unwrap().buf.ptr,
            shexp_gate_inp_ptr: layer.moe.shexp_gate_inp.ptr,
            shexp_gate_ptr: layer.moe.shexp_gate.buf.ptr,
            shexp_up_ptr: layer.moe.shexp_up.buf.ptr,
            shexp_down_ptr: layer.moe.shexp_down.buf.ptr,
            output_hc_norm_ptr: ohc.norm.ptr,
            output_hc_down_ptr: ohc.down.buf.ptr,
            output_hc_up_ptr: ohc.up.buf.ptr,
            output_weight_ptr: ow.buf.ptr,
        })
    }

    /// Return the layer-0 top-1 routed expert ID for `token_id` at the current branch state
    /// (read-only probe used to pick one exact known-hot expert for the forced-eviction test).
    pub fn probe_layer0_top0_expert(
        &mut self,
        token_id: u32,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &HybridCowBranch,
    ) -> Result<u16, String> {
        self.ctx.set_current()?;
        let mut tmp = branch.fork(pool);
        let pos = tmp.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

        self.lookup_token_embd_into(token_id, 0)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        {
            let mut pe = self.sc.embd.ptr(0);
            let mut pr = self.sc.res_hc.ptr(0);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[0].hc_attn, 0)?;
        let full_attn = match &self.layers[0].mixer {
            GpuMixer::Ssm { ssm_slot, w } => {
                self.run_ssm_k1(*ssm_slot, w, pool, &mut tmp)?;
                None
            }
            GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
        };
        if let Some((kv_slot, wr)) = full_attn {
            self.run_full_attn_k1(kv_slot, wr, pos, pos, pool, &mut tmp)?;
        }
        self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
        self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[0].hc_ffn, 0)?;
        let moe = &self.layers[0].moe;
        self.launch_gemv(&moe.gate_inp, self.sc.cur.ptr(0), self.sc.router_logits.ptr(0), self.cfg.expert_count, n_embd)?;
        {
            let mut prl = self.sc.router_logits.ptr(0);
            let mut pti = self.sc.top_ids.ptr(0);
            let mut ptw = self.sc.top_wts.ptr(0);
            let mut ne = self.cfg.expert_count as i32;
            let mut tk = self.cfg.expert_used_count as i32;
            let mut a: [*mut c_void; 5] = [
                &mut prl as *mut _ as *mut c_void,
                &mut pti as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.ctx.copy_dtoh_async(self.pin.top_ids[0].as_mut_slice(), self.sc.top_ids.ptr(0), st)?;
        self.ctx.stream_sync(st)?;
        let eid = self.pin.top_ids[0].as_slice()[0] as u16;
        tmp.release(pool);
        Ok(eid)
    }

    fn lookup_token_embd_into(&mut self, token_id: u32, slot: usize) -> Result<(), String> {
        let raw = self.gguf.raw_bytes();
        let row_bytes = (self.cfg.n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let off = self.token_embd_off + (token_id as usize) * row_bytes;
        let row_q8 = &raw[off..off + row_bytes];
        let nb = self.cfg.n_embd / Q8_0_BLOCK_ELEMS;
        let dst = self.pin.embd[slot].as_mut_slice();
        for b in 0..nb {
            let bo = b * Q8_0_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([row_q8[bo], row_q8[bo + 1]]));
            let qs = &row_q8[bo + 2..bo + 34];
            for j in 0..32 {
                dst[b * 32 + j] = d * (qs[j] as i8 as f32);
            }
        }
        Ok(())
    }

    fn launch_gemv_raw(
        &self,
        w_ptr: CUdeviceptr,
        ggml_type: GgmlType,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut px = x_ptr;
        let mut py = y_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let grid = [n_rows.div_ceil(4) as u32, 1, 1];
        let block = [128, 1, 1];
        let s = self.stream.stream;

        if ggml_type == GgmlType::Q8_0 {
            let mut pb = 0u64;
            let mut args: [*mut c_void; 6] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(s, self.k.gemv_q8_0, grid, block, 0, &mut args);
        }

        let func = match ggml_type {
            GgmlType::Q4K => self.k.gemv_q4_k,
            GgmlType::Q5_0 => self.k.gemv_q5_0,
            GgmlType::Q5_1 => self.k.gemv_q5_1,
            GgmlType::Q5K => self.k.gemv_q5_k,
            GgmlType::Q6K => self.k.gemv_q6_k,
            GgmlType::Iq4Nl => self.k.gemv_iq4_nl,
            GgmlType::Bf16 => self.k.gemv_bf16,
            GgmlType::F32 => self.k.gemv_f32,
            other => return Err(format!("unsupported K=1 GPU GEMV format {other:?}")),
        };
        let mut args: [*mut c_void; 5] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(s, func, grid, block, 0, &mut args)
    }

    fn launch_gemv(
        &self,
        w: &GpuTensor<'ctx>,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        self.launch_gemv_raw(w.buf.ptr, w.ggml_type, x_ptr, y_ptr, n_rows, n_cols)
    }

    fn launch_gemv2_raw(
        &self,
        w_ptr: CUdeviceptr,
        ggml_type: GgmlType,
        x: &DualBuf<'ctx>,
        y: &DualBuf<'ctx>,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut px0 = x.ptr(0);
        let mut px1 = x.ptr(1);
        let mut py0 = y.ptr(0);
        let mut py1 = y.ptr(1);
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let grid = [n_rows.div_ceil(4) as u32, 1, 1];
        let block = [128, 1, 1];
        let func = match ggml_type {
            GgmlType::Q8_0 => self.k.gemv2_q8_0,
            GgmlType::Q4K => self.k.gemv2_q4_k,
            GgmlType::Q5_0 => self.k.gemv2_q5_0,
            GgmlType::Q5_1 => self.k.gemv2_q5_1,
            GgmlType::Q5K => self.k.gemv2_q5_k,
            GgmlType::Q6K => self.k.gemv2_q6_k,
            GgmlType::Bf16 => self.k.gemv2_bf16,
            GgmlType::F32 => self.k.gemv2_f32,
            other => return Err(format!("unsupported K=2 GPU GEMV format {other:?}")),
        };
        let mut args: [*mut c_void; 7] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px0 as *mut _ as *mut c_void,
            &mut px1 as *mut _ as *mut c_void,
            &mut py0 as *mut _ as *mut c_void,
            &mut py1 as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream.stream, func, grid, block, 0, &mut args)
    }

    fn launch_gemv2(
        &self,
        w: &GpuTensor<'ctx>,
        x: &DualBuf<'ctx>,
        y: &DualBuf<'ctx>,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        self.launch_gemv2_raw(w.buf.ptr, w.ggml_type, x, y, n_rows, n_cols)
    }

    fn launch_gemm_batch_raw(
        &self,
        w_ptr: CUdeviceptr,
        ggml_type: GgmlType,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut px = x_ptr;
        let mut py = y_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let mut bs = batch as i32;
        let grid = [n_rows.div_ceil(4) as u32, batch.div_ceil(8) as u32, 1];
        let block = [128, 1, 1];
        let s = self.stream.stream;

        if ggml_type == GgmlType::Q8_0 {
            let mut pb = 0u64;
            let mut args: [*mut c_void; 7] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(s, self.k.gemm_b_q8_0, grid, block, 0, &mut args);
        }
        let func = match ggml_type {
            GgmlType::Q4K => self.k.gemm_b_q4_k,
            GgmlType::Q5_0 => self.k.gemm_b_q5_0,
            GgmlType::Q5_1 => self.k.gemm_b_q5_1,
            GgmlType::Q5K => self.k.gemm_b_q5_k,
            GgmlType::Q6K => self.k.gemm_b_q6_k,
            GgmlType::Bf16 => self.k.gemm_b_bf16,
            GgmlType::F32 => self.k.gemm_b_f32,
            other => return Err(format!("unsupported batched GPU GEMM format {other:?}")),
        };
        let mut args: [*mut c_void; 6] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(s, func, grid, block, 0, &mut args)
    }

    fn launch_gemm_batch(
        &self,
        w: &GpuTensor<'ctx>,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        self.launch_gemm_batch_raw(w.buf.ptr, w.ggml_type, x_ptr, y_ptr, n_rows, n_cols, batch)
    }

    fn launch_hc_mix_k1(&self, res_hc_ptr: CUdeviceptr, hc: &GpuHcMixer<'ctx>, slot: usize) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let st = self.stream.stream;

        {
            let mut px = res_hc_ptr;
            let mut pw = hc.norm.ptr;
            let mut po = self.sc.hc_xn.ptr(slot);
            let mut ne = n_embd as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [mult as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv(&hc.down, self.sc.hc_xn.ptr(slot), self.sc.hc_lo.ptr(slot), self.hc_low_rank, hc_dim)?;
        {
            let mut plo = self.sc.hc_lo.ptr(slot);
            let mut n = self.hc_low_rank as i32;
            let mut inv_hc = 1.0f32 / (mult as f32);
            let mut a: [*mut c_void; 3] = [
                &mut plo as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_silu, [self.hc_low_rank.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv(&hc.up, self.sc.hc_lo.ptr(slot), self.sc.hc_gate.ptr(slot), hc_dim, self.hc_low_rank)?;
        {
            let mut pxn = self.sc.hc_xn.ptr(slot);
            let mut pg = self.sc.hc_gate.ptr(slot);
            let mut pm = self.sc.cur.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_mix, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        if let Some(ref inj) = hc.inject {
            self.launch_gemv(inj, self.sc.hc_xn.ptr(slot), self.sc.inject.ptr(slot), mult, hc_dim)?;
        }
        Ok(())
    }

    fn launch_hc_mix_k2(&self, hc: &GpuHcMixer<'ctx>) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let st = self.stream.stream;

        for slot in 0..2 {
            let mut px = self.sc.res_hc.ptr(slot);
            let mut pw = hc.norm.ptr;
            let mut po = self.sc.hc_xn.ptr(slot);
            let mut ne = n_embd as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [mult as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv2(&hc.down, &self.sc.hc_xn, &self.sc.hc_lo, self.hc_low_rank, hc_dim)?;
        for slot in 0..2 {
            let mut plo = self.sc.hc_lo.ptr(slot);
            let mut n = self.hc_low_rank as i32;
            let mut inv_hc = 1.0f32 / (mult as f32);
            let mut a: [*mut c_void; 3] = [
                &mut plo as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_silu, [self.hc_low_rank.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv2(&hc.up, &self.sc.hc_lo, &self.sc.hc_gate, hc_dim, self.hc_low_rank)?;
        for slot in 0..2 {
            let mut pxn = self.sc.hc_xn.ptr(slot);
            let mut pg = self.sc.hc_gate.ptr(slot);
            let mut pm = self.sc.cur.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_mix, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        if let Some(ref inj) = hc.inject {
            self.launch_gemv2(inj, &self.sc.hc_xn, &self.sc.inject, mult, hc_dim)?;
        }
        Ok(())
    }

    fn launch_hc_combine(&self, res_hc_ptr: CUdeviceptr, block_out_ptr: CUdeviceptr, inject_ptr: CUdeviceptr) -> Result<(), String> {
        let mut pr = res_hc_ptr;
        let mut pb = block_out_ptr;
        let mut pi = inject_ptr;
        let mut ne = self.cfg.n_embd as i32;
        let mut hm = self.hc_mult as i32;
        let mut a: [*mut c_void; 5] = [
            &mut pr as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream.stream,
            self.k.hc_combine,
            [self.cfg.n_embd.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn launch_hc_mix_batch(&self, hc: &GpuHcMixer<'ctx>, batch: usize) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let st = self.stream.stream;

        {
            let mut px = self.sc.batch.res_hc.ptr;
            let mut pw = hc.norm.ptr;
            let mut po = self.sc.batch.hc_xn.ptr;
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 6] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm_b, [mult as u32, batch as u32, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemm_batch(&hc.down, self.sc.batch.hc_xn.ptr, self.sc.batch.hc_lo.ptr, self.hc_low_rank, hc_dim, batch)?;
        {
            let mut plo = self.sc.batch.hc_lo.ptr;
            let mut n = self.hc_low_rank as i32;
            let mut inv_hc = 1.0f32 / (mult as f32);
            let mut a: [*mut c_void; 3] = [
                &mut plo as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                self.k.hc_silu_b,
                [self.hc_low_rank.div_ceil(256) as u32, batch as u32, 1],
                [256, 1, 1],
                0,
                &mut a,
            )?;
        }
        self.launch_gemm_batch(&hc.up, self.sc.batch.hc_lo.ptr, self.sc.batch.hc_gate.ptr, hc_dim, self.hc_low_rank, batch)?;
        {
            let mut pxn = self.sc.batch.hc_xn.ptr;
            let mut pg = self.sc.batch.hc_gate.ptr;
            let mut pm = self.sc.batch.cur.ptr;
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                self.k.hc_mix_b,
                [n_embd.div_ceil(256) as u32, batch as u32, 1],
                [256, 1, 1],
                0,
                &mut a,
            )?;
        }
        if let Some(ref inj) = hc.inject {
            self.launch_gemm_batch(inj, self.sc.batch.hc_xn.ptr, self.sc.batch.inject.ptr, mult, hc_dim, batch)?;
        }
        Ok(())
    }

    fn launch_hc_combine_batch(&self, batch: usize) -> Result<(), String> {
        let mut pr = self.sc.batch.res_hc.ptr;
        let mut pb = self.sc.batch.layer_out.ptr;
        let mut pi = self.sc.batch.inject.ptr;
        let mut ne = self.cfg.n_embd as i32;
        let mut hm = self.hc_mult as i32;
        let mut a: [*mut c_void; 5] = [
            &mut pr as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream.stream,
            self.k.hc_combine_b,
            [self.cfg.n_embd.div_ceil(256) as u32, batch as u32, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn run_ple_gpu_slot(
        &mut self,
        token_id: u32,
        prev_tok_override: Option<u32>,
        slot: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let Some(ref ple) = self.ple else {
            return Ok(());
        };
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let hc_dim = n_embd * hc;
        let st = self.stream.stream;

        let mut ctx_toks = [ple.eos_token_id as u64; 8];
        ctx_toks[0] = token_id as u64;
        let mut cut = false;
        let hist_len = branch.token_history.len();
        let extra = if prev_tok_override.is_some() { 1 } else { 0 };
        let virt_len = hist_len + extra;
        for s in 1..ple.ngram_size {
            if !cut && virt_len >= s {
                let prev_t = if s == 1 && prev_tok_override.is_some() {
                    prev_tok_override.unwrap()
                } else {
                    branch.token_history[virt_len - s]
                };
                if prev_t == ple.eos_token_id {
                    cut = true;
                } else {
                    ctx_toks[s] = prev_t as u64;
                }
            } else {
                cut = true;
            }
        }
        let row_bytes = (ple.head_dim / IQ4_NL_BLOCK_ELEMS) * IQ4_NL_BLOCK_BYTES;
        let raw = self.gguf.raw_bytes();
        let table_bytes = &raw[ple.table_off..ple.table_off + ple.table_len];
        let ple_dst = self.pin.ple_emb[slot].as_mut_slice();
        for n in 2..=ple.ngram_size {
            let mut mixed = ctx_toks[0].wrapping_mul(ple.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx_toks[j].wrapping_mul(ple.multipliers[j]);
            }
            let base = (n - 2) * ple.heads_per_ngram;
            for g in 0..ple.heads_per_ngram {
                let h_i = base + g;
                let row_idx = ((mixed % ple.head_vocab_sizes[h_i]) + ple.head_offsets[h_i]) as usize;
                let roff = row_idx * row_bytes;
                dequant_iq4_nl_row(
                    &table_bytes[roff..roff + row_bytes],
                    &mut ple_dst[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                );
            }
        }
        self.ctx.copy_htod_async(self.sc.ple_emb.ptr(slot), self.pin.ple_emb[slot].as_slice(), st)?;

        self.launch_gemv(&ple.ple_key, self.sc.ple_emb.ptr(slot), self.sc.ple_key_raw.ptr, hc_dim, n_embd)?;
        self.launch_gemv(&ple.ple_value, self.sc.ple_emb.ptr(slot), self.sc.ple_val_raw.ptr, n_embd, n_embd)?;

        let mut ne = n_embd as i32;
        let mut eps = self.cfg.rms_eps;
        {
            let mut px = self.sc.ple_key_raw.ptr;
            let mut pw = ple.ple_norm_key.ptr;
            let mut po = self.sc.ple_key.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut px = self.sc.res_hc.ptr(slot);
            let mut pw = ple.ple_norm_query.ptr;
            let mut po = self.sc.ple_query.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut pk = self.sc.ple_key.ptr;
            let mut pq = self.sc.ple_query.ptr;
            let mut pv = self.sc.ple_val_raw.ptr;
            let mut pg = self.sc.ple_gated.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.ple_gate, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut px = self.sc.ple_gated.ptr;
            let mut pw = ple.ple_norm_conv.ptr;
            let mut po = self.sc.ple_normed.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        let mut p_conv = pool.ensure_mutable(self.ctx, st, &mut branch.ple_conv_slab)?;
        let mut pg = self.sc.ple_gated.ptr;
        let mut pn = self.sc.ple_normed.ptr;
        let mut pw = ple.ple_conv1d.ptr;
        let mut pr = self.sc.res_hc.ptr(slot);
        let mut hd = hc_dim as i32;
        let mut kern = ple.conv_kernel as i32;
        let mut dil = ple.ngram_size as i32;
        let mut a: [*mut c_void; 8] = [
            &mut p_conv as *mut _ as *mut c_void,
            &mut pg as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pr as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut kern as *mut _ as *mut c_void,
            &mut dil as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(st, self.k.ple_conv, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)
    }

    fn run_ple_gpu_batch(
        &mut self,
        tokens: &[u32],
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let Some(ref ple) = self.ple else {
            return Ok(());
        };
        let batch = tokens.len();
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let hc_dim = n_embd * hc;
        let st = self.stream.stream;

        let row_bytes = (ple.head_dim / IQ4_NL_BLOCK_ELEMS) * IQ4_NL_BLOCK_BYTES;
        let raw = self.gguf.raw_bytes();
        let table_bytes = &raw[ple.table_off..ple.table_off + ple.table_len];
        let ple_all = self.pin.b_ple_emb.as_mut_slice();
        let hist_len = branch.token_history.len();

        for t_idx in 0..batch {
            let mut ctx_toks = [ple.eos_token_id as u64; 8];
            ctx_toks[0] = tokens[t_idx] as u64;
            let mut cut = false;
            let virt_len = hist_len + t_idx;
            for s in 1..ple.ngram_size {
                if !cut && virt_len >= s {
                    let abs_pos = virt_len - s;
                    let prev_t = if abs_pos < hist_len {
                        branch.token_history[abs_pos]
                    } else {
                        tokens[abs_pos - hist_len]
                    };
                    if prev_t == ple.eos_token_id {
                        cut = true;
                    } else {
                        ctx_toks[s] = prev_t as u64;
                    }
                } else {
                    cut = true;
                }
            }
            let ple_dst = &mut ple_all[t_idx * n_embd..(t_idx + 1) * n_embd];
            for n in 2..=ple.ngram_size {
                let mut mixed = ctx_toks[0].wrapping_mul(ple.multipliers[0]);
                for j in 1..n {
                    mixed ^= ctx_toks[j].wrapping_mul(ple.multipliers[j]);
                }
                let base = (n - 2) * ple.heads_per_ngram;
                for g in 0..ple.heads_per_ngram {
                    let h_i = base + g;
                    let row_idx = ((mixed % ple.head_vocab_sizes[h_i]) + ple.head_offsets[h_i]) as usize;
                    let roff = row_idx * row_bytes;
                    dequant_iq4_nl_row(
                        &table_bytes[roff..roff + row_bytes],
                        &mut ple_dst[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                    );
                }
            }
        }
        // Single race-free H2D for all `batch` PLE embeddings!
        self.ctx.copy_htod_async(
            self.sc.batch.ple_emb.ptr,
            &self.pin.b_ple_emb.as_slice()[..batch * n_embd],
            st,
        )?;

        let mut ne = n_embd as i32;
        let mut eps = self.cfg.rms_eps;
        let mut hd = hc_dim as i32;
        let mut kern = ple.conv_kernel as i32;
        let mut dil = ple.ngram_size as i32;
        let mut p_conv = pool.ensure_mutable(self.ctx, st, &mut branch.ple_conv_slab)?;

        for t_idx in 0..batch {
            let ple_t_ptr = self.sc.batch.ple_emb.ptr + (t_idx * n_embd * 4) as u64;
            let res_hc_t_ptr = self.sc.batch.res_hc.ptr + (t_idx * hc_dim * 4) as u64;
            self.launch_gemv(&ple.ple_key, ple_t_ptr, self.sc.ple_key_raw.ptr, hc_dim, n_embd)?;
            self.launch_gemv(&ple.ple_value, ple_t_ptr, self.sc.ple_val_raw.ptr, n_embd, n_embd)?;
            {
                let mut px = self.sc.ple_key_raw.ptr;
                let mut pw = ple.ple_norm_key.ptr;
                let mut po = self.sc.ple_key.ptr;
                let mut a: [*mut c_void; 5] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            {
                let mut px = res_hc_t_ptr;
                let mut pw = ple.ple_norm_query.ptr;
                let mut po = self.sc.ple_query.ptr;
                let mut a: [*mut c_void; 5] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            {
                let mut pk = self.sc.ple_key.ptr;
                let mut pq = self.sc.ple_query.ptr;
                let mut pv = self.sc.ple_val_raw.ptr;
                let mut pg = self.sc.ple_gated.ptr;
                let mut a: [*mut c_void; 5] = [
                    &mut pk as *mut _ as *mut c_void,
                    &mut pq as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut pg as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.ple_gate, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            {
                let mut px = self.sc.ple_gated.ptr;
                let mut pw = ple.ple_norm_conv.ptr;
                let mut po = self.sc.ple_normed.ptr;
                let mut a: [*mut c_void; 5] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            let mut pg = self.sc.ple_gated.ptr;
            let mut pn = self.sc.ple_normed.ptr;
            let mut pw = ple.ple_conv1d.ptr;
            let mut pr = res_hc_t_ptr;
            let mut a: [*mut c_void; 8] = [
                &mut p_conv as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut kern as *mut _ as *mut c_void,
                &mut dil as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.ple_conv, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        Ok(())
    }

    fn run_ssm_recurrence_ptr(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        qkv_ptr: CUdeviceptr,
        z_ptr: CUdeviceptr,
        alpha_ptr: CUdeviceptr,
        beta_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let st = self.stream.stream;

        let mut p_conv_buf = pool.ensure_mutable(self.ctx, st, &mut branch.ssm_conv_slabs[ssm_slot])?;
        let mut p_state = pool.ensure_mutable(self.ctx, st, &mut branch.ssm_state_slabs[ssm_slot])?;

        {
            let mut pqkv = qkv_ptr;
            let mut pcw = w.ssm_conv1d.ptr;
            let mut pco = self.sc.conv_out.ptr;
            let mut qd = qkv_dim as i32;
            let mut ck = c.ssm_conv_kernel as i32;
            let mut a: [*mut c_void; 6] = [
                &mut p_conv_buf as *mut _ as *mut c_void,
                &mut pqkv as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pco as *mut _ as *mut c_void,
                &mut qd as *mut _ as *mut c_void,
                &mut ck as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.ssm_conv, [qkv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let qk_bytes = (c.ssm_group_count * c.ssm_state_size * 4) as u64;
            let mut pq = self.sc.conv_out.ptr;
            let mut pk = self.sc.conv_out.ptr + qk_bytes;
            let mut pv = self.sc.conv_out.ptr + 2 * qk_bytes;
            let mut pz = z_ptr;
            let mut pa = alpha_ptr;
            let mut pb = beta_ptr;
            let mut psa = w.ssm_a.ptr;
            let mut pdt = w.ssm_dt_bias.ptr;
            let mut psn = w.ssm_norm.ptr;
            let mut py = y_ptr;
            let mut ng = c.ssm_group_count as i32;
            let mut eps = c.rms_eps;
            let mut a: [*mut c_void; 13] = [
                &mut p_state as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pz as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut psa as *mut _ as *mut c_void,
                &mut pdt as *mut _ as *mut c_void,
                &mut psn as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut ng as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                self.k.gdn_rec,
                [c.ssm_time_step_rank as u32, 1, 1],
                [c.ssm_state_size as u32, 1, 1],
                0,
                &mut a,
            )
        }
    }

    fn run_ssm_recurrence_slot(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        slot: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        self.run_ssm_recurrence_ptr(
            ssm_slot,
            w,
            self.sc.qkv.ptr(slot),
            self.sc.z_gate.ptr(slot),
            self.sc.alpha.ptr(slot),
            self.sc.beta.ptr(slot),
            self.sc.y_inner.ptr(slot),
            pool,
            branch,
        )
    }

    fn run_ssm_k1(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        self.launch_gemv(&w.attn_qkv, self.sc.cur.ptr(0), self.sc.qkv.ptr(0), qkv_dim, c.n_embd)?;
        self.launch_gemv(&w.attn_gate, self.sc.cur.ptr(0), self.sc.z_gate.ptr(0), c.ssm_inner_size, c.n_embd)?;
        self.launch_gemv(&w.ssm_alpha, self.sc.cur.ptr(0), self.sc.alpha.ptr(0), c.ssm_time_step_rank, c.n_embd)?;
        self.launch_gemv(&w.ssm_beta, self.sc.cur.ptr(0), self.sc.beta.ptr(0), c.ssm_time_step_rank, c.n_embd)?;
        self.run_ssm_recurrence_slot(ssm_slot, w, 0, pool, branch)?;
        self.launch_gemv(&w.ssm_out, self.sc.y_inner.ptr(0), self.sc.layer_out.ptr(0), c.n_embd, c.ssm_inner_size)
    }

    fn run_ssm_k2_with_mid(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
        branch_mid: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        self.launch_gemv2(&w.attn_qkv, &self.sc.cur, &self.sc.qkv, qkv_dim, c.n_embd)?;
        self.launch_gemv2(&w.attn_gate, &self.sc.cur, &self.sc.z_gate, c.ssm_inner_size, c.n_embd)?;
        self.launch_gemv2(&w.ssm_alpha, &self.sc.cur, &self.sc.alpha, c.ssm_time_step_rank, c.n_embd)?;
        self.launch_gemv2(&w.ssm_beta, &self.sc.cur, &self.sc.beta, c.ssm_time_step_rank, c.n_embd)?;

        // Token 0 updates `branch` -> `branch_mid` captures exact post-tok0 slabs in O(1)!
        self.run_ssm_recurrence_slot(ssm_slot, w, 0, pool, branch)?;
        pool.replace_retained(&mut branch_mid.ssm_conv_slabs[ssm_slot], branch.ssm_conv_slabs[ssm_slot]);
        pool.replace_retained(&mut branch_mid.ssm_state_slabs[ssm_slot], branch.ssm_state_slabs[ssm_slot]);

        // Token 1 triggers CoW only on `branch` (recycled free list + async GDDR7 DtoD)
        self.run_ssm_recurrence_slot(ssm_slot, w, 1, pool, branch)?;
        self.launch_gemv2(&w.ssm_out, &self.sc.y_inner, &self.sc.layer_out, c.n_embd, c.ssm_inner_size)
    }

    /// Upload active `0..n_pages` device addresses for one KV layer into `kv_k_ptrs0/1`, `kv_v_ptrs0/1`,
    /// `idx_ptrs0/1` using dedicated per-layer, per-slot pinned staging buffers (zero async DMA races!).
    fn upload_kv_page_tables(
        &mut self,
        kv_slot: usize,
        slot_tbl: usize,
        pool: &GpuSlabPool<'ctx>,
        branch: &HybridCowBranch,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        let n_pages = branch.kv_k_pages[kv_slot].len();
        if n_pages == 0 {
            return Ok(());
        }
        let (dk, dv, di, pk_buf, pv_buf, pi_buf) = if slot_tbl == 0 {
            (
                self.sc.kv_k_ptrs0[kv_slot].ptr,
                self.sc.kv_v_ptrs0[kv_slot].ptr,
                self.sc.idx_ptrs0[kv_slot].ptr,
                &mut self.pin.kv_k_ptrs0[kv_slot],
                &mut self.pin.kv_v_ptrs0[kv_slot],
                &mut self.pin.idx_ptrs0[kv_slot],
            )
        } else {
            (
                self.sc.kv_k_ptrs1[kv_slot].ptr,
                self.sc.kv_v_ptrs1[kv_slot].ptr,
                self.sc.idx_ptrs1[kv_slot].ptr,
                &mut self.pin.kv_k_ptrs1[kv_slot],
                &mut self.pin.kv_v_ptrs1[kv_slot],
                &mut self.pin.idx_ptrs1[kv_slot],
            )
        };
        {
            let pbuf = &mut pk_buf.as_mut_slice()[..n_pages];
            for p in 0..n_pages {
                pbuf[p] = match branch.kv_k_pages[kv_slot][p].resident_id() {
                    Some(id) => pool.slab_ptr(id),
                    None => 0u64, // Cold page spilled in host DDR5 (never read unless hydrated first!)
                };
            }
            self.ctx.copy_htod_async(dk, pbuf, st)?;
        }
        {
            let pbuf = &mut pv_buf.as_mut_slice()[..n_pages];
            for p in 0..n_pages {
                pbuf[p] = match branch.kv_v_pages[kv_slot][p].resident_id() {
                    Some(id) => pool.slab_ptr(id),
                    None => 0u64,
                };
            }
            self.ctx.copy_htod_async(dv, pbuf, st)?;
        }
        {
            let pbuf = &mut pi_buf.as_mut_slice()[..n_pages];
            for p in 0..n_pages {
                let id = branch.idx_pooled_k_pages[kv_slot][p]
                    .resident_id()
                    .ok_or("unhydrated idx page in upload_kv_page_tables")?;
                pbuf[p] = pool.slab_ptr(id);
            }
            self.ctx.copy_htod_async(di, pbuf, st)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_full_attn_state_ptr(
        &mut self,
        kv_slot: usize,
        w: FullAttnRefs,
        cur_ptr: CUdeviceptr,
        q_and_gate_ptr: CUdeviceptr,
        k_ptr: CUdeviceptr,
        v_ptr: CUdeviceptr,
        idx_k_ptr: CUdeviceptr,
        attn_out_ptr: CUdeviceptr,
        rope_pos: usize,
        kv_write_pos: usize,
        slot_tbl: usize,
        preuploaded_pages: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_dim;
        let rms_eps = self.cfg.rms_eps;
        let rope_freq_base = self.cfg.rope_freq_base as f32;
        let n_embd = self.cfg.n_embd;
        let seq_len = kv_write_pos + 1;
        let page_idx = kv_write_pos / KV_PAGE_TOKENS;
        let st = self.stream.stream;

        if page_idx >= NATIVE_MAX_PAGES {
            return Err(format!(
                "kv_write_pos {kv_write_pos} exceeds native page table cap ({NATIVE_MAX_CTX})"
            ));
        }
        if !preuploaded_pages {
            branch.ensure_page_mutable_kv(
                self.ctx,
                st,
                pool,
                kv_slot,
                page_idx,
                kv_dim,
                self.indexer_head_size,
            )?;
            self.upload_kv_page_tables(kv_slot, slot_tbl, pool, branch)?;
        }

        let (mut p_k_tbl, mut p_v_tbl, mut p_idx_tbl) = if slot_tbl == 0 {
            (
                self.sc.kv_k_ptrs0[kv_slot].ptr,
                self.sc.kv_v_ptrs0[kv_slot].ptr,
                self.sc.idx_ptrs0[kv_slot].ptr,
            )
        } else {
            (
                self.sc.kv_k_ptrs1[kv_slot].ptr,
                self.sc.kv_v_ptrs1[kv_slot].ptr,
                self.sc.idx_ptrs1[kv_slot].ptr,
            )
        };

        let mut p_kept = 0u64;
        let mut n_kept_blocks = 0i32;
        let kpool_eff = w.compress_ratio.max(1);
        if w.compress_ratio > 0 {
            let idx_dim = self.indexer_head_size;
            let n_idx_h = self.indexer_n_head;
            let kpool = w.compress_ratio;
            let mut p_raw_tail =
                pool.ensure_mutable(self.ctx, st, &mut branch.idx_raw_tail_slabs[kv_slot])?;
            {
                let mut pk = idx_k_ptr;
                let mut pkn = w.indexer_k_norm;
                let mut id = idx_dim as i32;
                let mut kp = kpool as i32;
                let mut pp = kv_write_pos as i32;
                let mut rd = rope_dim as i32;
                let mut eps = rms_eps;
                let mut fb = rope_freq_base;
                let mut ys = self.yarn_scale;
                let mut a: [*mut c_void; 11] = [
                    &mut pk as *mut _ as *mut c_void,
                    &mut p_raw_tail as *mut _ as *mut c_void,
                    &mut p_idx_tbl as *mut _ as *mut c_void,
                    &mut pkn as *mut _ as *mut c_void,
                    &mut id as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut rd as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                    &mut ys as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(
                    st,
                    self.k.qsa_pool4_pf16,
                    [1, 1, 1],
                    [idx_dim as u32, 1, 1],
                    0,
                    &mut a,
                )?;
            }
            let n_pool = seq_len / kpool;
            let top_blocks = (self.indexer_top_k / kpool).min(QSA_TOP_K_BLOCKS);
            if seq_len > self.indexer_top_k && n_pool > top_blocks {
                self.launch_gemv_raw(
                    w.indexer_q_proj.0,
                    w.indexer_q_proj.1,
                    cur_ptr,
                    self.sc.idx_q.ptr,
                    n_idx_h * idx_dim,
                    n_embd,
                )?;
                {
                    let mut pq = self.sc.idx_q.ptr;
                    let mut pqn = w.indexer_q_norm;
                    let mut id = idx_dim as i32;
                    let mut rd = rope_dim as i32;
                    let mut pp = rope_pos as i32;
                    let mut eps = rms_eps;
                    let mut fb = rope_freq_base;
                    let mut a: [*mut c_void; 7] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut pqn as *mut _ as *mut c_void,
                        &mut id as *mut _ as *mut c_void,
                        &mut rd as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fb as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(
                        st,
                        self.k.head_rope,
                        [n_idx_h as u32, 1, 1],
                        [idx_dim as u32, 1, 1],
                        0,
                        &mut a,
                    )?;
                }
                {
                    let mut pq = self.sc.idx_q.ptr;
                    let mut pbs = self.sc.idx_scores.ptr;
                    let mut np = n_pool as i32;
                    let mut nih = n_idx_h as i32;
                    let mut id = idx_dim as i32;
                    let mut a: [*mut c_void; 6] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut p_idx_tbl as *mut _ as *mut c_void,
                        &mut pbs as *mut _ as *mut c_void,
                        &mut np as *mut _ as *mut c_void,
                        &mut nih as *mut _ as *mut c_void,
                        &mut id as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(
                        st,
                        self.k.qsa_score_pf16,
                        [n_pool.div_ceil(4) as u32, 1, 1],
                        [128, 1, 1],
                        0,
                        &mut a,
                    )?;
                }
                // Exact Top-512 (`<= 2,048` tokens) sparse block selection + live eviction counter!
                self.ctx.copy_dtoh_async(
                    &mut self.pin.idx_scores.as_mut_slice()[..n_pool],
                    self.sc.idx_scores.ptr,
                    st,
                )?;
                self.ctx.stream_sync(st)?;
                let (kept, evicted) =
                    select_top_qsa_blocks(&self.pin.idx_scores.as_slice()[..n_pool], top_blocks);
                self.qsa_evicted_blocks_total += evicted as u64;
                self.qsa_sparse_steps += 1;

                // V22 Live GDDR7 <-> DDR5 on-demand hydration of winning QSA Top-2048 pages!
                self.kv_access_clock += 1;
                let clock = self.kv_access_clock;
                let n_pages_cur = branch.kv_k_pages[kv_slot].len();
                let mut prot = vec![false; n_pages_cur];
                let mut win_pages: Vec<usize> = Vec::with_capacity(kept.len() / 2 + 2);
                if page_idx < n_pages_cur {
                    prot[page_idx] = true;
                    win_pages.push(page_idx);
                }
                for &b in &kept {
                    let p = (b as usize) / QSA_BLOCKS_PER_PAGE;
                    if p < n_pages_cur && !prot[p] {
                        prot[p] = true;
                        win_pages.push(p);
                    }
                }
                let hyd = branch.hydrate_kv_pages(
                    self.ctx,
                    st,
                    pool,
                    kv_slot,
                    &win_pages,
                    kv_dim,
                    clock,
                )?;
                let sp = branch.spill_lru_to_budget(
                    self.ctx,
                    st,
                    pool,
                    kv_dim,
                    self.kv_vram_page_budget,
                    kv_slot,
                    &prot,
                    2,
                )?;
                self.kv_pages_hydrated_from_ddr5 += hyd as u64;
                self.kv_pages_spilled_to_ddr5 += sp as u64;
                if hyd > 0 || sp > 0 {
                    self.upload_kv_page_tables(kv_slot, slot_tbl, pool, branch)?;
                }

                let nk = kept.len();
                self.pin.kept_blocks.as_mut_slice()[..nk].copy_from_slice(&kept);
                self.ctx.copy_htod_async(
                    self.sc.kept_blocks.ptr,
                    &self.pin.kept_blocks.as_slice()[..nk],
                    st,
                )?;
                p_kept = self.sc.kept_blocks.ptr;
                n_kept_blocks = nk as i32;
            }
        }
        // Dense attention fallback (`seq_len <= indexer_top_k`): ensure pages `0..=page_idx` are hydrated!
        if p_kept == 0 {
            self.kv_access_clock += 1;
            let clock = self.kv_access_clock;
            let all_p: Vec<usize> = (0..=page_idx).collect();
            let hyd = branch.hydrate_kv_pages(self.ctx, st, pool, kv_slot, &all_p, kv_dim, clock)?;
            self.kv_pages_hydrated_from_ddr5 += hyd as u64;
            if hyd > 0 {
                self.upload_kv_page_tables(kv_slot, slot_tbl, pool, branch)?;
            }
        }

        {
            let mut pqg = q_and_gate_ptr;
            let mut pqn = w.attn_q_norm;
            let mut pq = self.sc.q.ptr;
            let mut pg = self.sc.attn_gate.ptr;
            let mut hd = head_dim as i32;
            let mut rd = rope_dim as i32;
            let mut pp = rope_pos as i32;
            let mut eps = rms_eps;
            let mut fb = rope_freq_base;
            let mut a: [*mut c_void; 9] = [
                &mut pqg as *mut _ as *mut c_void,
                &mut pqn as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut rd as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut fb as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.split_q, [n_head as u32, 1, 1], [head_dim as u32, 1, 1], 0, &mut a)?;
        }
        {
            let mut pk = k_ptr;
            let mut pkn = w.attn_k_norm;
            let mut hd = head_dim as i32;
            let mut rd = rope_dim as i32;
            let mut pp = rope_pos as i32;
            let mut eps = rms_eps;
            let mut fb = rope_freq_base;
            let mut a: [*mut c_void; 7] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pkn as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut rd as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut fb as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.head_rope, [n_head_kv as u32, 1, 1], [head_dim as u32, 1, 1], 0, &mut a)?;
        }

        {
            let mut pk = k_ptr;
            let mut pv = v_ptr;
            let mut kvd = kv_dim as i32;
            let mut sp = kv_write_pos as i32;
            let mut a: [*mut c_void; 6] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut p_k_tbl as *mut _ as *mut c_void,
                &mut p_v_tbl as *mut _ as *mut c_void,
                &mut kvd as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.kv_append_pf16, [kv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut pq = self.sc.q.ptr;
            let mut kp = kpool_eff as i32;
            let mut po = attn_out_ptr;
            let mut nh = n_head as i32;
            let mut nkv = n_head_kv as i32;
            let mut hd = head_dim as i32;
            let mut sl = seq_len as i32;
            let mut a: [*mut c_void; 11] = [
                &mut pq as *mut _ as *mut c_void,
                &mut p_k_tbl as *mut _ as *mut c_void,
                &mut p_v_tbl as *mut _ as *mut c_void,
                &mut p_kept as *mut _ as *mut c_void,
                &mut n_kept_blocks as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.qsa_gqa_pf16, [n_head as u32, 1, 1], [head_dim as u32, 1, 1], 0, &mut a)?;
        }
        {
            let mut po = attn_out_ptr;
            let mut pg = self.sc.attn_gate.ptr;
            let mut n = q_dim as i32;
            let mut a: [*mut c_void; 3] = [
                &mut po as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.attn_gate, [q_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)
        }
    }

    fn run_full_attn_k1(
        &mut self,
        kv_slot: usize,
        w: FullAttnRefs,
        rope_pos: usize,
        kv_write_pos: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        if w.compress_ratio > 0 {
            self.launch_gemv_raw(
                w.indexer_k_proj.0,
                w.indexer_k_proj.1,
                self.sc.cur.ptr(0),
                self.sc.idx_k.ptr(0),
                self.indexer_head_size,
                n_embd,
            )?;
        }
        self.launch_gemv_raw(w.attn_q.0, w.attn_q.1, self.sc.cur.ptr(0), self.sc.q_and_gate.ptr(0), q_dim * 2, n_embd)?;
        self.launch_gemv_raw(w.attn_k.0, w.attn_k.1, self.sc.cur.ptr(0), self.sc.k.ptr(0), kv_dim, n_embd)?;
        self.launch_gemv_raw(w.attn_v.0, w.attn_v.1, self.sc.cur.ptr(0), self.sc.v.ptr(0), kv_dim, n_embd)?;
        self.run_full_attn_state_ptr(
            kv_slot,
            w,
            self.sc.cur.ptr(0),
            self.sc.q_and_gate.ptr(0),
            self.sc.k.ptr(0),
            self.sc.v.ptr(0),
            self.sc.idx_k.ptr(0),
            self.sc.attn_out.ptr(0),
            rope_pos,
            kv_write_pos,
            0,
            false,
            pool,
            branch,
        )?;
        self.launch_gemv_raw(w.attn_output.0, w.attn_output.1, self.sc.attn_out.ptr(0), self.sc.layer_out.ptr(0), n_embd, q_dim)
    }

    fn run_full_attn_k2_with_mid(
        &mut self,
        kv_slot: usize,
        w: FullAttnRefs,
        pos0: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
        branch_mid: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        if w.compress_ratio > 0 {
            self.launch_gemv2_raw(w.indexer_k_proj.0, w.indexer_k_proj.1, &self.sc.cur, &self.sc.idx_k, self.indexer_head_size, n_embd)?;
        }
        self.launch_gemv2_raw(w.attn_q.0, w.attn_q.1, &self.sc.cur, &self.sc.q_and_gate, q_dim * 2, n_embd)?;
        self.launch_gemv2_raw(w.attn_k.0, w.attn_k.1, &self.sc.cur, &self.sc.k, kv_dim, n_embd)?;
        self.launch_gemv2_raw(w.attn_v.0, w.attn_v.1, &self.sc.cur, &self.sc.v, kv_dim, n_embd)?;

        // Token 0 uses `slot_tbl = 0` (`kv_k_ptrs0[kv_slot]`) -> `branch_mid` captures exact post-tok0 pages in O(1)!
        self.run_full_attn_state_ptr(
            kv_slot,
            w,
            self.sc.cur.ptr(0),
            self.sc.q_and_gate.ptr(0),
            self.sc.k.ptr(0),
            self.sc.v.ptr(0),
            self.sc.idx_k.ptr(0),
            self.sc.attn_out.ptr(0),
            pos0,
            pos0,
            0,
            false,
            pool,
            branch,
        )?;
        branch_mid.copy_kv_layer_from(pool, kv_slot, branch);

        // Token 1 uses `slot_tbl = 1` (`kv_k_ptrs1[kv_slot]`) so it NEVER races with tok0's in-flight page table!
        self.run_full_attn_state_ptr(
            kv_slot,
            w,
            self.sc.cur.ptr(1),
            self.sc.q_and_gate.ptr(1),
            self.sc.k.ptr(1),
            self.sc.v.ptr(1),
            self.sc.idx_k.ptr(1),
            self.sc.attn_out.ptr(1),
            pos0 + 1,
            pos0 + 1,
            1,
            false,
            pool,
            branch,
        )?;
        self.launch_gemv2_raw(w.attn_output.0, w.attn_output.1, &self.sc.attn_out, &self.sc.layer_out, n_embd, q_dim)
    }

    fn launch_indirect_cached_moe_slot(
        &self,
        g_type: GgmlType,
        d_type: GgmlType,
        up_off_in_slot: u64,
        down_off_in_slot: u64,
        slot: usize,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_exp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;

        let f_gu = match g_type {
            GgmlType::Q4K => self.k.moe_ind_gu_q4k,
            GgmlType::Q5K => self.k.moe_ind_gu_q5k,
            other => return Err(format!("unsupported indirect gate/up type {other:?}")),
        };
        let f_dn = match d_type {
            GgmlType::Q5_1 => self.k.moe_ind_dn_q51,
            GgmlType::Q8_0 => self.k.moe_ind_dn_q80,
            other => return Err(format!("unsupported indirect down type {other:?}")),
        };

        // 1. Single 2D-grid launch (`160 × 10 = 1,600` CTAs across all 170 RTX 5090 SMs!)
        {
            let mut pa = self.hot_cache.arena_ptr();
            let mut ss = EXPERT_SLOT_STRIDE as u64;
            let mut uo = up_off_in_slot;
            let mut psl = self.sc.hit_slots.ptr(slot);
            let mut px = self.sc.cur.ptr(slot);
            let mut pi = self.sc.ind_inter.ptr(slot);
            let mut nf = n_ff as i32;
            let mut nc = n_embd as i32;
            let mut a: [*mut c_void; 8] = [
                &mut pa as *mut _ as *mut c_void,
                &mut ss as *mut _ as *mut c_void,
                &mut uo as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut nf as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, f_gu, [n_ff.div_ceil(4) as u32, top_k as u32, 1], [128, 1, 1], 0, &mut a)?;
        }
        // 2. Single fused down + weighted reduction launch (`640` CTAs!)
        {
            let mut pa = self.hot_cache.arena_ptr();
            let mut ss = EXPERT_SLOT_STRIDE as u64;
            let mut doff = down_off_in_slot;
            let mut psl = self.sc.hit_slots.ptr(slot);
            let mut pwt = self.sc.top_wts.ptr(slot);
            let mut pi = self.sc.ind_inter.ptr(slot);
            let mut po = self.sc.moe_gpu_acc.ptr(slot);
            let mut tk = top_k as i32;
            let mut nr = n_embd as i32;
            let mut nc = n_ff as i32;
            let mut a: [*mut c_void; 10] = [
                &mut pa as *mut _ as *mut c_void,
                &mut ss as *mut _ as *mut c_void,
                &mut doff as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut pwt as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, f_dn, [n_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a)
        }
    }

    fn run_hybrid_moe_k1(
        &mut self,
        layer_idx: usize,
        is_mtp: bool,
        cpu_miss_ms: &mut f64,
        sync_wait_ms: &mut f64,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;
        let cache_layer = if is_mtp { self.layers.len() } else { layer_idx };

        let (g_view, u_view, d_view, shexp_gi_ptr, up_off, down_off) = {
            let moe = if is_mtp {
                &self.mtp.as_ref().unwrap().block.moe
            } else {
                &self.layers[layer_idx].moe
            };
            // 1. Router + Top-10 + GPU-resident slot lookup (`98 KiB` VRAM table)
            self.launch_gemv(&moe.gate_inp, self.sc.cur.ptr(0), self.sc.router_logits.ptr(0), n_exp, n_embd)?;
            {
                let mut prl = self.sc.router_logits.ptr(0);
                let mut pti = self.sc.top_ids.ptr(0);
                let mut ptw = self.sc.top_wts.ptr(0);
                let mut ne = n_exp as i32;
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 5] = [
                    &mut prl as *mut _ as *mut c_void,
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            {
                let mut pti = self.sc.top_ids.ptr(0);
                let mut ptbl = self.hot_cache.layer_table_ptr(cache_layer);
                let mut psl = self.sc.hit_slots.ptr(0);
                let mut pmc = self.sc.miss_cnt.ptr(0);
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 5] = [
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptbl as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut pmc as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_lookup_slots, [1, 1, 1], [32, 1, 1], 0, &mut a)?;
            }
            // Copy ONLY 4-byte `miss_cnt` and record `ev_lookup` BEFORE launching shexp + indirect MoE!
            self.ctx.copy_dtoh_async(self.pin.miss_cnt[0].as_mut_slice(), self.sc.miss_cnt.ptr(0), st)?;
            self.ctx.record_event(&self.ev_lookup, st)?;

            // Launch GPU shared expert asynchronously BEHIND `ev_lookup`!
            self.launch_gemv(&moe.shexp_gate, self.sc.cur.ptr(0), self.sc.shexp_g.ptr(0), n_sh, n_embd)?;
            self.launch_gemv(&moe.shexp_up, self.sc.cur.ptr(0), self.sc.shexp_u.ptr(0), n_sh, n_embd)?;
            {
                let mut pg = self.sc.shexp_g.ptr(0);
                let mut pu = self.sc.shexp_u.ptr(0);
                let mut n = n_sh as i32;
                let mut a: [*mut c_void; 3] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.swiglu, [n_sh.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            self.launch_gemv(&moe.shexp_down, self.sc.shexp_g.ptr(0), self.sc.shexp_d.ptr(0), n_embd, n_sh)?;
            (moe.gate_exps, moe.up_exps, moe.down_exps, moe.shexp_gate_inp.ptr, moe.up_off_in_slot, moe.down_off_in_slot)
        };

        // Wait ONLY for the 4-byte `miss_cnt` event (while GPU is ALREADY running shexp!)
        let t_sw = Instant::now();
        self.ctx.sync_event(&self.ev_lookup)?;
        *sync_wait_ms += t_sw.elapsed().as_secs_f64() * 1000.0;

        let n_misses = self.pin.miss_cnt[0].as_slice()[0] as usize;
        self.hot_cache.hits += (top_k - n_misses) as u64;
        self.hot_cache.misses += n_misses as u64;

        let mut has_cpu_flag: i32 = 0;
        if n_misses > 0 {
            if self.promote_on_miss
                && self.usb4_promote_threshold == 0
                && self.hot_cache.occupied() < self.hot_cache.capacity
            {
                // Gen5x16 GPU: promote missed experts into GDDR7 first, then execute ALL 10 via indirect `sm_120` SASS
                // -> faster on Gen5x16 AND bit-exact (`0.0e0` diff) vs 100%-hit fast-path!
                self.ctx.copy_dtoh_async(self.pin.top_ids[0].as_mut_slice(), self.sc.top_ids.ptr(0), st)?;
                self.ctx.stream_sync(st)?;

                let t_p0 = Instant::now();
                let raw = self.gguf.raw_bytes();
                let g_eb = n_ff * g_view.row_bytes;
                let u_eb = n_ff * u_view.row_bytes;
                let d_eb = n_embd * d_view.row_bytes;
                for k in 0..top_k {
                    let eid = self.pin.top_ids[0].as_slice()[k];
                    if self.hot_cache.is_resident(cache_layer as u16, eid as u16).is_none() {
                        let e = eid as usize;
                        let g_off = g_view.off + e * g_eb;
                        let u_off = u_view.off + e * u_eb;
                        let d_off = d_view.off + e * d_eb;
                        self.hot_cache.promote(
                            self.ctx,
                            st,
                            cache_layer as u16,
                            eid as u16,
                            &raw[g_off..g_off + g_eb],
                            &raw[u_off..u_off + u_eb],
                            &raw[d_off..d_off + d_eb],
                        )?;
                        self.touched_moe_ranges.push((g_off, g_eb));
                        self.touched_moe_ranges.push((u_off, u_eb));
                        self.touched_moe_ranges.push((d_off, d_eb));
                    }
                }
                *cpu_miss_ms += t_p0.elapsed().as_secs_f64() * 1000.0;

                // Refresh `hit_slots` now that all 10 experts are resident in GDDR7!
                let mut pti = self.sc.top_ids.ptr(0);
                let mut ptbl = self.hot_cache.layer_table_ptr(cache_layer);
                let mut psl = self.sc.hit_slots.ptr(0);
                let mut pmc = self.sc.miss_cnt.ptr(0);
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 5] = [
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptbl as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut pmc as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_lookup_slots, [1, 1, 1], [32, 1, 1], 0, &mut a)?;
                self.launch_indirect_cached_moe_slot(g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
            } else {
                // USB4/TB5 stall-free path: run cached hits on GPU + evaluate misses on 24-thread
                // AVX-512 CPU (`< 0.5 ms` + `10 KiB` H2D instead of `5.5 ms/expert` USB4 promotion!).
                self.launch_indirect_cached_moe_slot(g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
                self.ctx.copy_dtoh_async(self.pin.top_ids[0].as_mut_slice(), self.sc.top_ids.ptr(0), st)?;
                self.ctx.copy_dtoh_async(self.pin.top_wts[0].as_mut_slice(), self.sc.top_wts.ptr(0), st)?;
                self.ctx.copy_dtoh_async(self.pin.cur_ffn[0].as_mut_slice(), self.sc.cur.ptr(0), st)?;
                self.ctx.stream_sync(st)?;

                let t_p0 = Instant::now();
                let mut miss_ids = [0i32; 10];
                let mut miss_wts = [0.0f32; 10];
                let mut nm = 0usize;
                for k in 0..top_k {
                    let eid = self.pin.top_ids[0].as_slice()[k];
                    if self.hot_cache.is_resident(cache_layer as u16, eid as u16).is_none() {
                        miss_ids[nm] = eid;
                        miss_wts[nm] = self.pin.top_wts[0].as_slice()[k];
                        nm += 1;
                        if self.promote_on_miss && self.usb4_promote_threshold > 0 {
                            let idx = cache_layer * n_exp + (eid as usize);
                            if idx < self.usb4_miss_counts.len() {
                                self.usb4_miss_counts[idx] = self.usb4_miss_counts[idx].saturating_add(1);
                                if self.usb4_miss_counts[idx] == self.usb4_promote_threshold {
                                    self.pending_usb4_promotions.push((cache_layer as u16, eid as u16));
                                }
                            }
                        }
                    }
                }
                if nm > 0 {
                    let raw = self.gguf.raw_bytes();
                    self.moe_pool.eval_subset(
                        self.pin.cur_ffn[0].as_slice(),
                        &miss_ids[..nm],
                        &miss_wts[..nm],
                        &raw[g_view.off..g_view.off + g_view.len],
                        &raw[u_view.off..u_view.off + u_view.len],
                        &raw[d_view.off..d_view.off + d_view.len],
                        g_view.ggml_type,
                        u_view.ggml_type,
                        d_view.ggml_type,
                        g_view.row_bytes,
                        u_view.row_bytes,
                        d_view.row_bytes,
                        n_embd,
                        n_ff,
                        self.pin.moe_out[0].as_mut_slice(),
                    );
                    self.ctx.copy_htod_async(self.sc.moe_cpu.ptr(0), self.pin.moe_out[0].as_slice(), st)?;
                    has_cpu_flag = 1;
                }
                *cpu_miss_ms += t_p0.elapsed().as_secs_f64() * 1000.0;
            }
        } else {
            self.launch_indirect_cached_moe_slot(g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
        }

        // Fused merge (`has_gpu = 1, has_cpu = has_cpu_flag`)
        let mut pgi = shexp_gi_ptr;
        let mut pcur = self.sc.cur.ptr(0);
        let mut psh = self.sc.shexp_d.ptr(0);
        let mut pga = self.sc.moe_gpu_acc.ptr(0);
        let mut pcm = self.sc.moe_cpu.ptr(0);
        let mut pout = self.sc.layer_out.ptr(0);
        let mut ne = n_embd as i32;
        let mut hg: i32 = 1;
        let mut hc: i32 = has_cpu_flag;
        let mut a: [*mut c_void; 9] = [
            &mut pgi as *mut _ as *mut c_void,
            &mut pcur as *mut _ as *mut c_void,
            &mut psh as *mut _ as *mut c_void,
            &mut pga as *mut _ as *mut c_void,
            &mut pcm as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut hg as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(st, self.k.moe_merge, [1, 1, 1], [256, 1, 1], 0, &mut a)
    }

    /// Zero-Per-Layer-Sync Speculative Fast-Path MoE (`K=1`):
    /// Atomically increments `d_total_misses` on any miss — ZERO host synchronization!
    fn run_moe_zero_sync_k1(&self, layer_idx: usize) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;
        let moe = &self.layers[layer_idx].moe;

        self.launch_gemv(&moe.gate_inp, self.sc.cur.ptr(0), self.sc.router_logits.ptr(0), n_exp, n_embd)?;
        {
            let mut prl = self.sc.router_logits.ptr(0);
            let mut pti = self.sc.top_ids.ptr(0);
            let mut ptw = self.sc.top_wts.ptr(0);
            let mut ne = n_exp as i32;
            let mut tk = top_k as i32;
            let mut a: [*mut c_void; 5] = [
                &mut prl as *mut _ as *mut c_void,
                &mut pti as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut pti = self.sc.top_ids.ptr(0);
            let mut ptbl = self.hot_cache.layer_table_ptr(layer_idx);
            let mut psl = self.sc.hit_slots.ptr(0);
            let mut ptm = self.sc.total_misses.ptr;
            let mut tk = top_k as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pti as *mut _ as *mut c_void,
                &mut ptbl as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut ptm as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.moe_lookup_slots_accum, [1, 1, 1], [32, 1, 1], 0, &mut a)?;
        }

        self.launch_gemv(&moe.shexp_gate, self.sc.cur.ptr(0), self.sc.shexp_g.ptr(0), n_sh, n_embd)?;
        self.launch_gemv(&moe.shexp_up, self.sc.cur.ptr(0), self.sc.shexp_u.ptr(0), n_sh, n_embd)?;
        {
            let mut pg = self.sc.shexp_g.ptr(0);
            let mut pu = self.sc.shexp_u.ptr(0);
            let mut n = n_sh as i32;
            let mut a: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.swiglu, [n_sh.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv(&moe.shexp_down, self.sc.shexp_g.ptr(0), self.sc.shexp_d.ptr(0), n_embd, n_sh)?;

        self.launch_indirect_cached_moe_slot(
            moe.gate_exps.ggml_type,
            moe.down_exps.ggml_type,
            moe.up_off_in_slot,
            moe.down_off_in_slot,
            0,
        )?;

        let mut pgi = moe.shexp_gate_inp.ptr;
        let mut pcur = self.sc.cur.ptr(0);
        let mut psh = self.sc.shexp_d.ptr(0);
        let mut pga = self.sc.moe_gpu_acc.ptr(0);
        let mut pcm = self.sc.moe_cpu.ptr(0);
        let mut pout = self.sc.layer_out.ptr(0);
        let mut ne = n_embd as i32;
        let mut hg: i32 = 1;
        let mut hc: i32 = 0;
        let mut a: [*mut c_void; 9] = [
            &mut pgi as *mut _ as *mut c_void,
            &mut pcur as *mut _ as *mut c_void,
            &mut psh as *mut _ as *mut c_void,
            &mut pga as *mut _ as *mut c_void,
            &mut pcm as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut hg as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(st, self.k.moe_merge, [1, 1, 1], [256, 1, 1], 0, &mut a)
    }

    /// Zero-Per-Layer-Sync Speculative Fast-Path MoE (`K=2`):
    /// Atomically increments `d_total_misses` for BOTH tokens — ZERO host synchronization!
    fn run_moe_zero_sync_k2(&self, layer_idx: usize) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;
        let moe = &self.layers[layer_idx].moe;

        self.launch_gemv2(&moe.gate_inp, &self.sc.cur, &self.sc.router_logits, n_exp, n_embd)?;
        for slot in 0..2 {
            let mut prl = self.sc.router_logits.ptr(slot);
            let mut pti = self.sc.top_ids.ptr(slot);
            let mut ptw = self.sc.top_wts.ptr(slot);
            let mut ne = n_exp as i32;
            let mut tk = top_k as i32;
            let mut a: [*mut c_void; 5] = [
                &mut prl as *mut _ as *mut c_void,
                &mut pti as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;

            let mut ptbl = self.hot_cache.layer_table_ptr(layer_idx);
            let mut psl = self.sc.hit_slots.ptr(slot);
            let mut ptm = self.sc.total_misses.ptr;
            let mut al: [*mut c_void; 5] = [
                &mut pti as *mut _ as *mut c_void,
                &mut ptbl as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut ptm as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.moe_lookup_slots_accum, [1, 1, 1], [32, 1, 1], 0, &mut al)?;
        }

        self.launch_gemv2(&moe.shexp_gate, &self.sc.cur, &self.sc.shexp_g, n_sh, n_embd)?;
        self.launch_gemv2(&moe.shexp_up, &self.sc.cur, &self.sc.shexp_u, n_sh, n_embd)?;
        for slot in 0..2 {
            let mut pg = self.sc.shexp_g.ptr(slot);
            let mut pu = self.sc.shexp_u.ptr(slot);
            let mut n = n_sh as i32;
            let mut a: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.swiglu, [n_sh.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv2(&moe.shexp_down, &self.sc.shexp_g, &self.sc.shexp_d, n_embd, n_sh)?;

        self.launch_indirect_cached_moe_slot(
            moe.gate_exps.ggml_type,
            moe.down_exps.ggml_type,
            moe.up_off_in_slot,
            moe.down_off_in_slot,
            0,
        )?;
        self.launch_indirect_cached_moe_slot(
            moe.gate_exps.ggml_type,
            moe.down_exps.ggml_type,
            moe.up_off_in_slot,
            moe.down_off_in_slot,
            1,
        )?;

        for slot in 0..2 {
            let mut pgi = moe.shexp_gate_inp.ptr;
            let mut pcur = self.sc.cur.ptr(slot);
            let mut psh = self.sc.shexp_d.ptr(slot);
            let mut pga = self.sc.moe_gpu_acc.ptr(slot);
            let mut pcm = self.sc.moe_cpu.ptr(slot);
            let mut pout = self.sc.layer_out.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hg: i32 = 1;
            let mut hc: i32 = 0;
            let mut a: [*mut c_void; 9] = [
                &mut pgi as *mut _ as *mut c_void,
                &mut pcur as *mut _ as *mut c_void,
                &mut psh as *mut _ as *mut c_void,
                &mut pga as *mut _ as *mut c_void,
                &mut pcm as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hg as *mut _ as *mut c_void,
                &mut hc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.moe_merge, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        Ok(())
    }

    fn run_hybrid_moe_k2(&mut self, layer_idx: usize) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;

        let (g_view, u_view, d_view, shexp_gi_ptr, up_off, down_off) = {
            let moe = &self.layers[layer_idx].moe;
            // Single GDDR7 read for 512-expert router across K=2!
            self.launch_gemv2(&moe.gate_inp, &self.sc.cur, &self.sc.router_logits, n_exp, n_embd)?;
            for slot in 0..2 {
                let mut prl = self.sc.router_logits.ptr(slot);
                let mut pti = self.sc.top_ids.ptr(slot);
                let mut ptw = self.sc.top_wts.ptr(slot);
                let mut ne = n_exp as i32;
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 5] = [
                    &mut prl as *mut _ as *mut c_void,
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;

                let mut ptbl = self.hot_cache.layer_table_ptr(layer_idx);
                let mut psl = self.sc.hit_slots.ptr(slot);
                let mut pmc = self.sc.miss_cnt.ptr(slot);
                let mut al: [*mut c_void; 5] = [
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptbl as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut pmc as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_lookup_slots, [1, 1, 1], [32, 1, 1], 0, &mut al)?;
                self.ctx.copy_dtoh_async(self.pin.miss_cnt[slot].as_mut_slice(), self.sc.miss_cnt.ptr(slot), st)?;
                self.ctx.copy_dtoh_async(self.pin.top_ids[slot].as_mut_slice(), self.sc.top_ids.ptr(slot), st)?;
                self.ctx.copy_dtoh_async(self.pin.top_wts[slot].as_mut_slice(), self.sc.top_wts.ptr(slot), st)?;
                self.ctx.copy_dtoh_async(self.pin.cur_ffn[slot].as_mut_slice(), self.sc.cur.ptr(slot), st)?;
            }
            self.ctx.record_event(&self.ev_lookup, st)?;

            // Single GDDR7 read for shared expert across K=2!
            self.launch_gemv2(&moe.shexp_gate, &self.sc.cur, &self.sc.shexp_g, n_sh, n_embd)?;
            self.launch_gemv2(&moe.shexp_up, &self.sc.cur, &self.sc.shexp_u, n_sh, n_embd)?;
            for slot in 0..2 {
                let mut pg = self.sc.shexp_g.ptr(slot);
                let mut pu = self.sc.shexp_u.ptr(slot);
                let mut n = n_sh as i32;
                let mut a: [*mut c_void; 3] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.swiglu, [n_sh.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            self.launch_gemv2(&moe.shexp_down, &self.sc.shexp_g, &self.sc.shexp_d, n_embd, n_sh)?;
            (moe.gate_exps, moe.up_exps, moe.down_exps, moe.shexp_gate_inp.ptr, moe.up_off_in_slot, moe.down_off_in_slot)
        };

        // Launch 2D-grid indirect cached MoE for BOTH tokens asynchronously behind `ev_lookup`!
        self.launch_indirect_cached_moe_slot(g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
        self.launch_indirect_cached_moe_slot(g_view.ggml_type, d_view.ggml_type, up_off, down_off, 1)?;

        self.ctx.sync_event(&self.ev_lookup)?;
        let misses = [
            self.pin.miss_cnt[0].as_slice()[0] as usize,
            self.pin.miss_cnt[1].as_slice()[0] as usize,
        ];
        self.hot_cache.hits += (2 * top_k - misses[0] - misses[1]) as u64;
        self.hot_cache.misses += (misses[0] + misses[1]) as u64;

        if misses[0] > 0 || misses[1] > 0 {
            // `top_ids`, `top_wts`, and `cur_ffn` were ALREADY copied before `ev_lookup`, so CPU
            // `eval_grouped_k2` runs 100% OVERLAPPED with GPU `shexp` + `indirect_cached_moe` (`0` extra sync)!
            let raw = self.gguf.raw_bytes();

            // Collect unique misses across BOTH tokens so shared experts are read ONCE from DDR5!
            let mut to_promote = Vec::new();
            let mut k2_entries: Vec<K2ExpertEntry> = Vec::with_capacity(20);
            for slot in 0..2 {
                if misses[slot] == 0 {
                    continue;
                }
                let bit = 1u8 << slot;
                for k in 0..top_k {
                    let eid = self.pin.top_ids[slot].as_slice()[k];
                    if self.hot_cache.is_resident(layer_idx as u16, eid as u16).is_none() {
                        let wt = self.pin.top_wts[slot].as_slice()[k];
                        if let Some(ent) = k2_entries.iter_mut().find(|e| e.expert_id == eid as usize) {
                            ent.mask |= bit;
                            ent.wts[slot] = wt;
                        } else {
                            let mut wts = [0.0f32; 2];
                            wts[slot] = wt;
                            k2_entries.push(K2ExpertEntry {
                                expert_id: eid as usize,
                                mask: bit,
                                wts,
                            });
                            to_promote.push(eid);
                        }
                    }
                }
            }
            if !k2_entries.is_empty() {
                k2_entries.sort_unstable_by_key(|e| e.expert_id);
                if misses[0] > 0 && misses[1] > 0 {
                    let (out0_pin, out1_pin) = self.pin.moe_out.split_at_mut(1);
                    self.moe_pool.eval_grouped_k2(
                        self.pin.cur_ffn[0].as_slice(),
                        self.pin.cur_ffn[1].as_slice(),
                        &k2_entries,
                        &raw[g_view.off..g_view.off + g_view.len],
                        &raw[u_view.off..u_view.off + u_view.len],
                        &raw[d_view.off..d_view.off + d_view.len],
                        g_view.ggml_type,
                        u_view.ggml_type,
                        d_view.ggml_type,
                        g_view.row_bytes,
                        u_view.row_bytes,
                        d_view.row_bytes,
                        n_embd,
                        n_ff,
                        out0_pin[0].as_mut_slice(),
                        out1_pin[0].as_mut_slice(),
                    );
                    self.ctx.copy_htod_async(self.sc.moe_cpu.ptr(0), self.pin.moe_out[0].as_slice(), st)?;
                    self.ctx.copy_htod_async(self.sc.moe_cpu.ptr(1), self.pin.moe_out[1].as_slice(), st)?;
                } else {
                    let slot = if misses[0] > 0 { 0 } else { 1 };
                    let mut miss_ids = [0i32; 16];
                    let mut miss_wts = [0.0f32; 16];
                    let nm = k2_entries.len().min(16);
                    for i in 0..nm {
                        miss_ids[i] = k2_entries[i].expert_id as i32;
                        miss_wts[i] = k2_entries[i].wts[slot];
                    }
                    self.moe_pool.eval_subset(
                        self.pin.cur_ffn[slot].as_slice(),
                        &miss_ids[..nm],
                        &miss_wts[..nm],
                        &raw[g_view.off..g_view.off + g_view.len],
                        &raw[u_view.off..u_view.off + u_view.len],
                        &raw[d_view.off..d_view.off + d_view.len],
                        g_view.ggml_type,
                        u_view.ggml_type,
                        d_view.ggml_type,
                        g_view.row_bytes,
                        u_view.row_bytes,
                        d_view.row_bytes,
                        n_embd,
                        n_ff,
                        self.pin.moe_out[slot].as_mut_slice(),
                    );
                    self.ctx.copy_htod_async(self.sc.moe_cpu.ptr(slot), self.pin.moe_out[slot].as_slice(), st)?;
                }
            }
            if self.promote_on_miss {
                // V22: NEVER stall the critical K=2 decode path on synchronous 3 MiB/expert H2D promotions!
                // Queue missed experts for bounded between-turn flushing (`flush_usb4_promotions`) on BOTH GPUs.
                let thr = self.usb4_promote_threshold.max(1);
                for ei in to_promote {
                    let idx = layer_idx * n_exp + (ei as usize);
                    if idx < self.usb4_miss_counts.len() {
                        self.usb4_miss_counts[idx] = self.usb4_miss_counts[idx].saturating_add(1);
                        if self.usb4_miss_counts[idx] == thr {
                            self.pending_usb4_promotions.push((layer_idx as u16, ei as u16));
                        }
                    }
                }
            }
        }

        for slot in 0..2 {
            let mut pgi = shexp_gi_ptr;
            let mut pcur = self.sc.cur.ptr(slot);
            let mut psh = self.sc.shexp_d.ptr(slot);
            let mut pga = self.sc.moe_gpu_acc.ptr(slot);
            let mut pcm = self.sc.moe_cpu.ptr(slot);
            let mut pout = self.sc.layer_out.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hg: i32 = 1;
            let mut hc: i32 = if misses[slot] > 0 { 1 } else { 0 };
            let mut a: [*mut c_void; 9] = [
                &mut pgi as *mut _ as *mut c_void,
                &mut pcur as *mut _ as *mut c_void,
                &mut psh as *mut _ as *mut c_void,
                &mut pga as *mut _ as *mut c_void,
                &mut pcm as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hg as *mut _ as *mut c_void,
                &mut hc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.moe_merge, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        Ok(())
    }

    fn maybe_evict_cold_moe_pages(&mut self) -> f64 {
        let rss = current_vm_rss_mib();
        if rss > 11_500.0 && !self.touched_moe_ranges.is_empty() {
            // Ensure all async H2D DMAs reading from mmap'd GGUF ranges have completed before MADV_DONTNEED!
            let _ = self.ctx.stream_sync(self.stream.stream);
            for &(off, len) in &self.touched_moe_ranges {
                self.gguf.evict_range(off, len);
            }
            self.touched_moe_ranges.clear();
        }
        rss
    }

    fn launch_argmax_slot(&self, slot: usize) -> Result<(), String> {
        let st = self.stream.stream;
        let mut pl = self.sc.logits.ptr(slot);
        let mut pv = self.sc.arg_vals.ptr;
        let mut pi = self.sc.arg_idxs.ptr;
        let mut n = self.cfg.vocab_size as i32;
        let mut a1: [*mut c_void; 4] = [
            &mut pl as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(st, self.k.argmax1, [256, 1, 1], [256, 1, 1], 0, &mut a1)?;

        let mut pov = self.sc.arg_out_v.ptr(slot);
        let mut poi = self.sc.arg_out_i.ptr(slot);
        let mut nb = 256i32;
        let mut a2: [*mut c_void; 5] = [
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pov as *mut _ as *mut c_void,
            &mut poi as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(st, self.k.argmax2, [1, 1, 1], [256, 1, 1], 0, &mut a2)
    }

    /// Direct numerical parity proof: GPU indirect `HotExpertCache` (`sm_120` SASS) vs CPU `AVX-512`!
    #[allow(dead_code)]
    pub fn verify_indirect_moe_parity(&mut self, layer_idx: usize) -> Result<f32, String> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_exp;
        let st = self.stream.stream;
        let moe = &self.layers[layer_idx].moe;
        let g_view = moe.gate_exps;
        let u_view = moe.up_exps;
        let d_view = moe.down_exps;
        let up_off = moe.up_off_in_slot;
        let down_off = moe.down_off_in_slot;

        let x: Vec<f32> = (0..n_embd).map(|i| (((i * 29) % 97) as f32 - 48.0) * 0.015).collect();
        self.pin.cur_ffn[0].as_mut_slice().copy_from_slice(&x);
        self.ctx.copy_htod_async(self.sc.cur.ptr(0), self.pin.cur_ffn[0].as_slice(), st)?;

        let raw = self.gguf.raw_bytes();
        let g_eb = n_ff * g_view.row_bytes;
        let u_eb = n_ff * u_view.row_bytes;
        let d_eb = n_embd * d_view.row_bytes;
        let test_ids = [0i32, 7, 19, 42, 100, 163, 211, 305, 401, 511];
        let test_wts = [0.20f32, 0.15, 0.12, 0.11, 0.10, 0.09, 0.08, 0.06, 0.05, 0.04];

        let mut cpu_out = vec![0.0f32; n_embd];
        self.moe_pool.eval_subset(
            &x,
            &test_ids,
            &test_wts,
            &raw[g_view.off..g_view.off + g_view.len],
            &raw[u_view.off..u_view.off + u_view.len],
            &raw[d_view.off..d_view.off + d_view.len],
            g_view.ggml_type,
            u_view.ggml_type,
            d_view.ggml_type,
            g_view.row_bytes,
            u_view.row_bytes,
            d_view.row_bytes,
            n_embd,
            n_ff,
            &mut cpu_out,
        );

        let mut slots = [-1i32; 10];
        for (idx, &eid) in test_ids.iter().enumerate() {
            let e = eid as usize;
            let s = self.hot_cache.promote(
                self.ctx,
                st,
                layer_idx as u16,
                eid as u16,
                &raw[g_view.off + e * g_eb..g_view.off + (e + 1) * g_eb],
                &raw[u_view.off + e * u_eb..u_view.off + (e + 1) * u_eb],
                &raw[d_view.off + e * d_eb..d_view.off + (e + 1) * d_eb],
            )?;
            slots[idx] = s as i32;
        }
        self.pin.top_ids[0].as_mut_slice().copy_from_slice(&slots);
        self.pin.top_wts[0].as_mut_slice().copy_from_slice(&test_wts);
        self.ctx.copy_htod_async(self.sc.hit_slots.ptr(0), self.pin.top_ids[0].as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.top_wts.ptr(0), self.pin.top_wts[0].as_slice(), st)?;
        self.launch_indirect_cached_moe_slot(g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
        self.ctx.copy_dtoh_async(self.pin.moe_out[0].as_mut_slice(), self.sc.moe_gpu_acc.ptr(0), st)?;
        self.ctx.stream_sync(st)?;

        Ok(max_abs_diff_f32(&cpu_out, self.pin.moe_out[0].as_slice()))
    }

    pub fn forward_stage_k1_slow(
        &mut self,
        token_id: u32,
        incoming_res_hc: Option<&[f32]>,
        export_res_hc: Option<&mut [f32]>,
        compute_lm_head: bool,
        download_full_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        self.ctx.set_current()?;
        let t_tot = Instant::now();
        let pos = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

        let mut cpu_miss_ms = 0.0f64;
        let mut sync_wait_ms = 0.0f64;

        if let Some(in_hc) = incoming_res_hc {
            self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), in_hc, st)?;
        } else {
            self.lookup_token_embd_into(token_id, 0)?;
            self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
            let mut pe = self.sc.embd.ptr(0);
            let mut pr = self.sc.res_hc.ptr(0);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            if ple_layer_idx == Some(self.layer_start + il) {
                self.run_ple_gpu_slot(token_id, None, 0, pool, branch)?;
            }
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_attn, 0)?;
            let full_attn = match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k1(*ssm_slot, w, pool, branch)?;
                    None
                }
                GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
            };
            if let Some((kv_slot, wr)) = full_attn {
                self.run_full_attn_k1(kv_slot, wr, pos, pos, pool, branch)?;
            }
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_ffn, 0)?;

            self.run_hybrid_moe_k1(il, false, &mut cpu_miss_ms, &mut sync_wait_ms)?;

            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            if il % 8 == 7 {
                peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
            }
        }

        branch.token_history.push(token_id);
        branch.tokens_committed += 1;

        let mut next_token = 0u32;
        let mut logits = None;

        if let Some(dst_hc) = export_res_hc {
            self.ctx.copy_dtoh_async(dst_hc, self.sc.res_hc.ptr(0), st)?;
        }

        if compute_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), ohc, 0)?;
            self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), self.cfg.vocab_size, n_embd)?;
            self.launch_argmax_slot(0)?;
            self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
            if download_full_logits {
                self.ctx.copy_dtoh_async(self.pin.logits.as_mut_slice(), self.sc.logits.ptr(0), st)?;
            }
            let t_sw = Instant::now();
            self.ctx.stream_sync(st)?;
            sync_wait_ms += t_sw.elapsed().as_secs_f64() * 1000.0;

            next_token = self.pin.arg_i[0].as_slice()[0] as u32;
            if download_full_logits {
                logits = Some(self.pin.logits.as_slice().to_vec());
            }
        } else {
            let t_sw = Instant::now();
            self.ctx.stream_sync(st)?;
            sync_wait_ms += t_sw.elapsed().as_secs_f64() * 1000.0;
        }

        peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
        Ok(StepTelemetry {
            next_token,
            total_ms: t_tot.elapsed().as_secs_f64() * 1000.0,
            cpu_launch_ms: 0.0,
            graph_launch_us: 0.0,
            cpu_miss_ms,
            sync_wait_ms,
            peak_rss_mib: peak_rss,
            fast_path_hit: false,
            logits,
        })
    }

    /// Zero-Per-Layer-Sync Speculative Fast-Path (`K=1`):
    /// Snapshots `O(1)` CoW branch -> zeroes 4-byte `d_total_misses` -> enqueues ALL layers + LM head
    /// with ZERO inter-layer host syncs -> syncs ONCE at the end!
    /// On `d_total_misses > 0`: rolls back in `O(1)` (`0` leaks) and runs exact `forward_stage_k1_slow`.
    pub fn forward_stage_k1_fast(
        &mut self,
        token_id: u32,
        incoming_res_hc: Option<&[f32]>,
        mut export_res_hc: Option<&mut [f32]>,
        compute_lm_head: bool,
        download_full_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        self.ctx.set_current()?;
        let t_tot = Instant::now();
        let pos = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

        let mut snap = branch.fork(pool);
        self.ctx.memset_u32_async(&self.sc.total_misses, 0, 1, st)?;

        if let Some(in_hc) = incoming_res_hc {
            self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), in_hc, st)?;
        } else {
            self.lookup_token_embd_into(token_id, 0)?;
            self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
            let mut pe = self.sc.embd.ptr(0);
            let mut pr = self.sc.res_hc.ptr(0);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            if ple_layer_idx == Some(self.layer_start + il) {
                self.run_ple_gpu_slot(token_id, None, 0, pool, branch)?;
            }
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_attn, 0)?;
            let full_attn = match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k1(*ssm_slot, w, pool, branch)?;
                    None
                }
                GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
            };
            if let Some((kv_slot, wr)) = full_attn {
                self.run_full_attn_k1(kv_slot, wr, pos, pos, pool, branch)?;
            }
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_ffn, 0)?;

            self.run_moe_zero_sync_k1(il)?;

            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
        }

        if let Some(ref mut dst_hc) = export_res_hc {
            self.ctx.copy_dtoh_async(dst_hc, self.sc.res_hc.ptr(0), st)?;
        }
        if compute_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), ohc, 0)?;
            self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), self.cfg.vocab_size, n_embd)?;
            self.launch_argmax_slot(0)?;
            self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
            if download_full_logits {
                self.ctx.copy_dtoh_async(self.pin.logits.as_mut_slice(), self.sc.logits.ptr(0), st)?;
            }
        }
        self.ctx.copy_dtoh_async(self.pin.total_misses.as_mut_slice(), self.sc.total_misses.ptr, st)?;

        // SINGLE end-of-trunk host sync across ALL layers!
        let cpu_launch_ms = t_tot.elapsed().as_secs_f64() * 1000.0;
        let t_sw = Instant::now();
        self.ctx.stream_sync(st)?;
        let sync_wait_ms = t_sw.elapsed().as_secs_f64() * 1000.0;

        let total_misses = self.pin.total_misses.as_slice()[0];
        if total_misses == 0 {
            snap.release(pool);
            branch.token_history.push(token_id);
            branch.tokens_committed += 1;
            self.hot_cache.hits += (n_layers * self.cfg.expert_used_count) as u64;
            self.fast_path_commits += 1;
            let next_token = if compute_lm_head {
                self.pin.arg_i[0].as_slice()[0] as u32
            } else {
                0
            };
            let logits = if compute_lm_head && download_full_logits {
                Some(self.pin.logits.as_slice().to_vec())
            } else {
                None
            };
            Ok(StepTelemetry {
                next_token,
                total_ms: t_tot.elapsed().as_secs_f64() * 1000.0,
                cpu_launch_ms,
                graph_launch_us: 0.0,
                cpu_miss_ms: 0.0,
                sync_wait_ms,
                peak_rss_mib: peak_rss,
                fast_path_hit: true,
                logits,
            })
        } else {
            // Miss detected! O(1) CoW rollback (`0` leaks) -> exact slow-path fallback!
            branch.release(pool);
            *branch = snap;
            self.fast_path_rollbacks += 1;
            let mut slow = self.forward_stage_k1_slow(
                token_id,
                incoming_res_hc,
                export_res_hc,
                compute_lm_head,
                download_full_logits,
                pool,
                branch,
            )?;
            slow.total_ms = t_tot.elapsed().as_secs_f64() * 1000.0;
            Ok(slow)
        }
    }

    #[allow(dead_code)]
    pub fn forward_trunk_k1(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        download_full_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        self.forward_stage_k1_slow(token_id, None, None, compute_lm_head, download_full_logits, pool, branch)
    }

    #[allow(dead_code)]
    pub fn forward_trunk_k1_fast(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        download_full_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        self.forward_stage_k1_fast(token_id, None, None, compute_lm_head, download_full_logits, pool, branch)
    }

    /// Zero-Per-Layer-Sync Batched `K=2` Fast-Path with Exact Post-`tok0` `branch_mid` Reuse:
    /// Enqueues ALL `48` layers + `LM head` + `argmax[0..2]` with ZERO inter-layer syncs!
    /// On `d_total_misses > 0`: rolls back in `O(1)` (`0` leaks) and executes `forward_trunk_k2_with_mid`.
    #[allow(dead_code)]
    pub fn forward_trunk_k2_fast_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(K2StepTelemetry, HybridCowBranch), String> {
        self.ctx.set_current()?;
        let pos0 = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

        let mut snap = branch.fork(pool);
        let mut branch_mid = branch.fork(pool);
        self.ctx.memset_u32_async(&self.sc.total_misses, 0, 1, st)?;

        self.lookup_token_embd_into(tok0, 0)?;
        self.lookup_token_embd_into(tok1, 1)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(1), self.pin.embd[1].as_slice(), st)?;
        for slot in 0..2 {
            let mut pe = self.sc.embd.ptr(slot);
            let mut pr = self.sc.res_hc.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            if ple_layer_idx == Some(self.layer_start + il) {
                self.run_ple_gpu_slot(tok0, None, 0, pool, branch)?;
                pool.replace_retained(&mut branch_mid.ple_conv_slab, branch.ple_conv_slab);
                self.run_ple_gpu_slot(tok1, Some(tok0), 1, pool, branch)?;
            }

            self.launch_hc_mix_k2(&self.layers[il].hc_attn)?;
            let full_attn = match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k2_with_mid(*ssm_slot, w, pool, branch, &mut branch_mid)?;
                    None
                }
                GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
            };
            if let Some((kv_slot, wr)) = full_attn {
                self.run_full_attn_k2_with_mid(kv_slot, wr, pos0, pool, branch, &mut branch_mid)?;
            }
            for slot in 0..2 {
                self.launch_hc_combine(
                    self.sc.res_hc.ptr(slot),
                    self.sc.layer_out.ptr(slot),
                    self.sc.inject.ptr(slot),
                )?;
            }
            self.launch_hc_mix_k2(&self.layers[il].hc_ffn)?;
            self.run_moe_zero_sync_k2(il)?;
            for slot in 0..2 {
                self.launch_hc_combine(
                    self.sc.res_hc.ptr(slot),
                    self.sc.layer_out.ptr(slot),
                    self.sc.inject.ptr(slot),
                )?;
            }
        }

        let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
        let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
        self.launch_hc_mix_k2(ohc)?;
        self.launch_gemv2(ow, &self.sc.cur, &self.sc.logits, self.cfg.vocab_size, n_embd)?;
        self.launch_argmax_slot(0)?;
        self.launch_argmax_slot(1)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[1].as_mut_slice(), self.sc.arg_out_i.ptr(1), st)?;
        self.ctx.copy_dtoh_async(self.pin.total_misses.as_mut_slice(), self.sc.total_misses.ptr, st)?;
        self.ctx.stream_sync(st)?;

        if self.pin.total_misses.as_slice()[0] == 0 {
            snap.release(pool);
            branch_mid.token_history.push(tok0);
            branch_mid.tokens_committed += 1;
            branch.token_history.push(tok0);
            branch.token_history.push(tok1);
            branch.tokens_committed += 2;
            self.hot_cache.hits += (2 * n_layers * self.cfg.expert_used_count) as u64;
            self.fast_path_commits += 1;
            Ok((
                K2StepTelemetry {
                    target_1: self.pin.arg_i[0].as_slice()[0] as u32,
                    bonus_2: self.pin.arg_i[1].as_slice()[0] as u32,
                    cpu_launch_ms: 0.0,
                    graph_launch_us: 0.0,
                    peak_rss_mib: peak_rss,
                    fast_path_hit: true,
                },
                branch_mid,
            ))
        } else {
            branch_mid.release(pool);
            branch.release(pool);
            *branch = snap;
            self.fast_path_rollbacks += 1;
            self.forward_trunk_k2_with_mid(tok0, tok1, pool, branch)
        }
    }

    /// Zero-Penalty Batched `K=2` Slow-Path (with miss promotion):
    #[allow(dead_code)]
    pub fn forward_trunk_k2_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(K2StepTelemetry, HybridCowBranch), String> {
        self.ctx.set_current()?;
        let pos0 = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

        let mut branch_mid = branch.fork(pool);

        self.lookup_token_embd_into(tok0, 0)?;
        self.lookup_token_embd_into(tok1, 1)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(1), self.pin.embd[1].as_slice(), st)?;
        for slot in 0..2 {
            let mut pe = self.sc.embd.ptr(slot);
            let mut pr = self.sc.res_hc.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            if ple_layer_idx == Some(self.layer_start + il) {
                self.run_ple_gpu_slot(tok0, None, 0, pool, branch)?;
                pool.replace_retained(&mut branch_mid.ple_conv_slab, branch.ple_conv_slab);
                self.run_ple_gpu_slot(tok1, Some(tok0), 1, pool, branch)?;
            }

            self.launch_hc_mix_k2(&self.layers[il].hc_attn)?;
            let full_attn = match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k2_with_mid(*ssm_slot, w, pool, branch, &mut branch_mid)?;
                    None
                }
                GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
            };
            if let Some((kv_slot, wr)) = full_attn {
                self.run_full_attn_k2_with_mid(kv_slot, wr, pos0, pool, branch, &mut branch_mid)?;
            }
            for slot in 0..2 {
                self.launch_hc_combine(
                    self.sc.res_hc.ptr(slot),
                    self.sc.layer_out.ptr(slot),
                    self.sc.inject.ptr(slot),
                )?;
            }
            self.launch_hc_mix_k2(&self.layers[il].hc_ffn)?;
            self.run_hybrid_moe_k2(il)?;
            for slot in 0..2 {
                self.launch_hc_combine(
                    self.sc.res_hc.ptr(slot),
                    self.sc.layer_out.ptr(slot),
                    self.sc.inject.ptr(slot),
                )?;
            }
            if il % 8 == 7 {
                peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
            }
        }

        branch_mid.token_history.push(tok0);
        branch_mid.tokens_committed += 1;
        branch.token_history.push(tok0);
        branch.token_history.push(tok1);
        branch.tokens_committed += 2;

        let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
        let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
        self.launch_hc_mix_k2(ohc)?;
        self.launch_gemv2(ow, &self.sc.cur, &self.sc.logits, self.cfg.vocab_size, n_embd)?;
        self.launch_argmax_slot(0)?;
        self.launch_argmax_slot(1)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[1].as_mut_slice(), self.sc.arg_out_i.ptr(1), st)?;
        self.ctx.stream_sync(st)?;

        peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
        Ok((
            K2StepTelemetry {
                target_1: self.pin.arg_i[0].as_slice()[0] as u32,
                bonus_2: self.pin.arg_i[1].as_slice()[0] as u32,
                cpu_launch_ms: 0.0,
                graph_launch_us: 0.0,
                peak_rss_mib: peak_rss,
                fast_path_hit: false,
            },
            branch_mid,
        ))
    }

    pub fn run_mtp_draft(
        &mut self,
        next_tok: u32,
        res_slot: usize,
        trunk_pos: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<MtpDraftResult, String> {
        self.ctx.set_current()?;
        let t0 = Instant::now();
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let st = self.stream.stream;
        let mut cm = 0.0f64;
        let mut sw = 0.0f64;

        self.lookup_token_embd_into(next_tok, 0)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;

        {
            let mtp = self.mtp.as_ref().ok_or("stage has no MTP")?;
            let mut px = self.sc.embd.ptr(0);
            let mut pw = mtp.enorm.ptr;
            let mut po = self.sc.mtp_enorm.ptr;
            let mut n = n_embd as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.rmsnorm, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mtp = self.mtp.as_ref().ok_or("stage has no MTP")?;
            let mut px = self.sc.res_hc.ptr(res_slot);
            let mut pw = mtp.hnorm.ptr;
            let mut po = self.sc.mtp_hnorm.ptr;
            let mut ne = n_embd as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        for c in 0..hc {
            let mtp = self.mtp.as_ref().ok_or("stage has no MTP")?;
            let mut pe = self.sc.mtp_enorm.ptr;
            let mut ph = self.sc.mtp_hnorm.ptr;
            let mut pc = self.sc.mtp_eh_cat.ptr;
            let mut ne = n_embd as i32;
            let mut si = c as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pe as *mut _ as *mut c_void,
                &mut ph as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.mtp_cat, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            let dst_ptr = self.sc.mtp_res_hc.ptr + (c * n_embd * 4) as u64;
            self.launch_gemv(&mtp.eh_proj, self.sc.mtp_eh_cat.ptr, dst_ptr, n_embd, 2 * n_embd)?;
        }

        let (mtp_kv_slot, mtp_wr) = {
            let mtp = self.mtp.as_ref().ok_or("stage has no MTP")?;
            self.launch_hc_mix_k1(self.sc.mtp_res_hc.ptr, &mtp.block.hc_attn, 0)?;
            match &mtp.block.mixer {
                GpuMixer::FullAttn { kv_slot, w } => (*kv_slot, w.refs()),
                _ => unreachable!(),
            }
        };
        let mtp_kv_pos = branch.mtp_kv_len;
        self.run_full_attn_k1(mtp_kv_slot, mtp_wr, trunk_pos, mtp_kv_pos, pool, branch)?;
        branch.mtp_kv_len += 1;
        {
            let mtp = self.mtp.as_ref().ok_or("stage has no MTP")?;
            self.launch_hc_combine(self.sc.mtp_res_hc.ptr, self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            self.launch_hc_mix_k1(self.sc.mtp_res_hc.ptr, &mtp.block.hc_ffn, 0)?;
        }
        self.run_hybrid_moe_k1(0, true, &mut cm, &mut sw)?;
        self.launch_hc_combine(self.sc.mtp_res_hc.ptr, self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;

        let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
        let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
        self.launch_hc_mix_k1(self.sc.mtp_res_hc.ptr, ohc, 0)?;
        self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), self.cfg.vocab_size, n_embd)?;
        self.launch_argmax_slot(0)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
        self.ctx.stream_sync(st)?;

        Ok(MtpDraftResult {
            draft_token: self.pin.arg_i[0].as_slice()[0] as u32,
            mtp_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    // =========================================================================
    // V17: Static `cuGraphExec` Capture & Replay (`K=1` & `K=2`, 1-GPU & 2-GPU)
    // =========================================================================

    fn prepare_ple_cpu_slot(
        &mut self,
        token_id: u32,
        prev_tok_override: Option<u32>,
        slot: usize,
        branch: &HybridCowBranch,
    ) {
        let Some(ref ple) = self.ple else {
            return;
        };
        let mut ctx_toks = [ple.eos_token_id as u64; 8];
        ctx_toks[0] = token_id as u64;
        let mut cut = false;
        let hist_len = branch.token_history.len();
        let extra = if prev_tok_override.is_some() { 1 } else { 0 };
        let virt_len = hist_len + extra;
        for s in 1..ple.ngram_size {
            if !cut && virt_len >= s {
                let prev_t = if s == 1 && prev_tok_override.is_some() {
                    prev_tok_override.unwrap()
                } else {
                    branch.token_history[virt_len - s]
                };
                if prev_t == ple.eos_token_id {
                    cut = true;
                } else {
                    ctx_toks[s] = prev_t as u64;
                }
            } else {
                cut = true;
            }
        }
        let row_bytes = (ple.head_dim / IQ4_NL_BLOCK_ELEMS) * IQ4_NL_BLOCK_BYTES;
        let raw = self.gguf.raw_bytes();
        let table_bytes = &raw[ple.table_off..ple.table_off + ple.table_len];
        let ple_dst = self.pin.ple_emb[slot].as_mut_slice();
        for n in 2..=ple.ngram_size {
            let mut mixed = ctx_toks[0].wrapping_mul(ple.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx_toks[j].wrapping_mul(ple.multipliers[j]);
            }
            let base = (n - 2) * ple.heads_per_ngram;
            for g in 0..ple.heads_per_ngram {
                let h_i = base + g;
                let row_idx = ((mixed % ple.head_vocab_sizes[h_i]) + ple.head_offsets[h_i]) as usize;
                let roff = row_idx * row_bytes;
                dequant_iq4_nl_row(
                    &table_bytes[roff..roff + row_bytes],
                    &mut ple_dst[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                );
            }
        }
    }

    fn launch_copy_slab_ind(
        &self,
        dst_ptrs: CUdeviceptr,
        src_ptrs: CUdeviceptr,
        slot_idx: usize,
        n_floats: usize,
    ) -> Result<(), String> {
        let mut pd = dst_ptrs;
        let mut ps = src_ptrs;
        let mut si = slot_idx as i32;
        let mut nf = n_floats as i32;
        let grid_x = ((n_floats / 4).div_ceil(256).min(512).max(1)) as u32;
        let mut a: [*mut c_void; 4] = [
            &mut pd as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream.stream, self.k.copy_slab_ind, [grid_x, 1, 1], [256, 1, 1], 0, &mut a)
    }

    fn capture_ple_ind_slot(
        &self,
        ple: &HybridPle<'ctx>,
        slot: usize,
        dst_ptrs: CUdeviceptr,
        src_ptrs: CUdeviceptr,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let hc_dim = n_embd * hc;
        let st = self.stream.stream;
        let ple_floats = 9 * hc_dim;

        self.launch_copy_slab_ind(dst_ptrs, src_ptrs, PLE_PTR_IDX, ple_floats)?;
        self.launch_gemv(&ple.ple_key, self.sc.ple_emb.ptr(slot), self.sc.ple_key_raw.ptr, hc_dim, n_embd)?;
        self.launch_gemv(&ple.ple_value, self.sc.ple_emb.ptr(slot), self.sc.ple_val_raw.ptr, n_embd, n_embd)?;

        let mut ne = n_embd as i32;
        let mut eps = self.cfg.rms_eps;
        {
            let mut px = self.sc.ple_key_raw.ptr;
            let mut pw = ple.ple_norm_key.ptr;
            let mut po = self.sc.ple_key.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut px = self.sc.res_hc.ptr(slot);
            let mut pw = ple.ple_norm_query.ptr;
            let mut po = self.sc.ple_query.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut pk = self.sc.ple_key.ptr;
            let mut pq = self.sc.ple_query.ptr;
            let mut pv = self.sc.ple_val_raw.ptr;
            let mut pg = self.sc.ple_gated.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.ple_gate, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut px = self.sc.ple_gated.ptr;
            let mut pw = ple.ple_norm_conv.ptr;
            let mut po = self.sc.ple_normed.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut p_ptrs = dst_ptrs;
            let mut sidx = PLE_PTR_IDX as i32;
            let mut pg = self.sc.ple_gated.ptr;
            let mut pn = self.sc.ple_normed.ptr;
            let mut pw = ple.ple_conv1d.ptr;
            let mut pr = self.sc.res_hc.ptr(slot);
            let mut hd = hc_dim as i32;
            let mut kern = ple.conv_kernel as i32;
            let mut dil = ple.ngram_size as i32;
            let mut a: [*mut c_void; 9] = [
                &mut p_ptrs as *mut _ as *mut c_void,
                &mut sidx as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut kern as *mut _ as *mut c_void,
                &mut dil as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.ple_conv_ind, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)
        }
    }

    fn capture_ssm_recurrence_ind_slot(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        slot: usize,
        dst_ptrs: CUdeviceptr,
        src_ptrs: CUdeviceptr,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let conv_floats = c.ssm_conv_kernel * qkv_dim;
        let state_floats = c.ssm_time_step_rank * c.ssm_state_size * c.ssm_state_size;
        let st = self.stream.stream;

        let conv_idx = SSM_CONV_PTR_BASE + ssm_slot;
        let state_idx = SSM_STATE_PTR_BASE + ssm_slot;
        self.launch_copy_slab_ind(dst_ptrs, src_ptrs, conv_idx, conv_floats)?;
        self.launch_copy_slab_ind(dst_ptrs, src_ptrs, state_idx, state_floats)?;

        {
            let mut p_ptrs = dst_ptrs;
            let mut si = conv_idx as i32;
            let mut pqkv = self.sc.qkv.ptr(slot);
            let mut pcw = w.ssm_conv1d.ptr;
            let mut pco = self.sc.conv_out.ptr;
            let mut qd = qkv_dim as i32;
            let mut ck = c.ssm_conv_kernel as i32;
            let mut a: [*mut c_void; 7] = [
                &mut p_ptrs as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut pqkv as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pco as *mut _ as *mut c_void,
                &mut qd as *mut _ as *mut c_void,
                &mut ck as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.ssm_conv_ind, [qkv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let qk_bytes = (c.ssm_group_count * c.ssm_state_size * 4) as u64;
            let mut p_ptrs = dst_ptrs;
            let mut si = state_idx as i32;
            let mut pq = self.sc.conv_out.ptr;
            let mut pk = self.sc.conv_out.ptr + qk_bytes;
            let mut pv = self.sc.conv_out.ptr + 2 * qk_bytes;
            let mut pz = self.sc.z_gate.ptr(slot);
            let mut pa = self.sc.alpha.ptr(slot);
            let mut pb = self.sc.beta.ptr(slot);
            let mut psa = w.ssm_a.ptr;
            let mut pdt = w.ssm_dt_bias.ptr;
            let mut psn = w.ssm_norm.ptr;
            let mut py = self.sc.y_inner.ptr(slot);
            let mut ng = c.ssm_group_count as i32;
            let mut eps = c.rms_eps;
            let mut a: [*mut c_void; 14] = [
                &mut p_ptrs as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pz as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut psa as *mut _ as *mut c_void,
                &mut pdt as *mut _ as *mut c_void,
                &mut psn as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut ng as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                self.k.gdn_rec_ind,
                [c.ssm_time_step_rank as u32, 1, 1],
                [c.ssm_state_size as u32, 1, 1],
                0,
                &mut a,
            )
        }
    }

    fn capture_full_attn_state_ind_slot(
        &self,
        kv_slot: usize,
        w: &GpuFullAttnWeights<'ctx>,
        slot: usize,
        meta_idx: usize,
        dst_ptrs: CUdeviceptr,
        src_ptrs: CUdeviceptr,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;
        let st = self.stream.stream;

        // V21: copy ONLY the single active 16-token FP16 tail page (16 KiB KV / 1 KiB idx)
        // + constant 2 KiB QSA raw tail ring instead of full MAX_SEQ_LEN slabs!
        let kv_page_floats = (KV_PAGE_TOKENS * kv_dim) / 2;
        let idx_raw_floats = QSA_POOL_RATIO * 128;
        let idx_pool_page_floats = (QSA_BLOCKS_PER_PAGE * 128) / 2;
        let (mut p_k_tbl, mut p_v_tbl, mut p_idx_tbl) = if slot == 0 {
            (
                self.sc.kv_k_ptrs0[kv_slot].ptr,
                self.sc.kv_v_ptrs0[kv_slot].ptr,
                self.sc.idx_ptrs0[kv_slot].ptr,
            )
        } else {
            (
                self.sc.kv_k_ptrs1[kv_slot].ptr,
                self.sc.kv_v_ptrs1[kv_slot].ptr,
                self.sc.idx_ptrs1[kv_slot].ptr,
            )
        };

        if w.compress_ratio > 0 {
            let idx_dim = self.indexer_head_size;
            let kpool = w.compress_ratio;
            self.launch_copy_slab_ind(dst_ptrs, src_ptrs, IDX_RAW_PTR_BASE + kv_slot, idx_raw_floats)?;
            self.launch_copy_slab_ind(dst_ptrs, src_ptrs, IDX_POOL_PTR_BASE + kv_slot, idx_pool_page_floats)?;
            let mut pk = self.sc.idx_k.ptr(slot);
            let mut p_raw_tbl = dst_ptrs + (IDX_RAW_PTR_BASE * 8) as u64;
            let mut si = kv_slot as i32;
            let mut pkn = w.indexer_k_norm.ptr;
            let mut id = idx_dim as i32;
            let mut kp = kpool as i32;
            let mut pmeta = self.sc.step_meta.ptr;
            let mut midx = meta_idx as i32;
            let mut rd = c.rope_dim as i32;
            let mut eps = c.rms_eps;
            let mut fb = c.rope_freq_base as f32;
            let mut ys = self.yarn_scale;
            let mut a: [*mut c_void; 13] = [
                &mut pk as *mut _ as *mut c_void,
                &mut p_raw_tbl as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut p_idx_tbl as *mut _ as *mut c_void,
                &mut pkn as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut midx as *mut _ as *mut c_void,
                &mut rd as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut fb as *mut _ as *mut c_void,
                &mut ys as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.qsa_pool4_pf16_ind, [1, 1, 1], [idx_dim as u32, 1, 1], 0, &mut a)?;
        }

        {
            let mut pqg = self.sc.q_and_gate.ptr(slot);
            let mut pqn = w.attn_q_norm.ptr;
            let mut pq = self.sc.q.ptr;
            let mut pg = self.sc.attn_gate.ptr;
            let mut hd = c.head_dim as i32;
            let mut rd = c.rope_dim as i32;
            let mut pmeta = self.sc.step_meta.ptr;
            let mut midx = meta_idx as i32;
            let mut eps = c.rms_eps;
            let mut fb = c.rope_freq_base as f32;
            let mut a: [*mut c_void; 10] = [
                &mut pqg as *mut _ as *mut c_void,
                &mut pqn as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut rd as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut midx as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut fb as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.split_q_dyn, [c.n_head as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
        }
        {
            let mut pk = self.sc.k.ptr(slot);
            let mut pkn = w.attn_k_norm.ptr;
            let mut hd = c.head_dim as i32;
            let mut rd = c.rope_dim as i32;
            let mut pmeta = self.sc.step_meta.ptr;
            let mut midx = meta_idx as i32;
            let mut eps = c.rms_eps;
            let mut fb = c.rope_freq_base as f32;
            let mut a: [*mut c_void; 8] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pkn as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut rd as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut midx as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut fb as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.head_rope_dyn, [c.n_head_kv as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
        }

        self.launch_copy_slab_ind(dst_ptrs, src_ptrs, KV_K_PTR_BASE + kv_slot, kv_page_floats)?;
        self.launch_copy_slab_ind(dst_ptrs, src_ptrs, KV_V_PTR_BASE + kv_slot, kv_page_floats)?;
        {
            let mut pk = self.sc.k.ptr(slot);
            let mut pv = self.sc.v.ptr(slot);
            let mut kvd = kv_dim as i32;
            let mut pmeta = self.sc.step_meta.ptr;
            let mut midx = meta_idx as i32;
            let mut a: [*mut c_void; 7] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut p_k_tbl as *mut _ as *mut c_void,
                &mut p_v_tbl as *mut _ as *mut c_void,
                &mut kvd as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut midx as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.kv_append_pf16_ind, [kv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut pq = self.sc.q.ptr;
            let mut po = self.sc.attn_out.ptr(slot);
            let mut nh = c.n_head as i32;
            let mut nkv = c.n_head_kv as i32;
            let mut hd = c.head_dim as i32;
            let mut pmeta = self.sc.step_meta.ptr;
            let mut midx = meta_idx as i32;
            let mut a: [*mut c_void; 9] = [
                &mut pq as *mut _ as *mut c_void,
                &mut p_k_tbl as *mut _ as *mut c_void,
                &mut p_v_tbl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut midx as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.qsa_gqa_pf16_ind, [c.n_head as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
        }
        {
            let mut po = self.sc.attn_out.ptr(slot);
            let mut pg = self.sc.attn_gate.ptr;
            let mut n = q_dim as i32;
            let mut a: [*mut c_void; 3] = [
                &mut po as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.attn_gate, [q_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)
        }
    }

    fn capture_k1_graph(&self, compute_lm_head: bool) -> Result<CudaGraphExec<'ctx>, String> {
        self.ctx.set_current()?;
        let st = self.stream.stream;
        self.ctx.stream_sync(st)?;

        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;

        self.ctx.begin_capture(st)?;

        if self.layer_start == 0 {
            let mut pe = self.sc.embd.ptr(0);
            let mut pr = self.sc.res_hc.ptr(0);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        for il in 0..self.layers.len() {
            if ple_layer_idx == Some(self.layer_start + il) {
                if let Some(ref ple) = self.ple {
                    self.capture_ple_ind_slot(ple, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                }
            }
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_attn, 0)?;
            match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.launch_gemv(&w.attn_qkv, self.sc.cur.ptr(0), self.sc.qkv.ptr(0), qkv_dim, n_embd)?;
                    self.launch_gemv(&w.attn_gate, self.sc.cur.ptr(0), self.sc.z_gate.ptr(0), c.ssm_inner_size, n_embd)?;
                    self.launch_gemv(&w.ssm_alpha, self.sc.cur.ptr(0), self.sc.alpha.ptr(0), c.ssm_time_step_rank, n_embd)?;
                    self.launch_gemv(&w.ssm_beta, self.sc.cur.ptr(0), self.sc.beta.ptr(0), c.ssm_time_step_rank, n_embd)?;
                    self.capture_ssm_recurrence_ind_slot(*ssm_slot, w, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                    self.launch_gemv(&w.ssm_out, self.sc.y_inner.ptr(0), self.sc.layer_out.ptr(0), n_embd, c.ssm_inner_size)?;
                }
                GpuMixer::FullAttn { kv_slot, w } => {
                    if w.compress_ratio > 0 {
                        self.launch_gemv(&w.indexer_k_proj, self.sc.cur.ptr(0), self.sc.idx_k.ptr(0), self.indexer_head_size, n_embd)?;
                    }
                    self.launch_gemv(&w.attn_q, self.sc.cur.ptr(0), self.sc.q_and_gate.ptr(0), q_dim * 2, n_embd)?;
                    self.launch_gemv(&w.attn_k, self.sc.cur.ptr(0), self.sc.k.ptr(0), kv_dim, n_embd)?;
                    self.launch_gemv(&w.attn_v, self.sc.cur.ptr(0), self.sc.v.ptr(0), kv_dim, n_embd)?;
                    self.capture_full_attn_state_ind_slot(*kv_slot, w, 0, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                    self.launch_gemv(&w.attn_output, self.sc.attn_out.ptr(0), self.sc.layer_out.ptr(0), n_embd, q_dim)?;
                }
            }
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_ffn, 0)?;
            self.run_moe_zero_sync_k1(il)?;
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
        }

        if compute_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), ohc, 0)?;
            self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), c.vocab_size, n_embd)?;
            self.launch_argmax_slot(0)?;
        }

        self.ctx.end_capture_and_instantiate(st)
    }

    fn capture_k2_graph(&self, compute_lm_head: bool) -> Result<CudaGraphExec<'ctx>, String> {
        self.ctx.set_current()?;
        let st = self.stream.stream;
        self.ctx.stream_sync(st)?;

        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;

        self.ctx.begin_capture(st)?;

        if self.layer_start == 0 {
            for slot in 0..2 {
                let mut pe = self.sc.embd.ptr(slot);
                let mut pr = self.sc.res_hc.ptr(slot);
                let mut ne = n_embd as i32;
                let mut hm = self.hc_mult as i32;
                let mut a: [*mut c_void; 4] = [
                    &mut pe as *mut _ as *mut c_void,
                    &mut pr as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut hm as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
        }

        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        for il in 0..self.layers.len() {
            if ple_layer_idx == Some(self.layer_start + il) {
                if let Some(ref ple) = self.ple {
                    self.capture_ple_ind_slot(ple, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                    self.capture_ple_ind_slot(ple, 1, self.sc.ptrs1.ptr, self.sc.ptrs0.ptr)?;
                }
            }
            self.launch_hc_mix_k2(&self.layers[il].hc_attn)?;
            match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.launch_gemv2(&w.attn_qkv, &self.sc.cur, &self.sc.qkv, qkv_dim, n_embd)?;
                    self.launch_gemv2(&w.attn_gate, &self.sc.cur, &self.sc.z_gate, c.ssm_inner_size, n_embd)?;
                    self.launch_gemv2(&w.ssm_alpha, &self.sc.cur, &self.sc.alpha, c.ssm_time_step_rank, n_embd)?;
                    self.launch_gemv2(&w.ssm_beta, &self.sc.cur, &self.sc.beta, c.ssm_time_step_rank, n_embd)?;
                    self.capture_ssm_recurrence_ind_slot(*ssm_slot, w, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                    self.capture_ssm_recurrence_ind_slot(*ssm_slot, w, 1, self.sc.ptrs1.ptr, self.sc.ptrs0.ptr)?;
                    self.launch_gemv2(&w.ssm_out, &self.sc.y_inner, &self.sc.layer_out, n_embd, c.ssm_inner_size)?;
                }
                GpuMixer::FullAttn { kv_slot, w } => {
                    if w.compress_ratio > 0 {
                        self.launch_gemv2(&w.indexer_k_proj, &self.sc.cur, &self.sc.idx_k, self.indexer_head_size, n_embd)?;
                    }
                    self.launch_gemv2(&w.attn_q, &self.sc.cur, &self.sc.q_and_gate, q_dim * 2, n_embd)?;
                    self.launch_gemv2(&w.attn_k, &self.sc.cur, &self.sc.k, kv_dim, n_embd)?;
                    self.launch_gemv2(&w.attn_v, &self.sc.cur, &self.sc.v, kv_dim, n_embd)?;
                    self.capture_full_attn_state_ind_slot(*kv_slot, w, 0, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                    self.capture_full_attn_state_ind_slot(*kv_slot, w, 1, 1, self.sc.ptrs1.ptr, self.sc.ptrs0.ptr)?;
                    self.launch_gemv2(&w.attn_output, &self.sc.attn_out, &self.sc.layer_out, n_embd, q_dim)?;
                }
            }
            for slot in 0..2 {
                self.launch_hc_combine(self.sc.res_hc.ptr(slot), self.sc.layer_out.ptr(slot), self.sc.inject.ptr(slot))?;
            }
            self.launch_hc_mix_k2(&self.layers[il].hc_ffn)?;
            self.run_moe_zero_sync_k2(il)?;
            for slot in 0..2 {
                self.launch_hc_combine(self.sc.res_hc.ptr(slot), self.sc.layer_out.ptr(slot), self.sc.inject.ptr(slot))?;
            }
        }

        if compute_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_mix_k2(ohc)?;
            self.launch_gemv2(ow, &self.sc.cur, &self.sc.logits, c.vocab_size, n_embd)?;
            self.launch_argmax_slot(0)?;
            self.launch_argmax_slot(1)?;
        }

        self.ctx.end_capture_and_instantiate(st)
    }

    fn populate_k1_ptrs(
        &mut self,
        pool: &mut GpuSlabPool<'ctx>,
        snap: &HybridCowBranch,
        branch: &mut HybridCowBranch,
        pos: usize,
    ) -> Result<(), String> {
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let idx_dim = self.indexer_head_size;
        let page0 = pos / KV_PAGE_TOKENS;
        let st = self.stream.stream;

        let mut kv_tail_ptrs: Vec<(u64, u64, u64, u64, u64)> = Vec::with_capacity(self.n_kv_layers);
        for k in 0..self.n_kv_layers {
            let (pk, pv, pi) = branch.ensure_page_mutable_kv(
                self.ctx,
                st,
                pool,
                k,
                page0,
                kv_dim,
                idx_dim,
            )?;
            let raw_src = pool.slab_ptr(snap.idx_raw_tail_slabs[k]);
            let raw_dst =
                pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.idx_raw_tail_slabs[k])?;
            kv_tail_ptrs.push((pk, pv, pi, raw_src, raw_dst));
            self.upload_kv_page_tables(k, 0, pool, branch)?;
        }

        let ps = self.pin.ptrs_snap.as_mut_slice();
        let p0 = self.pin.ptrs0.as_mut_slice();
        if self.ple.is_some() {
            ps[PLE_PTR_IDX] = pool.slab_ptr(snap.ple_conv_slab);
            p0[PLE_PTR_IDX] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ple_conv_slab)?;
        }
        for s in 0..self.n_ssm_layers {
            ps[SSM_CONV_PTR_BASE + s] = pool.slab_ptr(snap.ssm_conv_slabs[s]);
            p0[SSM_CONV_PTR_BASE + s] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ssm_conv_slabs[s])?;
            ps[SSM_STATE_PTR_BASE + s] = pool.slab_ptr(snap.ssm_state_slabs[s]);
            p0[SSM_STATE_PTR_BASE + s] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ssm_state_slabs[s])?;
        }
        for (k, &(pk, pv, pi, raw_src, raw_dst)) in kv_tail_ptrs.iter().enumerate() {
            // `ensure_page_mutable_kv` already CoW-copied the 16 KiB tail page from `snap` when shared.
            ps[KV_K_PTR_BASE + k] = pk;
            p0[KV_K_PTR_BASE + k] = pk;
            ps[KV_V_PTR_BASE + k] = pv;
            p0[KV_V_PTR_BASE + k] = pv;
            ps[IDX_RAW_PTR_BASE + k] = raw_src;
            p0[IDX_RAW_PTR_BASE + k] = raw_dst;
            ps[IDX_POOL_PTR_BASE + k] = pi;
            p0[IDX_POOL_PTR_BASE + k] = pi;
        }
        Ok(())
    }

    fn populate_k2_ptrs(
        &mut self,
        pool: &mut GpuSlabPool<'ctx>,
        snap: &HybridCowBranch,
        branch_mid: &mut HybridCowBranch,
        branch: &mut HybridCowBranch,
        pos0: usize,
    ) -> Result<(), String> {
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let idx_dim = self.indexer_head_size;
        let page0 = pos0 / KV_PAGE_TOKENS;
        let page1 = (pos0 + 1) / KV_PAGE_TOKENS;
        let same_page = page0 == page1;
        let st = self.stream.stream;

        let mut kv_tail_ptrs: Vec<(u64, u64, u64, u64, u64, u64, u64, u64, u64)> =
            Vec::with_capacity(self.n_kv_layers);
        for k in 0..self.n_kv_layers {
            let (p0k, p0v, p0i) = branch_mid.ensure_page_mutable_kv(
                self.ctx,
                st,
                pool,
                k,
                page0,
                kv_dim,
                idx_dim,
            )?;
            branch.copy_kv_layer_from(pool, k, branch_mid);
            let (p1k, p1v, p1i) = branch.ensure_page_mutable_kv(
                self.ctx,
                st,
                pool,
                k,
                page1,
                kv_dim,
                idx_dim,
            )?;
            let raw_src = pool.slab_ptr(snap.idx_raw_tail_slabs[k]);
            let raw_mid = pool.alloc_recycled_mutable_no_copy(
                self.ctx,
                &mut branch_mid.idx_raw_tail_slabs[k],
            )?;
            let raw_b =
                pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.idx_raw_tail_slabs[k])?;
            kv_tail_ptrs.push((p0k, p0v, p0i, p1k, p1v, p1i, raw_src, raw_mid, raw_b));
            self.upload_kv_page_tables(k, 0, pool, branch_mid)?;
            self.upload_kv_page_tables(k, 1, pool, branch)?;
        }

        let ps = self.pin.ptrs_snap.as_mut_slice();
        let p0 = self.pin.ptrs0.as_mut_slice();
        let p1 = self.pin.ptrs1.as_mut_slice();
        if self.ple.is_some() {
            ps[PLE_PTR_IDX] = pool.slab_ptr(snap.ple_conv_slab);
            p0[PLE_PTR_IDX] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch_mid.ple_conv_slab)?;
            p1[PLE_PTR_IDX] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ple_conv_slab)?;
        }
        for s in 0..self.n_ssm_layers {
            ps[SSM_CONV_PTR_BASE + s] = pool.slab_ptr(snap.ssm_conv_slabs[s]);
            p0[SSM_CONV_PTR_BASE + s] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch_mid.ssm_conv_slabs[s])?;
            p1[SSM_CONV_PTR_BASE + s] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ssm_conv_slabs[s])?;
            ps[SSM_STATE_PTR_BASE + s] = pool.slab_ptr(snap.ssm_state_slabs[s]);
            p0[SSM_STATE_PTR_BASE + s] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch_mid.ssm_state_slabs[s])?;
            p1[SSM_STATE_PTR_BASE + s] = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ssm_state_slabs[s])?;
        }
        for (k, &(p0k, p0v, p0i, p1k, p1v, p1i, raw_src, raw_mid, raw_b)) in
            kv_tail_ptrs.iter().enumerate()
        {
            if same_page {
                // `tok0` writes into `p0*`; in-graph `tok1` copies `p0* -> p1*` (16 KiB) then appends `pos1`!
                ps[KV_K_PTR_BASE + k] = p0k;
                p0[KV_K_PTR_BASE + k] = p0k;
                p1[KV_K_PTR_BASE + k] = p1k;
                ps[KV_V_PTR_BASE + k] = p0v;
                p0[KV_V_PTR_BASE + k] = p0v;
                p1[KV_V_PTR_BASE + k] = p1v;
                ps[IDX_POOL_PTR_BASE + k] = p0i;
                p0[IDX_POOL_PTR_BASE + k] = p0i;
                p1[IDX_POOL_PTR_BASE + k] = p1i;
            } else {
                // `pos0` is end of `page0` and `pos1` starts fresh `page1`: `branch`'s page table
                // already shares `p0*` at `page0` and points to `p1*` at `page1`, so keep in-graph copies no-op!
                ps[KV_K_PTR_BASE + k] = p1k;
                p0[KV_K_PTR_BASE + k] = p1k;
                p1[KV_K_PTR_BASE + k] = p1k;
                ps[KV_V_PTR_BASE + k] = p1v;
                p0[KV_V_PTR_BASE + k] = p1v;
                p1[KV_V_PTR_BASE + k] = p1v;
                ps[IDX_POOL_PTR_BASE + k] = p1i;
                p0[IDX_POOL_PTR_BASE + k] = p1i;
                p1[IDX_POOL_PTR_BASE + k] = p1i;
            }
            ps[IDX_RAW_PTR_BASE + k] = raw_src;
            p0[IDX_RAW_PTR_BASE + k] = raw_mid;
            p1[IDX_RAW_PTR_BASE + k] = raw_b;
        }
        Ok(())
    }

    /// Static `cuGraphExec` Replay (`K=1`):
    /// Replays ALL `48` (or `24`) layers + `LM head` from a single compiled `CUgraphExec`!
    /// On `d_total_misses > 0`: rolls back in `O(1)` (`0` leaks) -> exact slow-path fallback (`0.0e0` diff).
    pub fn forward_stage_k1_graph(
        &mut self,
        token_id: u32,
        incoming_res_hc: Option<&[f32]>,
        mut export_res_hc: Option<&mut [f32]>,
        compute_lm_head: bool,
        download_full_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        let pos = branch.tokens_committed;
        if pos + 1 > self.indexer_top_k {
            return self.forward_stage_k1_fast(
                token_id,
                incoming_res_hc,
                export_res_hc,
                compute_lm_head,
                download_full_logits,
                pool,
                branch,
            );
        }
        self.ctx.set_current()?;

        // Lazily capture static `CUgraphExec` ONCE per `(compute_lm_head)` mode!
        if compute_lm_head && self.graph_k1_lm.is_none() {
            let g = self.capture_k1_graph(true)?;
            self.graph_k1_lm = Some(g);
            self.graph_captures += 1;
        } else if !compute_lm_head && self.graph_k1_nolm.is_none() {
            let g = self.capture_k1_graph(false)?;
            self.graph_k1_nolm = Some(g);
            self.graph_captures += 1;
        }

        let t_tot = Instant::now();
        let st = self.stream.stream;

        let mut snap = branch.fork(pool);
        self.populate_k1_ptrs(pool, &snap, branch, pos)?;
        self.pin.step_meta.as_mut_slice()[0] = pos as i32;
        self.pin.step_meta.as_mut_slice()[1] = pos as i32;

        if self.ple.is_some() {
            self.prepare_ple_cpu_slot(token_id, None, 0, &snap);
        }
        if let Some(in_hc) = incoming_res_hc {
            self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), in_hc, st)?;
        } else {
            self.lookup_token_embd_into(token_id, 0)?;
            self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        }
        if self.ple.is_some() {
            self.ctx.copy_htod_async(self.sc.ple_emb.ptr(0), self.pin.ple_emb[0].as_slice(), st)?;
        }
        self.ctx.copy_htod_async(self.sc.step_meta.ptr, self.pin.step_meta.as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.ptrs_snap.ptr, self.pin.ptrs_snap.as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.ptrs0.ptr, self.pin.ptrs0.as_slice(), st)?;
        self.ctx.memset_u32_async(&self.sc.total_misses, 0, 1, st)?;

        let t_gl = Instant::now();
        let graph = if compute_lm_head {
            self.graph_k1_lm.as_ref().unwrap()
        } else {
            self.graph_k1_nolm.as_ref().unwrap()
        };
        self.ctx.launch_graph(graph, st)?;
        let graph_launch_us = t_gl.elapsed().as_secs_f64() * 1e6;

        if let Some(ref mut dst_hc) = export_res_hc {
            self.ctx.copy_dtoh_async(dst_hc, self.sc.res_hc.ptr(0), st)?;
        }
        if compute_lm_head {
            self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
            if download_full_logits {
                self.ctx.copy_dtoh_async(self.pin.logits.as_mut_slice(), self.sc.logits.ptr(0), st)?;
            }
        }
        self.ctx.copy_dtoh_async(self.pin.total_misses.as_mut_slice(), self.sc.total_misses.ptr, st)?;
        let cpu_launch_ms = t_tot.elapsed().as_secs_f64() * 1000.0;

        let t_sw = Instant::now();
        self.ctx.stream_sync(st)?;
        let sync_wait_ms = t_sw.elapsed().as_secs_f64() * 1000.0;

        let peak_rss = current_vm_rss_mib();
        if self.pin.total_misses.as_slice()[0] == 0 {
            snap.release(pool);
            branch.token_history.push(token_id);
            branch.tokens_committed += 1;
            self.hot_cache.hits += (self.layers.len() * self.cfg.expert_used_count) as u64;
            self.fast_path_commits += 1;
            self.graph_replays += 1;
            let next_token = if compute_lm_head {
                self.pin.arg_i[0].as_slice()[0] as u32
            } else {
                0
            };
            let logits = if compute_lm_head && download_full_logits {
                Some(self.pin.logits.as_slice().to_vec())
            } else {
                None
            };
            Ok(StepTelemetry {
                next_token,
                total_ms: t_tot.elapsed().as_secs_f64() * 1000.0,
                cpu_launch_ms,
                graph_launch_us,
                cpu_miss_ms: 0.0,
                sync_wait_ms,
                peak_rss_mib: peak_rss,
                fast_path_hit: true,
                logits,
            })
        } else {
            // Miss inside `cuGraphExec`! O(1) CoW rollback (`0` leaks) -> exact slow-path fallback!
            branch.release(pool);
            *branch = snap;
            self.fast_path_rollbacks += 1;
            self.graph_rollbacks += 1;
            let mut slow = self.forward_stage_k1_slow(
                token_id,
                incoming_res_hc,
                export_res_hc,
                compute_lm_head,
                download_full_logits,
                pool,
                branch,
            )?;
            slow.total_ms = t_tot.elapsed().as_secs_f64() * 1000.0;
            slow.cpu_launch_ms = cpu_launch_ms;
            slow.graph_launch_us = graph_launch_us;
            Ok(slow)
        }
    }

    pub fn forward_trunk_k1_graph(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        download_full_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        self.forward_stage_k1_graph(token_id, None, None, compute_lm_head, download_full_logits, pool, branch)
    }

    /// Stage-generalized `K=2` slow-path with exact post-`tok0` `branch_mid` reuse & miss promotion.
    /// Supports both 1-GPU (`layer_start = 0, compute_lm_head = true`) and 2-GPU stages!
    pub fn forward_stage_k2_slow_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        incoming_res_hc_k2: Option<&[f32]>,
        export_res_hc_k2: Option<&mut [f32]>,
        compute_lm_head: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(K2StepTelemetry, HybridCowBranch), String> {
        self.ctx.set_current()?;
        let pos0 = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

        let mut branch_mid = branch.fork(pool);
        let k2_misses_before = self.hot_cache.misses;

        if let Some(in_k2) = incoming_res_hc_k2 {
            self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), &in_k2[..hc_dim], st)?;
            self.ctx.copy_htod_async(self.sc.res_hc.ptr(1), &in_k2[hc_dim..2 * hc_dim], st)?;
        } else {
            self.lookup_token_embd_into(tok0, 0)?;
            self.lookup_token_embd_into(tok1, 1)?;
            self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
            self.ctx.copy_htod_async(self.sc.embd.ptr(1), self.pin.embd[1].as_slice(), st)?;
            for slot in 0..2 {
                let mut pe = self.sc.embd.ptr(slot);
                let mut pr = self.sc.res_hc.ptr(slot);
                let mut ne = n_embd as i32;
                let mut hm = self.hc_mult as i32;
                let mut a: [*mut c_void; 4] = [
                    &mut pe as *mut _ as *mut c_void,
                    &mut pr as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut hm as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
        }

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut peak_rss = current_vm_rss_mib();
        let prof = std::env::var_os("CRUCIBLE_PROFILE").is_some();
        let (mut t_ssm, mut t_attn, mut t_moe) = (0.0f64, 0.0f64, 0.0f64);

        for il in 0..n_layers {
            if ple_layer_idx == Some(self.layer_start + il) {
                self.run_ple_gpu_slot(tok0, None, 0, pool, branch)?;
                pool.replace_retained(&mut branch_mid.ple_conv_slab, branch.ple_conv_slab);
                self.run_ple_gpu_slot(tok1, Some(tok0), 1, pool, branch)?;
            }

            let t0_m = Instant::now();
            self.launch_hc_mix_k2(&self.layers[il].hc_attn)?;
            let full_attn = match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k2_with_mid(*ssm_slot, w, pool, branch, &mut branch_mid)?;
                    None
                }
                GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
            };
            if let Some((kv_slot, wr)) = full_attn {
                self.run_full_attn_k2_with_mid(kv_slot, wr, pos0, pool, branch, &mut branch_mid)?;
                if prof { t_attn += t0_m.elapsed().as_secs_f64() * 1000.0; }
            } else if prof {
                t_ssm += t0_m.elapsed().as_secs_f64() * 1000.0;
            }
            for slot in 0..2 {
                self.launch_hc_combine(self.sc.res_hc.ptr(slot), self.sc.layer_out.ptr(slot), self.sc.inject.ptr(slot))?;
            }
            let t0_e = Instant::now();
            self.launch_hc_mix_k2(&self.layers[il].hc_ffn)?;
            self.run_hybrid_moe_k2(il)?;
            for slot in 0..2 {
                self.launch_hc_combine(self.sc.res_hc.ptr(slot), self.sc.layer_out.ptr(slot), self.sc.inject.ptr(slot))?;
            }
            if prof { t_moe += t0_e.elapsed().as_secs_f64() * 1000.0; }
            if il % 8 == 7 {
                peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
            }
        }
        if prof {
            eprintln!("  [prof:stage{}] ssm={:.1}ms attn={:.1}ms moe={:.1}ms", self.layer_start, t_ssm, t_attn, t_moe);
        }

        branch_mid.token_history.push(tok0);
        branch_mid.tokens_committed += 1;
        branch.token_history.push(tok0);
        branch.token_history.push(tok1);
        branch.tokens_committed += 2;

        if let Some(dst_k2) = export_res_hc_k2 {
            self.ctx.copy_dtoh_async(&mut dst_k2[..hc_dim], self.sc.res_hc.ptr(0), st)?;
            self.ctx.copy_dtoh_async(&mut dst_k2[hc_dim..2 * hc_dim], self.sc.res_hc.ptr(1), st)?;
        }

        let (target_1, bonus_2) = if compute_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_mix_k2(ohc)?;
            self.launch_gemv2(ow, &self.sc.cur, &self.sc.logits, self.cfg.vocab_size, n_embd)?;
            self.launch_argmax_slot(0)?;
            self.launch_argmax_slot(1)?;
            self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
            self.ctx.copy_dtoh_async(self.pin.arg_i[1].as_mut_slice(), self.sc.arg_out_i.ptr(1), st)?;
            self.ctx.stream_sync(st)?;
            (
                self.pin.arg_i[0].as_slice()[0] as u32,
                self.pin.arg_i[1].as_slice()[0] as u32,
            )
        } else {
            self.ctx.stream_sync(st)?;
            (0, 0)
        };

        self.last_k2_misses = self.hot_cache.misses.saturating_sub(k2_misses_before);
        peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
        Ok((
            K2StepTelemetry {
                target_1,
                bonus_2,
                cpu_launch_ms: 0.0,
                graph_launch_us: 0.0,
                peak_rss_mib: peak_rss,
                fast_path_hit: false,
            },
            branch_mid,
        ))
    }

    /// Static `cuGraphExec` Replay (`K=2` with exact post-`tok0` `branch_mid` reuse):
    /// Works seamlessly on BOTH 1-GPU (`48` layers + LM) AND 2-GPU stages (`0..24` -> `80 KiB` -> `24..48 + LM`)!
    pub fn forward_stage_k2_graph_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        incoming_res_hc_k2: Option<&[f32]>,
        mut export_res_hc_k2: Option<&mut [f32]>,
        compute_lm_head: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(K2StepTelemetry, HybridCowBranch), String> {
        let pos0 = branch.tokens_committed;
        if pos0 + 2 > self.indexer_top_k {
            return self.forward_stage_k2_slow_with_mid(
                tok0,
                tok1,
                incoming_res_hc_k2,
                export_res_hc_k2,
                compute_lm_head,
                pool,
                branch,
            );
        }
        self.ctx.set_current()?;

        if compute_lm_head && self.graph_k2_lm.is_none() {
            let g = self.capture_k2_graph(true)?;
            self.graph_k2_lm = Some(g);
            self.graph_captures += 1;
        } else if !compute_lm_head && self.graph_k2_nolm.is_none() {
            let g = self.capture_k2_graph(false)?;
            self.graph_k2_nolm = Some(g);
            self.graph_captures += 1;
        }

        let t_tot = Instant::now();
        let hc_dim = self.hc_mult * self.cfg.n_embd;
        let st = self.stream.stream;

        let mut snap = branch.fork(pool);
        let mut branch_mid = branch.fork(pool);
        self.populate_k2_ptrs(pool, &snap, &mut branch_mid, branch, pos0)?;
        self.pin.step_meta.as_mut_slice()[0] = pos0 as i32;
        self.pin.step_meta.as_mut_slice()[1] = (pos0 + 1) as i32;

        if self.ple.is_some() {
            self.prepare_ple_cpu_slot(tok0, None, 0, &snap);
            self.prepare_ple_cpu_slot(tok1, Some(tok0), 1, &snap);
        }
        if let Some(in_k2) = incoming_res_hc_k2 {
            self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), &in_k2[..hc_dim], st)?;
            self.ctx.copy_htod_async(self.sc.res_hc.ptr(1), &in_k2[hc_dim..2 * hc_dim], st)?;
        } else {
            self.lookup_token_embd_into(tok0, 0)?;
            self.lookup_token_embd_into(tok1, 1)?;
            self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
            self.ctx.copy_htod_async(self.sc.embd.ptr(1), self.pin.embd[1].as_slice(), st)?;
        }
        if self.ple.is_some() {
            self.ctx.copy_htod_async(self.sc.ple_emb.ptr(0), self.pin.ple_emb[0].as_slice(), st)?;
            self.ctx.copy_htod_async(self.sc.ple_emb.ptr(1), self.pin.ple_emb[1].as_slice(), st)?;
        }
        self.ctx.copy_htod_async(self.sc.step_meta.ptr, self.pin.step_meta.as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.ptrs_snap.ptr, self.pin.ptrs_snap.as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.ptrs0.ptr, self.pin.ptrs0.as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.ptrs1.ptr, self.pin.ptrs1.as_slice(), st)?;
        self.ctx.memset_u32_async(&self.sc.total_misses, 0, 1, st)?;

        let t_gl = Instant::now();
        let graph = if compute_lm_head {
            self.graph_k2_lm.as_ref().unwrap()
        } else {
            self.graph_k2_nolm.as_ref().unwrap()
        };
        self.ctx.launch_graph(graph, st)?;
        let graph_launch_us = t_gl.elapsed().as_secs_f64() * 1e6;

        if let Some(ref mut dst_k2) = export_res_hc_k2 {
            self.ctx.copy_dtoh_async(&mut dst_k2[..hc_dim], self.sc.res_hc.ptr(0), st)?;
            self.ctx.copy_dtoh_async(&mut dst_k2[hc_dim..2 * hc_dim], self.sc.res_hc.ptr(1), st)?;
        }
        if compute_lm_head {
            self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
            self.ctx.copy_dtoh_async(self.pin.arg_i[1].as_mut_slice(), self.sc.arg_out_i.ptr(1), st)?;
        }
        self.ctx.copy_dtoh_async(self.pin.total_misses.as_mut_slice(), self.sc.total_misses.ptr, st)?;
        let cpu_launch_ms = t_tot.elapsed().as_secs_f64() * 1000.0;

        self.ctx.stream_sync(st)?;

        let peak_rss = current_vm_rss_mib();
        if self.pin.total_misses.as_slice()[0] == 0 {
            snap.release(pool);
            branch_mid.token_history.push(tok0);
            branch_mid.tokens_committed += 1;
            branch.token_history.push(tok0);
            branch.token_history.push(tok1);
            branch.tokens_committed += 2;
            self.hot_cache.hits += (2 * self.layers.len() * self.cfg.expert_used_count) as u64;
            self.fast_path_commits += 1;
            self.graph_replays += 1;
            let (target_1, bonus_2) = if compute_lm_head {
                (
                    self.pin.arg_i[0].as_slice()[0] as u32,
                    self.pin.arg_i[1].as_slice()[0] as u32,
                )
            } else {
                (0, 0)
            };
            Ok((
                K2StepTelemetry {
                    target_1,
                    bonus_2,
                    cpu_launch_ms,
                    graph_launch_us,
                    peak_rss_mib: peak_rss,
                    fast_path_hit: true,
                },
                branch_mid,
            ))
        } else {
            branch_mid.release(pool);
            branch.release(pool);
            *branch = snap;
            self.fast_path_rollbacks += 1;
            self.graph_rollbacks += 1;
            self.forward_stage_k2_slow_with_mid(
                tok0,
                tok1,
                incoming_res_hc_k2,
                export_res_hc_k2,
                compute_lm_head,
                pool,
                branch,
            )
        }
    }

    pub fn forward_trunk_k2_graph_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(K2StepTelemetry, HybridCowBranch), String> {
        self.forward_stage_k2_graph_with_mid(tok0, tok1, None, None, true, pool, branch)
    }

    // =========================================================================
    // V17 Deliverable 2B: `125B` `blk.47` State Capture & Live LoRA Inference
    // =========================================================================

    fn launch_lora_add(
        &self,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        out_dim: usize,
        in_dim: usize,
        rank: usize,
        scale: f32,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        {
            let mut px = x_ptr;
            let mut pa = a_ptr;
            let mut pm = self.sc.lora_mid.ptr;
            let mut id = in_dim as i32;
            let mut a: [*mut c_void; 4] = [
                &mut px as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.lora_fwd_a, [rank as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut pm = self.sc.lora_mid.ptr;
            let mut pb = b_ptr;
            let mut py = y_ptr;
            let mut od = out_dim as i32;
            let mut r = rank as i32;
            let mut sc = scale;
            let mut a: [*mut c_void; 6] = [
                &mut pm as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.lora_fwd_b_add, [out_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)
        }
    }

    /// Run full `48`-layer `125B` token and capture exact frozen `blk.47` inputs (`res_in`,
    /// `inject_attn`, `attn_out`, `moe_routed`) for Part 2B pure-SASS Rank-16 `LoRA` training!
    pub fn forward_trunk_k1_capture_blk47(
        &mut self,
        token_id: u32,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(StepTelemetry, Blk47CapturedStep), String> {
        self.ctx.set_current()?;
        let t_tot = Instant::now();
        let pos = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let st = self.stream.stream;

        let mut cpu_miss_ms = 0.0f64;
        let mut sync_wait_ms = 0.0f64;

        self.lookup_token_embd_into(token_id, 0)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        {
            let mut pe = self.sc.embd.ptr(0);
            let mut pr = self.sc.res_hc.ptr(0);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut peak_rss = current_vm_rss_mib();

        let mut res_in = vec![0.0f32; hc_dim];
        let mut inject_attn = vec![0.0f32; self.hc_mult];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut moe_routed = vec![0.0f32; n_embd];

        for il in 0..n_layers {
            let is_last_blk = self.layer_start + il == 47;
            if ple_layer_idx == Some(self.layer_start + il) {
                self.run_ple_gpu_slot(token_id, None, 0, pool, branch)?;
            }
            if is_last_blk {
                self.ctx.stream_sync(st)?;
                self.ctx.copy_dtoh_sync(&mut res_in, self.sc.res_hc.ptr(0))?;
            }
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_attn, 0)?;
            if is_last_blk {
                self.ctx.stream_sync(st)?;
                self.ctx.copy_dtoh_sync(&mut inject_attn, self.sc.inject.ptr(0))?;
            }
            let full_attn = match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k1(*ssm_slot, w, pool, branch)?;
                    None
                }
                GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
            };
            if let Some((kv_slot, wr)) = full_attn {
                self.run_full_attn_k1(kv_slot, wr, pos, pos, pool, branch)?;
            }
            if is_last_blk {
                self.ctx.stream_sync(st)?;
                self.ctx.copy_dtoh_sync(&mut attn_out, self.sc.attn_out.ptr(0))?;
            }
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_ffn, 0)?;
            self.run_hybrid_moe_k1(il, false, &mut cpu_miss_ms, &mut sync_wait_ms)?;
            if is_last_blk {
                self.ctx.stream_sync(st)?;
                self.ctx.copy_dtoh_sync(&mut moe_routed, self.sc.moe_gpu_acc.ptr(0))?;
            }
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            if il % 8 == 7 {
                peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
            }
        }

        branch.token_history.push(token_id);
        branch.tokens_committed += 1;

        let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
        let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
        self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), ohc, 0)?;
        self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), self.cfg.vocab_size, n_embd)?;
        self.launch_argmax_slot(0)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
        self.ctx.stream_sync(st)?;
        let next_token = self.pin.arg_i[0].as_slice()[0] as u32;

        Ok((
            StepTelemetry {
                next_token,
                total_ms: t_tot.elapsed().as_secs_f64() * 1000.0,
                cpu_launch_ms: 0.0,
                graph_launch_us: 0.0,
                cpu_miss_ms,
                sync_wait_ms,
                peak_rss_mib: peak_rss,
                fast_path_hit: false,
                logits: None,
            },
            Blk47CapturedStep {
                res_in,
                inject_attn,
                attn_out,
                moe_routed,
            },
        ))
    }

    /// Run full `48`-layer `125B` token with live Rank-16 `LoRA` injected into `blk.47.attn_output`
    /// and `blk.47.ffn_down_shexp` (for live `125B` PDA JSON-Schema + `fieldsmith-mcp` gates!).
    pub fn forward_trunk_k1_with_blk47_lora(
        &mut self,
        token_id: u32,
        lora: &Blk47LoraWeights<'ctx>,
        compute_lm_head: bool,
        download_full_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        self.ctx.set_current()?;
        let t_tot = Instant::now();
        let pos = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let n_sh = self.cfg.n_ff_shexp;
        let st = self.stream.stream;

        let mut cpu_miss_ms = 0.0f64;
        let mut sync_wait_ms = 0.0f64;

        self.lookup_token_embd_into(token_id, 0)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        {
            let mut pe = self.sc.embd.ptr(0);
            let mut pr = self.sc.res_hc.ptr(0);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            let is_last_blk = self.layer_start + il == 47;
            if ple_layer_idx == Some(self.layer_start + il) {
                self.run_ple_gpu_slot(token_id, None, 0, pool, branch)?;
            }
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_attn, 0)?;
            let full_attn = match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k1(*ssm_slot, w, pool, branch)?;
                    None
                }
                GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
            };
            if let Some((kv_slot, wr)) = full_attn {
                self.run_full_attn_k1(kv_slot, wr, pos, pos, pool, branch)?;
            }
            if is_last_blk {
                self.launch_lora_add(
                    lora.attn_a.ptr,
                    lora.attn_b.ptr,
                    self.sc.attn_out.ptr(0),
                    self.sc.layer_out.ptr(0),
                    n_embd,
                    q_dim,
                    lora.rank,
                    lora.scale,
                )?;
            }
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_ffn, 0)?;

            if !is_last_blk {
                self.run_hybrid_moe_k1(il, false, &mut cpu_miss_ms, &mut sync_wait_ms)?;
            } else {
                // At `blk.47`: inject `LoRA_shexp_down` into `shexp_d` BEFORE `moe_merge`!
                self.run_hybrid_moe_k1(il, false, &mut cpu_miss_ms, &mut sync_wait_ms)?;
                // `sc.shexp_g` still holds exact `swiglu(gate, up)` and `sc.shexp_d` holds `W_down @ shexp_g`!
                self.launch_lora_add(
                    lora.shexp_a.ptr,
                    lora.shexp_b.ptr,
                    self.sc.shexp_g.ptr(0),
                    self.sc.shexp_d.ptr(0),
                    n_embd,
                    n_sh,
                    lora.rank,
                    lora.scale,
                )?;
                let shexp_gi_ptr = self.layers[il].moe.shexp_gate_inp.ptr;
                let mut pgi = shexp_gi_ptr;
                let mut pcur = self.sc.cur.ptr(0);
                let mut psh = self.sc.shexp_d.ptr(0);
                let mut pga = self.sc.moe_gpu_acc.ptr(0);
                let mut pcm = self.sc.moe_cpu.ptr(0);
                let mut pout = self.sc.layer_out.ptr(0);
                let mut ne = n_embd as i32;
                let mut hg: i32 = 1;
                let mut hc: i32 = 0;
                let mut a: [*mut c_void; 9] = [
                    &mut pgi as *mut _ as *mut c_void,
                    &mut pcur as *mut _ as *mut c_void,
                    &mut psh as *mut _ as *mut c_void,
                    &mut pga as *mut _ as *mut c_void,
                    &mut pcm as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut hg as *mut _ as *mut c_void,
                    &mut hc as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_merge, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
            }

            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            if il % 8 == 7 {
                peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
            }
        }

        branch.token_history.push(token_id);
        branch.tokens_committed += 1;

        let mut next_token = 0u32;
        let mut logits = None;
        if compute_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), ohc, 0)?;
            self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), self.cfg.vocab_size, n_embd)?;
            self.launch_argmax_slot(0)?;
            self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
            if download_full_logits {
                self.ctx.copy_dtoh_async(self.pin.logits.as_mut_slice(), self.sc.logits.ptr(0), st)?;
            }
            self.ctx.stream_sync(st)?;
            next_token = self.pin.arg_i[0].as_slice()[0] as u32;
            if download_full_logits {
                logits = Some(self.pin.logits.as_slice().to_vec());
            }
        } else {
            self.ctx.stream_sync(st)?;
        }

        Ok(StepTelemetry {
            next_token,
            total_ms: t_tot.elapsed().as_secs_f64() * 1000.0,
            cpu_launch_ms: 0.0,
            graph_launch_us: 0.0,
            cpu_miss_ms,
            sync_wait_ms,
            peak_rss_mib: peak_rss,
            fast_path_hit: false,
            logits,
        })
    }

    // =========================================================================
    // V21: Batched Prompt-Chunk Prefill (`B <= 64`) & Deferred USB4 Promotions
    // =========================================================================

    /// Flush up to `max_promotions` hot experts queued on a USB4/TB5 GPU between turns,
    /// keeping active decode completely free of `5.5 ms/expert` USB4 stalls.
    pub fn flush_pending_usb4_promotions(&mut self, max_promotions: usize) -> Result<usize, String> {
        if self.pending_usb4_promotions.is_empty() || max_promotions == 0 {
            return Ok(0);
        }
        self.ctx.set_current()?;
        let st = self.stream.stream;
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_exp;
        let raw = self.gguf.raw_bytes();
        let mut promoted = 0usize;
        let pending = std::mem::take(&mut self.pending_usb4_promotions);
        let mut remaining = Vec::new();
        for (layer_u16, eid_u16) in pending {
            if promoted >= max_promotions {
                remaining.push((layer_u16, eid_u16));
                continue;
            }
            if self.hot_cache.is_resident(layer_u16, eid_u16).is_some() {
                continue;
            }
            let layer_idx = layer_u16 as usize;
            let moe = if layer_idx < self.layers.len() {
                &self.layers[layer_idx].moe
            } else if let Some(ref mtp) = self.mtp {
                &mtp.block.moe
            } else {
                continue;
            };
            let g_eb = n_ff * moe.gate_exps.row_bytes;
            let u_eb = n_ff * moe.up_exps.row_bytes;
            let d_eb = n_embd * moe.down_exps.row_bytes;
            let e = eid_u16 as usize;
            let g_off = moe.gate_exps.off + e * g_eb;
            let u_off = moe.up_exps.off + e * u_eb;
            let d_off = moe.down_exps.off + e * d_eb;
            self.hot_cache.promote(
                self.ctx,
                st,
                layer_u16,
                eid_u16,
                &raw[g_off..g_off + g_eb],
                &raw[u_off..u_off + u_eb],
                &raw[d_off..d_off + d_eb],
            )?;
            self.touched_moe_ranges.push((g_off, g_eb));
            self.touched_moe_ranges.push((u_off, u_eb));
            self.touched_moe_ranges.push((d_off, d_eb));
            promoted += 1;
        }
        self.pending_usb4_promotions = remaining;
        if promoted > 0 {
            self.ctx.stream_sync(st)?;
            self.maybe_evict_cold_moe_pages();
        }
        Ok(promoted)
    }

    fn launch_indirect_cached_moe_batch(
        &self,
        gu_type: GgmlType,
        dn_type: GgmlType,
        up_off: u64,
        down_off: u64,
        batch: usize,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_exp;
        let top_k = self.cfg.expert_used_count;

        let gu_fn = match gu_type {
            GgmlType::Q4K => self.k.moe_ind_gu_b_q4k,
            GgmlType::Q5K => self.k.moe_ind_gu_b_q5k,
            other => return Err(format!("unsupported batched indirect MoE gate/up type {other:?}")),
        };
        let dn_fn = match dn_type {
            GgmlType::Q5_1 => self.k.moe_ind_dn_b_q51,
            GgmlType::Q8_0 => self.k.moe_ind_dn_b_q80,
            other => return Err(format!("unsupported batched indirect MoE down type {other:?}")),
        };
        {
            let mut pa = self.hot_cache.arena_ptr();
            let mut ss = EXPERT_SLOT_STRIDE as u64;
            let mut uo = up_off;
            let mut psl = self.sc.batch.hit_slots.ptr;
            let mut px = self.sc.batch.cur.ptr;
            let mut pi = self.sc.batch.ind_inter.ptr;
            let mut nf = n_ff as i32;
            let mut nc = n_embd as i32;
            let mut tk = top_k as i32;
            let mut a: [*mut c_void; 9] = [
                &mut pa as *mut _ as *mut c_void,
                &mut ss as *mut _ as *mut c_void,
                &mut uo as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut nf as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                gu_fn,
                [n_ff.div_ceil(4) as u32, top_k as u32, batch as u32],
                [128, 1, 1],
                0,
                &mut a,
            )?;
        }
        {
            let mut pa = self.hot_cache.arena_ptr();
            let mut ss = EXPERT_SLOT_STRIDE as u64;
            let mut dno = down_off;
            let mut psl = self.sc.batch.hit_slots.ptr;
            let mut ptw = self.sc.batch.top_wts.ptr;
            let mut pi = self.sc.batch.ind_inter.ptr;
            let mut po = self.sc.batch.moe_gpu_acc.ptr;
            let mut tk = top_k as i32;
            let mut nr = n_embd as i32;
            let mut nc = n_ff as i32;
            let mut a: [*mut c_void; 10] = [
                &mut pa as *mut _ as *mut c_void,
                &mut ss as *mut _ as *mut c_void,
                &mut dno as *mut _ as *mut c_void,
                &mut psl as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                dn_fn,
                [n_embd.div_ceil(4) as u32, batch as u32, 1],
                [128, 1, 1],
                0,
                &mut a,
            )
        }
    }

    fn run_hybrid_moe_batch(
        &mut self,
        layer_idx: usize,
        batch: usize,
        cpu_miss_ms: &mut f64,
        sync_wait_ms: &mut f64,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;

        let (g_view, u_view, d_view, shexp_gi_ptr, up_off, down_off) = {
            let moe = &self.layers[layer_idx].moe;
            // 1. Batched Router GEMM + Top-10 + GPU-resident slot lookup across all `batch` tokens
            self.launch_gemm_batch(
                &moe.gate_inp,
                self.sc.batch.cur.ptr,
                self.sc.batch.router_logits.ptr,
                n_exp,
                n_embd,
                batch,
            )?;
            {
                let mut prl = self.sc.batch.router_logits.ptr;
                let mut pti = self.sc.batch.top_ids.ptr;
                let mut ptw = self.sc.batch.top_wts.ptr;
                let mut ne = n_exp as i32;
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 5] = [
                    &mut prl as *mut _ as *mut c_void,
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_router_b, [batch as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            {
                let mut pti = self.sc.batch.top_ids.ptr;
                let mut ptbl = self.hot_cache.layer_table_ptr(layer_idx);
                let mut psl = self.sc.batch.hit_slots.ptr;
                let mut pmc = self.sc.batch.miss_cnts.ptr;
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 5] = [
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptbl as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut pmc as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_lookup_b, [batch as u32, 1, 1], [32, 1, 1], 0, &mut a)?;
            }
            self.ctx.copy_dtoh_async(
                &mut self.pin.b_miss_cnts.as_mut_slice()[..batch],
                self.sc.batch.miss_cnts.ptr,
                st,
            )?;
            self.ctx.record_event(&self.ev_lookup, st)?;

            // 2. Launch batched shared expert + batched GPU indirect cached MoE asynchronously!
            self.launch_gemm_batch(&moe.shexp_gate, self.sc.batch.cur.ptr, self.sc.batch.shexp_g.ptr, n_sh, n_embd, batch)?;
            self.launch_gemm_batch(&moe.shexp_up, self.sc.batch.cur.ptr, self.sc.batch.shexp_u.ptr, n_sh, n_embd, batch)?;
            {
                let mut pg = self.sc.batch.shexp_g.ptr;
                let mut pu = self.sc.batch.shexp_u.ptr;
                let mut n = n_sh as i32;
                let mut a: [*mut c_void; 3] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(
                    st,
                    self.k.swiglu_b,
                    [n_sh.div_ceil(256) as u32, batch as u32, 1],
                    [256, 1, 1],
                    0,
                    &mut a,
                )?;
            }
            self.launch_gemm_batch(&moe.shexp_down, self.sc.batch.shexp_g.ptr, self.sc.batch.shexp_d.ptr, n_embd, n_sh, batch)?;
            (
                moe.gate_exps,
                moe.up_exps,
                moe.down_exps,
                moe.shexp_gate_inp.ptr,
                moe.up_off_in_slot,
                moe.down_off_in_slot,
            )
        };

        self.launch_indirect_cached_moe_batch(
            g_view.ggml_type,
            d_view.ggml_type,
            up_off,
            down_off,
            batch,
        )?;

        let t_sw = Instant::now();
        self.ctx.sync_event(&self.ev_lookup)?;
        *sync_wait_ms += t_sw.elapsed().as_secs_f64() * 1000.0;

        let total_misses: usize = self.pin.b_miss_cnts.as_slice()[..batch]
            .iter()
            .map(|&m| m as usize)
            .sum();
        let total_slots = batch * top_k;
        self.hot_cache.hits += (total_slots - total_misses) as u64;
        self.hot_cache.misses += total_misses as u64;

        let mut has_cpu_flag: i32 = 0;
        if total_misses > 0 {
            self.ctx.copy_dtoh_async(
                &mut self.pin.b_top_ids.as_mut_slice()[..total_slots],
                self.sc.batch.top_ids.ptr,
                st,
            )?;
            self.ctx.copy_dtoh_async(
                &mut self.pin.b_top_wts.as_mut_slice()[..total_slots],
                self.sc.batch.top_wts.ptr,
                st,
            )?;
            self.ctx.copy_dtoh_async(
                &mut self.pin.b_hit_slots.as_mut_slice()[..total_slots],
                self.sc.batch.hit_slots.ptr,
                st,
            )?;
            self.ctx.copy_dtoh_async(
                &mut self.pin.b_cur_ffn.as_mut_slice()[..batch * n_embd],
                self.sc.batch.cur.ptr,
                st,
            )?;
            self.ctx.stream_sync(st)?;

            let t_p0 = Instant::now();
            // Group all cache-missed `(tok_i, weight)` pairs by `expert_id` so each quantized
            // expert matrix is read ONCE from DDR5 across all tokens in this chunk!
            let mut per_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
            let ids = &self.pin.b_top_ids.as_slice()[..total_slots];
            let wts = &self.pin.b_top_wts.as_slice()[..total_slots];
            let slots = &self.pin.b_hit_slots.as_slice()[..total_slots];
            for t in 0..batch {
                let base = t * top_k;
                for k in 0..top_k {
                    if slots[base + k] < 0 {
                        let e = ids[base + k] as usize;
                        per_expert[e].push((t, wts[base + k]));
                    }
                }
            }
            let mut groups: Vec<ExpertTokenGroup> = per_expert
                .into_iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .map(|(expert_id, tokens)| ExpertTokenGroup { expert_id, tokens })
                .collect();
            // Deterministic LPT order (heaviest token groups first, tie-break by expert_id)
            groups.sort_unstable_by(|a, b| {
                b.tokens.len().cmp(&a.tokens.len()).then_with(|| a.expert_id.cmp(&b.expert_id))
            });

            if !groups.is_empty() {
                let raw = self.gguf.raw_bytes();
                self.moe_pool.eval_grouped_batch(
                    &self.pin.b_cur_ffn.as_slice()[..batch * n_embd],
                    batch,
                    &groups,
                    &raw[g_view.off..g_view.off + g_view.len],
                    &raw[u_view.off..u_view.off + u_view.len],
                    &raw[d_view.off..d_view.off + d_view.len],
                    g_view.ggml_type,
                    u_view.ggml_type,
                    d_view.ggml_type,
                    g_view.row_bytes,
                    u_view.row_bytes,
                    d_view.row_bytes,
                    n_embd,
                    n_ff,
                    &mut self.pin.b_moe_out.as_mut_slice()[..batch * n_embd],
                );
                self.ctx.copy_htod_async(
                    self.sc.batch.moe_cpu.ptr,
                    &self.pin.b_moe_out.as_slice()[..batch * n_embd],
                    st,
                )?;
                has_cpu_flag = 1;

                // Opportunistic promotion policy:
                // - On Gen5x16 GPU 0 (`usb4_promote_threshold == 0`): promote only the hottest
                //   multi-token experts (`len >= 3`, or `>= 2` while cold) so subsequent chunks hit GDDR7.
                // - On USB4 GPU 1 (`usb4_promote_threshold > 0`): NEVER stall prefill; just accumulate
                //   hit counts and queue hot experts for bounded between-turn flushing.
                if self.promote_on_miss && self.usb4_promote_threshold == 0 {
                    // Promote only genuinely hot experts while free cache headroom remains (avoid thrashing 5,632 slots on B=256!)
                    let cap_limit = (self.hot_cache.capacity * 9) / 10;
                    if self.hot_cache.occupied() < cap_limit {
                        let min_hits = (batch / 32).max(3);
                        let g_eb = n_ff * g_view.row_bytes;
                        let u_eb = n_ff * u_view.row_bytes;
                        let d_eb = n_embd * d_view.row_bytes;
                        for grp in &groups {
                            if self.hot_cache.occupied() >= cap_limit {
                                break;
                            }
                            if grp.tokens.len() >= min_hits
                                && self.hot_cache.is_resident(layer_idx as u16, grp.expert_id as u16).is_none()
                            {
                                let e = grp.expert_id;
                                let g_off = g_view.off + e * g_eb;
                                let u_off = u_view.off + e * u_eb;
                                let d_off = d_view.off + e * d_eb;
                                self.hot_cache.promote(
                                    self.ctx,
                                    st,
                                    layer_idx as u16,
                                    e as u16,
                                    &raw[g_off..g_off + g_eb],
                                    &raw[u_off..u_off + u_eb],
                                    &raw[d_off..d_off + d_eb],
                                )?;
                                self.touched_moe_ranges.push((g_off, g_eb));
                                self.touched_moe_ranges.push((u_off, u_eb));
                                self.touched_moe_ranges.push((d_off, d_eb));
                            }
                        }
                    }
                } else if self.promote_on_miss && self.usb4_promote_threshold > 0 {
                    for grp in &groups {
                        let idx = layer_idx * n_exp + grp.expert_id;
                        if idx < self.usb4_miss_counts.len() {
                            let prev = self.usb4_miss_counts[idx];
                            let next = prev.saturating_add(grp.tokens.len() as u16);
                            self.usb4_miss_counts[idx] = next;
                            if prev < self.usb4_promote_threshold && next >= self.usb4_promote_threshold {
                                self.pending_usb4_promotions
                                    .push((layer_idx as u16, grp.expert_id as u16));
                            }
                        }
                    }
                }
            }
            *cpu_miss_ms += t_p0.elapsed().as_secs_f64() * 1000.0;
        }

        // 3. Batched shared-expert sigmoid gate + GPU/CPU MoE merge
        let mut pgi = shexp_gi_ptr;
        let mut pcur = self.sc.batch.cur.ptr;
        let mut psh = self.sc.batch.shexp_d.ptr;
        let mut pga = self.sc.batch.moe_gpu_acc.ptr;
        let mut pcm = self.sc.batch.moe_cpu.ptr;
        let mut pout = self.sc.batch.layer_out.ptr;
        let mut ne = n_embd as i32;
        let mut hg: i32 = 1;
        let mut hc: i32 = has_cpu_flag;
        let mut a: [*mut c_void; 9] = [
            &mut pgi as *mut _ as *mut c_void,
            &mut pcur as *mut _ as *mut c_void,
            &mut psh as *mut _ as *mut c_void,
            &mut pga as *mut _ as *mut c_void,
            &mut pcm as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut hg as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(st, self.k.moe_merge_b, [batch as u32, 1, 1], [256, 1, 1], 0, &mut a)
    }

    /// Batched prompt-chunk prefill (`1 <= tokens.len() <= MAX_PREFILL_BATCH = 64`):
    /// - All dense projections use weight-reuse `sm_120` GEMMs (`gemm_batch_*_sm120`)
    /// - `36×SSM` & `12×QSA` causal state updates execute sequentially in exact token order
    /// - GPU cached MoE runs via 3D indirect kernels; CPU misses run group-by-expert on AVX-512
    /// - Copies the last token's `res_hc` into `sc.res_hc[0]` so `run_mtp_draft` works seamlessly!
    pub fn forward_stage_prefill_batch(
        &mut self,
        tokens: &[u32],
        incoming_res_hc: Option<&[f32]>,
        export_res_hc: Option<&mut [f32]>,
        compute_last_lm_head: bool,
        download_last_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        let batch = tokens.len();
        if batch == 0 || batch > MAX_PREFILL_BATCH {
            return Err(format!("prefill batch size {batch} out of range 1..={MAX_PREFILL_BATCH}"));
        }
        if batch == 1 {
            return self.forward_stage_k1_slow(
                tokens[0],
                incoming_res_hc,
                export_res_hc,
                compute_last_lm_head,
                download_last_logits,
                pool,
                branch,
            );
        }

        self.ctx.set_current()?;
        let t_tot = Instant::now();
        let pos_start = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let qkv_dim = 2 * self.cfg.ssm_group_count * self.cfg.ssm_state_size + self.cfg.ssm_inner_size;
        let ssm_inner = self.cfg.ssm_inner_size;
        let ssm_tsr = self.cfg.ssm_time_step_rank;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let idx_dim = self.indexer_head_size;
        let st = self.stream.stream;

        if let Some(in_hc) = incoming_res_hc {
            if in_hc.len() < batch * hc_dim {
                return Err("incoming_res_hc shorter than batch * hc_dim".into());
            }
            self.ctx.copy_htod_async(self.sc.batch.res_hc.ptr, &in_hc[..batch * hc_dim], st)?;
        } else {
            let row_bytes = (n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
            let raw = self.gguf.raw_bytes();
            let emb_slice = self.pin.b_embd.as_mut_slice();
            for (t, &tid) in tokens.iter().enumerate() {
                let row = &raw[self.token_embd_off + (tid as usize) * row_bytes
                    ..self.token_embd_off + (tid as usize + 1) * row_bytes];
                let dst = &mut emb_slice[t * n_embd..(t + 1) * n_embd];
                for b in 0..(n_embd / Q8_0_BLOCK_ELEMS) {
                    let blk = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..32 {
                        dst[b * 32 + j] = (blk[2 + j] as i8) as f32 * d;
                    }
                }
            }
            self.ctx.copy_htod_async(self.sc.batch.embd.ptr, &self.pin.b_embd.as_slice()[..batch * n_embd], st)?;
            let mut pe = self.sc.batch.embd.ptr;
            let mut pr = self.sc.batch.res_hc.ptr;
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                self.k.hc_bcast_b,
                [hc_dim.div_ceil(256) as u32, batch as u32, 1],
                [256, 1, 1],
                0,
                &mut a,
            )?;
        }

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut cpu_miss_ms = 0.0;
        let mut sync_wait_ms = 0.0;
        let mut peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            if ple_layer_idx == Some(self.layer_start + il) {
                self.run_ple_gpu_batch(tokens, pool, branch)?;
            }

            self.launch_hc_mix_batch(&self.layers[il].hc_attn, batch)?;

            let full_attn = match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.launch_gemm_batch(&w.attn_qkv, self.sc.batch.cur.ptr, self.sc.batch.qkv.ptr, qkv_dim, n_embd, batch)?;
                    self.launch_gemm_batch(&w.attn_gate, self.sc.batch.cur.ptr, self.sc.batch.z_gate.ptr, ssm_inner, n_embd, batch)?;
                    self.launch_gemm_batch(&w.ssm_alpha, self.sc.batch.cur.ptr, self.sc.batch.alpha.ptr, ssm_tsr, n_embd, batch)?;
                    self.launch_gemm_batch(&w.ssm_beta, self.sc.batch.cur.ptr, self.sc.batch.beta.ptr, ssm_tsr, n_embd, batch)?;

                    // V22 Batched In-Place SSM Conv1D + SiLU (1 launch instead of `batch` launches!)
                    let mut p_conv = pool.ensure_mutable(self.ctx, st, &mut branch.ssm_conv_slabs[*ssm_slot])?;
                    {
                        let mut pqkv = self.sc.batch.qkv.ptr;
                        let mut pcw = w.ssm_conv1d.ptr;
                        let mut qd = qkv_dim as i32;
                        let mut ck = self.cfg.ssm_conv_kernel as i32;
                        let mut nb = batch as i32;
                        let mut a: [*mut c_void; 6] = [
                            &mut p_conv as *mut _ as *mut c_void,
                            &mut pqkv as *mut _ as *mut c_void,
                            &mut pcw as *mut _ as *mut c_void,
                            &mut qd as *mut _ as *mut c_void,
                            &mut ck as *mut _ as *mut c_void,
                            &mut nb as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch_on(st, self.k.ssm_conv_b, [qkv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
                    }
                    // V22 Batched Register-Resident GatedDeltaNet Recurrence (1 launch, 0 spills, 1024x less GDDR7 traffic!)
                    let mut p_state = pool.ensure_mutable(self.ctx, st, &mut branch.ssm_state_slabs[*ssm_slot])?;
                    {
                        let mut pqkv = self.sc.batch.qkv.ptr;
                        let mut pz = self.sc.batch.z_gate.ptr;
                        let mut pa = self.sc.batch.alpha.ptr;
                        let mut pb = self.sc.batch.beta.ptr;
                        let mut psa = w.ssm_a.ptr;
                        let mut pdt = w.ssm_dt_bias.ptr;
                        let mut pnm = w.ssm_norm.ptr;
                        let mut py = self.sc.batch.y_inner.ptr;
                        let mut nkh = self.cfg.ssm_group_count as i32;
                        let mut nvh = ssm_tsr as i32;
                        let mut qd = qkv_dim as i32;
                        let mut eps = self.cfg.rms_eps;
                        let mut nb = batch as i32;
                        let mut a: [*mut c_void; 14] = [
                            &mut p_state as *mut _ as *mut c_void,
                            &mut pqkv as *mut _ as *mut c_void,
                            &mut pz as *mut _ as *mut c_void,
                            &mut pa as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut psa as *mut _ as *mut c_void,
                            &mut pdt as *mut _ as *mut c_void,
                            &mut pnm as *mut _ as *mut c_void,
                            &mut py as *mut _ as *mut c_void,
                            &mut nkh as *mut _ as *mut c_void,
                            &mut nvh as *mut _ as *mut c_void,
                            &mut qd as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                            &mut nb as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch_on(st, self.k.gdn_rec_b, [ssm_tsr as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
                    }
                    self.launch_gemm_batch(&w.ssm_out, self.sc.batch.y_inner.ptr, self.sc.batch.layer_out.ptr, n_embd, ssm_inner, batch)?;
                    None
                }
                GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
            };

            if let Some((kv_slot, wr)) = full_attn {
                let n_head = self.cfg.n_head;
                let n_head_kv = self.cfg.n_head_kv;
                let head_dim = self.cfg.head_dim;
                let rope_dim = self.cfg.rope_dim;
                let rms_eps = self.cfg.rms_eps;
                let rope_freq_base = self.cfg.rope_freq_base as f32;
                let n_idx_h = self.indexer_n_head;

                if wr.compress_ratio > 0 {
                    self.launch_gemm_batch_raw(
                        wr.indexer_k_proj.0,
                        wr.indexer_k_proj.1,
                        self.sc.batch.cur.ptr,
                        self.sc.batch.idx_k.ptr,
                        idx_dim,
                        n_embd,
                        batch,
                    )?;
                }
                self.launch_gemm_batch_raw(wr.attn_q.0, wr.attn_q.1, self.sc.batch.cur.ptr, self.sc.batch.q_and_gate.ptr, q_dim * 2, n_embd, batch)?;
                self.launch_gemm_batch_raw(wr.attn_k.0, wr.attn_k.1, self.sc.batch.cur.ptr, self.sc.batch.k.ptr, kv_dim, n_embd, batch)?;
                self.launch_gemm_batch_raw(wr.attn_v.0, wr.attn_v.1, self.sc.batch.cur.ptr, self.sc.batch.v.ptr, kv_dim, n_embd, batch)?;

                let start_page = pos_start / KV_PAGE_TOKENS;
                let end_page = (pos_start + batch - 1) / KV_PAGE_TOKENS;
                if end_page >= NATIVE_MAX_PAGES {
                    return Err(format!("prefill end_page {end_page} exceeds native cap ({NATIVE_MAX_PAGES})"));
                }
                branch.ensure_pages_mutable_range_kv(
                    self.ctx,
                    st,
                    pool,
                    kv_slot,
                    start_page,
                    end_page,
                    kv_dim,
                    idx_dim,
                )?;
                self.kv_access_clock += 1;
                let clock = self.kv_access_clock;
                for p in start_page..=end_page {
                    branch.kv_page_last_used[kv_slot][p] = clock;
                }
                self.upload_kv_page_tables(kv_slot, 0, pool, branch)?;

                // 1. Batched in-place Split-Q RMSNorm + RoPE and K RMSNorm + RoPE (2 launches total!)
                {
                    let mut pqg = self.sc.batch.q_and_gate.ptr;
                    let mut pqn = wr.attn_q_norm;
                    let mut nh = n_head as i32;
                    let mut hd = head_dim as i32;
                    let mut rd = rope_dim as i32;
                    let mut ps = pos_start as i32;
                    let mut eps = rms_eps;
                    let mut fb = rope_freq_base;
                    let mut a: [*mut c_void; 8] = [
                        &mut pqg as *mut _ as *mut c_void,
                        &mut pqn as *mut _ as *mut c_void,
                        &mut nh as *mut _ as *mut c_void,
                        &mut hd as *mut _ as *mut c_void,
                        &mut rd as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fb as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(st, self.k.split_q_b, [n_head as u32, batch as u32, 1], [head_dim as u32, 1, 1], 0, &mut a)?;
                }
                {
                    let mut pk = self.sc.batch.k.ptr;
                    let mut pkn = wr.attn_k_norm;
                    let mut nh = n_head_kv as i32;
                    let mut hd = head_dim as i32;
                    let mut rd = rope_dim as i32;
                    let mut ps = pos_start as i32;
                    let mut eps = rms_eps;
                    let mut fb = rope_freq_base;
                    let mut a: [*mut c_void; 8] = [
                        &mut pk as *mut _ as *mut c_void,
                        &mut pkn as *mut _ as *mut c_void,
                        &mut nh as *mut _ as *mut c_void,
                        &mut hd as *mut _ as *mut c_void,
                        &mut rd as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fb as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(st, self.k.head_rope_b, [n_head_kv as u32, batch as u32, 1], [head_dim as u32, 1, 1], 0, &mut a)?;
                }

                // 2. Batched Paged FP16 KV append + Batched QSA Pool-4 (2 launches total!)
                let mut p_k_tbl = self.sc.kv_k_ptrs0[kv_slot].ptr;
                let mut p_v_tbl = self.sc.kv_v_ptrs0[kv_slot].ptr;
                let mut p_idx_tbl = self.sc.idx_ptrs0[kv_slot].ptr;
                {
                    let mut pk = self.sc.batch.k.ptr;
                    let mut pv = self.sc.batch.v.ptr;
                    let mut kd = kv_dim as i32;
                    let mut ps = pos_start as i32;
                    let mut a: [*mut c_void; 6] = [
                        &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void,
                        &mut p_k_tbl as *mut _ as *mut c_void,
                        &mut p_v_tbl as *mut _ as *mut c_void,
                        &mut kd as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(st, self.k.kv_append_pf16_b, [kv_dim.div_ceil(256) as u32, batch as u32, 1], [256, 1, 1], 0, &mut a)?;
                }
                if wr.compress_ratio > 0 {
                    let mut p_raw_tail = pool.ensure_mutable(self.ctx, st, &mut branch.idx_raw_tail_slabs[kv_slot])?;
                    let mut pk = self.sc.batch.idx_k.ptr;
                    let mut pkn = wr.indexer_k_norm;
                    let mut id = idx_dim as i32;
                    let mut kp = wr.compress_ratio as i32;
                    let mut ps = pos_start as i32;
                    let mut rd = rope_dim as i32;
                    let mut eps = rms_eps;
                    let mut fb = rope_freq_base;
                    let mut ys = self.yarn_scale;
                    let mut nb = batch as i32;
                    let mut a: [*mut c_void; 12] = [
                        &mut pk as *mut _ as *mut c_void,
                        &mut p_raw_tail as *mut _ as *mut c_void,
                        &mut p_idx_tbl as *mut _ as *mut c_void,
                        &mut pkn as *mut _ as *mut c_void,
                        &mut id as *mut _ as *mut c_void,
                        &mut kp as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut rd as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fb as *mut _ as *mut c_void,
                        &mut ys as *mut _ as *mut c_void,
                        &mut nb as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(st, self.k.qsa_pool4_pf16_b, [1, 1, 1], [idx_dim as u32, 1, 1], 0, &mut a)?;
                }

                // 3. Batched Causal GQA (Dense when `pos_start + batch <= indexer_top_k`; Sparse QSA + live GDDR7<->DDR5 hydration when `> indexer_top_k`)
                let kpool = wr.compress_ratio.max(1);
                let top_blocks = (self.indexer_top_k / kpool).min(QSA_TOP_K_BLOCKS);
                let max_seq_in_chunk = pos_start + batch;
                let max_n_pool = max_seq_in_chunk / kpool;
                let need_sparse = wr.compress_ratio > 0
                    && max_seq_in_chunk > self.indexer_top_k
                    && max_n_pool > top_blocks;

                if !need_sparse {
                    // Dense causal across all `batch` tokens in ONE parallel kernel launch (`0` CPU syncs)!
                    let all_p: Vec<usize> = (0..=end_page).collect();
                    let hyd = branch.hydrate_kv_pages(self.ctx, st, pool, kv_slot, &all_p, kv_dim, clock)?;
                    self.kv_pages_hydrated_from_ddr5 += hyd as u64;
                    if hyd > 0 {
                        self.upload_kv_page_tables(kv_slot, 0, pool, branch)?;
                    }
                    let mut pqg = self.sc.batch.q_and_gate.ptr;
                    let mut pk_kept = 0u64;
                    let mut tb = top_blocks as i32;
                    let mut itk = self.indexer_top_k as i32;
                    let mut kp = kpool as i32;
                    let mut pout = self.sc.batch.attn_out.ptr;
                    let mut nh = n_head as i32;
                    let mut nhkv = n_head_kv as i32;
                    let mut hd = head_dim as i32;
                    let mut ps = pos_start as i32;
                    let mut a: [*mut c_void; 12] = [
                        &mut pqg as *mut _ as *mut c_void,
                        &mut p_k_tbl as *mut _ as *mut c_void,
                        &mut p_v_tbl as *mut _ as *mut c_void,
                        &mut pk_kept as *mut _ as *mut c_void,
                        &mut tb as *mut _ as *mut c_void,
                        &mut itk as *mut _ as *mut c_void,
                        &mut kp as *mut _ as *mut c_void,
                        &mut pout as *mut _ as *mut c_void,
                        &mut nh as *mut _ as *mut c_void,
                        &mut nhkv as *mut _ as *mut c_void,
                        &mut hd as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(st, self.k.qsa_gqa_pf16_b, [n_head as u32, batch as u32, 1], [head_dim as u32, 1, 1], 0, &mut a)?;
                } else {
                    // Sparse QSA Top-2048 batched scoring + live DDR5 hydration & LRU spill!
                    self.launch_gemm_batch_raw(
                        wr.indexer_q_proj.0,
                        wr.indexer_q_proj.1,
                        self.sc.batch.cur.ptr,
                        self.sc.batch.idx_q.ptr,
                        n_idx_h * idx_dim,
                        n_embd,
                        batch,
                    )?;
                    {
                        let mut pq = self.sc.batch.idx_q.ptr;
                        let mut pqn = wr.indexer_q_norm;
                        let mut nh = n_idx_h as i32;
                        let mut id = idx_dim as i32;
                        let mut rd = rope_dim as i32;
                        let mut ps = pos_start as i32;
                        let mut eps = rms_eps;
                        let mut fb = rope_freq_base;
                        let mut a: [*mut c_void; 8] = [
                            &mut pq as *mut _ as *mut c_void,
                            &mut pqn as *mut _ as *mut c_void,
                            &mut nh as *mut _ as *mut c_void,
                            &mut id as *mut _ as *mut c_void,
                            &mut rd as *mut _ as *mut c_void,
                            &mut ps as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                            &mut fb as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch_on(st, self.k.head_rope_b, [n_idx_h as u32, batch as u32, 1], [idx_dim as u32, 1, 1], 0, &mut a)?;
                    }

                    // Process sparse QSA in sub-batches of <= 128 tokens (fits inside 4 MiB `batch.idx_scores` up to 32k ctx!)
                    let sub_cap = (128 * 8192 / max_n_pool.max(1)).clamp(1, 128);
                    let mut scores_host = vec![0.0f32; sub_cap * max_n_pool];
                    let mut kept_host = vec![0i32; sub_cap * top_blocks];
                    let mut sub_off = 0usize;
                    while sub_off < batch {
                        let sub_len = (batch - sub_off).min(sub_cap);
                        let sub_pos = pos_start + sub_off;
                        let sub_n_pool = (sub_pos + sub_len) / kpool;
                        {
                            let mut piq = self.sc.batch.idx_q.ptr + (sub_off * n_idx_h * idx_dim * 4) as u64;
                            let mut pbs = self.sc.batch.idx_scores.ptr;
                            let mut np = sub_n_pool as i32;
                            let mut ps = sub_pos as i32;
                            let mut kp = kpool as i32;
                            let mut nih = n_idx_h as i32;
                            let mut id = idx_dim as i32;
                            let mut a: [*mut c_void; 8] = [
                                &mut piq as *mut _ as *mut c_void,
                                &mut p_idx_tbl as *mut _ as *mut c_void,
                                &mut pbs as *mut _ as *mut c_void,
                                &mut np as *mut _ as *mut c_void,
                                &mut ps as *mut _ as *mut c_void,
                                &mut kp as *mut _ as *mut c_void,
                                &mut nih as *mut _ as *mut c_void,
                                &mut id as *mut _ as *mut c_void,
                            ];
                            self.ctx.launch_on(st, self.k.qsa_score_pf16_b, [sub_n_pool.div_ceil(4) as u32, sub_len as u32, 1], [128, 1, 1], 0, &mut a)?;
                        }
                        let sc_elems = sub_len * sub_n_pool;
                        self.ctx.copy_dtoh_async(&mut scores_host[..sc_elems], self.sc.batch.idx_scores.ptr, st)
                            .map_err(|e| format!("qsa_score_pf16_b dtoh(il={il}, kv_slot={kv_slot}, pos_start={pos_start}, sub_off={sub_off}, sub_len={sub_len}, sub_n_pool={sub_n_pool}): {e}"))?;
                        self.ctx.stream_sync(st)
                            .map_err(|e| format!("qsa_score_pf16_b sync(il={il}, kv_slot={kv_slot}, pos_start={pos_start}, sub_off={sub_off}): {e}"))?;

                        let n_pages_cur = branch.kv_k_pages[kv_slot].len();
                        let mut prot = vec![false; n_pages_cur];
                        let mut win_pages: Vec<usize> = Vec::with_capacity(top_blocks + 32);
                        for p in start_page..=end_page {
                            if p < n_pages_cur && !prot[p] {
                                prot[p] = true;
                                win_pages.push(p);
                            }
                        }
                        for st_i in 0..sub_len {
                            let seq_t = sub_pos + st_i + 1;
                            let np_t = seq_t / kpool;
                            if seq_t > self.indexer_top_k && np_t > top_blocks {
                                let row_sc = &scores_host[st_i * sub_n_pool..st_i * sub_n_pool + np_t];
                                let (kept, evicted) = select_top_qsa_blocks(row_sc, top_blocks);
                                self.qsa_evicted_blocks_total += evicted as u64;
                                self.qsa_sparse_steps += 1;
                                kept_host[st_i * top_blocks..st_i * top_blocks + top_blocks]
                                    .copy_from_slice(&kept);
                                for &b in &kept {
                                    let p = (b as usize) / QSA_BLOCKS_PER_PAGE;
                                    if p < n_pages_cur && !prot[p] {
                                        prot[p] = true;
                                        win_pages.push(p);
                                    }
                                }
                            } else {
                                // Early tokens in a boundary chunk still run dense causal: protect their pages
                                let tp = (seq_t - 1) / KV_PAGE_TOKENS;
                                for p in 0..=tp.min(n_pages_cur.saturating_sub(1)) {
                                    if !prot[p] {
                                        prot[p] = true;
                                        win_pages.push(p);
                                    }
                                }
                            }
                        }
                        self.kv_access_clock += 1;
                        let sub_clock = self.kv_access_clock;
                        let hyd = branch.hydrate_kv_pages(self.ctx, st, pool, kv_slot, &win_pages, kv_dim, sub_clock)?;
                        let sp = branch.spill_lru_to_budget(
                            self.ctx,
                            st,
                            pool,
                            kv_dim,
                            self.kv_vram_page_budget,
                            kv_slot,
                            &prot,
                            2,
                        )?;
                        self.kv_pages_hydrated_from_ddr5 += hyd as u64;
                        self.kv_pages_spilled_to_ddr5 += sp as u64;
                        if hyd > 0 || sp > 0 {
                            self.upload_kv_page_tables(kv_slot, 0, pool, branch)?;
                        }
                        let n_kept_sub = sub_len * top_blocks;
                        self.pin.b_kept_blocks.as_mut_slice()[..n_kept_sub]
                            .copy_from_slice(&kept_host[..n_kept_sub]);
                        self.ctx.copy_htod_async(
                            self.sc.batch.kept_blocks.ptr,
                            &self.pin.b_kept_blocks.as_slice()[..n_kept_sub],
                            st,
                        )?;

                        let mut pqg = self.sc.batch.q_and_gate.ptr + (sub_off * q_dim * 2 * 4) as u64;
                        let mut pk_kept = self.sc.batch.kept_blocks.ptr;
                        let mut tb = top_blocks as i32;
                        let mut itk = self.indexer_top_k as i32;
                        let mut kp = kpool as i32;
                        let mut pout = self.sc.batch.attn_out.ptr + (sub_off * q_dim * 4) as u64;
                        let mut nh = n_head as i32;
                        let mut nhkv = n_head_kv as i32;
                        let mut hd = head_dim as i32;
                        let mut ps = sub_pos as i32;
                        let mut a: [*mut c_void; 12] = [
                            &mut pqg as *mut _ as *mut c_void,
                            &mut p_k_tbl as *mut _ as *mut c_void,
                            &mut p_v_tbl as *mut _ as *mut c_void,
                            &mut pk_kept as *mut _ as *mut c_void,
                            &mut tb as *mut _ as *mut c_void,
                            &mut itk as *mut _ as *mut c_void,
                            &mut kp as *mut _ as *mut c_void,
                            &mut pout as *mut _ as *mut c_void,
                            &mut nh as *mut _ as *mut c_void,
                            &mut nhkv as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut ps as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch_on(st, self.k.qsa_gqa_pf16_b, [n_head as u32, sub_len as u32, 1], [head_dim as u32, 1, 1], 0, &mut a)?;
                        sub_off += sub_len;
                    }
                }

                // After FullAttn finishes this layer, enforce VRAM KV page budget (keep tail 2 pages hot!)
                if self.kv_vram_page_budget < usize::MAX {
                    let n_pages_cur = branch.kv_k_pages[kv_slot].len();
                    let mut prot_tail = vec![false; n_pages_cur];
                    for p in n_pages_cur.saturating_sub(2)..n_pages_cur {
                        prot_tail[p] = true;
                    }
                    let sp = branch.spill_lru_to_budget(
                        self.ctx,
                        st,
                        pool,
                        kv_dim,
                        self.kv_vram_page_budget,
                        kv_slot,
                        &prot_tail,
                        2,
                    )?;
                    self.kv_pages_spilled_to_ddr5 += sp as u64;
                }

                self.launch_gemm_batch_raw(wr.attn_output.0, wr.attn_output.1, self.sc.batch.attn_out.ptr, self.sc.batch.layer_out.ptr, n_embd, q_dim, batch)?;
            }

            self.launch_hc_combine_batch(batch)?;
            self.launch_hc_mix_batch(&self.layers[il].hc_ffn, batch)?;
            self.run_hybrid_moe_batch(il, batch, &mut cpu_miss_ms, &mut sync_wait_ms)?;
            self.launch_hc_combine_batch(batch)?;

            if il % 6 == 5 {
                peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
            }
        }

        branch.token_history.extend_from_slice(tokens);
        branch.tokens_committed += batch;

        // Preserve final token's `res_hc` in `sc.res_hc[0]` so `run_mtp_draft` works seamlessly!
        let last_res_ptr = self.sc.batch.res_hc.ptr + ((batch - 1) * hc_dim * 4) as u64;
        self.ctx.copy_dtod_ptr_async(self.sc.res_hc.ptr(0), last_res_ptr, hc_dim * 4, st)?;

        if let Some(dst_hc) = export_res_hc {
            self.ctx.copy_dtoh_async(&mut dst_hc[..batch * hc_dim], self.sc.batch.res_hc.ptr, st)?;
        }

        let mut next_token = 0u32;
        let mut logits = None;
        if compute_last_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), ohc, 0)?;
            self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), self.cfg.vocab_size, n_embd)?;
            self.launch_argmax_slot(0)?;
            self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
            if download_last_logits {
                self.ctx.copy_dtoh_async(self.pin.logits.as_mut_slice(), self.sc.logits.ptr(0), st)?;
            }
            self.ctx.stream_sync(st)?;
            next_token = self.pin.arg_i[0].as_slice()[0] as u32;
            if download_last_logits {
                logits = Some(self.pin.logits.as_slice().to_vec());
            }
        } else {
            self.ctx.stream_sync(st)?;
        }

        peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
        Ok(StepTelemetry {
            next_token,
            total_ms: t_tot.elapsed().as_secs_f64() * 1000.0,
            cpu_launch_ms: 0.0,
            graph_launch_us: 0.0,
            cpu_miss_ms,
            sync_wait_ms,
            peak_rss_mib: peak_rss,
            fast_path_hit: false,
            logits,
        })
    }
}
