//! Hybrid `36×SSM + 12×KV` Copy-on-Write State Tree, GPU Slab Pool, Tiered GDDR7<->DDR5
//! KV Paging, and [`CowStateApi`] boundary.
//!
//! Ownership invariant: every mutable GPU slab (`SSM` recurrent state, `SSM` conv buffer,
//! `PLE` conv buffer, paged `FP16` K/V/indexer slabs) is reference-counted in [`GpuSlabPool`].
//! [`HybridCowBranch::fork`] increments refcounts in `O(1)` metadata time without copying
//! tensor memory; writes copy-on-write only when `refcount > 1`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use crucible_runtime::qwen4_block::Qwen4Config;
use crucible_runtime::sha256::{sha256_bytes, Sha256Digest};

use crate::cuda_driver::{CUdeviceptr, CUstream, CudaContext, DevBuf};
use crate::paged_kv::{PagedKvSlot, KV_PAGE_TOKENS, QSA_BLOCKS_PER_PAGE, QSA_POOL_RATIO};

/// Binary NVMe snapshot container magic (`"CRUCV24\0"`).
pub const NVME_SNAPSHOT_MAGIC: [u8; 8] = *b"CRUCV24\0";
/// Binary NVMe snapshot container version.
pub const NVME_SNAPSHOT_VERSION: u32 = 1;

/// Typed errors returned when saving/loading a persisted NVMe hybrid-state snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    Io(String),
    SnapshotStaleOrCorrupt(String),
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SnapshotError::Io(s) => write!(f, "SnapshotIo({s})"),
            SnapshotError::SnapshotStaleOrCorrupt(s) => {
                write!(f, "SnapshotStaleOrCorrupt({s})")
            }
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Metadata emitted when writing a persisted NVMe snapshot file.
#[derive(Debug, Clone)]
pub struct NvmeSnapshotMeta {
    pub bytes_written: usize,
    pub payload_sha256: Sha256Digest,
    pub model_head4m_sha256: Sha256Digest,
    pub ledger_sha256: Sha256Digest,
}

/// One paged `16`-token FP16 K/V + QSA-indexer page parked in host DDR5 RAM.
#[derive(Clone)]
pub struct ParkedKvPage {
    pub k: Arc<Vec<u16>>,
    pub v: Arc<Vec<u16>>,
    pub idx_pooled_k: Arc<Vec<u16>>,
    pub last_used: u64,
    pub was_resident: bool,
}

/// Complete parked GPU stage (`Single` or one half of `Dual`) stored 100% in host DDR5 RAM
/// (`0` GPU slabs held while parked).
#[derive(Clone)]
pub struct ParkedStageState {
    pub tokens_committed: usize,
    pub rope_pos: usize,
    pub mtp_kv_len: usize,
    pub token_history: Vec<u32>,
    pub ssm_state_slabs: Vec<Vec<u8>>,
    pub ssm_conv_slabs: Vec<Vec<u8>>,
    pub ple_conv_slab: Vec<u8>,
    pub idx_raw_tail_slabs: Vec<Vec<u8>>,
    pub kv_layers: Vec<Vec<ParkedKvPage>>,
    pub gpu_slabs_released: usize,
}

impl ParkedStageState {
    pub fn approx_ddr5_bytes(&self) -> usize {
        let ssm_b: usize = self.ssm_state_slabs.iter().map(|v| v.len()).sum();
        let conv_b: usize = self.ssm_conv_slabs.iter().map(|v| v.len()).sum();
        let raw_b: usize = self.idx_raw_tail_slabs.iter().map(|v| v.len()).sum();
        let kv_b: usize = self
            .kv_layers
            .iter()
            .flat_map(|l| l.iter())
            .map(|p| (p.k.len() + p.v.len() + p.idx_pooled_k.len()) * 2)
            .sum();
        ssm_b + conv_b + self.ple_conv_slab.len() + raw_b + kv_b + self.token_history.len() * 4
    }
}

/// Full `48`-layer (`36×SSM + 12×KV`) parked hybrid state in host DDR5 RAM.
/// Holds **`0` GPU slabs / `0 MiB` GPU KV+SSM VRAM** while parked!
#[derive(Clone)]
pub enum ParkedHybridState {
    Single(ParkedStageState),
    Dual {
        stage0: ParkedStageState,
        stage1: ParkedStageState,
    },
    Tri {
        stage0: ParkedStageState,
        stage1: ParkedStageState,
        stage2: ParkedStageState,
    },
}

impl ParkedHybridState {
    pub fn tokens_committed(&self) -> usize {
        match self {
            ParkedHybridState::Single(s) => s.tokens_committed,
            ParkedHybridState::Dual { stage1, .. } => stage1.tokens_committed,
            ParkedHybridState::Tri { stage2, .. } => stage2.tokens_committed,
        }
    }

    pub fn token_history(&self) -> &[u32] {
        match self {
            ParkedHybridState::Single(s) => &s.token_history,
            ParkedHybridState::Dual { stage1, .. } => &stage1.token_history,
            ParkedHybridState::Tri { stage2, .. } => &stage2.token_history,
        }
    }

    pub fn gpu_slabs_released(&self) -> (usize, usize) {
        match self {
            ParkedHybridState::Single(s) => (s.gpu_slabs_released, 0),
            ParkedHybridState::Dual { stage0, stage1 } => {
                (stage0.gpu_slabs_released, stage1.gpu_slabs_released)
            }
            ParkedHybridState::Tri {
                stage0,
                stage1,
                stage2,
            } => (
                stage0.gpu_slabs_released,
                stage1.gpu_slabs_released + stage2.gpu_slabs_released,
            ),
        }
    }

    pub fn gpu_slabs_released_all(&self) -> Vec<usize> {
        match self {
            ParkedHybridState::Single(s) => vec![s.gpu_slabs_released],
            ParkedHybridState::Dual { stage0, stage1 } => {
                vec![stage0.gpu_slabs_released, stage1.gpu_slabs_released]
            }
            ParkedHybridState::Tri {
                stage0,
                stage1,
                stage2,
            } => vec![
                stage0.gpu_slabs_released,
                stage1.gpu_slabs_released,
                stage2.gpu_slabs_released,
            ],
        }
    }

    pub fn approx_ddr5_bytes(&self) -> usize {
        match self {
            ParkedHybridState::Single(s) => s.approx_ddr5_bytes(),
            ParkedHybridState::Dual { stage0, stage1 } => {
                stage0.approx_ddr5_bytes() + stage1.approx_ddr5_bytes()
            }
            ParkedHybridState::Tri {
                stage0,
                stage1,
                stage2,
            } => {
                stage0.approx_ddr5_bytes()
                    + stage1.approx_ddr5_bytes()
                    + stage2.approx_ddr5_bytes()
            }
        }
    }
}

/// Documented Copy-on-Write hybrid-state management surface (`V23` / `V24`).
///
/// Abstracts branch creation, `O(1)` metadata fork, explicit rollback/release, slab leak
/// accounting, GDDR7<->DDR5 tiered KV budgeting, and full DDR5 hybrid-state parking/waking
/// across single-GPU and dual-GPU engines.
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

    /// Park a live GPU branch completely to host DDR5 RAM, releasing ALL GPU slabs (`0` held).
    fn park_branch_to_ddr5(
        &self,
        branch: Self::Branch,
        pools: &mut Self::Pools,
    ) -> Result<ParkedHybridState, String>;

    /// Wake a DDR5-parked hybrid state back onto GPU, ready for immediate bit-exact next-token decode.
    fn wake_branch_from_ddr5(
        &self,
        parked: &ParkedHybridState,
        pools: &mut Self::Pools,
    ) -> Result<Self::Branch, String>;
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

    #[inline]
    pub fn slab_byte_len(&self, id: GpuSlabId) -> usize {
        self.entries[id.0].byte_len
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
    pub rope_pos: usize,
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
            rope_pos: 0,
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
            rope_pos: self.rope_pos,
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

    /// Download all GPU-resident `SSM`, `conv`, `PLE`, `idx_raw_tail`, `idx_pooled_k`, and `KV`
    /// slabs into an owned DDR5 [`ParkedStageState`] in ONE batched async DMA pass, then release
    /// EVERY GPU slab held by this branch (`0` GPU slabs remaining).
    pub fn park_to_ddr5(
        mut self,
        ctx: &CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'_>,
    ) -> Result<ParkedStageState, String> {
        let slabs_before = pool.live_slabs;
        let mut ssm_state_slabs: Vec<Vec<u8>> = Vec::with_capacity(self.ssm_state_slabs.len());
        for &id in &self.ssm_state_slabs {
            let mut buf = vec![0u8; pool.slab_byte_len(id)];
            ctx.copy_dtoh_async(&mut buf, pool.slab_ptr(id), stream)?;
            ssm_state_slabs.push(buf);
        }
        let mut ssm_conv_slabs: Vec<Vec<u8>> = Vec::with_capacity(self.ssm_conv_slabs.len());
        for &id in &self.ssm_conv_slabs {
            let mut buf = vec![0u8; pool.slab_byte_len(id)];
            ctx.copy_dtoh_async(&mut buf, pool.slab_ptr(id), stream)?;
            ssm_conv_slabs.push(buf);
        }
        let mut ple_conv_slab = vec![0u8; pool.slab_byte_len(self.ple_conv_slab)];
        ctx.copy_dtoh_async(&mut ple_conv_slab, pool.slab_ptr(self.ple_conv_slab), stream)?;

        let mut idx_raw_tail_slabs: Vec<Vec<u8>> =
            Vec::with_capacity(self.idx_raw_tail_slabs.len());
        for &id in &self.idx_raw_tail_slabs {
            let mut buf = vec![0u8; pool.slab_byte_len(id)];
            ctx.copy_dtoh_async(&mut buf, pool.slab_ptr(id), stream)?;
            idx_raw_tail_slabs.push(buf);
        }

        // Collect KV & QSA indexer pages: already-spilled pages are O(1) Arc::clone with ZERO DMA;
        // GPU-resident pages queue into the same batched async DMA stream.
        struct PendingPage {
            k_opt: Option<Arc<Vec<u16>>>,
            k_dl: Option<Vec<u16>>,
            v_opt: Option<Arc<Vec<u16>>>,
            v_dl: Option<Vec<u16>>,
            i_opt: Option<Arc<Vec<u16>>>,
            i_dl: Option<Vec<u16>>,
            last_used: u64,
            was_resident: bool,
        }
        let n_kv = self.kv_k_pages.len();
        let mut pending_layers: Vec<Vec<PendingPage>> = Vec::with_capacity(n_kv);
        for layer in 0..n_kv {
            let n_pages = self.kv_k_pages[layer].len();
            let mut pl = Vec::with_capacity(n_pages);
            for p in 0..n_pages {
                let was_resident = self.kv_k_pages[layer][p].resident_id().is_some();
                let (k_opt, k_dl) = match &self.kv_k_pages[layer][p] {
                    PagedKvSlot::SpilledHost(arc) => (Some(Arc::clone(arc)), None),
                    PagedKvSlot::Resident(id) => {
                        let elems = pool.slab_byte_len(*id) / 2;
                        let mut buf = vec![0u16; elems];
                        ctx.copy_dtoh_async(&mut buf, pool.slab_ptr(*id), stream)?;
                        (None, Some(buf))
                    }
                };
                let (v_opt, v_dl) = match &self.kv_v_pages[layer][p] {
                    PagedKvSlot::SpilledHost(arc) => (Some(Arc::clone(arc)), None),
                    PagedKvSlot::Resident(id) => {
                        let elems = pool.slab_byte_len(*id) / 2;
                        let mut buf = vec![0u16; elems];
                        ctx.copy_dtoh_async(&mut buf, pool.slab_ptr(*id), stream)?;
                        (None, Some(buf))
                    }
                };
                let (i_opt, i_dl) = match &self.idx_pooled_k_pages[layer][p] {
                    PagedKvSlot::SpilledHost(arc) => (Some(Arc::clone(arc)), None),
                    PagedKvSlot::Resident(id) => {
                        let elems = pool.slab_byte_len(*id) / 2;
                        let mut buf = vec![0u16; elems];
                        ctx.copy_dtoh_async(&mut buf, pool.slab_ptr(*id), stream)?;
                        (None, Some(buf))
                    }
                };
                let last_used = self.kv_page_last_used[layer].get(p).copied().unwrap_or(0);
                pl.push(PendingPage {
                    k_opt,
                    k_dl,
                    v_opt,
                    v_dl,
                    i_opt,
                    i_dl,
                    last_used,
                    was_resident,
                });
            }
            pending_layers.push(pl);
        }

        // Single synchronization point after all async D2H transfers finish.
        ctx.stream_sync(stream)?;

        let kv_layers: Vec<Vec<ParkedKvPage>> = pending_layers
            .into_iter()
            .map(|pl| {
                pl.into_iter()
                    .map(|pp| ParkedKvPage {
                        k: pp.k_opt.unwrap_or_else(|| Arc::new(pp.k_dl.unwrap())),
                        v: pp.v_opt.unwrap_or_else(|| Arc::new(pp.v_dl.unwrap())),
                        idx_pooled_k: pp.i_opt.unwrap_or_else(|| Arc::new(pp.i_dl.unwrap())),
                        last_used: pp.last_used,
                        was_resident: pp.was_resident,
                    })
                    .collect()
            })
            .collect();

        let tokens_committed = self.tokens_committed;
        let rope_pos = self.rope_pos;
        let mtp_kv_len = self.mtp_kv_len;
        let token_history = std::mem::take(&mut self.token_history);

        // Release EVERY GPU slab held by this branch (`0` slabs retained by parked state!).
        self.release(pool);
        let gpu_slabs_released = slabs_before.saturating_sub(pool.live_slabs);

        Ok(ParkedStageState {
            tokens_committed,
            rope_pos,
            mtp_kv_len,
            token_history,
            ssm_state_slabs,
            ssm_conv_slabs,
            ple_conv_slab,
            idx_raw_tail_slabs,
            kv_layers,
            gpu_slabs_released,
        })
    }

    /// Wake a DDR5-parked stage back onto GPU: uploads all `SSM`, `conv`, `PLE`, `idx_raw_tail`,
    /// `idx_pooled_k`, and resident `KV` pages (keeping overflow/spilled pages as `SpilledHost`
    /// ready for on-demand QSA hydration) in ONE batched async H2D pass!
    pub fn wake_from_ddr5<'ctx>(
        parked: &ParkedStageState,
        ctx: &'ctx CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'ctx>,
        kv_vram_page_budget: usize,
    ) -> Result<Self, String> {
        let mut ssm_state_slabs = Vec::with_capacity(parked.ssm_state_slabs.len());
        for buf in &parked.ssm_state_slabs {
            let id = pool.alloc_uninit(ctx, buf.len())?;
            ctx.copy_htod_async(pool.slab_ptr(id), buf.as_slice(), stream)?;
            ssm_state_slabs.push(id);
        }
        let mut ssm_conv_slabs = Vec::with_capacity(parked.ssm_conv_slabs.len());
        for buf in &parked.ssm_conv_slabs {
            let id = pool.alloc_uninit(ctx, buf.len())?;
            ctx.copy_htod_async(pool.slab_ptr(id), buf.as_slice(), stream)?;
            ssm_conv_slabs.push(id);
        }
        let ple_conv_slab = pool.alloc_uninit(ctx, parked.ple_conv_slab.len())?;
        ctx.copy_htod_async(
            pool.slab_ptr(ple_conv_slab),
            parked.ple_conv_slab.as_slice(),
            stream,
        )?;

        let mut idx_raw_tail_slabs = Vec::with_capacity(parked.idx_raw_tail_slabs.len());
        for buf in &parked.idx_raw_tail_slabs {
            let id = pool.alloc_uninit(ctx, buf.len())?;
            ctx.copy_htod_async(pool.slab_ptr(id), buf.as_slice(), stream)?;
            idx_raw_tail_slabs.push(id);
        }

        // Determine which KV pages should be uploaded as Resident vs kept as SpilledHost.
        let n_kv = parked.kv_layers.len();
        let mut resident_flags: Vec<Vec<bool>> = parked
            .kv_layers
            .iter()
            .map(|l| l.iter().map(|p| p.was_resident).collect())
            .collect();
        if kv_vram_page_budget != usize::MAX {
            let mut want: Vec<(u64, usize, usize)> = Vec::new();
            for (li, layer) in parked.kv_layers.iter().enumerate() {
                for (pi, page) in layer.iter().enumerate() {
                    if page.was_resident {
                        want.push((page.last_used, li, pi));
                    }
                }
            }
            if want.len() > kv_vram_page_budget {
                // Keep the newest `kv_vram_page_budget` pages resident; spill the oldest cleanly.
                want.sort_unstable_by_key(|&(ts, li, pi)| (std::cmp::Reverse(ts), std::cmp::Reverse(pi), li));
                for flags in &mut resident_flags {
                    for f in flags.iter_mut() {
                        *f = false;
                    }
                }
                for &(_, li, pi) in &want[..kv_vram_page_budget] {
                    resident_flags[li][pi] = true;
                }
            }
        }

        let mut kv_k_pages: Vec<Vec<PagedKvSlot>> = Vec::with_capacity(n_kv);
        let mut kv_v_pages: Vec<Vec<PagedKvSlot>> = Vec::with_capacity(n_kv);
        let mut idx_pooled_k_pages: Vec<Vec<PagedKvSlot>> = Vec::with_capacity(n_kv);
        let mut kv_page_last_used: Vec<Vec<u64>> = Vec::with_capacity(n_kv);

        for (li, layer) in parked.kv_layers.iter().enumerate() {
            let mut ks = Vec::with_capacity(layer.len());
            let mut vs = Vec::with_capacity(layer.len());
            let mut is = Vec::with_capacity(layer.len());
            let mut ls = Vec::with_capacity(layer.len());
            for (pi, page) in layer.iter().enumerate() {
                // QSA pooled indexer pages are tiny (1 KiB/page) and always kept GPU-resident.
                let i_id = pool.alloc_uninit(ctx, page.idx_pooled_k.len() * 2)?;
                ctx.copy_htod_async(pool.slab_ptr(i_id), page.idx_pooled_k.as_slice(), stream)?;
                is.push(PagedKvSlot::Resident(i_id));

                if resident_flags[li][pi] {
                    let k_id = pool.alloc_uninit(ctx, page.k.len() * 2)?;
                    ctx.copy_htod_async(pool.slab_ptr(k_id), page.k.as_slice(), stream)?;
                    let v_id = pool.alloc_uninit(ctx, page.v.len() * 2)?;
                    ctx.copy_htod_async(pool.slab_ptr(v_id), page.v.as_slice(), stream)?;
                    ks.push(PagedKvSlot::Resident(k_id));
                    vs.push(PagedKvSlot::Resident(v_id));
                } else {
                    ks.push(PagedKvSlot::SpilledHost(Arc::clone(&page.k)));
                    vs.push(PagedKvSlot::SpilledHost(Arc::clone(&page.v)));
                }
                ls.push(page.last_used);
            }
            kv_k_pages.push(ks);
            kv_v_pages.push(vs);
            idx_pooled_k_pages.push(is);
            kv_page_last_used.push(ls);
        }

        // Single synchronization point after all H2D uploads complete (all borrowed slices stay
        // alive until stream_sync finishes!).
        ctx.stream_sync(stream)?;

        Ok(Self {
            tokens_committed: parked.tokens_committed,
            rope_pos: parked.rope_pos,
            mtp_kv_len: parked.mtp_kv_len,
            token_history: parked.token_history.clone(),
            ssm_state_slabs,
            ssm_conv_slabs,
            ple_conv_slab,
            kv_k_pages,
            kv_v_pages,
            idx_raw_tail_slabs,
            idx_pooled_k_pages,
            kv_page_last_used,
            released: false,
        })
    }
}

// ===========================================================================
// Binary NVMe Hybrid-State Snapshot Container (`CRUCV24\0`)
// ===========================================================================

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_bytes(out: &mut Vec<u8>, b: &[u8]) {
    push_u64(out, b.len() as u64);
    out.extend_from_slice(b);
}
fn push_u16_slice(out: &mut Vec<u8>, s: &[u16]) {
    push_u32(out, s.len() as u32);
    out.reserve(s.len() * 2);
    for &x in s {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn encode_stage(out: &mut Vec<u8>, st: &ParkedStageState) {
    push_u64(out, st.tokens_committed as u64);
    push_u64(out, st.mtp_kv_len as u64);
    push_u64(out, st.token_history.len() as u64);
    for &t in &st.token_history {
        push_u32(out, t);
    }
    push_u32(out, st.ssm_state_slabs.len() as u32);
    for b in &st.ssm_state_slabs {
        push_bytes(out, b);
    }
    push_u32(out, st.ssm_conv_slabs.len() as u32);
    for b in &st.ssm_conv_slabs {
        push_bytes(out, b);
    }
    push_bytes(out, &st.ple_conv_slab);
    push_u32(out, st.idx_raw_tail_slabs.len() as u32);
    for b in &st.idx_raw_tail_slabs {
        push_bytes(out, b);
    }
    push_u32(out, st.kv_layers.len() as u32);
    for layer in &st.kv_layers {
        push_u32(out, layer.len() as u32);
        for page in layer {
            push_u64(out, page.last_used);
            out.push(if page.was_resident { 1 } else { 0 });
            push_u16_slice(out, &page.k);
            push_u16_slice(out, &page.v);
            push_u16_slice(out, &page.idx_pooled_k);
        }
    }
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], SnapshotError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| SnapshotError::SnapshotStaleOrCorrupt("length overflow".into()))?;
        if end > self.buf.len() {
            return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
                "truncated snapshot payload at offset {} (need {} bytes, have {})",
                self.pos,
                n,
                self.buf.len().saturating_sub(self.pos)
            )));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, SnapshotError> {
        Ok(self.read_exact(1)?[0])
    }
    fn read_u32(&mut self) -> Result<u32, SnapshotError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_u64(&mut self) -> Result<u64, SnapshotError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn read_bytes(&mut self) -> Result<Vec<u8>, SnapshotError> {
        let n = self.read_u64()? as usize;
        Ok(self.read_exact(n)?.to_vec())
    }
    fn read_u16_vec(&mut self) -> Result<Vec<u16>, SnapshotError> {
        let n = self.read_u32()? as usize;
        let raw = self.read_exact(n.saturating_mul(2))?;
        let mut v = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(2) {
            v.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(v)
    }
}

fn decode_stage(r: &mut BinReader<'_>) -> Result<ParkedStageState, SnapshotError> {
    let tokens_committed = r.read_u64()? as usize;
    let mtp_kv_len = r.read_u64()? as usize;
    let hist_len = r.read_u64()? as usize;
    let mut token_history = Vec::with_capacity(hist_len.min(1 << 20));
    for _ in 0..hist_len {
        token_history.push(r.read_u32()?);
    }
    let n_ssm_state = r.read_u32()? as usize;
    let mut ssm_state_slabs = Vec::with_capacity(n_ssm_state);
    for _ in 0..n_ssm_state {
        ssm_state_slabs.push(r.read_bytes()?);
    }
    let n_ssm_conv = r.read_u32()? as usize;
    let mut ssm_conv_slabs = Vec::with_capacity(n_ssm_conv);
    for _ in 0..n_ssm_conv {
        ssm_conv_slabs.push(r.read_bytes()?);
    }
    let ple_conv_slab = r.read_bytes()?;
    let n_raw = r.read_u32()? as usize;
    let mut idx_raw_tail_slabs = Vec::with_capacity(n_raw);
    for _ in 0..n_raw {
        idx_raw_tail_slabs.push(r.read_bytes()?);
    }
    let n_kv = r.read_u32()? as usize;
    let mut kv_layers = Vec::with_capacity(n_kv);
    for _ in 0..n_kv {
        let n_pages = r.read_u32()? as usize;
        let mut layer = Vec::with_capacity(n_pages);
        for _ in 0..n_pages {
            let last_used = r.read_u64()?;
            let was_resident = r.read_u8()? != 0;
            let k = Arc::new(r.read_u16_vec()?);
            let v = Arc::new(r.read_u16_vec()?);
            let idx_pooled_k = Arc::new(r.read_u16_vec()?);
            layer.push(ParkedKvPage {
                k,
                v,
                idx_pooled_k,
                last_used,
                was_resident,
            });
        }
        kv_layers.push(layer);
    }
    Ok(ParkedStageState {
        tokens_committed,
        rope_pos: tokens_committed,
        mtp_kv_len,
        token_history,
        ssm_state_slabs,
        ssm_conv_slabs,
        ple_conv_slab,
        idx_raw_tail_slabs,
        kv_layers,
        gpu_slabs_released: 0,
    })
}

/// Serialize a DDR5 [`ParkedHybridState`] to NVMe inside a tamper-evident `"CRUCV24\0"` container
/// bound to `model_head4m_sha256`, `ledger_sha256`, and full `payload_sha256`.
pub fn save_parked_to_nvme(
    parked: &ParkedHybridState,
    path: &Path,
    model_head4m_sha256: Sha256Digest,
    ledger_sha256: Sha256Digest,
) -> Result<NvmeSnapshotMeta, SnapshotError> {
    let mut payload = Vec::with_capacity(parked.approx_ddr5_bytes() + 4096);
    match parked {
        ParkedHybridState::Single(s) => {
            payload.push(1u8);
            encode_stage(&mut payload, s);
            if s.rope_pos != s.tokens_committed {
                payload.extend_from_slice(b"ROPEPOS1");
                push_u64(&mut payload, s.rope_pos as u64);
            }
        }
        ParkedHybridState::Dual { stage0, stage1 } => {
            payload.push(2u8);
            encode_stage(&mut payload, stage0);
            encode_stage(&mut payload, stage1);
            if stage0.rope_pos != stage0.tokens_committed || stage1.rope_pos != stage1.tokens_committed {
                payload.extend_from_slice(b"ROPEPOS1");
                push_u64(&mut payload, stage0.rope_pos as u64);
                push_u64(&mut payload, stage1.rope_pos as u64);
            }
        }
        ParkedHybridState::Tri {
            stage0,
            stage1,
            stage2,
        } => {
            payload.push(3u8);
            encode_stage(&mut payload, stage0);
            encode_stage(&mut payload, stage1);
            encode_stage(&mut payload, stage2);
            if stage0.rope_pos != stage0.tokens_committed
                || stage1.rope_pos != stage1.tokens_committed
                || stage2.rope_pos != stage2.tokens_committed
            {
                payload.extend_from_slice(b"ROPEPOS1");
                push_u64(&mut payload, stage0.rope_pos as u64);
                push_u64(&mut payload, stage1.rope_pos as u64);
                push_u64(&mut payload, stage2.rope_pos as u64);
            }
        }
    }
    let payload_sha256 = sha256_bytes(&payload);
    let mut file_bytes = Vec::with_capacity(116 + payload.len());
    file_bytes.extend_from_slice(&NVME_SNAPSHOT_MAGIC);
    file_bytes.extend_from_slice(&NVME_SNAPSHOT_VERSION.to_le_bytes());
    file_bytes.extend_from_slice(&model_head4m_sha256);
    file_bytes.extend_from_slice(&ledger_sha256);
    file_bytes.extend_from_slice(&payload_sha256);
    file_bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&payload);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| SnapshotError::Io(format!("mkdir {}: {e}", parent.display())))?;
    }
    let tmp_path = path.with_extension("snap.tmp");
    fs::write(&tmp_path, &file_bytes)
        .map_err(|e| SnapshotError::Io(format!("write {}: {e}", tmp_path.display())))?;
    fs::rename(&tmp_path, path)
        .map_err(|e| SnapshotError::Io(format!("rename {}: {e}", path.display())))?;

    Ok(NvmeSnapshotMeta {
        bytes_written: file_bytes.len(),
        payload_sha256,
        model_head4m_sha256,
        ledger_sha256,
    })
}

/// Load and strictly verify a `"CRUCV24\0"` NVMe snapshot against `expected_model_sha`,
/// `expected_ledger_sha`, and its internal `payload_sha256`. Any mismatch or 1-byte corruption
/// returns [`SnapshotError::SnapshotStaleOrCorrupt`].
pub fn load_parked_from_nvme(
    path: &Path,
    expected_model_sha: Sha256Digest,
    expected_ledger_sha: Sha256Digest,
) -> Result<ParkedHybridState, SnapshotError> {
    let raw =
        fs::read(path).map_err(|e| SnapshotError::Io(format!("read {}: {e}", path.display())))?;
    if raw.len() < 116 {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
            "snapshot too short ({} < 116 bytes)",
            raw.len()
        )));
    }
    if &raw[0..8] != &NVME_SNAPSHOT_MAGIC {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "invalid snapshot magic (expected CRUCV24\\0)".into(),
        ));
    }
    let ver = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if ver != NVME_SNAPSHOT_VERSION {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
            "unsupported snapshot version {ver} (expected {NVME_SNAPSHOT_VERSION})"
        )));
    }
    let model_sha = &raw[12..44];
    if model_sha != expected_model_sha.as_slice() {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "model_head4m_sha256 mismatch (snapshot belongs to a different model)".into(),
        ));
    }
    let ledger_sha = &raw[44..76];
    if ledger_sha != expected_ledger_sha.as_slice() {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "ledger_sha256 mismatch (Canonical Replay Ledger diverged from snapshot)".into(),
        ));
    }
    let stored_payload_sha = &raw[76..108];
    let payload_len = u64::from_le_bytes([
        raw[108], raw[109], raw[110], raw[111], raw[112], raw[113], raw[114], raw[115],
    ]) as usize;
    let payload = &raw[116..];
    if payload.len() != payload_len {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
            "payload length mismatch (header={payload_len}, actual={})",
            payload.len()
        )));
    }
    let actual_sha = sha256_bytes(payload);
    if actual_sha.as_slice() != stored_payload_sha {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(
            "payload_sha256 verification failed (1-byte or multi-byte corruption detected)".into(),
        ));
    }

    let mut r = BinReader {
        buf: payload,
        pos: 0,
    };
    let stage_count = r.read_u8()?;
    let mut state = match stage_count {
        1 => ParkedHybridState::Single(decode_stage(&mut r)?),
        2 => {
            let stage0 = decode_stage(&mut r)?;
            let stage1 = decode_stage(&mut r)?;
            ParkedHybridState::Dual { stage0, stage1 }
        }
        3 => {
            let stage0 = decode_stage(&mut r)?;
            let stage1 = decode_stage(&mut r)?;
            let stage2 = decode_stage(&mut r)?;
            ParkedHybridState::Tri {
                stage0,
                stage1,
                stage2,
            }
        }
        other => {
            return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
                "invalid stage_count {other}"
            )));
        }
    };
    if r.pos + 8 <= payload.len() && &payload[r.pos..r.pos + 8] == b"ROPEPOS1" {
        r.pos += 8;
        match &mut state {
            ParkedHybridState::Single(s) => {
                s.rope_pos = r.read_u64()? as usize;
            }
            ParkedHybridState::Dual { stage0, stage1 } => {
                stage0.rope_pos = r.read_u64()? as usize;
                stage1.rope_pos = r.read_u64()? as usize;
            }
            ParkedHybridState::Tri {
                stage0,
                stage1,
                stage2,
            } => {
                stage0.rope_pos = r.read_u64()? as usize;
                stage1.rope_pos = r.read_u64()? as usize;
                stage2.rope_pos = r.read_u64()? as usize;
            }
        }
    }
    if r.pos != payload.len() {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
            "trailing unparsed bytes ({} remaining)",
            payload.len() - r.pos
        )));
    }
    Ok(state)
}

impl<'ctx> crate::engine::HybridQwen4V17Engine<'ctx> {
    /// Park a single-GPU stage branch completely to host DDR5 RAM, releasing every GPU slab.
    pub fn park_stage_to_ddr5(
        &self,
        branch: HybridCowBranch,
        pool: &mut GpuSlabPool<'ctx>,
    ) -> Result<ParkedStageState, String> {
        self.ctx.set_current()?;
        branch.park_to_ddr5(self.ctx, self.stream.stream, pool)
    }

    /// Wake a DDR5-parked single-GPU stage back onto GPU respecting `self.kv_vram_page_budget`.
    pub fn wake_stage_from_ddr5(
        &self,
        parked: &ParkedStageState,
        pool: &mut GpuSlabPool<'ctx>,
    ) -> Result<HybridCowBranch, String> {
        self.ctx.set_current()?;
        HybridCowBranch::wake_from_ddr5(
            parked,
            self.ctx,
            self.stream.stream,
            pool,
            self.kv_vram_page_budget,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_parked_dual() -> ParkedHybridState {
        let mk_stage = |toks: usize, seed: u8| ParkedStageState {
            tokens_committed: toks,
            rope_pos: toks,
            mtp_kv_len: toks / 2,
            token_history: vec![10, 20, 30, 40],
            ssm_state_slabs: vec![vec![seed; 64], vec![seed.wrapping_add(1); 64]],
            ssm_conv_slabs: vec![vec![seed.wrapping_add(2); 32]; 2],
            ple_conv_slab: vec![seed.wrapping_add(3); 48],
            idx_raw_tail_slabs: vec![vec![seed.wrapping_add(4); 16]],
            kv_layers: vec![vec![
                ParkedKvPage {
                    k: Arc::new(vec![0x3c00u16; 16]),
                    v: Arc::new(vec![0x4000u16; 16]),
                    idx_pooled_k: Arc::new(vec![0x3800u16; 4]),
                    last_used: 7,
                    was_resident: true,
                },
                ParkedKvPage {
                    k: Arc::new(vec![0x4200u16; 16]),
                    v: Arc::new(vec![0x4400u16; 16]),
                    idx_pooled_k: Arc::new(vec![0x3a00u16; 4]),
                    last_used: 3,
                    was_resident: false,
                },
            ]],
            gpu_slabs_released: 12,
        };
        ParkedHybridState::Dual {
            stage0: mk_stage(42, 0x11),
            stage1: mk_stage(42, 0x22),
        }
    }

    #[test]
    fn nvme_snapshot_roundtrip_and_tamper_or_stale_rejection() {
        let tmp = std::env::temp_dir().join(format!(
            "crucible-v24-snap-test-{}.snap",
            std::process::id()
        ));
        let orig = sample_parked_dual();
        let model_sha = sha256_bytes(b"qwen3.8-model-head-4m");
        let ledger_sha = sha256_bytes(b"canonical-replay-ledger-v1");

        let meta = save_parked_to_nvme(&orig, &tmp, model_sha, ledger_sha).unwrap();
        assert!(meta.bytes_written > 116);

        // 1. Clean reload matches byte-for-byte
        let loaded = load_parked_from_nvme(&tmp, model_sha, ledger_sha).unwrap();
        assert_eq!(loaded.tokens_committed(), 42);
        assert_eq!(loaded.token_history(), &[10, 20, 30, 40]);
        if let ParkedHybridState::Dual { stage0, stage1 } = loaded {
            assert_eq!(stage0.ssm_state_slabs[0], vec![0x11u8; 64]);
            assert_eq!(stage1.kv_layers[0][1].was_resident, false);
            assert_eq!(stage1.kv_layers[0][0].was_resident, true);
        } else {
            panic!("expected Dual parked state");
        }

        // 2. Stale model SHA rejected
        let bad_model = sha256_bytes(b"different-model");
        assert!(matches!(
            load_parked_from_nvme(&tmp, bad_model, ledger_sha),
            Err(SnapshotError::SnapshotStaleOrCorrupt(_))
        ));

        // 3. Stale ledger SHA rejected
        let bad_ledger = sha256_bytes(b"mutated-ledger");
        assert!(matches!(
            load_parked_from_nvme(&tmp, model_sha, bad_ledger),
            Err(SnapshotError::SnapshotStaleOrCorrupt(_))
        ));

        // 4. Single-byte corruption in payload rejected
        let mut bytes = fs::read(&tmp).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&tmp, &bytes).unwrap();
        assert!(matches!(
            load_parked_from_nvme(&tmp, model_sha, ledger_sha),
            Err(SnapshotError::SnapshotStaleOrCorrupt(_))
        ));

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn nvme_snapshot_roundtrip_tri_stage() {
        let tmp = std::env::temp_dir().join(format!(
            "crucible-v34-tri-snap-test-{}.snap",
            std::process::id()
        ));
        let ParkedHybridState::Dual { stage0, stage1 } = sample_parked_dual() else {
            unreachable!()
        };
        let mut stage2 = stage1.clone();
        stage2.ssm_state_slabs = vec![vec![0x33u8; 64]];
        stage2.tokens_committed = 42;
        let orig = ParkedHybridState::Tri {
            stage0,
            stage1,
            stage2,
        };
        let model_sha = sha256_bytes(b"qwen3.8-tri-head-4m");
        let ledger_sha = sha256_bytes(b"canonical-replay-ledger-v34");

        let meta = save_parked_to_nvme(&orig, &tmp, model_sha, ledger_sha).unwrap();
        assert!(meta.bytes_written > 116);

        let loaded = load_parked_from_nvme(&tmp, model_sha, ledger_sha).unwrap();
        assert_eq!(loaded.tokens_committed(), 42);
        assert_eq!(loaded.token_history(), &[10, 20, 30, 40]);
        assert_eq!(loaded.gpu_slabs_released_all(), vec![0, 0, 0]);
        if let ParkedHybridState::Tri {
            stage0,
            stage1,
            stage2,
        } = loaded
        {
            assert_eq!(stage0.ssm_state_slabs[0], vec![0x11u8; 64]);
            assert_eq!(stage1.ssm_state_slabs[0], vec![0x22u8; 64]);
            assert_eq!(stage2.ssm_state_slabs[0], vec![0x33u8; 64]);
        } else {
            panic!("expected Tri parked state");
        }
        let _ = fs::remove_file(&tmp);
    }
}

