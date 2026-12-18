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
use std::time::Instant;

use askel_runtime::kv_transport::{
    kv_block_crc32, AlignedBuf, BlockKey, KvBlockTransport, NvmeBlockRef,
};
use askel_runtime::qwen4_block::Qwen4Config;
use askel_runtime::sha256::{sha256_bytes, Sha256Digest};

use crate::cuda_driver::{CUdeviceptr, CUstream, CudaContext, DevBuf};
use crate::kv_block_planner::{DemoteTarget, DemoteVictim, GlobalKvPlanner, PageState};
use crate::paged_kv::{PagedKvSlot, KV_PAGE_TOKENS, QSA_BLOCKS_PER_PAGE, QSA_POOL_RATIO};

/// Binary NVMe snapshot container magic (`"ASKLV24\0"`).
pub const NVME_SNAPSHOT_MAGIC: [u8; 8] = *b"ASKLV24\0";
/// Binary NVMe snapshot container version. V2 adds the optional `NVMEBLK1`
/// trailer (V72 NVMe block-tier origin records); a snapshot without NVMe
/// blocks is still written as V1 and stays byte-identical to the legacy
/// format. The loader accepts both.
pub const NVME_SNAPSHOT_VERSION: u32 = 2;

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
    /// V72: NVMe block-tier origin record for this page pair (set when the
    /// page was `SpilledNvme` at park time; persisted in the `NVMEBLK1`
    /// snapshot trailer). A wake with a tier context lazily re-installs the
    /// page as `SpilledNvme` (first-touch hydration) instead of re-uploading
    /// the DDR5 bytes — this is what keeps many parked checkpoints alive
    /// beyond DDR5. `None` on the legacy DDR5-only path.
    pub nvme_block: Option<Arc<NvmeBlockRef>>,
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

/// Per-branch handle to the NVMe KV tier (MFlashKV-inspired Stage 1). When
/// `Some`, the branch participates in global planning: the planner picks
/// demotion victims for it, cold pages may live on the NVMe block tier, and
/// the branch self-hydrates `SpilledNvme` pages on mutation. Forks inherit
/// the handle (the engine registers the child branch with the planner
/// separately); `Arc`s inside keep it cheap to clone.
#[derive(Clone)]
pub struct NvmeTierCtx {
    pub transport: Arc<dyn KvBlockTransport>,
    pub planner: Arc<GlobalKvPlanner>,
    pub branch_id: u64,
}

/// Serialize one FP16 page buffer into an even-length byte slice (little-endian,
/// matching the `ROPEPOS1`/snapshot helpers). The NVMe tier treats block bytes
/// as opaque; this only materializes the `[K ‖ V]` record layout.
fn u16_slice_into_le_bytes(page: &[u16], out: &mut [u8]) {
    assert!(out.len() == page.len() * 2, "u16 page byte-view length mismatch");
    for (o, &x) in out.chunks_exact_mut(2).zip(page.iter()) {
        o.copy_from_slice(&x.to_le_bytes());
    }
}

/// Deserialize one FP16 page buffer from an even-length byte slice (little-endian
/// inverse of [`u16_slice_into_le_bytes`], used for eager NVMe read-back at park).
fn u16_slice_from_le_bytes(bytes: &[u8], out: &mut [u16]) {
    assert!(bytes.len() == out.len() * 2, "NVMe block byte-view length mismatch");
    for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        *o = u16::from_le_bytes([chunk[0], chunk[1]]);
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
    /// NVMe tier context (planner + transport + planner branch id); `None`
    /// keeps the branch on the legacy DDR5-only tiering path.
    pub nvme: Option<NvmeTierCtx>,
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
            nvme: None,
            released: false,
        })
    }

    /// Attach (or replace) this branch's NVMe tier context. The engine calls
    /// this at branch creation when a planner is active; [`fork`](Self::fork)
    /// inherits the handle.
    pub fn attach_nvme_ctx(&mut self, ctx: NvmeTierCtx) {
        self.nvme = Some(ctx);
    }

    /// Map a K/V page slot to the planner's page state (the same mapping
    /// seeds fork children and woken branches).
    fn planner_state_of(slot: &PagedKvSlot) -> PageState {
        match slot {
            PagedKvSlot::Resident(_) => PageState::Resident,
            PagedKvSlot::SpilledHost(_) => PageState::Ddr5,
            PagedKvSlot::SpilledNvme(bref) => PageState::Nvme(bref.key),
        }
    }

    /// V74: report the branch's true page states to the NVMe planner for
    /// `pages` of one KV slot. The planner registers freshly grown pages
    /// `Absent`; without this sync the prefill working set (and decode-
    /// appended pages) never becomes visible to `plan_demotions` /
    /// `plan_warmup_persist`, and the tier cannot engage (V72 Gate-2 run 1:
    /// the store stayed manifest-only for a whole decode). Out-of-range
    /// pages are ignored; repeated entries are no-ops in
    /// `register_existing_states`.
    pub fn sync_planner_pages(
        &self,
        tier: &NvmeTierCtx,
        kv_slot: usize,
        pages: &[u32],
    ) -> Result<(), String> {
        let Some(k_pages) = self.kv_k_pages.get(kv_slot) else {
            return Ok(());
        };
        let states: Vec<(u32, PageState)> = pages
            .iter()
            .copied()
            .filter(|p| (*p as usize) < k_pages.len())
            .map(|p| (p, Self::planner_state_of(&k_pages[p as usize])))
            .collect();
        if states.is_empty() {
            return Ok(());
        }
        tier.planner
            .register_existing_states(tier.branch_id, kv_slot as u32, &states)
            .map_err(|e| format!("sync_planner_pages(kv_slot={kv_slot}): {e}"))
    }

    /// V74: `sync_planner_pages` over one KV slot's whole page range — the
    /// prefill-end seeding pass.
    pub fn sync_planner_slot(&self, tier: &NvmeTierCtx, kv_slot: usize) -> Result<(), String> {
        let Some(k_pages) = self.kv_k_pages.get(kv_slot) else {
            return Ok(());
        };
        let pages: Vec<u32> = (0..k_pages.len() as u32).collect();
        self.sync_planner_pages(tier, kv_slot, &pages)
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
        let mut keep_alive_bufs: Vec<AlignedBuf> = Vec::new();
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
        // 2b. NVMe tier: ONE immutable 32 KiB `[K ‖ V]` record covers the page
        //     pair. Prefetch staging is tried first (`take_staged`, zero I/O),
        //     else a synchronous read. The planner generation is bumped BEFORE
        //     the mutation below so any re-spill lands under a fresh key —
        //     siblings sharing the old generation keep valid bytes (the bumped
        //     key is deliberately discarded: demotion mints the actual write
        //     key via `plan_demotions`; generations may skip values freely).
        let nvme_key = match (
            &self.kv_k_pages[kv_slot][page_idx],
            &self.kv_v_pages[kv_slot][page_idx],
        ) {
            (PagedKvSlot::SpilledNvme(kref), _) => Some(kref.key),
            (_, PagedKvSlot::SpilledNvme(vref)) => Some(vref.key),
            _ => None,
        };
        if nvme_key.is_some() && self.nvme.is_none() {
            return Err(format!(
                "ensure_page_mutable_kv: SpilledNvme page (kv_slot={kv_slot}, page={page_idx}) on a branch without a NVMe tier context — attach the tier ctx (fork inherits it; wake re-attaches) before touching tiered pages"
            ));
        }
        if let (Some(key), Some(tier)) = (nvme_key, self.nvme.clone()) {
            let block_b = tier.transport.block_bytes();
            if kv_page_b * 2 != block_b {
                return Err(format!(
                    "ensure_page_mutable_kv: NVMe tier expects {block_b} B [K‖V] blocks, geometry (kv_dim={kv_dim}) gives {} B",
                    kv_page_b * 2
                ));
            }
            tier.planner
                .bump_generation(tier.branch_id, kv_slot as u32, page_idx as u32)
                .map_err(|e| format!("ensure_page_mutable_kv generation bump(page={page_idx}): {e}"))?;
            let started = Instant::now();
            let (buf, from_staging) = if let Some(staged) = tier.transport.take_staged(&key) {
                (staged.buf, true)
            } else {
                let mut buf = AlignedBuf::new()?;
                tier.transport
                    .read_into(&key, buf.as_mut_slice())
                    .map_err(|e| {
                        format!("ensure_page_mutable_kv NVMe read(page={page_idx}, key={key:?}): {e}")
                    })?;
                (buf, false)
            };
            let stall_us = started.elapsed().as_micros() as u64;
            tier.planner.note_hydrate(from_staging, stall_us);
            // Keep the host block alive until `stream_sync` finishes the DMA.
            let slot = keep_alive_bufs.len();
            keep_alive_bufs.push(buf);
            let buf = &keep_alive_bufs[slot];
            let k_id = pool.alloc_zeroed(ctx, kv_page_b)?;
            ctx.copy_htod_async(pool.slab_ptr(k_id), &buf[..kv_page_b], stream)
                .map_err(|e| format!("ensure_page_mutable_kv K NVMe hydrate(page={page_idx}): {e}"))?;
            let v_id = pool.alloc_zeroed(ctx, kv_page_b)?;
            ctx.copy_htod_async(pool.slab_ptr(v_id), &buf[kv_page_b..2 * kv_page_b], stream)
                .map_err(|e| format!("ensure_page_mutable_kv V NVMe hydrate(page={page_idx}): {e}"))?;
            // Desync safety: never drop a Resident slab id without releasing
            // it back to the pool (normal path: both slots are SpilledNvme, so
            // these guards are no-ops).
            if let PagedKvSlot::Resident(old_k) = self.kv_k_pages[kv_slot][page_idx] {
                pool.release(old_k);
            }
            self.kv_k_pages[kv_slot][page_idx] = PagedKvSlot::Resident(k_id);
            if let PagedKvSlot::Resident(old_v) = self.kv_v_pages[kv_slot][page_idx] {
                pool.release(old_v);
            }
            self.kv_v_pages[kv_slot][page_idx] = PagedKvSlot::Resident(v_id);
            tier.planner
                .set_resident(tier.branch_id, kv_slot as u32, &[page_idx as u32])
                .map_err(|e| format!("ensure_page_mutable_kv planner sync(page={page_idx}): {e}"))?;
        }
        if !keep_alive.is_empty() || !keep_alive_bufs.is_empty() {
            ctx.stream_sync(stream)?;
            drop(keep_alive);
            drop(keep_alive_bufs);
        }

        // The QSA indexer is never demoted to NVMe (scoring always reads the
        // full index from VRAM); a `SpilledNvme` idx slot is an invariant bug.
        if let PagedKvSlot::SpilledNvme(_) = self.idx_pooled_k_pages[kv_slot][page_idx] {
            return Err(format!(
                "ensure_page_mutable_kv: QSA idx page (kv_slot={kv_slot}, page={page_idx}) on the NVMe tier — indexer pages must stay resident/DDR5"
            ));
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
        let tier = self.nvme.clone();
        let mut hydrated = 0usize;
        let mut hydrated_pages: Vec<u32> = Vec::new();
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
                // One report per page pair (the K half always accompanies V).
                hydrated_pages.push(p as u32);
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
        // Mirror hook: keep the global planner's residency table in sync when
        // the legacy DDR5 path hydrates pages of a planner-attached branch.
        if let Some(tier) = &tier {
            if !hydrated_pages.is_empty() {
                tier.planner
                    .set_resident(tier.branch_id, kv_slot as u32, &hydrated_pages)
                    .map_err(|e| {
                        format!("hydrate_kv_pages planner sync(kv_slot={kv_slot}): {e}")
                    })?;
            }
        }
        Ok(hydrated)
    }

    /// Hydrate the given `pages` on `kv_slot` from the NVMe block tier
    /// ([`PagedKvSlot::SpilledNvme`]) back into GDDR7. Per page: try the
    /// prefetch staging slot first ([`KvBlockTransport::take_staged`], zero
    /// I/O); collect staging misses into ONE batched synchronous read (the
    /// store caps QD internally). Staging hits vs sync misses and the batch
    /// wall time are reported to the planner (`note_hydrate`); hydrated pages
    /// become `Resident` (`set_resident`).
    ///
    /// Returns `(hydrated page pairs, sync stall µs)`. Pages that are not
    /// `SpilledNvme` are ignored — the DDR5 path
    /// ([`hydrate_kv_pages`](Self::hydrate_kv_pages)) owns those. No-op
    /// `(0, 0)` when the branch carries no NVMe tier context.
    pub fn hydrate_kv_pages_from_blocks<'ctx>(
        &mut self,
        ctx: &'ctx CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'ctx>,
        kv_slot: usize,
        pages: &[usize],
        kv_dim: usize,
        clock: u64,
    ) -> Result<(usize, u64), String> {
        let Some(tier) = self.nvme.clone() else {
            return Ok((0, 0));
        };
        let kv_page_b = KV_PAGE_TOKENS * kv_dim * 2;
        let block_b = tier.transport.block_bytes();
        if kv_page_b * 2 != block_b {
            return Err(format!(
                "hydrate_kv_pages_from_blocks: NVMe tier expects {block_b} B [K‖V] blocks, geometry (kv_dim={kv_dim}) gives {} B",
                kv_page_b * 2
            ));
        }
        let n = self.kv_k_pages[kv_slot].len();

        // Phase 1: collect SpilledNvme targets; take staging hits (free).
        let mut staged_hits: Vec<(usize, AlignedBuf)> = Vec::new();
        let mut sync_targets: Vec<(usize, BlockKey)> = Vec::new();
        for &p in pages {
            if p >= n {
                continue;
            }
            self.kv_page_last_used[kv_slot][p] = clock;
            let key = match (
                &self.kv_k_pages[kv_slot][p],
                &self.kv_v_pages[kv_slot][p],
            ) {
                (PagedKvSlot::SpilledNvme(kref), _) => Some(kref.key),
                (_, PagedKvSlot::SpilledNvme(vref)) => Some(vref.key),
                _ => None,
            };
            let Some(key) = key else { continue };
            if let Some(sb) = tier.transport.take_staged(&key) {
                staged_hits.push((p, sb.buf));
            } else {
                sync_targets.push((p, key));
            }
        }

        // Phase 2: one batched sync read for the staging misses (single
        // io_uring enter inside the store; wall time is split across the
        // pages below so the stall accounting sums exactly).
        let n_sync = sync_targets.len();
        let started = Instant::now();
        let mut sync_reads: Vec<(usize, AlignedBuf)> = Vec::with_capacity(n_sync);
        if n_sync > 0 {
            let keys: Vec<BlockKey> = sync_targets.iter().map(|&(_, k)| k).collect();
            let mut dsts: Vec<AlignedBuf> = sync_targets
                .iter()
                .map(|_| AlignedBuf::new())
                .collect::<Result<_, String>>()?;
            tier.transport
                .read_batch(&keys, &mut dsts)
                .map_err(|e| {
                    format!("hydrate_kv_pages_from_blocks read_batch(kv_slot={kv_slot}): {e}")
                })?;
            for ((p, _key), buf) in sync_targets.into_iter().zip(dsts.into_iter()) {
                sync_reads.push((p, buf));
            }
        }
        let sync_stall_us = if n_sync > 0 {
            started.elapsed().as_micros() as u64
        } else {
            0
        };
        for _ in &staged_hits {
            tier.planner.note_hydrate(true, 0);
        }
        if n_sync > 0 {
            let per = sync_stall_us / n_sync as u64;
            let rem = sync_stall_us % n_sync as u64;
            for i in 0..n_sync {
                tier.planner
                    .note_hydrate(false, per + if i + 1 == n_sync { rem } else { 0 });
            }
        }

        // Phase 3: upload both halves; keep host blocks alive until sync.
        let mut keep_alive: Vec<(usize, AlignedBuf)> = staged_hits;
        keep_alive.extend(sync_reads);
        let mut hydrated = 0usize;
        let mut resident_pages: Vec<u32> = Vec::with_capacity(keep_alive.len());
        let upload = (|| -> Result<(), String> {
            for (p, buf) in &keep_alive {
                let k_id = pool.alloc_uninit(ctx, kv_page_b)?;
                ctx.copy_htod_async(pool.slab_ptr(k_id), &buf[..kv_page_b], stream)
                    .map_err(|e| format!("hydrate_kv_pages_from_blocks K(p={p}): {e}"))?;
                let v_id = pool.alloc_uninit(ctx, kv_page_b)?;
                ctx.copy_htod_async(pool.slab_ptr(v_id), &buf[kv_page_b..2 * kv_page_b], stream)
                    .map_err(|e| format!("hydrate_kv_pages_from_blocks V(p={p}): {e}"))?;
                self.kv_k_pages[kv_slot][*p] = PagedKvSlot::Resident(k_id);
                self.kv_v_pages[kv_slot][*p] = PagedKvSlot::Resident(v_id);
                resident_pages.push(*p as u32);
                hydrated += 1;
            }
            Ok(())
        })();
        // V73: drain in-flight H2D BEFORE the host DMA sources (`keep_alive`)
        // drop, on both the success and error paths. An alloc/copy failure
        // mid-batch must not free host memory the copy engine is still reading.
        if !keep_alive.is_empty() {
            let sync_res = ctx.stream_sync(stream);
            if upload.is_ok() {
                sync_res.map_err(|e| {
                    format!("hydrate_kv_pages_from_blocks sync(kv_slot={kv_slot}): {e}")
                })?;
            }
        }
        upload?;
        drop(keep_alive);
        if !resident_pages.is_empty() {
            tier.planner
                .set_resident(tier.branch_id, kv_slot as u32, &resident_pages)
                .map_err(|e| {
                    format!("hydrate_kv_pages_from_blocks planner sync(kv_slot={kv_slot}): {e}")
                })?;
        }
        Ok((hydrated, sync_stall_us))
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
        let mut demoted: Vec<(u32 /*slot*/, u32 /*page*/)> = Vec::new();
        for (layer, p, k_id, v_id, hk, hv) in pending {
            self.kv_k_pages[layer][p] = PagedKvSlot::SpilledHost(Arc::new(hk));
            self.kv_v_pages[layer][p] = PagedKvSlot::SpilledHost(Arc::new(hv));
            pool.release(k_id);
            pool.release(v_id);
            demoted.push((layer as u32, p as u32));
            spilled_slabs += 2;
        }
        // Mirror hook: keep the global planner's residency table in sync when
        // the legacy budget path spills pages of a planner-attached branch.
        if let Some(tier) = &self.nvme {
            for (slot, page) in demoted {
                tier.planner
                    .set_demoted(tier.branch_id, slot, &[page], DemoteTarget::Ddr5)
                    .map_err(|e| format!("spill_lru_to_budget planner sync(slot={slot}, p={page}): {e}"))?;
            }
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
        let mut demoted: Vec<(u32 /*slot*/, u32 /*page*/)> = Vec::new();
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
                    demoted.push((kv_slot as u32, p as u32));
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
        // Mirror hook: keep the global planner's residency table in sync when
        // the cold-spill path runs on a planner-attached branch.
        if let Some(tier) = &self.nvme {
            for (slot, page) in demoted {
                tier.planner
                    .set_demoted(tier.branch_id, slot, &[page], DemoteTarget::Ddr5)
                    .map_err(|e| {
                        format!("spill_cold_pages_to_ddr5 planner sync(slot={slot}, p={page}): {e}")
                    })?;
            }
        }
        Ok(spilled)
    }

    /// Execute planner-selected demotions for this branch (callers filter
    /// [`DemoteVictim`]s by branch first): `Resident`→DDR5 victims are
    /// batched-DMA'd to host and become [`PagedKvSlot::SpilledHost`];
    /// `DDR5`→NVMe victims are delegated to
    /// [`demote_pages_to_nvme`](Self::demote_pages_to_nvme) (host-only).
    /// Victims whose slot no longer matches the planner's assumption are
    /// skipped — plan/execute is deliberately asynchronous, so a stale plan
    /// degrades instead of corrupting. DDR5 transitions are mirrored back to
    /// the planner (`set_demoted`); NVMe transitions are mirrored inside
    /// [`demote_pages_to_nvme`](Self::demote_pages_to_nvme).
    ///
    /// Returns `(page pairs moved to DDR5, page pairs persisted to NVMe)`.
    pub fn demote_pages(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'_>,
        kv_dim: usize,
        victims: &[DemoteVictim],
    ) -> Result<(usize, usize), String> {
        if victims.iter().any(|v| v.key.is_some()) && self.nvme.is_none() {
            return Err(
                "demote_pages: NVMe victims but the branch carries no NVMe tier context".into(),
            );
        }
        let kv_elems = KV_PAGE_TOKENS * kv_dim;

        // Phase 1: Resident→DDR5 (batched async D2H, ONE sync — same shape as
        // spill_lru_to_budget's eviction batch).
        let mut pending: Vec<(usize, usize, GpuSlabId, GpuSlabId, Vec<u16>, Vec<u16>)> =
            Vec::new();
        let mut ddr5_victims: Vec<(u32, u32)> = Vec::new();
        for v in victims.iter().filter(|v| v.key.is_none()) {
            let (layer, p) = (v.slot as usize, v.page as usize);
            if layer >= self.kv_k_pages.len() || p >= self.kv_k_pages[layer].len() {
                continue;
            }
            let (Some(k_id), Some(v_id)) = (
                self.kv_k_pages[layer][p].resident_id(),
                self.kv_v_pages[layer][p].resident_id(),
            ) else {
                continue; // stale victim: the slot is no longer Resident
            };
            let mut hk = vec![0u16; kv_elems];
            let mut hv = vec![0u16; kv_elems];
            ctx.copy_dtoh_async(&mut hk, pool.slab_ptr(k_id), stream)
                .map_err(|e| format!("demote_pages K(layer={layer}, p={p}): {e}"))?;
            ctx.copy_dtoh_async(&mut hv, pool.slab_ptr(v_id), stream)
                .map_err(|e| format!("demote_pages V(layer={layer}, p={p}): {e}"))?;
            pending.push((layer, p, k_id, v_id, hk, hv));
            ddr5_victims.push((v.slot, v.page));
        }
        if !pending.is_empty() {
            ctx.stream_sync(stream)?;
        }
        let mut moved = 0usize;
        for (layer, p, k_id, v_id, hk, hv) in pending {
            self.kv_k_pages[layer][p] = PagedKvSlot::SpilledHost(Arc::new(hk));
            self.kv_v_pages[layer][p] = PagedKvSlot::SpilledHost(Arc::new(hv));
            pool.release(k_id);
            pool.release(v_id);
            moved += 1;
        }

        // Phase 2: DDR5→NVMe (host-only assembly + write-once persist).
        let nvme_victims: Vec<DemoteVictim> =
            victims.iter().filter(|v| v.key.is_some()).copied().collect();
        let moved_nvme = self.demote_pages_to_nvme(&nvme_victims)?;

        // Mirror the DDR5 transitions back to the planner.
        if let Some(tier) = &self.nvme {
            for (slot, page) in ddr5_victims {
                tier.planner
                    .set_demoted(tier.branch_id, slot, &[page], DemoteTarget::Ddr5)
                    .map_err(|e| {
                        format!("demote_pages planner sync(slot={slot}, p={page}): {e}")
                    })?;
            }
        }
        Ok((moved, moved_nvme))
    }

    /// DDR5→NVMe demotion (host-only; no GPU parameters): assemble each
    /// victim's `SpilledHost` K/V halves into ONE immutable 32 KiB
    /// `[K ‖ V]` record, persist it with `write_once` under the planner-minted
    /// key, and turn both slots into [`PagedKvSlot::SpilledNvme`] (the host
    /// `Arc`s are released once the bytes are durable on NVMe). Mirrors
    /// `set_demoted(Nvme(key))` back to the planner per victim.
    ///
    /// Write-once contract: an `already exists` error means this exact
    /// generation was persisted before (idempotent replay after a restart)
    /// and is treated as success; any other error leaves the page `SpilledHost`
    /// with the planner still believing DDR5 (consistent, retryable).
    ///
    /// Returns the number of page pairs persisted.
    pub fn demote_pages_to_nvme(&mut self, victims: &[DemoteVictim]) -> Result<usize, String> {
        let Some(tier) = self.nvme.clone() else {
            if victims.is_empty() {
                return Ok(0);
            }
            return Err("demote_pages_to_nvme: the branch carries no NVMe tier context".into());
        };
        let block_b = tier.transport.block_bytes();
        let half_b = block_b / 2;
        let mut moved = 0usize;
        for (vi, v) in victims.iter().enumerate() {
            let Some(key) = v.key else {
                return Err(format!(
                    "demote_pages_to_nvme: victim (slot={}, page={}) carries no minted key",
                    v.slot, v.page
                ));
            };
            let (layer, p) = (v.slot as usize, v.page as usize);
            if layer >= self.kv_k_pages.len() || p >= self.kv_k_pages[layer].len() {
                continue;
            }
            let (host_k, host_v) =
                match (&self.kv_k_pages[layer][p], &self.kv_v_pages[layer][p]) {
                    (PagedKvSlot::SpilledHost(k), PagedKvSlot::SpilledHost(v)) => {
                        (Arc::clone(k), Arc::clone(v))
                    }
                    _ => continue, // stale victim: the slot moved on since planning
                };
            if half_b != host_k.len() * 2 || half_b != host_v.len() * 2 {
                return Err(format!(
                    "demote_pages_to_nvme: page (layer={layer}, p={p}) is {} B/half, tier expects {half_b} B",
                    host_k.len() * 2
                ));
            }
            let mut block = vec![0u8; block_b];
            u16_slice_into_le_bytes(&host_k, &mut block[..half_b]);
            u16_slice_into_le_bytes(&host_v, &mut block[half_b..]);
            let crc = kv_block_crc32(&block);
            match tier.transport.write_once(&key, &block) {
                Ok(()) => {}
                Err(e) if e.contains("already exists") => {}
                Err(e) => {
                    // V73 degrade: a transport write failure (quota, IO) leaves
                    // this page and the rest of the batch in DDR5 (their host
                    // `Arc`s are untouched), latches the planner off NVMe
                    // demotion, and reports success. A failing store must never
                    // abort generation — the DDR5 copy stays authoritative and
                    // the legacy DDR5-only path takes over.
                    tier.planner.disable_nvme_demotion();
                    eprintln!("askel: NVMe KV demotion degraded to DDR5-only ({e})");
                    for rest in &victims[vi..] {
                        let _ = tier.planner.set_demoted(
                            tier.branch_id,
                            rest.slot,
                            &[rest.page],
                            DemoteTarget::Ddr5,
                        );
                    }
                    return Ok(moved);
                }
            }
            let bref = Arc::new(NvmeBlockRef {
                key,
                crc32: crc,
                len: block_b,
            });
            self.kv_k_pages[layer][p] = PagedKvSlot::SpilledNvme(Arc::clone(&bref));
            self.kv_v_pages[layer][p] = PagedKvSlot::SpilledNvme(bref);
            tier.planner
                .set_demoted(tier.branch_id, v.slot, &[v.page], DemoteTarget::Nvme(key))
                .map_err(|e| {
                    format!("demote_pages_to_nvme planner sync(layer={layer}, p={p}): {e}")
                })?;
            moved += 1;
        }
        Ok(moved)
    }

    /// Persist warm-up tail pages at the end of prefill (V72): `Resident`
    /// victims are D2H'd once (batched, single sync) and converted to
    /// `SpilledHost`, then the whole set goes through
    /// [`demote_pages_to_nvme`](Self::demote_pages_to_nvme) (assemble +
    /// write-once + `set_demoted(Nvme)` reporting). The first decode steps
    /// then find these pages via prefetch staging instead of sync misses.
    ///
    /// `items` are `(slot, page, minted_key)` triples from
    /// [`GlobalKvPlanner::plan_warmup_persist`](crate::kv_block_planner::GlobalKvPlanner::plan_warmup_persist).
    /// Pages that are neither fully `Resident` nor fully `SpilledHost` are
    /// skipped (planner/engine async; the page keeps its current state).
    ///
    /// Returns the number of page pairs persisted.
    pub fn persist_warmup_pages(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'_>,
        kv_dim: usize,
        items: &[(u32, u32, BlockKey)],
    ) -> Result<usize, String> {
        let Some(tier) = self.nvme.clone() else {
            return Err("persist_warmup_pages: the branch carries no NVMe tier context".into());
        };
        let kv_elems = KV_PAGE_TOKENS * kv_dim;
        let bid = tier.branch_id;

        // Phase 1: batched D2H of the Resident victims (ONE sync point).
        struct PendingWu {
            slot: u32,
            page: u32,
            key: BlockKey,
            k_id: GpuSlabId,
            v_id: GpuSlabId,
            hk: Vec<u16>,
            hv: Vec<u16>,
        }
        let mut pending: Vec<PendingWu> = Vec::new();
        let mut victims: Vec<DemoteVictim> = Vec::new();
        for &(slot, page, key) in items {
            let (s, p) = (slot as usize, page as usize);
            if s >= self.kv_k_pages.len() || p >= self.kv_k_pages[s].len() {
                continue;
            }
            match (&self.kv_k_pages[s][p], &self.kv_v_pages[s][p]) {
                (PagedKvSlot::Resident(k_id), PagedKvSlot::Resident(v_id)) => {
                    let mut hk = vec![0u16; kv_elems];
                    let mut hv = vec![0u16; kv_elems];
                    ctx.copy_dtoh_async(&mut hk, pool.slab_ptr(*k_id), stream)
                        .map_err(|e| {
                            format!("persist_warmup_pages K(slot={slot}, p={page}): {e}")
                        })?;
                    ctx.copy_dtoh_async(&mut hv, pool.slab_ptr(*v_id), stream)
                        .map_err(|e| {
                            format!("persist_warmup_pages V(slot={slot}, p={page}): {e}")
                        })?;
                    pending.push(PendingWu {
                        slot,
                        page,
                        key,
                        k_id: *k_id,
                        v_id: *v_id,
                        hk,
                        hv,
                    });
                }
                (PagedKvSlot::SpilledHost(_), PagedKvSlot::SpilledHost(_)) => {
                    victims.push(DemoteVictim {
                        branch: bid,
                        slot,
                        page,
                        key: Some(key),
                    });
                }
                _ => continue, // mixed or absent: planner/engine async, skip
            }
        }
        if !pending.is_empty() {
            ctx.stream_sync(stream)?;
        }

        // Phase 2: turn the D2H'd pages into SpilledHost (releasing the slabs)
        // and let the shared NVMe assembler persist the whole set.
        for pw in pending {
            pool.release(pw.k_id);
            pool.release(pw.v_id);
            self.kv_k_pages[pw.slot as usize][pw.page as usize] =
                PagedKvSlot::SpilledHost(Arc::new(pw.hk));
            self.kv_v_pages[pw.slot as usize][pw.page as usize] =
                PagedKvSlot::SpilledHost(Arc::new(pw.hv));
            victims.push(DemoteVictim {
                branch: bid,
                slot: pw.slot,
                page: pw.page,
                key: Some(pw.key),
            });
        }
        self.demote_pages_to_nvme(&victims)
    }

    /// V73 degrade: read every `SpilledNvme` page pair back into DDR5
    /// (`SpilledHost`) and detach the tier, so the branch continues on the
    /// legacy DDR5-only path after a tier error. K and V share one `[K‖V]`
    /// block, so each pair is a single read. Returns `Err` only when a block is
    /// unreadable (corrupt or dead store): that data is regenerable via ledger
    /// replay (VISION.md), surfaced as a controlled fallback, never silent
    /// corruption. Idempotent on a branch with no tier (`Ok(0)`-style no-op).
    pub fn recover_nvme_to_ddr5(&mut self) -> Result<(), String> {
        let Some(tier) = self.nvme.clone() else {
            return Ok(());
        };
        let block_b = tier.transport.block_bytes();
        let half_b = block_b / 2;
        let mut buf = vec![0u8; block_b];
        for layer in 0..self.kv_k_pages.len() {
            for p in 0..self.kv_k_pages[layer].len() {
                let kref = match &self.kv_k_pages[layer][p] {
                    PagedKvSlot::SpilledNvme(r) => Arc::clone(r),
                    _ => continue,
                };
                tier.transport.read_into(&kref.key, &mut buf).map_err(|e| {
                    format!(
                        "NVMe tier degrade read-back (layer={layer}, p={p}, key={:?}): {e}; \
                         ledger replay required",
                        kref.key
                    )
                })?;
                let mut hk = vec![0u16; half_b / 2];
                let mut hv = vec![0u16; half_b / 2];
                u16_slice_from_le_bytes(&buf[..half_b], &mut hk);
                u16_slice_from_le_bytes(&buf[half_b..], &mut hv);
                self.kv_k_pages[layer][p] = PagedKvSlot::SpilledHost(Arc::new(hk));
                self.kv_v_pages[layer][p] = PagedKvSlot::SpilledHost(Arc::new(hv));
            }
        }
        self.nvme = None;
        Ok(())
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
        // V72: the child gets its OWN planner entry (unique id + reserved
        // fork-session namespace); sibling block sharing happens through the
        // cloned `Arc<NvmeBlockRef>` handles, whose keys carry the owner's
        // session. Residency is seeded from the cloned slot tables. A fork
        // of a tier-less branch stays tier-less; a registration failure
        // degrades the child to the legacy path (loudly: touching a
        // `SpilledNvme` slot without a ctx errors in `ensure_page_mutable_kv`).
        let nvme_child = self.nvme.as_ref().and_then(|tier| {
            let n_slots = self.kv_k_pages.len().max(1);
            let max_pages = self
                .kv_k_pages
                .iter()
                .map(|l| l.len())
                .max()
                .unwrap_or(1)
                .max(1);
            let child_id = tier
                .planner
                .register_fork(tier.branch_id, n_slots, max_pages)
                .ok()?;
            for (slot, k_pages) in self.kv_k_pages.iter().enumerate() {
                let states: Vec<(u32, PageState)> = k_pages
                    .iter()
                    .enumerate()
                    .map(|(p, k)| {
                        let st = match k {
                            PagedKvSlot::Resident(_) => PageState::Resident,
                            PagedKvSlot::SpilledHost(_) => PageState::Ddr5,
                            PagedKvSlot::SpilledNvme(bref) => PageState::Nvme(bref.key),
                        };
                        (p as u32, st)
                    })
                    .collect();
                tier.planner
                    .register_existing_states(child_id, slot as u32, &states)
                    .ok()?;
            }
            Some(NvmeTierCtx {
                transport: Arc::clone(&tier.transport),
                planner: Arc::clone(&tier.planner),
                branch_id: child_id,
            })
        });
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
            nvme: nvme_child,
            released: false,
        }
    }

    pub fn release(&mut self, pool: &mut GpuSlabPool<'_>) {
        if self.released {
            return;
        }
        self.released = true;
        // V72: drop this branch's planner entry (LRU + residency tables);
        // its NVMe blocks survive for sibling branches and are reclaimed by
        // the store's session age/quota sweep. Idempotent via `unregister`.
        if let Some(tier) = self.nvme.as_ref() {
            tier.planner.unregister_branch(tier.branch_id);
        }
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
            nvme_block: Option<Arc<NvmeBlockRef>>,
        }
        let n_kv = self.kv_k_pages.len();
        let mut pending_layers: Vec<Vec<PendingPage>> = Vec::with_capacity(n_kv);

        // NVMe tier: batch-read every `SpilledNvme` page-pair record up front
        // (ONE batched enter inside the store) and split it into parkable FP16
        // halves. Eager read-back keeps `ParkedKvPage` tier-agnostic here; the
        // lazy `nvme_block` park trailer lands with snapshot v2 (WI-7).
        let mut nvme_halves: HashMap<(usize, usize), (Arc<Vec<u16>>, Arc<Vec<u16>>)> =
            HashMap::new();
        {
            let mut want: Vec<(usize, usize, BlockKey)> = Vec::new();
            for layer in 0..n_kv {
                for p in 0..self.kv_k_pages[layer].len() {
                    let key = match (
                        &self.kv_k_pages[layer][p],
                        &self.kv_v_pages[layer][p],
                    ) {
                        (PagedKvSlot::SpilledNvme(kref), _) => Some(kref.key),
                        (_, PagedKvSlot::SpilledNvme(vref)) => Some(vref.key),
                        _ => None,
                    };
                    if let Some(key) = key {
                        want.push((layer, p, key));
                    }
                }
            }
            if !want.is_empty() {
                let nctx = self.nvme.clone().ok_or_else(|| {
                    format!(
                        "park_to_ddr5: {} SpilledNvme page(s) but the branch carries no NVMe tier context",
                        want.len()
                    )
                })?;
                let block_b = nctx.transport.block_bytes();
                if block_b == 0 || block_b % 4 != 0 {
                    return Err(format!(
                        "park_to_ddr5: degenerate NVMe block size {block_b} B"
                    ));
                }
                let half_b = block_b / 2;
                let keys: Vec<BlockKey> = want.iter().map(|&(_, _, k)| k).collect();
                let mut dsts: Vec<AlignedBuf> = want
                    .iter()
                    .map(|_| AlignedBuf::new())
                    .collect::<Result<_, String>>()?;
                nctx.transport
                    .read_batch(&keys, &mut dsts)
                    .map_err(|e| format!("park_to_ddr5 NVMe read_batch: {e}"))?;
                for ((layer, p, _), buf) in want.into_iter().zip(dsts.into_iter()) {
                    let mut k = vec![0u16; half_b / 2];
                    let mut v = vec![0u16; half_b / 2];
                    u16_slice_from_le_bytes(&buf[..half_b], &mut k);
                    u16_slice_from_le_bytes(&buf[half_b..2 * half_b], &mut v);
                    nvme_halves.insert((layer, p), (Arc::new(k), Arc::new(v)));
                }
            }
        }

        for layer in 0..n_kv {
            let n_pages = self.kv_k_pages[layer].len();
            let mut pl = Vec::with_capacity(n_pages);
            for p in 0..n_pages {
                let was_resident = self.kv_k_pages[layer][p].resident_id().is_some();
                // Record the NVMe origin handle so a tier-aware wake can
                // lazily re-install the page instead of re-uploading DDR5.
                let nvme_bref = match (&self.kv_k_pages[layer][p], &self.kv_v_pages[layer][p]) {
                    (PagedKvSlot::SpilledNvme(b), _) => Some(Arc::clone(b)),
                    (_, PagedKvSlot::SpilledNvme(b)) => Some(Arc::clone(b)),
                    _ => None,
                };
                let (k_opt, k_dl) = match &self.kv_k_pages[layer][p] {
                    PagedKvSlot::SpilledHost(arc) => (Some(Arc::clone(arc)), None),
                    PagedKvSlot::Resident(id) => {
                        let elems = pool.slab_byte_len(*id) / 2;
                        let mut buf = vec![0u16; elems];
                        ctx.copy_dtoh_async(&mut buf, pool.slab_ptr(*id), stream)?;
                        (None, Some(buf))
                    }
                    PagedKvSlot::SpilledNvme(_) => {
                        let (k, _) = nvme_halves.get(&(layer, p)).ok_or_else(|| {
                            format!("park_to_ddr5: missing pre-read NVMe halves (layer={layer}, p={p})")
                        })?;
                        (Some(Arc::clone(k)), None)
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
                    PagedKvSlot::SpilledNvme(_) => {
                        let (_, v) = nvme_halves.get(&(layer, p)).ok_or_else(|| {
                            format!("park_to_ddr5: missing pre-read NVMe halves (layer={layer}, p={p})")
                        })?;
                        (Some(Arc::clone(v)), None)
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
                    PagedKvSlot::SpilledNvme(_) => {
                        return Err(format!(
                            "park_to_ddr5: QSA idx page (layer={layer}, p={p}) on the NVMe tier — indexer pages must stay resident/DDR5"
                        ));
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
                    nvme_block: nvme_bref,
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
                        nvme_block: pp.nvme_block,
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
    ///
    /// V72: `tier` carries the branch's NVMe tier context. When `Some`, cold
    /// pages whose [`ParkedKvPage::nvme_block`] origin record survived the
    /// park are lazily re-installed as `SpilledNvme` (first-touch hydration
    /// via staging or a sync read) instead of `SpilledHost`, and the woken
    /// branch carries the context. The caller remains responsible for
    /// registering the branch with the planner (seed residency from the woken
    /// slot tables) before decode touches it.
    pub fn wake_from_ddr5<'ctx>(
        parked: &ParkedStageState,
        ctx: &'ctx CudaContext,
        stream: CUstream,
        pool: &mut GpuSlabPool<'ctx>,
        kv_vram_page_budget: usize,
        tier: Option<&NvmeTierCtx>,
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
                } else if let (Some(bref), Some(_)) = (&page.nvme_block, tier) {
                    // V72 lazy install: the page stays on the NVMe block tier;
                    // the first touch hydrates it (prefetch staging hit or
                    // sync read) instead of the wake re-uploading DDR5 bytes.
                    ks.push(PagedKvSlot::SpilledNvme(Arc::clone(bref)));
                    vs.push(PagedKvSlot::SpilledNvme(Arc::clone(bref)));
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
            // V72: carry the tier context when the caller supplied one; the
            // legacy wake path (`tier: None`) keeps the branch tier-agnostic.
            nvme: tier.cloned(),
            released: false,
        })
    }
}

// ===========================================================================
// Binary NVMe Hybrid-State Snapshot Container (`ASKLV24\0`)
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
                // V72: NVMe origin records ride the NVMEBLK1 trailer and are
                // re-attached after the stage payloads decode.
                nvme_block: None,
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

/// Collect every parked page's V72 NVMe block-tier origin record as
/// `(stage_idx, layer, page, block_ref)` triples. Stage indices: Single → 0;
/// Dual → 0/1; Tri → 0/1/2.
fn collect_nvme_block_records(
    parked: &ParkedHybridState,
    out: &mut Vec<(u8, usize, usize, NvmeBlockRef)>,
) {
    fn stage(
        s: &ParkedStageState,
        stage_idx: u8,
        out: &mut Vec<(u8, usize, usize, NvmeBlockRef)>,
    ) {
        for (li, layer) in s.kv_layers.iter().enumerate() {
            for (pi, page) in layer.iter().enumerate() {
                if let Some(bref) = &page.nvme_block {
                    out.push((stage_idx, li, pi, (**bref).clone()));
                }
            }
        }
    }
    match parked {
        ParkedHybridState::Single(s) => stage(s, 0, out),
        ParkedHybridState::Dual { stage0, stage1 } => {
            stage(stage0, 0, out);
            stage(stage1, 1, out);
        }
        ParkedHybridState::Tri {
            stage0,
            stage1,
            stage2,
        } => {
            stage(stage0, 0, out);
            stage(stage1, 1, out);
            stage(stage2, 2, out);
        }
    }
}

/// Encode the V72 `NVMEBLK1` trailer: magic + count + fixed 37-byte records
/// (stage u8, layer u32, page u32, session u64, kv_slot u32, page u32,
/// generation u32, crc32 u32, len u64), little-endian like the stage payloads.
fn encode_nvme_trailer(records: &[(u8, usize, usize, NvmeBlockRef)], out: &mut Vec<u8>) {
    out.extend_from_slice(b"NVMEBLK1");
    push_u32(out, records.len() as u32);
    for (stage_idx, li, pi, bref) in records {
        out.push(*stage_idx);
        push_u32(out, *li as u32);
        push_u32(out, *pi as u32);
        push_u64(out, bref.key.session);
        push_u32(out, bref.key.kv_slot);
        push_u32(out, bref.key.page);
        push_u32(out, bref.key.generation);
        push_u32(out, bref.crc32);
        push_u64(out, bref.len as u64);
    }
}

/// Borrow one stage of a [`ParkedHybridState`] by trailer stage index.
fn stage_mut_for<'a>(
    state: &'a mut ParkedHybridState,
    idx: u8,
) -> Option<&'a mut ParkedStageState> {
    match (idx, state) {
        (0, ParkedHybridState::Single(s)) => Some(s),
        (0, ParkedHybridState::Dual { stage0, .. }) => Some(stage0),
        (1, ParkedHybridState::Dual { stage1, .. }) => Some(stage1),
        (0, ParkedHybridState::Tri { stage0, .. }) => Some(stage0),
        (1, ParkedHybridState::Tri { stage1, .. }) => Some(stage1),
        (2, ParkedHybridState::Tri { stage2, .. }) => Some(stage2),
        _ => None,
    }
}

/// Serialize a DDR5 [`ParkedHybridState`] to NVMe inside a tamper-evident `"ASKLV24\0"` container
/// bound to `model_head4m_sha256`, `ledger_sha256`, and full `payload_sha256`.
///
/// V72: when any parked page carries an NVMe block-tier origin record, a
/// trailing `NVMEBLK1` section is appended and the container is written as
/// version 2. Snapshots without NVMe blocks stay version 1 — byte-identical
/// to the legacy format (the V72 tier-off fallback guarantee).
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
    let mut nvme_records: Vec<(u8, usize, usize, NvmeBlockRef)> = Vec::new();
    collect_nvme_block_records(parked, &mut nvme_records);
    if !nvme_records.is_empty() {
        encode_nvme_trailer(&nvme_records, &mut payload);
    }
    let version = if nvme_records.is_empty() {
        1
    } else {
        NVME_SNAPSHOT_VERSION
    };
    let payload_sha256 = sha256_bytes(&payload);
    let mut file_bytes = Vec::with_capacity(116 + payload.len());
    file_bytes.extend_from_slice(&NVME_SNAPSHOT_MAGIC);
    file_bytes.extend_from_slice(&version.to_le_bytes());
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

/// Load and strictly verify a `"ASKLV24\0"` NVMe snapshot against `expected_model_sha`,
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
            "invalid snapshot magic (expected ASKLV24\\0)".into(),
        ));
    }
    let ver = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if ver != 1 && ver != NVME_SNAPSHOT_VERSION {
        return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
            "unsupported snapshot version {ver} (expected 1 or {NVME_SNAPSHOT_VERSION})"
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
    // V72 NVMEBLK1 trailer: re-attach per-page NVMe block-tier origin records
    // (magic-driven like ROPEPOS1; absent on version-1 snapshots).
    if r.pos + 8 <= payload.len() && &payload[r.pos..r.pos + 8] == b"NVMEBLK1" {
        r.pos += 8;
        let count = r.read_u32()? as usize;
        for _ in 0..count {
            let stage_idx = r.read_u8()?;
            let li = r.read_u32()? as usize;
            let pi = r.read_u32()? as usize;
            let session = r.read_u64()?;
            let kv_slot = r.read_u32()?;
            let page = r.read_u32()?;
            let generation = r.read_u32()?;
            let crc32 = r.read_u32()?;
            let len = r.read_u64()? as usize;
            let st = stage_mut_for(&mut state, stage_idx).ok_or_else(|| {
                SnapshotError::SnapshotStaleOrCorrupt(format!(
                    "NVMEBLK1 record stage {stage_idx} outside the snapshot's stage count"
                ))
            })?;
            if li >= st.kv_layers.len() || pi >= st.kv_layers[li].len() {
                return Err(SnapshotError::SnapshotStaleOrCorrupt(format!(
                    "NVMEBLK1 record (stage={stage_idx}, layer={li}, page={pi}) outside the snapshot's page tables"
                )));
            }
            st.kv_layers[li][pi].nvme_block = Some(Arc::new(NvmeBlockRef {
                key: BlockKey {
                    session,
                    kv_slot,
                    page,
                    generation,
                },
                crc32,
                len,
            }));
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
    /// Legacy tier-agnostic wake: pages with an NVMe origin record come back
    /// as `SpilledHost` (their DDR5 bytes are already parked). Use
    /// [`wake_stage_from_ddr5_with_tier`](Self::wake_stage_from_ddr5_with_tier)
    /// for lazy NVMe re-install.
    pub fn wake_stage_from_ddr5(
        &self,
        parked: &ParkedStageState,
        pool: &mut GpuSlabPool<'ctx>,
    ) -> Result<HybridCowBranch, String> {
        self.wake_stage_from_ddr5_with_tier(parked, pool, None)
    }

    /// Wake a DDR5-parked single-GPU stage with a V72 NVMe tier context: cold
    /// pages whose `ParkedKvPage.nvme_block` origin record survived the park
    /// are lazily re-installed as `SpilledNvme` (first-touch hydration) and
    /// the woken branch carries the context. The caller must register the
    /// branch with the planner (seed residency from the woken slot tables via
    /// `register_existing_states`) before decode touches it.
    pub fn wake_stage_from_ddr5_with_tier(
        &self,
        parked: &ParkedStageState,
        pool: &mut GpuSlabPool<'ctx>,
        tier: Option<&NvmeTierCtx>,
    ) -> Result<HybridCowBranch, String> {
        self.ctx.set_current()?;
        HybridCowBranch::wake_from_ddr5(
            parked,
            self.ctx,
            self.stream.stream,
            pool,
            self.kv_vram_page_budget,
            tier,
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
                    nvme_block: None,
                },
                ParkedKvPage {
                    k: Arc::new(vec![0x4200u16; 16]),
                    v: Arc::new(vec![0x4400u16; 16]),
                    idx_pooled_k: Arc::new(vec![0x3a00u16; 4]),
                    last_used: 3,
                    was_resident: false,
                    nvme_block: None,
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
            "askel-v24-snap-test-{}.snap",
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

    // -- WI-5: NVMe KV tier integration (host-only paths; GPU-gated paths are
    //    covered by the V72 gate run) --------------------------------------

    #[cfg(unix)]
    fn wi5_kv_elems() -> usize {
        KV_PAGE_TOKENS * 512 // kv_dim 512 -> 8192 u16 = 16 KiB per half
    }

    /// Structural (GPU-free) single-slot branch whose pages are all
    /// `SpilledHost`, for driving the host-only NVMe demotion path.
    #[cfg(unix)]
    fn wi5_branch(tier: Option<NvmeTierCtx>, pages: Vec<(Vec<u16>, Vec<u16>)>) -> HybridCowBranch {
        let n = pages.len();
        HybridCowBranch {
            tokens_committed: 0,
            rope_pos: 0,
            mtp_kv_len: 0,
            token_history: Vec::new(),
            ssm_state_slabs: Vec::new(),
            ssm_conv_slabs: Vec::new(),
            ple_conv_slab: GpuSlabId(0),
            kv_k_pages: vec![pages
                .iter()
                .map(|(k, _)| PagedKvSlot::SpilledHost(Arc::new(k.clone())))
                .collect()],
            kv_v_pages: vec![pages
                .iter()
                .map(|(_, v)| PagedKvSlot::SpilledHost(Arc::new(v.clone())))
                .collect()],
            idx_raw_tail_slabs: Vec::new(),
            idx_pooled_k_pages: vec![vec![
                PagedKvSlot::SpilledHost(Arc::new(vec![0u16; QSA_BLOCKS_PER_PAGE * 128]));
                n
            ]],
            kv_page_last_used: vec![vec![0; n]],
            nvme: tier,
            released: false,
        }
    }

    #[cfg(unix)]
    #[test]
    fn demote_pages_to_nvme_roundtrip_writeonce_and_planner_sync() {
        use askel_runtime::kv_nvme::{NvmeKvBlockStore, NvmeStoreConfig};
        use crate::kv_block_planner::{PageState, PlannerConfig};

        let dir =
            std::env::temp_dir().join(format!("askel-wi5-roundtrip-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Arc::new(
            NvmeKvBlockStore::open(&dir, "wi5-model", "wi5-ledger", NvmeStoreConfig::default())
                .expect("open store"),
        );
        let transport: Arc<dyn KvBlockTransport> = store.clone();
        let planner = Arc::new(GlobalKvPlanner::new(
            Arc::clone(&transport),
            PlannerConfig::default(),
        ));
        planner.register_branch(7, 42, 1, 4).expect("register");

        let kv_elems = wi5_kv_elems();
        let k0: Vec<u16> = (0..kv_elems as u32)
            .map(|i| (i.wrapping_mul(37) % 0x8000) as u16)
            .collect();
        let v0: Vec<u16> = (0..kv_elems as u32)
            .map(|i| (i.wrapping_mul(91) % 0x8000) as u16)
            .collect();
        let mut branch = wi5_branch(
            Some(NvmeTierCtx {
                transport: Arc::clone(&transport),
                planner: Arc::clone(&planner),
                branch_id: 7,
            }),
            vec![(k0.clone(), v0.clone())],
        );
        planner
            .register_existing_states(7, 0, &[(0, PageState::Ddr5)])
            .expect("seed state");
        let key0 = planner.bump_generation(7, 0, 0).expect("mint");
        assert_eq!(key0.generation, 1);

        let moved = branch
            .demote_pages_to_nvme(&[DemoteVictim {
                branch: 7,
                slot: 0,
                page: 0,
                key: Some(key0),
            }])
            .expect("demote");
        assert_eq!(moved, 1);

        // Slots moved to the NVMe tier with an honest crc + length.
        let bref = match &branch.kv_k_pages[0][0] {
            PagedKvSlot::SpilledNvme(b) => Arc::clone(b),
            other => panic!("expected SpilledNvme, got {other:?}"),
        };
        assert_eq!(bref.key, key0);
        assert_eq!(bref.len, 32 * 1024);
        assert!(matches!(
            branch.kv_v_pages[0][0],
            PagedKvSlot::SpilledNvme(_)
        ));

        // Bytes round-trip through the store as ONE `[K ‖ V]` record.
        let mut block = vec![0u8; 32 * 1024];
        store.read_into(&key0, &mut block).expect("read back");
        let mut expect = vec![0u8; 32 * 1024];
        u16_slice_into_le_bytes(&k0, &mut expect[..16 * 1024]);
        u16_slice_into_le_bytes(&v0, &mut expect[16 * 1024..]);
        assert_eq!(block, expect);
        assert_eq!(bref.crc32, kv_block_crc32(&expect));
        assert_eq!(store.used_bytes(), 32 * 1024);

        // The planner mirrors the transition.
        assert_eq!(
            planner.resolve(7, 0, &[0]).expect("resolve")[0],
            PageState::Nvme(key0)
        );
        let stats = planner.stats();
        assert_eq!(stats.nvme_pages, 1);
        assert_eq!(stats.ddr5_page_pairs, 0);

        // Write-once + stale-victim semantics: re-running the same victim is
        // skipped (the slot is no longer DDR5), and a victim without a minted
        // key is rejected outright.
        assert_eq!(
            branch
                .demote_pages_to_nvme(&[DemoteVictim {
                    branch: 7,
                    slot: 0,
                    page: 0,
                    key: Some(key0),
                }])
                .expect("stale skip"),
            0
        );
        assert!(branch
            .demote_pages_to_nvme(&[DemoteVictim {
                branch: 7,
                slot: 0,
                page: 0,
                key: None,
            }])
            .is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn nvme_quota_exhaustion_degrades_to_ddr5_and_recovers() {
        use askel_runtime::kv_nvme::{NvmeKvBlockStore, NvmeStoreConfig};
        use crate::kv_block_planner::{PageState, PlannerConfig};

        let dir =
            std::env::temp_dir().join(format!("askel-wi5-quota-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // Quota fits exactly ONE 32 KiB block: the second demote write must fail.
        let store = Arc::new(
            NvmeKvBlockStore::open(
                &dir,
                "q-model",
                "q-ledger",
                NvmeStoreConfig { quota_bytes: 32 * 1024, ..Default::default() },
            )
            .expect("open store"),
        );
        let transport: Arc<dyn KvBlockTransport> = store.clone();
        let planner =
            Arc::new(GlobalKvPlanner::new(Arc::clone(&transport), PlannerConfig::default()));
        planner.register_branch(7, 42, 1, 4).expect("register");

        let kv_elems = wi5_kv_elems();
        let mk = |seed: u32| -> Vec<u16> {
            (0..kv_elems as u32).map(|i| (i.wrapping_mul(seed) % 0x8000) as u16).collect()
        };
        let (k0, v0, k1, v1) = (mk(37), mk(91), mk(53), mk(77));
        let mut branch = wi5_branch(
            Some(NvmeTierCtx {
                transport: Arc::clone(&transport),
                planner: Arc::clone(&planner),
                branch_id: 7,
            }),
            vec![(k0.clone(), v0.clone()), (k1.clone(), v1.clone())],
        );
        planner
            .register_existing_states(7, 0, &[(0, PageState::Ddr5), (1, PageState::Ddr5)])
            .expect("seed");
        let key0 = planner.bump_generation(7, 0, 0).expect("mint0");
        let key1 = planner.bump_generation(7, 0, 1).expect("mint1");

        // Demote both: page 0 fits the quota, page 1 hits it. The batch must NOT
        // abort — page 1 stays DDR5 and the planner latches off NVMe demotion.
        let moved = branch
            .demote_pages_to_nvme(&[
                DemoteVictim { branch: 7, slot: 0, page: 0, key: Some(key0) },
                DemoteVictim { branch: 7, slot: 0, page: 1, key: Some(key1) },
            ])
            .expect("quota degrade must not abort generation");
        assert_eq!(moved, 1, "only the first block persisted");
        assert!(matches!(branch.kv_k_pages[0][0], PagedKvSlot::SpilledNvme(_)));
        assert!(
            matches!(branch.kv_k_pages[0][1], PagedKvSlot::SpilledHost(_)),
            "page 1 stayed DDR5"
        );
        assert!(matches!(branch.kv_v_pages[0][1], PagedKvSlot::SpilledHost(_)));
        assert!(planner.nvme_demotion_disabled(), "planner latched off NVMe demotion");
        assert_eq!(planner.resolve(7, 0, &[1]).expect("resolve")[0], PageState::Ddr5);

    // recover_nvme_to_ddr5 reads page 0 back into DDR5 and detaches the tier.
    branch.recover_nvme_to_ddr5().expect("recover");
    assert!(branch.nvme.is_none(), "tier detached");
    match &branch.kv_k_pages[0][0] {
        PagedKvSlot::SpilledHost(h) => assert_eq!(h.as_slice(), k0.as_slice(), "page 0 K intact"),
        other => panic!("expected SpilledHost, got {other:?}"),
    }
    match &branch.kv_v_pages[0][0] {
        PagedKvSlot::SpilledHost(h) => assert_eq!(h.as_slice(), v0.as_slice(), "page 0 V intact"),
        other => panic!("expected SpilledHost, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&dir);
    }

    /// V74: the planner registers grown pages `Absent`, so without the
    /// branch-state sync an engine path that never spills can demote nothing
    /// and the tier stays inert (V72 Gate-2 run 1: manifest-only store). This
    /// drives the exact contract the prefill/decode call sites rely on: the
    /// sync publishes the branch's true states, after which the DDR5
    /// high-water selects victims and the demotion writes real blocks.
    #[cfg(unix)]
    #[test]
    fn sync_planner_pages_engages_budget_demotion() {
        use askel_runtime::kv_nvme::{NvmeKvBlockStore, NvmeStoreConfig};
        use crate::kv_block_planner::PlannerConfig;

        let dir = std::env::temp_dir().join(format!("askel-v74-sync-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Arc::new(
            NvmeKvBlockStore::open(&dir, "v74-model", "v74-ledger", NvmeStoreConfig::default())
                .expect("open store"),
        );
        let transport: Arc<dyn KvBlockTransport> = store.clone();
        let planner = Arc::new(GlobalKvPlanner::new(
            Arc::clone(&transport),
            PlannerConfig {
                ddr5_high_water_pages: 1,
                ..PlannerConfig::default()
            },
        ));
        planner.register_branch(7, 42, 1, 4).expect("register");

        let kv_elems = wi5_kv_elems();
        let pages: Vec<(Vec<u16>, Vec<u16>)> = (0..4u32)
            .map(|p| {
                let k: Vec<u16> = (0..kv_elems as u32)
                    .map(|i| (i.wrapping_mul(37 + p) % 0x8000) as u16)
                    .collect();
                let v: Vec<u16> = (0..kv_elems as u32)
                    .map(|i| (i.wrapping_mul(91 - p) % 0x8000) as u16)
                    .collect();
                (k, v)
            })
            .collect();
        let tier = NvmeTierCtx {
            transport: Arc::clone(&transport),
            planner: Arc::clone(&planner),
            branch_id: 7,
        };
        let mut branch = wi5_branch(Some(tier.clone()), pages);

        // Grown pages are `Absent`: nothing is eligible, nothing demotes.
        planner.grow_branch(7, 1, 4).expect("grow");
        assert_eq!(planner.stats().ddr5_page_pairs, 0);
        assert_eq!(
            planner.plan_demotions().expect("plan cold").nvme_victims.len(),
            0
        );

        // The sync publishes the branch's states; the high-water now selects
        // the oldest `4 - 1 = 3` pages as NVMe victims.
        branch.sync_planner_slot(&tier, 0).expect("sync");
        assert_eq!(planner.stats().ddr5_page_pairs, 4);
        let plan = planner.plan_demotions().expect("plan warm");
        let victims: Vec<u32> = plan.nvme_victims.iter().map(|v| v.page).collect();
        assert_eq!(victims, vec![0, 1, 2]);

        // Executing the plan writes real blocks and mirrors the transition.
        let moved = branch
            .demote_pages_to_nvme(&plan.nvme_victims)
            .expect("demote");
        assert_eq!(moved, 3);
        assert_eq!(store.used_bytes(), 3 * 32 * 1024);
        let st = planner.stats();
        assert_eq!(st.nvme_pages, 3);
        assert_eq!(st.ddr5_page_pairs, 1);
        // Re-planning is bounded by the high-water.
        assert_eq!(
            planner
                .plan_demotions()
                .expect("plan again")
                .nvme_victims
                .len(),
            0
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn nvme_demotion_isolates_branches_by_session_and_generation() {
        use askel_runtime::kv_nvme::{NvmeKvBlockStore, NvmeStoreConfig};
        use crate::kv_block_planner::{PageState, PlannerConfig};

        let dir = std::env::temp_dir().join(format!("askel-wi5-siblings-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Arc::new(
            NvmeKvBlockStore::open(&dir, "wi5-model", "wi5-ledger", NvmeStoreConfig::default())
                .expect("open store"),
        );
        let transport: Arc<dyn KvBlockTransport> = store.clone();
        let planner = Arc::new(GlobalKvPlanner::new(
            Arc::clone(&transport),
            PlannerConfig::default(),
        ));
        // Each planner branch owns a unique session: a forked child's re-spill
        // can never collide with the parent's write-once keys.
        planner.register_branch(11, 100, 1, 4).expect("register P");
        planner.register_branch(12, 200, 1, 4).expect("register A");

        let kv_elems = wi5_kv_elems();
        let k_p: Vec<u16> = (0..kv_elems as u32).map(|i| (i % 0x7FFF) as u16).collect();
        let v_p: Vec<u16> = vec![0x1234; kv_elems];
        let k_a: Vec<u16> = (0..kv_elems as u32)
            .map(|i| (i.wrapping_add(7) % 0x7FFF) as u16)
            .collect();
        let v_a: Vec<u16> = vec![0x5678; kv_elems];
        let mut branch_p = wi5_branch(
            Some(NvmeTierCtx {
                transport: Arc::clone(&transport),
                planner: Arc::clone(&planner),
                branch_id: 11,
            }),
            vec![(k_p.clone(), v_p.clone())],
        );
        let mut branch_a = wi5_branch(
            Some(NvmeTierCtx {
                transport: Arc::clone(&transport),
                planner: Arc::clone(&planner),
                branch_id: 12,
            }),
            vec![(k_a.clone(), v_a.clone())],
        );
        planner
            .register_existing_states(11, 0, &[(0, PageState::Ddr5)])
            .expect("seed P");
        planner
            .register_existing_states(12, 0, &[(0, PageState::Ddr5)])
            .expect("seed A");

        let key_p = planner.bump_generation(11, 0, 0).expect("mint P");
        assert_eq!(
            branch_p
                .demote_pages_to_nvme(&[DemoteVictim {
                    branch: 11,
                    slot: 0,
                    page: 0,
                    key: Some(key_p),
                }])
                .expect("demote P"),
            1
        );
        let key_a = planner.bump_generation(12, 0, 0).expect("mint A");
        assert_eq!(key_a.session, 200);
        assert_ne!(key_a, key_p);
        assert_eq!(
            branch_a
                .demote_pages_to_nvme(&[DemoteVictim {
                    branch: 12,
                    slot: 0,
                    page: 0,
                    key: Some(key_a),
                }])
                .expect("demote A"),
            1
        );

        // Both write-once records coexist; each branch's planner state names
        // its own key.
        let mut block_p = vec![0u8; 32 * 1024];
        let mut block_a = vec![0u8; 32 * 1024];
        store.read_into(&key_p, &mut block_p).expect("read P");
        store.read_into(&key_a, &mut block_a).expect("read A");
        let mut expect_p = vec![0u8; 32 * 1024];
        u16_slice_into_le_bytes(&k_p, &mut expect_p[..16 * 1024]);
        u16_slice_into_le_bytes(&v_p, &mut expect_p[16 * 1024..]);
        let mut expect_a = vec![0u8; 32 * 1024];
        u16_slice_into_le_bytes(&k_a, &mut expect_a[..16 * 1024]);
        u16_slice_into_le_bytes(&v_a, &mut expect_a[16 * 1024..]);
        assert_eq!(block_p, expect_p);
        assert_eq!(block_a, expect_a);
        assert_ne!(block_p, block_a);
        assert_eq!(
            planner.resolve(11, 0, &[0]).expect("resolve P")[0],
            PageState::Nvme(key_p)
        );
        assert_eq!(
            planner.resolve(12, 0, &[0]).expect("resolve A")[0],
            PageState::Nvme(key_a)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvme_snapshot_roundtrip_tri_stage() {
        let tmp = std::env::temp_dir().join(format!(
            "askel-v34-tri-snap-test-{}.snap",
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

    #[test]
    fn snapshot_v1_v2_matrix_and_nvmeblk_trailer() {
        let model_sha = sha256_bytes(b"wi7-model");
        let ledger_sha = sha256_bytes(b"wi7-ledger");
        let tmp_v1 = std::env::temp_dir().join(format!("askel-wi7-v1-{}.snap", std::process::id()));
        let tmp_v2 = std::env::temp_dir().join(format!("askel-wi7-v2-{}.snap", std::process::id()));
        let tmp_v3 = std::env::temp_dir().join(format!("askel-wi7-v3-{}.snap", std::process::id()));

        // 1. Tier-off sample round-trips as VERSION 1 (legacy byte format).
        let orig = sample_parked_dual();
        save_parked_to_nvme(&orig, &tmp_v1, model_sha, ledger_sha).unwrap();
        let raw = fs::read(&tmp_v1).unwrap();
        assert_eq!(u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]), 1);
        let loaded = load_parked_from_nvme(&tmp_v1, model_sha, ledger_sha).unwrap();
        assert_eq!(loaded.tokens_committed(), 42);
        if let ParkedHybridState::Dual { stage0, stage1 } = loaded {
            assert!(stage0.kv_layers[0][0].nvme_block.is_none());
            assert!(stage1.kv_layers[0][1].nvme_block.is_none());
        } else {
            panic!("expected Dual");
        }

        // 2. Origin records on two pages of two stages → VERSION 2 + trailer.
        let ParkedHybridState::Dual {
            mut stage0,
            mut stage1,
        } = sample_parked_dual()
        else {
            unreachable!()
        };
        stage0.kv_layers[0][0].nvme_block = Some(Arc::new(NvmeBlockRef {
            key: BlockKey {
                session: 0xAA,
                kv_slot: 0,
                page: 0,
                generation: 3,
            },
            crc32: 0xDEAD_BEEF,
            len: 32 * 1024,
        }));
        stage1.kv_layers[0][1].nvme_block = Some(Arc::new(NvmeBlockRef {
            key: BlockKey {
                session: 0xBB,
                kv_slot: 1,
                page: 7,
                generation: 1,
            },
            crc32: 0x1234_5678,
            len: 32 * 1024,
        }));
        let orig2 = ParkedHybridState::Dual { stage0, stage1 };
        save_parked_to_nvme(&orig2, &tmp_v2, model_sha, ledger_sha).unwrap();
        let raw2 = fs::read(&tmp_v2).unwrap();
        assert_eq!(u32::from_le_bytes([raw2[8], raw2[9], raw2[10], raw2[11]]), 2);
        assert!(raw2.windows(8).any(|w| w == b"NVMEBLK1"));
        let loaded2 = load_parked_from_nvme(&tmp_v2, model_sha, ledger_sha).unwrap();
        if let ParkedHybridState::Dual { stage0, stage1 } = loaded2 {
            let b0 = stage0.kv_layers[0][0]
                .nvme_block
                .as_ref()
                .expect("stage0 trailer record")
                .clone();
            assert_eq!(
                b0.key,
                BlockKey {
                    session: 0xAA,
                    kv_slot: 0,
                    page: 0,
                    generation: 3
                }
            );
            assert_eq!(b0.crc32, 0xDEAD_BEEF);
            assert_eq!(b0.len, 32 * 1024);
            assert!(stage0.kv_layers[0][1].nvme_block.is_none());
            let b1 = stage1.kv_layers[0][1]
                .nvme_block
                .as_ref()
                .expect("stage1 trailer record")
                .clone();
            assert_eq!(b1.key.session, 0xBB);
            assert_eq!(b1.key.page, 7);
            assert!(stage1.kv_layers[0][0].nvme_block.is_none());
        } else {
            panic!("expected Dual");
        }

        // 3. One flipped byte inside the trailer → payload sha rejection.
        let mut bad = raw2.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        fs::write(&tmp_v2, &bad).unwrap();
        assert!(matches!(
            load_parked_from_nvme(&tmp_v2, model_sha, ledger_sha),
            Err(SnapshotError::SnapshotStaleOrCorrupt(_))
        ));

        // 4. Unsupported version 3 → rejected at the header check.
        let mut bad3 = raw2.clone();
        bad3[8] = 3;
        fs::write(&tmp_v3, &bad3).unwrap();
        assert!(matches!(
            load_parked_from_nvme(&tmp_v3, model_sha, ledger_sha),
            Err(SnapshotError::SnapshotStaleOrCorrupt(_))
        ));

        let _ = fs::remove_file(&tmp_v1);
        let _ = fs::remove_file(&tmp_v2);
        let _ = fs::remove_file(&tmp_v3);
    }
}

