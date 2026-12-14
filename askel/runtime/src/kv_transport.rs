//! KV block transport seam for the MFlashKV-inspired NVMe KV tier (Stage 1).
//!
//! A "block" is one paged KV page-pair: 16 tokens × `kv_dim` FP16 K plus V =
//! 32 KiB, matching `paged_kv::KV_PAGE_TOKENS` and the engine's per-layer
//! page geometry. Blocks are **write-once and immutable**, keyed by
//! [`BlockKey`]; a CoW mutation of a shared spilled page re-spills under a
//! bumped `generation`, so siblings keep the old block valid and stale
//! generations are never looked up (the O(1) generation-counter
//! invalidation from the MFlashKV design, arXiv 2612.09588).
//!
//! The trait is the single seam a transport lives behind: Stage 1 ships an
//! io_uring implementation (`kv_nvme::NvmeKvBlockStore`), and a future
//! Stage-2 GPU-driven transport (MiniMax MFlashKV IoLink) slots in here
//! without the planner noticing.
//!
//! Durability posture: KV blocks are a regenerable cache (VISION.md ledger
//! contract — snapshots are keyed by `(model_sha256, ledger_sha256)` with
//! ledger-replay fallback), so implementations skip hot-path `fsync` and
//! verify a per-block CRC on read; a torn or corrupt block is a miss, never
//! silent corruption.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::time::Duration;

/// One paged KV page-pair: K (16 KiB) + V (16 KiB), 16 tokens × 512 dims FP16.
pub const KV_BLOCK_BYTES: usize = 32 * 1024;
/// O_DIRECT alignment contract (buffer start, length, and file offset).
pub const KV_BLOCK_ALIGN: usize = 4096;

/// CRC32 (zlib polynomial — same semantics as `sigil.rs`), table-driven.
/// Transport-verified on every block read; the engine also stamps it into
/// `NvmeBlockRef` when it persists a demoted page.
pub fn kv_block_crc32(data: &[u8]) -> u32 {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    });
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

/// Immutable block identity. `session` is unique per (process, engine stage,
/// branch-generation epoch); `kv_slot` is 0..=12 (12 QSA trunk layers + MTP);
/// `generation` bumps on CoW re-spill of a mutated page.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct BlockKey {
    pub session: u64,
    pub kv_slot: u32,
    pub page: u32,
    pub generation: u32,
}

/// I/O facts about a transport. Residency facts (staging hits, sync misses,
/// demotions, quota-floor steps) belong to the engine-side planner's stats,
/// not here.
#[derive(Debug, Default, Clone, Copy)]
pub struct TransportStats {
    pub reads: u64,
    pub read_bytes: u64,
    pub writes: u64,
    pub write_bytes: u64,
    /// Cumulative wall time of synchronous read calls (`read_into`/`read_batch`).
    pub sync_stall_us: u64,
    /// Blocks submitted through `prefetch_submit`.
    pub prefetch_issued: u64,
    /// Blocks reaped into staging by `prefetch_poll`.
    pub prefetch_completed: u64,
    pub errors: u64,
    pub sqes: u64,
    pub cqes: u64,
}

/// A `KV_BLOCK_BYTES` buffer aligned to `KV_BLOCK_ALIGN`, safe for O_DIRECT.
/// `std::alloc` honors the layout's alignment (posix_memalign on Linux),
/// unlike `cuMemHostAlloc`-backed pinned buffers which carry no guarantee.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl AlignedBuf {
    pub fn new() -> Result<Self, String> {
        let layout = Layout::from_size_align(KV_BLOCK_BYTES, KV_BLOCK_ALIGN)
            .map_err(|e| format!("kv block layout: {e}"))?;
        // SAFETY: layout size/align are valid constants; a null result is checked.
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw).ok_or("aligned allocation failed")?;
        Ok(Self { ptr, layout })
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: the allocation is KV_BLOCK_BYTES bytes and live for `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), KV_BLOCK_BYTES) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as `as_slice`, mutably.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), KV_BLOCK_BYTES) }
    }

    pub fn alignment_ok(&self) -> bool {
        self.ptr.as_ptr() as usize % KV_BLOCK_ALIGN == 0
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: pointer/layout came from the matching `alloc`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

// SAFETY: `AlignedBuf` exclusively owns its heap allocation (allocated and
// deallocated by the same instance); the pointer is never aliased, cloned
// into another owner, or shared across threads while live. The KV store only
// touches staging buffers under its `Mutex`, so transferring ownership across
// threads is sound.
unsafe impl Send for AlignedBuf {}

impl Clone for AlignedBuf {
    fn clone(&self) -> Self {
        let mut copy = Self::new().expect("aligned allocation failed");
        copy.as_mut_slice().copy_from_slice(self.as_slice());
        copy
    }
}

impl std::ops::Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl std::fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AlignedBuf({KV_BLOCK_BYTES} B @ {:p})", self.ptr.as_ptr())
    }
}

/// A block reaped from prefetch staging into a caller-owned buffer.
#[derive(Debug)]
pub struct StagedBlock {
    pub key: BlockKey,
    pub buf: AlignedBuf,
    /// CRC32 (zlib polynomial) verified by the transport before staging.
    pub crc32: u32,
}

/// Opaque handle to a persisted block, held by the engine's third tier
/// (`PagedKvSlot::SpilledNvme`). `Arc`-refcounted for O(1) CoW fork sharing,
/// exactly like the DDR5 `SpilledHost(Arc<Vec<u16>>)` arm: the bytes are
/// immutable on disk until the session file is dropped, and a CoW mutation
/// re-spills under a bumped `generation` instead of overwriting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvmeBlockRef {
    pub key: BlockKey,
    pub crc32: u32,
    pub len: usize,
}

/// Block-storage transport. Implementations must be `Send + Sync`; the store
/// keeps its io_uring ring behind interior mutability, so decode stays
/// single-threaded per stage while the planner holds an `Arc`.
///
/// Buffer lifetimes: `read_into`/`read_batch` block until every CQE is reaped,
/// so caller buffers may be stack/heap locals. `prefetch_submit` destinations
/// are implementation-owned staging slots — callers never pass buffers.
pub trait KvBlockTransport: Send + Sync {
    fn block_bytes(&self) -> usize;

    /// Synchronous single-block read; `dst.len()` must be `block_bytes()`.
    /// A corrupt/missing block is an `Err`, never partial data.
    fn read_into(&self, key: &BlockKey, dst: &mut [u8]) -> Result<(), String>;

    /// Synchronous batched read (one `io_uring_enter`, QD > 1), order-preserved.
    fn read_batch(&self, keys: &[BlockKey], dsts: &mut [AlignedBuf]) -> Result<(), String>;

    /// Submit an async batch read into internal staging; non-blocking.
    /// Returns how many blocks were accepted (0 when staging is full — the
    /// planner then treats the step as unprefetched).
    fn prefetch_submit(&self, keys: &[BlockKey]) -> Result<usize, String>;

    /// Reap completions into staging. Non-blocking peek first; a brief wait
    /// only when completions are outstanding. Returns blocks newly staged.
    fn prefetch_poll(&self) -> Result<usize, String>;

    /// Consume a staged block by key (None = not staged or already consumed).
    /// The returned buffer is the staging slot's storage, moved out.
    fn take_staged(&self, key: &BlockKey) -> Option<StagedBlock>;

    /// Write-once persist. `Err` when the key already exists (callers treat
    /// AlreadyExists as success for idempotent replays) or on quota overrun.
    fn write_once(&self, key: &BlockKey, src: &[u8]) -> Result<(), String>;

    fn contains(&self, key: &BlockKey) -> bool;

    /// Teardown: unlink a session's payload and index files.
    fn drop_session(&self, session: u64) -> Result<(), String>;

    /// Capacity hygiene: drop sessions untouched for longer than `max_age`
    /// and no branch has registered since open. Returns sessions removed.
    fn sweep_sessions_older_than(&self, max_age: Duration) -> Result<usize, String>;

    fn stats(&self) -> TransportStats;

    /// Join background writers / persist pending metadata. Called at shutdown.
    fn flush(&self);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buf_is_4k_aligned_and_clones_faithfully() {
        let mut a = AlignedBuf::new().expect("alloc");
        assert!(a.alignment_ok());
        assert_eq!(a.len(), KV_BLOCK_BYTES);
        for (i, b) in a.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) & 0xFF) as u8;
        }
        let b = a.clone();
        assert_eq!(a.as_slice(), b.as_slice());
        assert!(b.alignment_ok());
    }

    #[test]
    fn block_key_orders_deterministically() {
        let k = |s: u64, l: u32, p: u32, g: u32| BlockKey { session: s, kv_slot: l, page: p, generation: g };
        assert!(k(1, 0, 0, 0) < k(1, 0, 0, 1));
        assert!(k(1, 0, 0, 9) < k(1, 1, 0, 0));
        assert!(k(1, 9, 9, 9) < k(2, 0, 0, 0));
    }

    #[test]
    fn stats_default_zero() {
        let s = TransportStats::default();
        assert_eq!(s.reads + s.writes + s.errors + s.sqes + s.cqes, 0);
    }
}