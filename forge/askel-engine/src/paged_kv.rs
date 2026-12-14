//! Lazy Paged Tiered `FP16` KV + Live `QSA` Top-2048 Sparse Indexer (`V21`).
//!
//! Architecture & honest context boundaries:
//! - `Qwen3.8-Flash-Next` (`125B`) has `36` Gated-Delta-Net SSM layers (`108 MiB` constant state)
//!   and `12` QSA full-attention layers (`2` KV heads × `256` head_dim = `512` KV dims/layer).
//! - Native trained context length is `262,144` tokens (`16,384` × `16`-token pages).
//! - The lazy paged directory scales cleanly up to `1,048,576` tokens (`65,536` pages, `262,144`
//!   4-token QSA blocks) with `O(1)` CoW page refcounting and optional GDDR7 <-> DDR5 cold spill.
//!   (Long-range semantic quality beyond the native `262,144` window depends on YaRN RoPE scaling
//!   and is NOT claimed to be verified by live `1M`-token prefill.)

use std::cmp::Ordering;
use std::sync::Arc;

use askel_runtime::kv_transport::NvmeBlockRef;

use crate::engine::{GpuSlabId, GpuSlabPool};

/// Number of tokens stored per lazy `FP16` KV page (`16` tokens = `16 KiB` K + `16 KiB` V/layer).
pub const KV_PAGE_TOKENS: usize = 16;
/// QSA indexer pooling factor (`4` tokens -> `1` pooled block, `4` pooled blocks per `16`-token page).
pub const QSA_POOL_RATIO: usize = 4;
/// Number of pooled QSA blocks stored per `16`-token indexer page (`1 KiB` FP16/layer).
pub const QSA_BLOCKS_PER_PAGE: usize = KV_PAGE_TOKENS / QSA_POOL_RATIO;
/// Native trained context window of `Qwen3.8-Flash-Next` (`262,144` tokens).
pub const NATIVE_MAX_CTX: usize = 262_144;
/// Architectural maximum context supported by the paged KV + QSA directory (`1,048,576` tokens).
pub const ARCH_MAX_CTX: usize = 1_048_576;
/// Number of `16`-token pages in the native `262,144`-token window (`16,384`).
pub const NATIVE_MAX_PAGES: usize = NATIVE_MAX_CTX / KV_PAGE_TOKENS;
/// Number of `16`-token pages in the architectural `1,048,576`-token window (`65,536`).
pub const ARCH_MAX_PAGES: usize = ARCH_MAX_CTX / KV_PAGE_TOKENS;
/// Default `QSA` Top-K attended tokens (`2,048` tokens = `512` 4-token blocks).
pub const QSA_TOP_K_TOKENS: usize = 2048;
/// Default `QSA` Top-K attended blocks (`512`).
pub const QSA_TOP_K_BLOCKS: usize = QSA_TOP_K_TOKENS / QSA_POOL_RATIO;

/// Exact byte-budget accounting for `Qwen3.8-Flash-Next` (`36×SSM + 12×QSA`) at any `seq_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextMemoryPlan {
    pub seq_len: usize,
    pub n_pages: usize,
    pub n_qsa_blocks: usize,
    /// `12` KV layers × `(K + V)` × `n_pages * 16` × `512` × `2 B` (`FP16`) = `24 KiB/tok`.
    pub kv_fp16_bytes: usize,
    /// Cold host DDR5 `Q8_0` equivalent (`34 B / 32 elems`) = `12.75 KiB/tok`.
    pub kv_q8_0_cold_bytes: usize,
    /// `12` QSA layers × `n_pages * 4` blocks × `128` × `2 B` (`FP16`) = `768 B/tok`.
    pub qsa_indexer_fp16_bytes: usize,
    /// Constant `4 × 128 × 4 B` raw pooling tail ring across `12` layers (`24 KiB` total).
    pub qsa_raw_tail_bytes: usize,
    /// Constant `36`-layer SSM recurrent matrix (`108 MiB`) + conv state (`5.625 MiB`).
    pub ssm_state_bytes: usize,
    pub ssm_conv_bytes: usize,
    /// Page-pointer directory (`12` layers × `3` tables × `n_pages * 8 B`).
    pub page_dir_bytes: usize,
    /// Effective tokens attended per decode step under live `QSA` Top-2048 eviction.
    pub effective_qsa_attended_tokens: usize,
}

pub fn compute_context_memory_plan(seq_len: usize) -> ContextMemoryPlan {
    let n_pages = seq_len.div_ceil(KV_PAGE_TOKENS);
    let n_qsa_blocks = seq_len / QSA_POOL_RATIO;
    let padded_tokens = n_pages * KV_PAGE_TOKENS;

    // 12 KV layers, n_head_kv = 2, head_dim = 256 => kv_dim = 512.
    let kv_layers = 12usize;
    let kv_dim = 512usize;
    let kv_fp16_bytes = kv_layers * 2 * padded_tokens * kv_dim * 2;
    let kv_q8_0_cold_bytes = kv_layers * 2 * padded_tokens * (kv_dim / 32) * 34;

    // 12 QSA layers, idx_dim = 128, 4 pooled blocks per 16-token page, FP16.
    let qsa_indexer_fp16_bytes = kv_layers * (n_pages * QSA_BLOCKS_PER_PAGE) * 128 * 2;
    let qsa_raw_tail_bytes = kv_layers * QSA_POOL_RATIO * 128 * 4;

    // 36 SSM layers: state [48 * 128 * 128 * 4 B] = 3 MiB/layer; conv [4 * 10240 * 4 B] = 160 KiB/layer.
    let ssm_layers = 36usize;
    let ssm_state_bytes = ssm_layers * 48 * 128 * 128 * 4;
    let ssm_conv_bytes = ssm_layers * 4 * 10_240 * 4;

    let page_dir_bytes = kv_layers * 3 * n_pages * std::mem::size_of::<u64>();
    let effective_qsa_attended_tokens = seq_len.min(QSA_TOP_K_TOKENS);

    ContextMemoryPlan {
        seq_len,
        n_pages,
        n_qsa_blocks,
        kv_fp16_bytes,
        kv_q8_0_cold_bytes,
        qsa_indexer_fp16_bytes,
        qsa_raw_tail_bytes,
        ssm_state_bytes,
        ssm_conv_bytes,
        page_dir_bytes,
        effective_qsa_attended_tokens,
    }
}

/// One `16`-token `FP16` page in a tiered GDDR7 / DDR5 / NVMe KV or QSA indexer
/// page table.
#[derive(Debug, Clone)]
pub enum PagedKvSlot {
    /// Hot page resident in GDDR7 VRAM (O(1) CoW via `GpuSlabPool` refcount).
    Resident(GpuSlabId),
    /// Cold page spilled to host DDR5 RAM (`Arc` preserves O(1) CoW across forks).
    SpilledHost(Arc<Vec<u16>>),
    /// Cold page demoted to the NVMe block tier: one immutable `32 KiB`
    /// `[K ‖ V]` record (this slot is either the K or the V half; the engine
    /// assembles/splits the pair) keyed by `(session, kv_slot, page,
    /// generation)`. `Arc` preserves O(1) CoW across forks exactly like
    /// `SpilledHost`; a CoW mutation re-spills under a bumped generation, so
    /// sibling branches keep valid pre-mutation bytes. The QSA indexer tables
    /// are never demoted here — scoring always reads the full index from VRAM.
    SpilledNvme(Arc<NvmeBlockRef>),
}

impl PagedKvSlot {
    pub fn retain_gpu(&self, pool: &mut GpuSlabPool<'_>) {
        if let PagedKvSlot::Resident(id) = *self {
            pool.retain(id);
        }
    }

    pub fn release_gpu(&self, pool: &mut GpuSlabPool<'_>) {
        if let PagedKvSlot::Resident(id) = *self {
            pool.release(id);
        }
    }

    pub fn resident_id(&self) -> Option<GpuSlabId> {
        match *self {
            PagedKvSlot::Resident(id) => Some(id),
            PagedKvSlot::SpilledHost(_) | PagedKvSlot::SpilledNvme(_) => None,
        }
    }
}

/// Select the exact `top_blocks` (`<= 512`) highest-scoring QSA blocks in `O(n_pool)` time.
///
/// Returns `(kept_block_indices_sorted_asc, evicted_block_count)`.
/// Ties break deterministically by higher block index (preferring more recent blocks), matching
/// `qsa_build_eviction_mask_sm120` semantics while scaling cleanly to `250,000+` blocks (`1M` ctx).
pub fn select_top_qsa_blocks(scores: &[f32], top_blocks: usize) -> (Vec<i32>, usize) {
    let n_pool = scores.len();
    if n_pool <= top_blocks || top_blocks == 0 {
        let kept: Vec<i32> = (0..n_pool as i32).collect();
        return (kept, 0);
    }

    let mut indexed: Vec<(f32, i32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (if s.is_nan() { f32::NEG_INFINITY } else { s }, i as i32))
        .collect();

    let cmp_desc = |a: &(f32, i32), b: &(f32, i32)| -> Ordering {
        b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1))
    };

    indexed.select_nth_unstable_by(top_blocks - 1, cmp_desc);
    let mut kept: Vec<i32> = indexed[..top_blocks].iter().map(|&(_, idx)| idx).collect();
    kept.sort_unstable();
    let evicted = n_pool - top_blocks;
    (kept, evicted)
}

/// Pure-CPU tiered page-directory simulator used for GPU-free unit tests of `1M`-token page math,
/// `O(1)` CoW refcounting, and GDDR7 <-> DDR5 cold-page spill/hydrate round-trips.
#[cfg(test)]
#[derive(Clone)]
struct MockTieredPageDir {
    pages: Vec<MockPageSlot>,
}

#[cfg(test)]
#[derive(Clone)]
enum MockPageSlot {
    Hot(usize),
    ColdDdr5(Arc<Vec<u16>>),
}

#[cfg(test)]
struct MockHotPool {
    slabs: Vec<(Option<Vec<u16>>, usize)>,
    live: usize,
}

#[cfg(test)]
impl MockHotPool {
    fn new() -> Self {
        Self {
            slabs: Vec::new(),
            live: 0,
        }
    }
    fn alloc(&mut self, data: Vec<u16>) -> usize {
        let id = self.slabs.len();
        self.slabs.push((Some(data), 1));
        self.live += 1;
        id
    }
    fn retain(&mut self, id: usize) {
        self.slabs[id].1 += 1;
    }
    fn release(&mut self, id: usize) {
        if self.slabs[id].1 == 0 {
            return;
        }
        self.slabs[id].1 -= 1;
        if self.slabs[id].1 == 0 {
            self.slabs[id].0 = None;
            self.live -= 1;
        }
    }
}

#[cfg(test)]
impl MockTieredPageDir {
    fn new() -> Self {
        Self { pages: Vec::new() }
    }
    fn fork(&self, pool: &mut MockHotPool) -> Self {
        for p in &self.pages {
            if let MockPageSlot::Hot(id) = *p {
                pool.retain(id);
            }
        }
        self.clone()
    }
    fn release(&mut self, pool: &mut MockHotPool) {
        for p in self.pages.drain(..) {
            if let MockPageSlot::Hot(id) = p {
                pool.release(id);
            }
        }
    }
    fn spill_page_to_ddr5(&mut self, page_idx: usize, pool: &mut MockHotPool) {
        if let MockPageSlot::Hot(id) = self.pages[page_idx] {
            let copy = pool.slabs[id].0.as_ref().unwrap().clone();
            self.pages[page_idx] = MockPageSlot::ColdDdr5(Arc::new(copy));
            pool.release(id);
        }
    }
    fn hydrate_page_to_hot(&mut self, page_idx: usize, pool: &mut MockHotPool) {
        if let MockPageSlot::ColdDdr5(ref host) = self.pages[page_idx] {
            let id = pool.alloc(host.as_ref().clone());
            self.pages[page_idx] = MockPageSlot::Hot(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_plan_262k_native_and_1m_architectural_budgets_are_exact() {
        let p262k = compute_context_memory_plan(NATIVE_MAX_CTX);
        assert_eq!(p262k.n_pages, 16_384);
        assert_eq!(p262k.n_qsa_blocks, 65_536);
        assert_eq!(p262k.kv_fp16_bytes, 6 * 1024 * 1024 * 1024); // Exact 6.0 GiB
        assert_eq!(p262k.qsa_indexer_fp16_bytes, 192 * 1024 * 1024); // Exact 192 MiB
        assert_eq!(p262k.qsa_raw_tail_bytes, 24 * 1024); // Constant 24 KiB
        assert_eq!(p262k.ssm_state_bytes, 108 * 1024 * 1024); // Constant 108 MiB
        assert_eq!(p262k.effective_qsa_attended_tokens, 2048);

        let p1m = compute_context_memory_plan(ARCH_MAX_CTX);
        assert_eq!(p1m.n_pages, 65_536);
        assert_eq!(p1m.n_qsa_blocks, 262_144); // > 250,000 blocks
        assert_eq!(p1m.kv_fp16_bytes, 24 * 1024 * 1024 * 1024); // Exact 24.0 GiB
        assert_eq!(p1m.kv_q8_0_cold_bytes, 12 * 2 * 1_048_576 * 16 * 34); // ~12.75 GiB DDR5 Q8_0
        assert_eq!(p1m.qsa_indexer_fp16_bytes, 768 * 1024 * 1024); // Exact 768 MiB
        assert_eq!(p1m.qsa_raw_tail_bytes, 24 * 1024); // Still 24 KiB!
        assert_eq!(p1m.ssm_state_bytes, 108 * 1024 * 1024); // Still 108 MiB!
        assert_eq!(p1m.page_dir_bytes, 18 * 1024 * 1024); // 18 MiB across all 12 layers
        assert_eq!(p1m.effective_qsa_attended_tokens, 2048);
    }

    #[test]
    fn tiered_page_directory_supports_1m_tokens_and_ddr5_spill_hydrate_cow() {
        let mut pool = MockHotPool::new();
        let mut root = MockTieredPageDir::new();
        // Populate full 65,536-page directory (`1,048,576` tokens architectural capacity):
        // first 65,528 cold pages in DDR5 + 8 hot pages in GDDR7.
        let cold_stub = Arc::new(vec![0x3C00u16; 8]);
        for _ in 0..(ARCH_MAX_PAGES - 8) {
            root.pages.push(MockPageSlot::ColdDdr5(Arc::clone(&cold_stub)));
        }
        for i in 0..8 {
            let id = pool.alloc(vec![(i as u16) + 1; 8]);
            root.pages.push(MockPageSlot::Hot(id));
        }
        assert_eq!(root.pages.len(), ARCH_MAX_PAGES);
        assert_eq!(pool.live, 8);

        // O(1) CoW fork adds 0 new hot slabs!
        let mut child = root.fork(&mut pool);
        assert_eq!(pool.live, 8);

        // Spill a hot page on child to DDR5 and hydrate back cleanly
        let last = ARCH_MAX_PAGES - 1;
        child.spill_page_to_ddr5(last, &mut pool);
        assert_eq!(pool.live, 8); // root still holds refcount 1
        child.hydrate_page_to_hot(last, &mut pool);
        assert_eq!(pool.live, 9);
        if let MockPageSlot::Hot(id) = child.pages[last] {
            assert_eq!(pool.slabs[id].0.as_ref().unwrap(), &vec![8u16; 8]);
        } else {
            panic!("expected hydrated hot page");
        }

        // Release both branches -> 0 leaked hot slabs!
        child.release(&mut pool);
        root.release(&mut pool);
        assert_eq!(pool.live, 0);
    }

    #[test]
    fn select_top_qsa_blocks_picks_exact_top_512_and_counts_evictions() {
        // 4,096 tokens = 1,024 blocks -> Top-512 kept, 512 evicted
        let mut scores = vec![0.0f32; 1024];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = ((i * 37) % 1024) as f32;
        }
        let (kept, evicted) = select_top_qsa_blocks(&scores, QSA_TOP_K_BLOCKS);
        assert_eq!(kept.len(), 512);
        assert_eq!(evicted, 512);
        // Sorted ascending and all kept scores >= 512.0
        for w in kept.windows(2) {
            assert!(w[0] < w[1]);
        }
        for &b in &kept {
            assert!(scores[b as usize] >= 512.0);
        }

        // 1,000,000 tokens = 250,000 blocks -> Top-512 kept, 249,488 evicted
        let mut big = vec![0.1f32; 250_000];
        for k in 0..512 {
            big[k * 480 + 7] = 100.0 + k as f32;
        }
        let (kept_big, evicted_big) = select_top_qsa_blocks(&big, QSA_TOP_K_BLOCKS);
        assert_eq!(kept_big.len(), 512);
        assert_eq!(evicted_big, 249_488);
        for k in 0..512 {
            assert_eq!(kept_big[k], (k * 480 + 7) as i32);
        }
    }
}
