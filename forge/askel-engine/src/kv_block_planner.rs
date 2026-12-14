//! Global KV block planner for the MFlashKV-inspired NVMe tier (Stage 1).
//!
//! The planner is **decision-only**: it tracks per-page residency across all
//! registered branches, layers (QSA slots), and requests in one global
//! exact-LRU order, picks demotion victims, and proposes prefetch fetches —
//! but it never moves bytes. Owning branches execute D2H/H2D/transport I/O on
//! their own stage's stream at safe points, which keeps the planner free of
//! CUDA types and borrow fights with `&mut HybridCowBranch`.
//!
//! Design inputs (arXiv 2612.09588, the parts that are model-agnostic):
//!
//! * **Pooled LRU, not per-branch.** The paper shows per-layer/per-request
//!   partitions overflow on 85% of traces; one global order across branches
//!   replaces today's per-branch `spill_lru_to_budget` candidate sort. This
//!   is what keeps many forge-fold branches (`cow_forge_fold.rs`) live beyond
//!   VRAM+DDR5.
//! * **Write-once generation keys.** A page's NVMe block is immutable; a CoW
//!   mutation re-spills under a bumped `generation`, so siblings holding the
//!   old key keep valid pre-mutation bytes and stale keys are never looked up
//!   again (O(1) invalidation).
//! * **Warm-up.** After prefill, the last `min(L_ext, warmup_tokens)` tokens'
//!   pages are persisted proactively (capped at
//!   `warmup_max_blocks_per_layer / qsa_pool_ratio` pages per layer) — the
//!   paper's warm-up lifts hit rates and cuts decode SSD reads.
//! * **Lossless over-fetch prefetch.** Proposals are the union of the current
//!   step's kept pages, the previous step's kept pages, and the warm-up set,
//!   expanded by ±`neighbor_span_pages`, minus anything already resident or
//!   recently proposed, capped by a small per-step byte budget. Prefetch only
//!   decides what is *resident early* — attention's selections never change,
//!   so accuracy impact is zero by construction (contrast: the paper's
//!   trained lookahead, and SaladDay's distilled adapter; the paper itself
//!   shows training-free lookahead *selection* hurts retrieval).
//!
//! Deviation recorded for V72: the paper's GPU-driven transport and trained
//! indexer are out of scope; this planner drives the CPU io_uring transport
//! (`askel_runtime::kv_nvme::NvmeKvBlockStore`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use askel_runtime::kv_transport::{BlockKey, KvBlockTransport, TransportStats, KV_BLOCK_BYTES};

/// Paper defaults (arXiv 2612.09588).
pub const DEFAULT_WARMUP_TOKENS: usize = 512;
pub const DEFAULT_WARMUP_MAX_BLOCKS_PER_LAYER: usize = 2048;
pub const DEFAULT_QSA_POOL_RATIO: usize = 4;
pub const DEFAULT_PREFETCH_BYTES_PER_STEP: usize = 2 * 1024 * 1024;
/// The paper degrades 3.8–5.6× below an 8K-token-per-request quota; at
/// 16-token pages that is 512 resident page-pairs.
pub const DEFAULT_QUOTA_FLOOR_PAGE_PAIRS: usize = 512;
/// Pointer-table capacity (`MAX_GRAPH_SLABS` headroom): 12 QSA layers + MTP.
pub const MAX_KV_SLOTS: usize = 16;
/// Pending prefetch proposals expire after this many planning rounds.
const PENDING_EXPIRY_ROUNDS: u64 = 4;

#[derive(Debug, Clone)]
pub struct PlannerConfig {
    /// Global HBM page-pair budget across ALL branches; 0 = unbounded (the
    /// planner then only enforces the DDR5 high-water).
    pub hbm_budget_page_pairs: usize,
    /// Global DDR5 page count above which coldest DDR5 pages demote to NVMe;
    /// 0 = unbounded.
    pub ddr5_high_water_pages: usize,
    /// Warm-up tail length in tokens (paper: `min(L_ext, 512)`).
    pub warmup_tokens: usize,
    /// Warm-up cap in QSA blocks per layer (paper: 2048).
    pub warmup_max_blocks_per_layer: usize,
    /// QSA pool ratio (4-token blocks per page); converts block caps to pages.
    pub qsa_pool_ratio: usize,
    /// Per-step over-fetch byte budget (0 disables prefetch proposals).
    pub prefetch_bytes_per_step: usize,
    /// Per-step hard page cap for prefetch proposals.
    pub prefetch_pages_per_step: usize,
    /// Spatial neighbor span (± pages) around kept/warm-up candidates.
    pub neighbor_span_pages: usize,
    /// Transport block size (default `KV_BLOCK_BYTES`).
    pub block_bytes: usize,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            hbm_budget_page_pairs: 0,
            ddr5_high_water_pages: 0,
            warmup_tokens: DEFAULT_WARMUP_TOKENS,
            warmup_max_blocks_per_layer: DEFAULT_WARMUP_MAX_BLOCKS_PER_LAYER,
            qsa_pool_ratio: DEFAULT_QSA_POOL_RATIO,
            prefetch_bytes_per_step: DEFAULT_PREFETCH_BYTES_PER_STEP,
            prefetch_pages_per_step: 64,
            neighbor_span_pages: 1,
            block_bytes: KV_BLOCK_BYTES,
        }
    }
}

/// Residency of one page in one branch's one slot. There is deliberately no
/// "staged" variant: a prefetched block stays `Nvme(key)` until hydrated —
/// staging is a transport-side latency optimization the engine discovers via
/// `take_staged`, not a planner state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageState {
    /// In a `GpuSlabPool` slab (the engine holds the `GpuSlabId`).
    Resident,
    /// Cold page in host DDR5 (the engine holds the `SpilledHost` Arc).
    Ddr5,
    /// Persisted as an immutable NVMe block under this exact key.
    Nvme(BlockKey),
    /// Nothing anywhere: needs re-prefill (or was lost).
    Absent,
}

impl PageState {
    pub fn nvme_key(&self) -> Option<BlockKey> {
        match self {
            PageState::Nvme(key) => Some(*key),
            _ => None,
        }
    }
}

/// Where the engine moved a demoted page.
#[derive(Debug, Clone, Copy)]
pub enum DemoteTarget {
    Ddr5,
    Nvme(BlockKey),
}

/// One demotion victim chosen by [`GlobalKvPlanner::plan_demotions`].
#[derive(Debug, Clone, Copy)]
pub struct DemoteVictim {
    pub branch: u64,
    pub slot: u32,
    pub page: u32,
    /// Minted NVMe key for DDR5→NVMe victims (write-once; the engine persists
    /// the page's bytes under it, then reports [`GlobalKvPlanner::set_demoted`]).
    pub key: Option<BlockKey>,
}

#[derive(Debug, Default, Clone)]
pub struct DemotionPlan {
    /// Resident→DDR5 victims (HBM budget pressure).
    pub hbm_victims: Vec<DemoteVictim>,
    /// DDR5→NVMe victims (high-water pressure), each with a minted key.
    pub nvme_victims: Vec<DemoteVictim>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PlannerStats {
    pub clock: u64,
    pub branches: usize,
    pub resident_page_pairs: usize,
    pub ddr5_page_pairs: usize,
    pub nvme_pages: usize,
    pub hbm_demotions: u64,
    pub ddr5_demotions: u64,
    pub promotions: u64,
    pub prefetch_proposed: u64,
    pub prefetch_submitted: u64,
    pub hydrate_from_staging: u64,
    pub hydrate_sync: u64,
    pub sync_stall_us: u64,
    pub below_quota_floor_steps: u64,
    pub quota_floor_breach: bool,
    pub transport: TransportStats,
}

type LruKey = (u64, u64, u32, u32); // (oldest-first: plain ascending clock, branch, slot, page)

struct Branch {
    session: u64,
    n_slots: usize,
    max_pages: usize,
    states: Vec<Vec<PageState>>,
    generations: Vec<Vec<u32>>,
    clocks: Vec<Vec<u64>>,
    last_kept: Vec<Vec<u32>>,
    warmup: Vec<Vec<u32>>,
    protected: Vec<HashSet<u32>>,
    resident_pages: usize,
    ddr5_pages: usize,
    nvme_pages: usize,
}

struct Inner {
    clock: u64,
    round: u64,
    branches: HashMap<u64, Branch>,
    /// Coldest-first global LRU over touched non-Absent pages.
    lru: BTreeMap<LruKey, ()>,
    pending: HashMap<BlockKey, u64>,
    stats: PlannerStats,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PageFilter {
    Resident,
    Ddr5,
}

/// Global exact-LRU planner across branches, layers, and requests.
pub struct GlobalKvPlanner {
    /// Held for stats passthrough and the engine-side `NvmeTierCtx` assembly;
    /// the planner itself performs no I/O.
    store: Arc<dyn KvBlockTransport>,
    /// Process-unique branch-id allocator (the planner is the per-process
    /// singleton, so ids never collide across stages).
    next_id: AtomicU64,
    /// Per-process session base entropy (wall-clock nanos ^ pid), making
    /// sessions unique across process restarts that share one store
    /// directory: stale blocks are never looked up again and are left to the
    /// session sweep instead.
    session_base: u64,
    cfg: PlannerConfig,
    inner: Mutex<Inner>,
    /// V73 degrade latch: set when an NVMe write fails (quota/IO). Once set,
    /// `plan_demotions` stops minting DDR5→NVMe victims so the engine stays on
    /// the legacy DDR5-only path instead of retrying a failing store every step.
    /// Reads are unaffected; the tier remains a regenerable cache (VISION.md).
    nvme_demotion_disabled: AtomicBool,
}

impl GlobalKvPlanner {
    pub fn new(store: Arc<dyn KvBlockTransport>, cfg: PlannerConfig) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let session_base = nanos ^ ((std::process::id() as u64) << 32);
        Self {
            store,
            next_id: AtomicU64::new(1),
            session_base,
            cfg,
            inner: Mutex::new(Inner {
                clock: 0,
                round: 0,
                branches: HashMap::new(),
                lru: BTreeMap::new(),
                pending: HashMap::new(),
                stats: PlannerStats::default(),
            }),
            nvme_demotion_disabled: AtomicBool::new(false),
        }
    }

    /// V73: latch the tier into DDR5-only demotion after an NVMe write failure.
    /// Idempotent; never re-enabled (a fresh store/process resets it).
    pub fn disable_nvme_demotion(&self) {
        self.nvme_demotion_disabled.store(true, Ordering::Relaxed);
    }

    /// Whether NVMe demotion has been degraded off (quota/IO failure).
    pub fn nvme_demotion_disabled(&self) -> bool {
        self.nvme_demotion_disabled.load(Ordering::Relaxed)
    }

    /// The process transport handle (the planner performs no I/O itself, but
    /// the engine needs it to assemble a branch's `NvmeTierCtx`).
    pub fn transport(&self) -> Arc<dyn KvBlockTransport> {
        Arc::clone(&self.store)
    }

    /// Allocate the next process-unique branch id.
    pub fn alloc_branch_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Allocate the next branch id, derive its stage-scoped session
    /// (`session_base ^ (stage << 48 | id)`), and register. Returns the branch
    /// id. `max_pages` seeds the residency tables (may be `1` for a fresh
    /// branch); grow the branch with [`grow_branch`](Self::grow_branch) as
    /// pages are allocated. Stage high bits keep dual/tri stage namespaces
    /// disjoint in the store's session files.
    pub fn register_branch_stage(
        &self,
        stage: u64,
        n_slots: usize,
        max_pages: usize,
    ) -> Result<u64, String> {
        if stage >= 8 {
            return Err(format!(
                "planner stage {stage} outside 0..8 (session high bits are 3 bits)"
            ));
        }
        let id = self.alloc_branch_id();
        let session = self.session_base ^ ((stage << 48) | (id & 0x0000_FFFF_FFFF_FFFF));
        self.register_branch(id, session, n_slots, max_pages)?;
        Ok(id)
    }

    /// Register a fork CHILD of `parent`: a fresh id and a session in the
    /// reserved stage-7 namespace keyed by that unique id — collision-free
    /// against both the real stage namespaces (0..3) and other forks, so
    /// write-once keys never alias across branches. Sibling block sharing
    /// happens through `Arc<NvmeBlockRef>` handles (whose keys carry the
    /// OWNER's session), not through session identity. Returns the child id;
    /// the caller seeds residency with [`register_existing_states`](Self::register_existing_states).
    pub fn register_fork(
        &self,
        parent: u64,
        n_slots: usize,
        max_pages: usize,
    ) -> Result<u64, String> {
        {
            let guard = self.inner.lock().expect("planner poison");
            guard
                .branches
                .get(&parent)
                .ok_or_else(|| format!("planner branch {parent} unregistered"))?;
        }
        let id = self.alloc_branch_id();
        let session = self.session_base ^ ((7u64 << 48) | (id & 0x0000_FFFF_FFFF_FFFF));
        self.register_branch(id, session, n_slots, max_pages)?;
        Ok(id)
    }

    /// Grow a branch's residency tables (the engine allocates pages as prefill
    /// and decode progress). Existing entries are preserved; new pages start
    /// `Absent`. A no-op when the current tables already cover the request.
    pub fn grow_branch(
        &self,
        branch: u64,
        n_slots: usize,
        max_pages: usize,
    ) -> Result<(), String> {
        if n_slots == 0 || n_slots > MAX_KV_SLOTS {
            return Err(format!(
                "planner branch {branch}: n_slots {n_slots} outside 1..={MAX_KV_SLOTS}"
            ));
        }
        if max_pages == 0 || max_pages > 1_048_576 / 16 {
            return Err(format!("planner branch {branch}: max_pages {max_pages} out of range"));
        }
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        let Some(b) = inner.branches.get_mut(&branch) else {
            return Err(format!("planner branch {branch} unregistered"));
        };
        let new_slots = b.n_slots.max(n_slots);
        let new_pages = b.max_pages.max(max_pages);
        if new_slots == b.n_slots && new_pages == b.max_pages {
            return Ok(());
        }
        while b.states.len() < new_slots {
            b.states.push(vec![PageState::Absent; new_pages]);
        }
        while b.generations.len() < new_slots {
            b.generations.push(vec![0u32; new_pages]);
        }
        while b.clocks.len() < new_slots {
            b.clocks.push(vec![0u64; new_pages]);
        }
        for s in b.states.iter_mut() {
            s.resize(new_pages, PageState::Absent);
        }
        for s in b.generations.iter_mut() {
            s.resize(new_pages, 0u32);
        }
        for s in b.clocks.iter_mut() {
            s.resize(new_pages, 0u64);
        }
        while b.last_kept.len() < new_slots {
            b.last_kept.push(Vec::new());
        }
        while b.warmup.len() < new_slots {
            b.warmup.push(Vec::new());
        }
        while b.protected.len() < new_slots {
            b.protected.push(HashSet::new());
        }
        b.n_slots = new_slots;
        b.max_pages = new_pages;
        Ok(())
    }

    /// Register a branch. `max_pages` must be the branch's *actual* allocated
    /// page count (seq_len / `KV_PAGE_TOKENS`), not `ARCH_MAX_PAGES` — the
    /// residency tables are sized from it.
    pub fn register_branch(
        &self,
        id: u64,
        session: u64,
        n_slots: usize,
        max_pages: usize,
    ) -> Result<(), String> {
        if n_slots == 0 || n_slots > MAX_KV_SLOTS {
            return Err(format!("planner branch {id}: n_slots {n_slots} outside 1..={MAX_KV_SLOTS}"));
        }
        if max_pages == 0 || max_pages > 1_048_576 / 16 {
            return Err(format!("planner branch {id}: max_pages {max_pages} out of range"));
        }
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        if inner.branches.contains_key(&id) {
            return Err(format!("planner branch {id} already registered"));
        }
        inner.branches.insert(
            id,
            Branch {
                session,
                n_slots,
                max_pages,
                states: vec![vec![PageState::Absent; max_pages]; n_slots],
                generations: vec![vec![0u32; max_pages]; n_slots],
                clocks: vec![vec![0u64; max_pages]; n_slots],
                last_kept: vec![Vec::new(); n_slots],
                warmup: vec![Vec::new(); n_slots],
                protected: vec![HashSet::new(); n_slots],
                resident_pages: 0,
                ddr5_pages: 0,
                nvme_pages: 0,
            },
        );
        Ok(())
    }

    /// Seed per-page states from an existing branch's slot tables (e.g. after
    /// a prefix-cache fork copies another branch's residency).
    pub fn register_existing_states(
        &self,
        branch: u64,
        slot: u32,
        pages: &[(u32, PageState)],
    ) -> Result<(), String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        let max_pages = {
            let b = inner.branches.get(&branch).ok_or("unregistered branch")?;
            self.check_slot(b, slot)?;
            b.max_pages
        };
        for (page, state) in pages {
            if (*page as usize) < max_pages {
                self.set_state_locked(inner, branch, slot, *page, *state);
            }
        }
        Ok(())
    }

    /// Drop a branch's tables and LRU entries. Its NVMe blocks survive for
    /// sibling branches (the store is untouched; write-once keys are shared
    /// through `Arc<NvmeBlockRef>` on the engine side).
    pub fn unregister_branch(&self, branch: u64) {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        let Some(b) = inner.branches.remove(&branch) else {
            return;
        };
        inner.lru.retain(|(_, br, _, _), ()| *br != branch);
        inner.stats.resident_page_pairs =
            inner.stats.resident_page_pairs.saturating_sub(b.resident_pages);
        inner.stats.ddr5_page_pairs = inner.stats.ddr5_page_pairs.saturating_sub(b.ddr5_pages);
        inner.stats.nvme_pages = inner.stats.nvme_pages.saturating_sub(b.nvme_pages);
    }

    /// Advance the clock and mark pages used (the engine mirrors its existing
    /// `kv_access_clock` semantics: one increment per call site).
    pub fn touch(&self, branch: u64, slot: u32, pages: &[u32]) -> Result<(), String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        {
            let b = inner.branches.get(&branch).ok_or("unregistered branch")?;
            self.check_slot(b, slot)?;
        }
        inner.clock = inner.clock.wrapping_add(1);
        let clock = inner.clock;
        for page in pages {
            self.lru_touch_locked(inner, branch, slot, *page, clock);
        }
        Ok(())
    }

    /// Record the step's kept pages (prefetch memory for the next step).
    pub fn note_kept(&self, branch: u64, slot: u32, kept_pages: &[u32]) -> Result<(), String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        let b = inner.branches.get_mut(&branch).ok_or("unregistered branch")?;
        self.check_slot(b, slot)?;
        b.last_kept[slot as usize] = kept_pages.to_vec();
        Ok(())
    }

    /// Mark pages whose bytes are now in GPU slabs.
    pub fn set_resident(&self, branch: u64, slot: u32, pages: &[u32]) -> Result<(), String> {
        self.set_state(branch, slot, pages, PageState::Resident)
    }

    /// Mark pages the engine just moved to DDR5 or NVMe.
    pub fn set_demoted(
        &self,
        branch: u64,
        slot: u32,
        pages: &[u32],
        target: DemoteTarget,
    ) -> Result<(), String> {
        let state = match target {
            DemoteTarget::Ddr5 => PageState::Ddr5,
            DemoteTarget::Nvme(key) => PageState::Nvme(key),
        };
        self.set_state(branch, slot, pages, state)
    }

    fn set_state(
        &self,
        branch: u64,
        slot: u32,
        pages: &[u32],
        new: PageState,
    ) -> Result<(), String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        {
            let b = inner.branches.get(&branch).ok_or("unregistered branch")?;
            self.check_slot(b, slot)?;
        }
        for page in pages {
            self.set_state_locked(inner, branch, slot, *page, new);
        }
        Ok(())
    }

    /// Mark pages as lost/needs-re-prefill (e.g. after a corrupt read the
    /// engine could not re-spill).
    pub fn mark_absent(&self, branch: u64, slot: u32, pages: &[u32]) -> Result<(), String> {
        self.set_state(branch, slot, pages, PageState::Absent)
    }

    /// Protect pages from demotion for the next planning call (the appending
    /// page and the current step's `win_pages`, mirroring
    /// `spill_lru_to_budget`'s protection rules). Protection is cleared by
    /// each [`plan_demotions`](Self::plan_demotions) call.
    pub fn protect(&self, branch: u64, slot: u32, pages: &[u32]) -> Result<(), String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        let b = inner.branches.get_mut(&branch).ok_or("unregistered branch")?;
        self.check_slot(b, slot)?;
        b.protected[slot as usize].extend(pages.iter().copied());
        Ok(())
    }

    /// Configured warm-up tail token count (paper: `min(L_ext, 512)`). The
    /// engine derives the tail page range from this at prefill end.
    pub fn warmup_tokens(&self) -> usize {
        self.cfg.warmup_tokens
    }

    /// Record the post-prefill warm-up tail for a slot (capped).
    pub fn note_warmup(&self, branch: u64, slot: u32, tail_pages: &[u32]) -> Result<(), String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        let b = inner.branches.get_mut(&branch).ok_or("unregistered branch")?;
        self.check_slot(b, slot)?;
        let cap = self
            .cfg
            .warmup_max_blocks_per_layer
            .checked_div(self.cfg.qsa_pool_ratio.max(1))
            .unwrap_or(512);
        let mut set: Vec<u32> = tail_pages
            .iter()
            .copied()
            .filter(|p| (*p as usize) < b.max_pages)
            .take(cap)
            .collect();
        set.sort_unstable();
        set.dedup();
        b.warmup[slot as usize] = set;
        Ok(())
    }

    /// Warm-up pages the engine should persist to NVMe now (Resident/Ddr5
    /// only), each with its minted write-once key. The engine writes the
    /// bytes (D2H if Resident) and reports [`set_demoted`](Self::set_demoted).
    pub fn plan_warmup_persist(&self, branch: u64) -> Result<Vec<(u32, u32, BlockKey)>, String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        let mut candidates: Vec<(usize, u32)> = Vec::new();
        {
            let b = inner.branches.get_mut(&branch).ok_or("unregistered branch")?;
            for slot in 0..b.n_slots {
                let warmup = std::mem::take(&mut b.warmup[slot]);
                let mut kept = Vec::new();
                for page in warmup {
                    if (page as usize) >= b.max_pages {
                        continue;
                    }
                    match b.states[slot][page as usize] {
                        PageState::Resident | PageState::Ddr5 => {
                            candidates.push((slot, page));
                            kept.push(page);
                        }
                        // Already persisted: keep in the warm-up set so later
                        // steps can still prefetch it.
                        PageState::Nvme(_) => kept.push(page),
                        PageState::Absent => {}
                    }
                }
                b.warmup[slot] = kept;
            }
        }
        let mut out = Vec::with_capacity(candidates.len());
        for (slot, page) in candidates {
            let key = self.mint_key_locked(inner, branch, slot as u32, page);
            out.push((slot as u32, page, key));
        }
        Ok(out)
    }

    /// Choose demotion victims under the configured budgets. Coldest-first
    /// across ALL branches; protected pages are skipped; victims leave the
    /// LRU at plan time (if the engine fails to execute, the page stays
    /// Resident/DDR5 and re-enters on its next touch).
    pub fn plan_demotions(&self) -> Result<DemotionPlan, String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        let mut plan = DemotionPlan::default();
        // HBM budget: Resident→DDR5 until the global count fits.
        if self.cfg.hbm_budget_page_pairs > 0 {
            let mut resident = inner.stats.resident_page_pairs;
            while resident > self.cfg.hbm_budget_page_pairs {
                let Some(victim) = self.next_victim_locked(inner, PageFilter::Resident) else {
                    break;
                };
                plan.hbm_victims.push(victim);
                resident = resident.saturating_sub(1);
            }
        }
        // DDR5 high-water: DDR5→NVMe (mint keys now). Skipped once the tier has
        // degraded to DDR5-only (V73) so a failing store is not retried per step.
        if self.cfg.ddr5_high_water_pages > 0 && !self.nvme_demotion_disabled.load(Ordering::Relaxed) {
            let mut ddr5 = inner.stats.ddr5_page_pairs;
            while ddr5 > self.cfg.ddr5_high_water_pages {
                let Some(mut victim) = self.next_victim_locked(inner, PageFilter::Ddr5) else {
                    break;
                };
                let key = self.mint_key_locked(inner, victim.branch, victim.slot, victim.page);
                victim.key = Some(key);
                plan.nvme_victims.push(victim);
                ddr5 = ddr5.saturating_sub(1);
            }
        }
        // Protection is per-step: clear it only after victim selection.
        for b in inner.branches.values_mut() {
            for set in b.protected.iter_mut() {
                set.clear();
            }
        }
        Ok(plan)
    }

    /// Propose lossless over-fetch reads for the next step: union of
    /// `kept_pages` (this step), the previously noted kept pages, and the
    /// warm-up set, expanded by ±`neighbor_span_pages`, restricted to pages
    /// already persisted (`Nvme`) and not recently proposed, capped by the
    /// per-step page and byte budgets.
    pub fn plan_prefetch(
        &self,
        branch: u64,
        slot: u32,
        kept_pages: &[u32],
    ) -> Result<Vec<(u32, BlockKey)>, String> {
        if self.cfg.prefetch_bytes_per_step == 0 || self.cfg.prefetch_pages_per_step == 0 {
            return Ok(Vec::new());
        }
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        inner.round = inner.round.wrapping_add(1);
        // Expire stale pending proposals.
        let round = inner.round;
        inner
            .pending
            .retain(|_, issued| round.wrapping_sub(*issued) <= PENDING_EXPIRY_ROUNDS);
        {
            let b = inner.branches.get(&branch).ok_or("unregistered branch")?;
            self.check_slot(b, slot)?;
        }
        let span = self.cfg.neighbor_span_pages as u32;
        let mut candidates: HashSet<u32> = HashSet::new();
        let mut collect = |pages: &[u32]| {
            for p in pages {
                for delta in 0..=span {
                    candidates.insert(p.saturating_sub(delta));
                    candidates.insert(p.saturating_add(delta));
                }
            }
        };
        let (prev_kept, warmup, max_pages) = {
            let b = inner.branches.get(&branch).expect("checked above");
            (
                b.last_kept[slot as usize].clone(),
                b.warmup[slot as usize].clone(),
                b.max_pages,
            )
        };
        collect(kept_pages);
        collect(&prev_kept);
        collect(&warmup);
        let mut out: Vec<(u32, BlockKey)> = Vec::new();
        let mut bytes = 0usize;
        let mut sorted: Vec<u32> = candidates.into_iter().filter(|p| (*p as usize) < max_pages).collect();
        sorted.sort_unstable();
        for page in sorted {
            if out.len() >= self.cfg.prefetch_pages_per_step {
                break;
            }
            if bytes + self.cfg.block_bytes > self.cfg.prefetch_bytes_per_step {
                break;
            }
            let state = inner.branches[&branch].states[slot as usize][page as usize];
            let Some(key) = state.nvme_key() else {
                continue; // resident/ddr5/absent: nothing to fetch
            };
            if inner.pending.contains_key(&key) {
                continue;
            }
            inner.pending.insert(key, inner.round);
            out.push((page, key));
            bytes += self.cfg.block_bytes;
        }
        inner.stats.prefetch_proposed += out.len() as u64;
        // Remember this step's kept pages for the next planning round.
        if let Some(b) = inner.branches.get_mut(&branch) {
            b.last_kept[slot as usize] = kept_pages.to_vec();
        }
        Ok(out)
    }

    /// Record that the engine submitted `n` prefetch blocks to the transport.
    pub fn note_prefetch_submitted(&self, n: usize) {
        let mut guard = self.inner.lock().expect("planner poison");
        guard.stats.prefetch_submitted += n as u64;
    }

    /// Snapshot the resolver states for pages (pure read; no clock advance).
    pub fn resolve(
        &self,
        branch: u64,
        slot: u32,
        pages: &[u32],
    ) -> Result<Vec<PageState>, String> {
        let guard = self.inner.lock().expect("planner poison");
        let inner = &*guard;
        let b = inner.branches.get(&branch).ok_or("unregistered branch")?;
        self.check_slot(b, slot)?;
        let mut out = Vec::with_capacity(pages.len());
        for page in pages {
            if (*page as usize) < b.max_pages {
                out.push(b.states[slot as usize][*page as usize]);
            } else {
                out.push(PageState::Absent);
            }
        }
        Ok(out)
    }

    /// Report one hydrate outcome (prefetch hit vs synchronous NVMe miss).
    pub fn note_hydrate(&self, from_staging: bool, stall_us: u64) {
        let mut guard = self.inner.lock().expect("planner poison");
        if from_staging {
            guard.stats.hydrate_from_staging += 1;
        } else {
            guard.stats.hydrate_sync += 1;
        }
        guard.stats.sync_stall_us += stall_us;
    }

    /// Bump a page's generation (CoW mutation of a shared cold page) and
    /// return the new key the re-spill must use. The old key's block remains
    /// valid for siblings.
    pub fn bump_generation(&self, branch: u64, slot: u32, page: u32) -> Result<BlockKey, String> {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        {
            let b = inner.branches.get(&branch).ok_or("unregistered branch")?;
            self.check_slot(b, slot)?;
            if page as usize >= b.max_pages {
                return Err(format!("page {page} beyond max_pages"));
            }
        }
        Ok(self.mint_key_locked(inner, branch, slot, page))
    }

    /// Note the per-request resident page-pair count; returns whether it is
    /// below the paper's quota floor (and counts the step when it is).
    pub fn note_quota_floor(&self, resident_page_pairs_per_request: usize) -> bool {
        let mut guard = self.inner.lock().expect("planner poison");
        let below = resident_page_pairs_per_request < DEFAULT_QUOTA_FLOOR_PAGE_PAIRS;
        if below {
            guard.stats.below_quota_floor_steps += 1;
            guard.stats.quota_floor_breach = true;
        }
        below
    }

    pub fn below_quota_floor(&self) -> bool {
        self.inner.lock().expect("planner poison").stats.quota_floor_breach
    }

    pub fn stats(&self) -> PlannerStats {
        let mut guard = self.inner.lock().expect("planner poison");
        let inner = &mut *guard;
        inner.stats.transport = self.store.stats();
        inner.stats.clock = inner.clock;
        inner.stats.branches = inner.branches.len();
        inner.stats
    }

    // -- internals ---------------------------------------------------------

    fn check_slot(&self, b: &Branch, slot: u32) -> Result<(), String> {
        if (slot as usize) >= b.n_slots {
            return Err(format!("slot {slot} outside 0..{}", b.n_slots));
        }
        Ok(())
    }

    fn mint_key_locked(&self, inner: &mut Inner, branch: u64, slot: u32, page: u32) -> BlockKey {
        let b = inner.branches.get_mut(&branch).expect("branch checked");
        b.generations[slot as usize][page as usize] =
            b.generations[slot as usize][page as usize].wrapping_add(1);
        BlockKey {
            session: b.session,
            kv_slot: slot,
            page,
            generation: b.generations[slot as usize][page as usize],
        }
    }

    fn set_state_locked(&self, inner: &mut Inner, branch: u64, slot: u32, page: u32, new: PageState) {
        let Some(b) = inner.branches.get_mut(&branch) else {
            return;
        };
        if (slot as usize) >= b.n_slots || (page as usize) >= b.max_pages {
            return;
        }
        let old = b.states[slot as usize][page as usize];
        if old == new {
            return;
        }
        // Demotion telemetry: only real tier moves count (seeding transitions
        // from `Absent` are not demotions).
        match (old, new) {
            (PageState::Resident, PageState::Ddr5) => inner.stats.hbm_demotions += 1,
            (PageState::Ddr5, PageState::Nvme(_)) => inner.stats.ddr5_demotions += 1,
            _ => {}
        }
        match old {
            PageState::Resident => {
                b.resident_pages = b.resident_pages.saturating_sub(1);
                inner.stats.resident_page_pairs = inner.stats.resident_page_pairs.saturating_sub(1);
            }
            PageState::Ddr5 => {
                b.ddr5_pages = b.ddr5_pages.saturating_sub(1);
                inner.stats.ddr5_page_pairs = inner.stats.ddr5_page_pairs.saturating_sub(1);
            }
            PageState::Nvme(_) => {
                b.nvme_pages = b.nvme_pages.saturating_sub(1);
                inner.stats.nvme_pages = inner.stats.nvme_pages.saturating_sub(1);
            }
            PageState::Absent => {}
        }
        match new {
            PageState::Resident => {
                b.resident_pages += 1;
                inner.stats.resident_page_pairs += 1;
                inner.stats.promotions += 1;
            }
            PageState::Ddr5 => {
                b.ddr5_pages += 1;
                inner.stats.ddr5_page_pairs += 1;
            }
            PageState::Nvme(_) => {
                b.nvme_pages += 1;
                inner.stats.nvme_pages += 1;
            }
            PageState::Absent => {}
        }
        b.states[slot as usize][page as usize] = new;
        if new != PageState::Absent {
            // Re-insert into the LRU at a fresh clock so eviction order
            // reflects the latest state change.
            inner.clock = inner.clock.wrapping_add(1);
            let clock = inner.clock;
            self.lru_touch_locked(inner, branch, slot, page, clock);
        }
    }

    fn lru_touch_locked(&self, inner: &mut Inner, branch: u64, slot: u32, page: u32, clock: u64) {
        let Some(b) = inner.branches.get_mut(&branch) else {
            return;
        };
        if (slot as usize) >= b.n_slots || (page as usize) >= b.max_pages {
            return;
        }
        let old_clock = b.clocks[slot as usize][page as usize];
        inner
            .lru
            .remove(&(old_clock, branch, slot, page));
        b.clocks[slot as usize][page as usize] = clock;
        inner
            .lru
            .insert((clock, branch, slot, page), ());
    }

    fn next_victim_locked(&self, inner: &mut Inner, filter: PageFilter) -> Option<DemoteVictim> {
        let mut found: Option<(LruKey, DemoteVictim)> = None;
        for (key, ()) in inner.lru.iter() {
            let (_, branch, slot, page) = *key;
            let Some(b) = inner.branches.get(&branch) else {
                continue;
            };
            if (slot as usize) >= b.n_slots || (page as usize) >= b.max_pages {
                continue;
            }
            if b.protected[slot as usize].contains(&page) {
                continue;
            }
            let state = b.states[slot as usize][page as usize];
            let matches = match filter {
                PageFilter::Resident => state == PageState::Resident,
                PageFilter::Ddr5 => state == PageState::Ddr5,
            };
            if !matches {
                continue;
            }
            found = Some((
                *key,
                DemoteVictim {
                    branch,
                    slot,
                    page,
                    key: None,
                },
            ));
            break;
        }
        let (lru_key, victim) = found?;
        inner.lru.remove(&lru_key);
        Some(victim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use askel_runtime::kv_transport::{AlignedBuf, StagedBlock};
    use std::collections::HashMap as StdMap;

    /// In-memory transport: the planner performs no I/O, so the mock only
    /// needs to satisfy the trait and report zero stats.
    struct MockTransport {
        blocks: Mutex<StdMap<BlockKey, Vec<u8>>>,
    }
    impl MockTransport {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                blocks: Mutex::new(StdMap::new()),
            })
        }
    }
    impl KvBlockTransport for MockTransport {
        fn block_bytes(&self) -> usize {
            KV_BLOCK_BYTES
        }
        fn read_into(&self, key: &BlockKey, dst: &mut [u8]) -> Result<(), String> {
            let blocks = self.blocks.lock().expect("mock");
            let data = blocks.get(key).ok_or_else(|| format!("{key:?} absent"))?;
            if dst.len() != data.len() {
                return Err("size mismatch".into());
            }
            dst.copy_from_slice(data);
            Ok(())
        }
        fn read_batch(
            &self,
            keys: &[BlockKey],
            dsts: &mut [AlignedBuf],
        ) -> Result<(), String> {
            for (k, d) in keys.iter().zip(dsts.iter_mut()) {
                self.read_into(k, d.as_mut_slice())?;
            }
            Ok(())
        }
        fn prefetch_submit(&self, _keys: &[BlockKey]) -> Result<usize, String> {
            Ok(0)
        }
        fn prefetch_poll(&self) -> Result<usize, String> {
            Ok(0)
        }
        fn take_staged(&self, _key: &BlockKey) -> Option<StagedBlock> {
            None
        }
        fn write_once(&self, key: &BlockKey, src: &[u8]) -> Result<(), String> {
            let mut blocks = self.blocks.lock().expect("mock");
            if blocks.contains_key(key) {
                return Err("exists".into());
            }
            blocks.insert(*key, src.to_vec());
            Ok(())
        }
        fn contains(&self, key: &BlockKey) -> bool {
            self.blocks.lock().expect("mock").contains_key(key)
        }
        fn drop_session(&self, session: u64) -> Result<(), String> {
            let mut blocks = self.blocks.lock().expect("mock");
            blocks.retain(|k, _| k.session != session);
            Ok(())
        }
        fn sweep_sessions_older_than(&self, _max_age: std::time::Duration) -> Result<usize, String> {
            Ok(0)
        }
        fn stats(&self) -> TransportStats {
            TransportStats::default()
        }
        fn flush(&self) {}
    }

    fn cfg() -> PlannerConfig {
        PlannerConfig {
            prefetch_bytes_per_step: 4 * KV_BLOCK_BYTES, // tiny budget for cap tests
            prefetch_pages_per_step: 3,
            ..Default::default()
        }
    }

    fn planner() -> GlobalKvPlanner {
        GlobalKvPlanner::new(MockTransport::new(), cfg())
    }

    #[test]
    fn global_lru_order_across_branches_and_layers() {
        let pc = PlannerConfig {
            hbm_budget_page_pairs: 2,
            ..Default::default()
        };
        let p = GlobalKvPlanner::new(MockTransport::new(), pc);
        p.register_branch(1, 100, 2, 64).unwrap();
        p.register_branch(2, 200, 2, 64).unwrap();
        // Interleaved touches: branch 1 slot 0 page 0 is the coldest.
        p.set_resident(1, 0, &[0]).unwrap();
        p.touch(1, 0, &[0]).unwrap();
        p.set_resident(2, 1, &[5]).unwrap();
        p.touch(2, 1, &[5]).unwrap();
        p.set_resident(1, 1, &[9]).unwrap();
        p.touch(1, 1, &[9]).unwrap();
        let plan = p.plan_demotions().unwrap();
        assert_eq!(plan.hbm_victims.len(), 1, "3 resident - 2 budget = 1 victim");
        let v = plan.hbm_victims[0];
        assert_eq!(
            (v.branch, v.slot, v.page),
            (1, 0, 0),
            "coldest page globally, regardless of branch"
        );
    }

    #[test]
    fn hbm_budget_enforced_globally_not_per_branch() {
        let pc = PlannerConfig {
            hbm_budget_page_pairs: 3,
            ..Default::default()
        };
        let p = GlobalKvPlanner::new(MockTransport::new(), pc);
        p.register_branch(1, 10, 1, 64).unwrap();
        p.register_branch(2, 20, 1, 64).unwrap();
        // Branch 1: pages 0,1,2 (oldest first). Branch 2: page 0 (newest).
        for page in [0u32, 1, 2] {
            p.set_resident(1, 0, &[page]).unwrap();
            p.touch(1, 0, &[page]).unwrap();
        }
        p.set_resident(2, 0, &[0]).unwrap();
        p.touch(2, 0, &[0]).unwrap();
        let plan = p.plan_demotions().unwrap();
        assert_eq!(plan.hbm_victims.len(), 1, "4 resident - 3 budget");
        assert_eq!(
            (plan.hbm_victims[0].branch, plan.hbm_victims[0].page),
            (1, 0),
            "victim drawn by global age, not per-branch count"
        );
    }

    #[test]
    fn warmup_set_is_capped_and_persist_plan_mints_keys() {
        let p = planner();
        p.register_branch(1, 10, 2, 4096).unwrap();
        // 2000 tail pages, cap = 2048 blocks / 4 = 512 pages per layer.
        let tail: Vec<u32> = (0..2000).collect();
        p.note_warmup(1, 0, &tail).unwrap();
        p.set_resident(1, 0, &tail[..10]).unwrap();
        let plan = p.plan_warmup_persist(1).unwrap();
        assert_eq!(plan.len(), 10, "only resident warm-up pages persist now");
        assert!(plan
            .iter()
            .all(|(slot, page, key)| *slot == 0 && *page < 10 && key.generation == 1 && key.session == 10));
    }

    #[test]
    fn generation_invalidation_is_o1_and_stale_keys_never_resolved() {
        let p = planner();
        p.register_branch(1, 77, 1, 64).unwrap();
        let key0 = BlockKey { session: 77, kv_slot: 0, page: 3, generation: 0 };
        p.set_demoted(1, 0, &[3], DemoteTarget::Nvme(key0)).unwrap();
        assert_eq!(p.resolve(1, 0, &[3]).unwrap()[0].nvme_key().unwrap().generation, 0);
        // A CoW mutation mints generation 1; the engine re-spills under it.
        let key1 = p.bump_generation(1, 0, 3).unwrap();
        assert_eq!(key1.generation, 1);
        p.set_demoted(1, 0, &[3], DemoteTarget::Nvme(key1)).unwrap();
        assert_eq!(
            p.resolve(1, 0, &[3]).unwrap()[0].nvme_key().unwrap().generation,
            1,
            "stale gen 0 never resolved again"
        );
    }

    #[test]
    fn prefetch_union_covers_prev_kept_plus_neighbors_and_respects_budget() {
        let p = planner();
        p.register_branch(1, 5, 1, 64).unwrap();
        // Persist pages 4..=7 and 40 so candidate sources resolve to Nvme.
        let pages = [4u32, 5, 6, 7, 40];
        for (i, page) in pages.iter().enumerate() {
            p.set_demoted(
                1,
                0,
                &[*page],
                DemoteTarget::Nvme(BlockKey {
                    session: 5,
                    kv_slot: 0,
                    page: *page,
                    generation: i as u32 + 1,
                }),
            )
            .unwrap();
        }
        // Previous step kept {7}; warm-up tail {40}; current kept {6}.
        p.note_kept(1, 0, &[7]).unwrap();
        p.note_warmup(1, 0, &[40]).unwrap();
        let plan = p.plan_prefetch(1, 0, &[6]).unwrap();
        // Candidates: {5,6,7} (kept ±1) ∪ {6,7,8} (prev ±1) ∪ {39,40,41}
        // ∩ persisted {4,5,6,7,40} = {5,6,7,40} → budget 3 → sorted first three.
        assert_eq!(plan.len(), 3, "page budget caps the proposal");
        let proposed: Vec<u32> = plan.iter().map(|(pg, _)| *pg).collect();
        assert_eq!(proposed, vec![5, 6, 7], "sorted candidates under budget");
        // Re-planning: 40 was never proposed (budget cut), so it surfaces;
        // 5/6/7 are pending and not re-proposed.
        let again = p.plan_prefetch(1, 0, &[6]).unwrap();
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].0, 40, "pending proposals are not re-proposed");
    }

    #[test]
    fn prefetch_miss_counters_increment_on_sync_hydrate() {
        let p = planner();
        p.note_hydrate(false, 120);
        p.note_hydrate(true, 5);
        let stats = p.stats();
        assert_eq!(stats.hydrate_sync, 1);
        assert_eq!(stats.hydrate_from_staging, 1);
        assert_eq!(stats.sync_stall_us, 125);
    }

    #[test]
    fn quota_floor_flag_below_512_page_pairs() {
        let p = planner();
        assert!(p.note_quota_floor(511));
        assert!(!p.note_quota_floor(512));
        assert!(p.below_quota_floor());
        assert_eq!(p.stats().below_quota_floor_steps, 1);
    }

    #[test]
    fn unregister_drops_lru_entries_but_sibling_state_survives() {
        let p = planner();
        p.register_branch(1, 10, 1, 64).unwrap();
        p.register_branch(2, 10, 1, 64).unwrap(); // sibling, same session
        let key = BlockKey { session: 10, kv_slot: 0, page: 8, generation: 1 };
        p.set_demoted(1, 0, &[8], DemoteTarget::Nvme(key)).unwrap();
        p.set_demoted(2, 0, &[8], DemoteTarget::Nvme(key)).unwrap();
        p.unregister_branch(1);
        // Sibling still resolves the shared block; the store is untouched.
        assert_eq!(p.resolve(2, 0, &[8]).unwrap()[0], PageState::Nvme(key));
        assert_eq!(p.stats().branches, 1);
    }

    #[test]
    fn demotion_protection_is_respected() {
        let p = GlobalKvPlanner::new(
            MockTransport::new(),
            PlannerConfig {
                hbm_budget_page_pairs: 1,
                ..Default::default()
            },
        );
        p.register_branch(1, 10, 1, 64).unwrap();
        p.set_resident(1, 0, &[0, 1, 2]).unwrap();
        p.touch(1, 0, &[0]).unwrap();
        p.touch(1, 0, &[1]).unwrap();
        p.touch(1, 0, &[2]).unwrap();
        p.protect(1, 0, &[0]).unwrap();
        let plan = p.plan_demotions().unwrap();
        assert_eq!(plan.hbm_victims.len(), 2, "3 resident - 1 budget");
        assert!(
            plan.hbm_victims.iter().all(|v| v.page != 0),
            "protected page 0 never demoted"
        );
    }

    #[test]
    fn unregistered_branch_is_cleanly_rejected() {
        let p = planner();
        assert!(p.resolve(999, 0, &[0]).is_err());
        assert!(p.touch(999, 0, &[0]).is_err());
        assert!(p.register_branch(999, 0, 0, 64).is_err(), "n_slots=0 rejected");
        assert!(p.register_branch(999, 0, 2, 0).is_err(), "max_pages=0 rejected");
    }

    #[test]
    fn register_branch_stage_derives_unique_stage_scoped_sessions() {
        let p = planner();
        let id0 = p.register_branch_stage(0, 2, 4).unwrap();
        let id1 = p.register_branch_stage(1, 2, 4).unwrap();
        let id0b = p.register_branch_stage(0, 2, 4).unwrap();
        assert_ne!(id0, id1);
        assert_ne!(id0, id0b);
        // Minted keys expose the derived sessions: stage bits keep stage
        // namespaces disjoint, ids keep same-stage sessions unique (XOR with
        // the per-process base preserves injectivity).
        let k0 = p.bump_generation(id0, 0, 0).unwrap();
        let k1 = p.bump_generation(id1, 0, 0).unwrap();
        let k0b = p.bump_generation(id0b, 0, 0).unwrap();
        assert_ne!(k0.session, k1.session, "stage bits keep sessions disjoint");
        assert_ne!(k0.session, k0b.session, "ids keep sessions unique");
        // Fresh stage registrations start Absent and usable.
        assert_eq!(p.resolve(id0, 0, &[0]).unwrap(), vec![PageState::Absent]);
        // Stages beyond the 3-bit session region are rejected.
        assert!(p.register_branch_stage(8, 2, 4).is_err());
        // The transport accessor hands out a working store handle.
        let t = p.transport();
        let key = BlockKey {
            session: 77,
            kv_slot: 0,
            page: 0,
            generation: 9,
        };
        t.write_once(&key, &[0xAB; KV_BLOCK_BYTES]).unwrap();
        let mut back = vec![0u8; KV_BLOCK_BYTES];
        t.read_into(&key, &mut back).unwrap();
        assert!(back.iter().all(|&b| b == 0xAB));
    }

    #[test]
    fn grow_branch_extends_tables_and_preserves_state() {
        let p = planner();
        p.register_branch(5, 77, 1, 2).unwrap();
        p.set_demoted(5, 0, &[0], DemoteTarget::Ddr5).unwrap();
        // Grow pages: page 0 keeps Ddr5, the new pages start Absent.
        p.grow_branch(5, 1, 4).unwrap();
        assert_eq!(
            p.resolve(5, 0, &[0, 1, 2, 3]).unwrap(),
            vec![
                PageState::Ddr5,
                PageState::Absent,
                PageState::Absent,
                PageState::Absent
            ]
        );
        // Grow slots: slot 1 becomes usable, independent of slot 0.
        p.grow_branch(5, 2, 6).unwrap();
        p.set_resident(5, 1, &[5]).unwrap();
        assert_eq!(p.resolve(5, 1, &[5]).unwrap(), vec![PageState::Resident]);
        assert_eq!(p.resolve(5, 0, &[3]).unwrap(), vec![PageState::Absent]);
        // Shrinking is a no-op; out-of-range sizes and unknown branches error.
        p.grow_branch(5, 1, 1).unwrap();
        assert!(p.grow_branch(5, 0, 4).is_err());
        assert!(p.grow_branch(5, 17, 4).is_err());
        assert!(p.grow_branch(999, 1, 4).is_err());
        // Grown pages remain fully usable.
        p.touch(5, 0, &[2]).unwrap();
        let k = p.bump_generation(5, 0, 2).unwrap();
        assert_eq!((k.kv_slot, k.page, k.generation), (0, 2, 1));
    }
}