//! O(1) Copy-on-Write `36×SSM + 12×KV` Prefix Session Cache (`crucible-serve`, V18 Deliverable 2).
//!
//! Stores up to `MAX_CACHED_PREFIXES` (8) LRU GPU branch snapshots keyed by exact token-prefix
//! sequence. Because `Qwen3.8-Flash-Next` has 36 recurrent SSM layers, a cached snapshot at token
//! length `L` can be forked in O(1) (`~1–5 µs`, `0` extra VRAM slabs at fork!) whenever an incoming
//! prompt starts with the exact `L` tokens, skipping full re-prefill and executing only the delta!

use std::time::Instant;

use crate::dual_engine::{DualCowBranch, DualQwen4V17Engine, DualSlabPools};
use crate::engine::{GpuSlabPool, HybridCowBranch, HybridQwen4V17Engine};

pub const MAX_CACHED_PREFIXES: usize = 8;

pub enum ServerPools<'c0, 'c1> {
    Single(GpuSlabPool<'c0>),
    Dual(DualSlabPools<'c0, 'c1>),
}

impl<'c0, 'c1> ServerPools<'c0, 'c1> {
    pub fn live_slabs(&self) -> (usize, usize) {
        match self {
            ServerPools::Single(p) => (p.live_slabs, 0),
            ServerPools::Dual(p) => (p.p0.live_slabs, p.p1.live_slabs),
        }
    }
}

pub enum ServerBranch {
    Single(HybridCowBranch),
    Dual(DualCowBranch),
}

impl ServerBranch {
    pub fn fork(&self, pools: &mut ServerPools<'_, '_>) -> Self {
        match (self, pools) {
            (ServerBranch::Single(b), ServerPools::Single(p)) => ServerBranch::Single(b.fork(p)),
            (ServerBranch::Dual(b), ServerPools::Dual(p)) => ServerBranch::Dual(b.fork(p)),
            _ => unreachable!("mismatched ServerBranch / ServerPools mode"),
        }
    }

    pub fn release(&mut self, pools: &mut ServerPools<'_, '_>) {
        match (self, pools) {
            (ServerBranch::Single(b), ServerPools::Single(p)) => b.release(p),
            (ServerBranch::Dual(b), ServerPools::Dual(p)) => b.release(p),
            _ => unreachable!("mismatched ServerBranch / ServerPools mode"),
        }
    }

    pub fn tokens_committed(&self) -> usize {
        match self {
            ServerBranch::Single(b) => b.tokens_committed,
            ServerBranch::Dual(b) => b.b1.tokens_committed,
        }
    }
}

pub enum ServerEngine<'c0, 'c1> {
    Single(HybridQwen4V17Engine<'c0>),
    Dual(DualQwen4V17Engine<'c0, 'c1>),
}

pub struct StepOut {
    pub next_token: u32,
}

impl<'c0, 'c1> ServerEngine<'c0, 'c1> {
    pub fn new_branch(&self, pools: &mut ServerPools<'c0, 'c1>) -> Result<ServerBranch, String> {
        match (self, pools) {
            (ServerEngine::Single(e), ServerPools::Single(p)) => {
                Ok(ServerBranch::Single(e.new_branch(p)?))
            }
            (ServerEngine::Dual(e), ServerPools::Dual(p)) => {
                Ok(ServerBranch::Dual(e.new_branch(p)?))
            }
            _ => Err("mismatched ServerEngine / ServerPools mode".into()),
        }
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        pools: &mut ServerPools<'c0, 'c1>,
        branch: &mut ServerBranch,
    ) -> Result<StepOut, String> {
        match (self, pools, branch) {
            (ServerEngine::Single(e), ServerPools::Single(p), ServerBranch::Single(b)) => {
                let st = e.forward_stage_k1_graph(
                    token_id,
                    None,
                    None,
                    compute_lm_head,
                    false,
                    p,
                    b,
                )?;
                Ok(StepOut {
                    next_token: st.next_token,
                })
            }
            (ServerEngine::Dual(e), ServerPools::Dual(p), ServerBranch::Dual(b)) => {
                let st = e.forward_token_serve(token_id, compute_lm_head, p, b)?;
                Ok(StepOut {
                    next_token: st.next_token,
                })
            }
            _ => Err("mismatched ServerEngine / ServerPools / ServerBranch mode".into()),
        }
    }

    pub fn hot_cache_slots(&self) -> usize {
        match self {
            ServerEngine::Single(e) => e.hot_cache.capacity,
            ServerEngine::Dual(e) => e.stage0.hot_cache.capacity + e.stage1.hot_cache.capacity,
        }
    }

    pub fn hot_cache_occupied(&self) -> usize {
        match self {
            ServerEngine::Single(e) => e.hot_cache.occupied(),
            ServerEngine::Dual(e) => e.stage0.hot_cache.occupied() + e.stage1.hot_cache.occupied(),
        }
    }

    pub fn gpu_names(&self) -> Vec<String> {
        match self {
            ServerEngine::Single(e) => vec![e.ctx.pci_bus_id.clone()],
            ServerEngine::Dual(e) => {
                vec![e.stage0.ctx.pci_bus_id.clone(), e.stage1.ctx.pci_bus_id.clone()]
            }
        }
    }

    pub fn vram_mib(&self) -> Result<Vec<(String, f64, f64)>, String> {
        match self {
            ServerEngine::Single(e) => {
                e.ctx.set_current()?;
                let (u, t) = e.ctx.mem_info_mib()?;
                Ok(vec![(e.ctx.pci_bus_id.clone(), u, t)])
            }
            ServerEngine::Dual(e) => {
                e.stage0.ctx.set_current()?;
                let (u0, t0) = e.stage0.ctx.mem_info_mib()?;
                e.stage1.ctx.set_current()?;
                let (u1, t1) = e.stage1.ctx.mem_info_mib()?;
                Ok(vec![
                    (e.stage0.ctx.pci_bus_id.clone(), u0, t0),
                    (e.stage1.ctx.pci_bus_id.clone(), u1, t1),
                ])
            }
        }
    }
}

struct CachedPrefix {
    tokens: Vec<u32>,
    branch: ServerBranch,
    /// Last predicted token right after `tokens` (optional, when cached at generation boundary)
    last_next_token: Option<u32>,
    last_used: u64,
}

pub struct PrefixLookupHit {
    pub hit_tokens: usize,
    pub branch: ServerBranch,
    pub last_next_token: Option<u32>,
    pub fork_us: f64,
}

pub struct CowPrefixCache {
    entries: Vec<CachedPrefix>,
    max_entries: usize,
    clock: u64,
    pub total_hits: u64,
    pub total_misses: u64,
}

impl CowPrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Vec::with_capacity(max_entries),
            max_entries: max_entries.max(1),
            clock: 0,
            total_hits: 0,
            total_misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Find the longest cached prefix `E` where `E.tokens.len() <= prompt_tokens.len()` and
    /// `prompt_tokens[..E.tokens.len()] == E.tokens[..]`, and fork its `36×SSM + 12×KV` GPU branch
    /// in O(1) (`0` extra VRAM slabs at fork!).
    ///
    /// Note: if `E.tokens.len() == prompt_tokens.len()` and `E.last_next_token.is_none()`, we need
    /// at least 1 token to run with `compute_lm_head = true`, so we only use exact-length matches
    /// that already carry `last_next_token`, or strictly shorter prefixes (`E.tokens.len() < prompt_tokens.len()`).
    pub fn lookup_and_fork(
        &mut self,
        prompt_tokens: &[u32],
        pools: &mut ServerPools<'_, '_>,
    ) -> Option<PrefixLookupHit> {
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, entry) in self.entries.iter().enumerate() {
            let n = entry.tokens.len();
            if n == 0 || n > prompt_tokens.len() {
                continue;
            }
            if n == prompt_tokens.len() && entry.last_next_token.is_none() {
                continue;
            }
            if prompt_tokens[..n] == entry.tokens[..] && n > best_len {
                best_len = n;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            self.total_misses += 1;
            return None;
        };
        self.clock += 1;
        self.entries[idx].last_used = self.clock;
        self.total_hits += 1;
        let t0 = Instant::now();
        let forked = self.entries[idx].branch.fork(pools);
        let fork_us = t0.elapsed().as_secs_f64() * 1e6;
        let last_next_token = self.entries[idx].last_next_token;
        Some(PrefixLookupHit {
            hit_tokens: best_len,
            branch: forked,
            last_next_token,
            fork_us,
        })
    }

    /// Insert a CoW fork of `branch` at token prefix `tokens`, evicting the LRU entry cleanly
    /// (`0` leaked GPU slabs!) if full.
    pub fn insert_fork(
        &mut self,
        tokens: Vec<u32>,
        branch: &ServerBranch,
        last_next_token: Option<u32>,
        pools: &mut ServerPools<'_, '_>,
    ) {
        if tokens.is_empty() {
            return;
        }
        self.clock += 1;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            existing.last_used = self.clock;
            if last_next_token.is_some() {
                existing.last_next_token = last_next_token;
            }
            return;
        }
        if self.entries.len() >= self.max_entries {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                let mut evicted = self.entries.swap_remove(evict_idx);
                evicted.branch.release(pools);
            }
        }
        let snap = branch.fork(pools);
        self.entries.push(CachedPrefix {
            tokens,
            branch: snap,
            last_next_token,
            last_used: self.clock,
        });
    }

    /// Release all cached prefix branches cleanly before shutdown (`0` leaked slabs!).
    pub fn clear(&mut self, pools: &mut ServerPools<'_, '_>) {
        for mut e in self.entries.drain(..) {
            e.branch.release(pools);
        }
    }
}
