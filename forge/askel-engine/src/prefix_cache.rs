//! O(1) Copy-on-Write `36×SSM + 12×KV` Prefix Session Cache (`askel-serve`, V18 Deliverable 2).
//!
//! Stores up to `MAX_CACHED_PREFIXES` (8) LRU GPU branch snapshots keyed by exact token-prefix
//! sequence. Because `Qwen3.8-Flash-Next` has 36 recurrent SSM layers, a cached snapshot at token
//! length `L` can be forked in O(1) (`~1–5 µs`, `0` extra VRAM slabs at fork!) whenever an incoming
//! prompt starts with the exact `L` tokens, skipping full re-prefill and executing only the delta!

use std::sync::Arc;
use std::time::Instant;

use crate::dual_engine::{DualCowBranch, DualQwen4V17Engine, DualSlabPools};
use crate::engine::{GpuSlabPool, HybridCowBranch, HybridQwen4V17Engine, MtpDraftResult, MAX_PREFILL_BATCH};
use crate::kv_block_planner::{GlobalKvPlanner, PageState};
use crate::paged_kv::PagedKvSlot;
use crate::state_tree::{NvmeTierCtx, ParkedStageState};
use crate::tri_engine::{TriCowBranch, TriQwen4Engine, TriSlabPools};

/// V72: drop a released branch's planner entry (LRU + residency tables); its
/// NVMe blocks survive for sibling branches and are reclaimed by the store's
/// session age/quota sweep.
fn unregister_nvme(branch: &HybridCowBranch) {
    if let Some(tier) = branch.nvme.as_ref() {
        tier.planner.unregister_branch(tier.branch_id);
    }
}

pub const MAX_CACHED_PREFIXES: usize = 8;

pub enum ServerPools<'c0, 'c1> {
    Single(GpuSlabPool<'c0>),
    Dual(DualSlabPools<'c0, 'c1>),
    Tri(TriSlabPools<'c0, 'c1, 'c1>),
}

impl<'c0, 'c1> ServerPools<'c0, 'c1> {
    pub fn live_slabs(&self) -> (usize, usize) {
        match self {
            ServerPools::Single(p) => (p.live_slabs, 0),
            ServerPools::Dual(p) => (p.p0.live_slabs, p.p1.live_slabs),
            ServerPools::Tri(p) => (p.p0.live_slabs, p.p1.live_slabs + p.p2.live_slabs),
        }
    }

    pub fn live_slabs_all(&self) -> Vec<usize> {
        match self {
            ServerPools::Single(p) => vec![p.live_slabs],
            ServerPools::Dual(p) => vec![p.p0.live_slabs, p.p1.live_slabs],
            ServerPools::Tri(p) => vec![p.p0.live_slabs, p.p1.live_slabs, p.p2.live_slabs],
        }
    }
}

pub enum ServerBranch {
    Single(HybridCowBranch),
    Dual(DualCowBranch),
    Tri(TriCowBranch),
}

impl ServerBranch {
    pub fn fork(&self, pools: &mut ServerPools<'_, '_>) -> Self {
        match (self, pools) {
            (ServerBranch::Single(b), ServerPools::Single(p)) => ServerBranch::Single(b.fork(p)),
            (ServerBranch::Dual(b), ServerPools::Dual(p)) => ServerBranch::Dual(b.fork(p)),
            (ServerBranch::Tri(b), ServerPools::Tri(p)) => ServerBranch::Tri(b.fork(p)),
            _ => unreachable!("mismatched ServerBranch / ServerPools mode"),
        }
    }

    pub fn release(&mut self, pools: &mut ServerPools<'_, '_>) {
        // V72: unregister planner entries before releasing GPU slabs (stale
        // planner state would otherwise skew the global residency counts).
        match self {
            ServerBranch::Single(b) => unregister_nvme(b),
            ServerBranch::Dual(b) => {
                unregister_nvme(&b.b0);
                unregister_nvme(&b.b1);
            }
            ServerBranch::Tri(b) => {
                unregister_nvme(&b.b0);
                unregister_nvme(&b.b1);
                unregister_nvme(&b.b2);
            }
        }
        match (self, pools) {
            (ServerBranch::Single(b), ServerPools::Single(p)) => b.release(p),
            (ServerBranch::Dual(b), ServerPools::Dual(p)) => b.release(p),
            (ServerBranch::Tri(b), ServerPools::Tri(p)) => b.release(p),
            _ => unreachable!("mismatched ServerBranch / ServerPools mode"),
        }
    }

    pub fn tokens_committed(&self) -> usize {
        match self {
            ServerBranch::Single(b) => b.tokens_committed,
            ServerBranch::Dual(b) => b.b1.tokens_committed,
            ServerBranch::Tri(b) => b.b2.tokens_committed,
        }
    }

    pub fn rope_pos(&self) -> usize {
        match self {
            ServerBranch::Single(b) => b.rope_pos,
            ServerBranch::Dual(b) => b.b1.rope_pos,
            ServerBranch::Tri(b) => b.b2.rope_pos,
        }
    }

    pub fn sync_mtp_kv_len_from(&mut self, other: &Self) {
        match (self, other) {
            (ServerBranch::Single(a), ServerBranch::Single(b)) => a.mtp_kv_len = b.mtp_kv_len,
            (ServerBranch::Dual(a), ServerBranch::Dual(b)) => a.b1.mtp_kv_len = b.b1.mtp_kv_len,
            (ServerBranch::Tri(a), ServerBranch::Tri(b)) => a.b2.mtp_kv_len = b.b2.mtp_kv_len,
            _ => {}
        }
    }
}

pub enum ServerEngine<'c0, 'c1> {
    Single(HybridQwen4V17Engine<'c0>),
    Dual(DualQwen4V17Engine<'c0, 'c1>),
    Tri(TriQwen4Engine<'c0, 'c1, 'c1>),
}

pub struct StepOut {
    pub next_token: u32,
}

pub struct K2Out {
    pub target_1: u32,
    pub bonus_2: u32,
}

impl<'c0, 'c1> ServerEngine<'c0, 'c1> {
    /// V72: register a freshly created branch with its stage's planner (when
    /// one is attached): unique planner id + stage-scoped session, residency
    /// tables seeded at 1 page (grown on demand by the tier steps), and the
    /// branch's `NvmeTierCtx` attached. A no-op when no planner is attached —
    /// the branch stays on the legacy DDR5-only tiering path.
    fn register_nvme_fresh(
        branch: &mut HybridCowBranch,
        planner: Option<&Arc<GlobalKvPlanner>>,
        stage: u64,
    ) -> Result<(), String> {
        let Some(planner) = planner else {
            return Ok(());
        };
        let id = planner.register_branch_stage(stage, branch.kv_k_pages.len().max(1), 1)?;
        branch.attach_nvme_ctx(NvmeTierCtx {
            transport: planner.transport(),
            planner: Arc::clone(planner),
            branch_id: id,
        });
        Ok(())
    }

    /// V72: seed a (re)born branch's planner residency tables from its slot
    /// tables (`Resident` / `SpilledHost`→`Ddr5` / `SpilledNvme`→`Nvme(key)`),
    /// growing the tables to the current page count first. No-op when the
    /// branch carries no tier context.
    fn seed_planner_from_branch(
        planner: &GlobalKvPlanner,
        branch: &HybridCowBranch,
    ) -> Result<(), String> {
        let Some(tier) = branch.nvme.as_ref() else {
            return Ok(());
        };
        let bid = tier.branch_id;
        let max_pages = branch
            .kv_k_pages
            .iter()
            .map(|l| l.len())
            .max()
            .unwrap_or(1)
            .max(1);
        planner.grow_branch(bid, branch.kv_k_pages.len(), max_pages)?;
        for (slot, k_pages) in branch.kv_k_pages.iter().enumerate() {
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
            planner.register_existing_states(bid, slot as u32, &states)?;
        }
        Ok(())
    }

    /// V72 tier-aware wake for ONE pipeline stage: register a fresh planner
    /// id + stage session, wake through `wake_stage_from_ddr5_with_tier`
    /// (cold pages with a `NVMEBLK1` origin record are lazily re-installed as
    /// `SpilledNvme` instead of re-uploading DDR5 bytes), then seed the
    /// planner tables from the woken slots. Falls back to the legacy wake
    /// when the stage carries no planner.
    fn wake_nvme_stage<'a, 'b>(
        engine: &'a HybridQwen4V17Engine<'b>,
        stage: u64,
        parked: &ParkedStageState,
        pool: &mut GpuSlabPool<'b>,
    ) -> Result<HybridCowBranch, String> {
        let Some(planner) = engine.kv_planner.clone() else {
            return engine.wake_stage_from_ddr5(parked, pool);
        };
        let id = planner.register_branch_stage(stage, parked.kv_layers.len().max(1), 1)?;
        let ctx = NvmeTierCtx {
            transport: planner.transport(),
            planner: Arc::clone(&planner),
            branch_id: id,
        };
        let b = engine.wake_stage_from_ddr5_with_tier(parked, pool, Some(&ctx))?;
        Self::seed_planner_from_branch(&planner, &b)?;
        Ok(b)
    }

    /// V72: attach the process-singleton planner to EVERY stage engine of
    /// this server mode (one store/planner per process; stage namespaces stay
    /// disjoint through stage-scoped sessions assigned at branch registration).
    /// Call before creating any branches; branches created afterwards join
    /// the tier, existing branches stay on the legacy path.
    pub fn attach_nvme_planner(&mut self, planner: Arc<GlobalKvPlanner>) {
        match self {
            ServerEngine::Single(e) => e.attach_kv_planner(Arc::clone(&planner)),
            ServerEngine::Dual(e) => {
                e.stage0.attach_kv_planner(Arc::clone(&planner));
                e.stage1.attach_kv_planner(Arc::clone(&planner));
            }
            ServerEngine::Tri(e) => {
                e.stage0.attach_kv_planner(Arc::clone(&planner));
                e.stage1.attach_kv_planner(Arc::clone(&planner));
                e.stage2.attach_kv_planner(Arc::clone(&planner));
            }
        }
    }

    pub fn new_branch(&self, pools: &mut ServerPools<'c0, 'c1>) -> Result<ServerBranch, String> {
        match (self, pools) {
            (ServerEngine::Single(e), ServerPools::Single(p)) => {
                let mut b = e.new_branch(p)?;
                Self::register_nvme_fresh(&mut b, e.kv_planner.as_ref(), 0)?;
                Ok(ServerBranch::Single(b))
            }
            (ServerEngine::Dual(e), ServerPools::Dual(p)) => {
                let mut dual = e.new_branch(p)?;
                Self::register_nvme_fresh(&mut dual.b0, e.stage0.kv_planner.as_ref(), 0)?;
                Self::register_nvme_fresh(&mut dual.b1, e.stage1.kv_planner.as_ref(), 1)?;
                Ok(ServerBranch::Dual(dual))
            }
            (ServerEngine::Tri(e), ServerPools::Tri(p)) => {
                let mut tri = e.new_branch(p)?;
                Self::register_nvme_fresh(&mut tri.b0, e.stage0.kv_planner.as_ref(), 0)?;
                Self::register_nvme_fresh(&mut tri.b1, e.stage1.kv_planner.as_ref(), 1)?;
                Self::register_nvme_fresh(&mut tri.b2, e.stage2.kv_planner.as_ref(), 2)?;
                Ok(ServerBranch::Tri(tri))
            }
            _ => Err("mismatched ServerEngine / ServerPools mode".into()),
        }
    }

    pub fn has_mtp(&self) -> bool {
        match self {
            ServerEngine::Single(e) => e.mtp.is_some(),
            ServerEngine::Dual(e) => e.stage1.mtp.is_some(),
            ServerEngine::Tri(e) => e.stage2.mtp.is_some(),
        }
    }

    pub fn has_vision(&self) -> bool {
        match self {
            ServerEngine::Single(e) => e.vision.is_some(),
            ServerEngine::Dual(e) => e.stage0.vision.is_some(),
            ServerEngine::Tri(e) => e.stage0.vision.is_some(),
        }
    }

    pub fn encode_vision_ui_frame(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
    ) -> Result<crate::mmproj::EncodedVisionChunk, String> {
        let enc = match self {
            ServerEngine::Single(e) => e.vision.as_ref(),
            ServerEngine::Dual(e) => e.stage0.vision.as_ref(),
            ServerEngine::Tri(e) => e.stage0.vision.as_ref(),
        }
        .ok_or_else(|| "no mmproj vision encoder loaded on ServerEngine".to_string())?;
        enc.encode_ui_frame(width, height, rgb)
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        pools: &mut ServerPools<'c0, 'c1>,
        branch: &mut ServerBranch,
    ) -> Result<StepOut, String> {
        let (out, _) = self.forward_token_with_logits(token_id, compute_lm_head, false, pools, branch)?;
        Ok(out)
    }

    pub fn forward_token_with_logits(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        download_full_logits: bool,
        pools: &mut ServerPools<'c0, 'c1>,
        branch: &mut ServerBranch,
    ) -> Result<(StepOut, Option<Vec<f32>>), String> {
        match (self, pools, branch) {
            (ServerEngine::Single(e), ServerPools::Single(p), ServerBranch::Single(b)) => {
                let st = e.forward_stage_k1_graph(
                    token_id,
                    None,
                    None,
                    compute_lm_head,
                    download_full_logits,
                    p,
                    b,
                )?;
                Ok((
                    StepOut {
                        next_token: st.next_token,
                    },
                    st.logits,
                ))
            }
            (ServerEngine::Dual(e), ServerPools::Dual(p), ServerBranch::Dual(b)) => {
                let (st, logits) = e.forward_token_serve_opts(
                    token_id,
                    compute_lm_head,
                    download_full_logits,
                    p,
                    b,
                )?;
                Ok((
                    StepOut {
                        next_token: st.next_token,
                    },
                    logits,
                ))
            }
            (ServerEngine::Tri(e), ServerPools::Tri(p), ServerBranch::Tri(b)) => {
                let (st, logits) = e.forward_token_serve_opts(
                    token_id,
                    compute_lm_head,
                    download_full_logits,
                    p,
                    b,
                )?;
                Ok((
                    StepOut {
                        next_token: st.next_token,
                    },
                    logits,
                ))
            }
            _ => Err("mismatched ServerEngine / ServerPools / ServerBranch mode".into()),
        }
    }

    /// V21 Batched Prompt-Chunk Prefill (`B <= 64`) across either single-5090 or dual-5090!
    pub fn prefill_tokens_batched(
        &mut self,
        tokens: &[u32],
        compute_last_lm_head: bool,
        download_last_logits: bool,
        pools: &mut ServerPools<'c0, 'c1>,
        branch: &mut ServerBranch,
    ) -> Result<(StepOut, Option<Vec<f32>>), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens_batched requires >= 1 token".into());
        }
        match (self, pools, branch) {
            (ServerEngine::Single(e), ServerPools::Single(p), ServerBranch::Single(b)) => {
                let mut offset = 0usize;
                let mut next_tok = 0u32;
                let mut logits = None;
                while offset < tokens.len() {
                    let clen = (tokens.len() - offset).min(MAX_PREFILL_BATCH);
                    let is_last = offset + clen == tokens.len();
                    let st = e.forward_stage_prefill_batch(
                        &tokens[offset..offset + clen],
                        None,
                        None,
                        is_last && compute_last_lm_head,
                        is_last && download_last_logits,
                        p,
                        b,
                    )?;
                    if is_last {
                        next_tok = st.next_token;
                        logits = st.logits;
                    }
                    offset += clen;
                }
                Ok((StepOut { next_token: next_tok }, logits))
            }
            (ServerEngine::Dual(e), ServerPools::Dual(p), ServerBranch::Dual(b)) => {
                let res = e.prefill_tokens_batched(
                    tokens,
                    compute_last_lm_head,
                    download_last_logits,
                    p,
                    b,
                )?;
                Ok((StepOut { next_token: res.next_token }, res.logits))
            }
            (ServerEngine::Tri(e), ServerPools::Tri(p), ServerBranch::Tri(b)) => {
                let res = e.prefill_tokens_batched(
                    tokens,
                    compute_last_lm_head,
                    download_last_logits,
                    p,
                    b,
                )?;
                Ok((StepOut { next_token: res.next_token }, res.logits))
            }
            _ => Err("mismatched ServerEngine / ServerPools / ServerBranch mode".into()),
        }
    }

    pub fn prefill_vision_chunk(
        &mut self,
        vis: &crate::mmproj::EncodedVisionChunk,
        compute_last_lm_head: bool,
        download_last_logits: bool,
        pools: &mut ServerPools<'c0, 'c1>,
        branch: &mut ServerBranch,
    ) -> Result<(StepOut, Option<Vec<f32>>), String> {
        match (self, pools, branch) {
            (ServerEngine::Single(e), ServerPools::Single(p), ServerBranch::Single(b)) => {
                let st = e.forward_stage_vision_batch(
                    vis,
                    None,
                    None,
                    compute_last_lm_head,
                    download_last_logits,
                    p,
                    b,
                )?;
                Ok((StepOut { next_token: st.next_token }, st.logits))
            }
            (ServerEngine::Dual(e), ServerPools::Dual(p), ServerBranch::Dual(b)) => {
                let (nt, lg) = e.prefill_vision_chunk(
                    vis,
                    compute_last_lm_head,
                    download_last_logits,
                    p,
                    b,
                )?;
                Ok((StepOut { next_token: nt }, lg))
            }
            (ServerEngine::Tri(e), ServerPools::Tri(p), ServerBranch::Tri(b)) => {
                let (nt, lg) = e.prefill_vision_chunk(
                    vis,
                    compute_last_lm_head,
                    download_last_logits,
                    p,
                    b,
                )?;
                Ok((StepOut { next_token: nt }, lg))
            }
            _ => Err("mismatched ServerEngine / ServerPools / ServerBranch mode".into()),
        }
    }

    /// Multimodal prefill: splits `tokens` around each `<|image_pad|>` (`248056`) run matching
    /// `vision_chunks[k]`, executing text spans via `prefill_tokens_batched` and visual spans via
    /// `prefill_vision_chunk` (with 2D `IMRoPE`).
    pub fn prefill_tokens_with_vision(
        &mut self,
        tokens: &[u32],
        vision_chunks: &[crate::mmproj::EncodedVisionChunk],
        compute_last_lm_head: bool,
        download_last_logits: bool,
        pools: &mut ServerPools<'c0, 'c1>,
        branch: &mut ServerBranch,
    ) -> Result<(StepOut, Option<Vec<f32>>), String> {
        if vision_chunks.is_empty() {
            return self.prefill_tokens_batched(
                tokens,
                compute_last_lm_head,
                download_last_logits,
                pools,
                branch,
            );
        }

        let mut cursor = 0usize;
        let mut vis_idx = 0usize;
        let mut last_out = (StepOut { next_token: 0 }, None);

        while cursor < tokens.len() {
            if vis_idx < vision_chunks.len() && tokens[cursor] == crate::mmproj::IMAGE_PAD_TOKEN_ID {
                let vis = &vision_chunks[vis_idx];
                let n_vis = vis.n_tokens();
                let end = cursor + n_vis;
                if end > tokens.len()
                    || tokens[cursor..end]
                        .iter()
                        .any(|&t| t != crate::mmproj::IMAGE_PAD_TOKEN_ID)
                {
                    return Err(format!(
                        "prefill_tokens_with_vision: expected {n_vis} IMAGE_PAD tokens at offset {cursor}"
                    ));
                }
                let is_last = end == tokens.len();
                last_out = self.prefill_vision_chunk(
                    vis,
                    is_last && compute_last_lm_head,
                    is_last && download_last_logits,
                    pools,
                    branch,
                )?;
                cursor = end;
                vis_idx += 1;
            } else {
                let mut end = cursor + 1;
                while end < tokens.len()
                    && !(vis_idx < vision_chunks.len()
                        && tokens[end] == crate::mmproj::IMAGE_PAD_TOKEN_ID)
                {
                    end += 1;
                }
                let is_last = end == tokens.len();
                last_out = self.prefill_tokens_batched(
                    &tokens[cursor..end],
                    is_last && compute_last_lm_head,
                    is_last && download_last_logits,
                    pools,
                    branch,
                )?;
                cursor = end;
            }
        }
        if vis_idx != vision_chunks.len() {
            return Err(format!(
                "prefill_tokens_with_vision: consumed {vis_idx} of {} vision_chunks",
                vision_chunks.len()
            ));
        }
        Ok(last_out)
    }

    /// Zero-penalty `K=2` `MTP` verification step returning exact post-`tok0` CoW branch!
    pub fn forward_k2_with_mid(
        &mut self,
        tok0: u32,
        tok1: u32,
        pools: &mut ServerPools<'c0, 'c1>,
        branch: &mut ServerBranch,
    ) -> Result<(K2Out, ServerBranch), String> {
        match (self, pools, branch) {
            (ServerEngine::Single(e), ServerPools::Single(p), ServerBranch::Single(b)) => {
                let (st, mid) = e.forward_stage_k2_graph_with_mid(tok0, tok1, None, None, true, p, b)?;
                Ok((
                    K2Out {
                        target_1: st.target_1,
                        bonus_2: st.bonus_2,
                    },
                    ServerBranch::Single(mid),
                ))
            }
            (ServerEngine::Dual(e), ServerPools::Dual(p), ServerBranch::Dual(b)) => {
                let (st, mid) = e.forward_k2_serve_with_mid(tok0, tok1, p, b)?;
                Ok((
                    K2Out {
                        target_1: st.target_1,
                        bonus_2: st.bonus_2,
                    },
                    ServerBranch::Dual(mid),
                ))
            }
            (ServerEngine::Tri(e), ServerPools::Tri(p), ServerBranch::Tri(b)) => {
                let (st, mid) = e.forward_k2_serve_with_mid(tok0, tok1, p, b)?;
                Ok((
                    K2Out {
                        target_1: st.target_1,
                        bonus_2: st.bonus_2,
                    },
                    ServerBranch::Tri(mid),
                ))
            }
            _ => Err("mismatched ServerEngine / ServerPools / ServerBranch mode".into()),
        }
    }

    pub fn run_mtp_draft(
        &mut self,
        next_tok: u32,
        res_slot: usize,
        trunk_pos: usize,
        pools: &mut ServerPools<'c0, 'c1>,
        branch: &mut ServerBranch,
    ) -> Result<MtpDraftResult, String> {
        match (self, pools, branch) {
            (ServerEngine::Single(e), ServerPools::Single(p), ServerBranch::Single(b)) => {
                e.run_mtp_draft(next_tok, res_slot, trunk_pos, p, b)
            }
            (ServerEngine::Dual(e), ServerPools::Dual(p), ServerBranch::Dual(b)) => {
                e.run_mtp_draft(next_tok, res_slot, trunk_pos, p, b)
            }
            (ServerEngine::Tri(e), ServerPools::Tri(p), ServerBranch::Tri(b)) => {
                e.run_mtp_draft(next_tok, res_slot, trunk_pos, p, b)
            }
            _ => Err("mismatched ServerEngine / ServerPools / ServerBranch mode".into()),
        }
    }

    pub fn flush_usb4_promotions(&mut self, max_per_turn: usize) -> Result<usize, String> {
        match self {
            ServerEngine::Single(e) => e.flush_pending_usb4_promotions(max_per_turn),
            ServerEngine::Dual(e) => e.flush_usb4_promotions(max_per_turn),
            ServerEngine::Tri(e) => e.flush_usb4_promotions(max_per_turn),
        }
    }

    pub fn qsa_eviction_stats(&self) -> (u64, u64) {
        match self {
            ServerEngine::Single(e) => (e.qsa_evicted_blocks_total, e.qsa_sparse_steps),
            ServerEngine::Dual(e) => e.qsa_eviction_stats(),
            ServerEngine::Tri(e) => e.qsa_eviction_stats(),
        }
    }

    pub fn set_kv_vram_page_budget(&mut self, page_pairs_per_gpu: usize) {
        match self {
            ServerEngine::Single(e) => e.kv_vram_page_budget = page_pairs_per_gpu,
            ServerEngine::Dual(e) => e.set_kv_vram_page_budget(page_pairs_per_gpu),
            ServerEngine::Tri(e) => e.set_kv_vram_page_budget(page_pairs_per_gpu),
        }
    }

    pub fn reset_kv_tier_stats(&mut self) {
        match self {
            ServerEngine::Single(e) => {
                e.kv_pages_spilled_to_ddr5 = 0;
                e.kv_pages_hydrated_from_ddr5 = 0;
            }
            ServerEngine::Dual(e) => e.reset_kv_tier_stats(),
            ServerEngine::Tri(e) => e.reset_kv_tier_stats(),
        }
    }

    pub fn kv_tier_stats(&self) -> (u64, u64) {
        match self {
            ServerEngine::Single(e) => (e.kv_pages_spilled_to_ddr5, e.kv_pages_hydrated_from_ddr5),
            ServerEngine::Dual(e) => e.kv_tier_stats(),
            ServerEngine::Tri(e) => e.kv_tier_stats(),
        }
    }

    pub fn set_use_vnni(&mut self, enabled: bool) {
        match self {
            ServerEngine::Single(e) => e.set_use_vnni(enabled),
            ServerEngine::Dual(e) => e.set_use_vnni(enabled),
            ServerEngine::Tri(e) => e.set_use_vnni(enabled),
        }
    }

    pub fn use_vnni(&self) -> bool {
        match self {
            ServerEngine::Single(e) => e.use_vnni(),
            ServerEngine::Dual(e) => e.use_vnni(),
            ServerEngine::Tri(e) => e.use_vnni(),
        }
    }

    pub fn set_prefill_batch_cap(&mut self, cap: usize) {
        match self {
            ServerEngine::Dual(e) => e.prefill_batch_cap = cap.clamp(1, MAX_PREFILL_BATCH),
            ServerEngine::Tri(e) => e.prefill_batch_cap = cap.clamp(1, MAX_PREFILL_BATCH),
            ServerEngine::Single(_) => {}
        }
    }

    pub fn set_freeze_promotions(&mut self, freeze: bool) {
        match self {
            ServerEngine::Single(e) => e.promote_on_miss = !freeze,
            ServerEngine::Dual(e) => e.freeze_promotions = freeze,
            ServerEngine::Tri(e) => e.freeze_promotions = freeze,
        }
    }

    pub fn hot_cache_slots(&self) -> usize {
        match self {
            ServerEngine::Single(e) => e.hot_cache.total_capacity_slots(),
            ServerEngine::Dual(e) => {
                e.stage0.hot_cache.total_capacity_slots()
                    + e.stage1.hot_cache.total_capacity_slots()
            }
            ServerEngine::Tri(e) => {
                e.stage0.hot_cache.total_capacity_slots()
                    + e.stage1.hot_cache.total_capacity_slots()
                    + e.stage2.hot_cache.total_capacity_slots()
            }
        }
    }

    pub fn hot_cache_occupied(&self) -> usize {
        match self {
            ServerEngine::Single(e) => e.hot_cache.occupied(),
            ServerEngine::Dual(e) => e.stage0.hot_cache.occupied() + e.stage1.hot_cache.occupied(),
            ServerEngine::Tri(e) => {
                e.stage0.hot_cache.occupied()
                    + e.stage1.hot_cache.occupied()
                    + e.stage2.hot_cache.occupied()
            }
        }
    }

    pub fn gpu_names(&self) -> Vec<String> {
        match self {
            ServerEngine::Single(e) => vec![e.ctx.pci_bus_id.clone()],
            ServerEngine::Dual(e) => {
                vec![e.stage0.ctx.pci_bus_id.clone(), e.stage1.ctx.pci_bus_id.clone()]
            }
            ServerEngine::Tri(e) => vec![
                e.stage0.ctx.pci_bus_id.clone(),
                e.stage1.ctx.pci_bus_id.clone(),
                e.stage2.ctx.pci_bus_id.clone(),
            ],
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
            ServerEngine::Tri(e) => {
                e.stage0.ctx.set_current()?;
                let (u0, t0) = e.stage0.ctx.mem_info_mib()?;
                e.stage1.ctx.set_current()?;
                let (u1, t1) = e.stage1.ctx.mem_info_mib()?;
                e.stage2.ctx.set_current()?;
                let (u2, t2) = e.stage2.ctx.mem_info_mib()?;
                Ok(vec![
                    (e.stage0.ctx.pci_bus_id.clone(), u0, t0),
                    (e.stage1.ctx.pci_bus_id.clone(), u1, t1),
                    (e.stage2.ctx.pci_bus_id.clone(), u2, t2),
                ])
            }
        }
    }
}

impl<'c0, 'c1> crate::state_tree::CowStateApi for ServerEngine<'c0, 'c1> {
    type Branch = ServerBranch;
    type Pools = ServerPools<'c0, 'c1>;

    fn cow_new_branch(&self, pools: &mut Self::Pools) -> Result<Self::Branch, String> {
        self.new_branch(pools)
    }

    fn cow_fork(&self, branch: &Self::Branch, pools: &mut Self::Pools) -> Self::Branch {
        branch.fork(pools)
    }

    fn cow_rollback(&self, branch: &mut Self::Branch, pools: &mut Self::Pools) {
        branch.release(pools);
    }

    fn cow_live_slabs(&self, pools: &Self::Pools) -> (usize, usize) {
        pools.live_slabs()
    }

    fn cow_set_kv_vram_page_budget(&mut self, max_page_pairs_per_gpu: usize) {
        self.set_kv_vram_page_budget(max_page_pairs_per_gpu);
    }

    fn cow_kv_tier_stats(&self) -> (u64, u64) {
        self.kv_tier_stats()
    }

    fn park_branch_to_ddr5(
        &self,
        branch: Self::Branch,
        pools: &mut Self::Pools,
    ) -> Result<crate::state_tree::ParkedHybridState, String> {
        // V72: unregister planner entries before the branches are consumed by
        // the park — a stale entry would keep phantom residents in the global
        // budget. Wake re-registers fresh ids and seeds from the woken slots.
        match &branch {
            ServerBranch::Single(b) => unregister_nvme(b),
            ServerBranch::Dual(b) => {
                unregister_nvme(&b.b0);
                unregister_nvme(&b.b1);
            }
            ServerBranch::Tri(b) => {
                unregister_nvme(&b.b0);
                unregister_nvme(&b.b1);
                unregister_nvme(&b.b2);
            }
        }
        match (self, branch, pools) {
            (ServerEngine::Single(e), ServerBranch::Single(b), ServerPools::Single(p)) => {
                Ok(crate::state_tree::ParkedHybridState::Single(
                    e.park_stage_to_ddr5(b, p)?,
                ))
            }
            (ServerEngine::Dual(e), ServerBranch::Dual(b), ServerPools::Dual(p)) => {
                e.park_branch_to_ddr5(b, p)
            }
            (ServerEngine::Tri(e), ServerBranch::Tri(b), ServerPools::Tri(p)) => {
                e.park_branch_to_ddr5(b, p)
            }
            _ => Err("mismatched ServerEngine / ServerBranch / ServerPools mode".into()),
        }
    }

    fn wake_branch_from_ddr5(
        &self,
        parked: &crate::state_tree::ParkedHybridState,
        pools: &mut Self::Pools,
    ) -> Result<Self::Branch, String> {
        match (self, parked, pools) {
            (
                ServerEngine::Single(e),
                crate::state_tree::ParkedHybridState::Single(st),
                ServerPools::Single(p),
            ) => Ok(ServerBranch::Single(Self::wake_nvme_stage(e, 0, st, p)?)),
            (ServerEngine::Dual(e), parked_dual, ServerPools::Dual(p)) => {
                let crate::state_tree::ParkedHybridState::Dual { stage0, stage1 } = parked_dual
                else {
                    return Err(
                        "cannot wake Single parked state onto DualQwen4V17Engine".into(),
                    );
                };
                let b0 = Self::wake_nvme_stage(&e.stage0, 0, stage0, &mut p.p0)?;
                let b1 = Self::wake_nvme_stage(&e.stage1, 1, stage1, &mut p.p1)?;
                Ok(ServerBranch::Dual(DualCowBranch { b0, b1 }))
            }
            (ServerEngine::Tri(e), parked_tri, ServerPools::Tri(p)) => {
                let crate::state_tree::ParkedHybridState::Tri {
                    stage0,
                    stage1,
                    stage2,
                } = parked_tri
                else {
                    return Err("cannot wake non-Tri parked state onto TriQwen4Engine".into());
                };
                let b0 = Self::wake_nvme_stage(&e.stage0, 0, stage0, &mut p.p0)?;
                let b1 = Self::wake_nvme_stage(&e.stage1, 1, stage1, &mut p.p1)?;
                let b2 = Self::wake_nvme_stage(&e.stage2, 2, stage2, &mut p.p2)?;
                Ok(ServerBranch::Tri(TriCowBranch { b0, b1, b2 }))
            }
            _ => Err("mismatched ServerEngine / ParkedHybridState / ServerPools mode".into()),
        }
    }
}

pub struct PrefixIndexEntry<V> {
    pub tokens: Vec<u32>,
    pub value: V,
    pub last_next_token: Option<u32>,
    pub last_used: u64,
}

/// Generic longest-prefix-match + LRU eviction index shared by [`CowPrefixCache`] and GPU-free
/// unit tests.
pub struct PrefixLruIndex<V> {
    entries: Vec<PrefixIndexEntry<V>>,
    max_entries: usize,
    clock: u64,
    pub total_hits: u64,
    pub total_misses: u64,
}

impl<V> PrefixLruIndex<V> {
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

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Find the longest prefix entry `E` with `E.tokens.len() <= prompt_tokens.len()` and
    /// `prompt_tokens[..E.tokens.len()] == E.tokens[..]`, requiring `last_next_token.is_some()` on
    /// exact-length matches. Updates LRU timestamp and hit/miss counters.
    pub fn lookup_longest(&mut self, prompt_tokens: &[u32]) -> Option<(usize, &V, Option<u32>)> {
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
        let entry = &self.entries[idx];
        Some((best_len, &entry.value, entry.last_next_token))
    }

    /// Insert or refresh a prefix entry, returning any evicted LRU value so the caller can release
    /// its backing GPU slabs cleanly (`0` leaks).
    pub fn insert_or_evict(
        &mut self,
        tokens: Vec<u32>,
        value: V,
        last_next_token: Option<u32>,
    ) -> Option<V> {
        if tokens.is_empty() {
            return None;
        }
        self.clock += 1;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            existing.last_used = self.clock;
            if last_next_token.is_some() {
                existing.last_next_token = last_next_token;
            }
            return Some(value);
        }
        let mut evicted_val = None;
        if self.entries.len() >= self.max_entries {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                evicted_val = Some(self.entries.swap_remove(evict_idx).value);
            }
        }
        self.entries.push(PrefixIndexEntry {
            tokens,
            value,
            last_next_token,
            last_used: self.clock,
        });
        evicted_val
    }

    pub fn drain_values(&mut self) -> Vec<V> {
        self.entries.drain(..).map(|e| e.value).collect()
    }
}

pub struct PrefixLookupHit {
    pub hit_tokens: usize,
    pub branch: ServerBranch,
    pub last_next_token: Option<u32>,
    pub fork_us: f64,
}

pub struct CowPrefixCache {
    index: PrefixLruIndex<ServerBranch>,
}

impl CowPrefixCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            index: PrefixLruIndex::new(max_entries),
        }
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn total_hits(&self) -> u64 {
        self.index.total_hits
    }

    pub fn total_misses(&self) -> u64 {
        self.index.total_misses
    }

    /// Find the longest cached prefix `E` where `E.tokens.len() <= prompt_tokens.len()` and
    /// `prompt_tokens[..E.tokens.len()] == E.tokens[..]`, and fork its `36×SSM + 12×KV` GPU branch
    /// in O(1) (`0` extra VRAM slabs at fork!).
    pub fn lookup_and_fork(
        &mut self,
        prompt_tokens: &[u32],
        pools: &mut ServerPools<'_, '_>,
    ) -> Option<PrefixLookupHit> {
        let (hit_tokens, branch_ref, last_next_token) = self.index.lookup_longest(prompt_tokens)?;
        let t0 = Instant::now();
        let forked = branch_ref.fork(pools);
        let fork_us = t0.elapsed().as_secs_f64() * 1e6;
        Some(PrefixLookupHit {
            hit_tokens,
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
        let snap = branch.fork(pools);
        if let Some(mut evicted) = self.index.insert_or_evict(tokens, snap, last_next_token) {
            evicted.release(pools);
        }
    }

    /// Release all cached prefix branches cleanly before shutdown (`0` leaked slabs!).
    pub fn clear(&mut self, pools: &mut ServerPools<'_, '_>) {
        for mut b in self.index.drain_values() {
            b.release(pools);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_index_longest_match_beats_shorter_prefix() {
        let mut idx = PrefixLruIndex::new(8);
        assert!(idx.insert_or_evict(vec![1, 2], "short", None).is_none());
        assert!(idx.insert_or_evict(vec![1, 2, 3, 4], "long", None).is_none());
        assert!(idx.insert_or_evict(vec![1, 2, 9], "other", None).is_none());

        let (hit_len, val, next) = idx.lookup_longest(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(hit_len, 4);
        assert_eq!(*val, "long");
        assert_eq!(next, None);
        assert_eq!(idx.total_hits, 1);
        assert_eq!(idx.total_misses, 0);
    }

    #[test]
    fn prefix_index_exact_length_requires_last_next_token() {
        let mut idx = PrefixLruIndex::new(8);
        idx.insert_or_evict(vec![10, 20, 30], "no-next", None);
        // Exact-length match without last_next_token must be skipped
        assert!(idx.lookup_longest(&[10, 20, 30]).is_none());
        assert_eq!(idx.total_misses, 1);

        // Upgrading with last_next_token unlocks exact-length hit
        let dup = idx.insert_or_evict(vec![10, 20, 30], "dup", Some(99));
        assert_eq!(dup, Some("dup"));
        let (hit_len, val, next) = idx.lookup_longest(&[10, 20, 30]).unwrap();
        assert_eq!(hit_len, 3);
        assert_eq!(*val, "no-next");
        assert_eq!(next, Some(99));
    }

    #[test]
    fn prefix_index_lru_eviction_releases_least_recently_used() {
        let mut idx = PrefixLruIndex::new(2);
        assert!(idx.insert_or_evict(vec![1], "a", Some(11)).is_none());
        assert!(idx.insert_or_evict(vec![2], "b", Some(22)).is_none());
        // Inserting 3rd evicts "a" (LRU)
        let evicted = idx.insert_or_evict(vec![3], "c", Some(33));
        assert_eq!(evicted, Some("a"));
        assert_eq!(idx.len(), 2);
        assert!(idx.lookup_longest(&[1, 9]).is_none());
        assert_eq!(idx.lookup_longest(&[2, 9]).unwrap().1, &"b");
    }

    #[test]
    fn prefix_index_touch_on_hit_promotes_entry_in_lru() {
        let mut idx = PrefixLruIndex::new(2);
        idx.insert_or_evict(vec![1], "a", Some(11));
        idx.insert_or_evict(vec![2], "b", Some(22));
        // Touch "a" so "b" becomes LRU
        assert_eq!(idx.lookup_longest(&[1, 5]).unwrap().1, &"a");
        let evicted = idx.insert_or_evict(vec![3], "c", Some(33));
        assert_eq!(evicted, Some("b"));
        assert_eq!(idx.lookup_longest(&[1, 5]).unwrap().1, &"a");
    }

    #[test]
    fn prefix_index_ignores_empty_and_drains_cleanly() {
        let mut idx = PrefixLruIndex::new(4);
        assert!(idx.insert_or_evict(vec![], "empty", None).is_none());
        assert!(idx.is_empty());
        idx.insert_or_evict(vec![7, 8], "x", None);
        idx.insert_or_evict(vec![9, 10], "y", None);
        let drained = idx.drain_values();
        assert_eq!(drained.len(), 2);
        assert!(idx.is_empty());
    }

    #[test]
    fn prefix_index_does_not_match_divergent_token_sequence() {
        let mut idx = PrefixLruIndex::new(4);
        idx.insert_or_evict(vec![1, 2, 3], "abc", Some(4));
        assert!(idx.lookup_longest(&[1, 2, 9, 4]).is_none());
        assert!(idx.lookup_longest(&[1, 2]).is_none());
        assert_eq!(idx.total_misses, 2);
    }
}
