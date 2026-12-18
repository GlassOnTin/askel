//! Single-Token (`K=1`) and Speculative (`K=2` `MTP`) Decode Execution, Hybrid GPU/CPU MoE
//! Overlap, USB4 Hot-Cache Promotion Flushing, and `blk.47` Live LoRA Inference.

use std::ffi::c_void;
use std::time::Instant;

use askel_runtime::gguf::GgmlType;
use askel_runtime::kv_transport::BlockKey;
use askel_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};

use crate::cuda_driver::CUdeviceptr;
use crate::engine::{
    Blk47CapturedStep, Blk47LoraWeights, FullAttnRefs, GpuDenseFfn, GpuMixer, GpuSsmWeights,
    HybridFfn, HybridQwen4V17Engine, K2StepTelemetry, MtpDraftResult, StepTelemetry,
};
use crate::kv_block_planner::DemoteVictim;
use crate::moe_pool::K2ExpertEntry;
use crate::paged_kv::{
    select_top_qsa_blocks, KV_PAGE_TOKENS, NATIVE_MAX_CTX, NATIVE_MAX_PAGES, QSA_BLOCKS_PER_PAGE,
    QSA_TOP_K_BLOCKS,
};
use crate::state_tree::{GpuSlabPool, HybridCowBranch, NvmeTierCtx};

impl<'ctx> HybridQwen4V17Engine<'ctx> {
    pub(crate) fn run_ple_gpu_slot(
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
        let row_bytes = ple.row_bytes;
        let raw = ple.table_gguf.raw_bytes();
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
                crate::qwen4_loader::dequant_table_row(
                    ple.table_type,
                    &table_bytes[roff..roff + row_bytes],
                    &mut ple_dst[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                )?;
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
            let mut pco = self.sc.conv_out.ptr(0);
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
            let mut pq = self.sc.conv_out.ptr(0);
            let mut pk = self.sc.conv_out.ptr(0) + qk_bytes;
            let mut pv = self.sc.conv_out.ptr(0) + 2 * qk_bytes;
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

    pub(crate) fn run_ssm_k1(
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

    pub(crate) fn run_ssm_k2_with_mid(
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
    pub(crate) fn upload_kv_page_tables(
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
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for p in 0..n_pages {
                let want = match branch.kv_k_pages[kv_slot][p].resident_id() {
                    Some(id) => pool.slab_ptr(id),
                    None => 0u64,
                };
                if pbuf[p] != want {
                    pbuf[p] = want;
                    if lo == usize::MAX {
                        lo = p;
                    }
                    hi = p;
                }
            }
            if lo != usize::MAX {
                self.ctx
                    .copy_htod_async(dk + (lo * 8) as u64, &pbuf[lo..=hi], st)?;
            }
        }
        {
            let pbuf = &mut pv_buf.as_mut_slice()[..n_pages];
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for p in 0..n_pages {
                let want = match branch.kv_v_pages[kv_slot][p].resident_id() {
                    Some(id) => pool.slab_ptr(id),
                    None => 0u64,
                };
                if pbuf[p] != want {
                    pbuf[p] = want;
                    if lo == usize::MAX {
                        lo = p;
                    }
                    hi = p;
                }
            }
            if lo != usize::MAX {
                self.ctx
                    .copy_htod_async(dv + (lo * 8) as u64, &pbuf[lo..=hi], st)?;
            }
        }
        {
            let pbuf = &mut pi_buf.as_mut_slice()[..n_pages];
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for p in 0..n_pages {
                let id = branch.idx_pooled_k_pages[kv_slot][p]
                    .resident_id()
                    .ok_or("unhydrated idx page in upload_kv_page_tables")?;
                let want = pool.slab_ptr(id);
                if pbuf[p] != want {
                    pbuf[p] = want;
                    if lo == usize::MAX {
                        lo = p;
                    }
                    hi = p;
                }
            }
            if lo != usize::MAX {
                self.ctx
                    .copy_htod_async(di + (lo * 8) as u64, &pbuf[lo..=hi], st)?;
            }
        }
        Ok(())
    }

    /// V72 planner-driven tier step for one QSA slot: LRU touch, per-step
    /// protection, NVMe + DDR5 hydration of the win pages, the global
    /// demotion pass (this branch's victims only), the quota-floor check, and
    /// lossless over-fetch prefetch. Planner desync errors are surfaced —
    /// they are wiring bugs and must fail loudly, never silently degrade.
    /// V73 fail-soft wrapper: any tier error (transport quota/IO, corrupt block,
    /// planner fault) degrades the branch to the legacy DDR5-only path instead
    /// of aborting generation. The cold `SpilledNvme` pages are read back into
    /// DDR5, the tier is detached, and this step's win pages are hydrated from
    /// DDR5 so attention proceeds. Only an unreadable block (corrupt/dead store)
    /// surfaces a controlled error — that data is regenerable via ledger replay.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn kv_planner_tier_step(
        &mut self,
        branch: &mut HybridCowBranch,
        tier: &NvmeTierCtx,
        kv_slot: usize,
        prot: &[bool],
        win_pages: &[usize],
        clock: u64,
        slot_tbl: usize,
        pool: &mut GpuSlabPool<'ctx>,
        kv_dim: usize,
        count_quota_floor: bool,
    ) -> Result<(), String> {
        match self.kv_planner_tier_step_inner(
            branch,
            tier,
            kv_slot,
            prot,
            win_pages,
            clock,
            slot_tbl,
            pool,
            kv_dim,
            count_quota_floor,
        ) {
            Ok(()) => Ok(()),
            Err(e) => {
                eprintln!("askel: NVMe KV tier degraded to DDR5-only: {e}");
                branch.recover_nvme_to_ddr5()?;
                let st = self.stream.stream;
                let hyd =
                    branch.hydrate_kv_pages(self.ctx, st, pool, kv_slot, win_pages, kv_dim, clock)?;
                self.kv_pages_hydrated_from_ddr5 += hyd as u64;
                if hyd > 0 {
                    self.upload_kv_page_tables(kv_slot, slot_tbl, pool, branch)?;
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn kv_planner_tier_step_inner(
        &mut self,
        branch: &mut HybridCowBranch,
        tier: &NvmeTierCtx,
        kv_slot: usize,
        prot: &[bool],
        win_pages: &[usize],
        clock: u64,
        slot_tbl: usize,
        pool: &mut GpuSlabPool<'ctx>,
        kv_dim: usize,
        count_quota_floor: bool,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        let bid = tier.branch_id;
        let slot32 = kv_slot as u32;

        // Grow the planner residency tables to the branch's CURRENT page count
        // (registration seeds `max_pages = 1`; prefill/decode allocations grow
        // it — the planner must see every page before it can plan).
        let max_pages = branch
            .kv_k_pages
            .iter()
            .map(|l| l.len())
            .max()
            .unwrap_or(1)
            .max(1);
        tier.planner
            .grow_branch(bid, branch.kv_k_pages.len(), max_pages)
            .map_err(|e| format!("kv_planner_tier_step grow_branch(slot={kv_slot}): {e}"))?;

        // Reap async prefetch completions into staging so this step's
        // `take_staged` can hit (non-blocking peek; bounded wait only when
        // completions are outstanding). Best-effort: sync reads cover misses.
        let _ = tier.transport.prefetch_poll();

        // 1. LRU freshness: the win pages are the hottest right now.
        let win_u32: Vec<u32> = win_pages.iter().map(|&p| p as u32).collect();
        tier.planner.touch(bid, slot32, &win_u32)?;

        // 2. Protection mirrors `spill_lru_to_budget`: the appending page +
        //    this step's win pages on the current slot, tail-2 on every other
        //    slot. Protection is per-step (`plan_demotions` clears it after
        //    victim selection).
        let prot_pages: Vec<u32> = prot
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p)
            .map(|(i, _)| i as u32)
            .collect();
        tier.planner.protect(bid, slot32, &prot_pages)?;
        for (s, pages) in branch.kv_k_pages.iter().enumerate() {
            if s == kv_slot || pages.is_empty() {
                continue;
            }
            let tail: Vec<u32> = (pages.len().saturating_sub(2)..pages.len())
                .map(|p| p as u32)
                .collect();
            tier.planner.protect(bid, s as u32, &tail)?;
        }

        // 3. Hydrate win pages: NVMe block tier first (staging hits + one
        //    batched sync read), then DDR5 for `SpilledHost` pages.
        let (n_nvme, _stall_us) = branch.hydrate_kv_pages_from_blocks(
            self.ctx,
            st,
            pool,
            kv_slot,
            win_pages,
            kv_dim,
            clock,
        )?;
        let n_ddr5 = branch.hydrate_kv_pages(self.ctx, st, pool, kv_slot, win_pages, kv_dim, clock)?;
        self.kv_pages_hydrated_from_ddr5 += n_ddr5 as u64;
        if n_nvme + n_ddr5 > 0 {
            self.upload_kv_page_tables(kv_slot, slot_tbl, pool, branch)?;
        }

        // 3b. V74: report branch-side page states for the win set and the
        //     slot tail. Pages the engine appends during decode register
        //     `Absent` in the planner; without this sync they never become
        //     Resident there, so the budget planner sees an empty working set
        //     (V72 Gate-2 run 1: the tier never engaged).
        let mut sync_pages: Vec<u32> = win_u32.clone();
        let n_pages_cur = branch.kv_k_pages[kv_slot].len();
        for p in n_pages_cur.saturating_sub(2)..n_pages_cur {
            let p32 = p as u32;
            if !sync_pages.contains(&p32) {
                sync_pages.push(p32);
            }
        }
        branch.sync_planner_pages(tier, kv_slot, &sync_pages)?;

        // 4. Quota floor (paper: resident quota below ~8K tokens/request
        //    degrades 3.8-5.6x) — counted once per decode step, on the first
        //    QSA slot of the step. Prefill chunks pass `false` (the floor is a
        //    decode working-set property, not a prefill one).
        if count_quota_floor && kv_slot == 0 {
            tier.planner.note_quota_floor(branch.resident_kv_page_pairs());
        }

        // 5. Global demotion pass. Victims for OTHER branches stay unexecuted:
        //    they left the LRU at plan time and re-enter on their next touch
        //    (self-healing), so single-branch decode executes only this
        //    branch's victims.
        let plan = tier.planner.plan_demotions()?;
        let mine: Vec<DemoteVictim> = plan
            .hbm_victims
            .iter()
            .chain(plan.nvme_victims.iter())
            .filter(|v| v.branch == bid)
            .copied()
            .collect();
        if !mine.is_empty() {
            let (n_ddr5_moved, _n_nvme_moved) = branch.demote_pages(self.ctx, st, pool, kv_dim, &mine)?;
            self.kv_pages_spilled_to_ddr5 += n_ddr5_moved as u64;
        }

        // 6. Lossless over-fetch: predict the NEXT step's win set (union of
        //    this step's pages, the last step's, warm-up, ±1-page neighbors),
        //    budget-capped, submitted async into the store's staging ring.
        //    Predictions never change attention's selections — a mispredict
        //    costs bandwidth only, never accuracy.
        let prefetch = tier.planner.plan_prefetch(bid, slot32, &win_u32)?;
        if !prefetch.is_empty() {
            let keys: Vec<BlockKey> = prefetch.iter().map(|&(_, k)| k).collect();
            // Best-effort: prefetch is lossless over-fetch, so a submit failure
            // only costs bandwidth (sync reads cover the misses) — never abort.
            match tier.transport.prefetch_submit(&keys) {
                Ok(accepted) => tier.planner.note_prefetch_submitted(accepted),
                Err(e) => eprintln!("askel: NVMe prefetch submit skipped ({e}); sync reads cover misses"),
            }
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

                // V22/V72 Live GDDR7 <-> DDR5 <-> NVMe on-demand hydration of winning QSA
                // Top-2048 pages. A planner-attached branch runs the global tier step;
                // otherwise the legacy per-branch DDR5 budget path (skip scan/alloc
                // completely when KV paging is unbounded and 0 pages are spilled).
                if let Some(tier) = branch.nvme.clone() {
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
                    self.kv_planner_tier_step(
                        branch,
                        &tier,
                        kv_slot,
                        &prot,
                        &win_pages,
                        clock,
                        slot_tbl,
                        pool,
                        kv_dim,
                        true,
                    )?;
                } else if self.kv_vram_page_budget < usize::MAX || branch.spilled_kv_page_pairs() > 0 {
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
        if p_kept == 0
            && (self.kv_vram_page_budget < usize::MAX
                || branch.spilled_kv_page_pairs() > 0
                || branch.nvme.is_some())
        {
            self.kv_access_clock += 1;
            let clock = self.kv_access_clock;
            let all_p: Vec<usize> = (0..=page_idx).collect();
            if let Some(tier) = branch.nvme.clone() {
                // Planner path: dense attention reads every page, so the whole
                // range is both the win set and protected from demotion.
                let mut prot = vec![false; branch.kv_k_pages[kv_slot].len()];
                for &p in &all_p {
                    if p < prot.len() {
                        prot[p] = true;
                    }
                }
                self.kv_planner_tier_step(
                    branch,
                    &tier,
                    kv_slot,
                    &prot,
                    &all_p,
                    clock,
                    slot_tbl,
                    pool,
                    kv_dim,
                    true,
                )?;
            } else {
                let hyd = branch.hydrate_kv_pages(self.ctx, st, pool, kv_slot, &all_p, kv_dim, clock)?;
                self.kv_pages_hydrated_from_ddr5 += hyd as u64;
                if hyd > 0 {
                    self.upload_kv_page_tables(kv_slot, slot_tbl, pool, branch)?;
                }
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

    pub(crate) fn run_full_attn_k1(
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

    pub(crate) fn run_full_attn_k2_with_mid(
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

        let rope0 = branch.rope_pos;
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
            rope0,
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
            rope0 + 1,
            pos0 + 1,
            1,
            false,
            pool,
            branch,
        )?;
        self.launch_gemv2_raw(w.attn_output.0, w.attn_output.1, &self.sc.attn_out, &self.sc.layer_out, n_embd, q_dim)
    }

    pub(crate) fn launch_indirect_cached_moe_k2_concurrent(
        &self,
        cache_layer: usize,
        g_type: GgmlType,
        d_type: GgmlType,
        up_off_in_slot: u64,
        down_off_in_slot: u64,
    ) -> Result<(), String> {
        if !self.use_mmvq || g_type == GgmlType::Bf16 || d_type == GgmlType::Bf16 {
            self.launch_indirect_cached_moe_slot(cache_layer, g_type, d_type, up_off_in_slot, down_off_in_slot, 0)?;
            return self.launch_indirect_cached_moe_slot(cache_layer, g_type, d_type, up_off_in_slot, down_off_in_slot, 1);
        }
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_exp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;

        let f_gu = match g_type {
            GgmlType::Q4K => self.k.moe_ind_gu_q4k_2slot,
            GgmlType::Q5K => self.k.moe_ind_gu_q5k_2slot,
            GgmlType::Q6K => self.k.moe_ind_gu_q6k_2slot,
            GgmlType::Q8_0 => self.k.moe_ind_gu_q80_2slot,
            other => return Err(format!("unsupported indirect 2-slot gate/up type {other:?}")),
        };
        let f_dn = match d_type {
            GgmlType::Q4K => self.k.moe_ind_dn_q4k_2slot,
            GgmlType::Q5K => self.k.moe_ind_dn_q5k_2slot,
            GgmlType::Q6K => self.k.moe_ind_dn_q6k_2slot,
            GgmlType::Q5_1 => self.k.moe_ind_dn_q51_2slot,
            GgmlType::Q8_0 => self.k.moe_ind_dn_q80_2slot,
            other => return Err(format!("unsupported indirect 2-slot down type {other:?}")),
        };
        {
            let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
            let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
            let mut uo = up_off_in_slot;
            let mut psl0 = self.sc.hit_slots.ptr(0);
            let mut psl1 = self.sc.hit_slots.ptr(1);
            let mut px0 = self.sc.cur_q8.ptr(0);
            let mut px1 = self.sc.cur_q8.ptr(1);
            let mut pi0 = self.sc.ind_inter.ptr(0);
            let mut pi1 = self.sc.ind_inter.ptr(1);
            let mut nf = n_ff as i32;
            let mut nc = n_embd as i32;
            let mut a: [*mut c_void; 11] = [
                &mut pa as *mut _ as *mut c_void,
                &mut ss as *mut _ as *mut c_void,
                &mut uo as *mut _ as *mut c_void,
                &mut psl0 as *mut _ as *mut c_void,
                &mut psl1 as *mut _ as *mut c_void,
                &mut px0 as *mut _ as *mut c_void,
                &mut px1 as *mut _ as *mut c_void,
                &mut pi0 as *mut _ as *mut c_void,
                &mut pi1 as *mut _ as *mut c_void,
                &mut nf as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, f_gu, [n_ff.div_ceil(4) as u32, top_k as u32, 2], [128, 1, 1], 0, &mut a)?;
        }
        self.launch_quantize_q8_1_dual(
            self.sc.ind_inter.ptr(0),
            self.sc.ind_inter_q8.ptr(0),
            self.sc.ind_inter.ptr(1),
            self.sc.ind_inter_q8.ptr(1),
            top_k,
            n_ff,
            2,
        )?;
        {
            let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
            let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
            let mut doff = down_off_in_slot;
            let mut psl0 = self.sc.hit_slots.ptr(0);
            let mut psl1 = self.sc.hit_slots.ptr(1);
            let mut pwt0 = self.sc.top_wts.ptr(0);
            let mut pwt1 = self.sc.top_wts.ptr(1);
            let mut pi0 = self.sc.ind_inter_q8.ptr(0);
            let mut pi1 = self.sc.ind_inter_q8.ptr(1);
            let mut po0 = self.sc.moe_gpu_acc.ptr(0);
            let mut po1 = self.sc.moe_gpu_acc.ptr(1);
            let mut tk = top_k as i32;
            let mut nr = n_embd as i32;
            let mut nc = n_ff as i32;
            let mut a: [*mut c_void; 14] = [
                &mut pa as *mut _ as *mut c_void,
                &mut ss as *mut _ as *mut c_void,
                &mut doff as *mut _ as *mut c_void,
                &mut psl0 as *mut _ as *mut c_void,
                &mut psl1 as *mut _ as *mut c_void,
                &mut pwt0 as *mut _ as *mut c_void,
                &mut pwt1 as *mut _ as *mut c_void,
                &mut pi0 as *mut _ as *mut c_void,
                &mut pi1 as *mut _ as *mut c_void,
                &mut po0 as *mut _ as *mut c_void,
                &mut po1 as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, f_dn, [n_embd.div_ceil(4) as u32, 1, 2], [128, 1, 1], 0, &mut a)
        }
    }

    pub(crate) fn launch_indirect_cached_moe_slot(
        &self,
        cache_layer: usize,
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

        if self.use_mmvq && g_type != GgmlType::Bf16 && d_type != GgmlType::Bf16 {
            let f_gu = match g_type {
                GgmlType::Q4K => self.k.moe_ind_gu_q4k_dp4a,
                GgmlType::Q5K => self.k.moe_ind_gu_q5k_dp4a,
                GgmlType::Q6K => self.k.moe_ind_gu_q6k_dp4a,
                GgmlType::Q8_0 => self.k.moe_ind_gu_q80_dp4a,
                other => return Err(format!("unsupported indirect gate/up type {other:?}")),
            };
            let f_dn = match d_type {
                GgmlType::Q4K => self.k.moe_ind_dn_q4k_dp4a,
                GgmlType::Q5K => self.k.moe_ind_dn_q5k_dp4a,
                GgmlType::Q6K => self.k.moe_ind_dn_q6k_dp4a,
                GgmlType::Q5_1 => self.k.moe_ind_dn_q51_dp4a,
                GgmlType::Q8_0 => self.k.moe_ind_dn_q80_dp4a,
                other => return Err(format!("unsupported indirect down type {other:?}")),
            };
            {
                let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
                let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
                let mut uo = up_off_in_slot;
                let mut psl = self.sc.hit_slots.ptr(slot);
                let mut px = self.sc.cur_q8.ptr(slot);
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
            self.launch_quantize_q8_1(self.sc.ind_inter.ptr(slot), self.sc.ind_inter_q8.ptr(slot), top_k, n_ff)?;
            {
                let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
                let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
                let mut doff = down_off_in_slot;
                let mut psl = self.sc.hit_slots.ptr(slot);
                let mut pwt = self.sc.top_wts.ptr(slot);
                let mut pi = self.sc.ind_inter_q8.ptr(slot);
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
                return self.ctx.launch_on(st, f_dn, [n_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a);
            }
        }

        let f_gu = match g_type {
            GgmlType::Q4K => self.k.moe_ind_gu_q4k,
            GgmlType::Q5K => self.k.moe_ind_gu_q5k,
            GgmlType::Q6K => self.k.moe_ind_gu_q6k,
            GgmlType::Q8_0 => self.k.moe_ind_gu_q80,
            GgmlType::Bf16 => self.k.moe_ind_gu_bf16,
            other => return Err(format!("unsupported indirect gate/up type {other:?}")),
        };
        let f_dn = match d_type {
            GgmlType::Q4K => self.k.moe_ind_dn_q4k,
            GgmlType::Q5K => self.k.moe_ind_dn_q5k,
            GgmlType::Q6K => self.k.moe_ind_dn_q6k,
            GgmlType::Q5_1 => self.k.moe_ind_dn_q51,
            GgmlType::Q8_0 => self.k.moe_ind_dn_q80,
            GgmlType::Bf16 => self.k.moe_ind_dn_bf16,
            other => return Err(format!("unsupported indirect down type {other:?}")),
        };

        // 1. Single 2D-grid launch (`160 × 10 = 1,600` CTAs across all 170 RTX 5090 SMs!)
        {
            let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
            let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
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
            let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
            let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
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

    pub(crate) fn run_hybrid_moe_k1(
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

        let fully_resident = self.hot_cache.is_layer_fully_resident(cache_layer);
        let (g_view, u_view, d_view, shexp_gi_ptr, up_off, down_off) = {
            let ffn = if is_mtp {
                &self.mtp.as_ref().unwrap().block.ffn
            } else {
                &self.layers[layer_idx].ffn
            };
            if let HybridFfn::Dense(d) = ffn {
                self.run_dense_ffn_k1(d)?;
                return Ok(());
            }
            let moe = ffn.as_moe()?;
            // 1. Router + 256-thread parallel Top-K + fused GPU-resident slot lookup (1 launch!)
            self.launch_gemv(&moe.gate_inp, self.sc.cur.ptr(0), self.sc.router_logits.ptr(0), n_exp, n_embd)?;
            self.launch_moe_router_lookup(0, cache_layer, self.sc.miss_cnt.ptr(0), 0)?;
            if !fully_resident {
                // Copy ONLY 4-byte `miss_cnt` and record `ev_lookup` BEFORE launching shexp + indirect MoE!
                self.ctx.copy_dtoh_async(self.pin.miss_cnt[0].as_mut_slice(), self.sc.miss_cnt.ptr(0), st)?;
                self.ctx.record_event(&self.ev_lookup, st)?;
            }

            // Launch GPU shared expert asynchronously BEHIND `ev_lookup`!
            self.launch_gemv(&moe.shexp_gate, self.sc.cur.ptr(0), self.sc.shexp_g.ptr(0), n_sh, n_embd)?;
            self.launch_gemv(&moe.shexp_up, self.sc.cur.ptr(0), self.sc.shexp_u.ptr(0), n_sh, n_embd)?;
            self.launch_swiglu_down_k1(
                self.sc.shexp_g.ptr(0),
                self.sc.shexp_u.ptr(0),
                &moe.shexp_down,
                self.sc.shexp_d.ptr(0),
                0,
                n_sh,
                n_embd,
            )?;
            (moe.gate_exps, moe.up_exps, moe.down_exps, moe.shexp_gate_inp.ptr, moe.up_off_in_slot, moe.down_off_in_slot)
        };

        let n_misses = if fully_resident {
            0usize
        } else {
            // Wait ONLY for the 4-byte `miss_cnt` event (while GPU is ALREADY running shexp!)
            let t_sw = Instant::now();
            self.ctx.sync_event(&self.ev_lookup)?;
            *sync_wait_ms += t_sw.elapsed().as_secs_f64() * 1000.0;
            self.pin.miss_cnt[0].as_slice()[0] as usize
        };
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
                self.launch_indirect_cached_moe_slot(cache_layer, g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
            } else {
                // USB4/TB5 stall-free path: run cached hits on GPU + evaluate misses on 24-thread
                // AVX-512 CPU (`< 0.5 ms` + `10 KiB` H2D instead of `5.5 ms/expert` USB4 promotion!).
                self.launch_indirect_cached_moe_slot(cache_layer, g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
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
            self.launch_indirect_cached_moe_slot(cache_layer, g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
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

    pub(crate) fn launch_moe_router_lookup(
        &self,
        slot: usize,
        cache_layer: usize,
        miss_cnt_ptr: CUdeviceptr,
        total_misses_ptr: CUdeviceptr,
    ) -> Result<(), String> {
        let mut prl = self.sc.router_logits.ptr(slot);
        let mut ptbl = self.hot_cache.layer_table_ptr(cache_layer);
        let mut pti = self.sc.top_ids.ptr(slot);
        let mut ptw = self.sc.top_wts.ptr(slot);
        let mut psl = self.sc.hit_slots.ptr(slot);
        let mut pmc = miss_cnt_ptr;
        let mut ptm = total_misses_ptr;
        let mut ne = self.cfg.expert_count as i32;
        let mut tk = self.cfg.expert_used_count as i32;
        let mut a: [*mut c_void; 9] = [
            &mut prl as *mut _ as *mut c_void,
            &mut ptbl as *mut _ as *mut c_void,
            &mut pti as *mut _ as *mut c_void,
            &mut ptw as *mut _ as *mut c_void,
            &mut psl as *mut _ as *mut c_void,
            &mut pmc as *mut _ as *mut c_void,
            &mut ptm as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        self.ctx
            .launch_on(self.stream.stream, self.k.moe_router_lookup, [1, 1, 1], [256, 1, 1], 0, &mut a)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_swiglu_down_k1(
        &self,
        gate_ptr: CUdeviceptr,
        up_ptr: CUdeviceptr,
        down_w: & crate::kernels::GpuTensor<'ctx>,
        out_ptr: CUdeviceptr,
        slot: usize,
        n_ff: usize,
        n_embd: usize,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        if self.use_mmvq && n_ff % 32 == 0 {
            let mut pg = gate_ptr;
            let mut pu = up_ptr;
            let mut pq8 = self.sc.x_q8.ptr(slot);
            let mut n = n_ff as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut pq8 as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx
                .launch_on(st, self.k.swiglu_q8_1, [(n_ff / 32) as u32, 1, 1], [32, 1, 1], 0, &mut a)?;
            return self.launch_gemv_q8_ready(down_w, gate_ptr, out_ptr, slot, n_embd, n_ff);
        }
        let mut pg = gate_ptr;
        let mut pu = up_ptr;
        let mut n = n_ff as i32;
        let mut a: [*mut c_void; 3] = [
            &mut pg as *mut _ as *mut c_void,
            &mut pu as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        self.ctx
            .launch_on(st, self.k.swiglu, [n_ff.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        self.launch_gemv(down_w, gate_ptr, out_ptr, n_embd, n_ff)
    }

    pub(crate) fn launch_swiglu_down_k2(
        &self,
        gate: &crate::kernels::DualBuf<'ctx>,
        up: &crate::kernels::DualBuf<'ctx>,
        down_w: &crate::kernels::GpuTensor<'ctx>,
        out: &crate::kernels::DualBuf<'ctx>,
        n_ff: usize,
        n_embd: usize,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        if self.use_mmvq && n_ff % 32 == 0 {
            for slot in 0..2 {
                let mut pg = gate.ptr(slot);
                let mut pu = up.ptr(slot);
                let mut pq8 = self.sc.x_q8.ptr(slot);
                let mut n = n_ff as i32;
                let mut a: [*mut c_void; 4] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut pq8 as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                self.ctx
                    .launch_on(st, self.k.swiglu_q8_1, [(n_ff / 32) as u32, 1, 1], [32, 1, 1], 0, &mut a)?;
            }
            return self.launch_gemv2_q8_ready(down_w, gate, out, n_embd, n_ff);
        }
        for slot in 0..2 {
            let mut pg = gate.ptr(slot);
            let mut pu = up.ptr(slot);
            let mut n = n_ff as i32;
            let mut a: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx
                .launch_on(st, self.k.swiglu, [n_ff.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv2(down_w, gate, out, n_embd, n_ff)
    }

    /// Zero-Per-Layer-Sync Speculative Fast-Path MoE (`K=1`):
    pub(crate) fn run_dense_ffn_k1(&self, d: &GpuDenseFfn<'ctx>) -> Result<(), String> {
        self.launch_ffn_gu_swiglu_down_k1(
            &d.gate,
            &d.up,
            &d.down,
            self.sc.layer_out.ptr(0),
            d.n_ff,
            self.cfg.n_embd,
        )
    }

    pub(crate) fn run_dense_ffn_k2(&self, d: &GpuDenseFfn<'ctx>) -> Result<(), String> {
        self.launch_ffn_gu_swiglu_down_k2(
            &d.gate,
            &d.up,
            &d.down,
            &self.sc.layer_out,
            d.n_ff,
            self.cfg.n_embd,
        )
    }

    /// Atomically increments `d_total_misses` on any miss — ZERO host synchronization!
    pub(crate) fn run_moe_zero_sync_k1(&self, layer_idx: usize) -> Result<(), String> {
        self.run_moe_zero_sync_layer_k1(&self.layers[layer_idx].ffn, layer_idx)
    }

    /// Zero-Per-Layer-Sync Speculative Fast-Path MoE (`K=2`):
    /// Atomically increments `d_total_misses` for BOTH tokens — ZERO host synchronization!
    pub(crate) fn run_moe_zero_sync_k2(&self, layer_idx: usize) -> Result<(), String> {
        if let HybridFfn::Dense(ref d) = self.layers[layer_idx].ffn {
            return self.run_dense_ffn_k2(d);
        }
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_sh = self.cfg.n_ff_shexp;
        let moe = self.layers[layer_idx].ffn.as_moe()?;

        self.launch_gemv2(&moe.gate_inp, &self.sc.cur, &self.sc.router_logits, n_exp, n_embd)?;
        self.launch_moe_router_lookup_2slot(layer_idx, 0, 0, self.sc.total_misses.ptr, 2)?;

        self.launch_ffn_gu_swiglu_down_k2(
            &moe.shexp_gate,
            &moe.shexp_up,
            &moe.shexp_down,
            &self.sc.shexp_d,
            n_sh,
            n_embd,
        )?;

        self.launch_indirect_cached_moe_k2_concurrent(
            layer_idx,
            moe.gate_exps.ggml_type,
            moe.down_exps.ggml_type,
            moe.up_off_in_slot,
            moe.down_off_in_slot,
        )?;

        self.launch_moe_merge_2slot(moe.shexp_gate_inp.ptr, 1, 0, 0, 2)
    }

    pub(crate) fn run_hybrid_moe_k2(&mut self, layer_idx: usize) -> Result<(), String> {
        if let HybridFfn::Dense(ref d) = self.layers[layer_idx].ffn {
            self.last_k2_misses = 0;
            return self.run_dense_ffn_k2(d);
        }
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;

        let fully_resident = self.hot_cache.is_layer_fully_resident(layer_idx);
        let (g_view, u_view, d_view, shexp_gi_ptr, up_off, down_off) = {
            let moe = self.layers[layer_idx].ffn.as_moe()?;
            // Single GDDR7 read for 512-expert router across K=2!
            self.launch_gemv2(&moe.gate_inp, &self.sc.cur, &self.sc.router_logits, n_exp, n_embd)?;
            for slot in 0..2 {
                self.launch_moe_router_lookup(slot, layer_idx, self.sc.miss_cnt.ptr(slot), 0)?;
                if !fully_resident {
                    self.ctx.copy_dtoh_async(self.pin.miss_cnt[slot].as_mut_slice(), self.sc.miss_cnt.ptr(slot), st)?;
                    self.ctx.copy_dtoh_async(self.pin.top_ids[slot].as_mut_slice(), self.sc.top_ids.ptr(slot), st)?;
                    self.ctx.copy_dtoh_async(self.pin.top_wts[slot].as_mut_slice(), self.sc.top_wts.ptr(slot), st)?;
                    self.ctx.copy_dtoh_async(self.pin.cur_ffn[slot].as_mut_slice(), self.sc.cur.ptr(slot), st)?;
                }
            }
            if !fully_resident {
                self.ctx.record_event(&self.ev_lookup, st)?;
            }

            // Single GDDR7 read for shared expert across K=2!
            self.launch_gemv2(&moe.shexp_gate, &self.sc.cur, &self.sc.shexp_g, n_sh, n_embd)?;
            self.launch_gemv2(&moe.shexp_up, &self.sc.cur, &self.sc.shexp_u, n_sh, n_embd)?;
            self.launch_swiglu_down_k2(&self.sc.shexp_g, &self.sc.shexp_u, &moe.shexp_down, &self.sc.shexp_d, n_sh, n_embd)?;
            (moe.gate_exps, moe.up_exps, moe.down_exps, moe.shexp_gate_inp.ptr, moe.up_off_in_slot, moe.down_off_in_slot)
        };

        // Launch 2D-grid indirect cached MoE for BOTH tokens concurrently (`grid.z = 2`) behind `ev_lookup`!
        self.launch_indirect_cached_moe_k2_concurrent(layer_idx, g_view.ggml_type, d_view.ggml_type, up_off, down_off)?;

        let misses = if fully_resident {
            [0usize, 0usize]
        } else {
            self.ctx.sync_event(&self.ev_lookup)?;
            [
                self.pin.miss_cnt[0].as_slice()[0] as usize,
                self.pin.miss_cnt[1].as_slice()[0] as usize,
            ]
        };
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

    pub(crate) fn maybe_evict_cold_moe_pages(&mut self) -> f64 {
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

    pub(crate) fn launch_argmax_slot(&self, slot: usize) -> Result<(), String> {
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
        let moe = self.layers[layer_idx].ffn.as_moe()?;
        let g_view = moe.gate_exps;
        let u_view = moe.up_exps;
        let d_view = moe.down_exps;
        let up_off = moe.up_off_in_slot;
        let down_off = moe.down_off_in_slot;

        let x: Vec<f32> = (0..n_embd).map(|i| (((i * 29) % 97) as f32 - 48.0) * 0.015).collect();
        self.pin.cur_ffn[0].as_mut_slice().copy_from_slice(&x);
        self.ctx.copy_htod_async(self.sc.cur.ptr(0), self.pin.cur_ffn[0].as_slice(), st)?;
        if self.use_mmvq {
            self.launch_quantize_q8_1(self.sc.cur.ptr(0), self.sc.cur_q8.ptr(0), 1, n_embd)?;
        }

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
        self.launch_indirect_cached_moe_slot(layer_idx, g_view.ggml_type, d_view.ggml_type, up_off, down_off, 0)?;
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
                self.run_full_attn_k1(kv_slot, wr, branch.rope_pos, pos, pool, branch)?;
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
        branch.rope_pos += 1;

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
                self.run_full_attn_k1(kv_slot, wr, branch.rope_pos, pos, pool, branch)?;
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
            branch.rope_pos += 1;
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
            branch_mid.rope_pos += 1;
            branch.token_history.push(tok0);
            branch.token_history.push(tok1);
            branch.tokens_committed += 2;
            branch.rope_pos += 2;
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
        branch_mid.rope_pos += 1;
        branch.token_history.push(tok0);
        branch.token_history.push(tok1);
        branch.tokens_committed += 2;
        branch.rope_pos += 2;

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
        if let Some(res) = self.try_run_mtp_draft_graph(next_tok, res_slot, trunk_pos, pool, branch)? {
            return Ok(res);
        }
        self.ctx.set_current()?;
        let t0 = Instant::now();
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let st = self.stream.stream;
        let mut cm = 0.0f64;
        let mut sw = 0.0f64;

        self.lookup_token_embd_into(next_tok, 0)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;

        if self.use_mmvq && n_embd % 32 == 0 {
            self.launch_mtp_eh_proj_all4(res_slot)?;
        } else {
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

        let ohc = self
            .mtp
            .as_ref()
            .and_then(|m| m.head_hc.as_ref())
            .or(self.output_hc.as_ref())
            .ok_or("stage has no output_hc")?;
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
        let prof = askel_runtime::askel_env_os("PROFILE").is_some();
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
        branch_mid.rope_pos += 1;
        branch.token_history.push(tok0);
        branch.token_history.push(tok1);
        branch.tokens_committed += 2;
        branch.rope_pos += 2;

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
                self.run_full_attn_k1(kv_slot, wr, branch.rope_pos, pos, pool, branch)?;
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
        branch.rope_pos += 1;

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
                self.run_full_attn_k1(kv_slot, wr, branch.rope_pos, pos, pool, branch)?;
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
                let shexp_gi_ptr = self.layers[il].ffn.as_moe()?.shexp_gate_inp.ptr;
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
        branch.rope_pos += 1;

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
                let Ok(m) = self.layers[layer_idx].ffn.as_moe() else {
                    continue;
                };
                m
            } else if let Some(ref mtp) = self.mtp {
                let Ok(m) = mtp.block.ffn.as_moe() else {
                    continue;
                };
                m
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
}

/// Deterministic xorshift64*-seeded `(temperature, top_p)` nucleus sampler (`V24`).
///
/// When `temperature <= 0.0`, returns exact greedy argmax matching the GPU argmax kernel.
/// When `temperature > 0.0`, applies temperature scaling + top-p nucleus truncation with a
/// reproducible xorshift64* PRNG so `K=3` CoW candidate branches explore distinct trajectories
/// while remaining 100% deterministic across runs.
#[derive(Debug, Clone)]
pub struct SeededSampler {
    pub temperature: f32,
    pub top_p: f32,
    state: u64,
}

impl SeededSampler {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            state: 1,
        }
    }

    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15u64;
        if s == 0 {
            s = 0xD1B5_4A32_D192_ED03u64;
        }
        Self {
            temperature: temperature.max(0.0),
            top_p: top_p.clamp(1e-4, 1.0),
            state: s,
        }
    }

    #[inline]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1Du64)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample_logits(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        if self.temperature <= 0.0 || !best_val.is_finite() {
            return best_idx as u32;
        }

        let inv_t = 1.0 / self.temperature;
        let cutoff = best_val - 14.0 * self.temperature;
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v >= cutoff {
                cands.push((i as u32, ((v - best_val) * inv_t).exp()));
            }
        }
        if cands.is_empty() {
            return best_idx as u32;
        }
        // Sort descending by unnormalized probability (tie-break by token id for determinism).
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let total_w: f32 = cands.iter().map(|&(_, w)| w).sum();
        if total_w <= 0.0 || !total_w.is_finite() {
            return best_idx as u32;
        }
        let p_thresh = self.top_p * total_w;
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, w) in &cands {
            cum += w;
            keep += 1;
            if cum >= p_thresh {
                break;
            }
        }
        let nucleus = &cands[..keep.max(1)];
        let target = self.next_f32() * cum;
        let mut acc = 0.0f32;
        for &(tok, w) in nucleus {
            acc += w;
            if acc >= target {
                return tok;
            }
        }
        nucleus.last().map(|&(t, _)| t).unwrap_or(best_idx as u32)
    }
}

#[cfg(test)]
mod sampler_tests {
    use super::*;

    #[test]
    fn seeded_sampler_greedy_determinism_diversity_and_top_p() {
        let logits = vec![1.0, 4.2, 4.1, 4.0, 0.5, -5.0];

        // 1. T=0.0 is exact greedy argmax
        let mut g = SeededSampler::greedy();
        for _ in 0..8 {
            assert_eq!(g.sample_logits(&logits), 1);
        }

        // 2. Identical (T, top_p, seed) produces identical sequence
        let mut s1a = SeededSampler::new(0.65, 0.92, 1);
        let mut s1b = SeededSampler::new(0.65, 0.92, 1);
        let seq_a: Vec<u32> = (0..32).map(|_| s1a.sample_logits(&logits)).collect();
        let seq_b: Vec<u32> = (0..32).map(|_| s1b.sample_logits(&logits)).collect();
        assert_eq!(seq_a, seq_b);

        // 3. Distinct seeds produce distinct draws
        let mut s2 = SeededSampler::new(0.65, 0.92, 2);
        let seq_c: Vec<u32> = (0..32).map(|_| s2.sample_logits(&logits)).collect();
        assert_ne!(seq_a, seq_c);

        // 4. Tight top_p excludes low-probability tail tokens (indices 4 and 5)
        let mut s_tight = SeededSampler::new(0.45, 0.85, 7);
        for _ in 0..64 {
            let t = s_tight.sample_logits(&logits);
            assert!(t >= 1 && t <= 3, "unexpected tail token {t}");
        }
    }
}
