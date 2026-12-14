//! Static `CUgraphExec` Capture & Replay (`K=1` & `K=2`, 1-GPU & 2-GPU Stages).
//!
//! Captures the entire `48`-layer (or `24`-layer pipeline stage) transformer graph with
//! indirect device pointer tables (`ptrs_snap`, `ptrs0`, `ptrs1`), zeroing host kernel-launch
//! overhead on cache-hit decode steps and rolling back in `O(1)` on any hot-cache miss.

use std::ffi::c_void;
use std::time::Instant;

use askel_runtime::gguf::GgmlType;
use askel_runtime::qwen4_block::current_vm_rss_mib;

use crate::cuda_driver::{CUdeviceptr, CudaGraphExec};
use crate::engine::{
    GpuFullAttnWeights, GpuMixer, GpuSsmWeights, HybridPle, HybridQwen4V17Engine, K2StepTelemetry,
    MtpDraftResult, StepTelemetry, IDX_POOL_PTR_BASE, IDX_RAW_PTR_BASE, KV_K_PTR_BASE,
    KV_V_PTR_BASE, PLE_PTR_IDX, SSM_CONV_PTR_BASE, SSM_STATE_PTR_BASE,
};
use crate::kernels::{DualBuf, GpuHcMixer, GpuTensor, HybridFfn};
use crate::paged_kv::{KV_PAGE_TOKENS, QSA_BLOCKS_PER_PAGE, QSA_POOL_RATIO, QSA_TOP_K_BLOCKS};
use crate::state_tree::{GpuSlabPool, HybridCowBranch};

impl<'ctx> HybridQwen4V17Engine<'ctx> {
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
                let _ = crate::qwen4_loader::dequant_table_row(
                    ple.table_type,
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

    fn capture_ssm_recurrence_ind_k1(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        dst_ptrs: CUdeviceptr,
        src_ptrs: CUdeviceptr,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let st = self.stream.stream;

        let conv_idx = SSM_CONV_PTR_BASE + ssm_slot;
        let state_idx = SSM_STATE_PTR_BASE + ssm_slot;

        {
            let mut p_src = src_ptrs;
            let mut p_dst0 = dst_ptrs;
            let mut p_dst1 = 0u64;
            let mut si = conv_idx as i32;
            let mut pqkv0 = self.sc.qkv.ptr(0);
            let mut pqkv1 = 0u64;
            let mut pcw = w.ssm_conv1d.ptr;
            let mut pco0 = self.sc.conv_out.ptr(0);
            let mut pco1 = 0u64;
            let mut qd = qkv_dim as i32;
            let mut ck = c.ssm_conv_kernel as i32;
            let mut nt = 1i32;
            let mut a: [*mut c_void; 12] = [
                &mut p_src as *mut _ as *mut c_void,
                &mut p_dst0 as *mut _ as *mut c_void,
                &mut p_dst1 as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut pqkv0 as *mut _ as *mut c_void,
                &mut pqkv1 as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pco0 as *mut _ as *mut c_void,
                &mut pco1 as *mut _ as *mut c_void,
                &mut qd as *mut _ as *mut c_void,
                &mut ck as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.ssm_conv_ind_cow_k12, [qkv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let qk_bytes = (c.ssm_group_count * c.ssm_state_size * 4) as u64;
            let mut p_src = src_ptrs;
            let mut p_dst = dst_ptrs;
            let mut si = state_idx as i32;
            let mut pq = self.sc.conv_out.ptr(0);
            let mut pk = self.sc.conv_out.ptr(0) + qk_bytes;
            let mut pv = self.sc.conv_out.ptr(0) + 2 * qk_bytes;
            let mut pz = self.sc.z_gate.ptr(0);
            let mut pa = self.sc.alpha.ptr(0);
            let mut pb = self.sc.beta.ptr(0);
            let mut psa = w.ssm_a.ptr;
            let mut pdt = w.ssm_dt_bias.ptr;
            let mut psn = w.ssm_norm.ptr;
            let mut py = self.sc.y_inner.ptr(0);
            let mut ng = c.ssm_group_count as i32;
            let mut eps = c.rms_eps;
            if self.use_mmvq && c.ssm_inner_size % 32 == 0 {
                let mut pyq8 = self.sc.x_q8.ptr(0);
                let mut a: [*mut c_void; 16] = [
                    &mut p_src as *mut _ as *mut c_void,
                    &mut p_dst as *mut _ as *mut c_void,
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
                    &mut pyq8 as *mut _ as *mut c_void,
                    &mut ng as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(
                    st,
                    self.k.gdn_rec_ind_cow_q8_1,
                    [c.ssm_time_step_rank as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut a,
                );
            }
            let mut a: [*mut c_void; 15] = [
                &mut p_src as *mut _ as *mut c_void,
                &mut p_dst as *mut _ as *mut c_void,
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
                self.k.gdn_rec_ind_cow,
                [c.ssm_time_step_rank as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut a,
            )
        }
    }

    fn capture_ssm_recurrence_ind_k2(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        src_ptrs: CUdeviceptr,
        dst0_ptrs: CUdeviceptr,
        dst1_ptrs: CUdeviceptr,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let st = self.stream.stream;

        let conv_idx = SSM_CONV_PTR_BASE + ssm_slot;
        let state_idx = SSM_STATE_PTR_BASE + ssm_slot;

        {
            let mut p_src = src_ptrs;
            let mut p_dst0 = dst0_ptrs;
            let mut p_dst1 = dst1_ptrs;
            let mut si = conv_idx as i32;
            let mut pqkv0 = self.sc.qkv.ptr(0);
            let mut pqkv1 = self.sc.qkv.ptr(1);
            let mut pcw = w.ssm_conv1d.ptr;
            let mut pco0 = self.sc.conv_out.ptr(0);
            let mut pco1 = self.sc.conv_out.ptr(1);
            let mut qd = qkv_dim as i32;
            let mut ck = c.ssm_conv_kernel as i32;
            let mut nt = 2i32;
            let mut a: [*mut c_void; 12] = [
                &mut p_src as *mut _ as *mut c_void,
                &mut p_dst0 as *mut _ as *mut c_void,
                &mut p_dst1 as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut pqkv0 as *mut _ as *mut c_void,
                &mut pqkv1 as *mut _ as *mut c_void,
                &mut pcw as *mut _ as *mut c_void,
                &mut pco0 as *mut _ as *mut c_void,
                &mut pco1 as *mut _ as *mut c_void,
                &mut qd as *mut _ as *mut c_void,
                &mut ck as *mut _ as *mut c_void,
                &mut nt as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.ssm_conv_ind_cow_k12, [qkv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut qk_elems = (c.ssm_group_count * c.ssm_state_size) as u64;
            let mut p_src = src_ptrs;
            let mut p_dst0 = dst0_ptrs;
            let mut p_dst1 = dst1_ptrs;
            let mut si = state_idx as i32;
            let mut pco0 = self.sc.conv_out.ptr(0);
            let mut pco1 = self.sc.conv_out.ptr(1);
            let mut pz0 = self.sc.z_gate.ptr(0);
            let mut pz1 = self.sc.z_gate.ptr(1);
            let mut pa0 = self.sc.alpha.ptr(0);
            let mut pa1 = self.sc.alpha.ptr(1);
            let mut pb0 = self.sc.beta.ptr(0);
            let mut pb1 = self.sc.beta.ptr(1);
            let mut psa = w.ssm_a.ptr;
            let mut pdt = w.ssm_dt_bias.ptr;
            let mut psn = w.ssm_norm.ptr;
            let mut py0 = self.sc.y_inner.ptr(0);
            let mut py1 = self.sc.y_inner.ptr(1);
            let (mut pyq0, mut pyq1) = if self.use_mmvq && c.ssm_inner_size % 32 == 0 {
                (self.sc.x_q8.ptr(0), self.sc.x_q8.ptr(1))
            } else {
                (0u64, 0u64)
            };
            let mut ng = c.ssm_group_count as i32;
            let mut eps = c.rms_eps;
            let mut a: [*mut c_void; 22] = [
                &mut p_src as *mut _ as *mut c_void,
                &mut p_dst0 as *mut _ as *mut c_void,
                &mut p_dst1 as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut pco0 as *mut _ as *mut c_void,
                &mut pco1 as *mut _ as *mut c_void,
                &mut qk_elems as *mut _ as *mut c_void,
                &mut pz0 as *mut _ as *mut c_void,
                &mut pz1 as *mut _ as *mut c_void,
                &mut pa0 as *mut _ as *mut c_void,
                &mut pa1 as *mut _ as *mut c_void,
                &mut pb0 as *mut _ as *mut c_void,
                &mut pb1 as *mut _ as *mut c_void,
                &mut psa as *mut _ as *mut c_void,
                &mut pdt as *mut _ as *mut c_void,
                &mut psn as *mut _ as *mut c_void,
                &mut py0 as *mut _ as *mut c_void,
                &mut py1 as *mut _ as *mut c_void,
                &mut pyq0 as *mut _ as *mut c_void,
                &mut pyq1 as *mut _ as *mut c_void,
                &mut ng as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                self.k.gdn_rec_ind_cow_k2_q8_1,
                [c.ssm_time_step_rank as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_full_attn_state_ind_slot(
        &self,
        kv_slot: usize,
        w: &GpuFullAttnWeights<'ctx>,
        slot: usize,
        meta_idx: usize,
        dst_ptrs: CUdeviceptr,
        src_ptrs: CUdeviceptr,
        need_tail_copy: bool,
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
            let n_idx_h = self.indexer_n_head;
            let kpool = w.compress_ratio;
            let top_blocks = (self.indexer_top_k / kpool).min(QSA_TOP_K_BLOCKS);
            if need_tail_copy {
                self.launch_copy_slabs_ind4(
                    dst_ptrs,
                    src_ptrs,
                    &[
                        (IDX_RAW_PTR_BASE + kv_slot, idx_raw_floats),
                        (IDX_POOL_PTR_BASE + kv_slot, idx_pool_page_floats),
                        (KV_K_PTR_BASE + kv_slot, kv_page_floats),
                        (KV_V_PTR_BASE + kv_slot, kv_page_floats),
                    ],
                )?;
            } else {
                self.launch_copy_slab_ind(dst_ptrs, src_ptrs, IDX_RAW_PTR_BASE + kv_slot, idx_raw_floats)?;
            }
            {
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
            // V35 In-Graph GPU QSA Top-K selection (`0` CPU-GPU syncs across `pos > 2,048`!)
            self.launch_gemv(&w.indexer_q_proj, self.sc.cur.ptr(slot), self.sc.idx_q.ptr, n_idx_h * idx_dim, c.n_embd)?;
            {
                let mut pq = self.sc.idx_q.ptr;
                let mut pqn = w.indexer_q_norm.ptr;
                let mut id = idx_dim as i32;
                let mut rd = c.rope_dim as i32;
                let mut pmeta = self.sc.step_meta.ptr;
                let mut midx = (meta_idx + 2) as i32;
                let mut eps = c.rms_eps;
                let mut fb = c.rope_freq_base as f32;
                let mut a: [*mut c_void; 8] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pqn as *mut _ as *mut c_void,
                    &mut id as *mut _ as *mut c_void,
                    &mut rd as *mut _ as *mut c_void,
                    &mut pmeta as *mut _ as *mut c_void,
                    &mut midx as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.head_rope_dyn, [n_idx_h as u32, 1, 1], [idx_dim as u32, 1, 1], 0, &mut a)?;
            }
            {
                let mut pq = self.sc.idx_q.ptr;
                let mut pbs = self.sc.idx_scores.ptr;
                let mut pmeta = self.sc.step_meta.ptr;
                let mut midx = meta_idx as i32;
                let mut kp = kpool as i32;
                let mut itk = self.indexer_top_k as i32;
                let mut tb = top_blocks as i32;
                let mut nih = n_idx_h as i32;
                let mut id = idx_dim as i32;
                let mut a: [*mut c_void; 10] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut p_idx_tbl as *mut _ as *mut c_void,
                    &mut pbs as *mut _ as *mut c_void,
                    &mut pmeta as *mut _ as *mut c_void,
                    &mut midx as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut itk as *mut _ as *mut c_void,
                    &mut tb as *mut _ as *mut c_void,
                    &mut nih as *mut _ as *mut c_void,
                    &mut id as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.qsa_score_pf16_dyn, [64, 1, 1], [128, 1, 1], 0, &mut a)?;
            }
            {
                let mut pbs = self.sc.idx_scores.ptr;
                let mut pkb = self.sc.kept_blocks.ptr;
                let mut pnk = self.sc.qsa_n_kept.ptr;
                let mut pmeta = self.sc.step_meta.ptr;
                let mut midx = meta_idx as i32;
                let mut kp = kpool as i32;
                let mut itk = self.indexer_top_k as i32;
                let mut tb = top_blocks as i32;
                let mut a: [*mut c_void; 8] = [
                    &mut pbs as *mut _ as *mut c_void,
                    &mut pkb as *mut _ as *mut c_void,
                    &mut pnk as *mut _ as *mut c_void,
                    &mut pmeta as *mut _ as *mut c_void,
                    &mut midx as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut itk as *mut _ as *mut c_void,
                    &mut tb as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.qsa_select_top_k, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
        }

        {
            let mut pqg = self.sc.q_and_gate.ptr(slot);
            let mut pqn = w.attn_q_norm.ptr;
            let mut pq = self.sc.q.ptr;
            let mut pg = self.sc.attn_gate.ptr;
            let mut hd = c.head_dim as i32;
            let mut rd = c.rope_dim as i32;
            let mut pmeta = self.sc.step_meta.ptr;
            let mut midx = (meta_idx + 2) as i32;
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
            let mut midx = (meta_idx + 2) as i32;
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

        if need_tail_copy && w.compress_ratio == 0 {
            self.launch_copy_slabs_ind4(
                dst_ptrs,
                src_ptrs,
                &[
                    (KV_K_PTR_BASE + kv_slot, kv_page_floats),
                    (KV_V_PTR_BASE + kv_slot, kv_page_floats),
                ],
            )?;
        }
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
        if w.compress_ratio > 0 {
            if self.use_split_kv {
                let mut pq = self.sc.q.ptr;
                let mut pkb = self.sc.kept_blocks.ptr;
                let mut pnk = self.sc.qsa_n_kept.ptr;
                let mut kp = w.compress_ratio as i32;
                let mut pso = self.sc.split_kv_out.ptr;
                let mut pml = self.sc.split_kv_ml.ptr;
                let mut nh = c.n_head as i32;
                let mut nkv = c.n_head_kv as i32;
                let mut hd = c.head_dim as i32;
                let mut ns = crate::engine::SPLIT_KV_STRIPES as i32;
                let mut pmeta = self.sc.step_meta.ptr;
                let mut midx = meta_idx as i32;
                let mut a: [*mut c_void; 14] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut p_k_tbl as *mut _ as *mut c_void,
                    &mut p_v_tbl as *mut _ as *mut c_void,
                    &mut pkb as *mut _ as *mut c_void,
                    &mut pnk as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut pso as *mut _ as *mut c_void,
                    &mut pml as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut nkv as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut ns as *mut _ as *mut c_void,
                    &mut pmeta as *mut _ as *mut c_void,
                    &mut midx as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(
                    st,
                    self.k.qsa_split_kv_ind,
                    [c.n_head as u32, crate::engine::SPLIT_KV_STRIPES as u32, 1],
                    [128, 1, 1],
                    0,
                    &mut a,
                )?;
                let mut pgate = self.sc.attn_gate.ptr;
                let mut po = self.sc.attn_out.ptr(slot);
                if self.use_mmvq && q_dim % 32 == 0 {
                    let mut pq8 = self.sc.x_q8.ptr(slot);
                    let mut am: [*mut c_void; 8] = [
                        &mut pso as *mut _ as *mut c_void,
                        &mut pml as *mut _ as *mut c_void,
                        &mut pgate as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void,
                        &mut pq8 as *mut _ as *mut c_void,
                        &mut nh as *mut _ as *mut c_void,
                        &mut hd as *mut _ as *mut c_void,
                        &mut ns as *mut _ as *mut c_void,
                    ];
                    return self.ctx.launch_on(
                        st,
                        self.k.qsa_split_kv_merge_gate_q8_1,
                        [c.n_head as u32, 1, 1],
                        [c.head_dim as u32, 1, 1],
                        0,
                        &mut am,
                    );
                }
                let mut am: [*mut c_void; 7] = [
                    &mut pso as *mut _ as *mut c_void,
                    &mut pml as *mut _ as *mut c_void,
                    &mut pgate as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut nh as *mut _ as *mut c_void,
                    &mut hd as *mut _ as *mut c_void,
                    &mut ns as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(
                    st,
                    self.k.qsa_split_kv_merge_gate,
                    [c.n_head as u32, 1, 1],
                    [c.head_dim as u32, 1, 1],
                    0,
                    &mut am,
                );
            }
            let mut pq = self.sc.q.ptr;
            let mut pkb = self.sc.kept_blocks.ptr;
            let mut pnk = self.sc.qsa_n_kept.ptr;
            let mut kp = w.compress_ratio as i32;
            let mut po = self.sc.attn_out.ptr(slot);
            let mut nh = c.n_head as i32;
            let mut nkv = c.n_head_kv as i32;
            let mut hd = c.head_dim as i32;
            let mut pmeta = self.sc.step_meta.ptr;
            let mut midx = meta_idx as i32;
            let mut a: [*mut c_void; 12] = [
                &mut pq as *mut _ as *mut c_void,
                &mut p_k_tbl as *mut _ as *mut c_void,
                &mut p_v_tbl as *mut _ as *mut c_void,
                &mut pkb as *mut _ as *mut c_void,
                &mut pnk as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut pmeta as *mut _ as *mut c_void,
                &mut midx as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.qsa_gqa_pf16_dyn_ind, [c.n_head as u32, 1, 1], [512, 1, 1], 0, &mut a)?;
        } else {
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
        if self.use_mmvq && q_dim % 32 == 0 {
            let mut po = self.sc.attn_out.ptr(slot);
            let mut pg = self.sc.attn_gate.ptr;
            let mut pq8 = self.sc.x_q8.ptr(slot);
            let mut n = q_dim as i32;
            let mut a: [*mut c_void; 4] = [
                &mut po as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pq8 as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(
                st,
                self.k.attn_gate_q8_1,
                [(q_dim / 32) as u32, 1, 1],
                [32, 1, 1],
                0,
                &mut a,
            );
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
        let mut pending_combine = false;
        for il in 0..self.layers.len() {
            if ple_layer_idx == Some(self.layer_start + il) {
                if pending_combine {
                    self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
                    pending_combine = false;
                }
                if let Some(ref ple) = self.ple {
                    self.capture_ple_ind_slot(ple, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                }
            }
            self.launch_hc_combine_mix_slots(
                self.sc.res_hc.ptr(0),
                0,
                pending_combine,
                &self.layers[il].hc_attn,
                1,
            )?;
            match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.launch_mmvq_pair_cur(
                        &w.attn_qkv,
                        &self.sc.qkv,
                        qkv_dim,
                        &w.attn_gate,
                        &self.sc.z_gate,
                        c.ssm_inner_size,
                        n_embd,
                        1,
                    )?;
                    self.launch_f32_pair_cur(
                        &w.ssm_alpha,
                        &self.sc.alpha,
                        c.ssm_time_step_rank,
                        &w.ssm_beta,
                        &self.sc.beta,
                        c.ssm_time_step_rank,
                        n_embd,
                        1,
                    )?;
                    self.capture_ssm_recurrence_ind_k1(*ssm_slot, w, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                    self.launch_gemv_q8_ready(&w.ssm_out, self.sc.y_inner.ptr(0), self.sc.layer_out.ptr(0), 0, n_embd, c.ssm_inner_size)?;
                }
                GpuMixer::FullAttn { kv_slot, w } => {
                    if w.compress_ratio > 0 {
                        self.launch_gemv(&w.indexer_k_proj, self.sc.cur.ptr(0), self.sc.idx_k.ptr(0), self.indexer_head_size, n_embd)?;
                    }
                    self.launch_mmvq_triple_cur(
                        &w.attn_q,
                        &self.sc.q_and_gate,
                        q_dim * 2,
                        &w.attn_k,
                        &self.sc.k,
                        kv_dim,
                        &w.attn_v,
                        &self.sc.v,
                        kv_dim,
                        n_embd,
                        1,
                    )?;
                    self.capture_full_attn_state_ind_slot(*kv_slot, w, 0, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr, false)?;
                    self.launch_gemv_q8_ready(&w.attn_output, self.sc.attn_out.ptr(0), self.sc.layer_out.ptr(0), 0, n_embd, q_dim)?;
                }
            }
            self.launch_hc_combine_mix_slots(
                self.sc.res_hc.ptr(0),
                0,
                true,
                &self.layers[il].hc_ffn,
                1,
            )?;
            self.run_moe_zero_sync_k1(il)?;
            pending_combine = true;
        }

        if compute_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_combine_mix_slots(self.sc.res_hc.ptr(0), 0, pending_combine, ohc, 1)?;
            self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), c.vocab_size, n_embd)?;
            self.launch_argmax_slots(1)?;
        } else if pending_combine {
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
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
            let mut pe0 = self.sc.embd.ptr(0);
            let mut pe1 = self.sc.embd.ptr(1);
            let mut pr0 = self.sc.res_hc.ptr(0);
            let mut pr1 = self.sc.res_hc.ptr(1);
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 6] = [
                &mut pe0 as *mut _ as *mut c_void,
                &mut pe1 as *mut _ as *mut c_void,
                &mut pr0 as *mut _ as *mut c_void,
                &mut pr1 as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_bcast_2slot, [hc_dim.div_ceil(256) as u32, 2, 1], [256, 1, 1], 0, &mut a)?;
        }

        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut pending_combine = false;
        for il in 0..self.layers.len() {
            if ple_layer_idx == Some(self.layer_start + il) {
                if pending_combine {
                    for slot in 0..2 {
                        self.launch_hc_combine(self.sc.res_hc.ptr(slot), self.sc.layer_out.ptr(slot), self.sc.inject.ptr(slot))?;
                    }
                    pending_combine = false;
                }
                if let Some(ref ple) = self.ple {
                    self.capture_ple_ind_slot(ple, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr)?;
                    self.capture_ple_ind_slot(ple, 1, self.sc.ptrs1.ptr, self.sc.ptrs0.ptr)?;
                }
            }
            self.launch_hc_combine_mix_slots(
                self.sc.res_hc.ptr(0),
                self.sc.res_hc.ptr(1),
                pending_combine,
                &self.layers[il].hc_attn,
                2,
            )?;
            match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.launch_mmvq_pair_cur(
                        &w.attn_qkv,
                        &self.sc.qkv,
                        qkv_dim,
                        &w.attn_gate,
                        &self.sc.z_gate,
                        c.ssm_inner_size,
                        n_embd,
                        2,
                    )?;
                    self.launch_f32_pair_cur(
                        &w.ssm_alpha,
                        &self.sc.alpha,
                        c.ssm_time_step_rank,
                        &w.ssm_beta,
                        &self.sc.beta,
                        c.ssm_time_step_rank,
                        n_embd,
                        2,
                    )?;
                    self.capture_ssm_recurrence_ind_k2(
                        *ssm_slot,
                        w,
                        self.sc.ptrs_snap.ptr,
                        self.sc.ptrs0.ptr,
                        self.sc.ptrs1.ptr,
                    )?;
                    self.launch_gemv2_q8_ready(&w.ssm_out, &self.sc.y_inner, &self.sc.layer_out, n_embd, c.ssm_inner_size)?;
                }
                GpuMixer::FullAttn { kv_slot, w } => {
                    if w.compress_ratio > 0 {
                        self.launch_gemv2(&w.indexer_k_proj, &self.sc.cur, &self.sc.idx_k, self.indexer_head_size, n_embd)?;
                    }
                    self.launch_mmvq_triple_cur(
                        &w.attn_q,
                        &self.sc.q_and_gate,
                        q_dim * 2,
                        &w.attn_k,
                        &self.sc.k,
                        kv_dim,
                        &w.attn_v,
                        &self.sc.v,
                        kv_dim,
                        n_embd,
                        2,
                    )?;
                    self.capture_full_attn_state_ind_slot(*kv_slot, w, 0, 0, self.sc.ptrs0.ptr, self.sc.ptrs_snap.ptr, false)?;
                    self.capture_full_attn_state_ind_slot(*kv_slot, w, 1, 1, self.sc.ptrs1.ptr, self.sc.ptrs0.ptr, true)?;
                    self.launch_gemv2_q8_ready(&w.attn_output, &self.sc.attn_out, &self.sc.layer_out, n_embd, q_dim)?;
                }
            }
            self.launch_hc_combine_mix_slots(
                self.sc.res_hc.ptr(0),
                self.sc.res_hc.ptr(1),
                true,
                &self.layers[il].hc_ffn,
                2,
            )?;
            self.run_moe_zero_sync_k2(il)?;
            pending_combine = true;
        }

        if compute_lm_head {
            let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
            let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
            self.launch_hc_combine_mix_slots(
                self.sc.res_hc.ptr(0),
                self.sc.res_hc.ptr(1),
                pending_combine,
                ohc,
                2,
            )?;
            self.launch_gemv2(ow, &self.sc.cur, &self.sc.logits, c.vocab_size, n_embd)?;
            self.launch_argmax_slots(2)?;
        } else if pending_combine {
            for slot in 0..2 {
                self.launch_hc_combine(self.sc.res_hc.ptr(slot), self.sc.layer_out.ptr(slot), self.sc.inject.ptr(slot))?;
            }
        }

        self.ctx.end_capture_and_instantiate(st)
    }

    /// Zero-fork in-place K=1 pointer setup when `is_stage_fully_resident()` guarantees `0` misses:
    /// unshares slabs via `ensure_mutable` ONLY when `refcount >= 2` (after a real user `fork()`),
    /// eliminating per-token `snap` forks, `60-108 MiB` SSM copies, and `36` `cuMemcpyDtoDAsync` calls.
    fn populate_k1_ptrs_inplace(
        &mut self,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
        pos: usize,
    ) -> Result<(), String> {
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let idx_dim = self.indexer_head_size;
        let page0 = pos / KV_PAGE_TOKENS;
        let st = self.stream.stream;

        let mut kv_tail_ptrs: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(self.n_kv_layers);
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
            let raw_p = pool.ensure_mutable(self.ctx, st, &mut branch.idx_raw_tail_slabs[k])?;
            kv_tail_ptrs.push((pk, pv, pi, raw_p));
            self.upload_kv_page_tables(k, 0, pool, branch)?;
        }

        let ps = self.pin.ptrs_snap.as_mut_slice();
        let p0 = self.pin.ptrs0.as_mut_slice();
        if self.ple.is_some() {
            let pp = pool.ensure_mutable(self.ctx, st, &mut branch.ple_conv_slab)?;
            ps[PLE_PTR_IDX] = pp;
            p0[PLE_PTR_IDX] = pp;
        }
        for s in 0..self.n_ssm_layers {
            let pc = pool.ensure_mutable(self.ctx, st, &mut branch.ssm_conv_slabs[s])?;
            ps[SSM_CONV_PTR_BASE + s] = pc;
            p0[SSM_CONV_PTR_BASE + s] = pc;
            let pst = pool.ensure_mutable(self.ctx, st, &mut branch.ssm_state_slabs[s])?;
            ps[SSM_STATE_PTR_BASE + s] = pst;
            p0[SSM_STATE_PTR_BASE + s] = pst;
        }
        for (k, &(pk, pv, pi, raw_p)) in kv_tail_ptrs.iter().enumerate() {
            ps[KV_K_PTR_BASE + k] = pk;
            p0[KV_K_PTR_BASE + k] = pk;
            ps[KV_V_PTR_BASE + k] = pv;
            p0[KV_V_PTR_BASE + k] = pv;
            ps[IDX_RAW_PTR_BASE + k] = raw_p;
            p0[IDX_RAW_PTR_BASE + k] = raw_p;
            ps[IDX_POOL_PTR_BASE + k] = pi;
            p0[IDX_POOL_PTR_BASE + k] = pi;
        }
        Ok(())
    }

    /// Zero-`snap` K=2 pointer setup when `is_stage_fully_resident()` guarantees `0` misses:
    /// `branch_mid` (`tok0`) updates `p0` in place (`ps == p0`, `0` SSM copy for `tok0`!), and
    /// `branch` (`tok1`) allocates recycled `p1` slabs without redundant host `cuMemcpyDtoDAsync`.
    fn populate_k2_ptrs_resident(
        &mut self,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
        pos0: usize,
    ) -> Result<HybridCowBranch, String> {
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let idx_dim = self.indexer_head_size;
        let page0 = pos0 / KV_PAGE_TOKENS;
        let page1 = (pos0 + 1) / KV_PAGE_TOKENS;
        let same_page = page0 == page1;
        let st = self.stream.stream;

        if self.ple.is_some() {
            pool.ensure_mutable(self.ctx, st, &mut branch.ple_conv_slab)?;
        }
        for s in 0..self.n_ssm_layers {
            pool.ensure_mutable(self.ctx, st, &mut branch.ssm_conv_slabs[s])?;
            pool.ensure_mutable(self.ctx, st, &mut branch.ssm_state_slabs[s])?;
        }
        let mut p0_kv: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(self.n_kv_layers);
        for k in 0..self.n_kv_layers {
            let (p0k, p0v, p0i) =
                branch.ensure_page_mutable_kv(self.ctx, st, pool, k, page0, kv_dim, idx_dim)?;
            let raw0 = pool.ensure_mutable(self.ctx, st, &mut branch.idx_raw_tail_slabs[k])?;
            p0_kv.push((p0k, p0v, p0i, raw0));
        }

        let branch_mid = branch.fork(pool);

        let mut p1_kv: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(self.n_kv_layers);
        for k in 0..self.n_kv_layers {
            let (p1k, p1v, p1i) = if same_page {
                let mut kid = branch.kv_k_pages[k][page0].resident_id().unwrap();
                let pk = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut kid)?;
                branch.kv_k_pages[k][page0] = crate::paged_kv::PagedKvSlot::Resident(kid);
                let mut vid = branch.kv_v_pages[k][page0].resident_id().unwrap();
                let pv = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut vid)?;
                branch.kv_v_pages[k][page0] = crate::paged_kv::PagedKvSlot::Resident(vid);
                let mut iid = branch.idx_pooled_k_pages[k][page0].resident_id().unwrap();
                let pi = pool.alloc_recycled_mutable_no_copy(self.ctx, &mut iid)?;
                branch.idx_pooled_k_pages[k][page0] = crate::paged_kv::PagedKvSlot::Resident(iid);
                (pk, pv, pi)
            } else {
                branch.ensure_page_mutable_kv(self.ctx, st, pool, k, page1, kv_dim, idx_dim)?
            };
            let raw1 =
                pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.idx_raw_tail_slabs[k])?;
            p1_kv.push((p1k, p1v, p1i, raw1));
            self.upload_kv_page_tables(k, 0, pool, &branch_mid)?;
            self.upload_kv_page_tables(k, 1, pool, branch)?;
        }

        let ps = self.pin.ptrs_snap.as_mut_slice();
        let p0 = self.pin.ptrs0.as_mut_slice();
        let p1 = self.pin.ptrs1.as_mut_slice();
        if self.ple.is_some() {
            let pp0 = pool.slab_ptr(branch_mid.ple_conv_slab);
            ps[PLE_PTR_IDX] = pp0;
            p0[PLE_PTR_IDX] = pp0;
            p1[PLE_PTR_IDX] =
                pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ple_conv_slab)?;
        }
        for s in 0..self.n_ssm_layers {
            let pc0 = pool.slab_ptr(branch_mid.ssm_conv_slabs[s]);
            ps[SSM_CONV_PTR_BASE + s] = pc0;
            p0[SSM_CONV_PTR_BASE + s] = pc0;
            p1[SSM_CONV_PTR_BASE + s] =
                pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ssm_conv_slabs[s])?;
            let pst0 = pool.slab_ptr(branch_mid.ssm_state_slabs[s]);
            ps[SSM_STATE_PTR_BASE + s] = pst0;
            p0[SSM_STATE_PTR_BASE + s] = pst0;
            p1[SSM_STATE_PTR_BASE + s] =
                pool.alloc_recycled_mutable_no_copy(self.ctx, &mut branch.ssm_state_slabs[s])?;
        }
        for k in 0..self.n_kv_layers {
            let (p0k, p0v, p0i, raw0) = p0_kv[k];
            let (p1k, p1v, p1i, raw1) = p1_kv[k];
            if same_page {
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
            ps[IDX_RAW_PTR_BASE + k] = raw0;
            p0[IDX_RAW_PTR_BASE + k] = raw0;
            p1[IDX_RAW_PTR_BASE + k] = raw1;
        }
        Ok(branch_mid)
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
        if self.kv_vram_page_budget < usize::MAX
            || branch.spilled_kv_page_pairs() > 0
            || self.kv_planner.is_some()
        {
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

        let fully_res = self.is_stage_fully_resident();
        if self.ple.is_some() {
            self.prepare_ple_cpu_slot(token_id, None, 0, branch);
        }
        let snap_opt = if fully_res {
            self.populate_k1_ptrs_inplace(pool, branch, pos)?;
            None
        } else {
            let s = branch.fork(pool);
            self.populate_k1_ptrs(pool, &s, branch, pos)?;
            Some(s)
        };
        self.pin.step_meta.as_mut_slice()[0] = pos as i32;
        self.pin.step_meta.as_mut_slice()[1] = pos as i32;
        self.pin.step_meta.as_mut_slice()[2] = branch.rope_pos as i32;
        self.pin.step_meta.as_mut_slice()[3] = branch.rope_pos as i32;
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
        if !fully_res {
            self.ctx.memset_u32_async(&self.sc.total_misses, 0, 1, st)?;
        }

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
        if !fully_res {
            self.ctx.copy_dtoh_async(self.pin.total_misses.as_mut_slice(), self.sc.total_misses.ptr, st)?;
        }
        let cpu_launch_ms = t_tot.elapsed().as_secs_f64() * 1000.0;

        let t_sw = Instant::now();
        self.ctx.stream_sync(st)?;
        let sync_wait_ms = t_sw.elapsed().as_secs_f64() * 1000.0;

        let peak_rss = current_vm_rss_mib();
        if fully_res || self.pin.total_misses.as_slice()[0] == 0 {
            if let Some(mut snap) = snap_opt {
                snap.release(pool);
            }
            branch.token_history.push(token_id);
            branch.tokens_committed += 1;
            branch.rope_pos += 1;
            self.hot_cache.hits += (self.layers.len() * self.cfg.expert_used_count) as u64;
            self.fast_path_commits += 1;
            self.graph_replays += 1;
            if pos + 1 > self.indexer_top_k {
                let n_pool = (pos + 1) / QSA_POOL_RATIO;
                let top_blocks = (self.indexer_top_k / QSA_POOL_RATIO).min(QSA_TOP_K_BLOCKS);
                if n_pool > top_blocks {
                    self.qsa_sparse_steps += self.n_kv_layers as u64;
                    self.qsa_evicted_blocks_total +=
                        (self.n_kv_layers * (n_pool - top_blocks)) as u64;
                }
            }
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
            *branch = snap_opt.unwrap();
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
        if self.kv_vram_page_budget < usize::MAX
            || branch.spilled_kv_page_pairs() > 0
            || self.kv_planner.is_some()
        {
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

        let fully_res = self.is_stage_fully_resident();
        if self.ple.is_some() {
            self.prepare_ple_cpu_slot(tok0, None, 0, branch);
            self.prepare_ple_cpu_slot(tok1, Some(tok0), 1, branch);
        }
        let (snap_opt, mut branch_mid) = if fully_res {
            let mid = self.populate_k2_ptrs_resident(pool, branch, pos0)?;
            (None, mid)
        } else {
            let snap = branch.fork(pool);
            let mut mid = branch.fork(pool);
            self.populate_k2_ptrs(pool, &snap, &mut mid, branch, pos0)?;
            (Some(snap), mid)
        };
        self.pin.step_meta.as_mut_slice()[0] = pos0 as i32;
        self.pin.step_meta.as_mut_slice()[1] = (pos0 + 1) as i32;
        self.pin.step_meta.as_mut_slice()[2] = branch.rope_pos as i32;
        self.pin.step_meta.as_mut_slice()[3] = (branch.rope_pos + 1) as i32;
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
        if !fully_res {
            self.ctx.memset_u32_async(&self.sc.total_misses, 0, 1, st)?;
        }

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
        if !fully_res {
            self.ctx.copy_dtoh_async(self.pin.total_misses.as_mut_slice(), self.sc.total_misses.ptr, st)?;
        }
        let cpu_launch_ms = t_tot.elapsed().as_secs_f64() * 1000.0;

        self.ctx.stream_sync(st)?;

        let peak_rss = current_vm_rss_mib();
        if fully_res || self.pin.total_misses.as_slice()[0] == 0 {
            if let Some(mut snap) = snap_opt {
                snap.release(pool);
            }
            branch_mid.token_history.push(tok0);
            branch_mid.tokens_committed += 1;
            branch_mid.rope_pos += 1;
            branch.token_history.push(tok0);
            branch.token_history.push(tok1);
            branch.tokens_committed += 2;
            branch.rope_pos += 2;
            self.hot_cache.hits += (2 * self.layers.len() * self.cfg.expert_used_count) as u64;
            self.fast_path_commits += 1;
            self.graph_replays += 1;
            let top_blocks = (self.indexer_top_k / QSA_POOL_RATIO).min(QSA_TOP_K_BLOCKS);
            for p in [pos0 + 1, pos0 + 2] {
                if p > self.indexer_top_k {
                    let n_pool = p / QSA_POOL_RATIO;
                    if n_pool > top_blocks {
                        self.qsa_sparse_steps += self.n_kv_layers as u64;
                        self.qsa_evicted_blocks_total +=
                            (self.n_kv_layers * (n_pool - top_blocks)) as u64;
                    }
                }
            }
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
            *branch = snap_opt.unwrap();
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
    // V63: Fused Multi-Projection / 2-Slot CUgraphExec Dispatch & Graphed MTP
    // =========================================================================

    pub(crate) fn try_launch_wide_gemv_k1(
        &self,
        _w_ptr: CUdeviceptr,
        _ggml_type: GgmlType,
        _x_ptr: CUdeviceptr,
        _y_ptr: CUdeviceptr,
        _n_rows: usize,
        _n_cols: usize,
    ) -> Option<Result<(), String>> {
        let _ = (self.k.gemv_bf16_wide, self.k.gemv2_bf16_wide);
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_launch_wide_gemv_k2(
        &self,
        _w_ptr: CUdeviceptr,
        _ggml_type: GgmlType,
        _px0: CUdeviceptr,
        _px1: CUdeviceptr,
        _py0: CUdeviceptr,
        _py1: CUdeviceptr,
        _n_rows: usize,
        _n_cols: usize,
    ) -> Option<Result<(), String>> {
        None
    }

    fn launch_copy_slabs_ind4(
        &self,
        dst_ptrs: CUdeviceptr,
        src_ptrs: CUdeviceptr,
        copies: &[(usize, usize)],
    ) -> Result<(), String> {
        if copies.is_empty() {
            return Ok(());
        }
        let mut pd = dst_ptrs;
        let mut ps = src_ptrs;
        let mut s = [-1i32; 4];
        let mut n = [0i32; 4];
        let mut max_floats = 0usize;
        for (i, &(si, nf)) in copies.iter().take(4).enumerate() {
            s[i] = si as i32;
            n[i] = nf as i32;
            if nf > max_floats {
                max_floats = nf;
            }
        }
        let grid_x = ((max_floats / 4).div_ceil(256).min(512).max(1)) as u32;
        let (mut s0, mut n0, mut s1, mut n1, mut s2, mut n2, mut s3, mut n3) =
            (s[0], n[0], s[1], n[1], s[2], n[2], s[3], n[3]);
        let mut a: [*mut c_void; 10] = [
            &mut pd as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut n0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut n1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut n2 as *mut _ as *mut c_void,
            &mut s3 as *mut _ as *mut c_void,
            &mut n3 as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream.stream,
            self.k.copy_slab_ind4,
            [grid_x, copies.len().min(4) as u32, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    pub(crate) fn launch_hc_combine_mix_slots(
        &self,
        res_hc0: CUdeviceptr,
        res_hc1: CUdeviceptr,
        do_combine: bool,
        hc: &GpuHcMixer<'ctx>,
        n_slots: usize,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let st = self.stream.stream;

        if self.use_mmvq && n_embd % 32 == 0 && self.hc_low_rank % 32 == 0 {
            {
                let mut pr0 = res_hc0;
                let mut pr1 = res_hc1;
                let mut pb0 = if do_combine { self.sc.layer_out.ptr(0) } else { 0u64 };
                let mut pb1 = if do_combine && n_slots > 1 { self.sc.layer_out.ptr(1) } else { 0u64 };
                let mut pi0 = self.sc.inject.ptr(0);
                let mut pi1 = self.sc.inject.ptr(1);
                let mut pw = hc.norm.ptr;
                let mut pxn0 = self.sc.hc_xn.ptr(0);
                let mut pxn1 = self.sc.hc_xn.ptr(1);
                let mut pq8_0 = self.sc.x_q8.ptr(0);
                let mut pq8_1 = self.sc.x_q8.ptr(1);
                let mut ne = n_embd as i32;
                let mut hm = mult as i32;
                let mut eps = self.cfg.rms_eps;
                let mut a: [*mut c_void; 14] = [
                    &mut pr0 as *mut _ as *mut c_void,
                    &mut pr1 as *mut _ as *mut c_void,
                    &mut pb0 as *mut _ as *mut c_void,
                    &mut pb1 as *mut _ as *mut c_void,
                    &mut pi0 as *mut _ as *mut c_void,
                    &mut pi1 as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pxn0 as *mut _ as *mut c_void,
                    &mut pxn1 as *mut _ as *mut c_void,
                    &mut pq8_0 as *mut _ as *mut c_void,
                    &mut pq8_1 as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut hm as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_combine_norm_q8_1_2slot, [mult as u32, n_slots as u32, 1], [256, 1, 1], 0, &mut a)?;
            }
            if n_slots == 1 {
                self.launch_gemv_q8_ready(&hc.down, self.sc.hc_xn.ptr(0), self.sc.hc_lo.ptr(0), 0, self.hc_low_rank, hc_dim)?;
                if let Some(ref inj) = hc.inject {
                    self.launch_gemv_q8_ready(inj, self.sc.hc_xn.ptr(0), self.sc.inject.ptr(0), 0, mult, hc_dim)?;
                }
            } else {
                self.launch_gemv2_q8_ready(&hc.down, &self.sc.hc_xn, &self.sc.hc_lo, self.hc_low_rank, hc_dim)?;
                if let Some(ref inj) = hc.inject {
                    self.launch_gemv2_q8_ready(inj, &self.sc.hc_xn, &self.sc.inject, mult, hc_dim)?;
                }
            }
            {
                let mut plo0 = self.sc.hc_lo.ptr(0);
                let mut plo1 = self.sc.hc_lo.ptr(1);
                let mut pq8_0 = self.sc.x_q8.ptr(0);
                let mut pq8_1 = self.sc.x_q8.ptr(1);
                let mut n = self.hc_low_rank as i32;
                let mut inv_hc = 1.0f32 / (mult as f32);
                let mut a: [*mut c_void; 6] = [
                    &mut plo0 as *mut _ as *mut c_void,
                    &mut plo1 as *mut _ as *mut c_void,
                    &mut pq8_0 as *mut _ as *mut c_void,
                    &mut pq8_1 as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                    &mut inv_hc as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_silu_q8_1_2slot, [(self.hc_low_rank / 32) as u32, n_slots as u32, 1], [32, 1, 1], 0, &mut a)?;
            }
            if n_slots == 1 {
                self.launch_gemv_q8_ready(&hc.up, self.sc.hc_lo.ptr(0), self.sc.hc_gate.ptr(0), 0, hc_dim, self.hc_low_rank)?;
            } else {
                self.launch_gemv2_q8_ready(&hc.up, &self.sc.hc_lo, &self.sc.hc_gate, hc_dim, self.hc_low_rank)?;
            }
            let mut pxn0 = self.sc.hc_xn.ptr(0);
            let mut pxn1 = self.sc.hc_xn.ptr(1);
            let mut pg0 = self.sc.hc_gate.ptr(0);
            let mut pg1 = self.sc.hc_gate.ptr(1);
            let mut pc0 = self.sc.cur.ptr(0);
            let mut pc1 = self.sc.cur.ptr(1);
            let mut pq8_0 = self.sc.cur_q8.ptr(0);
            let mut pq8_1 = self.sc.cur_q8.ptr(1);
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut a: [*mut c_void; 10] = [
                &mut pxn0 as *mut _ as *mut c_void,
                &mut pxn1 as *mut _ as *mut c_void,
                &mut pg0 as *mut _ as *mut c_void,
                &mut pg1 as *mut _ as *mut c_void,
                &mut pc0 as *mut _ as *mut c_void,
                &mut pc1 as *mut _ as *mut c_void,
                &mut pq8_0 as *mut _ as *mut c_void,
                &mut pq8_1 as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(st, self.k.hc_mix_q8_1_2slot, [(n_embd / 32) as u32, n_slots as u32, 1], [32, 1, 1], 0, &mut a);
        }

        if n_slots == 1 {
            if do_combine {
                self.launch_hc_combine(res_hc0, self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            }
            self.launch_hc_mix_k1(res_hc0, hc, 0)
        } else {
            if do_combine {
                self.launch_hc_combine(res_hc0, self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
                self.launch_hc_combine(res_hc1, self.sc.layer_out.ptr(1), self.sc.inject.ptr(1))?;
            }
            self.launch_hc_mix_k2(hc)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mmvq_multi3_cur_raw(
        &self,
        ggml_type: GgmlType,
        w0: CUdeviceptr, o0: &DualBuf<'ctx>, n0: usize,
        w1: CUdeviceptr, o1: &DualBuf<'ctx>, n1: usize,
        w2: CUdeviceptr, o2: Option<&DualBuf<'ctx>>, n2: usize,
        n_cols: usize,
        n_slots: usize,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        let total_rows = n0 + n1 + n2;
        let grid = [total_rows.div_ceil(4) as u32, 1, 1];
        let block = [128, 1, 1];
        let mut pw0 = w0;
        let mut pw1 = w1;
        let mut pw2 = w2;
        let mut nr0 = n0 as i32;
        let mut nr1 = n1 as i32;
        let mut nr2 = n2 as i32;
        let mut nc = n_cols as i32;

        if n_slots == 1 {
            let func = match ggml_type {
                GgmlType::Q8_0 => self.k.mmvq_multi3_q8_0,
                GgmlType::Q4K => self.k.mmvq_multi3_q4_k,
                GgmlType::Q5K => self.k.mmvq_multi3_q5_k,
                _ => unreachable!(),
            };
            let mut po0 = o0.ptr(0);
            let mut po1 = o1.ptr(0);
            let mut po2 = o2.map_or(0u64, |b| b.ptr(0));
            let mut px = self.sc.cur_q8.ptr(0);
            let mut a: [*mut c_void; 11] = [
                &mut pw0 as *mut _ as *mut c_void,
                &mut po0 as *mut _ as *mut c_void,
                &mut nr0 as *mut _ as *mut c_void,
                &mut pw1 as *mut _ as *mut c_void,
                &mut po1 as *mut _ as *mut c_void,
                &mut nr1 as *mut _ as *mut c_void,
                &mut pw2 as *mut _ as *mut c_void,
                &mut po2 as *mut _ as *mut c_void,
                &mut nr2 as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, func, grid, block, 0, &mut a)
        } else {
            let func = match ggml_type {
                GgmlType::Q8_0 => self.k.mmvq2_multi3_q8_0,
                GgmlType::Q4K => self.k.mmvq2_multi3_q4_k,
                GgmlType::Q5K => self.k.mmvq2_multi3_q5_k,
                _ => unreachable!(),
            };
            let mut po0a = o0.ptr(0);
            let mut po0b = o0.ptr(1);
            let mut po1a = o1.ptr(0);
            let mut po1b = o1.ptr(1);
            let mut po2a = o2.map_or(0u64, |b| b.ptr(0));
            let mut po2b = o2.map_or(0u64, |b| b.ptr(1));
            let mut px0 = self.sc.cur_q8.ptr(0);
            let mut px1 = self.sc.cur_q8.ptr(1);
            let mut a: [*mut c_void; 15] = [
                &mut pw0 as *mut _ as *mut c_void,
                &mut po0a as *mut _ as *mut c_void,
                &mut po0b as *mut _ as *mut c_void,
                &mut nr0 as *mut _ as *mut c_void,
                &mut pw1 as *mut _ as *mut c_void,
                &mut po1a as *mut _ as *mut c_void,
                &mut po1b as *mut _ as *mut c_void,
                &mut nr1 as *mut _ as *mut c_void,
                &mut pw2 as *mut _ as *mut c_void,
                &mut po2a as *mut _ as *mut c_void,
                &mut po2b as *mut _ as *mut c_void,
                &mut nr2 as *mut _ as *mut c_void,
                &mut px0 as *mut _ as *mut c_void,
                &mut px1 as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, func, grid, block, 0, &mut a)
        }
    }

    #[inline]
    fn multi_mmvq_supported(t: GgmlType, n_cols: usize) -> bool {
        match t {
            GgmlType::Q8_0 => n_cols % 32 == 0,
            GgmlType::Q4K | GgmlType::Q5K => n_cols % 256 == 0,
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mmvq_pair_cur(
        &self,
        w0: &GpuTensor<'ctx>, o0: &DualBuf<'ctx>, n0: usize,
        w1: &GpuTensor<'ctx>, o1: &DualBuf<'ctx>, n1: usize,
        n_cols: usize,
        n_slots: usize,
    ) -> Result<(), String> {
        if self.use_mmvq
            && w0.ggml_type == w1.ggml_type
            && Self::multi_mmvq_supported(w0.ggml_type, n_cols)
            && n0 % 4 == 0
        {
            return self.launch_mmvq_multi3_cur_raw(
                w0.ggml_type,
                w0.buf.ptr, o0, n0,
                w1.buf.ptr, o1, n1,
                0, None, 0,
                n_cols,
                n_slots,
            );
        }
        if n_slots == 1 {
            self.launch_gemv(w0, self.sc.cur.ptr(0), o0.ptr(0), n0, n_cols)?;
            self.launch_gemv(w1, self.sc.cur.ptr(0), o1.ptr(0), n1, n_cols)
        } else {
            self.launch_gemv2(w0, &self.sc.cur, o0, n0, n_cols)?;
            self.launch_gemv2(w1, &self.sc.cur, o1, n1, n_cols)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mmvq_triple_cur(
        &self,
        w0: &GpuTensor<'ctx>, o0: &DualBuf<'ctx>, n0: usize,
        w1: &GpuTensor<'ctx>, o1: &DualBuf<'ctx>, n1: usize,
        w2: &GpuTensor<'ctx>, o2: &DualBuf<'ctx>, n2: usize,
        n_cols: usize,
        n_slots: usize,
    ) -> Result<(), String> {
        if self.use_mmvq
            && w0.ggml_type == w1.ggml_type
            && Self::multi_mmvq_supported(w0.ggml_type, n_cols)
            && n0 % 4 == 0
            && n1 % 4 == 0
        {
            if w2.ggml_type == w0.ggml_type {
                return self.launch_mmvq_multi3_cur_raw(
                    w0.ggml_type,
                    w0.buf.ptr, o0, n0,
                    w1.buf.ptr, o1, n1,
                    w2.buf.ptr, Some(o2), n2,
                    n_cols,
                    n_slots,
                );
            }
            self.launch_mmvq_multi3_cur_raw(
                w0.ggml_type,
                w0.buf.ptr, o0, n0,
                w1.buf.ptr, o1, n1,
                0, None, 0,
                n_cols,
                n_slots,
            )?;
            return if n_slots == 1 {
                self.launch_gemv(w2, self.sc.cur.ptr(0), o2.ptr(0), n2, n_cols)
            } else {
                self.launch_gemv2(w2, &self.sc.cur, o2, n2, n_cols)
            };
        }
        if n_slots == 1 {
            self.launch_gemv(w0, self.sc.cur.ptr(0), o0.ptr(0), n0, n_cols)?;
            self.launch_gemv(w1, self.sc.cur.ptr(0), o1.ptr(0), n1, n_cols)?;
            self.launch_gemv(w2, self.sc.cur.ptr(0), o2.ptr(0), n2, n_cols)
        } else {
            self.launch_gemv2(w0, &self.sc.cur, o0, n0, n_cols)?;
            self.launch_gemv2(w1, &self.sc.cur, o1, n1, n_cols)?;
            self.launch_gemv2(w2, &self.sc.cur, o2, n2, n_cols)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_f32_pair_cur(
        &self,
        w0: &GpuTensor<'ctx>, o0: &DualBuf<'ctx>, n0: usize,
        w1: &GpuTensor<'ctx>, o1: &DualBuf<'ctx>, n1: usize,
        n_cols: usize,
        n_slots: usize,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        if w0.ggml_type == GgmlType::F32 && w1.ggml_type == GgmlType::F32 && n0 % 4 == 0 {
            let mut pw0 = w0.buf.ptr;
            let mut pw1 = w1.buf.ptr;
            let mut nr0 = n0 as i32;
            let mut nr1 = n1 as i32;
            let mut nc = n_cols as i32;
            let grid = [(n0 + n1).div_ceil(4) as u32, 1, 1];
            if n_slots == 1 {
                let mut po0 = o0.ptr(0);
                let mut po1 = o1.ptr(0);
                let mut px = self.sc.cur.ptr(0);
                let mut a: [*mut c_void; 8] = [
                    &mut pw0 as *mut _ as *mut c_void,
                    &mut po0 as *mut _ as *mut c_void,
                    &mut nr0 as *mut _ as *mut c_void,
                    &mut pw1 as *mut _ as *mut c_void,
                    &mut po1 as *mut _ as *mut c_void,
                    &mut nr1 as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(st, self.k.gemv_f32_wide_multi2, grid, [128, 1, 1], 0, &mut a);
            } else {
                let mut po0a = o0.ptr(0);
                let mut po0b = o0.ptr(1);
                let mut po1a = o1.ptr(0);
                let mut po1b = o1.ptr(1);
                let mut px0 = self.sc.cur.ptr(0);
                let mut px1 = self.sc.cur.ptr(1);
                let mut a: [*mut c_void; 11] = [
                    &mut pw0 as *mut _ as *mut c_void,
                    &mut po0a as *mut _ as *mut c_void,
                    &mut po0b as *mut _ as *mut c_void,
                    &mut nr0 as *mut _ as *mut c_void,
                    &mut pw1 as *mut _ as *mut c_void,
                    &mut po1a as *mut _ as *mut c_void,
                    &mut po1b as *mut _ as *mut c_void,
                    &mut nr1 as *mut _ as *mut c_void,
                    &mut px0 as *mut _ as *mut c_void,
                    &mut px1 as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(st, self.k.gemv2_f32_wide_multi2, grid, [128, 1, 1], 0, &mut a);
            }
        }
        self.launch_mmvq_pair_cur(w0, o0, n0, w1, o1, n1, n_cols, n_slots)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_quantize_q8_1_dual(
        &self,
        mut x0: CUdeviceptr,
        mut y0: CUdeviceptr,
        mut x1: CUdeviceptr,
        mut y1: CUdeviceptr,
        batch: usize,
        n_cols: usize,
        n_slots: usize,
    ) -> Result<(), String> {
        let mut bs = batch as i32;
        let mut nc = n_cols as i32;
        let nb = n_cols / 32;
        let mut a: [*mut c_void; 6] = [
            &mut x0 as *mut _ as *mut c_void,
            &mut y0 as *mut _ as *mut c_void,
            &mut x1 as *mut _ as *mut c_void,
            &mut y1 as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream.stream,
            self.k.quantize_q8_1_dual,
            [nb.div_ceil(4) as u32, batch as u32, n_slots as u32],
            [128, 1, 1],
            0,
            &mut a,
        )
    }

    pub(crate) fn launch_ffn_gu_swiglu_down_k1(
        &self,
        gate: &GpuTensor<'ctx>,
        up: &GpuTensor<'ctx>,
        down: &GpuTensor<'ctx>,
        out_ptr: CUdeviceptr,
        n_ff: usize,
        n_embd: usize,
    ) -> Result<(), String> {
        if self.use_mmvq
            && gate.ggml_type == up.ggml_type
            && Self::multi_mmvq_supported(gate.ggml_type, n_embd)
            && n_ff % 32 == 0
        {
            let func = match gate.ggml_type {
                GgmlType::Q8_0 => self.k.mmvq_gu_swiglu_q8_0,
                GgmlType::Q4K => self.k.mmvq_gu_swiglu_q4_k,
                GgmlType::Q5K => self.k.mmvq_gu_swiglu_q5_k,
                _ => unreachable!(),
            };
            let mut pwg = gate.buf.ptr;
            let mut pwu = up.buf.ptr;
            let mut px = self.sc.cur_q8.ptr(0);
            let mut po = self.sc.shexp_g.ptr(0);
            let mut nr = n_ff as i32;
            let mut nc = n_embd as i32;
            let mut a: [*mut c_void; 6] = [
                &mut pwg as *mut _ as *mut c_void,
                &mut pwu as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream.stream, func, [n_ff.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a)?;
            self.launch_quantize_q8_1(self.sc.shexp_g.ptr(0), self.sc.x_q8.ptr(0), 1, n_ff)?;
            return self.launch_gemv_q8_ready(down, self.sc.shexp_g.ptr(0), out_ptr, 0, n_embd, n_ff);
        }
        self.launch_gemv(gate, self.sc.cur.ptr(0), self.sc.shexp_g.ptr(0), n_ff, n_embd)?;
        self.launch_gemv(up, self.sc.cur.ptr(0), self.sc.shexp_u.ptr(0), n_ff, n_embd)?;
        self.launch_swiglu_down_k1(self.sc.shexp_g.ptr(0), self.sc.shexp_u.ptr(0), down, out_ptr, 0, n_ff, n_embd)
    }

    pub(crate) fn launch_ffn_gu_swiglu_down_k2(
        &self,
        gate: &GpuTensor<'ctx>,
        up: &GpuTensor<'ctx>,
        down: &GpuTensor<'ctx>,
        out: &DualBuf<'ctx>,
        n_ff: usize,
        n_embd: usize,
    ) -> Result<(), String> {
        if self.use_mmvq
            && gate.ggml_type == up.ggml_type
            && Self::multi_mmvq_supported(gate.ggml_type, n_embd)
            && n_ff % 32 == 0
        {
            let func = match gate.ggml_type {
                GgmlType::Q8_0 => self.k.mmvq2_gu_swiglu_q8_0,
                GgmlType::Q4K => self.k.mmvq2_gu_swiglu_q4_k,
                GgmlType::Q5K => self.k.mmvq2_gu_swiglu_q5_k,
                _ => unreachable!(),
            };
            let mut pwg = gate.buf.ptr;
            let mut pwu = up.buf.ptr;
            let mut px0 = self.sc.cur_q8.ptr(0);
            let mut px1 = self.sc.cur_q8.ptr(1);
            let mut po0 = self.sc.shexp_g.ptr(0);
            let mut po1 = self.sc.shexp_g.ptr(1);
            let mut nr = n_ff as i32;
            let mut nc = n_embd as i32;
            let mut a: [*mut c_void; 8] = [
                &mut pwg as *mut _ as *mut c_void,
                &mut pwu as *mut _ as *mut c_void,
                &mut px0 as *mut _ as *mut c_void,
                &mut px1 as *mut _ as *mut c_void,
                &mut po0 as *mut _ as *mut c_void,
                &mut po1 as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream.stream, func, [n_ff.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a)?;
            self.launch_quantize_q8_1_dual(
                self.sc.shexp_g.ptr(0),
                self.sc.x_q8.ptr(0),
                self.sc.shexp_g.ptr(1),
                self.sc.x_q8.ptr(1),
                1,
                n_ff,
                2,
            )?;
            return self.launch_gemv2_q8_ready(down, &self.sc.shexp_g, out, n_embd, n_ff);
        }
        self.launch_gemv2(gate, &self.sc.cur, &self.sc.shexp_g, n_ff, n_embd)?;
        self.launch_gemv2(up, &self.sc.cur, &self.sc.shexp_u, n_ff, n_embd)?;
        self.launch_swiglu_down_k2(&self.sc.shexp_g, &self.sc.shexp_u, down, out, n_ff, n_embd)
    }

    pub(crate) fn launch_moe_router_lookup_2slot(
        &self,
        cache_layer: usize,
        mut mc0: CUdeviceptr,
        mut mc1: CUdeviceptr,
        mut total_misses_ptr: CUdeviceptr,
        n_slots: usize,
    ) -> Result<(), String> {
        let mut prl0 = self.sc.router_logits.ptr(0);
        let mut prl1 = self.sc.router_logits.ptr(1);
        let mut ptbl = self.hot_cache.layer_table_ptr(cache_layer);
        let mut pti0 = self.sc.top_ids.ptr(0);
        let mut pti1 = self.sc.top_ids.ptr(1);
        let mut ptw0 = self.sc.top_wts.ptr(0);
        let mut ptw1 = self.sc.top_wts.ptr(1);
        let mut psl0 = self.sc.hit_slots.ptr(0);
        let mut psl1 = self.sc.hit_slots.ptr(1);
        let mut ne = self.cfg.expert_count as i32;
        let mut tk = self.cfg.expert_used_count as i32;
        let mut a: [*mut c_void; 14] = [
            &mut prl0 as *mut _ as *mut c_void,
            &mut prl1 as *mut _ as *mut c_void,
            &mut ptbl as *mut _ as *mut c_void,
            &mut pti0 as *mut _ as *mut c_void,
            &mut pti1 as *mut _ as *mut c_void,
            &mut ptw0 as *mut _ as *mut c_void,
            &mut ptw1 as *mut _ as *mut c_void,
            &mut psl0 as *mut _ as *mut c_void,
            &mut psl1 as *mut _ as *mut c_void,
            &mut mc0 as *mut _ as *mut c_void,
            &mut mc1 as *mut _ as *mut c_void,
            &mut total_misses_ptr as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream.stream, self.k.moe_router_lookup_2slot, [1, n_slots as u32, 1], [256, 1, 1], 0, &mut a)
    }

    pub(crate) fn launch_moe_merge_2slot(
        &self,
        mut pgi: CUdeviceptr,
        mut hg: i32,
        mut hc0: i32,
        mut hc1: i32,
        n_slots: usize,
    ) -> Result<(), String> {
        let mut pc0 = self.sc.cur.ptr(0);
        let mut pc1 = self.sc.cur.ptr(1);
        let mut psh0 = self.sc.shexp_d.ptr(0);
        let mut psh1 = self.sc.shexp_d.ptr(1);
        let mut pga0 = self.sc.moe_gpu_acc.ptr(0);
        let mut pga1 = self.sc.moe_gpu_acc.ptr(1);
        let mut pcm0 = self.sc.moe_cpu.ptr(0);
        let mut pcm1 = self.sc.moe_cpu.ptr(1);
        let mut po0 = self.sc.layer_out.ptr(0);
        let mut po1 = self.sc.layer_out.ptr(1);
        let mut ne = self.cfg.n_embd as i32;
        let mut a: [*mut c_void; 15] = [
            &mut pgi as *mut _ as *mut c_void,
            &mut pc0 as *mut _ as *mut c_void,
            &mut pc1 as *mut _ as *mut c_void,
            &mut psh0 as *mut _ as *mut c_void,
            &mut psh1 as *mut _ as *mut c_void,
            &mut pga0 as *mut _ as *mut c_void,
            &mut pga1 as *mut _ as *mut c_void,
            &mut pcm0 as *mut _ as *mut c_void,
            &mut pcm1 as *mut _ as *mut c_void,
            &mut po0 as *mut _ as *mut c_void,
            &mut po1 as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut hg as *mut _ as *mut c_void,
            &mut hc0 as *mut _ as *mut c_void,
            &mut hc1 as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream.stream, self.k.moe_merge_2slot, [1, n_slots as u32, 1], [256, 1, 1], 0, &mut a)
    }

    pub(crate) fn launch_argmax_slots(&self, n_slots: usize) -> Result<(), String> {
        let st = self.stream.stream;
        let mut pl0 = self.sc.logits.ptr(0);
        let mut pl1 = self.sc.logits.ptr(1);
        let mut pv = self.sc.arg_vals.ptr;
        let mut pi = self.sc.arg_idxs.ptr;
        let mut n = self.cfg.vocab_size as i32;
        let mut a1: [*mut c_void; 5] = [
            &mut pl0 as *mut _ as *mut c_void,
            &mut pl1 as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(st, self.k.argmax1_2slot, [256, n_slots as u32, 1], [256, 1, 1], 0, &mut a1)?;

        let mut pov0 = self.sc.arg_out_v.ptr(0);
        let mut pov1 = self.sc.arg_out_v.ptr(1);
        let mut poi0 = self.sc.arg_out_i.ptr(0);
        let mut poi1 = self.sc.arg_out_i.ptr(1);
        let mut nb = 256i32;
        let mut a2: [*mut c_void; 7] = [
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pov0 as *mut _ as *mut c_void,
            &mut pov1 as *mut _ as *mut c_void,
            &mut poi0 as *mut _ as *mut c_void,
            &mut poi1 as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(st, self.k.argmax2_2slot, [1, n_slots as u32, 1], [256, 1, 1], 0, &mut a2)
    }

    pub(crate) fn run_moe_zero_sync_layer_k1(
        &self,
        ffn: &HybridFfn<'ctx>,
        cache_layer: usize,
    ) -> Result<(), String> {
        if let HybridFfn::Dense(ref d) = ffn {
            return self.run_dense_ffn_k1(d);
        }
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_sh = self.cfg.n_ff_shexp;
        let moe = ffn.as_moe()?;

        self.launch_gemv(&moe.gate_inp, self.sc.cur.ptr(0), self.sc.router_logits.ptr(0), n_exp, n_embd)?;
        self.launch_moe_router_lookup_2slot(cache_layer, 0, 0, self.sc.total_misses.ptr, 1)?;
        self.launch_ffn_gu_swiglu_down_k1(
            &moe.shexp_gate,
            &moe.shexp_up,
            &moe.shexp_down,
            self.sc.shexp_d.ptr(0),
            n_sh,
            n_embd,
        )?;
        self.launch_indirect_cached_moe_slot(
            cache_layer,
            moe.gate_exps.ggml_type,
            moe.down_exps.ggml_type,
            moe.up_off_in_slot,
            moe.down_off_in_slot,
            0,
        )?;
        self.launch_moe_merge_2slot(moe.shexp_gate_inp.ptr, 1, 0, 0, 1)
    }

    pub(crate) fn launch_mtp_eh_proj_all4(&self, res_slot: usize) -> Result<(), String> {
        let mtp = self.mtp.as_ref().ok_or("stage has no MTP")?;
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let st = self.stream.stream;

        {
            let mut pe = self.sc.embd.ptr(0);
            let mut pwe = mtp.enorm.ptr;
            let mut pr = self.sc.res_hc.ptr(res_slot);
            let mut pwh = mtp.hnorm.ptr;
            let mut pf = self.sc.mtp_eh_cat.ptr;
            let mut pq = self.sc.mtp_eh_q8.ptr;
            let mut ne = n_embd as i32;
            let mut hm = hc as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 9] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pwe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut pwh as *mut _ as *mut c_void,
                &mut pf as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.mtp_enorm_hnorm_cat4_q8_1, [(hc + 1) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        if hc == 4 && matches!(mtp.eh_proj.ggml_type, GgmlType::Q4K | GgmlType::Q8_0) {
            let func = if mtp.eh_proj.ggml_type == GgmlType::Q4K {
                self.k.mmvq4_q4_k
            } else {
                self.k.mmvq4_q8_0
            };
            let mut pw = mtp.eh_proj.buf.ptr;
            let mut px4 = self.sc.mtp_eh_q8.ptr;
            let mut po4 = self.sc.mtp_res_hc.ptr;
            let mut nr = n_embd as i32;
            let mut nc = (2 * n_embd) as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px4 as *mut _ as *mut c_void,
                &mut po4 as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(st, func, [n_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a);
        }

        self.launch_gemm_batch(&mtp.eh_proj, self.sc.mtp_eh_cat.ptr, self.sc.mtp_res_hc.ptr, n_embd, 2 * n_embd, hc)
    }

    fn capture_mtp_graph(&self, res_slot: usize) -> Result<CudaGraphExec<'ctx>, String> {
        self.ctx.set_current()?;
        let st = self.stream.stream;
        self.ctx.stream_sync(st)?;

        let mtp = self.mtp.as_ref().ok_or("stage has no MTP")?;
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;

        self.ctx.begin_capture(st)?;

        self.launch_mtp_eh_proj_all4(res_slot)?;
        self.launch_hc_combine_mix_slots(self.sc.mtp_res_hc.ptr, 0, false, &mtp.block.hc_attn, 1)?;
        match &mtp.block.mixer {
            GpuMixer::FullAttn { kv_slot, w } => {
                if w.compress_ratio > 0 {
                    self.launch_gemv(&w.indexer_k_proj, self.sc.cur.ptr(0), self.sc.idx_k.ptr(0), self.indexer_head_size, n_embd)?;
                }
                self.launch_mmvq_triple_cur(
                    &w.attn_q,
                    &self.sc.q_and_gate,
                    q_dim * 2,
                    &w.attn_k,
                    &self.sc.k,
                    kv_dim,
                    &w.attn_v,
                    &self.sc.v,
                    kv_dim,
                    n_embd,
                    1,
                )?;
                self.capture_full_attn_state_ind_slot(*kv_slot, w, 0, 0, self.sc.ptrs0.ptr, self.sc.ptrs0.ptr, false)?;
                self.launch_gemv_q8_ready(&w.attn_output, self.sc.attn_out.ptr(0), self.sc.layer_out.ptr(0), 0, n_embd, q_dim)?;
            }
            _ => return Err("MTP block mixer must be FullAttn".into()),
        }
        self.launch_hc_combine_mix_slots(self.sc.mtp_res_hc.ptr, 0, true, &mtp.block.hc_ffn, 1)?;
        self.run_moe_zero_sync_layer_k1(&mtp.block.ffn, self.layers.len())?;

        let ohc = mtp
            .head_hc
            .as_ref()
            .or(self.output_hc.as_ref())
            .ok_or("stage has no output_hc")?;
        let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
        self.launch_hc_combine_mix_slots(self.sc.mtp_res_hc.ptr, 0, true, ohc, 1)?;
        self.launch_gemv(ow, self.sc.cur.ptr(0), self.sc.logits.ptr(0), c.vocab_size, n_embd)?;
        self.launch_argmax_slots(1)?;

        self.ctx.end_capture_and_instantiate(st)
    }

    pub(crate) fn try_run_mtp_draft_graph(
        &mut self,
        next_tok: u32,
        res_slot: usize,
        trunk_pos: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<Option<MtpDraftResult>, String> {
        if res_slot > 1
            || !self.use_mmvq
            || self.cfg.n_embd % 32 != 0
            || self.kv_vram_page_budget < usize::MAX
            || branch.spilled_kv_page_pairs() > 0
            || self.kv_planner.is_some()
            || (self.cfg.expert_count > 0 && !self.hot_cache.is_layer_fully_resident(self.layers.len()))
        {
            return Ok(None);
        }
        let mtp_kv_slot = match self.mtp.as_ref().ok_or("stage has no MTP")?.block.mixer {
            GpuMixer::FullAttn { kv_slot, .. } => kv_slot,
            _ => return Ok(None),
        };
        self.ctx.set_current()?;
        if self.graph_mtp[res_slot].is_none() {
            let g = self.capture_mtp_graph(res_slot)?;
            self.graph_mtp[res_slot] = Some(g);
            self.graph_captures += 1;
        }

        let t0 = Instant::now();
        let st = self.stream.stream;
        let mtp_kv_pos = branch.mtp_kv_len;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let idx_dim = self.indexer_head_size;
        let page0 = mtp_kv_pos / KV_PAGE_TOKENS;

        let _ = branch.ensure_page_mutable_kv(self.ctx, st, pool, mtp_kv_slot, page0, kv_dim, idx_dim)?;
        let raw_p = pool.ensure_mutable(self.ctx, st, &mut branch.idx_raw_tail_slabs[mtp_kv_slot])?;
        self.upload_kv_page_tables(mtp_kv_slot, 0, pool, branch)?;

        let raw_idx = IDX_RAW_PTR_BASE + mtp_kv_slot;
        self.pin.ptrs0.as_mut_slice()[raw_idx] = raw_p;
        self.pin.step_meta.as_mut_slice()[0] = mtp_kv_pos as i32;
        self.pin.step_meta.as_mut_slice()[1] = mtp_kv_pos as i32;
        self.pin.step_meta.as_mut_slice()[2] = trunk_pos as i32;
        self.pin.step_meta.as_mut_slice()[3] = trunk_pos as i32;

        self.lookup_token_embd_into(next_tok, 0)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.step_meta.ptr, self.pin.step_meta.as_slice(), st)?;
        self.ctx.copy_htod_async(
            self.sc.ptrs0.ptr + (raw_idx * 8) as u64,
            &self.pin.ptrs0.as_slice()[raw_idx..=raw_idx],
            st,
        )?;

        let graph = self.graph_mtp[res_slot].as_ref().unwrap();
        self.ctx.launch_graph(graph, st)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
        self.ctx.stream_sync(st)?;

        branch.mtp_kv_len += 1;
        self.hot_cache.hits += self.cfg.expert_used_count as u64;
        Ok(Some(MtpDraftResult {
            draft_token: self.pin.arg_i[0].as_slice()[0] as u32,
            mtp_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    // =========================================================================

}
