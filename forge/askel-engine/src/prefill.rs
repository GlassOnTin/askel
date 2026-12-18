//! Batched Prompt Prefill (`B <= MAX_PREFILL_BATCH = 1024`) with Weight-Reuse `sm_120` GEMMs,
//! Batched Register-Resident SSM Recurrence, Batched Paged `FP16` QSA/FullAttn, Live GDDR7<->DDR5
//! KV Spilling/Hydration, and Group-by-Expert `AVX-512 VNNI` CPU MoE.

use std::ffi::c_void;
use std::time::Instant;

use askel_runtime::gguf::GgmlType;
use askel_runtime::qwen4_block::current_vm_rss_mib;

use crate::engine::{
    GpuHcMixer, GpuMixer, HybridFfn, HybridQwen4V17Engine, StepTelemetry, MAX_PREFILL_BATCH,
};
use crate::moe_pool::ExpertTokenGroup;
use crate::paged_kv::{
    select_top_qsa_blocks, KV_PAGE_TOKENS, NATIVE_MAX_PAGES, QSA_BLOCKS_PER_PAGE,
    QSA_TOP_K_BLOCKS,
};
use crate::state_tree::{GpuSlabPool, HybridCowBranch, NvmeTierCtx};

impl<'ctx> HybridQwen4V17Engine<'ctx> {
    pub(crate) fn launch_hc_mix_batch(&self, hc: &GpuHcMixer<'ctx>, batch: usize) -> Result<(), String> {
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
        if self.use_mmq && batch >= 8 {
            self.launch_quantize_q8_1(self.sc.batch.cur.ptr, self.sc.batch.cur_q8.ptr, batch, n_embd)?;
        }
        Ok(())
    }

    pub(crate) fn launch_hc_combine_batch(&self, batch: usize) -> Result<(), String> {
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

    pub(crate) fn run_ple_gpu_batch(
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

        let row_bytes = ple.row_bytes;
        let raw = ple.table_gguf.raw_bytes();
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
                    crate::qwen4_loader::dequant_table_row(
                        ple.table_type,
                        &table_bytes[roff..roff + row_bytes],
                        &mut ple_dst[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                    )?;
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

    fn launch_indirect_cached_moe_batch(
        &self,
        cache_layer: usize,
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

        if self.use_mmq && batch >= 8 && gu_type != GgmlType::Bf16 && dn_type != GgmlType::Bf16 {
            let n_exp = self.cfg.expert_count;
            let gu_fn = match gu_type {
                GgmlType::Q4K => self.k.moe_grouped_gu_q4k,
                GgmlType::Q5K => self.k.moe_grouped_gu_q5k,
                GgmlType::Q6K => self.k.moe_grouped_gu_q6k,
                GgmlType::Q8_0 => self.k.moe_grouped_gu_q80,
                other => return Err(format!("unsupported grouped MoE gate/up type {other:?}")),
            };
            let dn_fn = match dn_type {
                GgmlType::Q4K => self.k.moe_grouped_dn_q4k,
                GgmlType::Q5K => self.k.moe_grouped_dn_q5k,
                GgmlType::Q6K => self.k.moe_grouped_dn_q6k,
                GgmlType::Q5_1 => self.k.moe_grouped_dn_q51,
                GgmlType::Q8_0 => self.k.moe_grouped_dn_q80,
                other => return Err(format!("unsupported grouped MoE down type {other:?}")),
            };
            // 1. Single-CTA 512-bucket counting sort of cached expert pairs
            {
                let mut pti = self.sc.batch.top_ids.ptr;
                let mut ptw = self.sc.batch.top_wts.ptr;
                let mut ptbl = self.hot_cache.layer_table_ptr(cache_layer);
                let mut poff = self.sc.batch.moe_offsets.ptr;
                let mut pst = self.sc.batch.moe_sorted_toks.ptr;
                let mut psk = self.sc.batch.moe_sorted_k.ptr;
                let mut psw = self.sc.batch.moe_sorted_wts.ptr;
                let mut bs = batch as i32;
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 9] = [
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void,
                    &mut ptbl as *mut _ as *mut c_void,
                    &mut poff as *mut _ as *mut c_void,
                    &mut pst as *mut _ as *mut c_void,
                    &mut psk as *mut _ as *mut c_void,
                    &mut psw as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_group_tokens, [1, 1, 1], [512, 1, 1], 0, &mut a)?;
            }
            // 2. Expert-grouped INT8 Tensor Core Gate+Up+SwiGLU (reads each active expert ONCE per 32-tok tile!)
            {
                let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
                let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
                let mut uo = up_off;
                let mut ptbl = self.hot_cache.layer_table_ptr(cache_layer);
                let mut poff = self.sc.batch.moe_offsets.ptr;
                let mut pst = self.sc.batch.moe_sorted_toks.ptr;
                let mut px = self.sc.batch.cur_q8.ptr;
                let mut pi = self.sc.batch.ind_inter.ptr;
                let mut nf = n_ff as i32;
                let mut nc = n_embd as i32;
                let mut a: [*mut c_void; 10] = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                    &mut uo as *mut _ as *mut c_void,
                    &mut ptbl as *mut _ as *mut c_void,
                    &mut poff as *mut _ as *mut c_void,
                    &mut pst as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void,
                    &mut nf as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(
                    st,
                    gu_fn,
                    [n_ff.div_ceil(64) as u32, n_exp as u32, 1],
                    [128, 1, 1],
                    0,
                    &mut a,
                )?;
            }
            // 3. Quantize grouped SwiGLU intermediates to Q8_1
            self.launch_quantize_q8_1(
                self.sc.batch.ind_inter.ptr,
                self.sc.batch.grouped_inter_q8.ptr,
                batch * top_k,
                n_ff,
            )?;
            // 4. Expert-grouped INT8 Tensor Core Down projection -> deterministic per-(tok, k) slots
            {
                let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
                let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
                let mut dno = down_off;
                let mut ptbl = self.hot_cache.layer_table_ptr(cache_layer);
                let mut poff = self.sc.batch.moe_offsets.ptr;
                let mut pst = self.sc.batch.moe_sorted_toks.ptr;
                let mut psk = self.sc.batch.moe_sorted_k.ptr;
                let mut psw = self.sc.batch.moe_sorted_wts.ptr;
                let mut pi = self.sc.batch.grouped_inter_q8.ptr;
                let mut pdt = self.sc.batch.moe_dn_tmp.ptr;
                let mut tk = top_k as i32;
                let mut nr = n_embd as i32;
                let mut nc = n_ff as i32;
                let mut a: [*mut c_void; 13] = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void,
                    &mut dno as *mut _ as *mut c_void,
                    &mut ptbl as *mut _ as *mut c_void,
                    &mut poff as *mut _ as *mut c_void,
                    &mut pst as *mut _ as *mut c_void,
                    &mut psk as *mut _ as *mut c_void,
                    &mut psw as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void,
                    &mut pdt as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                    &mut nr as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(
                    st,
                    dn_fn,
                    [n_embd.div_ceil(64) as u32, n_exp as u32, 1],
                    [128, 1, 1],
                    0,
                    &mut a,
                )?;
            }
            // 5. Deterministic k=0..top_k scatter-reduce into moe_gpu_acc
            {
                let mut pdt = self.sc.batch.moe_dn_tmp.ptr;
                let mut psl = self.sc.batch.hit_slots.ptr;
                let mut po = self.sc.batch.moe_gpu_acc.ptr;
                let mut tk = top_k as i32;
                let mut ne = n_embd as i32;
                let mut bs = batch as i32;
                let mut a: [*mut c_void; 6] = [
                    &mut pdt as *mut _ as *mut c_void,
                    &mut psl as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(
                    st,
                    self.k.moe_grouped_reduce,
                    [n_embd.div_ceil(256) as u32, batch as u32, 1],
                    [256, 1, 1],
                    0,
                    &mut a,
                );
            }
        }

        let gu_fn = match gu_type {
            GgmlType::Q4K => self.k.moe_ind_gu_b_q4k,
            GgmlType::Q5K => self.k.moe_ind_gu_b_q5k,
            GgmlType::Q6K => self.k.moe_ind_gu_b_q6k,
            GgmlType::Q8_0 => self.k.moe_ind_gu_b_q80,
            GgmlType::Bf16 => self.k.moe_ind_gu_b_bf16,
            other => return Err(format!("unsupported batched indirect MoE gate/up type {other:?}")),
        };
        let dn_fn = match dn_type {
            GgmlType::Q4K => self.k.moe_ind_dn_b_q4k,
            GgmlType::Q5K => self.k.moe_ind_dn_b_q5k,
            GgmlType::Q6K => self.k.moe_ind_dn_b_q6k,
            GgmlType::Q5_1 => self.k.moe_ind_dn_b_q51,
            GgmlType::Q8_0 => self.k.moe_ind_dn_b_q80,
            GgmlType::Bf16 => self.k.moe_ind_dn_b_bf16,
            other => return Err(format!("unsupported batched indirect MoE down type {other:?}")),
        };
        {
            let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
            let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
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
            let mut pa = self.hot_cache.arena_ptr_for_layer(cache_layer);
            let mut ss = self.hot_cache.slot_stride_for_layer(cache_layer) as u64;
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

        let fully_resident = self.hot_cache.is_layer_fully_resident(layer_idx);
        let (g_view, u_view, d_view, shexp_gi_ptr, up_off, down_off) = {
            if let HybridFfn::Dense(ref d) = self.layers[layer_idx].ffn {
                self.launch_gemm_batch(&d.gate, self.sc.batch.cur.ptr, self.sc.batch.shexp_g.ptr, d.n_ff, n_embd, batch)?;
                self.launch_gemm_batch(&d.up, self.sc.batch.cur.ptr, self.sc.batch.shexp_u.ptr, d.n_ff, n_embd, batch)?;
                {
                    let mut pg = self.sc.batch.shexp_g.ptr;
                    let mut pu = self.sc.batch.shexp_u.ptr;
                    let mut n = d.n_ff as i32;
                    let mut b = batch as i32;
                    let mut a: [*mut c_void; 4] = [
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                        &mut b as *mut _ as *mut c_void,
                    ];
                    let total = batch * d.n_ff;
                    self.ctx.launch_on(st, self.k.swiglu_b, [total.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
                }
                self.launch_gemm_batch(&d.down, self.sc.batch.shexp_g.ptr, self.sc.batch.layer_out.ptr, n_embd, d.n_ff, batch)?;
                return Ok(());
            }
            let moe = self.layers[layer_idx].ffn.as_moe()?;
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
            if !fully_resident {
                self.ctx.copy_dtoh_async(
                    &mut self.pin.b_miss_cnts.as_mut_slice()[..batch],
                    self.sc.batch.miss_cnts.ptr,
                    st,
                )?;
                self.ctx.record_event(&self.ev_lookup, st)?;
            }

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
            layer_idx,
            g_view.ggml_type,
            d_view.ggml_type,
            up_off,
            down_off,
            batch,
        )?;

        let total_misses: usize = if fully_resident {
            0usize
        } else {
            let t_sw = Instant::now();
            self.ctx.sync_event(&self.ev_lookup)?;
            *sync_wait_ms += t_sw.elapsed().as_secs_f64() * 1000.0;
            self.pin.b_miss_cnts.as_slice()[..batch]
                .iter()
                .map(|&m| m as usize)
                .sum()
        };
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
        self.forward_stage_prefill_batch_inner(
            tokens,
            None,
            incoming_res_hc,
            export_res_hc,
            compute_last_lm_head,
            download_last_logits,
            pool,
            branch,
        )
    }

    pub fn forward_stage_vision_batch(
        &mut self,
        vis: &crate::mmproj::EncodedVisionChunk,
        incoming_res_hc: Option<&[f32]>,
        export_res_hc: Option<&mut [f32]>,
        compute_last_lm_head: bool,
        download_last_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        let img_toks = vec![crate::mmproj::IMAGE_PAD_TOKEN_ID; vis.n_tokens()];
        self.forward_stage_prefill_batch_inner(
            &img_toks,
            Some(vis),
            incoming_res_hc,
            export_res_hc,
            compute_last_lm_head,
            download_last_logits,
            pool,
            branch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_stage_prefill_batch_inner(
        &mut self,
        tokens: &[u32],
        vision_chunk: Option<&crate::mmproj::EncodedVisionChunk>,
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
        if batch == 1 && vision_chunk.is_none() {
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
        let rope_pos_start = branch.rope_pos;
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
            let emb_slice = self.pin.b_embd.as_mut_slice();
            if let Some(vis) = vision_chunk {
                if vis.embd.len() != batch * n_embd {
                    return Err(format!(
                        "vision embd len {} != batch*n_embd ({})",
                        vis.embd.len(),
                        batch * n_embd
                    ));
                }
                emb_slice[..batch * n_embd].copy_from_slice(&vis.embd);
            } else {
                let row_bytes = self.token_embd_row_bytes;
                let raw = self.gguf.raw_bytes();
                for (t, &tid) in tokens.iter().enumerate() {
                    let row = &raw[self.token_embd_off + (tid as usize) * row_bytes
                        ..self.token_embd_off + (tid as usize + 1) * row_bytes];
                    let dst = &mut emb_slice[t * n_embd..(t + 1) * n_embd];
                    crate::qwen4_loader::dequant_table_row(self.token_embd_type, row, dst)?;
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
                let rope_base_ps = if vision_chunk.is_some() {
                    0i32
                } else {
                    rope_pos_start as i32
                };
                {
                    let mut pqg = self.sc.batch.q_and_gate.ptr;
                    let mut pqn = wr.attn_q_norm;
                    let mut nh = n_head as i32;
                    let mut hd = head_dim as i32;
                    let mut rd = rope_dim as i32;
                    let mut ps = rope_base_ps;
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
                    let mut ps = rope_base_ps;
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
                if let Some(vis) = vision_chunk {
                    let mut qg_host = vec![0.0f32; batch * q_dim * 2];
                    let mut k_host = vec![0.0f32; batch * kv_dim];
                    self.ctx.copy_dtoh_async(&mut qg_host, self.sc.batch.q_and_gate.ptr, st)?;
                    self.ctx.copy_dtoh_async(&mut k_host, self.sc.batch.k.ptr, st)?;
                    self.ctx.stream_sync(st)?;
                    crate::mmproj::apply_imrope_2d_delta_in_place(
                        &mut qg_host,
                        batch,
                        n_head,
                        head_dim * 2,
                        rope_dim,
                        rope_pos_start,
                        vis.nx_merged,
                        rope_freq_base,
                    );
                    crate::mmproj::apply_imrope_2d_delta_in_place(
                        &mut k_host,
                        batch,
                        n_head_kv,
                        head_dim,
                        rope_dim,
                        rope_pos_start,
                        vis.nx_merged,
                        rope_freq_base,
                    );
                    self.ctx.copy_htod_async(self.sc.batch.q_and_gate.ptr, &qg_host, st)?;
                    self.ctx.copy_htod_async(self.sc.batch.k.ptr, &k_host, st)?;
                    self.ctx.stream_sync(st)?;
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
                    if let Some(tier) = branch.nvme.clone() {
                        // V72 planner path: dense attention reads every page, so
                        // the whole range is the win set and fully protected.
                        let mut prot = vec![false; branch.kv_k_pages[kv_slot].len()];
                        for &p in &all_p {
                            if p < prot.len() {
                                prot[p] = true;
                            }
                        }
                        self.kv_planner_tier_step(
                            branch, &tier, kv_slot, &prot, &all_p, clock, 0, pool, kv_dim, false,
                        )?;
                    } else {
                        let hyd = branch.hydrate_kv_pages(self.ctx, st, pool, kv_slot, &all_p, kv_dim, clock)?;
                        self.kv_pages_hydrated_from_ddr5 += hyd as u64;
                        if hyd > 0 {
                            self.upload_kv_page_tables(kv_slot, 0, pool, branch)?;
                        }
                    }
                    if self.use_flash_attn && head_dim == 256 {
                        let mut pqg = self.sc.batch.q_and_gate.ptr;
                        let mut pout = self.sc.batch.attn_out.ptr;
                        let mut b_i = batch as i32;
                        let mut nh = n_head as i32;
                        let mut nhkv = n_head_kv as i32;
                        let mut hd = head_dim as i32;
                        let mut ps = pos_start as i32;
                        let mut a: [*mut c_void; 9] = [
                            &mut pqg as *mut _ as *mut c_void,
                            &mut p_k_tbl as *mut _ as *mut c_void,
                            &mut p_v_tbl as *mut _ as *mut c_void,
                            &mut pout as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut nh as *mut _ as *mut c_void,
                            &mut nhkv as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut ps as *mut _ as *mut c_void,
                        ];
                        self.ctx.launch_on(
                            st,
                            self.k.qsa_flash_attn_b,
                            [n_head as u32, batch.div_ceil(16) as u32, 1],
                            [128, 1, 1],
                            0,
                            &mut a,
                        )?;
                    } else {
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
                    }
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
                        if let Some(tier) = branch.nvme.clone() {
                            // V72 planner path: same tier step as decode (the
                            // legacy per-branch budget spill is superseded by
                            // the planner's global demotion pass).
                            self.kv_planner_tier_step(
                                branch,
                                &tier,
                                kv_slot,
                                &prot,
                                &win_pages,
                                sub_clock,
                                0,
                                pool,
                                kv_dim,
                                false,
                            )?;
                        } else {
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

                // After FullAttn finishes this layer, enforce VRAM KV page budget (keep tail 2 pages hot!).
                // Skipped when a planner is attached: the global demotion pass already ran in
                // the sub-batch tier step and its protection mirrors this tail rule.
                if self.kv_vram_page_budget < usize::MAX && branch.nvme.is_none() {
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
        branch.rope_pos += match vision_chunk {
            Some(vis) => vis.n_pos(),
            None => batch,
        };

        // V72 warm-up (paper: persist the last `min(L_ext, warmup_tokens)`
        // tokens of every QSA layer to the NVMe tier and stage them so the
        // first decode steps hit the prefetch ring instead of sync misses).
        if let Some(tier) = branch.nvme.clone() {
            self.kv_planner_warmup(branch, &tier, pool)?;
        }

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

    /// V72 warm-up pass at the end of a prefill call: record each slot's tail
    /// pages with the planner, persist what `plan_warmup_persist` selects, then
    /// submit prefetches for the warm-up set so the first decode steps find
    /// blocks in the staging ring. Best-effort staging: the reap is bounded and
    /// whatever is still in flight completes at the next decode hook's poll.
    fn kv_planner_warmup(
        &mut self,
        branch: &mut HybridCowBranch,
        tier: &NvmeTierCtx,
        pool: &mut GpuSlabPool<'ctx>,
    ) -> Result<(), String> {
        let st = self.stream.stream;
        let bid = tier.branch_id;
        let warmup_tokens = tier.planner.warmup_tokens();
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let tail_pages_per_slot = warmup_tokens.div_ceil(KV_PAGE_TOKENS);
        // Grow first: `note_warmup` filters pages beyond the planner's
        // registered `max_pages`.
        let max_pages = branch
            .kv_k_pages
            .iter()
            .map(|l| l.len())
            .max()
            .unwrap_or(1)
            .max(1);
        tier.planner
            .grow_branch(bid, branch.kv_k_pages.len(), max_pages)
            .map_err(|e| format!("kv_planner_warmup grow_branch: {e}"))?;
        // V74: seed the planner's residency view from the branch's slot
        // tables. Grown pages start `Absent`; without this pass no page is
        // eligible for warm-up persist or budget demotion (V72 Gate-2 run 1:
        // the store stayed manifest-only — the tier never engaged).
        for kv_slot in 0..branch.kv_k_pages.len() {
            branch.sync_planner_slot(tier, kv_slot)?;
        }
        for kv_slot in 0..branch.kv_k_pages.len() {
            let n_pages = branch.kv_k_pages[kv_slot].len();
            if n_pages == 0 {
                continue;
            }
            let tail: Vec<u32> = (n_pages.saturating_sub(tail_pages_per_slot)..n_pages)
                .map(|p| p as u32)
                .collect();
            tier.planner.note_warmup(bid, kv_slot as u32, &tail)?;
        }
        let items = tier.planner.plan_warmup_persist(bid)?;
        if !items.is_empty() {
            branch.persist_warmup_pages(self.ctx, st, pool, kv_dim, &items)?;
        }
        // Stage the warm-up set for the first decode steps (per-call budget
        // caps; the store's staging ring caps acceptance).
        for kv_slot in 0..branch.kv_k_pages.len() {
            let prefetch = tier.planner.plan_prefetch(bid, kv_slot as u32, &[])?;
            if !prefetch.is_empty() {
                let keys: Vec<askel_runtime::kv_transport::BlockKey> =
                    prefetch.iter().map(|&(_, k)| k).collect();
                // Best-effort over-fetch: a submit failure costs bandwidth only.
                match tier.transport.prefetch_submit(&keys) {
                    Ok(accepted) => tier.planner.note_prefetch_submitted(accepted),
                    Err(e) => eprintln!("askel: NVMe warm-up prefetch skipped ({e})"),
                }
            }
        }
        // Bounded reap so the first decode step hits staging for whatever
        // completed; the remainder is reaped by the next decode hook's poll.
        let _ = tier.transport.prefetch_poll();
        Ok(())
    }

}
