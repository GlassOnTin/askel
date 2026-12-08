// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Native Quantized Vulkan 1.0 Compute Backend for Hybrid `Qwen4` MoE (`qwen4exp`) (`V65`).
//!
//! Uploads compressed GGUF trunk tensors (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q5_0`, `Q5_1`, `IQ4_NL`,
//! `BF16`, `F16`, `F32`) directly into `<= 512 MiB` Vulkan `StorageBuffer` chunks with `1.00×`
//! raw weight footprint (`0` FP16 weight expansion; the multi-GiB shard-2 `PLE` N-gram table
//! remains zero-copy `mmap`'d on CPU), and executes batched `HC`, `PLE`, `GatedDeltaNet SSM`,
//! `FullAttn + QSA`, `256`-expert `top-K` sparse `MoE` (`27` GEMVs + fused `SwiGLU` in 1 queue
//! submit), `248,320`-row `LM Head`, and `MTP` projections via [`crate::vulkan_spirv_quant`].

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::gguf::GgmlType;
use crate::quant_k::row_byte_stride;
use crate::qwen4_full::{
    FfnViews, HcMixerViews, LayerBlock, MixerKind, Qwen4FullModel, TensorView,
};
use crate::vulkan_compute::{
    AllocatedBuffer, VkDescriptorPool, VkDescriptorSet, VulkanComputeContext,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, WEIGHT_CHUNK_MAX_BYTES,
};
use crate::vulkan_spirv::SwigluPushConstants;
use crate::vulkan_spirv_quant::{QuantGemvPushConstants, QuantShaderKind};

#[derive(Clone, Copy, Debug)]
struct GpuQuantSlice {
    kind: QuantShaderKind,
    chunk_idx: usize,
    w_base_bytes: u32,
    n_cols: u32,
}

/// GPU-resident quantized weight store + coherent activation buffer for [`Qwen4FullModel`].
pub struct VulkanQwen4Backend {
    pub ctx: Arc<VulkanComputeContext>,
    pub upload_ms: f64,
    pub weight_bytes: usize,
    weight_chunks: Vec<AllocatedBuffer>,
    bias_buf: AllocatedBuffer,
    act_buf: AllocatedBuffer,
    act_floats: usize,
    desc_pool: VkDescriptorPool,
    desc_sets: Vec<VkDescriptorSet>,
    /// Keyed by raw GGUF byte offset (`TensorView::off` or `moe.*_exps.off + e_idx * exp_bytes`).
    slices: HashMap<usize, GpuQuantSlice>,
}

unsafe impl Send for VulkanQwen4Backend {}
unsafe impl Sync for VulkanQwen4Backend {}

impl VulkanQwen4Backend {
    pub fn upload_from_model(
        ctx: Arc<VulkanComputeContext>,
        model: &Qwen4FullModel,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let raw = model.gguf.raw_bytes();
        let c = &model.cfg;
        let hc_dim = model.hc_mult * c.n_embd;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;

        struct SlicePacker {
            /// Per-chunk `(total_bytes, Vec<(dst_off, raw_off, byte_len)>)` — 0 intermediate heap copies!
            chunks: Vec<(usize, Vec<(usize, usize, usize)>)>,
            slices: HashMap<usize, GpuQuantSlice>,
        }
        impl SlicePacker {
            fn reg(
                &mut self,
                ggml_type: GgmlType,
                off: usize,
                n_rows: usize,
                n_cols: usize,
            ) -> Result<(), String> {
                if self.slices.contains_key(&off) {
                    return Ok(());
                }
                let kind = QuantShaderKind::from_ggml_type(ggml_type)?;
                let row_b = row_byte_stride(ggml_type, n_cols)?;
                let byte_len = n_rows
                    .checked_mul(row_b)
                    .ok_or_else(|| "VulkanQwen4MatrixOverflow".to_string())?;
                let aligned = (byte_len + 3) & !3;
                if aligned > WEIGHT_CHUNK_MAX_BYTES {
                    return Err(format!(
                        "VulkanQwen4MatrixTooLarge: {aligned} B > {WEIGHT_CHUNK_MAX_BYTES} B"
                    ));
                }
                if self.chunks.last().unwrap().0 > 0
                    && self.chunks.last().unwrap().0 + aligned > WEIGHT_CHUNK_MAX_BYTES
                {
                    self.chunks.push((0, Vec::new()));
                }
                let chunk_idx = self.chunks.len() - 1;
                let cur = self.chunks.last_mut().unwrap();
                let w_base_bytes = cur.0 as u32;
                cur.1.push((cur.0, off, byte_len));
                cur.0 += aligned;
                self.slices.insert(
                    off,
                    GpuQuantSlice {
                        kind,
                        chunk_idx,
                        w_base_bytes,
                        n_cols: n_cols as u32,
                    },
                );
                Ok(())
            }

            fn reg_tv(
                &mut self,
                tv: TensorView,
                n_rows: usize,
                n_cols: usize,
            ) -> Result<(), String> {
                self.reg(tv.ggml_type, tv.off, n_rows, n_cols)
            }

            fn reg_hc(
                &mut self,
                hc: &HcMixerViews,
                hc_low_rank: usize,
                hc_dim: usize,
                hc_mult: usize,
            ) -> Result<(), String> {
                if let Some(d) = hc.down {
                    self.reg_tv(d, hc_low_rank, hc_dim)?;
                }
                if let Some(u) = hc.up {
                    self.reg_tv(u, hc_dim, hc_low_rank)?;
                }
                if let Some(inj) = hc.inject {
                    self.reg_tv(inj, hc_mult, hc_dim)?;
                }
                Ok(())
            }
        }

        let mut packer = SlicePacker {
            chunks: vec![(0, Vec::new())],
            slices: HashMap::new(),
        };

        let reg_block = |p: &mut SlicePacker, blk: &LayerBlock| -> Result<(), String> {
            p.reg_hc(&blk.hc_attn, model.hc_low_rank, hc_dim, model.hc_mult)?;
            match &blk.mixer {
                MixerKind::Ssm { views: v, .. } => {
                    p.reg_tv(v.attn_qkv, qkv_dim, c.n_embd)?;
                    p.reg_tv(v.attn_gate, c.ssm_inner_size, c.n_embd)?;
                    p.reg_tv(v.ssm_alpha, c.ssm_time_step_rank, c.n_embd)?;
                    p.reg_tv(v.ssm_beta, c.ssm_time_step_rank, c.n_embd)?;
                    p.reg_tv(v.ssm_out, c.n_embd, c.ssm_inner_size)?;
                }
                MixerKind::FullAttn { views: v, .. } => {
                    if let Some(iq) = v.indexer_q_proj {
                        p.reg_tv(
                            iq,
                            model.indexer_n_head * model.indexer_head_size,
                            c.n_embd,
                        )?;
                    }
                    if let Some(ik) = v.indexer_k_proj {
                        p.reg_tv(ik, model.indexer_head_size, c.n_embd)?;
                    }
                    p.reg_tv(v.attn_q, q_dim * 2, c.n_embd)?;
                    p.reg_tv(v.attn_k, kv_dim, c.n_embd)?;
                    p.reg_tv(v.attn_v, kv_dim, c.n_embd)?;
                    p.reg_tv(v.attn_output, c.n_embd, q_dim)?;
                }
            }
            p.reg_hc(&blk.hc_ffn, model.hc_low_rank, hc_dim, model.hc_mult)?;
            match &blk.ffn {
                FfnViews::Dense(d) => {
                    p.reg_tv(d.gate, d.n_ff, c.n_embd)?;
                    p.reg_tv(d.up, d.n_ff, c.n_embd)?;
                    p.reg_tv(d.down, c.n_embd, d.n_ff)?;
                }
                FfnViews::Moe(moe) => {
                    p.reg_tv(moe.gate_inp, c.expert_count, c.n_embd)?;
                    let g_exp_b = c.n_ff_exp * row_byte_stride(moe.gate_exps.ggml_type, c.n_embd)?;
                    let u_exp_b = c.n_ff_exp * row_byte_stride(moe.up_exps.ggml_type, c.n_embd)?;
                    let d_exp_b = c.n_embd * row_byte_stride(moe.down_exps.ggml_type, c.n_ff_exp)?;
                    for e in 0..c.expert_count {
                        p.reg(
                            moe.gate_exps.ggml_type,
                            moe.gate_exps.off + e * g_exp_b,
                            c.n_ff_exp,
                            c.n_embd,
                        )?;
                        p.reg(
                            moe.up_exps.ggml_type,
                            moe.up_exps.off + e * u_exp_b,
                            c.n_ff_exp,
                            c.n_embd,
                        )?;
                        p.reg(
                            moe.down_exps.ggml_type,
                            moe.down_exps.off + e * d_exp_b,
                            c.n_embd,
                            c.n_ff_exp,
                        )?;
                    }
                    p.reg_tv(moe.shexp_gate, c.n_ff_shexp, c.n_embd)?;
                    p.reg_tv(moe.shexp_up, c.n_ff_shexp, c.n_embd)?;
                    p.reg_tv(moe.shexp_down, c.n_embd, c.n_ff_shexp)?;
                }
            }
            Ok(())
        };

        if let Some(ref ple) = model.ple {
            let ple_dim = ple.n_heads * ple.head_dim;
            packer.reg_tv(ple.ple_key, hc_dim, ple_dim)?;
            packer.reg_tv(ple.ple_value, c.n_embd, ple_dim)?;
        }
        for blk in &model.layers {
            reg_block(&mut packer, blk)?;
        }
        packer.reg_hc(&model.output_hc, model.hc_low_rank, hc_dim, model.hc_mult)?;
        packer.reg_tv(model.output_weight, c.vocab_size, c.n_embd)?;
        if let Some(ref mtp) = model.mtp {
            packer.reg_tv(mtp.eh_proj, c.n_embd, 2 * c.n_embd)?;
            reg_block(&mut packer, &mtp.block)?;
        }
        let chunk_plans = packer.chunks;
        let slices = packer.slices;

        // Check total device memory budget before uploading multi-GiB models
        let total_weight_bytes: usize = chunk_plans.iter().map(|(sz, _)| *sz).sum();
        let avail_bytes = (ctx.info.vram_mib as usize).saturating_mul(1024 * 1024);
        if avail_bytes > 0 && total_weight_bytes > avail_bytes.saturating_sub(64 * 1024 * 1024) {
            return Err(format!(
                "VulkanOom: quantized Qwen4 trunk requires {:.1} MiB > {} MiB Vulkan device-local heap on {}",
                total_weight_bytes as f64 / (1024.0 * 1024.0),
                ctx.info.vram_mib,
                ctx.info.name
            ));
        }

        let mut weight_chunks = Vec::with_capacity(chunk_plans.len());
        for (chunk_len, spans) in &chunk_plans {
            weight_chunks.push(ctx.upload_scatter_ranges(raw, *chunk_len, spans)?);
        }
        drop(chunk_plans);

        let bias_buf = ctx.upload_static_bytes(&[0u8; 16])?;

        // Upper-bound float capacity for `act_buf` across all batched passes
        let ple_dim_max = model
            .ple
            .as_ref()
            .map(|p| p.n_heads * p.head_dim)
            .unwrap_or(0);
        let max_in = [
            hc_dim,
            2 * c.n_embd,
            q_dim,
            c.ssm_inner_size,
            ple_dim_max,
            model.hc_low_rank,
        ]
        .into_iter()
        .max()
        .unwrap_or(4096);
        let max_out = [
            c.vocab_size,
            qkv_dim + c.ssm_inner_size + 2 * c.ssm_time_step_rank,
            2 * q_dim + 2 * kv_dim + (model.indexer_n_head + 1) * model.indexer_head_size,
            hc_dim + model.hc_low_rank + model.hc_mult,
            c.expert_count,
        ]
        .into_iter()
        .max()
        .unwrap_or(4096);
        let top_k = c.expert_used_count.max(1);
        let total_moe_ff = top_k * c.n_ff_exp + c.n_ff_shexp.max(c.n_ff_exp);
        let moe_floats = c.n_embd + 3 * total_moe_ff + (top_k + 1) * c.n_embd;
        let dense_ff_max = model
            .layers
            .iter()
            .filter_map(|b| match &b.ffn {
                FfnViews::Dense(d) => Some(d.n_ff),
                FfnViews::Moe(_) => None,
            })
            .max()
            .unwrap_or(0);
        let dense_floats = c.n_embd + 3 * dense_ff_max + c.n_embd;
        let act_floats = (max_in + max_out)
            .max(moe_floats)
            .max(dense_floats)
            .max(4096)
            + 256;

        let act_buf = ctx.alloc_buffer(
            act_floats * 4,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            true,
        )?;
        let (desc_pool, desc_sets) =
            ctx.create_chunk_descriptor_sets(&weight_chunks, &act_buf, &bias_buf)?;

        Ok(Self {
            ctx,
            upload_ms: t0.elapsed().as_secs_f64() * 1000.0,
            weight_bytes: total_weight_bytes,
            weight_chunks,
            bias_buf,
            act_buf,
            act_floats,
            desc_pool,
            desc_sets,
            slices,
        })
    }

    #[inline]
    fn act_slice(&self, off: u32, len: usize) -> &[f32] {
        debug_assert!((off as usize) + len <= self.act_floats);
        unsafe {
            core::slice::from_raw_parts((self.act_buf.mapped as *const f32).add(off as usize), len)
        }
    }

    #[inline]
    fn act_slice_mut(&mut self, off: u32, len: usize) -> &mut [f32] {
        debug_assert!((off as usize) + len <= self.act_floats);
        unsafe {
            core::slice::from_raw_parts_mut(
                (self.act_buf.mapped as *mut f32).add(off as usize),
                len,
            )
        }
    }

    #[inline]
    fn lookup_slice(&self, gguf_off: usize) -> Result<GpuQuantSlice, String> {
        self.slices
            .get(&gguf_off)
            .copied()
            .ok_or_else(|| format!("VulkanQwen4SliceMissing: gguf_off={gguf_off}"))
    }

    /// Execute `1..N` quantized GEMVs sharing the same input vector `x` in a single Vulkan submit.
    pub fn dispatch_gemv_multi(
        &mut self,
        x: &[f32],
        ops: &mut [(usize, &mut [f32])],
    ) -> Result<(), String> {
        self.act_slice_mut(0, x.len()).copy_from_slice(x);
        let x_off = 0u32;
        let mut cur_y = x.len() as u32;
        let mut cmds: Vec<(QuantShaderKind, VkDescriptorSet, QuantGemvPushConstants, u32)> =
            Vec::with_capacity(ops.len());
        for (gguf_off, out_sl) in ops.iter() {
            let sl = self.lookup_slice(*gguf_off)?;
            let n_rows = out_sl.len() as u32;
            let pc = QuantGemvPushConstants {
                n_cols: sl.n_cols,
                w_base_bytes: sl.w_base_bytes,
                x_offset: x_off,
                y_offset: cur_y,
                bias_offset: 0,
                mode: 0,
                n_rows,
            };
            cmds.push((sl.kind, self.desc_sets[sl.chunk_idx], pc, cur_y));
            cur_y += n_rows;
        }
        self.ctx.record_and_submit_sync(|cb| {
            for &(kind, ds, ref pc, _) in &cmds {
                self.ctx.cmd_dispatch_quant_gemv(cb, kind, ds, pc, 1);
            }
        })?;
        for ((_, out_sl), &(_, _, _, y_off)) in ops.iter_mut().zip(&cmds) {
            let len = out_sl.len();
            out_sl.copy_from_slice(self.act_slice(y_off, len));
        }
        Ok(())
    }

    /// Execute fused `Dense` FFN (`gate` + `up` -> `SwiGLU` -> `down`) in 1 Vulkan submit.
    pub fn dispatch_dense_ffn(
        &mut self,
        cur: &[f32],
        gate_off: usize,
        up_off: usize,
        down_off: usize,
        n_ff: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let sg = self.lookup_slice(gate_off)?;
        let su = self.lookup_slice(up_off)?;
        let sd = self.lookup_slice(down_off)?;
        let n_embd = cur.len() as u32;
        let n_ff_u = n_ff as u32;

        let off_x = 0u32;
        let off_g = off_x + n_embd;
        let off_u = off_g + n_ff_u;
        let off_sw = off_u + n_ff_u;
        let off_out = off_sw + n_ff_u;

        self.act_slice_mut(off_x, cur.len()).copy_from_slice(cur);
        let dsg = self.desc_sets[sg.chunk_idx];
        let dsu = self.desc_sets[su.chunk_idx];
        let dsd = self.desc_sets[sd.chunk_idx];

        let pc_g = QuantGemvPushConstants {
            n_cols: sg.n_cols,
            w_base_bytes: sg.w_base_bytes,
            x_offset: off_x,
            y_offset: off_g,
            bias_offset: 0,
            mode: 0,
            n_rows: n_ff_u,
        };
        let pc_u = QuantGemvPushConstants {
            n_cols: su.n_cols,
            w_base_bytes: su.w_base_bytes,
            x_offset: off_x,
            y_offset: off_u,
            bias_offset: 0,
            mode: 0,
            n_rows: n_ff_u,
        };
        let pc_sw = SwigluPushConstants {
            n: n_ff_u,
            gate_offset: off_g,
            up_offset: off_u,
            out_offset: off_sw,
        };
        let pc_d = QuantGemvPushConstants {
            n_cols: sd.n_cols,
            w_base_bytes: sd.w_base_bytes,
            x_offset: off_sw,
            y_offset: off_out,
            bias_offset: 0,
            mode: 0,
            n_rows: out.len() as u32,
        };

        self.ctx.record_and_submit_sync(|cb| {
            self.ctx.cmd_dispatch_quant_gemv(cb, sg.kind, dsg, &pc_g, 1);
            self.ctx.cmd_dispatch_quant_gemv(cb, su.kind, dsu, &pc_u, 1);
            self.ctx.cmd_compute_barrier(cb);
            self.ctx.cmd_dispatch_swiglu(cb, dsg, &pc_sw);
            self.ctx.cmd_compute_barrier(cb);
            self.ctx.cmd_dispatch_quant_gemv(cb, sd.kind, dsd, &pc_d, 1);
        })?;
        out.copy_from_slice(self.act_slice(off_out, out.len()));
        Ok(())
    }

    /// Execute all `top_k` routed experts + `1` shared expert (`3 * (top_k + 1)` GEMVs + fused
    /// `SwiGLU` + weighted `mode = 4` output scaling) in a SINGLE Vulkan command buffer submission.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_sparse_moe(
        &mut self,
        cur: &[f32],
        routed: &[(usize, usize, usize, f32)],
        n_ff_exp: usize,
        sh_gate_off: usize,
        sh_up_off: usize,
        sh_down_off: usize,
        sh_scale: f32,
        n_ff_sh: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let n_embd = cur.len();
        let n_embd_u = n_embd as u32;
        let total_experts = routed.len() + 1;
        let total_ff = routed.len() * n_ff_exp + n_ff_sh;
        let total_ff_u = total_ff as u32;

        let off_x = 0u32;
        let off_gates = off_x + n_embd_u;
        let off_ups = off_gates + total_ff_u;
        let off_sw = off_ups + total_ff_u;
        let off_downs = off_sw + total_ff_u;

        self.act_slice_mut(off_x, n_embd).copy_from_slice(cur);

        let mut gu_cmds: Vec<(QuantShaderKind, VkDescriptorSet, QuantGemvPushConstants)> =
            Vec::with_capacity(total_experts * 2);
        let mut d_cmds: Vec<(QuantShaderKind, VkDescriptorSet, QuantGemvPushConstants)> =
            Vec::with_capacity(total_experts);

        let mut ff_cursor = 0u32;
        for (k, &(g_off, u_off, d_off, weight)) in routed.iter().enumerate() {
            let sg = self.lookup_slice(g_off)?;
            let su = self.lookup_slice(u_off)?;
            let sd = self.lookup_slice(d_off)?;
            let nf = n_ff_exp as u32;
            gu_cmds.push((
                sg.kind,
                self.desc_sets[sg.chunk_idx],
                QuantGemvPushConstants {
                    n_cols: sg.n_cols,
                    w_base_bytes: sg.w_base_bytes,
                    x_offset: off_x,
                    y_offset: off_gates + ff_cursor,
                    bias_offset: 0,
                    mode: 0,
                    n_rows: nf,
                },
            ));
            gu_cmds.push((
                su.kind,
                self.desc_sets[su.chunk_idx],
                QuantGemvPushConstants {
                    n_cols: su.n_cols,
                    w_base_bytes: su.w_base_bytes,
                    x_offset: off_x,
                    y_offset: off_ups + ff_cursor,
                    bias_offset: 0,
                    mode: 0,
                    n_rows: nf,
                },
            ));
            d_cmds.push((
                sd.kind,
                self.desc_sets[sd.chunk_idx],
                QuantGemvPushConstants {
                    n_cols: sd.n_cols,
                    w_base_bytes: sd.w_base_bytes,
                    x_offset: off_sw + ff_cursor,
                    y_offset: off_downs + (k as u32) * n_embd_u,
                    bias_offset: weight.to_bits(),
                    mode: 4,
                    n_rows: n_embd_u,
                },
            ));
            ff_cursor += nf;
        }

        // Shared expert
        {
            let sg = self.lookup_slice(sh_gate_off)?;
            let su = self.lookup_slice(sh_up_off)?;
            let sd = self.lookup_slice(sh_down_off)?;
            let nf = n_ff_sh as u32;
            gu_cmds.push((
                sg.kind,
                self.desc_sets[sg.chunk_idx],
                QuantGemvPushConstants {
                    n_cols: sg.n_cols,
                    w_base_bytes: sg.w_base_bytes,
                    x_offset: off_x,
                    y_offset: off_gates + ff_cursor,
                    bias_offset: 0,
                    mode: 0,
                    n_rows: nf,
                },
            ));
            gu_cmds.push((
                su.kind,
                self.desc_sets[su.chunk_idx],
                QuantGemvPushConstants {
                    n_cols: su.n_cols,
                    w_base_bytes: su.w_base_bytes,
                    x_offset: off_x,
                    y_offset: off_ups + ff_cursor,
                    bias_offset: 0,
                    mode: 0,
                    n_rows: nf,
                },
            ));
            d_cmds.push((
                sd.kind,
                self.desc_sets[sd.chunk_idx],
                QuantGemvPushConstants {
                    n_cols: sd.n_cols,
                    w_base_bytes: sd.w_base_bytes,
                    x_offset: off_sw + ff_cursor,
                    y_offset: off_downs + (routed.len() as u32) * n_embd_u,
                    bias_offset: sh_scale.to_bits(),
                    mode: 4,
                    n_rows: n_embd_u,
                },
            ));
        }

        let pc_sw = SwigluPushConstants {
            n: total_ff_u,
            gate_offset: off_gates,
            up_offset: off_ups,
            out_offset: off_sw,
        };
        let ds0 = self.desc_sets[0];

        self.ctx.record_and_submit_sync(|cb| {
            for &(kind, ds, ref pc) in &gu_cmds {
                self.ctx.cmd_dispatch_quant_gemv(cb, kind, ds, pc, 1);
            }
            self.ctx.cmd_compute_barrier(cb);
            self.ctx.cmd_dispatch_swiglu(cb, ds0, &pc_sw);
            self.ctx.cmd_compute_barrier(cb);
            for &(kind, ds, ref pc) in &d_cmds {
                self.ctx.cmd_dispatch_quant_gemv(cb, kind, ds, pc, 1);
            }
        })?;

        // Deterministic accumulation in routed-then-shared order matching CPU `run_sparse_moe`
        out.fill(0.0);
        let downs = self.act_slice(off_downs, total_experts * n_embd);
        for k in 0..total_experts {
            let sl = &downs[k * n_embd..(k + 1) * n_embd];
            for i in 0..n_embd {
                out[i] += sl[i];
            }
        }
        Ok(())
    }
}

impl Drop for VulkanQwen4Backend {
    fn drop(&mut self) {
        self.ctx.destroy_descriptor_pool_raw(self.desc_pool);
        self.ctx.free_buffer(&mut self.act_buf);
        self.ctx.free_buffer(&mut self.bias_buf);
        for chunk in &mut self.weight_chunks {
            self.ctx.free_buffer(chunk);
        }
    }
}

/// Build a self-contained multi-quant (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q5_1`, `IQ4_NL`, `BF16`,
/// `F32`) hybrid `qwen4exp` GGUF v3 checkpoint (`3` trunk layers: `SSM+MoE`, `SSM+PLE+MoE`,
/// `FullAttn+QSA+MoE`, plus `blk.3` `MTP` draft head) for fast deterministic CPU-vs-Vulkan
/// `Qwen4` MoE verification.
pub fn write_synthetic_qwen4exp_multiquant_gguf(path: &std::path::Path) -> Result<(), String> {
    use crate::qwen_engine::f32_to_f16_bits_pub;

    let n_embd = 256u64;
    let vocab = 64u64;
    let n_exp = 8u64;
    let top_k = 3u64;
    let n_ff_exp = 256u64;
    let n_ff_sh = 256u64;
    let hc_mult = 4u64;
    let hc_low_rank = 64u64;
    let hc_dim = hc_mult * n_embd; // 1024
    let n_head = 4u64;
    let n_head_kv = 2u64;
    let head_dim = 64u64;
    let q_dim = n_head * head_dim; // 256
    let kv_dim = n_head_kv * head_dim; // 128
    let ssm_conv_k = 4u64;
    let ssm_state = 32u64;
    let ssm_groups = 2u64;
    let ssm_rank = 4u64;
    let ssm_inner = 128u64;
    let qkv_dim = 2 * ssm_groups * ssm_state + ssm_inner; // 256
    let idx_n_head = 2u64;
    let idx_dim = 64u64;
    let ple_head_dim = 64u64;
    let ple_heads_per_ng = 2u64;
    let ple_n_heads = 4u64;
    let ple_dim = ple_n_heads * ple_head_dim; // 256
    let ple_table_rows = 64u64;

    enum MetaVal {
        Str(&'static str),
        U32(u32),
        F32(f32),
        U64Arr(Vec<u64>),
    }
    let kvs: Vec<(&'static str, MetaVal)> = vec![
        ("general.architecture", MetaVal::Str("qwen4exp")),
        ("general.name", MetaVal::Str("Synthetic-Qwen4-MoE-MultiQuant")),
        ("qwen4exp.block_count", MetaVal::U32(4)),
        ("qwen4exp.nextn_predict_layers", MetaVal::U32(1)),
        ("qwen4exp.embedding_length", MetaVal::U32(n_embd as u32)),
        ("qwen4exp.attention.head_count", MetaVal::U32(n_head as u32)),
        ("qwen4exp.attention.head_count_kv", MetaVal::U32(n_head_kv as u32)),
        ("qwen4exp.attention.key_length", MetaVal::U32(head_dim as u32)),
        ("qwen4exp.rope.dimension_count", MetaVal::U32(32)),
        ("qwen4exp.rope.freq_base", MetaVal::F32(10_000.0)),
        ("qwen4exp.attention.layer_norm_rms_epsilon", MetaVal::F32(1e-6)),
        ("qwen4exp.expert_count", MetaVal::U32(n_exp as u32)),
        ("qwen4exp.expert_used_count", MetaVal::U32(top_k as u32)),
        ("qwen4exp.expert_feed_forward_length", MetaVal::U32(n_ff_exp as u32)),
        ("qwen4exp.expert_shared_feed_forward_length", MetaVal::U32(n_ff_sh as u32)),
        ("qwen4exp.ssm.conv_kernel", MetaVal::U32(ssm_conv_k as u32)),
        ("qwen4exp.ssm.state_size", MetaVal::U32(ssm_state as u32)),
        ("qwen4exp.ssm.group_count", MetaVal::U32(ssm_groups as u32)),
        ("qwen4exp.ssm.time_step_rank", MetaVal::U32(ssm_rank as u32)),
        ("qwen4exp.ssm.inner_size", MetaVal::U32(ssm_inner as u32)),
        ("qwen4exp.full_attention_interval", MetaVal::U32(3)),
        ("qwen4exp.hyper_connection.count", MetaVal::U32(hc_mult as u32)),
        ("qwen4exp.hyper_connection.low_rank", MetaVal::U32(hc_low_rank as u32)),
        ("qwen4exp.attention.indexer.head_count", MetaVal::U32(idx_n_head as u32)),
        ("qwen4exp.attention.indexer.key_length", MetaVal::U32(idx_dim as u32)),
        ("qwen4exp.attention.indexer.top_k", MetaVal::U32(8)),
        ("qwen4exp.attention.compress_ratios", MetaVal::U64Arr(vec![0, 0, 2, 0])),
        ("qwen4exp.ple.layers", MetaVal::U64Arr(vec![1])),
        ("qwen4exp.ple.ngram_size", MetaVal::U32(3)),
        ("qwen4exp.ple.heads_per_ngram", MetaVal::U32(ple_heads_per_ng as u32)),
        ("qwen4exp.embedding_length_per_layer_input", MetaVal::U32(ple_head_dim as u32)),
        ("qwen4exp.ple.conv_kernel", MetaVal::U32(4)),
        ("qwen4exp.ple.eos_token_id", MetaVal::U32(63)),
        ("qwen4exp.ple.layer_multipliers", MetaVal::U64Arr(vec![131, 257, 521])),
        ("qwen4exp.ple.head_offsets", MetaVal::U64Arr(vec![0, 16, 32, 48])),
        ("qwen4exp.ple.head_vocab_sizes", MetaVal::U64Arr(vec![16, 16, 16, 16])),
    ];

    struct TSpec {
        name: String,
        dims: Vec<u64>,
        ty: GgmlType,
        raw_ty: u32,
        data: Vec<u8>,
    }
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut make_tensor = |name: String, dims: Vec<u64>, ty: GgmlType, raw_ty: u32, is_norm: bool, is_ssm_a: bool| -> TSpec {
        let n_elems: usize = dims.iter().copied().product::<u64>() as usize;
        let (blk_elems, blk_bytes) = ty.block_layout().unwrap();
        let n_blks = n_elems / blk_elems;
        let mut data = vec![0u8; n_blks * blk_bytes];
        for b in 0..n_blks {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let blk = &mut data[b * blk_bytes..(b + 1) * blk_bytes];
            if ty == GgmlType::F32 {
                let v = if is_ssm_a {
                    -0.25f32 - ((b % 5) as f32) * 0.1
                } else if is_norm {
                    0.85f32 + ((b % 7) as f32) * 0.05
                } else {
                    (((seed >> 20) as i32 % 41 - 20) as f32) * 0.015
                };
                blk.copy_from_slice(&v.to_le_bytes());
            } else if ty == GgmlType::Bf16 {
                let v = (((seed >> 20) as i32 % 41 - 20) as f32) * 0.02;
                let bits = (v.to_bits() >> 16) as u16;
                blk.copy_from_slice(&bits.to_le_bytes());
            } else {
                for byte in blk.iter_mut() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *byte = ((seed >> 24) & 0x3F) as u8;
                }
                let sc = ((((b * 7 + 3) % 11) as f32) - 5.0) * 0.008;
                let mn = ((((b * 5 + 1) % 7) as f32) - 3.0) * 0.003;
                let h_sc = f32_to_f16_bits_pub(sc).to_le_bytes();
                let h_mn = f32_to_f16_bits_pub(mn).to_le_bytes();
                match ty {
                    GgmlType::Q8_0 | GgmlType::Iq4Nl => blk[0..2].copy_from_slice(&h_sc),
                    GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q5_1 => {
                        blk[0..2].copy_from_slice(&h_sc);
                        blk[2..4].copy_from_slice(&h_mn);
                    }
                    GgmlType::Q6K => blk[208..210].copy_from_slice(&h_sc),
                    _ => unreachable!(),
                }
            }
        }
        TSpec { name, dims, ty, raw_ty, data }
    };

    let mut tensors = Vec::new();
    tensors.push(make_tensor("token_embd.weight".into(), vec![n_embd, vocab], GgmlType::Q8_0, 8, false, false));
    tensors.push(make_tensor("output.weight".into(), vec![n_embd, vocab], GgmlType::Q6K, 14, false, false));
    tensors.push(make_tensor("output_hc_norm.weight".into(), vec![hc_dim], GgmlType::F32, 0, true, false));
    tensors.push(make_tensor("output_hc_down.weight".into(), vec![hc_dim, hc_low_rank], GgmlType::Q8_0, 8, false, false));
    tensors.push(make_tensor("output_hc_up.weight".into(), vec![hc_low_rank, hc_dim], GgmlType::Q8_0, 8, false, false));

    // blk.1 PLE (`IQ4_NL` table + `Q4_K` key + `Q5_K` value)
    tensors.push(make_tensor("per_layer_token_embd.weight".into(), vec![ple_head_dim, ple_table_rows], GgmlType::Iq4Nl, 20, false, false));
    tensors.push(make_tensor("blk.1.ple_key.weight".into(), vec![ple_dim, hc_dim], GgmlType::Q4K, 12, false, false));
    tensors.push(make_tensor("blk.1.ple_value.weight".into(), vec![ple_dim, n_embd], GgmlType::Q5K, 13, false, false));
    tensors.push(make_tensor("blk.1.ple_norm_key.weight".into(), vec![hc_dim], GgmlType::F32, 0, true, false));
    tensors.push(make_tensor("blk.1.ple_norm_query.weight".into(), vec![hc_dim], GgmlType::F32, 0, true, false));
    tensors.push(make_tensor("blk.1.ple_norm_conv.weight".into(), vec![hc_dim], GgmlType::F32, 0, true, false));
    tensors.push(make_tensor("blk.1.ple_conv1d.weight".into(), vec![4, hc_dim], GgmlType::F32, 0, false, false));

    for il in 0..4usize {
        let is_ssm = il < 2;
        tensors.push(make_tensor(format!("blk.{il}.hc_attn_norm.weight"), vec![hc_dim], GgmlType::F32, 0, true, false));
        tensors.push(make_tensor(format!("blk.{il}.hc_attn_down.weight"), vec![hc_dim, hc_low_rank], GgmlType::Q4K, 12, false, false));
        tensors.push(make_tensor(format!("blk.{il}.hc_attn_up.weight"), vec![hc_low_rank, hc_dim], GgmlType::Q8_0, 8, false, false));
        tensors.push(make_tensor(format!("blk.{il}.hc_attn_inject.weight"), vec![hc_dim, hc_mult], GgmlType::Q5K, 13, false, false));

        if is_ssm {
            tensors.push(make_tensor(format!("blk.{il}.attn_qkv.weight"), vec![n_embd, qkv_dim], GgmlType::Q4K, 12, false, false));
            tensors.push(make_tensor(format!("blk.{il}.attn_gate.weight"), vec![n_embd, ssm_inner], GgmlType::Q5K, 13, false, false));
            tensors.push(make_tensor(format!("blk.{il}.ssm_conv1d.weight"), vec![ssm_conv_k, qkv_dim], GgmlType::F32, 0, false, false));
            tensors.push(make_tensor(format!("blk.{il}.ssm_a"), vec![ssm_rank], GgmlType::F32, 0, false, true));
            tensors.push(make_tensor(format!("blk.{il}.ssm_dt.bias"), vec![ssm_rank], GgmlType::F32, 0, false, false));
            tensors.push(make_tensor(format!("blk.{il}.ssm_alpha.weight"), vec![n_embd, ssm_rank], GgmlType::F32, 0, false, false));
            tensors.push(make_tensor(format!("blk.{il}.ssm_beta.weight"), vec![n_embd, ssm_rank], GgmlType::F32, 0, false, false));
            tensors.push(make_tensor(format!("blk.{il}.ssm_norm.weight"), vec![ssm_state], GgmlType::F32, 0, true, false));
            tensors.push(make_tensor(format!("blk.{il}.ssm_out.weight"), vec![ssm_inner, n_embd], GgmlType::Q8_0, 8, false, false));
        } else {
            tensors.push(make_tensor(format!("blk.{il}.attn_q.weight"), vec![n_embd, q_dim * 2], GgmlType::Q4K, 12, false, false));
            tensors.push(make_tensor(format!("blk.{il}.attn_k.weight"), vec![n_embd, kv_dim], GgmlType::Q5K, 13, false, false));
            tensors.push(make_tensor(format!("blk.{il}.attn_v.weight"), vec![n_embd, kv_dim], GgmlType::Q6K, 14, false, false));
            tensors.push(make_tensor(format!("blk.{il}.attn_q_norm.weight"), vec![head_dim], GgmlType::F32, 0, true, false));
            tensors.push(make_tensor(format!("blk.{il}.attn_k_norm.weight"), vec![head_dim], GgmlType::F32, 0, true, false));
            tensors.push(make_tensor(format!("blk.{il}.attn_output.weight"), vec![q_dim, n_embd], GgmlType::Q4K, 12, false, false));
            if il == 2 {
                tensors.push(make_tensor("blk.2.indexer.q_proj.weight".into(), vec![n_embd, idx_n_head * idx_dim], GgmlType::Bf16, 30, false, false));
                tensors.push(make_tensor("blk.2.indexer.k_proj.weight".into(), vec![n_embd, idx_dim], GgmlType::Bf16, 30, false, false));
                tensors.push(make_tensor("blk.2.indexer.q_norm.weight".into(), vec![idx_dim], GgmlType::F32, 0, true, false));
                tensors.push(make_tensor("blk.2.indexer.k_norm.weight".into(), vec![idx_dim], GgmlType::F32, 0, true, false));
            }
        }

        tensors.push(make_tensor(format!("blk.{il}.hc_ffn_norm.weight"), vec![hc_dim], GgmlType::F32, 0, true, false));
        tensors.push(make_tensor(format!("blk.{il}.hc_ffn_down.weight"), vec![hc_dim, hc_low_rank], GgmlType::Q6K, 14, false, false));
        tensors.push(make_tensor(format!("blk.{il}.hc_ffn_up.weight"), vec![hc_low_rank, hc_dim], GgmlType::Q8_0, 8, false, false));
        tensors.push(make_tensor(format!("blk.{il}.hc_ffn_inject.weight"), vec![hc_dim, hc_mult], GgmlType::Q4K, 12, false, false));

        // 8-expert top-3 MoE mixing Q4_K, Q5_K, Q5_1, Q6_K, Q8_0, F32
        tensors.push(make_tensor(format!("blk.{il}.ffn_gate_inp.weight"), vec![n_embd, n_exp], GgmlType::F32, 0, false, false));
        tensors.push(make_tensor(format!("blk.{il}.ffn_gate_exps.weight"), vec![n_embd, n_ff_exp, n_exp], GgmlType::Q4K, 12, false, false));
        tensors.push(make_tensor(format!("blk.{il}.ffn_up_exps.weight"), vec![n_embd, n_ff_exp, n_exp], GgmlType::Q5K, 13, false, false));
        tensors.push(make_tensor(format!("blk.{il}.ffn_down_exps.weight"), vec![n_ff_exp, n_embd, n_exp], GgmlType::Q5_1, 7, false, false));
        tensors.push(make_tensor(format!("blk.{il}.ffn_gate_inp_shexp.weight"), vec![n_embd], GgmlType::F32, 0, false, false));
        tensors.push(make_tensor(format!("blk.{il}.ffn_gate_shexp.weight"), vec![n_embd, n_ff_sh], GgmlType::Q6K, 14, false, false));
        tensors.push(make_tensor(format!("blk.{il}.ffn_up_shexp.weight"), vec![n_embd, n_ff_sh], GgmlType::Q8_0, 8, false, false));
        tensors.push(make_tensor(format!("blk.{il}.ffn_down_shexp.weight"), vec![n_ff_sh, n_embd], GgmlType::Q4K, 12, false, false));
    }

    tensors.push(make_tensor("blk.3.nextn.enorm.weight".into(), vec![n_embd], GgmlType::F32, 0, true, false));
    tensors.push(make_tensor("blk.3.nextn.hnorm.weight".into(), vec![hc_dim], GgmlType::F32, 0, true, false));
    tensors.push(make_tensor("blk.3.nextn.eh_proj.weight".into(), vec![2 * n_embd, n_embd], GgmlType::Q4K, 12, false, false));

    let mut buf = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (k, v) in &kvs {
        push_str(&mut buf, k);
        match v {
            MetaVal::Str(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut buf, s);
            }
            MetaVal::U32(u) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&u.to_le_bytes());
            }
            MetaVal::F32(f) => {
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&f.to_le_bytes());
            }
            MetaVal::U64Arr(arr) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&10u32.to_le_bytes());
                buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for &x in arr {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }

    let mut cur_off = 0u64;
    let mut rel_offs = Vec::with_capacity(tensors.len());
    for t in &tensors {
        cur_off = (cur_off + 31) & !31;
        rel_offs.push(cur_off);
        let _ = t.ty;
        push_str(&mut buf, &t.name);
        buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&t.raw_ty.to_le_bytes());
        buf.extend_from_slice(&cur_off.to_le_bytes());
        cur_off += t.data.len() as u64;
    }

    let data_base = (buf.len() + 31) & !31;
    buf.resize(data_base, 0);
    for (t, &ro) in tensors.iter().zip(&rel_offs) {
        buf.resize(data_base + ro as usize, 0);
        buf.extend_from_slice(&t.data);
    }
    std::fs::write(path, &buf).map_err(|e| format!("write synthetic qwen4exp gguf: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::qwen4_full::{Qwen4FullBranch, Qwen4FullModel};
    use crate::qwen_engine::{NeuralKvBranch, QwenModel};
    use crate::slab::SlabStore;

    #[test]
    fn vulkan_qwen4_moe_multiquant_matches_cpu_trunk_ple_qsa_mtp_and_cow_fork() {
        let Ok(devs) = VulkanComputeContext::probe_devices() else {
            return;
        };
        if devs.is_empty() {
            return;
        }
        let gguf_path = std::env::temp_dir().join(format!(
            "askel-vk-qwen4-moe-test-{}.gguf",
            std::process::id()
        ));
        write_synthetic_qwen4exp_multiquant_gguf(&gguf_path).expect("build synthetic qwen4exp");
        let gguf = Arc::new(GgufFile::open(&gguf_path).expect("open gguf"));

        let cpu_m = Qwen4FullModel::from_gguf(Arc::clone(&gguf), 2).expect("cpu Qwen4FullModel");
        let mut vk_m = Qwen4FullModel::from_gguf(Arc::clone(&gguf), 2).expect("vk Qwen4FullModel");
        let vk_info = vk_m.attach_vulkan(None).expect("attach Vulkan to Qwen4FullModel");

        // Verify zero FP16 weight expansion (uploaded bytes <= raw GGUF file size)
        let vk_wb = vk_m.vulkan_weight_bytes().unwrap();
        let file_b = gguf.raw_bytes().len();
        assert!(
            vk_wb <= file_b,
            "expected quantized 1.0x upload <= {file_b} B, got {vk_wb} B"
        );

        let slabs_c = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let slabs_v = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let mut br_c = Qwen4FullBranch::new(slabs_c, &cpu_m);
        let mut br_v = Qwen4FullBranch::new(slabs_v, &vk_m);

        // Step 6 tokens (`> compress_ratio = 2` so QSA pooled block scoring + PLE + SSM + MoE + MTP all run!)
        for (step, &tok) in [3u32, 11, 19, 7, 29, 41].iter().enumerate() {
            let rep_c = cpu_m.forward_token(tok, true, &mut br_c).unwrap();
            let rep_v = vk_m.forward_token(tok, true, &mut br_v).unwrap();

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut max_diff = 0.0f32;
            let mut max_mag = 1.0f32;
            for (&a, &b) in rep_c.logits.iter().zip(&rep_v.logits) {
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
                max_diff = max_diff.max((a - b).abs());
                max_mag = max_mag.max(a.abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let rel_diff = max_diff / max_mag;
            assert!(
                cos > 0.999999 && rel_diff < 2e-4,
                "step {step} tok={tok}: cos={cos:.8} max_diff={max_diff:.3e} rel={rel_diff:.3e}"
            );
            assert_eq!(rep_c.top5[0].0, rep_v.top5[0].0, "top-1 mismatch at step {step}");
            assert_eq!(rep_c.mtp_top1_token, rep_v.mtp_top1_token, "MTP top-1 mismatch at step {step}");
        }

        // Also verify `QwenModel::attach_vulkan` works seamlessly for `qwen4exp` + O(1) CoW fork!
        let mut qm = QwenModel::from_gguf(Arc::clone(&gguf), 2).unwrap();
        let attached = qm.attach_vulkan(None).unwrap();
        assert_eq!(attached.vendor_id, vk_info.vendor_id);
        let slabs_q = Arc::new(SlabStore::new(64 * 1024 * 1024, None).unwrap());
        let mut kv_q = NeuralKvBranch::new(slabs_q, qm.cfg.n_layer, qm.cfg.n_kv_embd);
        let l_q = qm.forward_tokens_batched(&[3, 11, 19], &mut kv_q, true).unwrap();
        assert_eq!(l_q.len(), 64);
        let mut forked = kv_q.fork().unwrap();
        let l_f1 = qm.forward_token(7, &mut forked).unwrap();
        let l_q1 = qm.forward_token(7, &mut kv_q).unwrap();
        assert_eq!(l_f1, l_q1, "O(1) CoW fork divergence on Vulkan Qwen4 MoE");

        println!(
            "Vulkan Qwen4 MoE multi-quant verified on {} (0x{:04x}): weight_bytes={vk_wb}/{file_b} B (0 FP16 expansion)",
            vk_info.name, vk_info.vendor_id
        );
        let _ = std::fs::remove_file(&gguf_path);
    }

    #[test]
    fn vulkan_qwen4_35b_a3b_live_parity_when_requested() {
        if std::env::var("ASKEL_TEST_QWEN4_35B_VULKAN").ok().as_deref() != Some("1") {
            return;
        }
        let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from) else {
            return;
        };
        let p = home.join(
            "models/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        );
        if !p.is_file() {
            return;
        }
        let gguf = Arc::new(GgufFile::open(&p).expect("open 35B gguf"));
        let tok = crate::gguf::QwenBpeTokenizer::from_gguf(&gguf).expect("tok");
        let ids = tok.encode("6 * 7 =", false);

        let cpu_m = Qwen4FullModel::from_gguf(Arc::clone(&gguf), 16).expect("cpu 35B");
        let t_up = Instant::now();
        let mut vk_m = Qwen4FullModel::from_gguf(Arc::clone(&gguf), 4).expect("vk 35B");
        let vk_info = vk_m.attach_vulkan(None).expect("attach Vulkan to 35B");
        let upload_s = t_up.elapsed().as_secs_f64();
        let vk_wb = vk_m.vulkan_weight_bytes().unwrap();

        let slabs_c = Arc::new(SlabStore::new(128 * 1024 * 1024, None).unwrap());
        let slabs_v = Arc::new(SlabStore::new(128 * 1024 * 1024, None).unwrap());
        let mut br_c = Qwen4FullBranch::new(slabs_c, &cpu_m);
        let mut br_v = Qwen4FullBranch::new(slabs_v, &vk_m);

        let last_idx = ids.len() - 1;
        let mut rep_c = None;
        let mut rep_v = None;
        let t_vk = Instant::now();
        for (i, &id) in ids.iter().enumerate() {
            let want_lm = i == last_idx;
            let rc = cpu_m.forward_token(id, want_lm, &mut br_c).unwrap();
            let rv = vk_m.forward_token(id, want_lm, &mut br_v).unwrap();
            if want_lm {
                rep_c = Some(rc);
                rep_v = Some(rv);
            }
        }
        let total_s = t_vk.elapsed().as_secs_f64();
        let rc = rep_c.unwrap();
        let rv = rep_v.unwrap();

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_diff = 0.0f32;
        for (&a, &b) in rc.logits.iter().zip(&rv.logits) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
            max_diff = max_diff.max((a - b).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        println!(
            "LIVE Qwen4-35B-A3B Vulkan on {} (0x{:04x}): upload={upload_s:.2}s, weight_gib={:.2} GiB (file={:.2} GiB), prompt_toks={}, cos={cos:.6}, max_diff={max_diff:.4e}, cpu_top1={:?} ({:?}), vk_top1={:?} ({:?}), cpu_mtp={}, vk_mtp={}, vk_step_ms={:.1}ms, peak_rss={:.1} MiB, wall={total_s:.2}s",
            vk_info.name,
            vk_info.vendor_id,
            vk_wb as f64 / (1024.0 * 1024.0 * 1024.0),
            gguf.raw_bytes().len() as f64 / (1024.0 * 1024.0 * 1024.0),
            ids.len(),
            rc.top5[0],
            tok.decode(&[rc.top5[0].0]),
            rv.top5[0],
            tok.decode(&[rv.top5[0].0]),
            rc.mtp_top1_token,
            rv.mtp_top1_token,
            rv.total_ms,
            rv.peak_rss_mib,
        );
        assert!(cos > 0.9999, "35B cos={cos}");
        assert_eq!(rc.top5[0].0, rv.top5[0].0, "35B top1 mismatch");
        assert_eq!(rc.mtp_top1_token, rv.mtp_top1_token, "35B MTP top1 mismatch");
    }
}
