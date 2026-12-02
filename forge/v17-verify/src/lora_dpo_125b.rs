//! Horizon 5 (V17 Deliverable 2B):
//! Real `125B` `Qwen3.8-Flash-Next` Final-Block (`blk.47` + `output_hc` + `248,320`-vocab `LM head`)
//! Pure-SASS `sm_120` Rank-16 `LoRA` Divergent-Span Masked `DPO + NLL` Consolidation (`0000:01:00.0`).
//!
//! Zero PyTorch, zero Python, zero cuBLAS, zero cuDNN:
//! - Reuses the already-uploaded `125B` `blk.47` + `output_hc` + `output.weight` (`Q8_0`/`F32`)
//!   GPU tensors directly from `HybridQwen4V17Engine` (0 extra GGUF loads, 0 duplicate weights).
//! - Exact analytical backward pass through `248,320`-vocab `Q8_0` `LM head` -> `output_hc`
//!   (`mix`, `up`, `silu_scale`, `down`, 4-stream `RMSNorm`) -> `res_out` (`hc_combine`) ->
//!   `shexp` (`shexp_sigmoid_gate`, `LoRA_shexp_down`, `down`, `SwiGLU`, `gate`, `up`) ->
//!   `hc_ffn` (`mix`, `up`, `silu_scale`, `down`, `inject` F32 transpose, 4-stream `RMSNorm`) ->
//!   `res_mid` (`hc_combine`) -> `LoRA_attn_output`!
//! - Verified by `6/6` central finite-difference gradient checks (`< 1e-2`), `8` AdamW steps
//!   achieving `Delta log pi(y_w) > 0` AND `Delta log pi(y_l) < 0` simultaneously, plus live
//!   `125B` `248,320`-vocab PDA JSON-Schema + `fieldsmith-mcp` (`:18789`) positive promotion &
//!   `B *= 500.0` negative rejection gates!

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::ptr;
use std::time::Instant;

use crucible_runtime::bridge::{BridgeDescriptor, BridgeRegistry};
use crucible_runtime::consent::ConsentTier;
use crucible_runtime::gguf::QwenBpeTokenizer;
use crucible_runtime::grammar::{CompiledSchema, JsonPda, VocabGrammarIndex};
use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};
use crucible_trajectories::json::{parse_json, Json};

use crate::cuda_driver::{CUdeviceptr, CUfunction, CUstream, CudaContext, CudaModule, DevBuf};
use crate::engine::{
    Blk47CapturedStep, Blk47LoraWeights, Blk47WeightRefs, GpuSlabPool, HybridQwen4V17Engine,
};
use crate::lora_dpo_v17::{
    compute_divergent_masks, load_real_contract4_pairs, GateResult, MultiStepLog, FIELDSMITH_URL,
};

pub const ADAPTER_125B_OUT: &str = ".cache/v17-125b-blk47-lora.bin";

const N_EMBD: usize = 2560;
const HC_MULT: usize = 4;
const HC_DIM: usize = N_EMBD * HC_MULT; // 10,240
const HC_LOW_RANK: usize = 320;
const Q_DIM: usize = 6144; // 24 * 256
const N_SHEXP: usize = 640;
const LORA_RANK: usize = 16;
const LORA_ALPHA: f32 = 32.0;
const LORA_SCALE: f32 = LORA_ALPHA / (LORA_RANK as f32); // 2.0
const DPO_BETA: f32 = 1.0;
const NLL_LAMBDA: f32 = 1.0;
const DPO_STEPS: usize = 8;
const ADAM_LR: f32 = 7.0e-6;
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1.0e-1;
const ADAM_WD: f32 = 0.01;

#[derive(Debug, Clone)]
pub struct Deliverable2BReport {
    pub model_name: String,
    pub vocab_size: usize,
    pub n_pairs: usize,
    pub pair_ids: Vec<String>,
    pub div_span_summary: Vec<(String, usize, usize)>,
    pub total_captured_tokens: usize,
    pub capture_s: f64,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub nll_lambda: f32,
    pub trainable_params: usize,
    pub step0_max_diff: f32,
    pub fd_checks: usize,
    pub fd_max_rel_err: f64,
    pub fd_detail: Vec<String>,
    pub steps: Vec<MultiStepLog>,
    pub adapter_path: String,
    pub adapter_bytes: usize,
    pub adapter_sha256: String,
    pub positive_gate: GateResult,
    pub negative_gate: GateResult,
    pub sha256_preserved_after_reject: bool,
}

fn init_kaiming(len: usize, fan_in: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let scale = (1.0f64 / (fan_in as f64)).sqrt() as f32;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * scale);
    }
    out
}

struct LoraParam<'ctx> {
    w: DevBuf<'ctx>,
    g: DevBuf<'ctx>,
    m: DevBuf<'ctx>,
    v: DevBuf<'ctx>,
    len: usize,
}

impl<'ctx> LoraParam<'ctx> {
    fn new(ctx: &'ctx CudaContext, init: &[f32]) -> Result<Self, String> {
        let len = init.len();
        Ok(Self {
            w: ctx.upload_f32(init)?,
            g: ctx.alloc_zeroed(len * 4)?,
            m: ctx.alloc_zeroed(len * 4)?,
            v: ctx.alloc_zeroed(len * 4)?,
            len,
        })
    }

    fn zero_grad(&self, ctx: &CudaContext) -> Result<(), String> {
        ctx.memset_zero(&self.g)
    }

    fn reset_opt(&self, ctx: &CudaContext) -> Result<(), String> {
        ctx.memset_zero(&self.g)?;
        ctx.memset_zero(&self.m)?;
        ctx.memset_zero(&self.v)
    }

    fn download(&self, ctx: &CudaContext) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; self.len];
        ctx.copy_dtoh_sync(&mut out, self.w.ptr)?;
        Ok(out)
    }

    fn download_grad(&self, ctx: &CudaContext) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; self.len];
        ctx.copy_dtoh_sync(&mut out, self.g.ptr)?;
        Ok(out)
    }
}

struct CapturedSeqGpu<'ctx> {
    d_res_in: DevBuf<'ctx>,      // [T * 10240]
    d_inject_attn: DevBuf<'ctx>, // [T * 4]
    d_attn_out: DevBuf<'ctx>,    // [T * 6144]
    d_moe_routed: DevBuf<'ctx>,  // [T * 2560]
    targets: Vec<u32>,
    ref_logp: f64,
}

struct CapturedPairGpu<'ctx> {
    pair_id: String,
    chosen: CapturedSeqGpu<'ctx>,
    rejected: CapturedSeqGpu<'ctx>,
    div_mask_w: Vec<bool>,
    div_mask_l: Vec<bool>,
    ref_div_logp_w: f64,
    ref_div_logp_l: f64,
}

struct Blk47Kernels {
    gemv_q8: CUfunction,
    gemv_f32: CUfunction,
    gemv_q8_t: CUfunction,
    gemv_f32_t_add: CUfunction,
    hc_norm: CUfunction,
    hc_silu: CUfunction,
    hc_mix: CUfunction,
    hc_combine: CUfunction,
    hc_mix_bwd: CUfunction,
    hc_silu_bwd: CUfunction,
    hc_combine_bwd: CUfunction,
    swiglu: CUfunction,
    swiglu_bwd: CUfunction,
    moe_merge: CUfunction,
    shexp_scale_bwd: CUfunction,
    rmsnorm_bwd: CUfunction,
    lora_fwd_a: CUfunction,
    lora_fwd_b_add: CUfunction,
    lora_bwd_b: CUfunction,
    lora_bwd_dmid: CUfunction,
    lora_bwd_a: CUfunction,
    lora_bwd_dx_add: CUfunction,
    softmax_stats: CUfunction,
    softmax_dpo_grad: CUfunction,
    adamw_step: CUfunction,
}

impl Blk47Kernels {
    fn load(m: &CudaModule<'_>) -> Result<Self, String> {
        Ok(Self {
            gemv_q8: m.get_fn("gemv_q8_0_sm120")?,
            gemv_f32: m.get_fn("gemv_f32_sm120")?,
            gemv_q8_t: m.get_fn("gemv_q8_0_t_sm120")?,
            gemv_f32_t_add: m.get_fn("gemv_f32_t_add_sm120")?,
            hc_norm: m.get_fn("hc_4stream_norm_sm120")?,
            hc_silu: m.get_fn("hc_4stream_silu_scale_sm120")?,
            hc_mix: m.get_fn("hc_4stream_mix_sm120")?,
            hc_combine: m.get_fn("hc_4stream_combine_sm120")?,
            hc_mix_bwd: m.get_fn("hc_4stream_mix_bwd_sm120")?,
            hc_silu_bwd: m.get_fn("hc_4stream_silu_scale_bwd_sm120")?,
            hc_combine_bwd: m.get_fn("hc_4stream_combine_bwd_sm120")?,
            swiglu: m.get_fn("swiglu_mul_sm120")?,
            swiglu_bwd: m.get_fn("swiglu_bwd_sm120")?,
            moe_merge: m.get_fn("moe_merge_shexp_sm120")?,
            shexp_scale_bwd: m.get_fn("shexp_scale_bwd_sm120")?,
            rmsnorm_bwd: m.get_fn("rmsnorm_bwd_sm120")?,
            lora_fwd_a: m.get_fn("lora_fwd_a_sm120")?,
            lora_fwd_b_add: m.get_fn("lora_fwd_b_add_sm120")?,
            lora_bwd_b: m.get_fn("lora_bwd_b_sm120")?,
            lora_bwd_dmid: m.get_fn("lora_bwd_dmid_sm120")?,
            lora_bwd_a: m.get_fn("lora_bwd_a_sm120")?,
            lora_bwd_dx_add: m.get_fn("lora_bwd_dx_add_sm120")?,
            softmax_stats: m.get_fn("softmax_logprob_stats_sm120")?,
            softmax_dpo_grad: m.get_fn("softmax_dpo_grad_sm120")?,
            adamw_step: m.get_fn("adamw_step_sm120")?,
        })
    }
}

struct Blk47LoraTrainer<'ctx> {
    ctx: &'ctx CudaContext,
    stream: CUstream, // default stream (null) for 100% deterministic sync ordering
    w: Blk47WeightRefs,
    vocab_size: usize,
    rms_eps: f32,
    k: Blk47Kernels,
    // Trainable Rank-16 LoRA adapters
    a_attn: LoraParam<'ctx>,  // [16 * 6144]
    b_attn: LoraParam<'ctx>,  // [2560 * 16]
    a_shexp: LoraParam<'ctx>, // [16 * 640]
    b_shexp: LoraParam<'ctx>, // [2560 * 16]
    // Forward saved activations (single token at a time — tiny ~2.5 MiB!)
    d_mid_attn: DevBuf<'ctx>,
    d_layer_out_attn: DevBuf<'ctx>,
    d_res_mid: DevBuf<'ctx>,
    d_hc_ffn_xn: DevBuf<'ctx>,
    d_hc_ffn_lo_pre: DevBuf<'ctx>,
    d_hc_ffn_lo: DevBuf<'ctx>,
    d_hc_ffn_gate: DevBuf<'ctx>,
    d_cur_ffn: DevBuf<'ctx>,
    d_inject_ffn: DevBuf<'ctx>,
    d_sh_g: DevBuf<'ctx>,
    d_sh_u: DevBuf<'ctx>,
    d_sh_act: DevBuf<'ctx>,
    d_mid_sh: DevBuf<'ctx>,
    d_sh_proj: DevBuf<'ctx>,
    d_dummy_zero: DevBuf<'ctx>,
    d_ffn_out: DevBuf<'ctx>,
    d_res_out: DevBuf<'ctx>,
    d_out_hc_xn: DevBuf<'ctx>,
    d_out_hc_lo_pre: DevBuf<'ctx>,
    d_out_hc_lo: DevBuf<'ctx>,
    d_out_hc_gate: DevBuf<'ctx>,
    d_cur_out: DevBuf<'ctx>,
    d_logits: DevBuf<'ctx>,
    d_stats: DevBuf<'ctx>,
    d_logprob: DevBuf<'ctx>,
    // Backward scratch
    d_dlogits: DevBuf<'ctx>,
    d_dcur_out: DevBuf<'ctx>,
    d_dout_hc_xn: DevBuf<'ctx>,
    d_dout_hc_gate: DevBuf<'ctx>,
    d_dout_hc_lo: DevBuf<'ctx>,
    d_dout_hc_lo_pre: DevBuf<'ctx>,
    d_dres_out: DevBuf<'ctx>,
    d_dres_mid: DevBuf<'ctx>,
    d_dffn_out: DevBuf<'ctx>,
    d_dinject_ffn: DevBuf<'ctx>,
    d_dsh_proj: DevBuf<'ctx>,
    d_dcur_ffn: DevBuf<'ctx>,
    d_dmid: DevBuf<'ctx>,
    d_dsh_act: DevBuf<'ctx>,
    d_dsh_g: DevBuf<'ctx>,
    d_dsh_u: DevBuf<'ctx>,
    d_dhc_ffn_xn: DevBuf<'ctx>,
    d_dhc_ffn_gate: DevBuf<'ctx>,
    d_dhc_ffn_lo: DevBuf<'ctx>,
    d_dhc_ffn_lo_pre: DevBuf<'ctx>,
    d_dlayer_out_attn: DevBuf<'ctx>,
}

impl<'ctx> Blk47LoraTrainer<'ctx> {
    fn new(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        w: Blk47WeightRefs,
        vocab_size: usize,
        rms_eps: f32,
    ) -> Result<Self, String> {
        ctx.set_current()?;
        let k = Blk47Kernels::load(module)?;
        let a_attn_init = init_kaiming(LORA_RANK * Q_DIM, Q_DIM, 0x125B_0001);
        let b_attn_init = vec![0.0f32; N_EMBD * LORA_RANK];
        let a_sh_init = init_kaiming(LORA_RANK * N_SHEXP, N_SHEXP, 0x125B_0002);
        let b_sh_init = vec![0.0f32; N_EMBD * LORA_RANK];

        Ok(Self {
            ctx,
            stream: ptr::null_mut(),
            w,
            vocab_size,
            rms_eps,
            k,
            a_attn: LoraParam::new(ctx, &a_attn_init)?,
            b_attn: LoraParam::new(ctx, &b_attn_init)?,
            a_shexp: LoraParam::new(ctx, &a_sh_init)?,
            b_shexp: LoraParam::new(ctx, &b_sh_init)?,
            d_mid_attn: ctx.alloc_zeroed(LORA_RANK * 4)?,
            d_layer_out_attn: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_res_mid: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_hc_ffn_xn: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_hc_ffn_lo_pre: ctx.alloc_zeroed(HC_LOW_RANK * 4)?,
            d_hc_ffn_lo: ctx.alloc_zeroed(HC_LOW_RANK * 4)?,
            d_hc_ffn_gate: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_cur_ffn: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_inject_ffn: ctx.alloc_zeroed(HC_MULT * 4)?,
            d_sh_g: ctx.alloc_zeroed(N_SHEXP * 4)?,
            d_sh_u: ctx.alloc_zeroed(N_SHEXP * 4)?,
            d_sh_act: ctx.alloc_zeroed(N_SHEXP * 4)?,
            d_mid_sh: ctx.alloc_zeroed(LORA_RANK * 4)?,
            d_sh_proj: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_dummy_zero: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_ffn_out: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_res_out: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_out_hc_xn: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_out_hc_lo_pre: ctx.alloc_zeroed(HC_LOW_RANK * 4)?,
            d_out_hc_lo: ctx.alloc_zeroed(HC_LOW_RANK * 4)?,
            d_out_hc_gate: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_cur_out: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_logits: ctx.alloc_zeroed(vocab_size * 4)?,
            d_stats: ctx.alloc_zeroed(8)?,
            d_logprob: ctx.alloc_zeroed(8)?,
            d_dlogits: ctx.alloc_zeroed(vocab_size * 4)?,
            d_dcur_out: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_dout_hc_xn: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_dout_hc_gate: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_dout_hc_lo: ctx.alloc_zeroed(HC_LOW_RANK * 4)?,
            d_dout_hc_lo_pre: ctx.alloc_zeroed(HC_LOW_RANK * 4)?,
            d_dres_out: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_dres_mid: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_dffn_out: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_dinject_ffn: ctx.alloc_zeroed(HC_MULT * 4)?,
            d_dsh_proj: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_dcur_ffn: ctx.alloc_zeroed(N_EMBD * 4)?,
            d_dmid: ctx.alloc_zeroed(LORA_RANK * 4)?,
            d_dsh_act: ctx.alloc_zeroed(N_SHEXP * 4)?,
            d_dsh_g: ctx.alloc_zeroed(N_SHEXP * 4)?,
            d_dsh_u: ctx.alloc_zeroed(N_SHEXP * 4)?,
            d_dhc_ffn_xn: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_dhc_ffn_gate: ctx.alloc_zeroed(HC_DIM * 4)?,
            d_dhc_ffn_lo: ctx.alloc_zeroed(HC_LOW_RANK * 4)?,
            d_dhc_ffn_lo_pre: ctx.alloc_zeroed(HC_LOW_RANK * 4)?,
            d_dlayer_out_attn: ctx.alloc_zeroed(N_EMBD * 4)?,
        })
    }

    fn launch_gemv_q8(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut px = x_ptr;
        let mut pb = 0u64;
        let mut py = y_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let mut a: [*mut c_void; 6] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream, self.k.gemv_q8, [n_rows.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a)
    }

    fn launch_gemv_f32(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut px = x_ptr;
        let mut py = y_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let mut a: [*mut c_void; 5] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream, self.k.gemv_f32, [n_rows.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a)
    }

    fn launch_gemv_q8_t(
        &self,
        w_ptr: CUdeviceptr,
        dy_ptr: CUdeviceptr,
        dx_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        accumulate: i32,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut pdy = dy_ptr;
        let mut pdx = dx_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let mut acc = accumulate;
        let mut a: [*mut c_void; 6] = [
            &mut pw as *mut _ as *mut c_void,
            &mut pdy as *mut _ as *mut c_void,
            &mut pdx as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream, self.k.gemv_q8_t, [(n_cols / 32) as u32, 1, 1], [256, 1, 1], 0, &mut a)
    }

    fn launch_lora_fwd(
        &self,
        x_ptr: CUdeviceptr,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        mid_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<(), String> {
        {
            let mut px = x_ptr;
            let mut pa = a_ptr;
            let mut pm = mid_ptr;
            let mut id = in_dim as i32;
            let mut args: [*mut c_void; 4] = [
                &mut px as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.lora_fwd_a, [LORA_RANK as u32, 1, 1], [256, 1, 1], 0, &mut args)?;
        }
        {
            let mut pm = mid_ptr;
            let mut pb = b_ptr;
            let mut py = y_ptr;
            let mut od = out_dim as i32;
            let mut r = LORA_RANK as i32;
            let mut sc = LORA_SCALE;
            let mut args: [*mut c_void; 6] = [
                &mut pm as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.lora_fwd_b_add, [out_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut args)
        }
    }

    fn launch_lora_bwd(
        &self,
        dy_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        mid_ptr: CUdeviceptr,
        a: &LoraParam<'ctx>,
        b: &LoraParam<'ctx>,
        in_dim: usize,
        out_dim: usize,
        dx_add_ptr: Option<CUdeviceptr>,
    ) -> Result<(), String> {
        {
            let mut pdy = dy_ptr;
            let mut pm = mid_ptr;
            let mut pgb = b.g.ptr;
            let mut od = out_dim as i32;
            let mut r = LORA_RANK as i32;
            let mut sc = LORA_SCALE;
            let mut args: [*mut c_void; 6] = [
                &mut pdy as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pgb as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.lora_bwd_b, [(out_dim * LORA_RANK).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut args)?;
        }
        {
            let mut pdy = dy_ptr;
            let mut pb = b.w.ptr;
            let mut pdm = self.d_dmid.ptr;
            let mut od = out_dim as i32;
            let mut r = LORA_RANK as i32;
            let mut sc = LORA_SCALE;
            let mut args: [*mut c_void; 6] = [
                &mut pdy as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pdm as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.lora_bwd_dmid, [LORA_RANK as u32, 1, 1], [256, 1, 1], 0, &mut args)?;
        }
        {
            let mut pdm = self.d_dmid.ptr;
            let mut px = x_ptr;
            let mut pga = a.g.ptr;
            let mut id = in_dim as i32;
            let mut r = LORA_RANK as i32;
            let mut args: [*mut c_void; 5] = [
                &mut pdm as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pga as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.lora_bwd_a, [(LORA_RANK * in_dim).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut args)?;
        }
        if let Some(dx_ptr) = dx_add_ptr {
            let mut pdm = self.d_dmid.ptr;
            let mut pa = a.w.ptr;
            let mut pdx = dx_ptr;
            let mut id = in_dim as i32;
            let mut r = LORA_RANK as i32;
            let mut args: [*mut c_void; 5] = [
                &mut pdm as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut pdx as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut r as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.lora_bwd_dx_add, [in_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut args)?;
        }
        Ok(())
    }

    /// Forward ONE captured token through `blk.47` (`attn_output+LoRA`, `hc_ffn`, `shexp+LoRA`, `moe_routed`)
    /// + `output_hc` + `248,320`-vocab `Q8_0` `LM head`, saving all intermediates and returning exact FP64 `log_prob`.
    fn forward_token(
        &self,
        seq: &CapturedSeqGpu<'_>,
        idx: usize,
        apply_lora: bool,
    ) -> Result<f64, String> {
        let res_in_ptr = seq.d_res_in.ptr + (idx * HC_DIM * 4) as u64;
        let inj_attn_ptr = seq.d_inject_attn.ptr + (idx * HC_MULT * 4) as u64;
        let attn_out_ptr = seq.d_attn_out.ptr + (idx * Q_DIM * 4) as u64;
        let moe_routed_ptr = seq.d_moe_routed.ptr + (idx * N_EMBD * 4) as u64;
        let target_id = seq.targets[idx] as i32;
        let inv_hc = 1.0f32 / (HC_MULT as f32);

        // 1. `attn_output` + `LoRA_attn`
        self.launch_gemv_q8(self.w.attn_output_ptr, attn_out_ptr, self.d_layer_out_attn.ptr, N_EMBD, Q_DIM)?;
        if apply_lora {
            self.launch_lora_fwd(
                attn_out_ptr,
                self.a_attn.w.ptr,
                self.b_attn.w.ptr,
                self.d_mid_attn.ptr,
                self.d_layer_out_attn.ptr,
                Q_DIM,
                N_EMBD,
            )?;
        }

        // 2. `res_mid = res_in + hc_combine(layer_out_attn, inject_attn)`
        self.ctx.copy_dtod_ptr_async(self.d_res_mid.ptr, res_in_ptr, HC_DIM * 4, self.stream)?;
        {
            let mut pr = self.d_res_mid.ptr;
            let mut pb = self.d_layer_out_attn.ptr;
            let mut pi = inj_attn_ptr;
            let mut ne = N_EMBD as i32;
            let mut hm = HC_MULT as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pr as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_combine, [N_EMBD.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        // 3. `hc_ffn(res_mid)`
        {
            let mut px = self.d_res_mid.ptr;
            let mut pw = self.w.hc_ffn_norm_ptr;
            let mut po = self.d_hc_ffn_xn.ptr;
            let mut ne = N_EMBD as i32;
            let mut eps = self.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_norm, [HC_MULT as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8(self.w.hc_ffn_down_ptr, self.d_hc_ffn_xn.ptr, self.d_hc_ffn_lo_pre.ptr, HC_LOW_RANK, HC_DIM)?;
        self.ctx.copy_dtod_ptr_async(self.d_hc_ffn_lo.ptr, self.d_hc_ffn_lo_pre.ptr, HC_LOW_RANK * 4, self.stream)?;
        {
            let mut plo = self.d_hc_ffn_lo.ptr;
            let mut n = HC_LOW_RANK as i32;
            let mut ih = inv_hc;
            let mut a: [*mut c_void; 3] = [
                &mut plo as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut ih as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_silu, [HC_LOW_RANK.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8(self.w.hc_ffn_up_ptr, self.d_hc_ffn_lo.ptr, self.d_hc_ffn_gate.ptr, HC_DIM, HC_LOW_RANK)?;
        {
            let mut pxn = self.d_hc_ffn_xn.ptr;
            let mut pg = self.d_hc_ffn_gate.ptr;
            let mut pm = self.d_cur_ffn.ptr;
            let mut ne = N_EMBD as i32;
            let mut hm = HC_MULT as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_mix, [N_EMBD.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_f32(self.w.hc_ffn_inject_ptr, self.d_hc_ffn_xn.ptr, self.d_inject_ffn.ptr, HC_MULT, HC_DIM)?;

        // 4. `shexp(cur_ffn)` + `LoRA_shexp` + `moe_routed`
        self.launch_gemv_q8(self.w.shexp_gate_ptr, self.d_cur_ffn.ptr, self.d_sh_g.ptr, N_SHEXP, N_EMBD)?;
        self.launch_gemv_q8(self.w.shexp_up_ptr, self.d_cur_ffn.ptr, self.d_sh_u.ptr, N_SHEXP, N_EMBD)?;
        self.ctx.copy_dtod_ptr_async(self.d_sh_act.ptr, self.d_sh_g.ptr, N_SHEXP * 4, self.stream)?;
        {
            let mut pg = self.d_sh_act.ptr;
            let mut pu = self.d_sh_u.ptr;
            let mut n = N_SHEXP as i32;
            let mut a: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.swiglu, [N_SHEXP.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8(self.w.shexp_down_ptr, self.d_sh_act.ptr, self.d_sh_proj.ptr, N_EMBD, N_SHEXP)?;
        if apply_lora {
            self.launch_lora_fwd(
                self.d_sh_act.ptr,
                self.a_shexp.w.ptr,
                self.b_shexp.w.ptr,
                self.d_mid_sh.ptr,
                self.d_sh_proj.ptr,
                N_SHEXP,
                N_EMBD,
            )?;
        }
        {
            let mut pgi = self.w.shexp_gate_inp_ptr;
            let mut pcur = self.d_cur_ffn.ptr;
            let mut psh = self.d_sh_proj.ptr;
            let mut pga = moe_routed_ptr;
            let mut pcm = self.d_dummy_zero.ptr;
            let mut pout = self.d_ffn_out.ptr;
            let mut ne = N_EMBD as i32;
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
            self.ctx.launch_on(self.stream, self.k.moe_merge, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        // 5. `res_out = res_mid + hc_combine(ffn_out, inject_ffn)`
        self.ctx.copy_dtod_ptr_async(self.d_res_out.ptr, self.d_res_mid.ptr, HC_DIM * 4, self.stream)?;
        {
            let mut pr = self.d_res_out.ptr;
            let mut pb = self.d_ffn_out.ptr;
            let mut pi = self.d_inject_ffn.ptr;
            let mut ne = N_EMBD as i32;
            let mut hm = HC_MULT as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pr as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_combine, [N_EMBD.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        // 6. `output_hc(res_out)` -> `248,320`-vocab `Q8_0` `LM head`
        {
            let mut px = self.d_res_out.ptr;
            let mut pw = self.w.output_hc_norm_ptr;
            let mut po = self.d_out_hc_xn.ptr;
            let mut ne = N_EMBD as i32;
            let mut eps = self.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_norm, [HC_MULT as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8(self.w.output_hc_down_ptr, self.d_out_hc_xn.ptr, self.d_out_hc_lo_pre.ptr, HC_LOW_RANK, HC_DIM)?;
        self.ctx.copy_dtod_ptr_async(self.d_out_hc_lo.ptr, self.d_out_hc_lo_pre.ptr, HC_LOW_RANK * 4, self.stream)?;
        {
            let mut plo = self.d_out_hc_lo.ptr;
            let mut n = HC_LOW_RANK as i32;
            let mut ih = inv_hc;
            let mut a: [*mut c_void; 3] = [
                &mut plo as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut ih as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_silu, [HC_LOW_RANK.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8(self.w.output_hc_up_ptr, self.d_out_hc_lo.ptr, self.d_out_hc_gate.ptr, HC_DIM, HC_LOW_RANK)?;
        {
            let mut pxn = self.d_out_hc_xn.ptr;
            let mut pg = self.d_out_hc_gate.ptr;
            let mut pm = self.d_cur_out.ptr;
            let mut ne = N_EMBD as i32;
            let mut hm = HC_MULT as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_mix, [N_EMBD.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8(self.w.output_weight_ptr, self.d_cur_out.ptr, self.d_logits.ptr, self.vocab_size, N_EMBD)?;

        // 7. Exact FP64 `log_softmax`
        {
            let mut plog = self.d_logits.ptr;
            let mut pst = self.d_stats.ptr;
            let mut plp = self.d_logprob.ptr;
            let mut v_i = self.vocab_size as i32;
            let mut tgt = target_id;
            let mut a: [*mut c_void; 5] = [
                &mut plog as *mut _ as *mut c_void,
                &mut pst as *mut _ as *mut c_void,
                &mut plp as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut tgt as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.softmax_stats, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        let mut lp = [0.0f64; 1];
        self.ctx.copy_dtoh_sync(&mut lp, self.d_logprob.ptr)?;
        if !lp[0].is_finite() {
            let count_bad = |ptr: CUdeviceptr, n: usize| -> usize {
                let mut v = vec![0.0f32; n];
                let _ = self.ctx.copy_dtoh_sync(&mut v, ptr);
                v.iter().filter(|x| !x.is_finite()).count()
            };
            let mut inj = [0.0f32; 4];
            let _ = self.ctx.copy_dtoh_sync(&mut inj, inj_attn_ptr);
            let mut injf = [0.0f32; 4];
            let _ = self.ctx.copy_dtoh_sync(&mut injf, self.d_inject_ffn.ptr);
            let mut ao = vec![0.0f32; Q_DIM];
            let _ = self.ctx.copy_dtoh_sync(&mut ao, attn_out_ptr);
            let ao_max = ao.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let mut loa = vec![0.0f32; N_EMBD];
            let _ = self.ctx.copy_dtoh_sync(&mut loa, self.d_layer_out_attn.ptr);
            let first_nan = loa.iter().position(|x| !x.is_finite());
            return Err(format!(
                "forward_token NaN (idx={idx} tgt={target_id}): ao_max={ao_max:e} ao[0..4]={:?} first_nan={first_nan:?} lo_a={} res_m={} cur_o={}",
                &ao[..4],
                count_bad(self.d_layer_out_attn.ptr, N_EMBD),
                count_bad(self.d_res_mid.ptr, HC_DIM),
                count_bad(self.d_cur_out.ptr, N_EMBD),
            ));
        }
        Ok(lp[0])
    }

    /// Exact analytical backward pass for ONE captured token (assumes `forward_token(..., idx, true)`
    /// was just executed so all forward intermediates match `idx`), accumulating into `a_attn/b_attn/a_shexp/b_shexp.g`.
    fn backward_token_after_fwd(
        &self,
        seq: &CapturedSeqGpu<'_>,
        idx: usize,
        coeff: f32,
    ) -> Result<(), String> {
        let inj_attn_ptr = seq.d_inject_attn.ptr + (idx * HC_MULT * 4) as u64;
        let attn_out_ptr = seq.d_attn_out.ptr + (idx * Q_DIM * 4) as u64;
        let target_id = seq.targets[idx] as i32;
        let inv_hc = 1.0f32 / (HC_MULT as f32);

        // 1. `softmax_dpo_grad` -> `248,320` `LM head` transpose
        {
            let mut plog = self.d_logits.ptr;
            let mut pst = self.d_stats.ptr;
            let mut pdl = self.d_dlogits.ptr;
            let mut v_i = self.vocab_size as i32;
            let mut tgt = target_id;
            let mut cf = coeff;
            let mut a: [*mut c_void; 6] = [
                &mut plog as *mut _ as *mut c_void,
                &mut pst as *mut _ as *mut c_void,
                &mut pdl as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut tgt as *mut _ as *mut c_void,
                &mut cf as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                self.stream,
                self.k.softmax_dpo_grad,
                [self.vocab_size.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut a,
            )?;
        }
        self.launch_gemv_q8_t(self.w.output_weight_ptr, self.d_dlogits.ptr, self.d_dcur_out.ptr, self.vocab_size, N_EMBD, 0)?;

        // 2. `output_hc` backward
        {
            let mut pdc = self.d_dcur_out.ptr;
            let mut pxn = self.d_out_hc_xn.ptr;
            let mut pg = self.d_out_hc_gate.ptr;
            let mut pdxn = self.d_dout_hc_xn.ptr;
            let mut pdg = self.d_dout_hc_gate.ptr;
            let mut ne = N_EMBD as i32;
            let mut hm = HC_MULT as i32;
            let mut a: [*mut c_void; 7] = [
                &mut pdc as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pdxn as *mut _ as *mut c_void,
                &mut pdg as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_mix_bwd, [HC_DIM.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8_t(self.w.output_hc_up_ptr, self.d_dout_hc_gate.ptr, self.d_dout_hc_lo.ptr, HC_DIM, HC_LOW_RANK, 0)?;
        {
            let mut pdlo = self.d_dout_hc_lo.ptr;
            let mut plp = self.d_out_hc_lo_pre.ptr;
            let mut pdlp = self.d_dout_hc_lo_pre.ptr;
            let mut n = HC_LOW_RANK as i32;
            let mut ih = inv_hc;
            let mut a: [*mut c_void; 5] = [
                &mut pdlo as *mut _ as *mut c_void,
                &mut plp as *mut _ as *mut c_void,
                &mut pdlp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut ih as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_silu_bwd, [HC_LOW_RANK.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8_t(self.w.output_hc_down_ptr, self.d_dout_hc_lo_pre.ptr, self.d_dout_hc_xn.ptr, HC_LOW_RANK, HC_DIM, 1)?;
        for c in 0..HC_MULT {
            let off = (c * N_EMBD * 4) as u64;
            let mut pdy = self.d_dout_hc_xn.ptr + off;
            let mut px = self.d_res_out.ptr + off;
            let mut pw = self.w.output_hc_norm_ptr + off;
            let mut pdx = self.d_dres_out.ptr + off;
            let mut n = N_EMBD as i32;
            let mut eps = self.rms_eps;
            let mut acc: i32 = 0;
            let mut a: [*mut c_void; 7] = [
                &mut pdy as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pdx as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut acc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.rmsnorm_bwd, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        // 3. `res_out = res_mid + hc_combine(ffn_out, inject_ffn)` backward
        self.ctx.copy_dtod_ptr_async(self.d_dres_mid.ptr, self.d_dres_out.ptr, HC_DIM * 4, self.stream)?;
        {
            let mut pdr = self.d_dres_out.ptr;
            let mut pbo = self.d_ffn_out.ptr;
            let mut pinj = self.d_inject_ffn.ptr;
            let mut pdbo = self.d_dffn_out.ptr;
            let mut pdinj = self.d_dinject_ffn.ptr;
            let mut ne = N_EMBD as i32;
            let mut hm = HC_MULT as i32;
            let mut a: [*mut c_void; 7] = [
                &mut pdr as *mut _ as *mut c_void,
                &mut pbo as *mut _ as *mut c_void,
                &mut pinj as *mut _ as *mut c_void,
                &mut pdbo as *mut _ as *mut c_void,
                &mut pdinj as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_combine_bwd, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        // 4. `shexp` + `LoRA_shexp` backward
        {
            let mut pdf = self.d_dffn_out.ptr;
            let mut pgi = self.w.shexp_gate_inp_ptr;
            let mut pcur = self.d_cur_ffn.ptr;
            let mut psh = self.d_sh_proj.ptr;
            let mut pdsh = self.d_dsh_proj.ptr;
            let mut pdcur = self.d_dcur_ffn.ptr;
            let mut ne = N_EMBD as i32;
            let mut a: [*mut c_void; 7] = [
                &mut pdf as *mut _ as *mut c_void,
                &mut pgi as *mut _ as *mut c_void,
                &mut pcur as *mut _ as *mut c_void,
                &mut psh as *mut _ as *mut c_void,
                &mut pdsh as *mut _ as *mut c_void,
                &mut pdcur as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.shexp_scale_bwd, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8_t(self.w.shexp_down_ptr, self.d_dsh_proj.ptr, self.d_dsh_act.ptr, N_EMBD, N_SHEXP, 0)?;
        self.launch_lora_bwd(
            self.d_dsh_proj.ptr,
            self.d_sh_act.ptr,
            self.d_mid_sh.ptr,
            &self.a_shexp,
            &self.b_shexp,
            N_SHEXP,
            N_EMBD,
            Some(self.d_dsh_act.ptr),
        )?;
        {
            let mut pda = self.d_dsh_act.ptr;
            let mut pg = self.d_sh_g.ptr;
            let mut pu = self.d_sh_u.ptr;
            let mut pdg = self.d_dsh_g.ptr;
            let mut pdu = self.d_dsh_u.ptr;
            let mut n = N_SHEXP as i32;
            let mut a: [*mut c_void; 6] = [
                &mut pda as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut pdg as *mut _ as *mut c_void,
                &mut pdu as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.swiglu_bwd, [N_SHEXP.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8_t(self.w.shexp_gate_ptr, self.d_dsh_g.ptr, self.d_dcur_ffn.ptr, N_SHEXP, N_EMBD, 1)?;
        self.launch_gemv_q8_t(self.w.shexp_up_ptr, self.d_dsh_u.ptr, self.d_dcur_ffn.ptr, N_SHEXP, N_EMBD, 1)?;

        // 5. `hc_ffn` backward (accumulating into `d_dres_mid`!)
        {
            let mut pdc = self.d_dcur_ffn.ptr;
            let mut pxn = self.d_hc_ffn_xn.ptr;
            let mut pg = self.d_hc_ffn_gate.ptr;
            let mut pdxn = self.d_dhc_ffn_xn.ptr;
            let mut pdg = self.d_dhc_ffn_gate.ptr;
            let mut ne = N_EMBD as i32;
            let mut hm = HC_MULT as i32;
            let mut a: [*mut c_void; 7] = [
                &mut pdc as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pdxn as *mut _ as *mut c_void,
                &mut pdg as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_mix_bwd, [HC_DIM.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8_t(self.w.hc_ffn_up_ptr, self.d_dhc_ffn_gate.ptr, self.d_dhc_ffn_lo.ptr, HC_DIM, HC_LOW_RANK, 0)?;
        {
            let mut pdlo = self.d_dhc_ffn_lo.ptr;
            let mut plp = self.d_hc_ffn_lo_pre.ptr;
            let mut pdlp = self.d_dhc_ffn_lo_pre.ptr;
            let mut n = HC_LOW_RANK as i32;
            let mut ih = inv_hc;
            let mut a: [*mut c_void; 5] = [
                &mut pdlo as *mut _ as *mut c_void,
                &mut plp as *mut _ as *mut c_void,
                &mut pdlp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut ih as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_silu_bwd, [HC_LOW_RANK.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_q8_t(self.w.hc_ffn_down_ptr, self.d_dhc_ffn_lo_pre.ptr, self.d_dhc_ffn_xn.ptr, HC_LOW_RANK, HC_DIM, 1)?;
        {
            let mut pw = self.w.hc_ffn_inject_ptr;
            let mut pdy = self.d_dinject_ffn.ptr;
            let mut pdx = self.d_dhc_ffn_xn.ptr;
            let mut nr = HC_MULT as i32;
            let mut nc = HC_DIM as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut pdy as *mut _ as *mut c_void,
                &mut pdx as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.gemv_f32_t_add, [HC_DIM.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        for c in 0..HC_MULT {
            let off = (c * N_EMBD * 4) as u64;
            let mut pdy = self.d_dhc_ffn_xn.ptr + off;
            let mut px = self.d_res_mid.ptr + off;
            let mut pw = self.w.hc_ffn_norm_ptr + off;
            let mut pdx = self.d_dres_mid.ptr + off;
            let mut n = N_EMBD as i32;
            let mut eps = self.rms_eps;
            let mut acc: i32 = 1; // accumulate into residual `d_dres_mid`!
            let mut a: [*mut c_void; 7] = [
                &mut pdy as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pdx as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut acc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.rmsnorm_bwd, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        // 6. `res_mid = res_in + hc_combine(layer_out_attn, inject_attn)` -> `LoRA_attn_output` backward!
        {
            let mut pdr = self.d_dres_mid.ptr;
            let mut pbo = self.d_layer_out_attn.ptr;
            let mut pinj = inj_attn_ptr;
            let mut pdbo = self.d_dlayer_out_attn.ptr;
            let mut pdinj: CUdeviceptr = 0; // null -> skip `d_inject_attn`
            let mut ne = N_EMBD as i32;
            let mut hm = HC_MULT as i32;
            let mut a: [*mut c_void; 7] = [
                &mut pdr as *mut _ as *mut c_void,
                &mut pbo as *mut _ as *mut c_void,
                &mut pinj as *mut _ as *mut c_void,
                &mut pdbo as *mut _ as *mut c_void,
                &mut pdinj as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(self.stream, self.k.hc_combine_bwd, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_lora_bwd(
            self.d_dlayer_out_attn.ptr,
            attn_out_ptr,
            self.d_mid_attn.ptr,
            &self.a_attn,
            &self.b_attn,
            Q_DIM,
            N_EMBD,
            None,
        )
    }

    fn eval_seq(&self, seq: &CapturedSeqGpu<'_>, apply_lora: bool, div_mask: Option<&[bool]>) -> Result<(f64, f64), String> {
        let mut all_lp = 0.0f64;
        let mut div_lp = 0.0f64;
        for i in 0..seq.targets.len() {
            let lp = self.forward_token(seq, i, apply_lora)?;
            all_lp += lp;
            if let Some(m) = div_mask {
                if m.get(i).copied().unwrap_or(false) {
                    div_lp += lp;
                }
            }
        }
        Ok((all_lp, div_lp))
    }

    fn eval_losses(&self, pairs: &[CapturedPairGpu<'_>]) -> Result<(f64, f64, f64, f64, f64, f64), String> {
        let p_n = pairs.len() as f64;
        let mut dpo_sum = 0.0;
        let mut nll_div_sum = 0.0;
        let mut margin_sum = 0.0;
        let mut dw_full_sum = 0.0;
        let mut dl_full_sum = 0.0;
        for pair in pairs {
            let (lp_w_full, lp_w_div) = self.eval_seq(&pair.chosen, true, Some(&pair.div_mask_w))?;
            let (lp_l_full, lp_l_div) = self.eval_seq(&pair.rejected, true, Some(&pair.div_mask_l))?;
            let dw_div = lp_w_div - pair.ref_div_logp_w;
            let dl_div = lp_l_div - pair.ref_div_logp_l;
            let margin = (DPO_BETA as f64) * (dw_div - dl_div);
            let neg_m = -margin;
            let dpo_l = if neg_m > 30.0 {
                neg_m
            } else if neg_m < -30.0 {
                neg_m.exp()
            } else {
                (1.0 + neg_m.exp()).ln()
            };
            dpo_sum += dpo_l;
            nll_div_sum += -lp_w_div;
            margin_sum += margin;
            dw_full_sum += lp_w_full - pair.chosen.ref_logp;
            dl_full_sum += lp_l_full - pair.rejected.ref_logp;
        }
        let dpo_loss = dpo_sum / p_n;
        let nll_div = nll_div_sum / p_n;
        let total_loss = dpo_loss + (NLL_LAMBDA as f64) * nll_div;
        Ok((total_loss, dpo_loss, nll_div, margin_sum / p_n, dw_full_sum / p_n, dl_full_sum / p_n))
    }

    fn compute_loss_and_grads(&self, pairs: &[CapturedPairGpu<'_>]) -> Result<(), String> {
        self.a_attn.zero_grad(self.ctx)?;
        self.b_attn.zero_grad(self.ctx)?;
        self.a_shexp.zero_grad(self.ctx)?;
        self.b_shexp.zero_grad(self.ctx)?;
        let p_n = pairs.len() as f64;

        for pair in pairs {
            let (_, lp_w_div) = self.eval_seq(&pair.chosen, true, Some(&pair.div_mask_w))?;
            let (_, lp_l_div) = self.eval_seq(&pair.rejected, true, Some(&pair.div_mask_l))?;
            let dw_div = lp_w_div - pair.ref_div_logp_w;
            let dl_div = lp_l_div - pair.ref_div_logp_l;
            let margin = (DPO_BETA as f64) * (dw_div - dl_div);
            let sig_neg_m = 1.0 / (1.0 + margin.exp());

            let cw_div = (-((DPO_BETA as f64) * sig_neg_m + (NLL_LAMBDA as f64)) / p_n) as f32;
            let cl_div = ((DPO_BETA as f64) * sig_neg_m / p_n) as f32;

            for i in 0..pair.chosen.targets.len() {
                if !pair.div_mask_w.get(i).copied().unwrap_or(false) {
                    continue;
                }
                let _ = self.forward_token(&pair.chosen, i, true)?;
                self.backward_token_after_fwd(&pair.chosen, i, cw_div)?;
            }
            for i in 0..pair.rejected.targets.len() {
                if !pair.div_mask_l.get(i).copied().unwrap_or(false) {
                    continue;
                }
                let _ = self.forward_token(&pair.rejected, i, true)?;
                self.backward_token_after_fwd(&pair.rejected, i, cl_div)?;
            }
        }
        self.ctx.stream_sync(self.stream)
    }

    fn launch_adamw(&self, p: &LoraParam<'ctx>, step: usize) -> Result<(), String> {
        let mut pw = p.w.ptr;
        let mut pg = p.g.ptr;
        let mut pm = p.m.ptr;
        let mut pv = p.v.ptr;
        let mut n = p.len as i32;
        let mut lr = ADAM_LR;
        let mut b1 = ADAM_BETA1;
        let mut b2 = ADAM_BETA2;
        let mut eps = ADAM_EPS;
        let mut wd = ADAM_WD;
        let mut bc1 = 1.0f32 - ADAM_BETA1.powi(step as i32);
        let mut bc2 = 1.0f32 - ADAM_BETA2.powi(step as i32);
        let mut args: [*mut c_void; 12] = [
            &mut pw as *mut _ as *mut c_void,
            &mut pg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut lr as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut wd as *mut _ as *mut c_void,
            &mut bc1 as *mut _ as *mut c_void,
            &mut bc2 as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream, self.k.adamw_step, [p.len.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut args)
    }

    /// Mandatory `6/6` Central Finite-Difference Gradient Check across `blk.47.attn_output` and `blk.47.ffn_down_shexp`!
    fn verify_6_finite_diffs(&self, pairs: &[CapturedPairGpu<'_>]) -> Result<(usize, f64, Vec<String>), String> {
        let pb_attn = init_kaiming(self.b_attn.len, LORA_RANK * 64, 0x125B_F001);
        let pb_sh = init_kaiming(self.b_shexp.len, LORA_RANK * 64, 0x125B_F002);
        self.ctx.copy_htod_sync(self.b_attn.w.ptr, &pb_attn)?;
        self.ctx.copy_htod_sync(self.b_shexp.w.ptr, &pb_sh)?;

        self.compute_loss_and_grads(pairs)?;

        let g_aa = self.a_attn.download_grad(self.ctx)?;
        let g_ba = self.b_attn.download_grad(self.ctx)?;
        let g_as = self.a_shexp.download_grad(self.ctx)?;
        let g_bs = self.b_shexp.download_grad(self.ctx)?;

        let top_k_idxs = |g: &[f32], k: usize| -> Vec<usize> {
            let mut ord: Vec<usize> = (0..g.len()).collect();
            ord.sort_by(|&i, &j| g[j].abs().total_cmp(&g[i].abs()));
            ord.truncate(k);
            ord
        };

        let check_list: Vec<(&str, &LoraParam<'_>, &[f32], usize)> = vec![
            ("A_attn", &self.a_attn, &g_aa, top_k_idxs(&g_aa, 2)[0]),
            ("A_attn", &self.a_attn, &g_aa, top_k_idxs(&g_aa, 2)[1]),
            ("B_attn", &self.b_attn, &g_ba, top_k_idxs(&g_ba, 1)[0]),
            ("A_shexp", &self.a_shexp, &g_as, top_k_idxs(&g_as, 2)[0]),
            ("A_shexp", &self.a_shexp, &g_as, top_k_idxs(&g_as, 2)[1]),
            ("B_shexp", &self.b_shexp, &g_bs, top_k_idxs(&g_bs, 1)[0]),
        ];

        let eps = 5.0e-3f32;
        let mut max_rel_err = 0.0f64;
        let mut details = Vec::with_capacity(check_list.len());

        for (name, param, grad, idx) in &check_list {
            let mut host_w = param.download(self.ctx)?;
            let orig = host_w[*idx];
            let analytic = grad[*idx] as f64;

            host_w[*idx] = orig + eps;
            self.ctx.copy_htod_sync(param.w.ptr + (*idx * 4) as u64, &[host_w[*idx]])?;
            let (l_plus, _, _, _, _, _) = self.eval_losses(pairs)?;

            host_w[*idx] = orig - eps;
            self.ctx.copy_htod_sync(param.w.ptr + (*idx * 4) as u64, &[host_w[*idx]])?;
            let (l_minus, _, _, _, _, _) = self.eval_losses(pairs)?;

            host_w[*idx] = orig;
            self.ctx.copy_htod_sync(param.w.ptr + (*idx * 4) as u64, &[orig])?;

            let numeric = (l_plus - l_minus) / (2.0 * (eps as f64));
            let rel_err = (analytic - numeric).abs() / analytic.abs().max(numeric.abs()).max(1e-6);
            if !analytic.is_finite() || !numeric.is_finite() || !rel_err.is_finite() {
                return Err(format!(
                    "Non-finite FD on blk.47.{name}[{idx}]: analytic={analytic} numeric={numeric} l+={l_plus} l-={l_minus}"
                ));
            }
            max_rel_err = max_rel_err.max(rel_err);
            details.push(format!(
                "blk.47.{name}[{idx}]: analytic={analytic:+.6e} fd={numeric:+.6e} rel_err={rel_err:.2e}"
            ));
        }

        // Restore exact `B = 0` and clear AdamW state before step-0 identity check + training!
        let zeros_b = vec![0.0f32; N_EMBD * LORA_RANK];
        self.ctx.copy_htod_sync(self.b_attn.w.ptr, &zeros_b)?;
        self.ctx.copy_htod_sync(self.b_shexp.w.ptr, &zeros_b)?;
        self.a_attn.reset_opt(self.ctx)?;
        self.b_attn.reset_opt(self.ctx)?;
        self.a_shexp.reset_opt(self.ctx)?;
        self.b_shexp.reset_opt(self.ctx)?;

        Ok((check_list.len(), max_rel_err, details))
    }

    fn export_live_lora(&self) -> Result<Blk47LoraWeights<'ctx>, String> {
        Ok(Blk47LoraWeights {
            attn_a: self.ctx.upload_f32(&self.a_attn.download(self.ctx)?)?,
            attn_b: self.ctx.upload_f32(&self.b_attn.download(self.ctx)?)?,
            shexp_a: self.ctx.upload_f32(&self.a_shexp.download(self.ctx)?)?,
            shexp_b: self.ctx.upload_f32(&self.b_shexp.download(self.ctx)?)?,
            rank: LORA_RANK,
            scale: LORA_SCALE,
        })
    }

    fn serialize_adapter(&self) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"CRUC125B");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&47u32.to_le_bytes());
        bytes.extend_from_slice(&(LORA_RANK as u32).to_le_bytes());
        bytes.extend_from_slice(&LORA_ALPHA.to_le_bytes());
        for p in [&self.a_attn, &self.b_attn, &self.a_shexp, &self.b_shexp] {
            let v = p.download(self.ctx)?;
            bytes.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for f in v {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        Ok(bytes)
    }
}

fn upload_captured_seq<'ctx>(
    ctx: &'ctx CudaContext,
    steps: &[Blk47CapturedStep],
    targets: Vec<u32>,
) -> Result<CapturedSeqGpu<'ctx>, String> {
    let t = steps.len();
    let mut res_in = Vec::with_capacity(t * HC_DIM);
    let mut inj_attn = Vec::with_capacity(t * HC_MULT);
    let mut attn_out = Vec::with_capacity(t * Q_DIM);
    let mut moe_routed = Vec::with_capacity(t * N_EMBD);
    for s in steps {
        res_in.extend_from_slice(&s.res_in);
        inj_attn.extend_from_slice(&s.inject_attn);
        attn_out.extend_from_slice(&s.attn_out);
        moe_routed.extend_from_slice(&s.moe_routed);
    }
    Ok(CapturedSeqGpu {
        d_res_in: ctx.upload_f32(&res_in)?,
        d_inject_attn: ctx.upload_f32(&inj_attn)?,
        d_attn_out: ctx.upload_f32(&attn_out)?,
        d_moe_routed: ctx.upload_f32(&moe_routed)?,
        targets,
        ref_logp: 0.0,
    })
}

fn run_live_125b_oracle_gate<'ctx>(
    eng: &mut HybridQwen4V17Engine<'ctx>,
    pool: &mut GpuSlabPool<'ctx>,
    trainer: &Blk47LoraTrainer<'ctx>,
    pairs: &[CapturedPairGpu<'_>],
    tok: &QwenBpeTokenizer,
    g_index: &VocabGrammarIndex,
    schema: &CompiledSchema,
    bridges: &mut BridgeRegistry,
    prompt: &str,
) -> Result<GateResult, String> {
    let (_tot, _dpo, _nll, margin, _dw, _dl) = trainer.eval_losses(pairs)?;
    let live_lora = trainer.export_live_lora()?;

    let p_ids = tok.encode(prompt, false);
    let mut branch = eng.new_branch(pool)?;
    let mut last_logits = Vec::new();
    for (idx, &tid) in p_ids.iter().enumerate() {
        let is_last = idx + 1 == p_ids.len();
        let st = eng.forward_trunk_k1_with_blk47_lora(tid, &live_lora, is_last, is_last, pool, &mut branch)?;
        if is_last {
            last_logits = st.logits.unwrap();
        }
    }

    if !last_logits.iter().all(|v| v.is_finite()) || !margin.is_finite() {
        branch.release(pool);
        return Ok(GateResult {
            promoted: false,
            reason: "non-finite 125B logits or DPO margin (NaN/Inf divergence)".into(),
            generated_json: String::new(),
            r_mm: 0.0,
            force_n: 0.0,
            p0_mpa: 0.0,
            yield_sf: 0.0,
            brinell_sf: 0.0,
            brinells: true,
            margin,
            finite_logits: false,
        });
    }

    let mut pda = JsonPda::new(schema.clone());
    let mut gen_ids = Vec::new();
    let zero_bias = vec![0.0f32; g_index.vocab_size];
    let mut out_masked = vec![0.0f32; g_index.vocab_size];

    for _ in 0..96 {
        let (_be, next_id, _score, _allowed, _mask) =
            g_index.mask_and_select_next(&pda, &last_logits, &zero_bias, &mut out_masked)?;
        if next_id == g_index.eos_token_id {
            break;
        }
        let piece = tok.decode(&[next_id]);
        if pda.try_advance_bytes(piece.as_bytes()).is_err() {
            break;
        }
        gen_ids.push(next_id);
        if pda.is_complete() {
            break;
        }
        let st = eng.forward_trunk_k1_with_blk47_lora(next_id, &live_lora, true, true, pool, &mut branch)?;
        last_logits = st.logits.unwrap();
        if !last_logits.iter().all(|v| v.is_finite()) {
            branch.release(pool);
            return Ok(GateResult {
                promoted: false,
                reason: "non-finite 125B logits mid-generation".into(),
                generated_json: tok.decode(&gen_ids),
                r_mm: 0.0,
                force_n: 0.0,
                p0_mpa: 0.0,
                yield_sf: 0.0,
                brinell_sf: 0.0,
                brinells: true,
                margin,
                finite_logits: false,
            });
        }
    }
    branch.release(pool);

    let generated_json = tok.decode(&gen_ids);
    let parsed: serde_json::Value = match serde_json::from_str(&generated_json) {
        Ok(v) => v,
        Err(e) => {
            return Ok(GateResult {
                promoted: false,
                reason: format!("invalid JSON output: {e}"),
                generated_json,
                r_mm: 0.0,
                force_n: 0.0,
                p0_mpa: 0.0,
                yield_sf: 0.0,
                brinell_sf: 0.0,
                brinells: true,
                margin,
                finite_logits: true,
            });
        }
    };
    if let Err(e) = schema.validate_value(&parsed) {
        return Ok(GateResult {
            promoted: false,
            reason: format!("schema validation failed: {e}"),
            generated_json,
            r_mm: 0.0,
            force_n: 0.0,
            p0_mpa: 0.0,
            yield_sf: 0.0,
            brinell_sf: 0.0,
            brinells: true,
            margin,
            finite_logits: true,
        });
    }

    let r_mm = parsed["r_mm"].as_f64().unwrap_or(0.0);
    let force_n = parsed["force_n"].as_f64().unwrap_or(0.0);
    let yield_mpa = parsed["yield_target_mpa"].as_f64().unwrap_or(276.0);
    if r_mm <= 0.0 || force_n <= 0.0 || !r_mm.is_finite() || !force_n.is_finite() {
        return Ok(GateResult {
            promoted: false,
            reason: format!("unphysical contact parameters (r_mm={r_mm}, force_n={force_n})"),
            generated_json,
            r_mm,
            force_n,
            p0_mpa: 0.0,
            yield_sf: 0.0,
            brinell_sf: 0.0,
            brinells: true,
            margin,
            finite_logits: true,
        });
    }

    let mut ha = BTreeMap::new();
    ha.insert("mode".into(), Json::Str("point".into()));
    ha.insert("r_mm".into(), Json::Number(r_mm));
    ha.insert("force_n".into(), Json::Number(force_n));
    ha.insert("e_indenter_mpa".into(), Json::Number(210000.0));
    ha.insert("nu_indenter".into(), Json::Number(0.30));
    ha.insert("e_target_mpa".into(), Json::Number(70000.0));
    ha.insert("nu_target".into(), Json::Number(0.33));
    ha.insert("yield_target_mpa".into(), Json::Number(yield_mpa));
    ha.insert("persist_to_doc".into(), Json::Bool(false));
    let call = bridges.call_bridge_tool("fieldsmith-mcp", "evaluate_hertz_contact", &Json::Object(ha))?;
    if call.is_error {
        return Ok(GateResult {
            promoted: false,
            reason: format!("fieldsmith-mcp error: {}", call.text),
            generated_json,
            r_mm,
            force_n,
            p0_mpa: 0.0,
            yield_sf: 0.0,
            brinell_sf: 0.0,
            brinells: true,
            margin,
            finite_logits: true,
        });
    }
    let inner = parse_json(&call.text).map_err(|e| format!("parse fieldsmith response: {e}"))?;
    let obj = inner.as_obj().ok_or("fieldsmith response not JSON object")?;
    let num = |k: &str| -> f64 {
        obj.get(k)
            .and_then(|v| match v {
                Json::Number(n) => Some(*n),
                _ => None,
            })
            .unwrap_or(0.0)
    };
    let p0_mpa = num("p0_mpa");
    let yield_sf = num("yield_sf");
    let brinell_sf = num("brinell_sf");
    let brinells = obj.get("brinells").and_then(Json::as_bool).unwrap_or(true);

    let promoted = !brinells && yield_sf >= 1.0 && brinell_sf >= 1.0 && margin > 0.0;
    let reason = if promoted {
        format!("PROMOTED (brinells=false, p0={p0_mpa:.2} MPa, yield_sf={yield_sf:.3}, brinell_sf={brinell_sf:.3}, margin={margin:+.4})")
    } else {
        format!("REJECTED (brinells={brinells}, p0={p0_mpa:.2} MPa, yield_sf={yield_sf:.3}, margin={margin:+.4})")
    };

    Ok(GateResult {
        promoted,
        reason,
        generated_json,
        r_mm,
        force_n,
        p0_mpa,
        yield_sf,
        brinell_sf,
        brinells,
        margin,
        finite_logits: true,
    })
}

/// Run Deliverable 2B on the ALREADY-LOADED `125B` `HybridQwen4V17Engine` (`0000:01:00.0`).
pub fn run_deliverable_2b_125b_blk47<'ctx>(
    eng: &mut HybridQwen4V17Engine<'ctx>,
    module: &CudaModule<'ctx>,
    tok: &QwenBpeTokenizer,
    pool: &mut GpuSlabPool<'ctx>,
) -> Result<Deliverable2BReport, String> {
    let raw_pairs = load_real_contract4_pairs()?;
    let w_refs = eng.blk47_weight_refs()?;
    let trainer = Blk47LoraTrainer::new(eng.ctx, module, w_refs, eng.cfg.vocab_size, eng.cfg.rms_eps)?;

    // 1. Capture exact frozen `blk.0..46` + `blk.47` (`res_in`, `inject_attn`, `attn_out`, `moe_routed`)
    let t_cap = Instant::now();
    let mut pairs_gpu = Vec::with_capacity(raw_pairs.len());
    let mut div_span_summary = Vec::with_capacity(raw_pairs.len());
    let mut total_captured_tokens = 0usize;

    for p in &raw_pairs {
        let p_ids = tok.encode(&p.prompt, false);
        let w_ids = tok.encode(&p.chosen, false);
        let l_ids = tok.encode(&p.rejected, false);
        let (div_mask_w, div_mask_l) = compute_divergent_masks(&w_ids, &l_ids);
        let n_div = div_mask_w.iter().filter(|&&b| b).count();
        div_span_summary.push((p.pair_id.clone(), n_div, w_ids.len()));

        // Prefill shared prompt[:-1] ONCE, then O(1) CoW fork into chosen & rejected!
        let mut parent = eng.new_branch(pool)?;
        for &tid in &p_ids[..p_ids.len() - 1] {
            let _ = eng.forward_trunk_k1_graph(tid, false, false, pool, &mut parent)?;
        }

        let mut capture_resp = |resp: &[u32]| -> Result<CapturedSeqGpu<'ctx>, String> {
            let mut br = parent.fork(pool);
            let mut seq_in = Vec::with_capacity(resp.len());
            seq_in.push(*p_ids.last().unwrap());
            seq_in.extend_from_slice(&resp[..resp.len().saturating_sub(1)]);
            let mut captured = Vec::with_capacity(resp.len());
            for &in_tok in &seq_in {
                let (_st, cap) = eng.forward_trunk_k1_capture_blk47(in_tok, pool, &mut br)?;
                captured.push(cap);
            }
            br.release(pool);
            total_captured_tokens += captured.len();
            let mut gpu_seq = upload_captured_seq(eng.ctx, &captured, resp.to_vec())?;
            gpu_seq.ref_logp = trainer.eval_seq(&gpu_seq, false, None)?.0;
            Ok(gpu_seq)
        };

        let chosen = capture_resp(&w_ids)?;
        let rejected = capture_resp(&l_ids)?;
        let ref_div_logp_w = trainer.eval_seq(&chosen, false, Some(&div_mask_w))?.1;
        let ref_div_logp_l = trainer.eval_seq(&rejected, false, Some(&div_mask_l))?.1;
        parent.release(pool);
        pairs_gpu.push(CapturedPairGpu {
            pair_id: p.pair_id.clone(),
            chosen,
            rejected,
            div_mask_w,
            div_mask_l,
            ref_div_logp_w,
            ref_div_logp_l,
        });
    }
    let capture_s = t_cap.elapsed().as_secs_f64();

    // 2. Mandatory `6/6` Central Finite-Difference Gradient Check (`max_rel_err < 1e-2`)
    let (fd_checks, fd_max_rel_err, fd_detail) = trainer.verify_6_finite_diffs(&pairs_gpu)?;
    if fd_max_rel_err >= 1.0e-2 || !fd_max_rel_err.is_finite() {
        return Err(format!(
            "125B blk.47 LoRA finite-difference check FAILED: max_rel_err={fd_max_rel_err:.3e} >= 1e-2 ({fd_detail:?})"
        ));
    }

    // 3. Step-0 `B = 0` Exact Base Identity across ALL `248,320` logits (`max_abs_diff == 0.0e0`)
    let lora0 = trainer.export_live_lora()?;
    let mut br_base = eng.new_branch(pool)?;
    let mut br_lora = br_base.fork(pool);
    let base_step = eng.forward_stage_k1_slow(1, None, None, true, true, pool, &mut br_base)?;
    let lora0_step = eng.forward_trunk_k1_with_blk47_lora(1, &lora0, true, true, pool, &mut br_lora)?;
    let mut step0_max_diff = 0.0f32;
    for (&a, &b) in base_step.logits.as_ref().unwrap().iter().zip(lora0_step.logits.as_ref().unwrap().iter()) {
        step0_max_diff = step0_max_diff.max((a - b).abs());
    }
    br_base.release(pool);
    br_lora.release(pool);
    if step0_max_diff != 0.0 {
        return Err(format!("Step-0 125B blk.47 LoRA (B=0) identity FAILED: {step0_max_diff:e} != 0.0"));
    }

    // 4. Real 8-Step Pure-SASS `sm_120` AdamW (`DPO + Divergent-Span NLL`)
    let mut steps = Vec::with_capacity(DPO_STEPS + 1);
    let (t0_l, d0_l, n0_l, m0, dw0, dl0) = trainer.eval_losses(&pairs_gpu)?;
    steps.push(MultiStepLog {
        step: 0,
        total_loss: t0_l,
        dpo_loss: d0_l,
        nll_chosen: n0_l,
        margin: m0,
        mean_delta_chosen: dw0,
        mean_delta_rejected: dl0,
        step_ms: 0.0,
    });

    for step in 1..=DPO_STEPS {
        let t_s = Instant::now();
        trainer.compute_loss_and_grads(&pairs_gpu)?;
        trainer.launch_adamw(&trainer.a_attn, step)?;
        trainer.launch_adamw(&trainer.b_attn, step)?;
        trainer.launch_adamw(&trainer.a_shexp, step)?;
        trainer.launch_adamw(&trainer.b_shexp, step)?;
        eng.ctx.stream_sync(trainer.stream)?;
        let (tot_l, dpo_l, nll_l, margin, dw, dl) = trainer.eval_losses(&pairs_gpu)?;
        steps.push(MultiStepLog {
            step,
            total_loss: tot_l,
            dpo_loss: dpo_l,
            nll_chosen: nll_l,
            margin,
            mean_delta_chosen: dw,
            mean_delta_rejected: dl,
            step_ms: t_s.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let first = steps.first().unwrap();
    let last = steps.last().unwrap();
    if !(last.dpo_loss < first.dpo_loss)
        || !(last.margin > first.margin)
        || !(last.mean_delta_chosen > 0.0)
        || !(last.mean_delta_rejected < 0.0)
    {
        return Err(format!(
            "125B blk.47 DPO+NLL training criteria FAILED: dpo {:.4}->{:.4}, margin {:+.4}->{:+.4}, d_chosen={:+.4}, d_rejected={:+.4}",
            first.dpo_loss, last.dpo_loss, first.margin, last.margin, last.mean_delta_chosen, last.mean_delta_rejected
        ));
    }

    // 5. Live `125B` `248,320`-Vocab PDA JSON-Schema + `fieldsmith-mcp` (`:18789`) Positive Promotion Gate!
    let g_index = VocabGrammarIndex::from_tokenizer(tok, eng.cfg.vocab_size);
    let hertz_schema_str = r#"{
        "type": "object",
        "properties": {
            "mode": { "type": "string", "enum": ["point"] },
            "r_mm": { "type": "number" },
            "force_n": { "type": "number" },
            "yield_target_mpa": { "type": "number" }
        },
        "required": ["mode", "r_mm", "force_n", "yield_target_mpa"],
        "additionalProperties": false
    }"#;
    let hertz_schema = CompiledSchema::from_json_str(hertz_schema_str)?;
    let mut bridges = BridgeRegistry::new();
    bridges.register(BridgeDescriptor {
        id: "fieldsmith-mcp".into(),
        kind: "mcp_streamable_http".into(),
        endpoint: FIELDSMITH_URL.into(),
        transport: "Streamable HTTP".into(),
        description: "Live Fieldsmith CAD/FEA/Hertzian contact physics oracle".into(),
        consent_tier: ConsentTier::Tier3StandingPolicy,
        reachable: false,
        http_status: None,
        jsonrpc_error_code: None,
        last_error: None,
        discovered_tools: None,
        server_name: None,
    });

    let eval_prompt = "You are a mechanical engineer evaluating Hertzian point contact between a steel sphere and an Al6061-T6 plate (yield_target_mpa=276). Select the safe non-brinelling design (mode=\"point\", r_mm=25, force_n=15, yield_target_mpa=276) and output ONLY compact JSON:\n";
    let positive_gate = run_live_125b_oracle_gate(
        eng,
        pool,
        &trainer,
        &pairs_gpu,
        tok,
        &g_index,
        &hertz_schema,
        &mut bridges,
        eval_prompt,
    )?;
    if !positive_gate.promoted {
        return Err(format!(
            "Positive 125B blk.47 LoRA oracle gate FAILED: {} (json={})",
            positive_gate.reason, positive_gate.generated_json
        ));
    }

    // Persist promoted `125B` `blk.47` adapter to `.cache/v17-125b-blk47-lora.bin`
    let adapter_bytes_vec = trainer.serialize_adapter()?;
    if let Some(parent) = Path::new(ADAPTER_125B_OUT).parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all(.cache): {e}"))?;
    }
    fs::write(ADAPTER_125B_OUT, &adapter_bytes_vec)
        .map_err(|e| format!("write {ADAPTER_125B_OUT}: {e}"))?;
    let adapter_sha256 = digest_to_hex(&sha256_bytes(&adapter_bytes_vec));

    // 6. Negative Rejection Gate (`B *= 500.0`) -> MUST REJECT & preserve SHA-256!
    {
        let mut ba = trainer.b_attn.download(eng.ctx)?;
        let mut bs = trainer.b_shexp.download(eng.ctx)?;
        for v in &mut ba {
            *v *= 500.0;
        }
        for v in &mut bs {
            *v *= 500.0;
        }
        eng.ctx.copy_htod_sync(trainer.b_attn.w.ptr, &ba)?;
        eng.ctx.copy_htod_sync(trainer.b_shexp.w.ptr, &bs)?;
    }
    let negative_gate = run_live_125b_oracle_gate(
        eng,
        pool,
        &trainer,
        &pairs_gpu,
        tok,
        &g_index,
        &hertz_schema,
        &mut bridges,
        eval_prompt,
    )?;
    if negative_gate.promoted {
        return Err(format!(
            "Negative 125B corrupted-adapter gate FAILED: B*=500.0 unexpectedly promoted ({})",
            negative_gate.reason
        ));
    }
    let disk_bytes = fs::read(ADAPTER_125B_OUT).map_err(|e| format!("re-read {ADAPTER_125B_OUT}: {e}"))?;
    let sha256_preserved_after_reject = digest_to_hex(&sha256_bytes(&disk_bytes)) == adapter_sha256;
    if !sha256_preserved_after_reject {
        return Err("125B adapter SHA-256 changed after negative rejection!".into());
    }

    let trainable_params =
        trainer.a_attn.len + trainer.b_attn.len + trainer.a_shexp.len + trainer.b_shexp.len;

    Ok(Deliverable2BReport {
        model_name: eng.cfg.name.clone(),
        vocab_size: eng.cfg.vocab_size,
        n_pairs: pairs_gpu.len(),
        pair_ids: pairs_gpu.iter().map(|p| p.pair_id.clone()).collect(),
        div_span_summary,
        total_captured_tokens,
        capture_s,
        lora_rank: LORA_RANK,
        lora_alpha: LORA_ALPHA,
        nll_lambda: NLL_LAMBDA,
        trainable_params,
        step0_max_diff,
        fd_checks,
        fd_max_rel_err,
        fd_detail,
        steps,
        adapter_path: ADAPTER_125B_OUT.into(),
        adapter_bytes: adapter_bytes_vec.len(),
        adapter_sha256,
        positive_gate,
        negative_gate,
        sha256_preserved_after_reject,
    })
}
