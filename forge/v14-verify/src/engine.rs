//! V14 Accelerated Full `48`-Layer `125B` `Qwen3.8-Flash-Next` Hybrid Engine:
//! - Page-locked pinned host bounce buffers (`cuMemHostAlloc`) + non-blocking CUDA streams
//! - Dynamic Bounded Hot-Expert GDDR7 VRAM Cache (`HotExpertCache`) executing hits in `sm_120` SASS
//! - True Lossless Batched `K=2` `sm_120` Forward Pass (`gemv2_*_sm120`) for `blk.48` `MTP` Speculative Decode
//! - Real `O(1)` GPU VRAM Copy-on-Write Hybrid Slab Pool (`36×SSM + 12×KV + PLE + MTP`)

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use crucible_runtime::gguf::{GgmlType, GgufFile, GgufValue};
use crucible_runtime::quant_k::{dequant_iq4_nl_row, row_byte_stride};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32, Qwen4Config};
use crucible_runtime::qwen_engine::f16_to_f32;

use crate::cuda_driver::{
    CUdeviceptr, CUfunction, CUstream, CudaContext, CudaModule, CudaStream, DevBuf, PinnedBuf,
};
use crate::hot_cache::{CachedExpertPtrs, HotExpertCache};
use crate::moe_pool::MoeThreadPool;

const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;
const IQ4_NL_BLOCK_ELEMS: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const MAX_SEQ_LEN: usize = 512;
pub const MAX_QSA_BLOCKS: usize = MAX_SEQ_LEN / 4;

// ===========================================================================
// Real GPU VRAM Reference-Counted O(1) Copy-on-Write Slab Pool
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuSlabId(pub usize);

struct GpuSlabEntry<'ctx> {
    buf: Option<DevBuf<'ctx>>,
    refcount: usize,
    byte_len: usize,
}

pub struct GpuSlabPool<'ctx> {
    entries: Vec<GpuSlabEntry<'ctx>>,
    free_buckets: std::collections::HashMap<usize, Vec<DevBuf<'ctx>>>,
    pub live_slabs: usize,
    pub live_bytes: usize,
    pub total_reclaimed: usize,
    pub total_reclaimed_bytes: usize,
}

impl<'ctx> GpuSlabPool<'ctx> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            free_buckets: std::collections::HashMap::new(),
            live_slabs: 0,
            live_bytes: 0,
            total_reclaimed: 0,
            total_reclaimed_bytes: 0,
        }
    }

    pub fn alloc_zeroed(&mut self, ctx: &'ctx CudaContext, nbytes: usize) -> Result<GpuSlabId, String> {
        let buf = ctx.alloc_zeroed(nbytes)?;
        let len = buf.len;
        let id = self.entries.len();
        self.entries.push(GpuSlabEntry {
            buf: Some(buf),
            refcount: 1,
            byte_len: len,
        });
        self.live_slabs += 1;
        self.live_bytes += len;
        Ok(GpuSlabId(id))
    }

    #[inline]
    pub fn retain(&mut self, id: GpuSlabId) {
        let e = &mut self.entries[id.0];
        debug_assert!(e.refcount > 0 && e.buf.is_some());
        e.refcount += 1;
    }

    pub fn release(&mut self, id: GpuSlabId) {
        let e = &mut self.entries[id.0];
        if e.refcount == 0 {
            return;
        }
        e.refcount -= 1;
        if e.refcount == 0 {
            if let Some(buf) = e.buf.take() {
                self.live_slabs = self.live_slabs.saturating_sub(1);
                self.live_bytes = self.live_bytes.saturating_sub(e.byte_len);
                self.total_reclaimed += 1;
                self.total_reclaimed_bytes += e.byte_len;
                self.free_buckets.entry(e.byte_len).or_default().push(buf);
            }
        }
    }

    pub fn ensure_mutable(
        &mut self,
        ctx: &'ctx CudaContext,
        stream: CUstream,
        id: &mut GpuSlabId,
    ) -> Result<CUdeviceptr, String> {
        if self.entries[id.0].refcount == 1 {
            return Ok(self.entries[id.0].buf.as_ref().unwrap().ptr);
        }
        let nbytes = self.entries[id.0].byte_len;
        let new_buf = match self.free_buckets.get_mut(&nbytes).and_then(|v| v.pop()) {
            Some(b) => b,
            None => ctx.alloc_uninit(nbytes)?,
        };
        let src_buf = self.entries[id.0].buf.as_ref().unwrap();
        ctx.copy_dtod_async(&new_buf, src_buf, nbytes, stream)?;
        let new_ptr = new_buf.ptr;
        let new_len = new_buf.len;

        let new_id = GpuSlabId(self.entries.len());
        self.entries.push(GpuSlabEntry {
            buf: Some(new_buf),
            refcount: 1,
            byte_len: new_len,
        });
        self.live_slabs += 1;
        self.live_bytes += new_len;

        let old_id = *id;
        *id = new_id;
        self.release(old_id);
        Ok(new_ptr)
    }
}

pub struct HybridCowBranch {
    pub tokens_committed: usize,
    pub mtp_kv_len: usize,
    pub token_history: Vec<u32>,
    pub ssm_state_slabs: Vec<GpuSlabId>,
    pub ssm_conv_slabs: Vec<GpuSlabId>,
    pub ple_conv_slab: GpuSlabId,
    pub kv_k_slabs: Vec<GpuSlabId>,
    pub kv_v_slabs: Vec<GpuSlabId>,
    pub idx_raw_k_slabs: Vec<GpuSlabId>,
    pub idx_pooled_k_slabs: Vec<GpuSlabId>,
    released: bool,
}

impl HybridCowBranch {
    pub fn new<'ctx>(
        ctx: &'ctx CudaContext,
        pool: &mut GpuSlabPool<'ctx>,
        cfg: &Qwen4Config,
        n_ssm: usize,
        n_kv_total: usize,
        hc_mult: usize,
    ) -> Result<Self, String> {
        let ssm_state_b = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let qkv_dim = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size;
        let ssm_conv_b = cfg.ssm_conv_kernel * qkv_dim * 4;
        let ple_conv_b = 9 * hc_mult * cfg.n_embd * 4;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let kv_b = MAX_SEQ_LEN * kv_dim * 4;
        let idx_raw_b = MAX_SEQ_LEN * 128 * 4;
        let idx_pool_b = MAX_QSA_BLOCKS * 128 * 4;

        let mut ssm_state_slabs = Vec::with_capacity(n_ssm);
        let mut ssm_conv_slabs = Vec::with_capacity(n_ssm);
        for _ in 0..n_ssm {
            ssm_state_slabs.push(pool.alloc_zeroed(ctx, ssm_state_b)?);
            ssm_conv_slabs.push(pool.alloc_zeroed(ctx, ssm_conv_b)?);
        }
        let ple_conv_slab = pool.alloc_zeroed(ctx, ple_conv_b)?;
        let mut kv_k_slabs = Vec::with_capacity(n_kv_total);
        let mut kv_v_slabs = Vec::with_capacity(n_kv_total);
        let mut idx_raw_k_slabs = Vec::with_capacity(n_kv_total);
        let mut idx_pooled_k_slabs = Vec::with_capacity(n_kv_total);
        for _ in 0..n_kv_total {
            kv_k_slabs.push(pool.alloc_zeroed(ctx, kv_b)?);
            kv_v_slabs.push(pool.alloc_zeroed(ctx, kv_b)?);
            idx_raw_k_slabs.push(pool.alloc_zeroed(ctx, idx_raw_b)?);
            idx_pooled_k_slabs.push(pool.alloc_zeroed(ctx, idx_pool_b)?);
        }

        Ok(Self {
            tokens_committed: 0,
            mtp_kv_len: 0,
            token_history: Vec::new(),
            ssm_state_slabs,
            ssm_conv_slabs,
            ple_conv_slab,
            kv_k_slabs,
            kv_v_slabs,
            idx_raw_k_slabs,
            idx_pooled_k_slabs,
            released: false,
        })
    }

    pub fn fork(&self, pool: &mut GpuSlabPool<'_>) -> Self {
        for &id in &self.ssm_state_slabs {
            pool.retain(id);
        }
        for &id in &self.ssm_conv_slabs {
            pool.retain(id);
        }
        pool.retain(self.ple_conv_slab);
        for &id in &self.kv_k_slabs {
            pool.retain(id);
        }
        for &id in &self.kv_v_slabs {
            pool.retain(id);
        }
        for &id in &self.idx_raw_k_slabs {
            pool.retain(id);
        }
        for &id in &self.idx_pooled_k_slabs {
            pool.retain(id);
        }
        Self {
            tokens_committed: self.tokens_committed,
            mtp_kv_len: self.mtp_kv_len,
            token_history: self.token_history.clone(),
            ssm_state_slabs: self.ssm_state_slabs.clone(),
            ssm_conv_slabs: self.ssm_conv_slabs.clone(),
            ple_conv_slab: self.ple_conv_slab,
            kv_k_slabs: self.kv_k_slabs.clone(),
            kv_v_slabs: self.kv_v_slabs.clone(),
            idx_raw_k_slabs: self.idx_raw_k_slabs.clone(),
            idx_pooled_k_slabs: self.idx_pooled_k_slabs.clone(),
            released: false,
        }
    }

    pub fn release(&mut self, pool: &mut GpuSlabPool<'_>) {
        if self.released {
            return;
        }
        self.released = true;
        for &id in &self.ssm_state_slabs {
            pool.release(id);
        }
        for &id in &self.ssm_conv_slabs {
            pool.release(id);
        }
        pool.release(self.ple_conv_slab);
        for &id in &self.kv_k_slabs {
            pool.release(id);
        }
        for &id in &self.kv_v_slabs {
            pool.release(id);
        }
        for &id in &self.idx_raw_k_slabs {
            pool.release(id);
        }
        for &id in &self.idx_pooled_k_slabs {
            pool.release(id);
        }
    }
}

// ===========================================================================
// GPU Weights & Scratch (`K=1` and Batched `K=2`)
// ===========================================================================

struct GpuTensor<'ctx> {
    buf: DevBuf<'ctx>,
    ggml_type: GgmlType,
}

#[derive(Clone, Copy)]
struct HostTensorView {
    off: usize,
    len: usize,
    ggml_type: GgmlType,
    row_bytes: usize,
}

struct GpuHcMixer<'ctx> {
    norm: DevBuf<'ctx>,
    down: GpuTensor<'ctx>,
    up: GpuTensor<'ctx>,
    inject: Option<GpuTensor<'ctx>>,
}

struct HybridMoe<'ctx> {
    gate_inp: GpuTensor<'ctx>,
    shexp_gate_inp: DevBuf<'ctx>,
    shexp_gate: GpuTensor<'ctx>,
    shexp_up: GpuTensor<'ctx>,
    shexp_down: GpuTensor<'ctx>,
    gate_exps: HostTensorView,
    up_exps: HostTensorView,
    down_exps: HostTensorView,
}

struct GpuSsmWeights<'ctx> {
    attn_qkv: GpuTensor<'ctx>,
    attn_gate: GpuTensor<'ctx>,
    ssm_conv1d: DevBuf<'ctx>,
    ssm_a: DevBuf<'ctx>,
    ssm_dt_bias: DevBuf<'ctx>,
    ssm_alpha: GpuTensor<'ctx>,
    ssm_beta: GpuTensor<'ctx>,
    ssm_norm: DevBuf<'ctx>,
    ssm_out: GpuTensor<'ctx>,
}

struct GpuFullAttnWeights<'ctx> {
    attn_q: GpuTensor<'ctx>,
    attn_k: GpuTensor<'ctx>,
    attn_v: GpuTensor<'ctx>,
    attn_q_norm: DevBuf<'ctx>,
    attn_k_norm: DevBuf<'ctx>,
    attn_output: GpuTensor<'ctx>,
    indexer_q_proj: GpuTensor<'ctx>,
    indexer_k_proj: GpuTensor<'ctx>,
    indexer_q_norm: DevBuf<'ctx>,
    indexer_k_norm: DevBuf<'ctx>,
    compress_ratio: usize,
}

enum GpuMixer<'ctx> {
    Ssm { ssm_slot: usize, w: GpuSsmWeights<'ctx> },
    FullAttn { kv_slot: usize, w: GpuFullAttnWeights<'ctx> },
}

struct HybridLayer<'ctx> {
    hc_attn: GpuHcMixer<'ctx>,
    mixer: GpuMixer<'ctx>,
    hc_ffn: GpuHcMixer<'ctx>,
    moe: HybridMoe<'ctx>,
}

struct HybridPle<'ctx> {
    layer_idx: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    head_dim: usize,
    conv_kernel: usize,
    eos_token_id: u32,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    table_off: usize,
    table_len: usize,
    ple_key: GpuTensor<'ctx>,
    ple_value: GpuTensor<'ctx>,
    ple_norm_key: DevBuf<'ctx>,
    ple_norm_query: DevBuf<'ctx>,
    ple_norm_conv: DevBuf<'ctx>,
    ple_conv1d: DevBuf<'ctx>,
}

struct HybridMtp<'ctx> {
    enorm: DevBuf<'ctx>,
    hnorm: DevBuf<'ctx>,
    eh_proj: GpuTensor<'ctx>,
    block: HybridLayer<'ctx>,
}

struct Kernels {
    // K=1 GEMVs
    gemv_q8_0: CUfunction,
    gemv_q4_k: CUfunction,
    gemv_q5_0: CUfunction,
    gemv_q5_1: CUfunction,
    gemv_q5_k: CUfunction,
    gemv_q6_k: CUfunction,
    gemv_iq4_nl: CUfunction,
    gemv_bf16: CUfunction,
    gemv_f32: CUfunction,
    // K=2 Batched GEMVs (single GDDR7 weight read for 2 tokens)
    gemv2_q8_0: CUfunction,
    gemv2_q4_k: CUfunction,
    gemv2_q5_0: CUfunction,
    gemv2_q5_1: CUfunction,
    gemv2_q5_k: CUfunction,
    gemv2_q6_k: CUfunction,
    gemv2_bf16: CUfunction,
    gemv2_f32: CUfunction,
    // Architectural operators
    hc_norm: CUfunction,
    hc_silu: CUfunction,
    hc_mix: CUfunction,
    hc_combine: CUfunction,
    gdn_rec: CUfunction,
    qsa_score: CUfunction,
    qsa_mask: CUfunction,
    qsa_gqa: CUfunction,
    moe_router: CUfunction,
    vec_axpy: CUfunction,
    rmsnorm: CUfunction,
    swiglu: CUfunction,
    hc_bcast: CUfunction,
    ssm_conv: CUfunction,
    split_q: CUfunction,
    head_rope: CUfunction,
    kv_append: CUfunction,
    qsa_pool4: CUfunction,
    attn_gate: CUfunction,
    moe_merge: CUfunction,
    ple_gate: CUfunction,
    ple_conv: CUfunction,
    mtp_cat: CUfunction,
    argmax1: CUfunction,
    argmax2: CUfunction,
}

/// Pair of VRAM scratch slots (`[0]` for K=1 / K=2 token 0, `[1]` for K=2 token 1).
struct DualBuf<'ctx> {
    b: [DevBuf<'ctx>; 2],
}

impl<'ctx> DualBuf<'ctx> {
    fn alloc(ctx: &'ctx CudaContext, nbytes: usize) -> Result<Self, String> {
        Ok(Self {
            b: [ctx.alloc_zeroed(nbytes)?, ctx.alloc_zeroed(nbytes)?],
        })
    }
    #[inline]
    fn ptr(&self, s: usize) -> CUdeviceptr {
        self.b[s].ptr
    }
}

struct Scratch<'ctx> {
    embd: DualBuf<'ctx>,
    res_hc: DualBuf<'ctx>,
    hc_xn: DualBuf<'ctx>,
    hc_lo: DualBuf<'ctx>,
    hc_gate: DualBuf<'ctx>,
    cur: DualBuf<'ctx>,
    inject: DualBuf<'ctx>,
    qkv: DualBuf<'ctx>,
    conv_out: DevBuf<'ctx>,
    z_gate: DualBuf<'ctx>,
    alpha: DualBuf<'ctx>,
    beta: DualBuf<'ctx>,
    y_inner: DualBuf<'ctx>,
    q_and_gate: DualBuf<'ctx>,
    q: DevBuf<'ctx>,
    attn_gate: DevBuf<'ctx>,
    k: DualBuf<'ctx>,
    v: DualBuf<'ctx>,
    attn_out: DualBuf<'ctx>,
    idx_k: DualBuf<'ctx>,
    idx_q: DevBuf<'ctx>,
    idx_scores: DevBuf<'ctx>,
    allow_mask: DevBuf<'ctx>,
    layer_out: DualBuf<'ctx>,
    router_logits: DualBuf<'ctx>,
    top_ids: DualBuf<'ctx>,
    top_wts: DualBuf<'ctx>,
    shexp_g: DualBuf<'ctx>,
    shexp_u: DualBuf<'ctx>,
    shexp_d: DualBuf<'ctx>,
    exp_g: DualBuf<'ctx>,
    exp_u: DualBuf<'ctx>,
    exp_d: DualBuf<'ctx>,
    moe_gpu_acc: DualBuf<'ctx>,
    moe_cpu: DualBuf<'ctx>,
    ple_emb: DevBuf<'ctx>,
    ple_key_raw: DevBuf<'ctx>,
    ple_val_raw: DevBuf<'ctx>,
    ple_key: DevBuf<'ctx>,
    ple_query: DevBuf<'ctx>,
    ple_gated: DevBuf<'ctx>,
    ple_normed: DevBuf<'ctx>,
    logits: DualBuf<'ctx>,
    arg_vals: DevBuf<'ctx>,
    arg_idxs: DevBuf<'ctx>,
    arg_out_v: DualBuf<'ctx>,
    arg_out_i: DualBuf<'ctx>,
    mtp_enorm: DevBuf<'ctx>,
    mtp_hnorm: DevBuf<'ctx>,
    mtp_eh_cat: DevBuf<'ctx>,
    mtp_res_hc: DevBuf<'ctx>,
}

struct PinnedBounce<'ctx> {
    embd: [PinnedBuf<'ctx, f32>; 2],
    ple_emb: [PinnedBuf<'ctx, f32>; 2],
    cur_ffn: [PinnedBuf<'ctx, f32>; 2],
    moe_out: [PinnedBuf<'ctx, f32>; 2],
    top_ids: [PinnedBuf<'ctx, i32>; 2],
    top_wts: [PinnedBuf<'ctx, f32>; 2],
    arg_i: [PinnedBuf<'ctx, i32>; 2],
    logits: PinnedBuf<'ctx, f32>,
}

#[derive(Debug, Clone)]
pub struct StepTelemetry {
    pub next_token: u32,
    pub gpu_dense_ms: f64,
    pub gpu_cached_moe_ms: f64,
    pub cpu_miss_moe_ms: f64,
    pub pcie_sync_ms: f64,
    pub total_ms: f64,
    pub peak_rss_mib: f64,
    pub logits: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct K2StepTelemetry {
    pub target_1: u32,
    pub bonus_2: u32,
    pub peak_rss_mib: f64,
}

#[derive(Debug, Clone)]
pub struct MtpDraftResult {
    pub draft_token: u32,
    pub mtp_ms: f64,
}

pub struct HybridQwen4V14Engine<'ctx> {
    pub ctx: &'ctx CudaContext,
    pub stream: CudaStream<'ctx>,
    pub gguf: Arc<GgufFile>,
    pub cfg: Qwen4Config,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub n_ssm_layers: usize,
    pub n_kv_layers: usize,
    pub hot_cache: HotExpertCache<'ctx>,
    pub use_hot_cache: bool,
    token_embd_off: usize,
    k: Kernels,
    sc: Scratch<'ctx>,
    pin: PinnedBounce<'ctx>,
    ple: Option<HybridPle<'ctx>>,
    layers: Vec<HybridLayer<'ctx>>,
    output_hc: GpuHcMixer<'ctx>,
    output_weight: GpuTensor<'ctx>,
    mtp: HybridMtp<'ctx>,
    moe_pool: MoeThreadPool,
    touched_moe_ranges: Vec<(usize, usize)>,
}

fn read_u64_meta_arr(gguf: &GgufFile, key: &str) -> Result<Vec<u64>, String> {
    match gguf.metadata.get(key) {
        Some(GgufValue::U64Array(v)) => Ok(v.clone()),
        Some(GgufValue::U32Array(v)) => Ok(v.iter().map(|&x| x as u64).collect()),
        Some(GgufValue::I32Array(v)) => Ok(v.iter().map(|&x| x as u64).collect()),
        Some(GgufValue::ArraySummary {
            elem_type,
            len,
            data_offset,
            data_end,
        }) => {
            let slice = &gguf.raw_bytes()[*data_offset..*data_end];
            let n = *len as usize;
            let mut out = Vec::with_capacity(n);
            match *elem_type {
                4 => {
                    for i in 0..n {
                        out.push(u32::from_le_bytes(slice[i * 4..i * 4 + 4].try_into().unwrap()) as u64);
                    }
                }
                5 => {
                    for i in 0..n {
                        out.push(i32::from_le_bytes(slice[i * 4..i * 4 + 4].try_into().unwrap()) as u64);
                    }
                }
                10 => {
                    for i in 0..n {
                        out.push(u64::from_le_bytes(slice[i * 8..i * 8 + 8].try_into().unwrap()));
                    }
                }
                other => return Err(format!("unexpected elem_type {other} for '{key}'")),
            }
            Ok(out)
        }
        _ => Err(format!("missing array metadata '{key}'")),
    }
}

fn upload_gpu_tensor<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    name: &str,
    acc_bytes: &mut usize,
) -> Result<GpuTensor<'ctx>, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let len = slice.len();
    let buf = ctx.upload_bytes(slice)?;
    *acc_bytes += len;
    gguf.evict_range(off, len);
    Ok(GpuTensor {
        buf,
        ggml_type: info.ggml_type,
    })
}

fn upload_f32_tensor<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    name: &str,
    acc_bytes: &mut usize,
) -> Result<DevBuf<'ctx>, String> {
    let (_, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let len = slice.len();
    let buf = ctx.upload_bytes(slice)?;
    *acc_bytes += len;
    gguf.evict_range(off, len);
    Ok(buf)
}

fn host_view(gguf: &GgufFile, name: &str, n_cols: usize) -> Result<HostTensorView, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let row_bytes = row_byte_stride(info.ggml_type, n_cols)?;
    Ok(HostTensorView {
        off,
        len: slice.len(),
        ggml_type: info.ggml_type,
        row_bytes,
    })
}

fn upload_hc_mixer<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    norm_name: &str,
    down_name: &str,
    up_name: &str,
    inject_name: Option<&str>,
    acc: &mut usize,
) -> Result<GpuHcMixer<'ctx>, String> {
    Ok(GpuHcMixer {
        norm: upload_f32_tensor(ctx, gguf, norm_name, acc)?,
        down: upload_gpu_tensor(ctx, gguf, down_name, acc)?,
        up: upload_gpu_tensor(ctx, gguf, up_name, acc)?,
        inject: match inject_name {
            Some(n) => Some(upload_gpu_tensor(ctx, gguf, n, acc)?),
            None => None,
        },
    })
}

fn upload_moe<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    blk: usize,
    n_embd: usize,
    n_ff: usize,
    acc: &mut usize,
) -> Result<HybridMoe<'ctx>, String> {
    Ok(HybridMoe {
        gate_inp: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_gate_inp.weight"), acc)?,
        shexp_gate_inp: upload_f32_tensor(
            ctx,
            gguf,
            &format!("blk.{blk}.ffn_gate_inp_shexp.weight"),
            acc,
        )?,
        shexp_gate: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_gate_shexp.weight"), acc)?,
        shexp_up: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_up_shexp.weight"), acc)?,
        shexp_down: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_down_shexp.weight"), acc)?,
        gate_exps: host_view(gguf, &format!("blk.{blk}.ffn_gate_exps.weight"), n_embd)?,
        up_exps: host_view(gguf, &format!("blk.{blk}.ffn_up_exps.weight"), n_embd)?,
        down_exps: host_view(gguf, &format!("blk.{blk}.ffn_down_exps.weight"), n_ff)?,
    })
}

impl<'ctx> HybridQwen4V14Engine<'ctx> {
    pub fn load(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        hot_cache_slots: usize,
    ) -> Result<Self, String> {
        let get_u = |k: &str, default: Option<usize>| -> Result<usize, String> {
            match gguf
                .metadata
                .get(&format!("qwen4exp.{k}"))
                .and_then(GgufValue::as_u64)
            {
                Some(v) => Ok(v as usize),
                None => default.ok_or_else(|| format!("missing qwen4exp.{k}")),
            }
        };

        let block_count = get_u("block_count", None)?;
        let nextn_predict_layers = get_u("nextn_predict_layers", Some(1))?;
        let n_trunk = block_count.saturating_sub(nextn_predict_layers);
        let n_embd = get_u("embedding_length", None)?;
        let n_head = get_u("attention.head_count", None)?;
        let n_head_kv = get_u("attention.head_count_kv", None)?;
        let head_dim = get_u("attention.key_length", Some(256))?;
        let rope_dim = get_u("rope.dimension_count", Some(64))?;
        let expert_count = get_u("expert_count", Some(512))?;
        let expert_used_count = get_u("expert_used_count", Some(10))?;
        let n_ff_exp = get_u("expert_feed_forward_length", Some(640))?;
        let n_ff_shexp = get_u("expert_shared_feed_forward_length", Some(640))?;
        let ssm_conv_kernel = get_u("ssm.conv_kernel", Some(4))?;
        let ssm_state_size = get_u("ssm.state_size", Some(128))?;
        let ssm_group_count = get_u("ssm.group_count", Some(16))?;
        let ssm_time_step_rank = get_u("ssm.time_step_rank", Some(48))?;
        let ssm_inner_size = get_u("ssm.inner_size", Some(6144))?;
        let full_attn_interval = get_u("full_attention_interval", Some(4))?;
        let hc_mult = get_u("hyper_connection.count", Some(4))?;
        let hc_low_rank = get_u("hyper_connection.low_rank", Some(320))?;
        let indexer_n_head = get_u("attention.indexer.head_count", Some(4))?;
        let indexer_head_size = get_u("attention.indexer.key_length", Some(128))?;
        let indexer_top_k = get_u("attention.indexer.top_k", Some(2048))?;
        let rope_freq_base = gguf
            .metadata
            .get("qwen4exp.rope.freq_base")
            .and_then(GgufValue::as_f32)
            .unwrap_or(10_000_000.0) as f64;
        let rms_eps = gguf
            .metadata
            .get("qwen4exp.attention.layer_norm_rms_epsilon")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1e-6);
        let name = gguf
            .metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
            .unwrap_or("Qwen3.8-Flash-Next")
            .to_string();
        let compress_ratios = read_u64_meta_arr(&gguf, "qwen4exp.attention.compress_ratios")
            .unwrap_or_else(|_| vec![0; block_count]);

        let (embd_info, embd_slice) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = *embd_info.dims.get(1).ok_or("token_embd missing vocab dim")? as usize;
        let token_embd_off = (embd_slice.as_ptr() as usize) - (gguf.raw_bytes().as_ptr() as usize);

        let stream = ctx.create_stream()?;
        let k = Kernels {
            gemv_q8_0: module.get_fn("gemv_q8_0_sm120")?,
            gemv_q4_k: module.get_fn("gemv_q4_k_sm120")?,
            gemv_q5_0: module.get_fn("gemv_q5_0_sm120")?,
            gemv_q5_1: module.get_fn("gemv_q5_1_sm120")?,
            gemv_q5_k: module.get_fn("gemv_q5_k_sm120")?,
            gemv_q6_k: module.get_fn("gemv_q6_k_sm120")?,
            gemv_iq4_nl: module.get_fn("gemv_iq4_nl_sm120")?,
            gemv_bf16: module.get_fn("gemv_bf16_sm120")?,
            gemv_f32: module.get_fn("gemv_f32_sm120")?,
            gemv2_q8_0: module.get_fn("gemv2_q8_0_sm120")?,
            gemv2_q4_k: module.get_fn("gemv2_q4_k_sm120")?,
            gemv2_q5_0: module.get_fn("gemv2_q5_0_sm120")?,
            gemv2_q5_1: module.get_fn("gemv2_q5_1_sm120")?,
            gemv2_q5_k: module.get_fn("gemv2_q5_k_sm120")?,
            gemv2_q6_k: module.get_fn("gemv2_q6_k_sm120")?,
            gemv2_bf16: module.get_fn("gemv2_bf16_sm120")?,
            gemv2_f32: module.get_fn("gemv2_f32_sm120")?,
            hc_norm: module.get_fn("hc_4stream_norm_sm120")?,
            hc_silu: module.get_fn("hc_4stream_silu_scale_sm120")?,
            hc_mix: module.get_fn("hc_4stream_mix_sm120")?,
            hc_combine: module.get_fn("hc_4stream_combine_sm120")?,
            gdn_rec: module.get_fn("gdn_recurrence_sm120")?,
            qsa_score: module.get_fn("qsa_score_blocks_sm120")?,
            qsa_mask: module.get_fn("qsa_build_eviction_mask_sm120")?,
            qsa_gqa: module.get_fn("qsa_sparse_gqa_sm120")?,
            moe_router: module.get_fn("moe_router_top10_sm120")?,
            vec_axpy: module.get_fn("vec_axpy_sm120")?,
            rmsnorm: module.get_fn("rmsnorm_sm120")?,
            swiglu: module.get_fn("swiglu_mul_sm120")?,
            hc_bcast: module.get_fn("hc_broadcast_embd_sm120")?,
            ssm_conv: module.get_fn("ssm_conv1d_silu_sm120")?,
            split_q: module.get_fn("qwen4_split_q_gate_norm_rope_sm120")?,
            head_rope: module.get_fn("head_rmsnorm_partial_rope_sm120")?,
            kv_append: module.get_fn("kv_append_sm120")?,
            qsa_pool4: module.get_fn("qsa_pool4_norm_rope_sm120")?,
            attn_gate: module.get_fn("attn_sigmoid_gate_sm120")?,
            moe_merge: module.get_fn("moe_merge_shexp_sm120")?,
            ple_gate: module.get_fn("ple_gate_sm120")?,
            ple_conv: module.get_fn("ple_dilated_conv_add_sm120")?,
            mtp_cat: module.get_fn("mtp_concat_eh_sm120")?,
            argmax1: module.get_fn("argmax_f32_stage1_sm120")?,
            argmax2: module.get_fn("argmax_f32_stage2_sm120")?,
        };

        let mut uploaded = 0usize;
        let output_hc = upload_hc_mixer(
            ctx,
            &gguf,
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            None,
            &mut uploaded,
        )?;
        let output_weight = upload_gpu_tensor(ctx, &gguf, "output.weight", &mut uploaded)?;

        let ple = if let Ok(ple_layers) = read_u64_meta_arr(&gguf, "qwen4exp.ple.layers") {
            if let Some(&il_u64) = ple_layers.first() {
                let il = il_u64 as usize;
                let ngram_size = get_u("ple.ngram_size", Some(3))?;
                let heads_per_ngram = get_u("ple.heads_per_ngram", Some(8))?;
                let head_dim_ple = get_u("embedding_length_per_layer_input", Some(160))?;
                let conv_kernel = get_u("ple.conv_kernel", Some(4))?;
                let eos_token_id = get_u("ple.eos_token_id", Some(248044))? as u32;
                let multipliers = read_u64_meta_arr(&gguf, "qwen4exp.ple.layer_multipliers")?;
                let head_offsets = read_u64_meta_arr(&gguf, "qwen4exp.ple.head_offsets")?;
                let head_vocab_sizes = read_u64_meta_arr(&gguf, "qwen4exp.ple.head_vocab_sizes")?;
                let (_, t_sl) = gguf.tensor_bytes("per_layer_token_embd.weight")?;
                let table_off = (t_sl.as_ptr() as usize) - (gguf.raw_bytes().as_ptr() as usize);
                let table_len = t_sl.len();
                Some(HybridPle {
                    layer_idx: il,
                    ngram_size,
                    heads_per_ngram,
                    head_dim: head_dim_ple,
                    conv_kernel,
                    eos_token_id,
                    multipliers,
                    head_offsets,
                    head_vocab_sizes,
                    table_off,
                    table_len,
                    ple_key: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ple_key.weight"), &mut uploaded)?,
                    ple_value: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ple_value.weight"), &mut uploaded)?,
                    ple_norm_key: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_key.weight"), &mut uploaded)?,
                    ple_norm_query: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_query.weight"), &mut uploaded)?,
                    ple_norm_conv: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_conv.weight"), &mut uploaded)?,
                    ple_conv1d: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_conv1d.weight"), &mut uploaded)?,
                })
            } else {
                None
            }
        } else {
            None
        };

        let mut layers = Vec::with_capacity(n_trunk);
        let mut ssm_slot = 0usize;
        let mut kv_slot = 0usize;
        for il in 0..n_trunk {
            let hc_attn = upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{il}.hc_attn_norm.weight"),
                &format!("blk.{il}.hc_attn_down.weight"),
                &format!("blk.{il}.hc_attn_up.weight"),
                Some(&format!("blk.{il}.hc_attn_inject.weight")),
                &mut uploaded,
            )?;
            let hc_ffn = upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{il}.hc_ffn_norm.weight"),
                &format!("blk.{il}.hc_ffn_down.weight"),
                &format!("blk.{il}.hc_ffn_up.weight"),
                Some(&format!("blk.{il}.hc_ffn_inject.weight")),
                &mut uploaded,
            )?;
            let is_recr = (il + 1) % full_attn_interval != 0;
            let mixer = if is_recr {
                let w = GpuSsmWeights {
                    attn_qkv: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_qkv.weight"), &mut uploaded)?,
                    attn_gate: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_gate.weight"), &mut uploaded)?,
                    ssm_conv1d: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_conv1d.weight"), &mut uploaded)?,
                    ssm_a: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_a"), &mut uploaded)?,
                    ssm_dt_bias: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_dt.bias"), &mut uploaded)?,
                    ssm_alpha: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_alpha.weight"), &mut uploaded)?,
                    ssm_beta: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_beta.weight"), &mut uploaded)?,
                    ssm_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_norm.weight"), &mut uploaded)?,
                    ssm_out: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_out.weight"), &mut uploaded)?,
                };
                let slot = ssm_slot;
                ssm_slot += 1;
                GpuMixer::Ssm { ssm_slot: slot, w }
            } else {
                let w = GpuFullAttnWeights {
                    attn_q: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_q.weight"), &mut uploaded)?,
                    attn_k: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_k.weight"), &mut uploaded)?,
                    attn_v: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_v.weight"), &mut uploaded)?,
                    attn_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.attn_q_norm.weight"), &mut uploaded)?,
                    attn_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.attn_k_norm.weight"), &mut uploaded)?,
                    attn_output: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_output.weight"), &mut uploaded)?,
                    indexer_q_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.indexer.q_proj.weight"), &mut uploaded)?,
                    indexer_k_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.indexer.k_proj.weight"), &mut uploaded)?,
                    indexer_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.indexer.q_norm.weight"), &mut uploaded)?,
                    indexer_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.indexer.k_norm.weight"), &mut uploaded)?,
                    compress_ratio: compress_ratios.get(il).copied().unwrap_or(4) as usize,
                };
                let slot = kv_slot;
                kv_slot += 1;
                GpuMixer::FullAttn { kv_slot: slot, w }
            };
            let moe = upload_moe(ctx, &gguf, il, n_embd, n_ff_exp, &mut uploaded)?;
            layers.push(HybridLayer {
                hc_attn,
                mixer,
                hc_ffn,
                moe,
            });
        }

        let mtp_idx = n_trunk;
        let mtp_block = HybridLayer {
            hc_attn: upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{mtp_idx}.hc_attn_norm.weight"),
                &format!("blk.{mtp_idx}.hc_attn_down.weight"),
                &format!("blk.{mtp_idx}.hc_attn_up.weight"),
                Some(&format!("blk.{mtp_idx}.hc_attn_inject.weight")),
                &mut uploaded,
            )?,
            mixer: GpuMixer::FullAttn {
                kv_slot,
                w: GpuFullAttnWeights {
                    attn_q: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_q.weight"), &mut uploaded)?,
                    attn_k: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_k.weight"), &mut uploaded)?,
                    attn_v: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_v.weight"), &mut uploaded)?,
                    attn_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_q_norm.weight"), &mut uploaded)?,
                    attn_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_k_norm.weight"), &mut uploaded)?,
                    attn_output: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_output.weight"), &mut uploaded)?,
                    indexer_q_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.q_proj.weight"), &mut uploaded)?,
                    indexer_k_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.k_proj.weight"), &mut uploaded)?,
                    indexer_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.q_norm.weight"), &mut uploaded)?,
                    indexer_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.k_norm.weight"), &mut uploaded)?,
                    compress_ratio: compress_ratios.get(mtp_idx).copied().unwrap_or(0) as usize,
                },
            },
            hc_ffn: upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{mtp_idx}.hc_ffn_norm.weight"),
                &format!("blk.{mtp_idx}.hc_ffn_down.weight"),
                &format!("blk.{mtp_idx}.hc_ffn_up.weight"),
                Some(&format!("blk.{mtp_idx}.hc_ffn_inject.weight")),
                &mut uploaded,
            )?,
            moe: upload_moe(ctx, &gguf, mtp_idx, n_embd, n_ff_exp, &mut uploaded)?,
        };
        let mtp = HybridMtp {
            enorm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.enorm.weight"), &mut uploaded)?,
            hnorm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.hnorm.weight"), &mut uploaded)?,
            eh_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.eh_proj.weight"), &mut uploaded)?,
            block: mtp_block,
        };

        // Pre-allocate dynamic Hot-Expert GDDR7 Cache out of free VRAM headroom!
        let hot_cache = HotExpertCache::new(ctx, hot_cache_slots)?;

        let hc_dim = hc_mult * n_embd;
        let qkv_dim = 2 * ssm_group_count * ssm_state_size + ssm_inner_size;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;

        let sc = Scratch {
            embd: DualBuf::alloc(ctx, n_embd * 4)?,
            res_hc: DualBuf::alloc(ctx, hc_dim * 4)?,
            hc_xn: DualBuf::alloc(ctx, hc_dim * 4)?,
            hc_lo: DualBuf::alloc(ctx, hc_low_rank * 4)?,
            hc_gate: DualBuf::alloc(ctx, hc_dim * 4)?,
            cur: DualBuf::alloc(ctx, n_embd * 4)?,
            inject: DualBuf::alloc(ctx, hc_mult * 4)?,
            qkv: DualBuf::alloc(ctx, qkv_dim * 4)?,
            conv_out: ctx.alloc_zeroed(qkv_dim * 4)?,
            z_gate: DualBuf::alloc(ctx, ssm_inner_size * 4)?,
            alpha: DualBuf::alloc(ctx, ssm_time_step_rank * 4)?,
            beta: DualBuf::alloc(ctx, ssm_time_step_rank * 4)?,
            y_inner: DualBuf::alloc(ctx, ssm_inner_size * 4)?,
            q_and_gate: DualBuf::alloc(ctx, q_dim * 2 * 4)?,
            q: ctx.alloc_zeroed(q_dim * 4)?,
            attn_gate: ctx.alloc_zeroed(q_dim * 4)?,
            k: DualBuf::alloc(ctx, kv_dim * 4)?,
            v: DualBuf::alloc(ctx, kv_dim * 4)?,
            attn_out: DualBuf::alloc(ctx, q_dim * 4)?,
            idx_k: DualBuf::alloc(ctx, indexer_head_size * 4)?,
            idx_q: ctx.alloc_zeroed(indexer_n_head * indexer_head_size * 4)?,
            idx_scores: ctx.alloc_zeroed(MAX_QSA_BLOCKS * 4)?,
            allow_mask: ctx.alloc_zeroed(MAX_SEQ_LEN)?,
            layer_out: DualBuf::alloc(ctx, n_embd * 4)?,
            router_logits: DualBuf::alloc(ctx, expert_count * 4)?,
            top_ids: DualBuf::alloc(ctx, expert_used_count * 4)?,
            top_wts: DualBuf::alloc(ctx, expert_used_count * 4)?,
            shexp_g: DualBuf::alloc(ctx, n_ff_shexp * 4)?,
            shexp_u: DualBuf::alloc(ctx, n_ff_shexp * 4)?,
            shexp_d: DualBuf::alloc(ctx, n_embd * 4)?,
            exp_g: DualBuf::alloc(ctx, n_ff_exp * 4)?,
            exp_u: DualBuf::alloc(ctx, n_ff_exp * 4)?,
            exp_d: DualBuf::alloc(ctx, n_embd * 4)?,
            moe_gpu_acc: DualBuf::alloc(ctx, n_embd * 4)?,
            moe_cpu: DualBuf::alloc(ctx, n_embd * 4)?,
            ple_emb: ctx.alloc_zeroed(n_embd * 4)?,
            ple_key_raw: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_val_raw: ctx.alloc_zeroed(n_embd * 4)?,
            ple_key: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_query: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_gated: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_normed: ctx.alloc_zeroed(hc_dim * 4)?,
            logits: DualBuf::alloc(ctx, vocab_size * 4)?,
            arg_vals: ctx.alloc_zeroed(256 * 4)?,
            arg_idxs: ctx.alloc_zeroed(256 * 4)?,
            arg_out_v: DualBuf::alloc(ctx, 4)?,
            arg_out_i: DualBuf::alloc(ctx, 4)?,
            mtp_enorm: ctx.alloc_zeroed(n_embd * 4)?,
            mtp_hnorm: ctx.alloc_zeroed(hc_dim * 4)?,
            mtp_eh_cat: ctx.alloc_zeroed(2 * n_embd * 4)?,
            mtp_res_hc: ctx.alloc_zeroed(hc_dim * 4)?,
        };

        let pin = PinnedBounce {
            embd: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            ple_emb: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            cur_ffn: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            moe_out: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            top_ids: [ctx.alloc_pinned(expert_used_count)?, ctx.alloc_pinned(expert_used_count)?],
            top_wts: [ctx.alloc_pinned(expert_used_count)?, ctx.alloc_pinned(expert_used_count)?],
            arg_i: [ctx.alloc_pinned(1)?, ctx.alloc_pinned(1)?],
            logits: ctx.alloc_pinned(vocab_size)?,
        };

        let cfg = Qwen4Config {
            name,
            block_count,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_eps,
            vocab_size,
            expert_count,
            expert_used_count,
            n_ff_exp,
            n_ff_shexp,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            nextn_predict_layers,
        };

        Ok(Self {
            ctx,
            stream,
            gguf,
            cfg,
            hc_mult,
            hc_low_rank,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            n_ssm_layers: ssm_slot,
            n_kv_layers: kv_slot,
            hot_cache,
            use_hot_cache: true,
            token_embd_off,
            k,
            sc,
            pin,
            ple,
            layers,
            output_hc,
            output_weight,
            mtp,
            moe_pool: MoeThreadPool::new(cpu_threads, expert_used_count, n_ff_exp),
            touched_moe_ranges: Vec::with_capacity(2048),
        })
    }

    pub fn new_branch(&self, pool: &mut GpuSlabPool<'ctx>) -> Result<HybridCowBranch, String> {
        HybridCowBranch::new(
            self.ctx,
            pool,
            &self.cfg,
            self.n_ssm_layers,
            self.n_kv_layers + 1,
            self.hc_mult,
        )
    }

    fn lookup_token_embd_into(&mut self, token_id: u32, slot: usize) -> Result<(), String> {
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(format!("token_id {token_id} >= vocab {}", self.cfg.vocab_size));
        }
        let raw = self.gguf.raw_bytes();
        let row_bytes = (self.cfg.n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let off = self.token_embd_off + (token_id as usize) * row_bytes;
        let row_q8 = &raw[off..off + row_bytes];
        let nb = self.cfg.n_embd / Q8_0_BLOCK_ELEMS;
        let dst = self.pin.embd[slot].as_mut_slice();
        for b in 0..nb {
            let bo = b * Q8_0_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([row_q8[bo], row_q8[bo + 1]]));
            let qs = &row_q8[bo + 2..bo + 34];
            for j in 0..32 {
                dst[b * 32 + j] = d * (qs[j] as i8 as f32);
            }
        }
        Ok(())
    }

    fn launch_gemv_ptr(
        &self,
        ggml_type: GgmlType,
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
        let grid = [n_rows.div_ceil(4) as u32, 1, 1];
        let block = [128, 1, 1];
        let s = self.stream.stream;

        if ggml_type == GgmlType::Q8_0 {
            let mut pb = 0u64;
            let mut args: [*mut c_void; 6] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(s, self.k.gemv_q8_0, grid, block, 0, &mut args);
        }

        let func = match ggml_type {
            GgmlType::Q4K => self.k.gemv_q4_k,
            GgmlType::Q5_0 => self.k.gemv_q5_0,
            GgmlType::Q5_1 => self.k.gemv_q5_1,
            GgmlType::Q5K => self.k.gemv_q5_k,
            GgmlType::Q6K => self.k.gemv_q6_k,
            GgmlType::Iq4Nl => self.k.gemv_iq4_nl,
            GgmlType::Bf16 => self.k.gemv_bf16,
            GgmlType::F32 => self.k.gemv_f32,
            other => return Err(format!("unsupported K=1 GPU GEMV format {other:?}")),
        };
        let mut args: [*mut c_void; 5] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(s, func, grid, block, 0, &mut args)
    }

    #[inline]
    fn launch_gemv(
        &self,
        w: &GpuTensor<'ctx>,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        self.launch_gemv_ptr(w.ggml_type, w.buf.ptr, x_ptr, y_ptr, n_rows, n_cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemv2_ptr(
        &self,
        ggml_type: GgmlType,
        w_ptr: CUdeviceptr,
        x0_ptr: CUdeviceptr,
        x1_ptr: CUdeviceptr,
        y0_ptr: CUdeviceptr,
        y1_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut px0 = x0_ptr;
        let mut px1 = x1_ptr;
        let mut py0 = y0_ptr;
        let mut py1 = y1_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let grid = [n_rows.div_ceil(4) as u32, 1, 1];
        let block = [128, 1, 1];
        let func = match ggml_type {
            GgmlType::Q8_0 => self.k.gemv2_q8_0,
            GgmlType::Q4K => self.k.gemv2_q4_k,
            GgmlType::Q5_0 => self.k.gemv2_q5_0,
            GgmlType::Q5_1 => self.k.gemv2_q5_1,
            GgmlType::Q5K => self.k.gemv2_q5_k,
            GgmlType::Q6K => self.k.gemv2_q6_k,
            GgmlType::Bf16 => self.k.gemv2_bf16,
            GgmlType::F32 => self.k.gemv2_f32,
            other => return Err(format!("unsupported K=2 GPU GEMV format {other:?}")),
        };
        let mut args: [*mut c_void; 7] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px0 as *mut _ as *mut c_void,
            &mut px1 as *mut _ as *mut c_void,
            &mut py0 as *mut _ as *mut c_void,
            &mut py1 as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream.stream, func, grid, block, 0, &mut args)
    }

    #[inline]
    fn launch_gemv2(
        &self,
        w: &GpuTensor<'ctx>,
        x: &DualBuf<'ctx>,
        y: &DualBuf<'ctx>,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        self.launch_gemv2_ptr(
            w.ggml_type,
            w.buf.ptr,
            x.ptr(0),
            x.ptr(1),
            y.ptr(0),
            y.ptr(1),
            n_rows,
            n_cols,
        )
    }

    fn launch_hc_mix_k1(&self, res_hc_ptr: CUdeviceptr, hc: &GpuHcMixer<'ctx>, slot: usize) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let st = self.stream.stream;

        {
            let mut px = res_hc_ptr;
            let mut pw = hc.norm.ptr;
            let mut po = self.sc.hc_xn.ptr(slot);
            let mut ne = n_embd as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [mult as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv(&hc.down, self.sc.hc_xn.ptr(slot), self.sc.hc_lo.ptr(slot), self.hc_low_rank, hc_dim)?;
        {
            let mut plo = self.sc.hc_lo.ptr(slot);
            let mut n = self.hc_low_rank as i32;
            let mut inv_hc = 1.0f32 / (mult as f32);
            let mut a: [*mut c_void; 3] = [
                &mut plo as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_silu, [self.hc_low_rank.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv(&hc.up, self.sc.hc_lo.ptr(slot), self.sc.hc_gate.ptr(slot), hc_dim, self.hc_low_rank)?;
        {
            let mut pxn = self.sc.hc_xn.ptr(slot);
            let mut pg = self.sc.hc_gate.ptr(slot);
            let mut pm = self.sc.cur.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_mix, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        if let Some(ref inj) = hc.inject {
            self.launch_gemv(inj, self.sc.hc_xn.ptr(slot), self.sc.inject.ptr(slot), mult, hc_dim)?;
        }
        Ok(())
    }

    fn launch_hc_mix_k2(&self, hc: &GpuHcMixer<'ctx>) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let st = self.stream.stream;

        for slot in 0..2 {
            let mut px = self.sc.res_hc.ptr(slot);
            let mut pw = hc.norm.ptr;
            let mut po = self.sc.hc_xn.ptr(slot);
            let mut ne = n_embd as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_norm, [mult as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        // Single GDDR7 weight read for hc_down across both tokens!
        self.launch_gemv2(&hc.down, &self.sc.hc_xn, &self.sc.hc_lo, self.hc_low_rank, hc_dim)?;
        for slot in 0..2 {
            let mut plo = self.sc.hc_lo.ptr(slot);
            let mut n = self.hc_low_rank as i32;
            let mut inv_hc = 1.0f32 / (mult as f32);
            let mut a: [*mut c_void; 3] = [
                &mut plo as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_silu, [self.hc_low_rank.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        // Single GDDR7 weight read for hc_up across both tokens!
        self.launch_gemv2(&hc.up, &self.sc.hc_lo, &self.sc.hc_gate, hc_dim, self.hc_low_rank)?;
        for slot in 0..2 {
            let mut pxn = self.sc.hc_xn.ptr(slot);
            let mut pg = self.sc.hc_gate.ptr(slot);
            let mut pm = self.sc.cur.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.hc_mix, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        if let Some(ref inj) = hc.inject {
            self.launch_gemv2(inj, &self.sc.hc_xn, &self.sc.inject, mult, hc_dim)?;
        }
        Ok(())
    }

    fn launch_hc_combine(&self, res_hc_ptr: CUdeviceptr, block_out_ptr: CUdeviceptr, inject_ptr: CUdeviceptr) -> Result<(), String> {
        let mut pr = res_hc_ptr;
        let mut pb = block_out_ptr;
        let mut pi = inject_ptr;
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
            self.k.hc_combine,
            [self.cfg.n_embd.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn run_ple_gpu_slot(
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
        let row_bytes = (ple.head_dim / IQ4_NL_BLOCK_ELEMS) * IQ4_NL_BLOCK_BYTES;
        let raw = self.gguf.raw_bytes();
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
                dequant_iq4_nl_row(
                    &table_bytes[roff..roff + row_bytes],
                    &mut ple_dst[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                );
            }
        }
        self.ctx.copy_htod_async(self.sc.ple_emb.ptr, self.pin.ple_emb[slot].as_slice(), st)?;

        self.launch_gemv(&ple.ple_key, self.sc.ple_emb.ptr, self.sc.ple_key_raw.ptr, hc_dim, n_embd)?;
        self.launch_gemv(&ple.ple_value, self.sc.ple_emb.ptr, self.sc.ple_val_raw.ptr, n_embd, n_embd)?;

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

    fn run_ssm_recurrence_slot(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        slot: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let st = self.stream.stream;

        let mut p_conv_buf = pool.ensure_mutable(self.ctx, st, &mut branch.ssm_conv_slabs[ssm_slot])?;
        let mut p_state = pool.ensure_mutable(self.ctx, st, &mut branch.ssm_state_slabs[ssm_slot])?;

        {
            let mut pqkv = self.sc.qkv.ptr(slot);
            let mut pcw = w.ssm_conv1d.ptr;
            let mut pco = self.sc.conv_out.ptr;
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
            let mut pq = self.sc.conv_out.ptr;
            let mut pk = self.sc.conv_out.ptr + qk_bytes;
            let mut pv = self.sc.conv_out.ptr + 2 * qk_bytes;
            let mut pz = self.sc.z_gate.ptr(slot);
            let mut pa = self.sc.alpha.ptr(slot);
            let mut pb = self.sc.beta.ptr(slot);
            let mut psa = w.ssm_a.ptr;
            let mut pdt = w.ssm_dt_bias.ptr;
            let mut psn = w.ssm_norm.ptr;
            let mut py = self.sc.y_inner.ptr(slot);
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

    fn run_ssm_k1(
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

    fn run_ssm_k2(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        // Single GDDR7 weight reads for attn_qkv, attn_gate, alpha, beta across K=2 tokens!
        self.launch_gemv2(&w.attn_qkv, &self.sc.cur, &self.sc.qkv, qkv_dim, c.n_embd)?;
        self.launch_gemv2(&w.attn_gate, &self.sc.cur, &self.sc.z_gate, c.ssm_inner_size, c.n_embd)?;
        self.launch_gemv2(&w.ssm_alpha, &self.sc.cur, &self.sc.alpha, c.ssm_time_step_rank, c.n_embd)?;
        self.launch_gemv2(&w.ssm_beta, &self.sc.cur, &self.sc.beta, c.ssm_time_step_rank, c.n_embd)?;
        // Sequential state update: token 0 then token 1
        self.run_ssm_recurrence_slot(ssm_slot, w, 0, pool, branch)?;
        self.run_ssm_recurrence_slot(ssm_slot, w, 1, pool, branch)?;
        // Single GDDR7 weight read for ssm_out across K=2 tokens!
        self.launch_gemv2(&w.ssm_out, &self.sc.y_inner, &self.sc.layer_out, c.n_embd, c.ssm_inner_size)
    }

    fn run_full_attn_state_slot(
        &self,
        kv_slot: usize,
        w: &GpuFullAttnWeights<'ctx>,
        slot: usize,
        rope_pos: usize,
        kv_write_pos: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;
        let seq_len = kv_write_pos + 1;
        let st = self.stream.stream;

        let mut p_mask = 0u64;
        if w.compress_ratio > 0 {
            let idx_dim = self.indexer_head_size;
            let n_idx_h = self.indexer_n_head;
            let kpool = w.compress_ratio;
            let mut p_raw_k = pool.ensure_mutable(self.ctx, st, &mut branch.idx_raw_k_slabs[kv_slot])?;
            let mut p_pool_k = pool.ensure_mutable(self.ctx, st, &mut branch.idx_pooled_k_slabs[kv_slot])?;
            {
                let mut pk = self.sc.idx_k.ptr(slot);
                let mut pkn = w.indexer_k_norm.ptr;
                let mut id = idx_dim as i32;
                let mut kp = kpool as i32;
                let mut pp = kv_write_pos as i32;
                let mut rd = c.rope_dim as i32;
                let mut eps = c.rms_eps;
                let mut fb = c.rope_freq_base as f32;
                let mut a: [*mut c_void; 10] = [
                    &mut pk as *mut _ as *mut c_void,
                    &mut p_raw_k as *mut _ as *mut c_void,
                    &mut p_pool_k as *mut _ as *mut c_void,
                    &mut pkn as *mut _ as *mut c_void,
                    &mut id as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut pp as *mut _ as *mut c_void,
                    &mut rd as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut fb as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.qsa_pool4, [1, 1, 1], [idx_dim as u32, 1, 1], 0, &mut a)?;
            }
            let n_pool = seq_len / kpool;
            if seq_len > self.indexer_top_k && n_pool > 0 {
                self.launch_gemv(&w.indexer_q_proj, self.sc.cur.ptr(slot), self.sc.idx_q.ptr, n_idx_h * idx_dim, c.n_embd)?;
                {
                    let mut pq = self.sc.idx_q.ptr;
                    let mut pqn = w.indexer_q_norm.ptr;
                    let mut id = idx_dim as i32;
                    let mut rd = c.rope_dim as i32;
                    let mut pp = rope_pos as i32;
                    let mut eps = c.rms_eps;
                    let mut fb = c.rope_freq_base as f32;
                    let mut a: [*mut c_void; 7] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut pqn as *mut _ as *mut c_void,
                        &mut id as *mut _ as *mut c_void,
                        &mut rd as *mut _ as *mut c_void,
                        &mut pp as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut fb as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(st, self.k.head_rope, [n_idx_h as u32, 1, 1], [idx_dim as u32, 1, 1], 0, &mut a)?;
                }
                {
                    let mut pq = self.sc.idx_q.ptr;
                    let mut pbs = self.sc.idx_scores.ptr;
                    let mut np = n_pool as i32;
                    let mut nih = n_idx_h as i32;
                    let mut id = idx_dim as i32;
                    let mut a: [*mut c_void; 6] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut p_pool_k as *mut _ as *mut c_void,
                        &mut pbs as *mut _ as *mut c_void,
                        &mut np as *mut _ as *mut c_void,
                        &mut nih as *mut _ as *mut c_void,
                        &mut id as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(st, self.k.qsa_score, [n_pool.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a)?;
                }
                {
                    let mut pbs = self.sc.idx_scores.ptr;
                    let mut pam = self.sc.allow_mask.ptr;
                    let mut np = n_pool as i32;
                    let mut nt = (self.indexer_top_k / kpool).min(n_pool) as i32;
                    let mut kp = kpool as i32;
                    let mut sl = seq_len as i32;
                    let mut a: [*mut c_void; 6] = [
                        &mut pbs as *mut _ as *mut c_void,
                        &mut pam as *mut _ as *mut c_void,
                        &mut np as *mut _ as *mut c_void,
                        &mut nt as *mut _ as *mut c_void,
                        &mut kp as *mut _ as *mut c_void,
                        &mut sl as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(st, self.k.qsa_mask, [n_pool.div_ceil(256).max(1) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
                }
                p_mask = self.sc.allow_mask.ptr;
            }
        }

        {
            let mut pqg = self.sc.q_and_gate.ptr(slot);
            let mut pqn = w.attn_q_norm.ptr;
            let mut pq = self.sc.q.ptr;
            let mut pg = self.sc.attn_gate.ptr;
            let mut hd = c.head_dim as i32;
            let mut rd = c.rope_dim as i32;
            let mut pp = rope_pos as i32;
            let mut eps = c.rms_eps;
            let mut fb = c.rope_freq_base as f32;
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
            self.ctx.launch_on(st, self.k.split_q, [c.n_head as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
        }
        {
            let mut pk = self.sc.k.ptr(slot);
            let mut pkn = w.attn_k_norm.ptr;
            let mut hd = c.head_dim as i32;
            let mut rd = c.rope_dim as i32;
            let mut pp = rope_pos as i32;
            let mut eps = c.rms_eps;
            let mut fb = c.rope_freq_base as f32;
            let mut a: [*mut c_void; 7] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pkn as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut rd as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut fb as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.head_rope, [c.n_head_kv as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
        }

        let mut p_kc = pool.ensure_mutable(self.ctx, st, &mut branch.kv_k_slabs[kv_slot])?;
        let mut p_vc = pool.ensure_mutable(self.ctx, st, &mut branch.kv_v_slabs[kv_slot])?;
        {
            let mut pk = self.sc.k.ptr(slot);
            let mut pv = self.sc.v.ptr(slot);
            let mut kvd = kv_dim as i32;
            let mut sp = kv_write_pos as i32;
            let mut a: [*mut c_void; 6] = [
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut p_kc as *mut _ as *mut c_void,
                &mut p_vc as *mut _ as *mut c_void,
                &mut kvd as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.kv_append, [kv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut pq = self.sc.q.ptr;
            let mut po = self.sc.attn_out.ptr(slot);
            let mut nh = c.n_head as i32;
            let mut nkv = c.n_head_kv as i32;
            let mut hd = c.head_dim as i32;
            let mut sl = seq_len as i32;
            let mut a: [*mut c_void; 9] = [
                &mut pq as *mut _ as *mut c_void,
                &mut p_kc as *mut _ as *mut c_void,
                &mut p_vc as *mut _ as *mut c_void,
                &mut p_mask as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut nh as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut hd as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.qsa_gqa, [c.n_head as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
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

    fn run_full_attn_k1(
        &self,
        kv_slot: usize,
        w: &GpuFullAttnWeights<'ctx>,
        rope_pos: usize,
        kv_write_pos: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;
        if w.compress_ratio > 0 {
            self.launch_gemv(&w.indexer_k_proj, self.sc.cur.ptr(0), self.sc.idx_k.ptr(0), self.indexer_head_size, c.n_embd)?;
        }
        self.launch_gemv(&w.attn_q, self.sc.cur.ptr(0), self.sc.q_and_gate.ptr(0), q_dim * 2, c.n_embd)?;
        self.launch_gemv(&w.attn_k, self.sc.cur.ptr(0), self.sc.k.ptr(0), kv_dim, c.n_embd)?;
        self.launch_gemv(&w.attn_v, self.sc.cur.ptr(0), self.sc.v.ptr(0), kv_dim, c.n_embd)?;
        self.run_full_attn_state_slot(kv_slot, w, 0, rope_pos, kv_write_pos, pool, branch)?;
        self.launch_gemv(&w.attn_output, self.sc.attn_out.ptr(0), self.sc.layer_out.ptr(0), c.n_embd, q_dim)
    }

    fn run_full_attn_k2(
        &self,
        kv_slot: usize,
        w: &GpuFullAttnWeights<'ctx>,
        pos0: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let q_dim = c.n_head * c.head_dim;
        let kv_dim = c.n_head_kv * c.head_dim;
        if w.compress_ratio > 0 {
            self.launch_gemv2(&w.indexer_k_proj, &self.sc.cur, &self.sc.idx_k, self.indexer_head_size, c.n_embd)?;
        }
        // Single GDDR7 weight reads for attn_q, attn_k, attn_v across K=2 tokens!
        self.launch_gemv2(&w.attn_q, &self.sc.cur, &self.sc.q_and_gate, q_dim * 2, c.n_embd)?;
        self.launch_gemv2(&w.attn_k, &self.sc.cur, &self.sc.k, kv_dim, c.n_embd)?;
        self.launch_gemv2(&w.attn_v, &self.sc.cur, &self.sc.v, kv_dim, c.n_embd)?;
        // Sequential causal KV append + GQA: token 0 at pos0, token 1 at pos0+1
        self.run_full_attn_state_slot(kv_slot, w, 0, pos0, pos0, pool, branch)?;
        self.run_full_attn_state_slot(kv_slot, w, 1, pos0 + 1, pos0 + 1, pool, branch)?;
        // Single GDDR7 weight read for attn_output across K=2 tokens!
        self.launch_gemv2(&w.attn_output, &self.sc.attn_out, &self.sc.layer_out, c.n_embd, q_dim)
    }

    fn launch_cached_expert_k1(
        &self,
        ptrs: CachedExpertPtrs,
        gate_type: GgmlType,
        up_type: GgmlType,
        down_type: GgmlType,
        weight: f32,
        slot: usize,
        init_zero: bool,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_exp;
        let st = self.stream.stream;

        self.launch_gemv_ptr(gate_type, ptrs.gate_va, self.sc.cur.ptr(slot), self.sc.exp_g.ptr(slot), n_ff, n_embd)?;
        self.launch_gemv_ptr(up_type, ptrs.up_va, self.sc.cur.ptr(slot), self.sc.exp_u.ptr(slot), n_ff, n_embd)?;
        {
            let mut pg = self.sc.exp_g.ptr(slot);
            let mut pu = self.sc.exp_u.ptr(slot);
            let mut n = n_ff as i32;
            let mut a: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.swiglu, [n_ff.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv_ptr(down_type, ptrs.down_va, self.sc.exp_g.ptr(slot), self.sc.exp_d.ptr(slot), n_embd, n_ff)?;
        {
            let mut pdst = self.sc.moe_gpu_acc.ptr(slot);
            let mut psrc = self.sc.exp_d.ptr(slot);
            let mut wt = weight;
            let mut n = n_embd as i32;
            let mut iz: i32 = if init_zero { 1 } else { 0 };
            let mut a: [*mut c_void; 5] = [
                &mut pdst as *mut _ as *mut c_void,
                &mut psrc as *mut _ as *mut c_void,
                &mut wt as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut iz as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.vec_axpy, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_cached_expert_k2_shared(
        &self,
        ptrs: CachedExpertPtrs,
        gate_type: GgmlType,
        up_type: GgmlType,
        down_type: GgmlType,
        wt0: f32,
        wt1: f32,
        init0: bool,
        init1: bool,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_exp;
        let st = self.stream.stream;

        // Single GDDR7 weight read for BOTH tokens on a shared cached expert!
        self.launch_gemv2_ptr(
            gate_type,
            ptrs.gate_va,
            self.sc.cur.ptr(0),
            self.sc.cur.ptr(1),
            self.sc.exp_g.ptr(0),
            self.sc.exp_g.ptr(1),
            n_ff,
            n_embd,
        )?;
        self.launch_gemv2_ptr(
            up_type,
            ptrs.up_va,
            self.sc.cur.ptr(0),
            self.sc.cur.ptr(1),
            self.sc.exp_u.ptr(0),
            self.sc.exp_u.ptr(1),
            n_ff,
            n_embd,
        )?;
        for s in 0..2 {
            let mut pg = self.sc.exp_g.ptr(s);
            let mut pu = self.sc.exp_u.ptr(s);
            let mut n = n_ff as i32;
            let mut a: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.swiglu, [n_ff.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv2_ptr(
            down_type,
            ptrs.down_va,
            self.sc.exp_g.ptr(0),
            self.sc.exp_g.ptr(1),
            self.sc.exp_d.ptr(0),
            self.sc.exp_d.ptr(1),
            n_embd,
            n_ff,
        )?;
        for (s, (wt, iz_b)) in [(wt0, init0), (wt1, init1)].into_iter().enumerate() {
            let mut pdst = self.sc.moe_gpu_acc.ptr(s);
            let mut psrc = self.sc.exp_d.ptr(s);
            let mut wv = wt;
            let mut n = n_embd as i32;
            let mut iz: i32 = if iz_b { 1 } else { 0 };
            let mut a: [*mut c_void; 5] = [
                &mut pdst as *mut _ as *mut c_void,
                &mut psrc as *mut _ as *mut c_void,
                &mut wv as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut iz as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.vec_axpy, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        Ok(())
    }

    fn run_hybrid_moe_k1(
        &mut self,
        layer_idx: usize,
        is_mtp: bool,
        gpu_dense_ms: &mut f64,
        gpu_cached_ms: &mut f64,
        cpu_miss_ms: &mut f64,
        pcie_ms: &mut f64,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;
        let cache_layer_id = if is_mtp { 48u16 } else { layer_idx as u16 };

        let (g_view, u_view, d_view, shexp_gi_ptr) = {
            let moe = if is_mtp { &self.mtp.block.moe } else { &self.layers[layer_idx].moe };
            let t_g0 = Instant::now();
            self.launch_gemv(&moe.gate_inp, self.sc.cur.ptr(0), self.sc.router_logits.ptr(0), n_exp, n_embd)?;
            {
                let mut prl = self.sc.router_logits.ptr(0);
                let mut pti = self.sc.top_ids.ptr(0);
                let mut ptw = self.sc.top_wts.ptr(0);
                let mut ne = n_exp as i32;
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 5] = [
                    &mut prl as *mut _ as *mut c_void,
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            *gpu_dense_ms += t_g0.elapsed().as_secs_f64() * 1000.0;
            (moe.gate_exps, moe.up_exps, moe.down_exps, moe.shexp_gate_inp.ptr)
        };

        // Pinned async download of router winners + cur_ffn (single stream_sync!)
        let t_p0 = Instant::now();
        self.ctx.copy_dtoh_async(self.pin.top_ids[0].as_mut_slice(), self.sc.top_ids.ptr(0), st)?;
        self.ctx.copy_dtoh_async(self.pin.top_wts[0].as_mut_slice(), self.sc.top_wts.ptr(0), st)?;
        self.ctx.copy_dtoh_async(self.pin.cur_ffn[0].as_mut_slice(), self.sc.cur.ptr(0), st)?;
        self.ctx.stream_sync(st)?;
        *pcie_ms += t_p0.elapsed().as_secs_f64() * 1000.0;

        // Partition Top-10 into GDDR7 hot-cache hits vs CPU AVX-512 misses
        let mut hit_list: [(CachedExpertPtrs, f32); 10] = [(CachedExpertPtrs { gate_va: 0, up_va: 0, down_va: 0 }, 0.0); 10];
        let mut n_hits = 0usize;
        let mut miss_ids = [0i32; 10];
        let mut miss_wts = [0.0f32; 10];
        let mut n_misses = 0usize;

        let tids = self.pin.top_ids[0].as_slice();
        let twts = self.pin.top_wts[0].as_slice();
        for k in 0..top_k {
            let eid = tids[k];
            let wt = twts[k];
            if self.use_hot_cache {
                if let Some(ptrs) = self.hot_cache.lookup(cache_layer_id, eid as u16) {
                    hit_list[n_hits] = (ptrs, wt);
                    n_hits += 1;
                    continue;
                }
            }
            miss_ids[n_misses] = eid;
            miss_wts[n_misses] = wt;
            n_misses += 1;
        }

        // Launch GPU Shared Expert + ALL GPU cache-hit experts asynchronously on `stream_main`!
        let t_g1 = Instant::now();
        {
            let moe = if is_mtp { &self.mtp.block.moe } else { &self.layers[layer_idx].moe };
            self.launch_gemv(&moe.shexp_gate, self.sc.cur.ptr(0), self.sc.shexp_g.ptr(0), n_sh, n_embd)?;
            self.launch_gemv(&moe.shexp_up, self.sc.cur.ptr(0), self.sc.shexp_u.ptr(0), n_sh, n_embd)?;
            {
                let mut pg = self.sc.shexp_g.ptr(0);
                let mut pu = self.sc.shexp_u.ptr(0);
                let mut n = n_sh as i32;
                let mut a: [*mut c_void; 3] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.swiglu, [n_sh.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            self.launch_gemv(&moe.shexp_down, self.sc.shexp_g.ptr(0), self.sc.shexp_d.ptr(0), n_embd, n_sh)?;
        }
        *gpu_dense_ms += t_g1.elapsed().as_secs_f64() * 1000.0;

        let t_gh = Instant::now();
        for h in 0..n_hits {
            self.launch_cached_expert_k1(
                hit_list[h].0,
                g_view.ggml_type,
                u_view.ggml_type,
                d_view.ggml_type,
                hit_list[h].1,
                0,
                h == 0,
            )?;
        }
        *gpu_cached_ms += t_gh.elapsed().as_secs_f64() * 1000.0;

        // CONCURRENTLY evaluate ONLY cache-miss experts on 16 persistent AVX-512 threads!
        if n_misses > 0 {
            let t_c0 = Instant::now();
            let raw = self.gguf.raw_bytes();
            self.moe_pool.eval_subset(
                self.pin.cur_ffn[0].as_slice(),
                &miss_ids[..n_misses],
                &miss_wts[..n_misses],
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
            *cpu_miss_ms += t_c0.elapsed().as_secs_f64() * 1000.0;

            let t_p1 = Instant::now();
            self.ctx.copy_htod_async(self.sc.moe_cpu.ptr(0), self.pin.moe_out[0].as_slice(), st)?;

            let g_eb = n_ff * g_view.row_bytes;
            let u_eb = n_ff * u_view.row_bytes;
            let d_eb = n_embd * d_view.row_bytes;
            for &ei in &miss_ids[..n_misses] {
                let e = ei as usize;
                let g_off = g_view.off + e * g_eb;
                let u_off = u_view.off + e * u_eb;
                let d_off = d_view.off + e * d_eb;
                if self.use_hot_cache {
                    self.hot_cache.promote(
                        self.ctx,
                        st,
                        cache_layer_id,
                        ei as u16,
                        &raw[g_off..g_off + g_eb],
                        &raw[u_off..u_off + u_eb],
                        &raw[d_off..d_off + d_eb],
                    )?;
                }
                self.touched_moe_ranges.push((g_off, g_eb));
                self.touched_moe_ranges.push((u_off, u_eb));
                self.touched_moe_ranges.push((d_off, d_eb));
            }
            *pcie_ms += t_p1.elapsed().as_secs_f64() * 1000.0;
        }

        // Fused merge of GPU cached experts + CPU miss experts + sigmoid(shexp)
        let t_gm = Instant::now();
        let mut pgi = shexp_gi_ptr;
        let mut pcur = self.sc.cur.ptr(0);
        let mut psh = self.sc.shexp_d.ptr(0);
        let mut pga = self.sc.moe_gpu_acc.ptr(0);
        let mut pcm = self.sc.moe_cpu.ptr(0);
        let mut pout = self.sc.layer_out.ptr(0);
        let mut ne = n_embd as i32;
        let mut hg: i32 = if n_hits > 0 { 1 } else { 0 };
        let mut hc: i32 = if n_misses > 0 { 1 } else { 0 };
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
        *gpu_dense_ms += t_gm.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn run_hybrid_moe_k2(
        &mut self,
        layer_idx: usize,
        gpu_dense_ms: &mut f64,
        gpu_cached_ms: &mut f64,
        cpu_miss_ms: &mut f64,
        pcie_ms: &mut f64,
    ) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;
        let st = self.stream.stream;
        let cache_layer_id = layer_idx as u16;

        let (g_view, u_view, d_view, shexp_gi_ptr) = {
            let moe = &self.layers[layer_idx].moe;
            let t_g0 = Instant::now();
            // Single GDDR7 read for 512-expert router across K=2 tokens!
            self.launch_gemv2(&moe.gate_inp, &self.sc.cur, &self.sc.router_logits, n_exp, n_embd)?;
            for slot in 0..2 {
                let mut prl = self.sc.router_logits.ptr(slot);
                let mut pti = self.sc.top_ids.ptr(slot);
                let mut ptw = self.sc.top_wts.ptr(slot);
                let mut ne = n_exp as i32;
                let mut tk = top_k as i32;
                let mut a: [*mut c_void; 5] = [
                    &mut prl as *mut _ as *mut c_void,
                    &mut pti as *mut _ as *mut c_void,
                    &mut ptw as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            *gpu_dense_ms += t_g0.elapsed().as_secs_f64() * 1000.0;
            (moe.gate_exps, moe.up_exps, moe.down_exps, moe.shexp_gate_inp.ptr)
        };

        // ONE single pinned sync downloading both tokens' router winners + cur_ffn!
        let t_p0 = Instant::now();
        for slot in 0..2 {
            self.ctx.copy_dtoh_async(self.pin.top_ids[slot].as_mut_slice(), self.sc.top_ids.ptr(slot), st)?;
            self.ctx.copy_dtoh_async(self.pin.top_wts[slot].as_mut_slice(), self.sc.top_wts.ptr(slot), st)?;
            self.ctx.copy_dtoh_async(self.pin.cur_ffn[slot].as_mut_slice(), self.sc.cur.ptr(slot), st)?;
        }
        self.ctx.stream_sync(st)?;
        *pcie_ms += t_p0.elapsed().as_secs_f64() * 1000.0;

        // Partition hits vs misses for both tokens, detecting shared cached experts for K=2 batching!
        let mut hits_per_slot: [Vec<(i32, CachedExpertPtrs, f32)>; 2] = [Vec::with_capacity(10), Vec::with_capacity(10)];
        let mut miss_ids: [[i32; 10]; 2] = [[0; 10]; 2];
        let mut miss_wts: [[f32; 10]; 2] = [[0.0; 10]; 2];
        let mut n_misses = [0usize; 2];

        for slot in 0..2 {
            let tids = self.pin.top_ids[slot].as_slice();
            let twts = self.pin.top_wts[slot].as_slice();
            for k in 0..top_k {
                let eid = tids[k];
                let wt = twts[k];
                if self.use_hot_cache {
                    if let Some(ptrs) = self.hot_cache.lookup(cache_layer_id, eid as u16) {
                        hits_per_slot[slot].push((eid, ptrs, wt));
                        continue;
                    }
                }
                let m = n_misses[slot];
                miss_ids[slot][m] = eid;
                miss_wts[slot][m] = wt;
                n_misses[slot] += 1;
            }
        }

        // Launch Batched K=2 Shared Expert on GPU (single GDDR7 read!)
        let t_g1 = Instant::now();
        {
            let moe = &self.layers[layer_idx].moe;
            self.launch_gemv2(&moe.shexp_gate, &self.sc.cur, &self.sc.shexp_g, n_sh, n_embd)?;
            self.launch_gemv2(&moe.shexp_up, &self.sc.cur, &self.sc.shexp_u, n_sh, n_embd)?;
            for slot in 0..2 {
                let mut pg = self.sc.shexp_g.ptr(slot);
                let mut pu = self.sc.shexp_u.ptr(slot);
                let mut n = n_sh as i32;
                let mut a: [*mut c_void; 3] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut pu as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.swiglu, [n_sh.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            self.launch_gemv2(&moe.shexp_down, &self.sc.shexp_g, &self.sc.shexp_d, n_embd, n_sh)?;
        }
        *gpu_dense_ms += t_g1.elapsed().as_secs_f64() * 1000.0;

        // Launch GPU cached experts: batch shared (tok0 & tok1) experts with `gemv2_*_sm120`!
        let t_gh = Instant::now();
        let mut init_done = [false; 2];
        let mut used_slot1 = [false; 10];
        for &(eid0, ptrs0, wt0) in &hits_per_slot[0] {
            if let Some(pos1) = hits_per_slot[1].iter().position(|&(e1, _, _)| e1 == eid0) {
                used_slot1[pos1] = true;
                let wt1 = hits_per_slot[1][pos1].2;
                self.launch_cached_expert_k2_shared(
                    ptrs0,
                    g_view.ggml_type,
                    u_view.ggml_type,
                    d_view.ggml_type,
                    wt0,
                    wt1,
                    !init_done[0],
                    !init_done[1],
                )?;
                init_done[0] = true;
                init_done[1] = true;
            } else {
                self.launch_cached_expert_k1(
                    ptrs0,
                    g_view.ggml_type,
                    u_view.ggml_type,
                    d_view.ggml_type,
                    wt0,
                    0,
                    !init_done[0],
                )?;
                init_done[0] = true;
            }
        }
        for (i, &(_, ptrs1, wt1)) in hits_per_slot[1].iter().enumerate() {
            if !used_slot1[i] {
                self.launch_cached_expert_k1(
                    ptrs1,
                    g_view.ggml_type,
                    u_view.ggml_type,
                    d_view.ggml_type,
                    wt1,
                    1,
                    !init_done[1],
                )?;
                init_done[1] = true;
            }
        }
        *gpu_cached_ms += t_gh.elapsed().as_secs_f64() * 1000.0;

        // CONCURRENTLY evaluate ONLY cache-miss experts on CPU AVX-512!
        let raw = self.gguf.raw_bytes();
        let g_eb = n_ff * g_view.row_bytes;
        let u_eb = n_ff * u_view.row_bytes;
        let d_eb = n_embd * d_view.row_bytes;

        for slot in 0..2 {
            let nm = n_misses[slot];
            if nm > 0 {
                let t_c0 = Instant::now();
                self.moe_pool.eval_subset(
                    self.pin.cur_ffn[slot].as_slice(),
                    &miss_ids[slot][..nm],
                    &miss_wts[slot][..nm],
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
                *cpu_miss_ms += t_c0.elapsed().as_secs_f64() * 1000.0;

                let t_p1 = Instant::now();
                self.ctx.copy_htod_async(self.sc.moe_cpu.ptr(slot), self.pin.moe_out[slot].as_slice(), st)?;
                for &ei in &miss_ids[slot][..nm] {
                    let e = ei as usize;
                    let g_off = g_view.off + e * g_eb;
                    let u_off = u_view.off + e * u_eb;
                    let d_off = d_view.off + e * d_eb;
                    if self.use_hot_cache {
                        self.hot_cache.promote(
                            self.ctx,
                            st,
                            cache_layer_id,
                            ei as u16,
                            &raw[g_off..g_off + g_eb],
                            &raw[u_off..u_off + u_eb],
                            &raw[d_off..d_off + d_eb],
                        )?;
                    }
                    self.touched_moe_ranges.push((g_off, g_eb));
                    self.touched_moe_ranges.push((u_off, u_eb));
                    self.touched_moe_ranges.push((d_off, d_eb));
                }
                *pcie_ms += t_p1.elapsed().as_secs_f64() * 1000.0;
            }
        }

        let t_gm = Instant::now();
        for slot in 0..2 {
            let mut pgi = shexp_gi_ptr;
            let mut pcur = self.sc.cur.ptr(slot);
            let mut psh = self.sc.shexp_d.ptr(slot);
            let mut pga = self.sc.moe_gpu_acc.ptr(slot);
            let mut pcm = self.sc.moe_cpu.ptr(slot);
            let mut pout = self.sc.layer_out.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hg: i32 = if init_done[slot] { 1 } else { 0 };
            let mut hc: i32 = if n_misses[slot] > 0 { 1 } else { 0 };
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
        *gpu_dense_ms += t_gm.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn maybe_evict_cold_moe_pages(&mut self) -> f64 {
        let rss = current_vm_rss_mib();
        if rss > 11_500.0 && !self.touched_moe_ranges.is_empty() {
            for &(off, len) in &self.touched_moe_ranges {
                self.gguf.evict_range(off, len);
            }
            self.touched_moe_ranges.clear();
        }
        rss
    }

    fn launch_argmax_slot(&self, slot: usize) -> Result<(), String> {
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

    /// Direct numerical parity proof between a GDDR7 cached expert (`sm_120` SASS) and CPU `AVX-512`!
    pub fn verify_cached_expert_parity(&mut self, layer_idx: usize, expert_id: u16) -> Result<f32, String> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.cfg.n_ff_exp;
        let st = self.stream.stream;
        let moe = &self.layers[layer_idx].moe;
        let g_view = moe.gate_exps;
        let u_view = moe.up_exps;
        let d_view = moe.down_exps;

        // Deterministic synthetic input vector
        let x: Vec<f32> = (0..n_embd).map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.015).collect();
        self.pin.cur_ffn[0].as_mut_slice().copy_from_slice(&x);
        self.ctx.copy_htod_async(self.sc.cur.ptr(0), self.pin.cur_ffn[0].as_slice(), st)?;

        let raw = self.gguf.raw_bytes();
        let e = expert_id as usize;
        let g_eb = n_ff * g_view.row_bytes;
        let u_eb = n_ff * u_view.row_bytes;
        let d_eb = n_embd * d_view.row_bytes;

        // CPU AVX-512 reference
        let mut cpu_out = vec![0.0f32; n_embd];
        self.moe_pool.eval_subset(
            &x,
            &[expert_id as i32],
            &[1.0f32],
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

        // GPU HotExpertCache hit path
        let ptrs = self.hot_cache.promote(
            self.ctx,
            st,
            layer_idx as u16,
            expert_id,
            &raw[g_view.off + e * g_eb..g_view.off + (e + 1) * g_eb],
            &raw[u_view.off + e * u_eb..u_view.off + (e + 1) * u_eb],
            &raw[d_view.off + e * d_eb..d_view.off + (e + 1) * d_eb],
        )?;
        self.launch_cached_expert_k1(
            ptrs,
            g_view.ggml_type,
            u_view.ggml_type,
            d_view.ggml_type,
            1.0,
            0,
            true,
        )?;
        self.ctx.copy_dtoh_async(self.pin.moe_out[0].as_mut_slice(), self.sc.moe_gpu_acc.ptr(0), st)?;
        self.ctx.stream_sync(st)?;

        Ok(max_abs_diff_f32(&cpu_out, self.pin.moe_out[0].as_slice()))
    }

    pub fn forward_trunk_k1(
        &mut self,
        token_id: u32,
        compute_lm_head: bool,
        download_full_logits: bool,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<StepTelemetry, String> {
        let t_tot = Instant::now();
        let pos = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

        let mut gpu_dense_ms = 0.0f64;
        let mut gpu_cached_ms = 0.0f64;
        let mut cpu_miss_ms = 0.0f64;
        let mut pcie_ms = 0.0f64;

        self.lookup_token_embd_into(token_id, 0)?;
        let t_p0 = Instant::now();
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        pcie_ms += t_p0.elapsed().as_secs_f64() * 1000.0;

        let t_g0 = Instant::now();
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
        gpu_dense_ms += t_g0.elapsed().as_secs_f64() * 1000.0;

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            if ple_layer_idx == Some(il) {
                let t_gp = Instant::now();
                self.run_ple_gpu_slot(token_id, None, 0, pool, branch)?;
                gpu_dense_ms += t_gp.elapsed().as_secs_f64() * 1000.0;
            }

            let t_ga = Instant::now();
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_attn, 0)?;
            match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k1(*ssm_slot, w, pool, branch)?;
                }
                GpuMixer::FullAttn { kv_slot, w } => {
                    self.run_full_attn_k1(*kv_slot, w, pos, pos, pool, branch)?;
                }
            }
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[il].hc_ffn, 0)?;
            gpu_dense_ms += t_ga.elapsed().as_secs_f64() * 1000.0;

            self.run_hybrid_moe_k1(
                il,
                false,
                &mut gpu_dense_ms,
                &mut gpu_cached_ms,
                &mut cpu_miss_ms,
                &mut pcie_ms,
            )?;

            let t_gc = Instant::now();
            self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
            gpu_dense_ms += t_gc.elapsed().as_secs_f64() * 1000.0;

            if il % 8 == 7 {
                peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
            }
        }

        branch.token_history.push(token_id);
        branch.tokens_committed += 1;

        let mut next_token = 0u32;
        let mut logits = None;

        if compute_lm_head {
            let t_lm = Instant::now();
            self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.output_hc, 0)?;
            self.launch_gemv(
                &self.output_weight,
                self.sc.cur.ptr(0),
                self.sc.logits.ptr(0),
                self.cfg.vocab_size,
                n_embd,
            )?;
            self.launch_argmax_slot(0)?;
            gpu_dense_ms += t_lm.elapsed().as_secs_f64() * 1000.0;

            let t_dl = Instant::now();
            self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
            if download_full_logits {
                self.ctx.copy_dtoh_async(self.pin.logits.as_mut_slice(), self.sc.logits.ptr(0), st)?;
            }
            self.ctx.stream_sync(st)?;
            pcie_ms += t_dl.elapsed().as_secs_f64() * 1000.0;

            next_token = self.pin.arg_i[0].as_slice()[0] as u32;
            if download_full_logits {
                logits = Some(self.pin.logits.as_slice().to_vec());
            }
        } else {
            self.ctx.stream_sync(st)?;
        }

        peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
        Ok(StepTelemetry {
            next_token,
            gpu_dense_ms,
            gpu_cached_moe_ms: gpu_cached_ms,
            cpu_miss_moe_ms: cpu_miss_ms,
            pcie_sync_ms: pcie_ms,
            total_ms: t_tot.elapsed().as_secs_f64() * 1000.0,
            peak_rss_mib: peak_rss,
            logits,
        })
    }

    /// True Lossless Batched `K=2` Forward Pass (`[tok_0, draft_1]`):
    /// Reads all dense weights, LM head, shared experts, and shared cached MoE experts ONCE
    /// from GDDR7 across both tokens simultaneously; leaves `res_hc[1]` in VRAM for next `MTP` draft!
    pub fn forward_trunk_k2(
        &mut self,
        tok0: u32,
        tok1: u32,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<K2StepTelemetry, String> {
        let t_tot = Instant::now();
        let pos0 = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

        let mut gpu_dense_ms = 0.0f64;
        let mut gpu_cached_ms = 0.0f64;
        let mut cpu_miss_ms = 0.0f64;
        let mut pcie_ms = 0.0f64;

        self.lookup_token_embd_into(tok0, 0)?;
        self.lookup_token_embd_into(tok1, 1)?;
        let t_p0 = Instant::now();
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(1), self.pin.embd[1].as_slice(), st)?;
        pcie_ms += t_p0.elapsed().as_secs_f64() * 1000.0;

        let t_g0 = Instant::now();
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
        gpu_dense_ms += t_g0.elapsed().as_secs_f64() * 1000.0;

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            if ple_layer_idx == Some(il) {
                let t_gp = Instant::now();
                // Token 0 uses current history; token 1 sees tok0 as its immediate previous token!
                self.run_ple_gpu_slot(tok0, None, 0, pool, branch)?;
                self.run_ple_gpu_slot(tok1, Some(tok0), 1, pool, branch)?;
                gpu_dense_ms += t_gp.elapsed().as_secs_f64() * 1000.0;
            }

            let t_ga = Instant::now();
            self.launch_hc_mix_k2(&self.layers[il].hc_attn)?;
            match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_k2(*ssm_slot, w, pool, branch)?;
                }
                GpuMixer::FullAttn { kv_slot, w } => {
                    self.run_full_attn_k2(*kv_slot, w, pos0, pool, branch)?;
                }
            }
            for slot in 0..2 {
                self.launch_hc_combine(
                    self.sc.res_hc.ptr(slot),
                    self.sc.layer_out.ptr(slot),
                    self.sc.inject.ptr(slot),
                )?;
            }
            self.launch_hc_mix_k2(&self.layers[il].hc_ffn)?;
            gpu_dense_ms += t_ga.elapsed().as_secs_f64() * 1000.0;

            self.run_hybrid_moe_k2(
                il,
                &mut gpu_dense_ms,
                &mut gpu_cached_ms,
                &mut cpu_miss_ms,
                &mut pcie_ms,
            )?;

            let t_gc = Instant::now();
            for slot in 0..2 {
                self.launch_hc_combine(
                    self.sc.res_hc.ptr(slot),
                    self.sc.layer_out.ptr(slot),
                    self.sc.inject.ptr(slot),
                )?;
            }
            gpu_dense_ms += t_gc.elapsed().as_secs_f64() * 1000.0;

            if il % 8 == 7 {
                peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
            }
        }

        branch.token_history.push(tok0);
        branch.token_history.push(tok1);
        branch.tokens_committed += 2;

        // Batched K=2 Final HC + 248,320-vocab LM head (SINGLE 644 MiB GDDR7 read for BOTH tokens!)
        let t_lm = Instant::now();
        self.launch_hc_mix_k2(&self.output_hc)?;
        self.launch_gemv2(&self.output_weight, &self.sc.cur, &self.sc.logits, self.cfg.vocab_size, n_embd)?;
        self.launch_argmax_slot(0)?;
        self.launch_argmax_slot(1)?;
        gpu_dense_ms += t_lm.elapsed().as_secs_f64() * 1000.0;

        let t_dl = Instant::now();
        self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[1].as_mut_slice(), self.sc.arg_out_i.ptr(1), st)?;
        self.ctx.stream_sync(st)?;
        pcie_ms += t_dl.elapsed().as_secs_f64() * 1000.0;

        peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
        let _ = (t_tot, gpu_dense_ms, gpu_cached_ms, cpu_miss_ms, pcie_ms);
        Ok(K2StepTelemetry {
            target_1: self.pin.arg_i[0].as_slice()[0] as u32,
            bonus_2: self.pin.arg_i[1].as_slice()[0] as u32,
            peak_rss_mib: peak_rss,
        })
    }

    /// Execute `blk.48` `MTP` Draft Head conditioned on `(next_tok, res_hc[res_slot])`.
    pub fn run_mtp_draft(
        &mut self,
        next_tok: u32,
        res_slot: usize,
        trunk_pos: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<MtpDraftResult, String> {
        let t0 = Instant::now();
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let st = self.stream.stream;
        let mut g_ms = 0.0f64;
        let mut gh_ms = 0.0f64;
        let mut c_ms = 0.0f64;
        let mut p_ms = 0.0f64;

        self.lookup_token_embd_into(next_tok, 0)?;
        self.ctx.copy_htod_async(self.sc.embd.ptr(0), self.pin.embd[0].as_slice(), st)?;

        {
            let mut px = self.sc.embd.ptr(0);
            let mut pw = self.mtp.enorm.ptr;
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
            let mut px = self.sc.res_hc.ptr(res_slot);
            let mut pw = self.mtp.hnorm.ptr;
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
            self.launch_gemv(&self.mtp.eh_proj, self.sc.mtp_eh_cat.ptr, dst_ptr, n_embd, 2 * n_embd)?;
        }

        self.launch_hc_mix_k1(self.sc.mtp_res_hc.ptr, &self.mtp.block.hc_attn, 0)?;
        let mtp_kv_pos = branch.mtp_kv_len;
        match &self.mtp.block.mixer {
            GpuMixer::FullAttn { kv_slot, w } => {
                self.run_full_attn_k1(*kv_slot, w, trunk_pos, mtp_kv_pos, pool, branch)?;
            }
            _ => unreachable!(),
        }
        branch.mtp_kv_len += 1;
        self.launch_hc_combine(self.sc.mtp_res_hc.ptr, self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
        self.launch_hc_mix_k1(self.sc.mtp_res_hc.ptr, &self.mtp.block.hc_ffn, 0)?;
        self.run_hybrid_moe_k1(0, true, &mut g_ms, &mut gh_ms, &mut c_ms, &mut p_ms)?;
        self.launch_hc_combine(self.sc.mtp_res_hc.ptr, self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;

        self.launch_hc_mix_k1(self.sc.mtp_res_hc.ptr, &self.output_hc, 0)?;
        self.launch_gemv(
            &self.output_weight,
            self.sc.cur.ptr(0),
            self.sc.logits.ptr(0),
            self.cfg.vocab_size,
            n_embd,
        )?;
        self.launch_argmax_slot(0)?;
        self.ctx.copy_dtoh_async(self.pin.arg_i[0].as_mut_slice(), self.sc.arg_out_i.ptr(0), st)?;
        self.ctx.stream_sync(st)?;

        Ok(MtpDraftResult {
            draft_token: self.pin.arg_i[0].as_slice()[0] as u32,
            mtp_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
