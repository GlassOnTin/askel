//! Full `48`-Layer `125B` `Qwen3.8-Flash-Next` Hybrid `sm_120` SASS + 16-Thread `AVX-512` Engine
//! with Real GPU VRAM `O(1)` Copy-on-Write Hybrid (`36×SSM + 12×KV + PLE + MTP`) Slab Pool.

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use crucible_runtime::gguf::{GgmlType, GgufFile, GgufValue};
use crucible_runtime::quant_k::{dequant_iq4_nl_row, row_byte_stride};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, Qwen4Config};
use crucible_runtime::qwen_engine::f16_to_f32;

use crate::cuda_driver::{CUdeviceptr, CUfunction, CudaContext, CudaModule, DevBuf};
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
    pub live_slabs: usize,
    pub live_bytes: usize,
    pub total_allocs: usize,
    pub total_cow_copies: usize,
    pub total_reclaimed: usize,
    pub total_reclaimed_bytes: usize,
}

impl<'ctx> GpuSlabPool<'ctx> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            live_slabs: 0,
            live_bytes: 0,
            total_allocs: 0,
            total_cow_copies: 0,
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
        self.total_allocs += 1;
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
            if e.buf.take().is_some() {
                self.live_slabs = self.live_slabs.saturating_sub(1);
                self.live_bytes = self.live_bytes.saturating_sub(e.byte_len);
                self.total_reclaimed += 1;
                self.total_reclaimed_bytes += e.byte_len;
            }
        }
    }

    /// Copy-on-Write mutation guard: if `refcount > 1`, allocate a fresh VRAM slab and perform a
    /// GDDR7 `cuMemcpyDtoD_v2` copy before releasing the shared parent slab.
    pub fn ensure_mutable(
        &mut self,
        ctx: &'ctx CudaContext,
        id: &mut GpuSlabId,
    ) -> Result<CUdeviceptr, String> {
        if self.entries[id.0].refcount == 1 {
            return Ok(self.entries[id.0].buf.as_ref().unwrap().ptr);
        }
        let nbytes = self.entries[id.0].byte_len;
        let new_buf = ctx.alloc_zeroed(nbytes)?;
        let src_buf = self.entries[id.0].buf.as_ref().unwrap();
        ctx.copy_dtod(&new_buf, src_buf, nbytes)?;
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
        self.total_allocs += 1;
        self.total_cow_copies += 1;

        let old_id = *id;
        *id = new_id;
        self.release(old_id);
        Ok(new_ptr)
    }
}

/// Full `48`-layer (`36×SSM + 12×KV + blk.1 PLE + blk.48 MTP`) GPU+CPU Hybrid State Branch.
/// `fork()` is strictly `O(1)` (`0` extra VRAM slabs copied).
pub struct HybridCowBranch {
    pub tokens_committed: usize,
    pub mtp_kv_len: usize,
    pub token_history: Vec<u32>,
    pub ssm_state_slabs: Vec<GpuSlabId>,    // 36 × (48×128×128 F32 = 3.00 MiB)
    pub ssm_conv_slabs: Vec<GpuSlabId>,     // 36 × (4×10240 F32 = 160 KiB)
    pub ple_conv_slab: GpuSlabId,           // 1 × (9×10240 F32 = 360 KiB)
    pub kv_k_slabs: Vec<GpuSlabId>,         // 13 × (MAX_SEQ_LEN × 512 F32 = 1.00 MiB)
    pub kv_v_slabs: Vec<GpuSlabId>,         // 13 × (MAX_SEQ_LEN × 512 F32 = 1.00 MiB)
    pub idx_raw_k_slabs: Vec<GpuSlabId>,    // 13 × (MAX_SEQ_LEN × 128 F32 = 256 KiB)
    pub idx_pooled_k_slabs: Vec<GpuSlabId>, // 13 × (MAX_QSA_BLOCKS × 128 F32 = 64 KiB)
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

    /// Strict `O(1)` Copy-on-Write fork: retains existing GPU slab handles (`0` extra VRAM slabs!).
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

    /// Release all GPU slabs held by this branch (reclaims unshared VRAM slabs immediately).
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
// GPU-Resident Weight Handles & Host Zero-Copy MoE Views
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
    // GPU-resident router + shared expert
    gate_inp: GpuTensor<'ctx>,
    shexp_gate_inp: DevBuf<'ctx>,
    shexp_gate: GpuTensor<'ctx>,
    shexp_up: GpuTensor<'ctx>,
    shexp_down: GpuTensor<'ctx>,
    // Host DDR5 zero-copy mmap 512-expert weights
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
    gemv_q8_0: CUfunction,
    gemv_q4_k: CUfunction,
    gemv_q5_0: CUfunction,
    gemv_q5_1: CUfunction,
    gemv_q5_k: CUfunction,
    gemv_q6_k: CUfunction,
    gemv_iq4_nl: CUfunction,
    gemv_bf16: CUfunction,
    gemv_f32: CUfunction,
    hc_norm: CUfunction,
    hc_silu: CUfunction,
    hc_mix: CUfunction,
    hc_combine: CUfunction,
    gdn_rec: CUfunction,
    qsa_score: CUfunction,
    qsa_mask: CUfunction,
    qsa_gqa: CUfunction,
    moe_router: CUfunction,
    rmsnorm: CUfunction,
    swiglu: CUfunction,
    hc_bcast: CUfunction,
    ssm_conv: CUfunction,
    split_q: CUfunction,
    head_rope: CUfunction,
    kv_append: CUfunction,
    qsa_pool4: CUfunction,
    attn_gate: CUfunction,
    shexp_add: CUfunction,
    ple_gate: CUfunction,
    ple_conv: CUfunction,
    mtp_cat: CUfunction,
    argmax1: CUfunction,
    argmax2: CUfunction,
}

struct Scratch<'ctx> {
    embd: DevBuf<'ctx>,
    res_hc: DevBuf<'ctx>,
    hc_xn: DevBuf<'ctx>,
    hc_lo: DevBuf<'ctx>,
    hc_gate: DevBuf<'ctx>,
    cur: DevBuf<'ctx>,
    inject: DevBuf<'ctx>,
    qkv: DevBuf<'ctx>,
    conv_out: DevBuf<'ctx>,
    z_gate: DevBuf<'ctx>,
    alpha: DevBuf<'ctx>,
    beta: DevBuf<'ctx>,
    y_inner: DevBuf<'ctx>,
    q_and_gate: DevBuf<'ctx>,
    q: DevBuf<'ctx>,
    attn_gate: DevBuf<'ctx>,
    k: DevBuf<'ctx>,
    v: DevBuf<'ctx>,
    attn_out: DevBuf<'ctx>,
    idx_k: DevBuf<'ctx>,
    idx_q: DevBuf<'ctx>,
    idx_scores: DevBuf<'ctx>,
    allow_mask: DevBuf<'ctx>,
    layer_out: DevBuf<'ctx>,
    router_logits: DevBuf<'ctx>,
    top_ids: DevBuf<'ctx>,
    top_wts: DevBuf<'ctx>,
    shexp_g: DevBuf<'ctx>,
    shexp_u: DevBuf<'ctx>,
    shexp_d: DevBuf<'ctx>,
    moe_cpu: DevBuf<'ctx>,
    ple_emb: DevBuf<'ctx>,
    ple_key_raw: DevBuf<'ctx>,
    ple_val_raw: DevBuf<'ctx>,
    ple_key: DevBuf<'ctx>,
    ple_query: DevBuf<'ctx>,
    ple_gated: DevBuf<'ctx>,
    ple_normed: DevBuf<'ctx>,
    logits: DevBuf<'ctx>,
    arg_vals: DevBuf<'ctx>,
    arg_idxs: DevBuf<'ctx>,
    arg_out_v: DevBuf<'ctx>,
    arg_out_i: DevBuf<'ctx>,
    mtp_enorm: DevBuf<'ctx>,
    mtp_hnorm: DevBuf<'ctx>,
    mtp_eh_cat: DevBuf<'ctx>,
    mtp_res_hc: DevBuf<'ctx>,
}

#[derive(Debug, Clone)]
pub struct StepTelemetry {
    pub next_token: u32,
    pub gpu_dense_ms: f64,
    pub cpu_moe_ms: f64,
    pub pcie_sync_ms: f64,
    pub total_ms: f64,
    pub peak_rss_mib: f64,
    pub logits: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct MtpDraftResult {
    pub draft_token: u32,
    pub mtp_ms: f64,
}

pub struct HybridQwen4Engine<'ctx> {
    pub ctx: &'ctx CudaContext,
    pub gguf: Arc<GgufFile>,
    pub cfg: Qwen4Config,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub n_ssm_layers: usize,
    pub n_kv_layers: usize,
    pub uploaded_weight_bytes: usize,
    token_embd_off: usize,
    k: Kernels,
    sc: Scratch<'ctx>,
    ple: Option<HybridPle<'ctx>>,
    layers: Vec<HybridLayer<'ctx>>,
    output_hc: GpuHcMixer<'ctx>,
    output_weight: GpuTensor<'ctx>,
    mtp: HybridMtp<'ctx>,
    moe_pool: MoeThreadPool,
    // Reusable host bounce buffers (zero per-layer heap allocs)
    h_embd: Vec<f32>,
    h_ple_emb: Vec<f32>,
    h_cur_ffn: Vec<f32>,
    h_moe_out: Vec<f32>,
    h_top_ids: [i32; 10],
    h_top_wts: [f32; 10],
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

impl<'ctx> HybridQwen4Engine<'ctx> {
    pub fn load(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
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

        let block_count = get_u("block_count", None)?; // 49
        let nextn_predict_layers = get_u("nextn_predict_layers", Some(1))?;
        let n_trunk = block_count.saturating_sub(nextn_predict_layers); // 48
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
            hc_norm: module.get_fn("hc_4stream_norm_sm120")?,
            hc_silu: module.get_fn("hc_4stream_silu_scale_sm120")?,
            hc_mix: module.get_fn("hc_4stream_mix_sm120")?,
            hc_combine: module.get_fn("hc_4stream_combine_sm120")?,
            gdn_rec: module.get_fn("gdn_recurrence_sm120")?,
            qsa_score: module.get_fn("qsa_score_blocks_sm120")?,
            qsa_mask: module.get_fn("qsa_build_eviction_mask_sm120")?,
            qsa_gqa: module.get_fn("qsa_sparse_gqa_sm120")?,
            moe_router: module.get_fn("moe_router_top10_sm120")?,
            rmsnorm: module.get_fn("rmsnorm_sm120")?,
            swiglu: module.get_fn("swiglu_mul_sm120")?,
            hc_bcast: module.get_fn("hc_broadcast_embd_sm120")?,
            ssm_conv: module.get_fn("ssm_conv1d_silu_sm120")?,
            split_q: module.get_fn("qwen4_split_q_gate_norm_rope_sm120")?,
            head_rope: module.get_fn("head_rmsnorm_partial_rope_sm120")?,
            kv_append: module.get_fn("kv_append_sm120")?,
            qsa_pool4: module.get_fn("qsa_pool4_norm_rope_sm120")?,
            attn_gate: module.get_fn("attn_sigmoid_gate_sm120")?,
            shexp_add: module.get_fn("shexp_sigmoid_add_sm120")?,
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

        // Upload PLE dense weights (`blk.1`), keeping 27.5 GiB `per_layer_token_embd.weight` mmap'd on host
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

        // Upload all 48 trunk layers' dense weights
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

        // Upload `blk.48` MTP dense weights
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
                kv_slot, // slot 12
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

        let hc_dim = hc_mult * n_embd;
        let qkv_dim = 2 * ssm_group_count * ssm_state_size + ssm_inner_size;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;

        let sc = Scratch {
            embd: ctx.alloc_zeroed(n_embd * 4)?,
            res_hc: ctx.alloc_zeroed(hc_dim * 4)?,
            hc_xn: ctx.alloc_zeroed(hc_dim * 4)?,
            hc_lo: ctx.alloc_zeroed(hc_low_rank * 4)?,
            hc_gate: ctx.alloc_zeroed(hc_dim * 4)?,
            cur: ctx.alloc_zeroed(n_embd * 4)?,
            inject: ctx.alloc_zeroed(hc_mult * 4)?,
            qkv: ctx.alloc_zeroed(qkv_dim * 4)?,
            conv_out: ctx.alloc_zeroed(qkv_dim * 4)?,
            z_gate: ctx.alloc_zeroed(ssm_inner_size * 4)?,
            alpha: ctx.alloc_zeroed(ssm_time_step_rank * 4)?,
            beta: ctx.alloc_zeroed(ssm_time_step_rank * 4)?,
            y_inner: ctx.alloc_zeroed(ssm_inner_size * 4)?,
            q_and_gate: ctx.alloc_zeroed(q_dim * 2 * 4)?,
            q: ctx.alloc_zeroed(q_dim * 4)?,
            attn_gate: ctx.alloc_zeroed(q_dim * 4)?,
            k: ctx.alloc_zeroed(kv_dim * 4)?,
            v: ctx.alloc_zeroed(kv_dim * 4)?,
            attn_out: ctx.alloc_zeroed(q_dim * 4)?,
            idx_k: ctx.alloc_zeroed(indexer_head_size * 4)?,
            idx_q: ctx.alloc_zeroed(indexer_n_head * indexer_head_size * 4)?,
            idx_scores: ctx.alloc_zeroed(MAX_QSA_BLOCKS * 4)?,
            allow_mask: ctx.alloc_zeroed(MAX_SEQ_LEN)?,
            layer_out: ctx.alloc_zeroed(n_embd * 4)?,
            router_logits: ctx.alloc_zeroed(expert_count * 4)?,
            top_ids: ctx.alloc_zeroed(expert_used_count * 4)?,
            top_wts: ctx.alloc_zeroed(expert_used_count * 4)?,
            shexp_g: ctx.alloc_zeroed(n_ff_shexp * 4)?,
            shexp_u: ctx.alloc_zeroed(n_ff_shexp * 4)?,
            shexp_d: ctx.alloc_zeroed(n_embd * 4)?,
            moe_cpu: ctx.alloc_zeroed(n_embd * 4)?,
            ple_emb: ctx.alloc_zeroed(n_embd * 4)?,
            ple_key_raw: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_val_raw: ctx.alloc_zeroed(n_embd * 4)?,
            ple_key: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_query: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_gated: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_normed: ctx.alloc_zeroed(hc_dim * 4)?,
            logits: ctx.alloc_zeroed(vocab_size * 4)?,
            arg_vals: ctx.alloc_zeroed(256 * 4)?,
            arg_idxs: ctx.alloc_zeroed(256 * 4)?,
            arg_out_v: ctx.alloc_zeroed(4)?,
            arg_out_i: ctx.alloc_zeroed(4)?,
            mtp_enorm: ctx.alloc_zeroed(n_embd * 4)?,
            mtp_hnorm: ctx.alloc_zeroed(hc_dim * 4)?,
            mtp_eh_cat: ctx.alloc_zeroed(2 * n_embd * 4)?,
            mtp_res_hc: ctx.alloc_zeroed(hc_dim * 4)?,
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
            gguf,
            cfg,
            hc_mult,
            hc_low_rank,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            n_ssm_layers: ssm_slot,
            n_kv_layers: kv_slot,
            uploaded_weight_bytes: uploaded,
            token_embd_off,
            k,
            sc,
            ple,
            layers,
            output_hc,
            output_weight,
            mtp,
            moe_pool: MoeThreadPool::new(cpu_threads, expert_used_count, n_ff_exp),
            h_embd: vec![0.0f32; n_embd],
            h_ple_emb: vec![0.0f32; n_embd],
            h_cur_ffn: vec![0.0f32; n_embd],
            h_moe_out: vec![0.0f32; n_embd],
            h_top_ids: [0; 10],
            h_top_wts: [0.0; 10],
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

    fn lookup_token_embd(&mut self, token_id: u32) -> Result<(), String> {
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(format!("token_id {token_id} >= vocab {}", self.cfg.vocab_size));
        }
        let raw = self.gguf.raw_bytes();
        let row_bytes = (self.cfg.n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let off = self.token_embd_off + (token_id as usize) * row_bytes;
        let row_q8 = &raw[off..off + row_bytes];
        let nb = self.cfg.n_embd / Q8_0_BLOCK_ELEMS;
        for b in 0..nb {
            let bo = b * Q8_0_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([row_q8[bo], row_q8[bo + 1]]));
            let qs = &row_q8[bo + 2..bo + 34];
            for j in 0..32 {
                self.h_embd[b * 32 + j] = d * (qs[j] as i8 as f32);
            }
        }
        Ok(())
    }

    fn launch_gemv(
        &self,
        w: &GpuTensor<'ctx>,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let mut pw = w.buf.ptr;
        let mut px = x_ptr;
        let mut py = y_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let grid = [n_rows.div_ceil(4) as u32, 1, 1];
        let block = [128, 1, 1];

        if w.ggml_type == GgmlType::Q8_0 {
            let mut pb = 0u64;
            let mut args: [*mut c_void; 6] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            return self.ctx.launch(self.k.gemv_q8_0, grid, block, 0, &mut args);
        }

        let func = match w.ggml_type {
            GgmlType::Q4K => self.k.gemv_q4_k,
            GgmlType::Q5_0 => self.k.gemv_q5_0,
            GgmlType::Q5_1 => self.k.gemv_q5_1,
            GgmlType::Q5K => self.k.gemv_q5_k,
            GgmlType::Q6K => self.k.gemv_q6_k,
            GgmlType::Iq4Nl => self.k.gemv_iq4_nl,
            GgmlType::Bf16 => self.k.gemv_bf16,
            GgmlType::F32 => self.k.gemv_f32,
            other => return Err(format!("unsupported GPU GEMV format {other:?}")),
        };
        let mut args: [*mut c_void; 5] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch(func, grid, block, 0, &mut args)
    }

    fn launch_hc_mix(&self, res_hc_ptr: CUdeviceptr, hc: &GpuHcMixer<'ctx>) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;

        // 1. Grouped RMSNorm across 4 streams
        {
            let mut px = res_hc_ptr;
            let mut pw = hc.norm.ptr;
            let mut po = self.sc.hc_xn.ptr;
            let mut ne = n_embd as i32;
            let mut eps = self.cfg.rms_eps;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch(self.k.hc_norm, [mult as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        // 2. hc_down: [320 × 10240]
        self.launch_gemv(&hc.down, self.sc.hc_xn.ptr, self.sc.hc_lo.ptr, self.hc_low_rank, hc_dim)?;
        // 3. silu(lo * 1/hc)
        {
            let mut plo = self.sc.hc_lo.ptr;
            let mut n = self.hc_low_rank as i32;
            let mut inv_hc = 1.0f32 / (mult as f32);
            let mut a: [*mut c_void; 3] = [
                &mut plo as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            self.ctx.launch(
                self.k.hc_silu,
                [self.hc_low_rank.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut a,
            )?;
        }
        // 4. hc_up: [10240 × 320]
        self.launch_gemv(&hc.up, self.sc.hc_lo.ptr, self.sc.hc_gate.ptr, hc_dim, self.hc_low_rank)?;
        // 5. Collapse 4 streams -> cur[2560]
        {
            let mut pxn = self.sc.hc_xn.ptr;
            let mut pg = self.sc.hc_gate.ptr;
            let mut pm = self.sc.cur.ptr;
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut a: [*mut c_void; 5] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch(
                self.k.hc_mix,
                [n_embd.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut a,
            )?;
        }
        // 6. Optional inject: [4 × 10240]
        if let Some(ref inj) = hc.inject {
            self.launch_gemv(inj, self.sc.hc_xn.ptr, self.sc.inject.ptr, mult, hc_dim)?;
        }
        Ok(())
    }

    fn launch_hc_combine(&self, res_hc_ptr: CUdeviceptr, block_out_ptr: CUdeviceptr) -> Result<(), String> {
        let mut pr = res_hc_ptr;
        let mut pb = block_out_ptr;
        let mut pi = self.sc.inject.ptr;
        let mut ne = self.cfg.n_embd as i32;
        let mut hm = self.hc_mult as i32;
        let mut a: [*mut c_void; 5] = [
            &mut pr as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut hm as *mut _ as *mut c_void,
        ];
        self.ctx.launch(
            self.k.hc_combine,
            [self.cfg.n_embd.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn run_ple_gpu(
        &mut self,
        token_id: u32,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let Some(ref ple) = self.ple else {
            return Ok(());
        };
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let hc_dim = n_embd * hc;

        // 1. Gather 16 IQ4_NL rows (1,440 bytes total) from zero-copy mmap host table
        let mut ctx_toks = [ple.eos_token_id as u64; 8];
        ctx_toks[0] = token_id as u64;
        let mut cut = false;
        let hist_len = branch.token_history.len();
        for s in 1..ple.ngram_size {
            if !cut && hist_len >= s {
                let prev_t = branch.token_history[hist_len - s];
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
                    &mut self.h_ple_emb[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                );
            }
        }
        self.ctx.copy_htod_f32(&self.sc.ple_emb, &self.h_ple_emb)?;

        // 2. GPU PLE projections + norms + signed-sqrt gate + dilated conv1d + residual add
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
            self.ctx.launch(self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut px = self.sc.res_hc.ptr;
            let mut pw = ple.ple_norm_query.ptr;
            let mut po = self.sc.ple_query.ptr;
            let mut a: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.ctx.launch(self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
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
            self.ctx.launch(self.k.ple_gate, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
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
            self.ctx.launch(self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        let mut p_conv = pool.ensure_mutable(self.ctx, &mut branch.ple_conv_slab)?;
        let mut pg = self.sc.ple_gated.ptr;
        let mut pn = self.sc.ple_normed.ptr;
        let mut pw = ple.ple_conv1d.ptr;
        let mut pr = self.sc.res_hc.ptr;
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
        self.ctx.launch(self.k.ple_conv, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)
    }

    fn run_ssm_gpu(
        &self,
        ssm_slot: usize,
        w: &GpuSsmWeights<'ctx>,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;

        self.launch_gemv(&w.attn_qkv, self.sc.cur.ptr, self.sc.qkv.ptr, qkv_dim, c.n_embd)?;
        self.launch_gemv(&w.attn_gate, self.sc.cur.ptr, self.sc.z_gate.ptr, c.ssm_inner_size, c.n_embd)?;
        self.launch_gemv(&w.ssm_alpha, self.sc.cur.ptr, self.sc.alpha.ptr, c.ssm_time_step_rank, c.n_embd)?;
        self.launch_gemv(&w.ssm_beta, self.sc.cur.ptr, self.sc.beta.ptr, c.ssm_time_step_rank, c.n_embd)?;

        // CoW mutable guard on SSM conv & state slabs
        let mut p_conv_buf = pool.ensure_mutable(self.ctx, &mut branch.ssm_conv_slabs[ssm_slot])?;
        let mut p_state = pool.ensure_mutable(self.ctx, &mut branch.ssm_state_slabs[ssm_slot])?;

        {
            let mut pqkv = self.sc.qkv.ptr;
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
            self.ctx.launch(self.k.ssm_conv, [qkv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        // Note: `gdn_recurrence_sm120` computes exact `build_gdn_l2_norm` on Q & K internally.
        {
            let qk_bytes = (c.ssm_group_count * c.ssm_state_size * 4) as u64;
            let mut pq = self.sc.conv_out.ptr;
            let mut pk = self.sc.conv_out.ptr + qk_bytes;
            let mut pv = self.sc.conv_out.ptr + 2 * qk_bytes;
            let mut pz = self.sc.z_gate.ptr;
            let mut pa = self.sc.alpha.ptr;
            let mut pb = self.sc.beta.ptr;
            let mut psa = w.ssm_a.ptr;
            let mut pdt = w.ssm_dt_bias.ptr;
            let mut psn = w.ssm_norm.ptr;
            let mut py = self.sc.y_inner.ptr;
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
            self.ctx.launch(
                self.k.gdn_rec,
                [c.ssm_time_step_rank as u32, 1, 1],
                [c.ssm_state_size as u32, 1, 1],
                0,
                &mut a,
            )?;
        }
        self.launch_gemv(&w.ssm_out, self.sc.y_inner.ptr, self.sc.layer_out.ptr, c.n_embd, c.ssm_inner_size)
    }

    fn run_full_attn_gpu(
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
        let seq_len = kv_write_pos + 1;
        if seq_len > MAX_SEQ_LEN {
            return Err(format!("seq_len {seq_len} exceeds MAX_SEQ_LEN {MAX_SEQ_LEN}"));
        }

        // 1. Optional QSA sparse indexer mask
        let mut p_mask = 0u64;
        if w.compress_ratio > 0 {
            let idx_dim = self.indexer_head_size;
            let n_idx_h = self.indexer_n_head;
            let kpool = w.compress_ratio;
            self.launch_gemv(&w.indexer_k_proj, self.sc.cur.ptr, self.sc.idx_k.ptr, idx_dim, c.n_embd)?;
            let mut p_raw_k = pool.ensure_mutable(self.ctx, &mut branch.idx_raw_k_slabs[kv_slot])?;
            let mut p_pool_k = pool.ensure_mutable(self.ctx, &mut branch.idx_pooled_k_slabs[kv_slot])?;
            {
                let mut pk = self.sc.idx_k.ptr;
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
                self.ctx.launch(self.k.qsa_pool4, [1, 1, 1], [idx_dim as u32, 1, 1], 0, &mut a)?;
            }

            let n_pool = seq_len / kpool;
            if seq_len > self.indexer_top_k && n_pool > 0 {
                // Only compute sparse eviction mask when sequence exceeds top-K budget!
                self.launch_gemv(&w.indexer_q_proj, self.sc.cur.ptr, self.sc.idx_q.ptr, n_idx_h * idx_dim, c.n_embd)?;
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
                    self.ctx.launch(self.k.head_rope, [n_idx_h as u32, 1, 1], [idx_dim as u32, 1, 1], 0, &mut a)?;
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
                    self.ctx.launch(self.k.qsa_score, [n_pool.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a)?;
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
                    self.ctx.launch(self.k.qsa_mask, [n_pool.div_ceil(256).max(1) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
                }
                p_mask = self.sc.allow_mask.ptr;
            }
        }

        // 2. Q/Gate, K, V projections
        self.launch_gemv(&w.attn_q, self.sc.cur.ptr, self.sc.q_and_gate.ptr, q_dim * 2, c.n_embd)?;
        self.launch_gemv(&w.attn_k, self.sc.cur.ptr, self.sc.k.ptr, kv_dim, c.n_embd)?;
        self.launch_gemv(&w.attn_v, self.sc.cur.ptr, self.sc.v.ptr, kv_dim, c.n_embd)?;

        // 3. Split Q/Gate + Q/K RMSNorm + Partial NeoX RoPE
        {
            let mut pqg = self.sc.q_and_gate.ptr;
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
            self.ctx.launch(self.k.split_q, [c.n_head as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
        }
        {
            let mut pk = self.sc.k.ptr;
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
            self.ctx.launch(self.k.head_rope, [c.n_head_kv as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
        }

        // 4. CoW KV Append + Sparse/Causal GQA + Sigmoid Gate + Output Proj
        let mut p_kc = pool.ensure_mutable(self.ctx, &mut branch.kv_k_slabs[kv_slot])?;
        let mut p_vc = pool.ensure_mutable(self.ctx, &mut branch.kv_v_slabs[kv_slot])?;
        {
            let mut pk = self.sc.k.ptr;
            let mut pv = self.sc.v.ptr;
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
            self.ctx.launch(self.k.kv_append, [kv_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut pq = self.sc.q.ptr;
            let mut po = self.sc.attn_out.ptr;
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
            self.ctx.launch(self.k.qsa_gqa, [c.n_head as u32, 1, 1], [c.head_dim as u32, 1, 1], 0, &mut a)?;
        }
        {
            let mut po = self.sc.attn_out.ptr;
            let mut pg = self.sc.attn_gate.ptr;
            let mut n = q_dim as i32;
            let mut a: [*mut c_void; 3] = [
                &mut po as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch(self.k.attn_gate, [q_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv(&w.attn_output, self.sc.attn_out.ptr, self.sc.layer_out.ptr, c.n_embd, q_dim)
    }

    /// Hybrid GPU Router + Async GPU Shared-Expert + Parallel 16-Thread AVX-512 Top-10 CPU MoE.
    fn run_hybrid_moe(
        &mut self,
        moe_idx: usize,
        is_mtp: bool,
        gpu_ms: &mut f64,
        cpu_ms: &mut f64,
        pcie_ms: &mut f64,
    ) -> Result<(), String> {
        let moe = if is_mtp {
            &self.mtp.block.moe
        } else {
            &self.layers[moe_idx].moe
        };
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let n_sh = self.cfg.n_ff_shexp;
        let top_k = self.cfg.expert_used_count;

        let t_g0 = Instant::now();
        // 1. GPU 512-expert router GEMV + Softmax Top-10
        self.launch_gemv(&moe.gate_inp, self.sc.cur.ptr, self.sc.router_logits.ptr, n_exp, n_embd)?;
        {
            let mut prl = self.sc.router_logits.ptr;
            let mut pti = self.sc.top_ids.ptr;
            let mut ptw = self.sc.top_wts.ptr;
            let mut ne = n_exp as i32;
            let mut tk = top_k as i32;
            let mut a: [*mut c_void; 5] = [
                &mut prl as *mut _ as *mut c_void,
                &mut pti as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            self.ctx.launch(self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        *gpu_ms += t_g0.elapsed().as_secs_f64() * 1000.0;

        // 2. Download `cur_ffn` (10 KiB) + `top_ids` (40 B) + `top_wts` (40 B)
        let t_p0 = Instant::now();
        self.ctx.copy_dtoh_f32(&self.sc.cur, &mut self.h_cur_ffn)?;
        self.ctx.copy_dtoh_i32(&self.sc.top_ids, &mut self.h_top_ids)?;
        self.ctx.copy_dtoh_f32(&self.sc.top_wts, &mut self.h_top_wts)?;
        *pcie_ms += t_p0.elapsed().as_secs_f64() * 1000.0;

        // 3. Launch GPU Shared Expert asynchronously BEFORE running 16-thread CPU Top-10 MoE!
        let t_g1 = Instant::now();
        self.launch_gemv(&moe.shexp_gate, self.sc.cur.ptr, self.sc.shexp_g.ptr, n_sh, n_embd)?;
        self.launch_gemv(&moe.shexp_up, self.sc.cur.ptr, self.sc.shexp_u.ptr, n_sh, n_embd)?;
        {
            let mut pg = self.sc.shexp_g.ptr;
            let mut pu = self.sc.shexp_u.ptr;
            let mut n = n_sh as i32;
            let mut a: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            self.ctx.launch(self.k.swiglu, [n_sh.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.launch_gemv(&moe.shexp_down, self.sc.shexp_g.ptr, self.sc.shexp_d.ptr, n_embd, n_sh)?;
        *gpu_ms += t_g1.elapsed().as_secs_f64() * 1000.0;

        // 4. Evaluate ONLY the 10 active MoE experts in parallel across 16 persistent AVX-512 threads
        let t_c0 = Instant::now();
        let g_view = moe.gate_exps;
        let u_view = moe.up_exps;
        let d_view = moe.down_exps;
        let shexp_gi_ptr = moe.shexp_gate_inp.ptr;
        let raw = self.gguf.raw_bytes();
        self.moe_pool.eval_top_k(
            &self.h_cur_ffn,
            &self.h_top_ids,
            &self.h_top_wts,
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
            &mut self.h_moe_out,
        );
        *cpu_ms += t_c0.elapsed().as_secs_f64() * 1000.0;

        // Track touched expert pages for conditional RSS eviction under 16 GiB cap
        let g_eb = n_ff * g_view.row_bytes;
        let u_eb = n_ff * u_view.row_bytes;
        let d_eb = n_embd * d_view.row_bytes;
        for &ei in &self.h_top_ids {
            let e = ei as usize;
            self.touched_moe_ranges.push((g_view.off + e * g_eb, g_eb));
            self.touched_moe_ranges.push((u_view.off + e * u_eb, u_eb));
            self.touched_moe_ranges.push((d_view.off + e * d_eb, d_eb));
        }

        // 5. Upload `moe_cpu_out` (10 KiB) -> GPU `shexp_sigmoid_add_sm120`
        let t_p1 = Instant::now();
        self.ctx.copy_htod_f32(&self.sc.moe_cpu, &self.h_moe_out)?;
        *pcie_ms += t_p1.elapsed().as_secs_f64() * 1000.0;

        let t_g2 = Instant::now();
        let mut pgi = shexp_gi_ptr;
        let mut pcur = self.sc.cur.ptr;
        let mut psh = self.sc.shexp_d.ptr;
        let mut pmc = self.sc.moe_cpu.ptr;
        let mut pout = self.sc.layer_out.ptr;
        let mut ne = n_embd as i32;
        let mut a: [*mut c_void; 6] = [
            &mut pgi as *mut _ as *mut c_void,
            &mut pcur as *mut _ as *mut c_void,
            &mut psh as *mut _ as *mut c_void,
            &mut pmc as *mut _ as *mut c_void,
            &mut pout as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
        ];
        self.ctx.launch(self.k.shexp_add, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        *gpu_ms += t_g2.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn maybe_evict_cold_moe_pages(&mut self) -> f64 {
        let rss = current_vm_rss_mib();
        if rss > 9_500.0 && !self.touched_moe_ranges.is_empty() {
            for &(off, len) in &self.touched_moe_ranges {
                self.gguf.evict_range(off, len);
            }
            self.touched_moe_ranges.clear();
        }
        rss
    }

    fn launch_argmax_gpu(&self) -> Result<(u32, f32), String> {
        let mut pl = self.sc.logits.ptr;
        let mut pv = self.sc.arg_vals.ptr;
        let mut pi = self.sc.arg_idxs.ptr;
        let mut n = self.cfg.vocab_size as i32;
        let mut a1: [*mut c_void; 4] = [
            &mut pl as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        self.ctx.launch(self.k.argmax1, [256, 1, 1], [256, 1, 1], 0, &mut a1)?;

        let mut pov = self.sc.arg_out_v.ptr;
        let mut poi = self.sc.arg_out_i.ptr;
        let mut nb = 256i32;
        let mut a2: [*mut c_void; 5] = [
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut pov as *mut _ as *mut c_void,
            &mut poi as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
        ];
        self.ctx.launch(self.k.argmax2, [1, 1, 1], [256, 1, 1], 0, &mut a2)?;

        let mut out_v = [0.0f32; 1];
        let mut out_i = [0i32; 1];
        self.ctx.copy_dtoh_f32(&self.sc.arg_out_v, &mut out_v)?;
        self.ctx.copy_dtoh_i32(&self.sc.arg_out_i, &mut out_i)?;
        Ok((out_i[0] as u32, out_v[0]))
    }

    /// Execute one token through ALL `48` trunk layers (`36×SSM + 12×KV` + `blk.1` PLE) and
    /// optionally compute the `248,320`-vocab LM head (`res_hc` remains in VRAM for `blk.48` MTP!).
    pub fn forward_trunk_token(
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

        let mut gpu_ms = 0.0f64;
        let mut cpu_ms = 0.0f64;
        let mut pcie_ms = 0.0f64;

        // 1. Lookup token_embd -> upload (10 KiB) -> broadcast to 4 HC streams in VRAM
        self.lookup_token_embd(token_id)?;
        let t_p0 = Instant::now();
        self.ctx.copy_htod_f32(&self.sc.embd, &self.h_embd)?;
        pcie_ms += t_p0.elapsed().as_secs_f64() * 1000.0;

        let t_g0 = Instant::now();
        {
            let mut pe = self.sc.embd.ptr;
            let mut pr = self.sc.res_hc.ptr;
            let mut ne = n_embd as i32;
            let mut hm = self.hc_mult as i32;
            let mut a: [*mut c_void; 4] = [
                &mut pe as *mut _ as *mut c_void,
                &mut pr as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            self.ctx.launch(self.k.hc_bcast, [hc_dim.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        gpu_ms += t_g0.elapsed().as_secs_f64() * 1000.0;

        let n_layers = self.layers.len();
        let ple_layer_idx = self.ple.as_ref().map(|p| p.layer_idx);
        let mut peak_rss = current_vm_rss_mib();

        for il in 0..n_layers {
            if ple_layer_idx == Some(il) {
                let t_gp = Instant::now();
                self.run_ple_gpu(token_id, pool, branch)?;
                gpu_ms += t_gp.elapsed().as_secs_f64() * 1000.0;
            }

            let t_ga = Instant::now();
            self.launch_hc_mix(self.sc.res_hc.ptr, &self.layers[il].hc_attn)?;
            match &self.layers[il].mixer {
                GpuMixer::Ssm { ssm_slot, w } => {
                    self.run_ssm_gpu(*ssm_slot, w, pool, branch)?;
                }
                GpuMixer::FullAttn { kv_slot, w } => {
                    self.run_full_attn_gpu(*kv_slot, w, pos, pos, pool, branch)?;
                }
            }
            self.launch_hc_combine(self.sc.res_hc.ptr, self.sc.layer_out.ptr)?;
            self.launch_hc_mix(self.sc.res_hc.ptr, &self.layers[il].hc_ffn)?;
            gpu_ms += t_ga.elapsed().as_secs_f64() * 1000.0;

            self.run_hybrid_moe(il, false, &mut gpu_ms, &mut cpu_ms, &mut pcie_ms)?;

            let t_gc = Instant::now();
            self.launch_hc_combine(self.sc.res_hc.ptr, self.sc.layer_out.ptr)?;
            gpu_ms += t_gc.elapsed().as_secs_f64() * 1000.0;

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
            self.launch_hc_mix(self.sc.res_hc.ptr, &self.output_hc)?;
            self.launch_gemv(
                &self.output_weight,
                self.sc.cur.ptr,
                self.sc.logits.ptr,
                self.cfg.vocab_size,
                n_embd,
            )?;
            let (tok, _val) = self.launch_argmax_gpu()?;
            gpu_ms += t_lm.elapsed().as_secs_f64() * 1000.0;
            next_token = tok;

            if download_full_logits {
                let t_dl = Instant::now();
                let mut lvec = vec![0.0f32; self.cfg.vocab_size];
                self.ctx.copy_dtoh_f32(&self.sc.logits, &mut lvec)?;
                pcie_ms += t_dl.elapsed().as_secs_f64() * 1000.0;
                logits = Some(lvec);
            }
        } else {
            self.ctx.sync()?;
        }

        peak_rss = peak_rss.max(self.maybe_evict_cold_moe_pages());
        Ok(StepTelemetry {
            next_token,
            gpu_dense_ms: gpu_ms,
            cpu_moe_ms: cpu_ms,
            pcie_sync_ms: pcie_ms,
            total_ms: t_tot.elapsed().as_secs_f64() * 1000.0,
            peak_rss_mib: peak_rss,
            logits,
        })
    }

    /// Execute `blk.48` `MTP` Speculative Draft Head using the live GPU `res_hc` from the just-finished
    /// trunk forward pass and predicted `next_tok`, returning `draft_tok` (`t+2`).
    pub fn run_mtp_draft(
        &mut self,
        next_tok: u32,
        trunk_pos: usize,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &mut HybridCowBranch,
    ) -> Result<MtpDraftResult, String> {
        let t0 = Instant::now();
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let mut gpu_ms = 0.0f64;
        let mut cpu_ms = 0.0f64;
        let mut pcie_ms = 0.0f64;

        self.lookup_token_embd(next_tok)?;
        self.ctx.copy_htod_f32(&self.sc.embd, &self.h_embd)?;

        // 1. enorm(draft_embd) and hnorm(res_hc)
        {
            let mut px = self.sc.embd.ptr;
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
            self.ctx.launch(self.k.rmsnorm, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        {
            let mut px = self.sc.res_hc.ptr;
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
            self.ctx.launch(self.k.hc_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        // 2. eh_proj per stream c in 0..4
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
            self.ctx.launch(self.k.mtp_cat, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            let dst_ptr = self.sc.mtp_res_hc.ptr + (c * n_embd * 4) as u64;
            self.launch_gemv(&self.mtp.eh_proj, self.sc.mtp_eh_cat.ptr, dst_ptr, n_embd, 2 * n_embd)?;
        }

        // 3. blk.48 HC attn -> FullAttn (slot 12) -> HC combine -> HC FFN -> Hybrid MoE -> HC combine
        self.launch_hc_mix(self.sc.mtp_res_hc.ptr, &self.mtp.block.hc_attn)?;
        let mtp_kv_pos = branch.mtp_kv_len;
        match &self.mtp.block.mixer {
            GpuMixer::FullAttn { kv_slot, w } => {
                self.run_full_attn_gpu(*kv_slot, w, trunk_pos, mtp_kv_pos, pool, branch)?;
            }
            _ => unreachable!(),
        }
        branch.mtp_kv_len += 1;
        self.launch_hc_combine(self.sc.mtp_res_hc.ptr, self.sc.layer_out.ptr)?;
        self.launch_hc_mix(self.sc.mtp_res_hc.ptr, &self.mtp.block.hc_ffn)?;
        self.run_hybrid_moe(0, true, &mut gpu_ms, &mut cpu_ms, &mut pcie_ms)?;
        self.launch_hc_combine(self.sc.mtp_res_hc.ptr, self.sc.layer_out.ptr)?;

        // 4. Final output HC + 248,320-vocab LM head + GPU argmax
        self.launch_hc_mix(self.sc.mtp_res_hc.ptr, &self.output_hc)?;
        self.launch_gemv(
            &self.output_weight,
            self.sc.cur.ptr,
            self.sc.logits.ptr,
            self.cfg.vocab_size,
            n_embd,
        )?;
        let (draft_token, _draft_logit) = self.launch_argmax_gpu()?;
        Ok(MtpDraftResult {
            draft_token,
            mtp_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
