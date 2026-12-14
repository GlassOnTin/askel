//! V15 Accelerated Full `48`-Layer `125B` `Qwen3.8-Flash-Next` Hybrid Engine:
//! - GPU-Resident `HotExpertCache` `98 KiB` Slot Lookup Table + Fused 2D-Grid Indirect `sm_120` MoE
//!   (all `10` cached experts executed in `2` GPU launches across `1,600` CTAs / `170` SMs!)
//! - Zero-Bubble `CudaEvent` Miss-Flag Sync (`4 bytes` pinned DMA; zero CPU bounce on 100% cache hit!)
//! - Zero-Penalty `K=2` `MTP` Rejection Reuse (preserves exact post-`tok_0` `O(1)` CoW branch inside `K=2`
//!   so `REJECT` commits `tok_0` directly with ZERO `K=1` re-execution!)

use std::ffi::c_void;
use std::sync::Arc;

use askel_runtime::gguf::{GgmlType, GgufFile, GgufValue};
use askel_runtime::quant_k::row_byte_stride;
use askel_runtime::qwen4_block::Qwen4Config;

use crate::cuda_driver::{
    CUdeviceptr, CudaContext, CudaEvent, CudaGraphExec, CudaModule, CudaStream,
};
use crate::hot_cache::{
    compute_dynamic_cache_slots, compute_stage_slot_stride, plan_prewarm_layers_for_experts,
    GpuHotExpertCache, EXPERTS_PER_LAYER, HOT_CACHE_VRAM_MARGIN_BYTES, MAX_CACHE_LAYERS,
};
pub(crate) use crate::kernels::*;
pub use crate::kernels::{
    Blk47CapturedStep, Blk47LoraWeights, Blk47WeightRefs, K2StepTelemetry, MtpDraftResult,
    StepTelemetry,
};
use crate::kv_block_planner::GlobalKvPlanner;
use crate::moe_pool::MoeThreadPool;
use crate::paged_kv::{NATIVE_MAX_CTX, NATIVE_MAX_PAGES, QSA_POOL_RATIO, QSA_TOP_K_BLOCKS};
use crate::qwen4_loader::{
    dequant_table_row, discover_ple_companion_gguf, upload_f32_tensor, upload_gpu_tensor,
    upload_hc_mixer, upload_ssm_alpha_and_beta, upload_ssm_qkv_and_gate,
};
pub use crate::state_tree::{
    load_parked_from_nvme, save_parked_to_nvme, CowStateApi, GpuSlabId, GpuSlabPool,
    HybridCowBranch, NvmeSnapshotMeta, ParkedHybridState, ParkedKvPage, ParkedStageState,
    SnapshotError, NVME_SNAPSHOT_MAGIC, NVME_SNAPSHOT_VERSION,
};

pub(crate) const Q8_0_BLOCK_ELEMS: usize = 32;
pub(crate) const Q8_0_BLOCK_BYTES: usize = 34;
pub(crate) const Q8_1_BLOCK_BYTES: usize = 40;
pub(crate) const IQ4_NL_BLOCK_ELEMS: usize = 32;
pub(crate) const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const MAX_SEQ_LEN: usize = NATIVE_MAX_CTX;
pub const MAX_QSA_BLOCKS: usize = MAX_SEQ_LEN / QSA_POOL_RATIO;
pub const MAX_PREFILL_BATCH: usize = 1024;
pub(crate) const SPLIT_KV_STRIPES: usize = 8;

// Static `cuGraphExec` indirect slab pointer table layout (`137 <= 144` u64s, supporting 48 trunk + MTP).
pub(crate) const MAX_GRAPH_SLABS: usize = 144;
pub(crate) const PLE_PTR_IDX: usize = 0;
pub(crate) const SSM_CONV_PTR_BASE: usize = 1; // up to 36 SSM layers: 1..37
pub(crate) const SSM_STATE_PTR_BASE: usize = 37; // up to 36 SSM layers: 37..73
pub(crate) const KV_K_PTR_BASE: usize = 73; // up to 16 KV layers (trunk + MTP): 73..89
pub(crate) const KV_V_PTR_BASE: usize = 89; // up to 16 KV layers (trunk + MTP): 89..105
pub(crate) const IDX_RAW_PTR_BASE: usize = 105; // up to 16 KV layers (trunk + MTP): 105..121
pub(crate) const IDX_POOL_PTR_BASE: usize = 121; // up to 16 KV layers (trunk + MTP): 121..137

/// Partition `n_trunk` transformer layers evenly across `n_stages` pipeline GPUs.
/// Remainder layers are placed on the trailing stages (e.g., `40` across `3` -> `13/13/14`;
/// `48` across `3` -> `16/16/16`; `40` across `2` -> `20/20`; `48` across `2` -> `24/24`).
pub fn partition_layers(n_trunk: usize, n_stages: usize) -> Vec<(usize, usize)> {
    assert!(n_stages > 0, "n_stages must be > 0");
    let base = n_trunk / n_stages;
    let rem = n_trunk % n_stages;
    let mut out = Vec::with_capacity(n_stages);
    let mut cur = 0usize;
    for i in 0..n_stages {
        let len = base + usize::from(i >= n_stages - rem);
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

/// Resolve the GGUF metadata architecture prefix (`qwen4` or `qwen4exp`).
pub fn gguf_arch_prefix(gguf: &GgufFile) -> &str {
    gguf.metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .unwrap_or("qwen4exp")
}

/// Read an architecture-scoped `u64` metadata value, checking `{arch}.{key}` then `qwen4exp.{key}`.
pub fn gguf_get_arch_u64(gguf: &GgufFile, key: &str) -> Option<u64> {
    let arch = gguf_arch_prefix(gguf);
    gguf.metadata
        .get(&format!("{arch}.{key}"))
        .and_then(GgufValue::as_u64)
        .or_else(|| {
            if arch != "qwen4exp" {
                gguf.metadata
                    .get(&format!("qwen4exp.{key}"))
                    .and_then(GgufValue::as_u64)
            } else {
                None
            }
        })
}

/// Determine the trunk layer count (`block_count - nextn_predict_layers`) from GGUF metadata,
/// supporting both `Qwen3.8-Flash-Next` (`qwen4exp`, `49 - 1 = 48`) and official `Qwen4` (`40`, `48`, etc.).
pub fn gguf_trunk_layer_count(gguf: &GgufFile) -> Result<usize, String> {
    let block_count = gguf_get_arch_u64(gguf, "block_count")
        .ok_or("missing block_count in GGUF metadata")? as usize;
    let nextn = match gguf_get_arch_u64(gguf, "nextn_predict_layers") {
        Some(v) => v as usize,
        None => {
            if block_count > 0
                && gguf
                    .tensor_bytes(&format!("blk.{}.nextn.eh_proj.weight", block_count - 1))
                    .is_ok()
            {
                1
            } else {
                0
            }
        }
    };
    Ok(block_count.saturating_sub(nextn))
}

pub struct HybridQwen4V17Engine<'ctx> {
    pub ctx: &'ctx CudaContext,
    pub stream: CudaStream<'ctx>,
    pub(crate) ev_lookup: CudaEvent<'ctx>,
    pub gguf: Arc<GgufFile>,
    pub cfg: Qwen4Config,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub layer_start: usize,
    #[allow(dead_code)]
    pub layer_end: usize,
    pub has_lm_and_mtp: bool,
    pub n_ssm_layers: usize,
    pub n_kv_layers: usize,
    pub hot_cache: GpuHotExpertCache<'ctx>,
    pub fast_path_commits: u64,
    pub fast_path_rollbacks: u64,
    pub graph_captures: u64,
    pub graph_replays: u64,
    pub graph_rollbacks: u64,
    pub(crate) graph_k1_nolm: Option<CudaGraphExec<'ctx>>,
    pub(crate) graph_k1_lm: Option<CudaGraphExec<'ctx>>,
    pub(crate) graph_k2_nolm: Option<CudaGraphExec<'ctx>>,
    pub(crate) graph_k2_lm: Option<CudaGraphExec<'ctx>>,
    pub(crate) graph_mtp: [Option<CudaGraphExec<'ctx>>; 2],
    pub(crate) token_embd_off: usize,
    pub(crate) token_embd_type: GgmlType,
    pub(crate) token_embd_row_bytes: usize,
    pub(crate) k: Kernels,
    pub(crate) sc: Scratch<'ctx>,
    pub(crate) pin: PinnedBounce<'ctx>,
    pub(crate) ple: Option<HybridPle<'ctx>>,
    pub(crate) layers: Vec<HybridLayer<'ctx>>,
    pub(crate) output_hc: Option<GpuHcMixer<'ctx>>,
    pub(crate) output_weight: Option<GpuTensor<'ctx>>,
    pub(crate) mtp: Option<HybridMtp<'ctx>>,
    pub(crate) moe_pool: MoeThreadPool,
    pub(crate) touched_moe_ranges: Vec<(usize, usize)>,
    pub promote_on_miss: bool,
    /// Optional YaRN RoPE scale (`1.0` for native `262,144`-token context).
    pub yarn_scale: f32,
    /// Total QSA blocks evicted by live Top-2048 sparse selection (`seq_len > 2,048`).
    pub qsa_evicted_blocks_total: u64,
    /// Number of attention steps where live QSA Top-2048 sparse eviction was active.
    pub qsa_sparse_steps: u64,
    /// On USB4/TB5 GPUs (`threshold > 0`), evaluate misses on AVX-512 CPU (`10 KiB` H2D)
    /// and defer promotion until hit count `>= usb4_promote_threshold`, eliminating `5.5 ms/expert` stalls!
    pub usb4_promote_threshold: u16,
    pub(crate) usb4_miss_counts: Vec<u16>,
    pub(crate) pending_usb4_promotions: Vec<(u16, u16)>,
    pub last_k2_misses: u64,
    pub vision: Option<Arc<crate::mmproj::Qwen3VlVisionEncoder>>,
    /// Per-GPU live GDDR7 KV page-pair budget (`1` pair = `32 KiB` FP16 K+V). `usize::MAX` = unlimited.
    pub kv_vram_page_budget: usize,
    /// Total K+V page slabs spilled from GDDR7 to host DDR5 (`PagedKvSlot::SpilledHost`).
    pub kv_pages_spilled_to_ddr5: u64,
    /// Total K+V page slabs hydrated back from host DDR5 into GDDR7 on demand.
    pub kv_pages_hydrated_from_ddr5: u64,
    pub(crate) kv_access_clock: u64,
    /// V72: optional global KV block planner (MFlashKV-inspired NVMe tier).
    /// `Some` routes decode/prefill tiering through the planner (global
    /// cross-branch LRU + NVMe blocks) and disables the static `CUgraphExec`
    /// fast path (CPU-orchestrated path only). Callers must register every
    /// branch with the planner and attach an `NvmeTierCtx` to it.
    pub(crate) kv_planner: Option<Arc<GlobalKvPlanner>>,
    /// V35: enable `Q8_1` + `__dp4a` `MMVQ` decode kernels (`true` by default; `ASKEL_DISABLE_MMVQ=1` disables).
    pub use_mmvq: bool,
    /// V35: enable `Q8_1` + Blackwell INT8 Tensor Core `MMQ` & expert-grouped MoE prefill (`true` by default).
    pub use_mmq: bool,
    /// V36: enable `170`-SM Split-KV Flash-Decode + fused sigmoid gate (`true` by default; `ASKEL_DISABLE_SPLIT_KV=1` disables).
    pub use_split_kv: bool,
    /// V36: enable Blackwell `HMMA` Tensor-Core FlashAttention-2 prefill (`true` by default; `ASKEL_DISABLE_FLASH_ATTN=1` disables).
    pub use_flash_attn: bool,
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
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

fn upload_moe<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    blk: usize,
    n_embd: usize,
    n_ff: usize,
) -> Result<HybridMoe<'ctx>, String> {
    let gate_exps = host_view(gguf, &format!("blk.{blk}.ffn_gate_exps.weight"), n_embd)?;
    let up_exps = host_view(gguf, &format!("blk.{blk}.ffn_up_exps.weight"), n_embd)?;
    let down_exps = host_view(gguf, &format!("blk.{blk}.ffn_down_exps.weight"), n_ff)?;
    let g_al = align256(n_ff * gate_exps.row_bytes);
    let u_al = align256(n_ff * up_exps.row_bytes);
    Ok(HybridMoe {
        gate_inp: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_gate_inp.weight"))?,
        shexp_gate_inp: upload_f32_tensor(
            ctx,
            gguf,
            &format!("blk.{blk}.ffn_gate_inp_shexp.weight"),
        )?,
        shexp_gate: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_gate_shexp.weight"))?,
        shexp_up: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_up_shexp.weight"))?,
        shexp_down: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_down_shexp.weight"))?,
        gate_exps,
        up_exps,
        down_exps,
        up_off_in_slot: g_al as u64,
        down_off_in_slot: (g_al + u_al) as u64,
    })
}

fn upload_dense_ffn<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    blk: usize,
    n_ff: usize,
) -> Result<GpuDenseFfn<'ctx>, String> {
    Ok(GpuDenseFfn {
        gate: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_gate.weight"))?,
        up: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_up.weight"))?,
        down: upload_gpu_tensor(ctx, gguf, &format!("blk.{blk}.ffn_down.weight"))?,
        n_ff,
    })
}

fn upload_ffn<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    blk: usize,
    n_embd: usize,
    expert_count: usize,
    n_ff_exp: usize,
    n_ff_dense: usize,
) -> Result<HybridFfn<'ctx>, String> {
    if expert_count == 0 {
        Ok(HybridFfn::Dense(upload_dense_ffn(ctx, gguf, blk, n_ff_dense)?))
    } else {
        Ok(HybridFfn::Moe(upload_moe(ctx, gguf, blk, n_embd, n_ff_exp)?))
    }
}

impl<'ctx> HybridQwen4V17Engine<'ctx> {
    pub fn load(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        hot_cache_slots: usize,
    ) -> Result<Self, String> {
        let n_trunk = gguf_trunk_layer_count(&gguf)?;
        Self::load_stage(ctx, module, gguf, cpu_threads, hot_cache_slots, 0, n_trunk, true)
    }

    pub fn load_stage(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        hot_cache_slots: usize,
        layer_start: usize,
        layer_end: usize,
        has_lm_and_mtp: bool,
    ) -> Result<Self, String> {
        ctx.set_current()?;
        let arch = gguf_arch_prefix(&gguf).to_string();
        let get_u = |k: &str, default: Option<usize>| -> Result<usize, String> {
            match gguf_get_arch_u64(&gguf, k) {
                Some(v) => Ok(v as usize),
                None => default.ok_or_else(|| format!("missing {arch}.{k}")),
            }
        };
        let get_f32 = |k: &str, default: f32| -> f32 {
            gguf.metadata
                .get(&format!("{arch}.{k}"))
                .and_then(GgufValue::as_f32)
                .or_else(|| {
                    gguf.metadata
                        .get(&format!("qwen4exp.{k}"))
                        .and_then(GgufValue::as_f32)
                })
                .unwrap_or(default)
        };
        let get_u64_arr = |k: &str| -> Result<Vec<u64>, String> {
            read_u64_meta_arr(&gguf, &format!("{arch}.{k}"))
                .or_else(|_| read_u64_meta_arr(&gguf, &format!("qwen4exp.{k}")))
        };

        let block_count = get_u("block_count", None)?;
        let nextn_predict_layers = match gguf_get_arch_u64(&gguf, "nextn_predict_layers") {
            Some(v) => v as usize,
            None => {
                if block_count > 0
                    && gguf
                        .tensor_bytes(&format!("blk.{}.nextn.eh_proj.weight", block_count - 1))
                        .is_ok()
                {
                    1
                } else {
                    0
                }
            }
        };
        let n_trunk = block_count.saturating_sub(nextn_predict_layers);
        let n_embd = get_u("embedding_length", None)?;
        let n_head = get_u("attention.head_count", None)?;
        let n_head_kv = get_u("attention.head_count_kv", None)?;
        let head_dim = get_u("attention.key_length", Some(256))?;
        let rope_dim = get_u("rope.dimension_count", Some(64))?;
        let expert_count = get_u("expert_count", Some(0))?;
        let expert_used_count = if expert_count == 0 {
            0
        } else {
            get_u("expert_used_count", Some(10))?
        };
        let n_ff_exp = get_u("expert_feed_forward_length", Some(640))?;
        let n_ff_shexp = get_u("expert_shared_feed_forward_length", Some(640))?;
        let n_ff_dense = get_u("feed_forward_length", Some(n_ff_shexp))?;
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
        let rope_freq_base = get_f32("rope.freq_base", 10_000_000.0) as f64;
        let rms_eps = get_f32("attention.layer_norm_rms_epsilon", 1e-6);
        let name = gguf
            .metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
            .unwrap_or("Qwen4")
            .to_string();
        let compress_ratios = get_u64_arr("attention.compress_ratios")
            .unwrap_or_else(|_| vec![0; block_count]);

        let (embd_info, embd_slice) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = *embd_info.dims.get(1).ok_or("token_embd missing vocab dim")? as usize;
        let token_embd_off = (embd_slice.as_ptr() as usize) - (gguf.raw_bytes().as_ptr() as usize);
        let token_embd_type = embd_info.ggml_type;
        let token_embd_row_bytes = row_byte_stride(token_embd_type, n_embd)?;
        let hc_dim = hc_mult * n_embd;
        let qkv_dim = 2 * ssm_group_count * ssm_state_size + ssm_inner_size;

        let stream = ctx.create_stream()?;
        let ev_lookup = ctx.create_event()?;
        let k = Kernels::load(module)?;

        let (output_hc, output_weight) = if has_lm_and_mtp {
            (
                Some(upload_hc_mixer(
                    ctx,
                    &gguf,
                    "output_hc_norm.weight",
                    "output_hc_down.weight",
                    "output_hc_up.weight",
                    None,
                    hc_dim,
                    hc_low_rank,
                    hc_mult,
                )?),
                Some(upload_gpu_tensor(ctx, &gguf, "output.weight")?),
            )
        } else {
            (None, None)
        };

        let ple = if let Ok(ple_layers) = get_u64_arr("ple.layers") {
            if let Some(&il_u64) = ple_layers.first() {
                let il = il_u64 as usize;
                if layer_start <= il && il < layer_end {
                    let ngram_size = get_u("ple.ngram_size", Some(3))?;
                    let heads_per_ngram = get_u("ple.heads_per_ngram", Some(8))?;
                    let head_dim_ple = get_u("embedding_length_per_layer_input", Some(160))?;
                    let conv_kernel = get_u("ple.conv_kernel", Some(4))?;
                    let eos_token_id = get_u("ple.eos_token_id", Some(248044))? as u32;
                    let multipliers = get_u64_arr("ple.layer_multipliers")?;
                    let head_offsets = get_u64_arr("ple.head_offsets")?;
                    let head_vocab_sizes = get_u64_arr("ple.head_vocab_sizes")?;
                    let table_gguf = discover_ple_companion_gguf(&gguf, None)?
                        .ok_or_else(|| {
                            "missing per_layer_token_embd.weight in GGUF and no sibling shard-2 or ASKEL_PLE found".to_string()
                        })?;
                    let (t_info, t_sl) = table_gguf.tensor_bytes("per_layer_token_embd.weight")?;
                    let table_off =
                        (t_sl.as_ptr() as usize) - (table_gguf.raw_bytes().as_ptr() as usize);
                    let table_len = t_sl.len();
                    let table_type = t_info.ggml_type;
                    let row_bytes = row_byte_stride(table_type, head_dim_ple)?;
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
                        table_gguf,
                        table_off,
                        table_len,
                        table_type,
                        row_bytes,
                        ple_key: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ple_key.weight"))?,
                        ple_value: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ple_value.weight"))?,
                        ple_norm_key: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_key.weight"))?,
                        ple_norm_query: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_query.weight"))?,
                        ple_norm_conv: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_norm_conv.weight"))?,
                        ple_conv1d: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ple_conv1d.weight"))?,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut layers = Vec::with_capacity(layer_end - layer_start);
        let mut ssm_slot = 0usize;
        let mut kv_slot = 0usize;
        for il in layer_start..layer_end {
            let hc_attn = upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{il}.hc_attn_norm.weight"),
                &format!("blk.{il}.hc_attn_down.weight"),
                &format!("blk.{il}.hc_attn_up.weight"),
                Some(&format!("blk.{il}.hc_attn_inject.weight")),
                hc_dim,
                hc_low_rank,
                hc_mult,
            )?;
            let hc_ffn = upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{il}.hc_ffn_norm.weight"),
                &format!("blk.{il}.hc_ffn_down.weight"),
                &format!("blk.{il}.hc_ffn_up.weight"),
                Some(&format!("blk.{il}.hc_ffn_inject.weight")),
                hc_dim,
                hc_low_rank,
                hc_mult,
            )?;
            let is_recr = (il + 1) % full_attn_interval != 0;
            let mixer = if is_recr {
                let (attn_qkv, attn_gate) =
                    upload_ssm_qkv_and_gate(ctx, &gguf, il, n_embd, qkv_dim, ssm_inner_size)?;
                let (ssm_alpha, ssm_beta) =
                    upload_ssm_alpha_and_beta(ctx, &gguf, il, n_embd, ssm_time_step_rank)?;
                let w = GpuSsmWeights {
                    attn_qkv,
                    attn_gate,
                    ssm_conv1d: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_conv1d.weight"))?,
                    ssm_a: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_a"))?,
                    ssm_dt_bias: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_dt.bias"))?,
                    ssm_alpha,
                    ssm_beta,
                    ssm_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_norm.weight"))?,
                    ssm_out: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_out.weight"))?,
                };
                let slot = ssm_slot;
                ssm_slot += 1;
                GpuMixer::Ssm { ssm_slot: slot, w }
            } else {
                let w = GpuFullAttnWeights {
                    attn_q: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_q.weight"))?,
                    attn_k: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_k.weight"))?,
                    attn_v: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_v.weight"))?,
                    attn_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.attn_q_norm.weight"))?,
                    attn_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.attn_k_norm.weight"))?,
                    attn_output: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_output.weight"))?,
                    indexer_q_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.indexer.q_proj.weight"))?,
                    indexer_k_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.indexer.k_proj.weight"))?,
                    indexer_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.indexer.q_norm.weight"))?,
                    indexer_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.indexer.k_norm.weight"))?,
                    compress_ratio: compress_ratios.get(il).copied().unwrap_or(4) as usize,
                };
                let slot = kv_slot;
                kv_slot += 1;
                GpuMixer::FullAttn { kv_slot: slot, w }
            };
            let ffn = upload_ffn(ctx, &gguf, il, n_embd, expert_count, n_ff_exp, n_ff_dense)?;
            layers.push(HybridLayer {
                hc_attn,
                mixer,
                hc_ffn,
                ffn,
            });
        }

        let mtp = if has_lm_and_mtp && nextn_predict_layers > 0 {
            let mtp_idx = n_trunk;
            let mtp_block = HybridLayer {
                hc_attn: upload_hc_mixer(
                    ctx,
                    &gguf,
                    &format!("blk.{mtp_idx}.hc_attn_norm.weight"),
                    &format!("blk.{mtp_idx}.hc_attn_down.weight"),
                    &format!("blk.{mtp_idx}.hc_attn_up.weight"),
                    Some(&format!("blk.{mtp_idx}.hc_attn_inject.weight")),
                    hc_dim,
                    hc_low_rank,
                    hc_mult,
                )?,
                mixer: GpuMixer::FullAttn {
                    kv_slot,
                    w: GpuFullAttnWeights {
                        attn_q: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_q.weight"))?,
                        attn_k: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_k.weight"))?,
                        attn_v: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_v.weight"))?,
                        attn_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_q_norm.weight"))?,
                        attn_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_k_norm.weight"))?,
                        attn_output: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.attn_output.weight"))?,
                        indexer_q_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.q_proj.weight"))?,
                        indexer_k_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.k_proj.weight"))?,
                        indexer_q_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.q_norm.weight"))?,
                        indexer_k_norm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.indexer.k_norm.weight"))?,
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
                    hc_dim,
                    hc_low_rank,
                    hc_mult,
                )?,
                ffn: upload_ffn(ctx, &gguf, mtp_idx, n_embd, expert_count, n_ff_exp, n_ff_dense)?,
            };
            let head_hc_norm = format!("blk.{mtp_idx}.nextn.hc_head_norm.weight");
            let head_hc = if gguf.tensors.contains_key(&head_hc_norm) {
                Some(upload_hc_mixer(
                    ctx,
                    &gguf,
                    &head_hc_norm,
                    &format!("blk.{mtp_idx}.nextn.hc_head_down.weight"),
                    &format!("blk.{mtp_idx}.nextn.hc_head_up.weight"),
                    None,
                    hc_dim,
                    hc_low_rank,
                    hc_mult,
                )?)
            } else {
                None
            };
            Some(HybridMtp {
                enorm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.enorm.weight"))?,
                hnorm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.hnorm.weight"))?,
                eh_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.eh_proj.weight"))?,
                head_hc,
                block: mtp_block,
            })
        } else {
            None
        };

        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let n_kv_total = kv_slot + usize::from(mtp.is_some());
        let bmax = MAX_PREFILL_BATCH;
        let exp_alloc = expert_count.max(1);
        let topk_alloc = expert_used_count.max(1);
        let ff_exp_alloc = n_ff_exp.max(32);
        let ff_sh_alloc = n_ff_shexp.max(n_ff_dense).max(32);

        let mut kv_k_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut kv_v_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut idx_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut kv_k_ptrs1 = Vec::with_capacity(n_kv_total);
        let mut kv_v_ptrs1 = Vec::with_capacity(n_kv_total);
        let mut idx_ptrs1 = Vec::with_capacity(n_kv_total);
        let page_tbl_bytes = NATIVE_MAX_PAGES * std::mem::size_of::<u64>();
        for _ in 0..n_kv_total {
            kv_k_ptrs0.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            kv_v_ptrs0.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            idx_ptrs0.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            kv_k_ptrs1.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            kv_v_ptrs1.push(ctx.alloc_zeroed(page_tbl_bytes)?);
            idx_ptrs1.push(ctx.alloc_zeroed(page_tbl_bytes)?);
        }

        let batch = BatchScratch {
            embd: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            res_hc: ctx.alloc_zeroed(bmax * hc_dim * 4)?,
            hc_xn: ctx.alloc_zeroed(bmax * hc_dim * 4)?,
            hc_lo: ctx.alloc_zeroed(bmax * hc_low_rank * 4)?,
            hc_gate: ctx.alloc_zeroed(bmax * hc_dim * 4)?,
            cur: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            inject: ctx.alloc_zeroed(bmax * hc_mult * 4)?,
            qkv: ctx.alloc_zeroed(bmax * qkv_dim * 4)?,
            z_gate: ctx.alloc_zeroed(bmax * ssm_inner_size * 4)?,
            alpha: ctx.alloc_zeroed(bmax * ssm_time_step_rank * 4)?,
            beta: ctx.alloc_zeroed(bmax * ssm_time_step_rank * 4)?,
            y_inner: ctx.alloc_zeroed(bmax * ssm_inner_size * 4)?,
            q_and_gate: ctx.alloc_zeroed(bmax * q_dim * 2 * 4)?,
            k: ctx.alloc_zeroed(bmax * kv_dim * 4)?,
            v: ctx.alloc_zeroed(bmax * kv_dim * 4)?,
            attn_out: ctx.alloc_zeroed(bmax * q_dim * 4)?,
            idx_k: ctx.alloc_zeroed(bmax * indexer_head_size * 4)?,
            idx_q: ctx.alloc_zeroed(bmax * indexer_n_head * indexer_head_size * 4)?,
            idx_scores: ctx.alloc_zeroed(128 * 8192 * 4)?, // 128-tok sub-batch x up to 32k ctx (4 MiB)
            kept_blocks: ctx.alloc_zeroed(128 * QSA_TOP_K_BLOCKS * 4)?,
            layer_out: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            router_logits: ctx.alloc_zeroed(bmax * exp_alloc * 4)?,
            top_ids: ctx.alloc_zeroed(bmax * topk_alloc * 4)?,
            top_wts: ctx.alloc_zeroed(bmax * topk_alloc * 4)?,
            hit_slots: ctx.alloc_zeroed(bmax * topk_alloc * 4)?,
            miss_cnts: ctx.alloc_zeroed(bmax * 4)?,
            shexp_g: ctx.alloc_zeroed(bmax * ff_sh_alloc * 4)?,
            shexp_u: ctx.alloc_zeroed(bmax * ff_sh_alloc * 4)?,
            shexp_d: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            ind_inter: ctx.alloc_zeroed(bmax * topk_alloc * ff_exp_alloc * 4)?,
            moe_gpu_acc: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            moe_cpu: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            ple_emb: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            cur_q8: ctx.alloc_zeroed(bmax * (n_embd / 32) * Q8_1_BLOCK_BYTES)?,
            x_q8: ctx.alloc_zeroed(
                bmax * (hc_dim.max(q_dim).max(ssm_inner_size).max(n_embd).max(ff_sh_alloc) / 32)
                    * Q8_1_BLOCK_BYTES,
            )?,
            moe_offsets: ctx.alloc_zeroed((exp_alloc.max(EXPERTS_PER_LAYER) + 1) * 4)?,
            moe_sorted_toks: ctx.alloc_zeroed(bmax * topk_alloc * 4)?,
            moe_sorted_k: ctx.alloc_zeroed(bmax * topk_alloc * 4)?,
            moe_sorted_wts: ctx.alloc_zeroed(bmax * topk_alloc * 4)?,
            grouped_inter_q8: ctx.alloc_zeroed(
                bmax * topk_alloc * (ff_exp_alloc / 32) * Q8_1_BLOCK_BYTES,
            )?,
            moe_dn_tmp: ctx.alloc_zeroed(bmax * topk_alloc * n_embd * 4)?,
        };

        let max_in_dim = hc_dim
            .max(q_dim)
            .max(ssm_inner_size)
            .max(n_embd)
            .max(ff_sh_alloc)
            .max(ff_exp_alloc);
        let sc = Scratch {
            embd: DualBuf::alloc(ctx, n_embd * 4)?,
            res_hc: DualBuf::alloc(ctx, hc_dim * 4)?,
            hc_xn: DualBuf::alloc(ctx, hc_dim * 4)?,
            hc_lo: DualBuf::alloc(ctx, hc_low_rank * 4)?,
            hc_gate: DualBuf::alloc(ctx, hc_dim * 4)?,
            cur: DualBuf::alloc(ctx, n_embd * 4)?,
            inject: DualBuf::alloc(ctx, hc_mult * 4)?,
            qkv: DualBuf::alloc(ctx, qkv_dim * 4)?,
            conv_out: DualBuf::alloc(ctx, qkv_dim * 4)?,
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
            kept_blocks: ctx.alloc_zeroed(QSA_TOP_K_BLOCKS * 4)?,
            qsa_n_kept: ctx.alloc_zeroed(4)?,
            split_kv_out: ctx.alloc_zeroed(n_head * SPLIT_KV_STRIPES * head_dim * 4)?,
            split_kv_ml: ctx.alloc_zeroed(n_head * SPLIT_KV_STRIPES * 2 * 4)?,
            cur_q8: DualBuf::alloc(ctx, (n_embd / 32) * Q8_1_BLOCK_BYTES)?,
            x_q8: DualBuf::alloc(ctx, (max_in_dim / 32) * Q8_1_BLOCK_BYTES)?,
            ind_inter_q8: DualBuf::alloc(ctx, topk_alloc * (ff_exp_alloc / 32) * Q8_1_BLOCK_BYTES)?,
            kv_k_ptrs0,
            kv_v_ptrs0,
            idx_ptrs0,
            kv_k_ptrs1,
            kv_v_ptrs1,
            idx_ptrs1,
            layer_out: DualBuf::alloc(ctx, n_embd * 4)?,
            router_logits: DualBuf::alloc(ctx, exp_alloc * 4)?,
            top_ids: DualBuf::alloc(ctx, topk_alloc * 4)?,
            top_wts: DualBuf::alloc(ctx, topk_alloc * 4)?,
            hit_slots: DualBuf::alloc(ctx, topk_alloc * 4)?,
            miss_cnt: DualBuf::alloc(ctx, 4)?,
            total_misses: ctx.alloc_zeroed(4)?,
            shexp_g: DualBuf::alloc(ctx, ff_sh_alloc * 4)?,
            shexp_u: DualBuf::alloc(ctx, ff_sh_alloc * 4)?,
            shexp_d: DualBuf::alloc(ctx, n_embd * 4)?,
            ind_inter: DualBuf::alloc(ctx, topk_alloc * ff_exp_alloc * 4)?,
            moe_gpu_acc: DualBuf::alloc(ctx, n_embd * 4)?,
            moe_cpu: DualBuf::alloc(ctx, n_embd * 4)?,
            ple_emb: DualBuf::alloc(ctx, n_embd * 4)?,
            ple_key_raw: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_val_raw: ctx.alloc_zeroed(n_embd * 4)?,
            ple_key: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_query: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_gated: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_normed: ctx.alloc_zeroed(hc_dim * 4)?,
            step_meta: ctx.alloc_zeroed(16)?,
            ptrs_snap: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            ptrs0: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            ptrs1: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            lora_mid: ctx.alloc_zeroed(64 * 4)?,
            logits: DualBuf::alloc(ctx, vocab_size * 4)?,
            arg_vals: ctx.alloc_zeroed(2 * 256 * 4)?,
            arg_idxs: ctx.alloc_zeroed(2 * 256 * 4)?,
            arg_out_v: DualBuf::alloc(ctx, 4)?,
            arg_out_i: DualBuf::alloc(ctx, 4)?,
            mtp_enorm: ctx.alloc_zeroed(n_embd * 4)?,
            mtp_hnorm: ctx.alloc_zeroed(hc_dim * 4)?,
            mtp_eh_cat: ctx.alloc_zeroed(hc_mult.max(4) * 2 * n_embd * 4)?,
            mtp_eh_q8: ctx.alloc_zeroed(
                hc_mult.max(4) * (2 * n_embd).div_ceil(32) * Q8_1_BLOCK_BYTES,
            )?,
            mtp_res_hc: ctx.alloc_zeroed(hc_dim * 4)?,
            batch,
        };

        let mut pin_kv_k_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut pin_kv_v_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut pin_idx_ptrs0 = Vec::with_capacity(n_kv_total);
        let mut pin_kv_k_ptrs1 = Vec::with_capacity(n_kv_total);
        let mut pin_kv_v_ptrs1 = Vec::with_capacity(n_kv_total);
        let mut pin_idx_ptrs1 = Vec::with_capacity(n_kv_total);
        for _ in 0..n_kv_total {
            pin_kv_k_ptrs0.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_kv_v_ptrs0.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_idx_ptrs0.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_kv_k_ptrs1.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_kv_v_ptrs1.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
            pin_idx_ptrs1.push(ctx.alloc_pinned(NATIVE_MAX_PAGES)?);
        }

        let pin = PinnedBounce {
            embd: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            ple_emb: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            cur_ffn: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            moe_out: [ctx.alloc_pinned(n_embd)?, ctx.alloc_pinned(n_embd)?],
            top_ids: [ctx.alloc_pinned(topk_alloc)?, ctx.alloc_pinned(topk_alloc)?],
            top_wts: [ctx.alloc_pinned(topk_alloc)?, ctx.alloc_pinned(topk_alloc)?],
            miss_cnt: [ctx.alloc_pinned(1)?, ctx.alloc_pinned(1)?],
            total_misses: ctx.alloc_pinned(1)?,
            arg_i: [ctx.alloc_pinned(1)?, ctx.alloc_pinned(1)?],
            logits: ctx.alloc_pinned(vocab_size)?,
            step_meta: ctx.alloc_pinned(4)?,
            ptrs_snap: ctx.alloc_pinned(MAX_GRAPH_SLABS)?,
            ptrs0: ctx.alloc_pinned(MAX_GRAPH_SLABS)?,
            ptrs1: ctx.alloc_pinned(MAX_GRAPH_SLABS)?,
            kv_k_ptrs0: pin_kv_k_ptrs0,
            kv_v_ptrs0: pin_kv_v_ptrs0,
            idx_ptrs0: pin_idx_ptrs0,
            kv_k_ptrs1: pin_kv_k_ptrs1,
            kv_v_ptrs1: pin_kv_v_ptrs1,
            idx_ptrs1: pin_idx_ptrs1,
            idx_scores: ctx.alloc_pinned(MAX_QSA_BLOCKS)?,
            kept_blocks: ctx.alloc_pinned(QSA_TOP_K_BLOCKS)?,
            b_embd: ctx.alloc_pinned(bmax * n_embd)?,
            b_ple_emb: ctx.alloc_pinned(bmax * n_embd)?,
            b_cur_ffn: ctx.alloc_pinned(bmax * n_embd)?,
            b_moe_out: ctx.alloc_pinned(bmax * n_embd)?,
            b_top_ids: ctx.alloc_pinned(bmax * topk_alloc)?,
            b_top_wts: ctx.alloc_pinned(bmax * topk_alloc)?,
            b_hit_slots: ctx.alloc_pinned(bmax * topk_alloc)?,
            b_miss_cnts: ctx.alloc_pinned(bmax)?,
            b_kept_blocks: ctx.alloc_pinned(128 * QSA_TOP_K_BLOCKS)?,
        };

        // Compute tight per-stage 256-byte-aligned slot_stride and dynamic GDDR7 HotExpertCache size
        // AFTER all trunk/LM/MTP/scratch allocations so we pack maximum experts with 2.2 GiB headroom.
        // Dense Qwen4 (`expert_count == 0`) skips the MoE expert cache entirely.
        let hot_cache = if expert_count == 0 {
            GpuHotExpertCache::new_with_stride(ctx, 1, 256)?
        } else {
            let mut expert_triples: Vec<(usize, usize, usize)> =
                Vec::with_capacity(layers.len() + usize::from(mtp.is_some()));
            for l in &layers {
                if let HybridFfn::Moe(ref m) = l.ffn {
                    expert_triples.push((
                        n_ff_exp * m.gate_exps.row_bytes,
                        n_ff_exp * m.up_exps.row_bytes,
                        n_embd * m.down_exps.row_bytes,
                    ));
                }
            }
            if let Some(ref m) = mtp {
                if let HybridFfn::Moe(ref mm) = m.block.ffn {
                    expert_triples.push((
                        n_ff_exp * mm.gate_exps.row_bytes,
                        n_ff_exp * mm.up_exps.row_bytes,
                        n_embd * mm.down_exps.row_bytes,
                    ));
                }
            }
            let layer_strides: Vec<usize> = expert_triples
                .iter()
                .map(|&(g, u, d)| align256(g) + align256(u) + align256(d))
                .collect();
            let stage_slot_stride = compute_stage_slot_stride(&expert_triples);
            let n_exp = expert_count.clamp(1, EXPERTS_PER_LAYER);
            let max_stage_experts = (layers.len() + usize::from(mtp.is_some())) * n_exp;
            let (free_vram_bytes, _) = ctx.mem_info_bytes()?;
            if hot_cache_slots == 0 {
                GpuHotExpertCache::new_dynamic_exact_for_experts(
                    ctx,
                    &layer_strides,
                    n_exp,
                    free_vram_bytes,
                    HOT_CACHE_VRAM_MARGIN_BYTES,
                )?
            } else {
                let dynamic_max = compute_dynamic_cache_slots(
                    free_vram_bytes,
                    HOT_CACHE_VRAM_MARGIN_BYTES,
                    stage_slot_stride,
                    max_stage_experts,
                );
                let resolved_slots = hot_cache_slots.min(dynamic_max).max(1);
                GpuHotExpertCache::new_with_stride_for_experts(
                    ctx,
                    resolved_slots,
                    stage_slot_stride,
                    n_exp,
                )?
            }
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

        let vision = if layer_start == 0 {
            gguf.path
                .as_deref()
                .and_then(|mp| crate::mmproj::Qwen3VlVisionEncoder::resolve_for_model(mp, n_embd))
                .and_then(|vp| crate::mmproj::Qwen3VlVisionEncoder::open(&vp).ok().map(Arc::new))
        } else {
            None
        };

        Ok(Self {
            ctx,
            stream,
            ev_lookup,
            gguf,
            cfg,
            hc_mult,
            hc_low_rank,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            layer_start,
            layer_end,
            has_lm_and_mtp,
            n_ssm_layers: ssm_slot,
            n_kv_layers: kv_slot,
            hot_cache,
            fast_path_commits: 0,
            fast_path_rollbacks: 0,
            graph_captures: 0,
            graph_replays: 0,
            graph_rollbacks: 0,
            graph_k1_nolm: None,
            graph_k1_lm: None,
            graph_k2_nolm: None,
            graph_k2_lm: None,
            graph_mtp: [None, None],
            token_embd_off,
            token_embd_type,
            token_embd_row_bytes,
            k,
            sc,
            pin,
            ple,
            layers,
            output_hc,
            output_weight,
            mtp,
            moe_pool: MoeThreadPool::new(cpu_threads, topk_alloc, ff_exp_alloc),
            touched_moe_ranges: Vec::with_capacity(2048),
            promote_on_miss: true,
            yarn_scale: 1.0,
            qsa_evicted_blocks_total: 0,
            qsa_sparse_steps: 0,
            usb4_promote_threshold: 0,
            usb4_miss_counts: vec![0u16; (layer_end - layer_start + 1) * exp_alloc],
            pending_usb4_promotions: Vec::with_capacity(1024),
            last_k2_misses: 1,
            vision,
            kv_vram_page_budget: usize::MAX,
            kv_pages_spilled_to_ddr5: 0,
            kv_pages_hydrated_from_ddr5: 0,
            kv_access_clock: 1,
            kv_planner: None,
            use_mmvq: askel_runtime::askel_env_os("DISABLE_MMVQ").is_none(),
            use_mmq: askel_runtime::askel_env_os("DISABLE_MMQ").is_none(),
            use_split_kv: askel_runtime::askel_env_os("DISABLE_SPLIT_KV").is_none(),
            use_flash_attn: askel_runtime::askel_env_os("DISABLE_FLASH_ATTN").is_none(),
        })
    }

    pub fn new_branch(&self, pool: &mut GpuSlabPool<'ctx>) -> Result<HybridCowBranch, String> {
        self.ctx.set_current()?;
        let n_kv_total = self.n_kv_layers + usize::from(self.mtp.is_some());
        HybridCowBranch::new(
            self.ctx,
            pool,
            &self.cfg,
            self.n_ssm_layers,
            n_kv_total,
            self.hc_mult,
        )
    }

    /// Attach the global KV planner (V72 NVMe tier). Branch registration is
    /// the caller's responsibility (the engine does not own branches);
    /// telemetry reads through [`kv_planner_stats`](Self::kv_planner_stats).
    pub fn attach_kv_planner(&mut self, planner: Arc<GlobalKvPlanner>) {
        self.kv_planner = Some(planner);
    }

    /// Planner telemetry snapshot (`None` when the NVMe tier is disabled).
    pub fn kv_planner_stats(&self) -> Option<crate::kv_block_planner::PlannerStats> {
        self.kv_planner.as_ref().map(|p| p.stats())
    }

    pub fn set_use_vnni(&mut self, enabled: bool) {
        self.moe_pool.set_vnni_enabled(enabled);
    }

    pub fn use_vnni(&self) -> bool {
        self.moe_pool.vnni_enabled()
    }

    pub fn set_use_mmvq(&mut self, enabled: bool) {
        if self.use_mmvq != enabled {
            self.use_mmvq = enabled;
            self.graph_k1_nolm = None;
            self.graph_k1_lm = None;
            self.graph_k2_nolm = None;
            self.graph_k2_lm = None;
            self.graph_mtp = [None, None];
        }
    }

    pub fn set_use_mmq(&mut self, enabled: bool) {
        self.use_mmq = enabled;
    }

    pub fn set_use_split_kv(&mut self, enabled: bool) {
        if self.use_split_kv != enabled {
            self.use_split_kv = enabled;
            self.graph_k1_nolm = None;
            self.graph_k1_lm = None;
            self.graph_k2_nolm = None;
            self.graph_k2_lm = None;
            self.graph_mtp = [None, None];
        }
    }

    pub fn set_use_flash_attn(&mut self, enabled: bool) {
        self.use_flash_attn = enabled;
    }

    pub fn reset_fast_path_stats(&mut self) {
        self.fast_path_commits = 0;
        self.fast_path_rollbacks = 0;
        self.graph_replays = 0;
        self.graph_rollbacks = 0;
    }

    #[inline]
    pub fn is_stage_fully_resident(&self) -> bool {
        self.cfg.expert_count == 0 || self.hot_cache.full_layer_count() >= self.layers.len()
    }

    /// Startup bulk pre-warming (`V34`): populates `HotExpertCache` up to capacity using
    /// double-buffered pinned H2D transfers, packing complete `512/512` layers first so
    /// fully-resident layers bypass per-layer `ev_lookup` synchronization completely.
    ///
    /// Returns `(experts_loaded, full_512_layers, elapsed_ms)`.
    pub fn prewarm_hot_cache(&mut self) -> Result<(usize, usize, f64), String> {
        if self.cfg.expert_count == 0 {
            return Ok((0, self.layers.len(), 0.0));
        }
        self.ctx.set_current()?;
        let t0 = std::time::Instant::now();
        let n_trunk = self.layers.len();
        let has_mtp = self.mtp.is_some();
        let total_layers = n_trunk + usize::from(has_mtp);
        let max_stride = (0..total_layers)
            .map(|l| self.hot_cache.slot_stride_for_layer(l))
            .max()
            .unwrap_or(self.hot_cache.slot_stride())
            .max(self.hot_cache.slot_stride());
        if self.hot_cache.total_capacity_slots() == 0 {
            return Ok((0, 0, 0.0));
        }

        const PREWARM_BATCH: usize = 16;
        let mut stage_a = self.ctx.alloc_pinned::<u8>(PREWARM_BATCH * max_stride)?;
        let mut stage_b = self.ctx.alloc_pinned::<u8>(PREWARM_BATCH * max_stride)?;
        let ev_a = self.ctx.create_event()?;
        let ev_b = self.ctx.create_event()?;
        let mut ev_a_armed = false;
        let mut ev_b_armed = false;
        let mut host_slot_table = vec![-1i32; MAX_CACHE_LAYERS * EXPERTS_PER_LAYER];
        let raw = self.gguf.raw_bytes();
        let n_ff = self.cfg.n_ff_exp;
        let n_embd = self.cfg.n_embd;
        let st = self.stream.stream;

        let mut loaded = 0usize;
        let mut use_b = false;

        // Phase 1: Bulk-upload all per-layer exact-stride pinned 512/512 arenas (`2.930 MiB`/expert!)
        let mut unpinned_layers = Vec::new();
        for local_layer in 0..total_layers {
            let Some((base_va, exact_stride)) = self.hot_cache.pinned_layer_arena(local_layer)
            else {
                unpinned_layers.push(local_layer);
                continue;
            };
            let (g_view, u_view, d_view) = if local_layer < n_trunk {
                let Ok(m) = self.layers[local_layer].ffn.as_moe() else {
                    continue;
                };
                (m.gate_exps, m.up_exps, m.down_exps)
            } else if let Some(ref mtp) = self.mtp {
                let Ok(m) = mtp.block.ffn.as_moe() else {
                    continue;
                };
                (m.gate_exps, m.up_exps, m.down_exps)
            } else {
                continue;
            };
            let g_eb = n_ff * g_view.row_bytes;
            let u_eb = n_ff * u_view.row_bytes;
            let d_eb = n_embd * d_view.row_bytes;
            let g_al = align256(g_eb);
            let u_al = align256(u_eb);
            let n_exp = self.hot_cache.n_experts_per_layer;
            let mut eid = 0usize;
            while eid < n_exp {
                let b_len = (n_exp - eid).min(PREWARM_BATCH);
                let total_bytes = b_len * exact_stride;
                let dst_va = base_va + (eid * exact_stride) as u64;
                if use_b {
                    if ev_b_armed {
                        self.ctx.sync_event(&ev_b)?;
                    }
                    let dst = &mut stage_b.as_mut_slice()[..total_bytes];
                    for i in 0..b_len {
                        let e = eid + i;
                        let off = i * exact_stride;
                        let g_off = g_view.off + e * g_eb;
                        let u_off = u_view.off + e * u_eb;
                        let d_off = d_view.off + e * d_eb;
                        dst[off..off + g_eb].copy_from_slice(&raw[g_off..g_off + g_eb]);
                        dst[off + g_al..off + g_al + u_eb]
                            .copy_from_slice(&raw[u_off..u_off + u_eb]);
                        dst[off + g_al + u_al..off + g_al + u_al + d_eb]
                            .copy_from_slice(&raw[d_off..d_off + d_eb]);
                    }
                    self.ctx.copy_htod_async(dst_va, dst, st)?;
                    self.ctx.record_event(&ev_b, st)?;
                    ev_b_armed = true;
                } else {
                    if ev_a_armed {
                        self.ctx.sync_event(&ev_a)?;
                    }
                    let dst = &mut stage_a.as_mut_slice()[..total_bytes];
                    for i in 0..b_len {
                        let e = eid + i;
                        let off = i * exact_stride;
                        let g_off = g_view.off + e * g_eb;
                        let u_off = u_view.off + e * u_eb;
                        let d_off = d_view.off + e * d_eb;
                        dst[off..off + g_eb].copy_from_slice(&raw[g_off..g_off + g_eb]);
                        dst[off + g_al..off + g_al + u_eb]
                            .copy_from_slice(&raw[u_off..u_off + u_eb]);
                        dst[off + g_al + u_al..off + g_al + u_al + d_eb]
                            .copy_from_slice(&raw[d_off..d_off + d_eb]);
                    }
                    self.ctx.copy_htod_async(dst_va, dst, st)?;
                    self.ctx.record_event(&ev_a, st)?;
                    ev_a_armed = true;
                }
                use_b = !use_b;
                eid += b_len;
                loaded += b_len;
            }
            self.hot_cache
                .mark_pinned_layer_loaded(local_layer, &mut host_slot_table);
            // Evict host page-cache backing for experts now permanently resident in GDDR7
            self.gguf.evict_range(g_view.off, n_exp * g_eb);
            self.gguf.evict_range(u_view.off, n_exp * u_eb);
            self.gguf.evict_range(d_view.off, n_exp * d_eb);
        }

        // Phase 2: Pre-warm any remaining unpinned partial layers into the shared LRU arena
        let shared_cap = self.hot_cache.capacity;
        if shared_cap > 0 && !unpinned_layers.is_empty() {
            let sub_plan = plan_prewarm_layers_for_experts(
                unpinned_layers.len(),
                false,
                shared_cap,
                self.hot_cache.n_experts_per_layer,
            );
            for (rel_idx, count) in sub_plan {
                let local_layer = unpinned_layers[rel_idx];
                let (g_view, u_view, d_view) = if local_layer < n_trunk {
                    let Ok(m) = self.layers[local_layer].ffn.as_moe() else {
                        continue;
                    };
                    (m.gate_exps, m.up_exps, m.down_exps)
                } else if let Some(ref mtp) = self.mtp {
                    let Ok(m) = mtp.block.ffn.as_moe() else {
                        continue;
                    };
                    (m.gate_exps, m.up_exps, m.down_exps)
                } else {
                    continue;
                };
                let g_eb = n_ff * g_view.row_bytes;
                let u_eb = n_ff * u_view.row_bytes;
                let d_eb = n_embd * d_view.row_bytes;
                let mut eid = 0usize;
                while eid < count {
                    let b_len = (count - eid).min(PREWARM_BATCH);
                    if use_b {
                        if ev_b_armed {
                            self.ctx.sync_event(&ev_b)?;
                        }
                        self.hot_cache.prewarm_batch_pinned(
                            self.ctx,
                            st,
                            &mut stage_b,
                            &mut host_slot_table,
                            local_layer as u16,
                            eid,
                            b_len,
                            raw,
                            g_view.off,
                            g_eb,
                            u_view.off,
                            u_eb,
                            d_view.off,
                            d_eb,
                        )?;
                        self.ctx.record_event(&ev_b, st)?;
                        ev_b_armed = true;
                    } else {
                        if ev_a_armed {
                            self.ctx.sync_event(&ev_a)?;
                        }
                        self.hot_cache.prewarm_batch_pinned(
                            self.ctx,
                            st,
                            &mut stage_a,
                            &mut host_slot_table,
                            local_layer as u16,
                            eid,
                            b_len,
                            raw,
                            g_view.off,
                            g_eb,
                            u_view.off,
                            u_eb,
                            d_view.off,
                            d_eb,
                        )?;
                        self.ctx.record_event(&ev_a, st)?;
                        ev_a_armed = true;
                    }
                    use_b = !use_b;
                    eid += b_len;
                    loaded += b_len;
                }
                if count > 0 {
                    self.gguf.evict_range(g_view.off, count * g_eb);
                    self.gguf.evict_range(u_view.off, count * u_eb);
                    self.gguf.evict_range(d_view.off, count * d_eb);
                }
            }
        }

        self.ctx.stream_sync(st)?;
        self.hot_cache.upload_slot_table(self.ctx, &host_slot_table)?;
        self.hot_cache.pin_full_layers();

        // On Stage 0 (`layer_start == 0`), sequentially pre-fault host-indexed `token_embd` and
        // `PLE` tables into DDR5 page cache while USB4 stages finish DMA (`0.0 s` added wall time),
        // eliminating `25–70 ms` random 4 KiB NVMe page-fault stalls during interactive decode!
        if self.layer_start == 0 {
            let embd_len = self.cfg.vocab_size.saturating_mul(self.token_embd_row_bytes);
            let mut acc: u8 = 0;
            if self.token_embd_off + embd_len <= raw.len() {
                let mut p = self.token_embd_off;
                let end = self.token_embd_off + embd_len;
                while p < end {
                    acc = acc.wrapping_add(raw[p]);
                    p += 4096;
                }
            }
            if let Some(ref ple) = self.ple {
                let ple_raw = ple.table_gguf.raw_bytes();
                if ple.table_off + ple.table_len <= ple_raw.len() {
                    let mut p = ple.table_off;
                    let end = ple.table_off + ple.table_len;
                    while p < end {
                        acc = acc.wrapping_add(ple_raw[p]);
                        p += 4096;
                    }
                }
            }
            std::hint::black_box(acc);
        }

        let full_layers = self.hot_cache.full_layer_count();
        if full_layers >= n_trunk {
            self.last_k2_misses = 0;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((loaded, full_layers, elapsed_ms))
    }

    pub fn copy_res_hc_dtoh_sync(&self, dst: &mut [f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        self.ctx.copy_dtoh_async(dst, self.sc.res_hc.ptr(0), self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_res_hc_htod_sync(&self, src: &[f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), src, self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_res_hc_k2_dtoh_sync(&self, dst_k2: &mut [f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        let hc_dim = self.hc_mult * self.cfg.n_embd;
        self.ctx.copy_dtoh_async(&mut dst_k2[..hc_dim], self.sc.res_hc.ptr(0), self.stream.stream)?;
        self.ctx.copy_dtoh_async(&mut dst_k2[hc_dim..2 * hc_dim], self.sc.res_hc.ptr(1), self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_res_hc_k2_htod_sync(&self, src_k2: &[f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        let hc_dim = self.hc_mult * self.cfg.n_embd;
        self.ctx.copy_htod_async(self.sc.res_hc.ptr(0), &src_k2[..hc_dim], self.stream.stream)?;
        self.ctx.copy_htod_async(self.sc.res_hc.ptr(1), &src_k2[hc_dim..2 * hc_dim], self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_batch_res_hc_dtoh_sync(&self, dst: &mut [f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        self.ctx.copy_dtoh_async(dst, self.sc.batch.res_hc.ptr, self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    pub fn copy_batch_res_hc_htod_sync(&self, src: &[f32]) -> Result<(), String> {
        self.ctx.set_current()?;
        self.ctx.copy_htod_async(self.sc.batch.res_hc.ptr, src, self.stream.stream)?;
        self.ctx.stream_sync(self.stream.stream)
    }

    /// Return raw GPU pointers to `blk.47` + `output_hc` + `LM head` weights already in VRAM.
    pub fn blk47_weight_refs(&self) -> Result<Blk47WeightRefs, String> {
        let local_idx = 47usize
            .checked_sub(self.layer_start)
            .ok_or("engine stage does not contain blk.47")?;
        let layer = self.layers.get(local_idx).ok_or("blk.47 out of stage range")?;
        let attn_output_ptr = match &layer.mixer {
            GpuMixer::FullAttn { w, .. } => w.attn_output.buf.ptr,
            _ => return Err("blk.47 is expected to be FullAttn".into()),
        };
        let ohc = self.output_hc.as_ref().ok_or("stage has no output_hc")?;
        let ow = self.output_weight.as_ref().ok_or("stage has no output_weight")?;
        let layer_moe = layer.ffn.as_moe()?;
        Ok(Blk47WeightRefs {
            attn_output_ptr,
            hc_ffn_norm_ptr: layer.hc_ffn.norm.ptr,
            hc_ffn_down_ptr: layer.hc_ffn.down.buf.ptr,
            hc_ffn_up_ptr: layer.hc_ffn.up.buf.ptr,
            hc_ffn_inject_ptr: layer.hc_ffn.inject.as_ref().unwrap().buf.ptr,
            shexp_gate_inp_ptr: layer_moe.shexp_gate_inp.ptr,
            shexp_gate_ptr: layer_moe.shexp_gate.buf.ptr,
            shexp_up_ptr: layer_moe.shexp_up.buf.ptr,
            shexp_down_ptr: layer_moe.shexp_down.buf.ptr,
            output_hc_norm_ptr: ohc.norm.ptr,
            output_hc_down_ptr: ohc.down.buf.ptr,
            output_hc_up_ptr: ohc.up.buf.ptr,
            output_weight_ptr: ow.buf.ptr,
        })
    }

    /// Return the layer-0 top-1 routed expert ID for `token_id` at the current branch state
    /// (read-only probe used to pick one exact known-hot expert for the forced-eviction test).
    pub fn probe_layer0_top0_expert(
        &mut self,
        token_id: u32,
        pool: &mut GpuSlabPool<'ctx>,
        branch: &HybridCowBranch,
    ) -> Result<u16, String> {
        self.ctx.set_current()?;
        let mut tmp = branch.fork(pool);
        let pos = tmp.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc_dim = self.hc_mult * n_embd;
        let st = self.stream.stream;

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
        self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[0].hc_attn, 0)?;
        let full_attn = match &self.layers[0].mixer {
            GpuMixer::Ssm { ssm_slot, w } => {
                self.run_ssm_k1(*ssm_slot, w, pool, &mut tmp)?;
                None
            }
            GpuMixer::FullAttn { kv_slot, w } => Some((*kv_slot, w.refs())),
        };
        if let Some((kv_slot, wr)) = full_attn {
            self.run_full_attn_k1(kv_slot, wr, pos, pos, pool, &mut tmp)?;
        }
        self.launch_hc_combine(self.sc.res_hc.ptr(0), self.sc.layer_out.ptr(0), self.sc.inject.ptr(0))?;
        self.launch_hc_mix_k1(self.sc.res_hc.ptr(0), &self.layers[0].hc_ffn, 0)?;
        let moe = self.layers[0].ffn.as_moe()?;
        self.launch_gemv(&moe.gate_inp, self.sc.cur.ptr(0), self.sc.router_logits.ptr(0), self.cfg.expert_count, n_embd)?;
        {
            let mut prl = self.sc.router_logits.ptr(0);
            let mut pti = self.sc.top_ids.ptr(0);
            let mut ptw = self.sc.top_wts.ptr(0);
            let mut ne = self.cfg.expert_count as i32;
            let mut tk = self.cfg.expert_used_count as i32;
            let mut a: [*mut c_void; 5] = [
                &mut prl as *mut _ as *mut c_void,
                &mut pti as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(st, self.k.moe_router, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }
        self.ctx.copy_dtoh_async(self.pin.top_ids[0].as_mut_slice(), self.sc.top_ids.ptr(0), st)?;
        self.ctx.stream_sync(st)?;
        let eid = self.pin.top_ids[0].as_slice()[0] as u16;
        tmp.release(pool);
        Ok(eid)
    }

    pub(crate) fn lookup_token_embd_into(&mut self, token_id: u32, slot: usize) -> Result<(), String> {
        let raw = self.gguf.raw_bytes();
        let row_bytes = self.token_embd_row_bytes;
        let off = self.token_embd_off + (token_id as usize) * row_bytes;
        let row = &raw[off..off + row_bytes];
        let dst = self.pin.embd[slot].as_mut_slice();
        dequant_table_row(self.token_embd_type, row, dst)
    }

    #[inline]
    pub(crate) fn mmq_type_supported(ggml_type: GgmlType, n_cols: usize) -> bool {
        match ggml_type {
            GgmlType::Q8_0 | GgmlType::Q5_1 => n_cols % 32 == 0,
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => n_cols % 256 == 0,
            _ => false,
        }
    }

    pub(crate) fn launch_quantize_q8_1(
        &self,
        x_ptr: CUdeviceptr,
        q8_ptr: CUdeviceptr,
        batch: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let mut px = x_ptr;
        let mut py = q8_ptr;
        let mut bs = batch as i32;
        let mut nc = n_cols as i32;
        let nb = n_cols / 32;
        let mut args: [*mut c_void; 4] = [
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream.stream,
            self.k.quantize_q8_1_b,
            [nb.div_ceil(4) as u32, batch as u32, 1],
            [128, 1, 1],
            0,
            &mut args,
        )
    }

    pub(crate) fn launch_gemv_raw(
        &self,
        w_ptr: CUdeviceptr,
        ggml_type: GgmlType,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let s = self.stream.stream;
        let grid = [n_rows.div_ceil(4) as u32, 1, 1];
        let block = [128, 1, 1];
        if self.use_mmvq && Self::mmq_type_supported(ggml_type, n_cols) {
            let mut pw = w_ptr;
            let mut px = if x_ptr == self.sc.cur.ptr(0) && n_cols == self.cfg.n_embd {
                self.sc.cur_q8.ptr(0)
            } else if x_ptr == self.sc.cur.ptr(1) && n_cols == self.cfg.n_embd {
                self.sc.cur_q8.ptr(1)
            } else {
                self.launch_quantize_q8_1(x_ptr, self.sc.x_q8.ptr(0), 1, n_cols)?;
                self.sc.x_q8.ptr(0)
            };
            let mut py = y_ptr;
            let mut nr = n_rows as i32;
            let mut nc = n_cols as i32;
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
                return self.ctx.launch_on(s, self.k.mmvq_q8_0, grid, block, 0, &mut args);
            }
            let func = match ggml_type {
                GgmlType::Q4K => self.k.mmvq_q4_k,
                GgmlType::Q5K => self.k.mmvq_q5_k,
                GgmlType::Q6K => self.k.mmvq_q6_k,
                GgmlType::Q5_1 => self.k.mmvq_q5_1,
                _ => unreachable!(),
            };
            let mut args: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(s, func, grid, block, 0, &mut args);
        }

        let mut pw = w_ptr;
        let mut px = x_ptr;
        let mut py = y_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;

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
        if let Some(res) = self.try_launch_wide_gemv_k1(w_ptr, ggml_type, x_ptr, y_ptr, n_rows, n_cols) {
            return res;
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

    pub(crate) fn launch_gemv(
        &self,
        w: &GpuTensor<'ctx>,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        self.launch_gemv_raw(w.buf.ptr, w.ggml_type, x_ptr, y_ptr, n_rows, n_cols)
    }

    /// Launch K=1 GEMV when `self.sc.x_q8.ptr(slot)` has already been populated by a fused Q8_1 producer.
    pub(crate) fn launch_gemv_q8_ready(
        &self,
        w: &GpuTensor<'ctx>,
        x_f32_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        slot: usize,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        if self.use_mmvq && Self::mmq_type_supported(w.ggml_type, n_cols) {
            let s = self.stream.stream;
            let grid = [n_rows.div_ceil(4) as u32, 1, 1];
            let block = [128, 1, 1];
            let mut pw = w.buf.ptr;
            let mut px = self.sc.x_q8.ptr(slot);
            let mut py = y_ptr;
            let mut nr = n_rows as i32;
            let mut nc = n_cols as i32;
            if w.ggml_type == GgmlType::Q8_0 {
                let mut pb = 0u64;
                let mut a: [*mut c_void; 6] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut nr as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(s, self.k.mmvq_q8_0, grid, block, 0, &mut a);
            }
            let func = match w.ggml_type {
                GgmlType::Q4K => self.k.mmvq_q4_k,
                GgmlType::Q5K => self.k.mmvq_q5_k,
                GgmlType::Q6K => self.k.mmvq_q6_k,
                GgmlType::Q5_1 => self.k.mmvq_q5_1,
                _ => unreachable!(),
            };
            let mut a: [*mut c_void; 5] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(s, func, grid, block, 0, &mut a);
        }
        self.launch_gemv(w, x_f32_ptr, y_ptr, n_rows, n_cols)
    }

    pub(crate) fn launch_gemv2_raw(
        &self,
        w_ptr: CUdeviceptr,
        ggml_type: GgmlType,
        x: &DualBuf<'ctx>,
        y: &DualBuf<'ctx>,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let grid = [n_rows.div_ceil(4) as u32, 1, 1];
        let block = [128, 1, 1];
        if self.use_mmvq && Self::mmq_type_supported(ggml_type, n_cols) {
            let mut pw = w_ptr;
            let (mut px0, mut px1) = if x.ptr(0) == self.sc.cur.ptr(0) && n_cols == self.cfg.n_embd
            {
                (self.sc.cur_q8.ptr(0), self.sc.cur_q8.ptr(1))
            } else {
                self.launch_quantize_q8_1(x.ptr(0), self.sc.x_q8.ptr(0), 1, n_cols)?;
                self.launch_quantize_q8_1(x.ptr(1), self.sc.x_q8.ptr(1), 1, n_cols)?;
                (self.sc.x_q8.ptr(0), self.sc.x_q8.ptr(1))
            };
            let mut py0 = y.ptr(0);
            let mut py1 = y.ptr(1);
            let mut nr = n_rows as i32;
            let mut nc = n_cols as i32;
            if ggml_type == GgmlType::Q8_0 {
                let mut pb = 0u64;
                let mut args: [*mut c_void; 8] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px0 as *mut _ as *mut c_void,
                    &mut px1 as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut py0 as *mut _ as *mut c_void,
                    &mut py1 as *mut _ as *mut c_void,
                    &mut nr as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(self.stream.stream, self.k.mmvq2_q8_0, grid, block, 0, &mut args);
            }
            let func = match ggml_type {
                GgmlType::Q4K => self.k.mmvq2_q4_k,
                GgmlType::Q5K => self.k.mmvq2_q5_k,
                GgmlType::Q6K => self.k.mmvq2_q6_k,
                GgmlType::Q5_1 => self.k.mmvq2_q5_1,
                _ => unreachable!(),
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
            return self.ctx.launch_on(self.stream.stream, func, grid, block, 0, &mut args);
        }

        let mut pw = w_ptr;
        let mut px0 = x.ptr(0);
        let mut px1 = x.ptr(1);
        let mut py0 = y.ptr(0);
        let mut py1 = y.ptr(1);
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        if let Some(res) = self.try_launch_wide_gemv_k2(w_ptr, ggml_type, px0, px1, py0, py1, n_rows, n_cols) {
            return res;
        }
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

    pub(crate) fn launch_gemv2(
        &self,
        w: &GpuTensor<'ctx>,
        x: &DualBuf<'ctx>,
        y: &DualBuf<'ctx>,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        self.launch_gemv2_raw(w.buf.ptr, w.ggml_type, x, y, n_rows, n_cols)
    }

    /// Launch K=2 GEMV when `self.sc.x_q8.ptr(0/1)` have already been populated by a fused Q8_1 producer.
    pub(crate) fn launch_gemv2_q8_ready(
        &self,
        w: &GpuTensor<'ctx>,
        x_f32: &DualBuf<'ctx>,
        y: &DualBuf<'ctx>,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        if self.use_mmvq && Self::mmq_type_supported(w.ggml_type, n_cols) {
            let grid = [n_rows.div_ceil(4) as u32, 1, 1];
            let block = [128, 1, 1];
            let mut pw = w.buf.ptr;
            let mut px0 = self.sc.x_q8.ptr(0);
            let mut px1 = self.sc.x_q8.ptr(1);
            let mut py0 = y.ptr(0);
            let mut py1 = y.ptr(1);
            let mut nr = n_rows as i32;
            let mut nc = n_cols as i32;
            if w.ggml_type == GgmlType::Q8_0 {
                let mut pb = 0u64;
                let mut a: [*mut c_void; 8] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px0 as *mut _ as *mut c_void,
                    &mut px1 as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut py0 as *mut _ as *mut c_void,
                    &mut py1 as *mut _ as *mut c_void,
                    &mut nr as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(self.stream.stream, self.k.mmvq2_q8_0, grid, block, 0, &mut a);
            }
            let func = match w.ggml_type {
                GgmlType::Q4K => self.k.mmvq2_q4_k,
                GgmlType::Q5K => self.k.mmvq2_q5_k,
                GgmlType::Q6K => self.k.mmvq2_q6_k,
                GgmlType::Q5_1 => self.k.mmvq2_q5_1,
                _ => unreachable!(),
            };
            let mut a: [*mut c_void; 7] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px0 as *mut _ as *mut c_void,
                &mut px1 as *mut _ as *mut c_void,
                &mut py0 as *mut _ as *mut c_void,
                &mut py1 as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(self.stream.stream, func, grid, block, 0, &mut a);
        }
        self.launch_gemv2(w, x_f32, y, n_rows, n_cols)
    }

    pub(crate) fn launch_gemm_batch_raw(
        &self,
        w_ptr: CUdeviceptr,
        ggml_type: GgmlType,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        let s = self.stream.stream;
        let block = [128, 1, 1];
        if self.use_mmq && batch >= 8 && Self::mmq_type_supported(ggml_type, n_cols) {
            let mut pw = w_ptr;
            let mut px = if x_ptr == self.sc.batch.cur.ptr && n_cols == self.cfg.n_embd {
                self.sc.batch.cur_q8.ptr
            } else {
                self.launch_quantize_q8_1(x_ptr, self.sc.batch.x_q8.ptr, batch, n_cols)?;
                self.sc.batch.x_q8.ptr
            };
            let mut py = y_ptr;
            let mut nr = n_rows as i32;
            let mut nc = n_cols as i32;
            let mut bs = batch as i32;
            let grid = [n_rows.div_ceil(64) as u32, batch.div_ceil(32) as u32, 1];
            if ggml_type == GgmlType::Q8_0 {
                let mut pb = 0u64;
                let mut args: [*mut c_void; 7] = [
                    &mut pw as *mut _ as *mut c_void,
                    &mut px as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut nr as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                    &mut bs as *mut _ as *mut c_void,
                ];
                return self.ctx.launch_on(s, self.k.mmq_b_q8_0, grid, block, 0, &mut args);
            }
            let func = match ggml_type {
                GgmlType::Q4K => self.k.mmq_b_q4_k,
                GgmlType::Q5K => self.k.mmq_b_q5_k,
                GgmlType::Q6K => self.k.mmq_b_q6_k,
                GgmlType::Q5_1 => self.k.mmq_b_q5_1,
                _ => unreachable!(),
            };
            let mut args: [*mut c_void; 6] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(s, func, grid, block, 0, &mut args);
        }

        let mut pw = w_ptr;
        let mut px = x_ptr;
        let mut py = y_ptr;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let mut bs = batch as i32;
        let grid = [n_rows.div_ceil(4) as u32, batch.div_ceil(8) as u32, 1];

        if ggml_type == GgmlType::Q8_0 {
            let mut pb = 0u64;
            let mut args: [*mut c_void; 7] = [
                &mut pw as *mut _ as *mut c_void,
                &mut px as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut py as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(s, self.k.gemm_b_q8_0, grid, block, 0, &mut args);
        }
        let func = match ggml_type {
            GgmlType::Q4K => self.k.gemm_b_q4_k,
            GgmlType::Q5_0 => self.k.gemm_b_q5_0,
            GgmlType::Q5_1 => self.k.gemm_b_q5_1,
            GgmlType::Q5K => self.k.gemm_b_q5_k,
            GgmlType::Q6K => self.k.gemm_b_q6_k,
            GgmlType::Bf16 => self.k.gemm_b_bf16,
            GgmlType::F32 => self.k.gemm_b_f32,
            other => return Err(format!("unsupported batched GPU GEMM format {other:?}")),
        };
        let mut args: [*mut c_void; 6] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(s, func, grid, block, 0, &mut args)
    }

    pub(crate) fn launch_gemm_batch(
        &self,
        w: &GpuTensor<'ctx>,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        batch: usize,
    ) -> Result<(), String> {
        self.launch_gemm_batch_raw(w.buf.ptr, w.ggml_type, x_ptr, y_ptr, n_rows, n_cols, batch)
    }

    pub(crate) fn launch_hc_mix_k1(&self, res_hc_ptr: CUdeviceptr, hc: &GpuHcMixer<'ctx>, slot: usize) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let st = self.stream.stream;

        if self.use_mmvq && n_embd % 32 == 0 && self.hc_low_rank % 32 == 0 {
            {
                let mut px = res_hc_ptr;
                let mut pw = hc.norm.ptr;
                let mut po = self.sc.hc_xn.ptr(slot);
                let mut pq8 = self.sc.x_q8.ptr(slot);
                let mut ne = n_embd as i32;
                let mut eps = self.cfg.rms_eps;
                let mut a: [*mut c_void; 6] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pq8 as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_norm_q8_1, [mult as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            self.launch_gemv_q8_ready(&hc.down, self.sc.hc_xn.ptr(slot), self.sc.hc_lo.ptr(slot), slot, self.hc_low_rank, hc_dim)?;
            if let Some(ref inj) = hc.inject {
                self.launch_gemv_q8_ready(inj, self.sc.hc_xn.ptr(slot), self.sc.inject.ptr(slot), slot, mult, hc_dim)?;
            }
            {
                let mut plo = self.sc.hc_lo.ptr(slot);
                let mut pq8 = self.sc.x_q8.ptr(slot);
                let mut n = self.hc_low_rank as i32;
                let mut inv_hc = 1.0f32 / (mult as f32);
                let mut a: [*mut c_void; 4] = [
                    &mut plo as *mut _ as *mut c_void,
                    &mut pq8 as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                    &mut inv_hc as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_silu_q8_1, [(self.hc_low_rank / 32) as u32, 1, 1], [32, 1, 1], 0, &mut a)?;
            }
            self.launch_gemv_q8_ready(&hc.up, self.sc.hc_lo.ptr(slot), self.sc.hc_gate.ptr(slot), slot, hc_dim, self.hc_low_rank)?;
            let mut pxn = self.sc.hc_xn.ptr(slot);
            let mut pg = self.sc.hc_gate.ptr(slot);
            let mut pm = self.sc.cur.ptr(slot);
            let mut pq8 = self.sc.cur_q8.ptr(slot);
            let mut ne = n_embd as i32;
            let mut hm = mult as i32;
            let mut a: [*mut c_void; 6] = [
                &mut pxn as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pq8 as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut hm as *mut _ as *mut c_void,
            ];
            return self.ctx.launch_on(st, self.k.hc_mix_q8_1, [(n_embd / 32) as u32, 1, 1], [32, 1, 1], 0, &mut a);
        }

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
            if self.use_mmvq {
                self.launch_quantize_q8_1(self.sc.cur.ptr(slot), self.sc.cur_q8.ptr(slot), 1, n_embd)?;
            }
        }
        if let Some(ref inj) = hc.inject {
            self.launch_gemv(inj, self.sc.hc_xn.ptr(slot), self.sc.inject.ptr(slot), mult, hc_dim)?;
        }
        Ok(())
    }

    pub(crate) fn launch_hc_mix_k2(&self, hc: &GpuHcMixer<'ctx>) -> Result<(), String> {
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let st = self.stream.stream;

        if self.use_mmvq && n_embd % 32 == 0 && self.hc_low_rank % 32 == 0 {
            for slot in 0..2 {
                let mut px = self.sc.res_hc.ptr(slot);
                let mut pw = hc.norm.ptr;
                let mut po = self.sc.hc_xn.ptr(slot);
                let mut pq8 = self.sc.x_q8.ptr(slot);
                let mut ne = n_embd as i32;
                let mut eps = self.cfg.rms_eps;
                let mut a: [*mut c_void; 6] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut pq8 as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_norm_q8_1, [mult as u32, 1, 1], [256, 1, 1], 0, &mut a)?;
            }
            self.launch_gemv2_q8_ready(&hc.down, &self.sc.hc_xn, &self.sc.hc_lo, self.hc_low_rank, hc_dim)?;
            if let Some(ref inj) = hc.inject {
                self.launch_gemv2_q8_ready(inj, &self.sc.hc_xn, &self.sc.inject, mult, hc_dim)?;
            }
            for slot in 0..2 {
                let mut plo = self.sc.hc_lo.ptr(slot);
                let mut pq8 = self.sc.x_q8.ptr(slot);
                let mut n = self.hc_low_rank as i32;
                let mut inv_hc = 1.0f32 / (mult as f32);
                let mut a: [*mut c_void; 4] = [
                    &mut plo as *mut _ as *mut c_void,
                    &mut pq8 as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                    &mut inv_hc as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_silu_q8_1, [(self.hc_low_rank / 32) as u32, 1, 1], [32, 1, 1], 0, &mut a)?;
            }
            self.launch_gemv2_q8_ready(&hc.up, &self.sc.hc_lo, &self.sc.hc_gate, hc_dim, self.hc_low_rank)?;
            for slot in 0..2 {
                let mut pxn = self.sc.hc_xn.ptr(slot);
                let mut pg = self.sc.hc_gate.ptr(slot);
                let mut pm = self.sc.cur.ptr(slot);
                let mut pq8 = self.sc.cur_q8.ptr(slot);
                let mut ne = n_embd as i32;
                let mut hm = mult as i32;
                let mut a: [*mut c_void; 6] = [
                    &mut pxn as *mut _ as *mut c_void,
                    &mut pg as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pq8 as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut hm as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_mix_q8_1, [(n_embd / 32) as u32, 1, 1], [32, 1, 1], 0, &mut a)?;
            }
            return Ok(());
        }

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
        self.launch_gemv2(&hc.up, &self.sc.hc_lo, &self.sc.hc_gate, hc_dim, self.hc_low_rank)?;
        if self.use_mmvq && n_embd % 32 == 0 {
            for slot in 0..2 {
                let mut pxn = self.sc.hc_xn.ptr(slot);
                let mut pg = self.sc.hc_gate.ptr(slot);
                let mut pm = self.sc.cur.ptr(slot);
                let mut pq8 = self.sc.cur_q8.ptr(slot);
                let mut ne = n_embd as i32;
                let mut hm = mult as i32;
                let mut a: [*mut c_void; 6] = [
                    &mut pxn as *mut _ as *mut c_void,
                    &mut pg as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pq8 as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut hm as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(st, self.k.hc_mix_q8_1, [(n_embd / 32) as u32, 1, 1], [32, 1, 1], 0, &mut a)?;
            }
        } else {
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
            if self.use_mmvq {
                self.launch_quantize_q8_1(self.sc.cur.ptr(0), self.sc.cur_q8.ptr(0), 1, n_embd)?;
                self.launch_quantize_q8_1(self.sc.cur.ptr(1), self.sc.cur_q8.ptr(1), 1, n_embd)?;
            }
        }
        if let Some(ref inj) = hc.inject {
            self.launch_gemv2(inj, &self.sc.hc_xn, &self.sc.inject, mult, hc_dim)?;
        }
        Ok(())
    }

    pub(crate) fn launch_hc_combine(&self, res_hc_ptr: CUdeviceptr, block_out_ptr: CUdeviceptr, inject_ptr: CUdeviceptr) -> Result<(), String> {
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
}

#[cfg(test)]
mod tests {
    use super::partition_layers;

    #[test]
    fn partition_layers_handles_40_and_48_for_dual_and_tri() {
        assert_eq!(partition_layers(40, 3), vec![(0, 13), (13, 26), (26, 40)]);
        assert_eq!(partition_layers(40, 2), vec![(0, 20), (20, 40)]);
        assert_eq!(partition_layers(48, 3), vec![(0, 16), (16, 32), (32, 48)]);
        assert_eq!(partition_layers(48, 2), vec![(0, 24), (24, 48)]);
        assert_eq!(partition_layers(36, 3), vec![(0, 12), (12, 24), (24, 36)]);
        assert_eq!(partition_layers(38, 3), vec![(0, 12), (12, 25), (25, 38)]);
    }
}
