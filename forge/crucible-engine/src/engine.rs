//! V15 Accelerated Full `48`-Layer `125B` `Qwen3.8-Flash-Next` Hybrid Engine:
//! - GPU-Resident `HotExpertCache` `98 KiB` Slot Lookup Table + Fused 2D-Grid Indirect `sm_120` MoE
//!   (all `10` cached experts executed in `2` GPU launches across `1,600` CTAs / `170` SMs!)
//! - Zero-Bubble `CudaEvent` Miss-Flag Sync (`4 bytes` pinned DMA; zero CPU bounce on 100% cache hit!)
//! - Zero-Penalty `K=2` `MTP` Rejection Reuse (preserves exact post-`tok_0` `O(1)` CoW branch inside `K=2`
//!   so `REJECT` commits `tok_0` directly with ZERO `K=1` re-execution!)

use std::ffi::c_void;
use std::sync::Arc;

use crucible_runtime::gguf::{GgmlType, GgufFile, GgufValue};
use crucible_runtime::quant_k::row_byte_stride;
use crucible_runtime::qwen4_block::Qwen4Config;
use crucible_runtime::qwen_engine::f16_to_f32;

use crate::cuda_driver::{
    CUdeviceptr, CUfunction, CudaContext, CudaEvent, CudaGraphExec, CudaModule, CudaStream,
    DevBuf, PinnedBuf,
};
use crate::hot_cache::{
    compute_dynamic_cache_slots, compute_stage_slot_stride, plan_prewarm_layers,
    GpuHotExpertCache, EXPERTS_PER_LAYER, HOT_CACHE_VRAM_MARGIN_BYTES, MAX_CACHE_LAYERS,
};
use crate::moe_pool::MoeThreadPool;
use crate::paged_kv::{NATIVE_MAX_CTX, NATIVE_MAX_PAGES, QSA_POOL_RATIO, QSA_TOP_K_BLOCKS};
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

// Static `cuGraphExec` indirect slab pointer table layout (`121 <= 128` u64s = 1 KiB).
pub(crate) const MAX_GRAPH_SLABS: usize = 128;
pub(crate) const PLE_PTR_IDX: usize = 0;
pub(crate) const SSM_CONV_PTR_BASE: usize = 1; // up to 36 SSM layers: 1..37
pub(crate) const SSM_STATE_PTR_BASE: usize = 37; // up to 36 SSM layers: 37..73
pub(crate) const KV_K_PTR_BASE: usize = 73; // up to 12 KV layers: 73..85
pub(crate) const KV_V_PTR_BASE: usize = 85; // up to 12 KV layers: 85..97
pub(crate) const IDX_RAW_PTR_BASE: usize = 97; // up to 12 KV layers: 97..109
pub(crate) const IDX_POOL_PTR_BASE: usize = 109; // up to 12 KV layers: 109..121

// ===========================================================================
// Recycled Reference-Counted GPU VRAM O(1) Copy-on-Write Slab Pool
// ===========================================================================

// ===========================================================================
// GPU Weights & Scratch
// ===========================================================================

pub(crate) struct GpuTensor<'ctx> {
    pub(crate) buf: DevBuf<'ctx>,
    pub(crate) ggml_type: GgmlType,
}

#[derive(Clone, Copy)]
pub(crate) struct HostTensorView {
    pub(crate) off: usize,
    pub(crate) len: usize,
    pub(crate) ggml_type: GgmlType,
    pub(crate) row_bytes: usize,
}

pub(crate) struct GpuHcMixer<'ctx> {
    pub(crate) norm: DevBuf<'ctx>,
    pub(crate) down: GpuTensor<'ctx>,
    pub(crate) up: GpuTensor<'ctx>,
    pub(crate) inject: Option<GpuTensor<'ctx>>,
}

pub(crate) struct HybridMoe<'ctx> {
    pub(crate) gate_inp: GpuTensor<'ctx>,
    pub(crate) shexp_gate_inp: DevBuf<'ctx>,
    pub(crate) shexp_gate: GpuTensor<'ctx>,
    pub(crate) shexp_up: GpuTensor<'ctx>,
    pub(crate) shexp_down: GpuTensor<'ctx>,
    pub(crate) gate_exps: HostTensorView,
    pub(crate) up_exps: HostTensorView,
    pub(crate) down_exps: HostTensorView,
    pub(crate) up_off_in_slot: u64,
    pub(crate) down_off_in_slot: u64,
}

pub(crate) struct GpuSsmWeights<'ctx> {
    pub(crate) attn_qkv: GpuTensor<'ctx>,
    pub(crate) attn_gate: GpuTensor<'ctx>,
    pub(crate) ssm_conv1d: DevBuf<'ctx>,
    pub(crate) ssm_a: DevBuf<'ctx>,
    pub(crate) ssm_dt_bias: DevBuf<'ctx>,
    pub(crate) ssm_alpha: GpuTensor<'ctx>,
    pub(crate) ssm_beta: GpuTensor<'ctx>,
    pub(crate) ssm_norm: DevBuf<'ctx>,
    pub(crate) ssm_out: GpuTensor<'ctx>,
}

pub(crate) struct GpuFullAttnWeights<'ctx> {
    pub(crate) attn_q: GpuTensor<'ctx>,
    pub(crate) attn_k: GpuTensor<'ctx>,
    pub(crate) attn_v: GpuTensor<'ctx>,
    pub(crate) attn_q_norm: DevBuf<'ctx>,
    pub(crate) attn_k_norm: DevBuf<'ctx>,
    pub(crate) attn_output: GpuTensor<'ctx>,
    pub(crate) indexer_q_proj: GpuTensor<'ctx>,
    pub(crate) indexer_k_proj: GpuTensor<'ctx>,
    pub(crate) indexer_q_norm: DevBuf<'ctx>,
    pub(crate) indexer_k_norm: DevBuf<'ctx>,
    pub(crate) compress_ratio: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct FullAttnRefs {
    pub(crate) attn_q: (CUdeviceptr, GgmlType),
    pub(crate) attn_k: (CUdeviceptr, GgmlType),
    pub(crate) attn_v: (CUdeviceptr, GgmlType),
    pub(crate) attn_q_norm: CUdeviceptr,
    pub(crate) attn_k_norm: CUdeviceptr,
    pub(crate) attn_output: (CUdeviceptr, GgmlType),
    pub(crate) indexer_q_proj: (CUdeviceptr, GgmlType),
    pub(crate) indexer_k_proj: (CUdeviceptr, GgmlType),
    pub(crate) indexer_q_norm: CUdeviceptr,
    pub(crate) indexer_k_norm: CUdeviceptr,
    pub(crate) compress_ratio: usize,
}

impl<'ctx> GpuFullAttnWeights<'ctx> {
    pub(crate) fn refs(&self) -> FullAttnRefs {
        FullAttnRefs {
            attn_q: (self.attn_q.buf.ptr, self.attn_q.ggml_type),
            attn_k: (self.attn_k.buf.ptr, self.attn_k.ggml_type),
            attn_v: (self.attn_v.buf.ptr, self.attn_v.ggml_type),
            attn_q_norm: self.attn_q_norm.ptr,
            attn_k_norm: self.attn_k_norm.ptr,
            attn_output: (self.attn_output.buf.ptr, self.attn_output.ggml_type),
            indexer_q_proj: (self.indexer_q_proj.buf.ptr, self.indexer_q_proj.ggml_type),
            indexer_k_proj: (self.indexer_k_proj.buf.ptr, self.indexer_k_proj.ggml_type),
            indexer_q_norm: self.indexer_q_norm.ptr,
            indexer_k_norm: self.indexer_k_norm.ptr,
            compress_ratio: self.compress_ratio,
        }
    }
}

pub(crate) enum GpuMixer<'ctx> {
    Ssm { ssm_slot: usize, w: GpuSsmWeights<'ctx> },
    FullAttn { kv_slot: usize, w: GpuFullAttnWeights<'ctx> },
}

pub(crate) struct HybridLayer<'ctx> {
    pub(crate) hc_attn: GpuHcMixer<'ctx>,
    pub(crate) mixer: GpuMixer<'ctx>,
    pub(crate) hc_ffn: GpuHcMixer<'ctx>,
    pub(crate) moe: HybridMoe<'ctx>,
}

pub(crate) struct HybridPle<'ctx> {
    pub(crate) layer_idx: usize,
    pub(crate) ngram_size: usize,
    pub(crate) heads_per_ngram: usize,
    pub(crate) head_dim: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) eos_token_id: u32,
    pub(crate) multipliers: Vec<u64>,
    pub(crate) head_offsets: Vec<u64>,
    pub(crate) head_vocab_sizes: Vec<u64>,
    pub(crate) table_off: usize,
    pub(crate) table_len: usize,
    pub(crate) ple_key: GpuTensor<'ctx>,
    pub(crate) ple_value: GpuTensor<'ctx>,
    pub(crate) ple_norm_key: DevBuf<'ctx>,
    pub(crate) ple_norm_query: DevBuf<'ctx>,
    pub(crate) ple_norm_conv: DevBuf<'ctx>,
    pub(crate) ple_conv1d: DevBuf<'ctx>,
}

pub(crate) struct HybridMtp<'ctx> {
    pub(crate) enorm: DevBuf<'ctx>,
    pub(crate) hnorm: DevBuf<'ctx>,
    pub(crate) eh_proj: GpuTensor<'ctx>,
    pub(crate) block: HybridLayer<'ctx>,
}

pub(crate) struct Kernels {
    pub(crate) gemv_q8_0: CUfunction,
    pub(crate) gemv_q4_k: CUfunction,
    pub(crate) gemv_q5_0: CUfunction,
    pub(crate) gemv_q5_1: CUfunction,
    pub(crate) gemv_q5_k: CUfunction,
    pub(crate) gemv_q6_k: CUfunction,
    pub(crate) gemv_iq4_nl: CUfunction,
    pub(crate) gemv_bf16: CUfunction,
    pub(crate) gemv_f32: CUfunction,
    pub(crate) gemv2_q8_0: CUfunction,
    pub(crate) gemv2_q4_k: CUfunction,
    pub(crate) gemv2_q5_0: CUfunction,
    pub(crate) gemv2_q5_1: CUfunction,
    pub(crate) gemv2_q5_k: CUfunction,
    pub(crate) gemv2_q6_k: CUfunction,
    pub(crate) gemv2_bf16: CUfunction,
    pub(crate) gemv2_f32: CUfunction,
    pub(crate) moe_lookup_slots: CUfunction,
    pub(crate) moe_lookup_slots_accum: CUfunction,
    pub(crate) moe_ind_gu_q4k: CUfunction,
    pub(crate) moe_ind_gu_q5k: CUfunction,
    pub(crate) moe_ind_dn_q51: CUfunction,
    pub(crate) moe_ind_dn_q80: CUfunction,
    pub(crate) hc_norm: CUfunction,
    pub(crate) hc_silu: CUfunction,
    pub(crate) hc_mix: CUfunction,
    pub(crate) hc_combine: CUfunction,
    pub(crate) gdn_rec: CUfunction,
    pub(crate) qsa_score: CUfunction,
    pub(crate) qsa_mask: CUfunction,
    pub(crate) qsa_gqa: CUfunction,
    pub(crate) moe_router: CUfunction,
    pub(crate) rmsnorm: CUfunction,
    pub(crate) swiglu: CUfunction,
    pub(crate) hc_bcast: CUfunction,
    pub(crate) ssm_conv: CUfunction,
    pub(crate) split_q: CUfunction,
    pub(crate) head_rope: CUfunction,
    pub(crate) kv_append: CUfunction,
    pub(crate) qsa_pool4: CUfunction,
    pub(crate) attn_gate: CUfunction,
    pub(crate) moe_merge: CUfunction,
    pub(crate) ple_gate: CUfunction,
    pub(crate) ple_conv: CUfunction,
    pub(crate) mtp_cat: CUfunction,
    pub(crate) argmax1: CUfunction,
    pub(crate) argmax2: CUfunction,
    // V17 static `cuGraphExec` indirect/dynamic kernels + live blk.47 LoRA forward
    pub(crate) ple_conv_ind: CUfunction,
    pub(crate) ssm_conv_ind: CUfunction,
    pub(crate) gdn_rec_ind: CUfunction,
    pub(crate) split_q_dyn: CUfunction,
    pub(crate) head_rope_dyn: CUfunction,
    pub(crate) qsa_pool4_ind: CUfunction,
    pub(crate) kv_append_ind: CUfunction,
    pub(crate) qsa_gqa_ind: CUfunction,
    pub(crate) copy_slab_ind: CUfunction,
    pub(crate) lora_fwd_a: CUfunction,
    pub(crate) lora_fwd_b_add: CUfunction,
    // V21 batched prompt-chunk prefill GEMM, HC/MoE, and lazy paged FP16 KV + QSA Top-2048 kernels
    pub(crate) gemm_b_q8_0: CUfunction,
    pub(crate) gemm_b_q4_k: CUfunction,
    pub(crate) gemm_b_q5_0: CUfunction,
    pub(crate) gemm_b_q5_1: CUfunction,
    pub(crate) gemm_b_q5_k: CUfunction,
    pub(crate) gemm_b_q6_k: CUfunction,
    pub(crate) gemm_b_bf16: CUfunction,
    pub(crate) gemm_b_f32: CUfunction,
    pub(crate) hc_bcast_b: CUfunction,
    pub(crate) hc_norm_b: CUfunction,
    pub(crate) hc_silu_b: CUfunction,
    pub(crate) hc_mix_b: CUfunction,
    pub(crate) hc_combine_b: CUfunction,
    pub(crate) swiglu_b: CUfunction,
    pub(crate) moe_router_b: CUfunction,
    pub(crate) moe_lookup_b: CUfunction,
    pub(crate) moe_ind_gu_b_q4k: CUfunction,
    pub(crate) moe_ind_gu_b_q5k: CUfunction,
    pub(crate) moe_ind_dn_b_q51: CUfunction,
    pub(crate) moe_ind_dn_b_q80: CUfunction,
    pub(crate) moe_merge_b: CUfunction,
    pub(crate) kv_append_pf16: CUfunction,
    pub(crate) kv_append_pf16_ind: CUfunction,
    pub(crate) qsa_pool4_pf16: CUfunction,
    pub(crate) qsa_pool4_pf16_ind: CUfunction,
    pub(crate) qsa_score_pf16: CUfunction,
    pub(crate) qsa_gqa_pf16: CUfunction,
    pub(crate) qsa_gqa_pf16_ind: CUfunction,
    // V22 batched SSM + batched paged FP16 FullAttn/QSA kernels
    pub(crate) ssm_conv_b: CUfunction,
    pub(crate) gdn_rec_b: CUfunction,
    pub(crate) split_q_b: CUfunction,
    pub(crate) head_rope_b: CUfunction,
    pub(crate) kv_append_pf16_b: CUfunction,
    pub(crate) qsa_pool4_pf16_b: CUfunction,
    pub(crate) qsa_score_pf16_b: CUfunction,
    pub(crate) qsa_gqa_pf16_b: CUfunction,
    // V35 Q8_1 + __dp4a MMVQ + INT8 Tensor Core MMQ + GPU expert-grouped MoE + in-graph GPU QSA
    pub(crate) quantize_q8_1_b: CUfunction,
    pub(crate) mmvq_q8_0: CUfunction,
    pub(crate) mmvq_q4_k: CUfunction,
    pub(crate) mmvq_q5_k: CUfunction,
    pub(crate) mmvq_q6_k: CUfunction,
    pub(crate) mmvq_q5_1: CUfunction,
    pub(crate) mmvq2_q8_0: CUfunction,
    pub(crate) mmvq2_q4_k: CUfunction,
    pub(crate) mmvq2_q5_k: CUfunction,
    pub(crate) mmvq2_q6_k: CUfunction,
    pub(crate) mmvq2_q5_1: CUfunction,
    pub(crate) moe_ind_gu_q4k_dp4a: CUfunction,
    pub(crate) moe_ind_gu_q5k_dp4a: CUfunction,
    pub(crate) moe_ind_dn_q51_dp4a: CUfunction,
    pub(crate) moe_ind_dn_q80_dp4a: CUfunction,
    pub(crate) mmq_b_q4_k: CUfunction,
    pub(crate) mmq_b_q5_k: CUfunction,
    pub(crate) mmq_b_q8_0: CUfunction,
    pub(crate) mmq_b_q5_1: CUfunction,
    pub(crate) mmq_b_q6_k: CUfunction,
    pub(crate) moe_group_tokens: CUfunction,
    pub(crate) moe_grouped_gu_q4k: CUfunction,
    pub(crate) moe_grouped_gu_q5k: CUfunction,
    pub(crate) moe_grouped_dn_q51: CUfunction,
    pub(crate) moe_grouped_dn_q80: CUfunction,
    pub(crate) moe_grouped_reduce: CUfunction,
    pub(crate) qsa_score_pf16_dyn: CUfunction,
    pub(crate) qsa_select_top_k: CUfunction,
    pub(crate) qsa_gqa_pf16_dyn_ind: CUfunction,
    pub(crate) gdn_rec_ind_cow: CUfunction,
}

pub(crate) struct BatchScratch<'ctx> {
    pub(crate) embd: DevBuf<'ctx>,
    pub(crate) res_hc: DevBuf<'ctx>,
    pub(crate) hc_xn: DevBuf<'ctx>,
    pub(crate) hc_lo: DevBuf<'ctx>,
    pub(crate) hc_gate: DevBuf<'ctx>,
    pub(crate) cur: DevBuf<'ctx>,
    pub(crate) inject: DevBuf<'ctx>,
    pub(crate) qkv: DevBuf<'ctx>,
    pub(crate) z_gate: DevBuf<'ctx>,
    pub(crate) alpha: DevBuf<'ctx>,
    pub(crate) beta: DevBuf<'ctx>,
    pub(crate) y_inner: DevBuf<'ctx>,
    pub(crate) q_and_gate: DevBuf<'ctx>,
    pub(crate) k: DevBuf<'ctx>,
    pub(crate) v: DevBuf<'ctx>,
    pub(crate) attn_out: DevBuf<'ctx>,
    pub(crate) idx_k: DevBuf<'ctx>,
    pub(crate) idx_q: DevBuf<'ctx>,
    pub(crate) idx_scores: DevBuf<'ctx>,
    pub(crate) kept_blocks: DevBuf<'ctx>,
    pub(crate) layer_out: DevBuf<'ctx>,
    pub(crate) router_logits: DevBuf<'ctx>,
    pub(crate) top_ids: DevBuf<'ctx>,
    pub(crate) top_wts: DevBuf<'ctx>,
    pub(crate) hit_slots: DevBuf<'ctx>,
    pub(crate) miss_cnts: DevBuf<'ctx>,
    pub(crate) shexp_g: DevBuf<'ctx>,
    pub(crate) shexp_u: DevBuf<'ctx>,
    pub(crate) shexp_d: DevBuf<'ctx>,
    pub(crate) ind_inter: DevBuf<'ctx>,
    pub(crate) moe_gpu_acc: DevBuf<'ctx>,
    pub(crate) moe_cpu: DevBuf<'ctx>,
    pub(crate) ple_emb: DevBuf<'ctx>,
    pub(crate) cur_q8: DevBuf<'ctx>,
    pub(crate) x_q8: DevBuf<'ctx>,
    pub(crate) moe_offsets: DevBuf<'ctx>,
    pub(crate) moe_sorted_toks: DevBuf<'ctx>,
    pub(crate) moe_sorted_k: DevBuf<'ctx>,
    pub(crate) moe_sorted_wts: DevBuf<'ctx>,
    pub(crate) grouped_inter_q8: DevBuf<'ctx>,
    pub(crate) moe_dn_tmp: DevBuf<'ctx>,
}

pub(crate) struct DualBuf<'ctx> {
    pub(crate) b: [DevBuf<'ctx>; 2],
}

impl<'ctx> DualBuf<'ctx> {
    pub(crate) fn alloc(ctx: &'ctx CudaContext, nbytes: usize) -> Result<Self, String> {
        Ok(Self {
            b: [ctx.alloc_zeroed(nbytes)?, ctx.alloc_zeroed(nbytes)?],
        })
    }
    #[inline]
    pub(crate) fn ptr(&self, s: usize) -> CUdeviceptr {
        self.b[s].ptr
    }
}

pub(crate) struct Scratch<'ctx> {
    pub(crate) embd: DualBuf<'ctx>,
    pub(crate) res_hc: DualBuf<'ctx>,
    pub(crate) hc_xn: DualBuf<'ctx>,
    pub(crate) hc_lo: DualBuf<'ctx>,
    pub(crate) hc_gate: DualBuf<'ctx>,
    pub(crate) cur: DualBuf<'ctx>,
    pub(crate) inject: DualBuf<'ctx>,
    pub(crate) qkv: DualBuf<'ctx>,
    pub(crate) conv_out: DevBuf<'ctx>,
    pub(crate) z_gate: DualBuf<'ctx>,
    pub(crate) alpha: DualBuf<'ctx>,
    pub(crate) beta: DualBuf<'ctx>,
    pub(crate) y_inner: DualBuf<'ctx>,
    pub(crate) q_and_gate: DualBuf<'ctx>,
    pub(crate) q: DevBuf<'ctx>,
    pub(crate) attn_gate: DevBuf<'ctx>,
    pub(crate) k: DualBuf<'ctx>,
    pub(crate) v: DualBuf<'ctx>,
    pub(crate) attn_out: DualBuf<'ctx>,
    pub(crate) idx_k: DualBuf<'ctx>,
    pub(crate) idx_q: DevBuf<'ctx>,
    pub(crate) idx_scores: DevBuf<'ctx>,
    pub(crate) kept_blocks: DevBuf<'ctx>,
    pub(crate) qsa_n_kept: DevBuf<'ctx>,
    pub(crate) cur_q8: DualBuf<'ctx>,
    pub(crate) x_q8: DualBuf<'ctx>,
    pub(crate) ind_inter_q8: DualBuf<'ctx>,
    pub(crate) kv_k_ptrs0: Vec<DevBuf<'ctx>>,
    pub(crate) kv_v_ptrs0: Vec<DevBuf<'ctx>>,
    pub(crate) idx_ptrs0: Vec<DevBuf<'ctx>>,
    pub(crate) kv_k_ptrs1: Vec<DevBuf<'ctx>>,
    pub(crate) kv_v_ptrs1: Vec<DevBuf<'ctx>>,
    pub(crate) idx_ptrs1: Vec<DevBuf<'ctx>>,
    pub(crate) layer_out: DualBuf<'ctx>,
    pub(crate) router_logits: DualBuf<'ctx>,
    pub(crate) top_ids: DualBuf<'ctx>,
    pub(crate) top_wts: DualBuf<'ctx>,
    pub(crate) hit_slots: DualBuf<'ctx>,
    pub(crate) miss_cnt: DualBuf<'ctx>,
    pub(crate) total_misses: DevBuf<'ctx>,
    pub(crate) shexp_g: DualBuf<'ctx>,
    pub(crate) shexp_u: DualBuf<'ctx>,
    pub(crate) shexp_d: DualBuf<'ctx>,
    pub(crate) ind_inter: DualBuf<'ctx>, // [top_k * n_ff] per token slot!
    pub(crate) moe_gpu_acc: DualBuf<'ctx>,
    pub(crate) moe_cpu: DualBuf<'ctx>,
    pub(crate) ple_emb: DualBuf<'ctx>,
    pub(crate) ple_key_raw: DevBuf<'ctx>,
    pub(crate) ple_val_raw: DevBuf<'ctx>,
    pub(crate) ple_key: DevBuf<'ctx>,
    pub(crate) ple_query: DevBuf<'ctx>,
    pub(crate) ple_gated: DevBuf<'ctx>,
    pub(crate) ple_normed: DevBuf<'ctx>,
    pub(crate) step_meta: DevBuf<'ctx>,   // [2] i32 = [pos0, pos1]
    pub(crate) ptrs_snap: DevBuf<'ctx>,   // [MAX_GRAPH_SLABS] u64
    pub(crate) ptrs0: DevBuf<'ctx>,       // [MAX_GRAPH_SLABS] u64
    pub(crate) ptrs1: DevBuf<'ctx>,       // [MAX_GRAPH_SLABS] u64
    pub(crate) lora_mid: DevBuf<'ctx>,    // [64] f32 scratch for live blk.47 LoRA
    pub(crate) logits: DualBuf<'ctx>,
    pub(crate) arg_vals: DevBuf<'ctx>,
    pub(crate) arg_idxs: DevBuf<'ctx>,
    pub(crate) arg_out_v: DualBuf<'ctx>,
    pub(crate) arg_out_i: DualBuf<'ctx>,
    pub(crate) mtp_enorm: DevBuf<'ctx>,
    pub(crate) mtp_hnorm: DevBuf<'ctx>,
    pub(crate) mtp_eh_cat: DevBuf<'ctx>,
    pub(crate) mtp_res_hc: DevBuf<'ctx>,
    pub(crate) batch: BatchScratch<'ctx>,
}

pub(crate) struct PinnedBounce<'ctx> {
    pub(crate) embd: [PinnedBuf<'ctx, f32>; 2],
    pub(crate) ple_emb: [PinnedBuf<'ctx, f32>; 2],
    pub(crate) cur_ffn: [PinnedBuf<'ctx, f32>; 2],
    pub(crate) moe_out: [PinnedBuf<'ctx, f32>; 2],
    pub(crate) top_ids: [PinnedBuf<'ctx, i32>; 2],
    pub(crate) top_wts: [PinnedBuf<'ctx, f32>; 2],
    pub(crate) miss_cnt: [PinnedBuf<'ctx, i32>; 2],
    pub(crate) total_misses: PinnedBuf<'ctx, i32>,
    pub(crate) arg_i: [PinnedBuf<'ctx, i32>; 2],
    pub(crate) logits: PinnedBuf<'ctx, f32>,
    pub(crate) step_meta: PinnedBuf<'ctx, i32>,
    pub(crate) ptrs_snap: PinnedBuf<'ctx, u64>,
    pub(crate) ptrs0: PinnedBuf<'ctx, u64>,
    pub(crate) ptrs1: PinnedBuf<'ctx, u64>,
    pub(crate) kv_k_ptrs0: Vec<PinnedBuf<'ctx, u64>>,
    pub(crate) kv_v_ptrs0: Vec<PinnedBuf<'ctx, u64>>,
    pub(crate) idx_ptrs0: Vec<PinnedBuf<'ctx, u64>>,
    pub(crate) kv_k_ptrs1: Vec<PinnedBuf<'ctx, u64>>,
    pub(crate) kv_v_ptrs1: Vec<PinnedBuf<'ctx, u64>>,
    pub(crate) idx_ptrs1: Vec<PinnedBuf<'ctx, u64>>,
    pub(crate) idx_scores: PinnedBuf<'ctx, f32>,
    pub(crate) kept_blocks: PinnedBuf<'ctx, i32>,
    pub(crate) b_embd: PinnedBuf<'ctx, f32>,
    pub(crate) b_ple_emb: PinnedBuf<'ctx, f32>,
    pub(crate) b_cur_ffn: PinnedBuf<'ctx, f32>,
    pub(crate) b_moe_out: PinnedBuf<'ctx, f32>,
    pub(crate) b_top_ids: PinnedBuf<'ctx, i32>,
    pub(crate) b_top_wts: PinnedBuf<'ctx, f32>,
    pub(crate) b_hit_slots: PinnedBuf<'ctx, i32>,
    pub(crate) b_miss_cnts: PinnedBuf<'ctx, i32>,
    pub(crate) b_kept_blocks: PinnedBuf<'ctx, i32>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct StepTelemetry {
    pub next_token: u32,
    pub total_ms: f64,
    pub cpu_launch_ms: f64,
    pub graph_launch_us: f64,
    pub cpu_miss_ms: f64,
    pub sync_wait_ms: f64,
    pub peak_rss_mib: f64,
    pub fast_path_hit: bool,
    pub logits: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct K2StepTelemetry {
    pub target_1: u32,
    pub bonus_2: u32,
    pub cpu_launch_ms: f64,
    pub graph_launch_us: f64,
    pub peak_rss_mib: f64,
    pub fast_path_hit: bool,
}

#[derive(Debug, Clone)]
pub struct MtpDraftResult {
    pub draft_token: u32,
    pub mtp_ms: f64,
}

/// Captured frozen pre-`blk.47` + routed-MoE activations for a single token (Deliverable 2B).
#[derive(Debug, Clone)]
pub struct Blk47CapturedStep {
    pub res_in: Vec<f32>,      // [10240]
    pub inject_attn: Vec<f32>, // [4]
    pub attn_out: Vec<f32>,    // [6144]
    pub moe_routed: Vec<f32>,  // [2560]
}

/// Live Rank-16 `LoRA` adapter attached to `blk.47.attn_output` and `blk.47.ffn_down_shexp`.
pub struct Blk47LoraWeights<'ctx> {
    pub attn_a: DevBuf<'ctx>,  // [rank * 6144]
    pub attn_b: DevBuf<'ctx>,  // [2560 * rank]
    pub shexp_a: DevBuf<'ctx>, // [rank * 640]
    pub shexp_b: DevBuf<'ctx>, // [2560 * rank]
    pub rank: usize,
    pub scale: f32,
}

/// Raw device pointers to already-uploaded `125B` `blk.47` + `output_hc` + `LM head` weights.
#[derive(Debug, Clone, Copy)]
pub struct Blk47WeightRefs {
    pub attn_output_ptr: CUdeviceptr,
    pub hc_ffn_norm_ptr: CUdeviceptr,
    pub hc_ffn_down_ptr: CUdeviceptr,
    pub hc_ffn_up_ptr: CUdeviceptr,
    pub hc_ffn_inject_ptr: CUdeviceptr,
    pub shexp_gate_inp_ptr: CUdeviceptr,
    pub shexp_gate_ptr: CUdeviceptr,
    pub shexp_up_ptr: CUdeviceptr,
    pub shexp_down_ptr: CUdeviceptr,
    pub output_hc_norm_ptr: CUdeviceptr,
    pub output_hc_down_ptr: CUdeviceptr,
    pub output_hc_up_ptr: CUdeviceptr,
    pub output_weight_ptr: CUdeviceptr,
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
    pub(crate) token_embd_off: usize,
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
    /// Per-GPU live GDDR7 KV page-pair budget (`1` pair = `32 KiB` FP16 K+V). `usize::MAX` = unlimited.
    pub kv_vram_page_budget: usize,
    /// Total K+V page slabs spilled from GDDR7 to host DDR5 (`PagedKvSlot::SpilledHost`).
    pub kv_pages_spilled_to_ddr5: u64,
    /// Total K+V page slabs hydrated back from host DDR5 into GDDR7 on demand.
    pub kv_pages_hydrated_from_ddr5: u64,
    pub(crate) kv_access_clock: u64,
    /// V35: enable `Q8_1` + `__dp4a` `MMVQ` decode kernels (`true` by default; `CRUCIBLE_DISABLE_MMVQ=1` disables).
    pub use_mmvq: bool,
    /// V35: enable `Q8_1` + Blackwell INT8 Tensor Core `MMQ` & expert-grouped MoE prefill (`true` by default).
    pub use_mmq: bool,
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

fn upload_gpu_tensor<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    name: &str,
) -> Result<GpuTensor<'ctx>, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let len = slice.len();
    let buf = ctx.upload_bytes(slice)?;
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
) -> Result<DevBuf<'ctx>, String> {
    let (_, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let len = slice.len();
    let buf = ctx.upload_bytes(slice)?;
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
) -> Result<GpuHcMixer<'ctx>, String> {
    Ok(GpuHcMixer {
        norm: upload_f32_tensor(ctx, gguf, norm_name)?,
        down: upload_gpu_tensor(ctx, gguf, down_name)?,
        up: upload_gpu_tensor(ctx, gguf, up_name)?,
        inject: match inject_name {
            Some(n) => Some(upload_gpu_tensor(ctx, gguf, n)?),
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

impl<'ctx> HybridQwen4V17Engine<'ctx> {
    pub fn load(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
        cpu_threads: usize,
        hot_cache_slots: usize,
    ) -> Result<Self, String> {
        let block_count = gguf
            .metadata
            .get("qwen4exp.block_count")
            .and_then(GgufValue::as_u64)
            .ok_or("missing qwen4exp.block_count")? as usize;
        let nextn = gguf
            .metadata
            .get("qwen4exp.nextn_predict_layers")
            .and_then(GgufValue::as_u64)
            .unwrap_or(1) as usize;
        let n_trunk = block_count.saturating_sub(nextn);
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
        let ev_lookup = ctx.create_event()?;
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
            moe_lookup_slots: module.get_fn("moe_lookup_slots_sm120")?,
            moe_lookup_slots_accum: module.get_fn("moe_lookup_slots_accum_sm120")?,
            moe_ind_gu_q4k: module.get_fn("moe_indirect_gate_up_swiglu_q4_k_sm120")?,
            moe_ind_gu_q5k: module.get_fn("moe_indirect_gate_up_swiglu_q5_k_sm120")?,
            moe_ind_dn_q51: module.get_fn("moe_indirect_down_reduce_q5_1_sm120")?,
            moe_ind_dn_q80: module.get_fn("moe_indirect_down_reduce_q8_0_sm120")?,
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
            moe_merge: module.get_fn("moe_merge_shexp_sm120")?,
            ple_gate: module.get_fn("ple_gate_sm120")?,
            ple_conv: module.get_fn("ple_dilated_conv_add_sm120")?,
            mtp_cat: module.get_fn("mtp_concat_eh_sm120")?,
            argmax1: module.get_fn("argmax_f32_stage1_sm120")?,
            argmax2: module.get_fn("argmax_f32_stage2_sm120")?,
            ple_conv_ind: module.get_fn("ple_dilated_conv_add_ind_sm120")?,
            ssm_conv_ind: module.get_fn("ssm_conv1d_silu_ind_sm120")?,
            gdn_rec_ind: module.get_fn("gdn_recurrence_ind_sm120")?,
            split_q_dyn: module.get_fn("qwen4_split_q_gate_norm_rope_dyn_sm120")?,
            head_rope_dyn: module.get_fn("head_rmsnorm_partial_rope_dyn_sm120")?,
            qsa_pool4_ind: module.get_fn("qsa_pool4_norm_rope_ind_sm120")?,
            kv_append_ind: module.get_fn("kv_append_ind_sm120")?,
            qsa_gqa_ind: module.get_fn("qsa_sparse_gqa_ind_sm120")?,
            copy_slab_ind: module.get_fn("copy_slab_ind_sm120")?,
            lora_fwd_a: module.get_fn("lora_fwd_a_sm120")?,
            lora_fwd_b_add: module.get_fn("lora_fwd_b_add_sm120")?,
            gemm_b_q8_0: module.get_fn("gemm_batch_q8_0_sm120")?,
            gemm_b_q4_k: module.get_fn("gemm_batch_q4_k_sm120")?,
            gemm_b_q5_0: module.get_fn("gemm_batch_q5_0_sm120")?,
            gemm_b_q5_1: module.get_fn("gemm_batch_q5_1_sm120")?,
            gemm_b_q5_k: module.get_fn("gemm_batch_q5_k_sm120")?,
            gemm_b_q6_k: module.get_fn("gemm_batch_q6_k_sm120")?,
            gemm_b_bf16: module.get_fn("gemm_batch_bf16_sm120")?,
            gemm_b_f32: module.get_fn("gemm_batch_f32_sm120")?,
            hc_bcast_b: module.get_fn("hc_broadcast_embd_batch_sm120")?,
            hc_norm_b: module.get_fn("hc_4stream_norm_batch_sm120")?,
            hc_silu_b: module.get_fn("hc_4stream_silu_scale_batch_sm120")?,
            hc_mix_b: module.get_fn("hc_4stream_mix_batch_sm120")?,
            hc_combine_b: module.get_fn("hc_4stream_combine_batch_sm120")?,
            swiglu_b: module.get_fn("swiglu_mul_batch_sm120")?,
            moe_router_b: module.get_fn("moe_router_top10_batch_sm120")?,
            moe_lookup_b: module.get_fn("moe_lookup_slots_batch_sm120")?,
            moe_ind_gu_b_q4k: module.get_fn("moe_indirect_gate_up_swiglu_batch_q4_k_sm120")?,
            moe_ind_gu_b_q5k: module.get_fn("moe_indirect_gate_up_swiglu_batch_q5_k_sm120")?,
            moe_ind_dn_b_q51: module.get_fn("moe_indirect_down_reduce_batch_q5_1_sm120")?,
            moe_ind_dn_b_q80: module.get_fn("moe_indirect_down_reduce_batch_q8_0_sm120")?,
            moe_merge_b: module.get_fn("moe_merge_shexp_batch_sm120")?,
            kv_append_pf16: module.get_fn("kv_append_paged_f16_sm120")?,
            kv_append_pf16_ind: module.get_fn("kv_append_paged_f16_ind_sm120")?,
            qsa_pool4_pf16: module.get_fn("qsa_pool4_paged_f16_sm120")?,
            qsa_pool4_pf16_ind: module.get_fn("qsa_pool4_paged_f16_ind_sm120")?,
            qsa_score_pf16: module.get_fn("qsa_score_blocks_paged_f16_sm120")?,
            qsa_gqa_pf16: module.get_fn("qsa_sparse_gqa_paged_f16_sm120")?,
            qsa_gqa_pf16_ind: module.get_fn("qsa_sparse_gqa_paged_f16_ind_sm120")?,
            ssm_conv_b: module.get_fn("ssm_conv1d_silu_batch_sm120")?,
            gdn_rec_b: module.get_fn("gdn_recurrence_batch_sm120")?,
            split_q_b: module.get_fn("qwen4_split_q_gate_norm_rope_batch_sm120")?,
            head_rope_b: module.get_fn("head_rmsnorm_partial_rope_batch_sm120")?,
            kv_append_pf16_b: module.get_fn("kv_append_paged_f16_batch_sm120")?,
            qsa_pool4_pf16_b: module.get_fn("qsa_pool4_paged_f16_batch_sm120")?,
            qsa_score_pf16_b: module.get_fn("qsa_score_blocks_paged_f16_batch_sm120")?,
            qsa_gqa_pf16_b: module.get_fn("qsa_sparse_gqa_paged_f16_batch_sm120")?,
            quantize_q8_1_b: module.get_fn("quantize_q8_1_batch_sm120")?,
            mmvq_q8_0: module.get_fn("mmvq_q8_0_sm120")?,
            mmvq_q4_k: module.get_fn("mmvq_q4_k_sm120")?,
            mmvq_q5_k: module.get_fn("mmvq_q5_k_sm120")?,
            mmvq_q6_k: module.get_fn("mmvq_q6_k_sm120")?,
            mmvq_q5_1: module.get_fn("mmvq_q5_1_sm120")?,
            mmvq2_q8_0: module.get_fn("mmvq2_q8_0_sm120")?,
            mmvq2_q4_k: module.get_fn("mmvq2_q4_k_sm120")?,
            mmvq2_q5_k: module.get_fn("mmvq2_q5_k_sm120")?,
            mmvq2_q6_k: module.get_fn("mmvq2_q6_k_sm120")?,
            mmvq2_q5_1: module.get_fn("mmvq2_q5_1_sm120")?,
            moe_ind_gu_q4k_dp4a: module.get_fn("moe_ind_gu_q4k_dp4a_sm120")?,
            moe_ind_gu_q5k_dp4a: module.get_fn("moe_ind_gu_q5k_dp4a_sm120")?,
            moe_ind_dn_q51_dp4a: module.get_fn("moe_ind_dn_q51_dp4a_sm120")?,
            moe_ind_dn_q80_dp4a: module.get_fn("moe_ind_dn_q80_dp4a_sm120")?,
            mmq_b_q4_k: module.get_fn("mmq_batch_q4_k_sm120")?,
            mmq_b_q5_k: module.get_fn("mmq_batch_q5_k_sm120")?,
            mmq_b_q8_0: module.get_fn("mmq_batch_q8_0_sm120")?,
            mmq_b_q5_1: module.get_fn("mmq_batch_q5_1_sm120")?,
            mmq_b_q6_k: module.get_fn("mmq_batch_q6_k_sm120")?,
            moe_group_tokens: module.get_fn("moe_group_tokens_sm120")?,
            moe_grouped_gu_q4k: module.get_fn("moe_grouped_gu_q4k_sm120")?,
            moe_grouped_gu_q5k: module.get_fn("moe_grouped_gu_q5k_sm120")?,
            moe_grouped_dn_q51: module.get_fn("moe_grouped_dn_q51_sm120")?,
            moe_grouped_dn_q80: module.get_fn("moe_grouped_dn_q80_sm120")?,
            moe_grouped_reduce: module.get_fn("moe_grouped_reduce_sm120")?,
            qsa_score_pf16_dyn: module.get_fn("qsa_score_blocks_paged_f16_dyn_sm120")?,
            qsa_select_top_k: module.get_fn("qsa_select_top_k_sm120")?,
            qsa_gqa_pf16_dyn_ind: module.get_fn("qsa_sparse_gqa_paged_f16_dyn_ind_sm120")?,
            gdn_rec_ind_cow: module.get_fn("gdn_recurrence_ind_cow_sm120")?,
        };

        let (output_hc, output_weight) = if has_lm_and_mtp {
            (
                Some(upload_hc_mixer(
                    ctx,
                    &gguf,
                    "output_hc_norm.weight",
                    "output_hc_down.weight",
                    "output_hc_up.weight",
                    None,
                )?),
                Some(upload_gpu_tensor(ctx, &gguf, "output.weight")?),
            )
        } else {
            (None, None)
        };

        let ple = if let Ok(ple_layers) = read_u64_meta_arr(&gguf, "qwen4exp.ple.layers") {
            if let Some(&il_u64) = ple_layers.first() {
                let il = il_u64 as usize;
                if layer_start <= il && il < layer_end {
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
            )?;
            let hc_ffn = upload_hc_mixer(
                ctx,
                &gguf,
                &format!("blk.{il}.hc_ffn_norm.weight"),
                &format!("blk.{il}.hc_ffn_down.weight"),
                &format!("blk.{il}.hc_ffn_up.weight"),
                Some(&format!("blk.{il}.hc_ffn_inject.weight")),
            )?;
            let is_recr = (il + 1) % full_attn_interval != 0;
            let mixer = if is_recr {
                let w = GpuSsmWeights {
                    attn_qkv: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_qkv.weight"))?,
                    attn_gate: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.attn_gate.weight"))?,
                    ssm_conv1d: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_conv1d.weight"))?,
                    ssm_a: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_a"))?,
                    ssm_dt_bias: upload_f32_tensor(ctx, &gguf, &format!("blk.{il}.ssm_dt.bias"))?,
                    ssm_alpha: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_alpha.weight"))?,
                    ssm_beta: upload_gpu_tensor(ctx, &gguf, &format!("blk.{il}.ssm_beta.weight"))?,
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
            let moe = upload_moe(ctx, &gguf, il, n_embd, n_ff_exp)?;
            layers.push(HybridLayer {
                hc_attn,
                mixer,
                hc_ffn,
                moe,
            });
        }

        let mtp = if has_lm_and_mtp {
            let mtp_idx = n_trunk;
            let mtp_block = HybridLayer {
                hc_attn: upload_hc_mixer(
                    ctx,
                    &gguf,
                    &format!("blk.{mtp_idx}.hc_attn_norm.weight"),
                    &format!("blk.{mtp_idx}.hc_attn_down.weight"),
                    &format!("blk.{mtp_idx}.hc_attn_up.weight"),
                    Some(&format!("blk.{mtp_idx}.hc_attn_inject.weight")),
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
                )?,
                moe: upload_moe(ctx, &gguf, mtp_idx, n_embd, n_ff_exp)?,
            };
            Some(HybridMtp {
                enorm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.enorm.weight"))?,
                hnorm: upload_f32_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.hnorm.weight"))?,
                eh_proj: upload_gpu_tensor(ctx, &gguf, &format!("blk.{mtp_idx}.nextn.eh_proj.weight"))?,
                block: mtp_block,
            })
        } else {
            None
        };

        let hc_dim = hc_mult * n_embd;
        let qkv_dim = 2 * ssm_group_count * ssm_state_size + ssm_inner_size;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let n_kv_total = kv_slot + if has_lm_and_mtp { 1 } else { 0 };
        let bmax = MAX_PREFILL_BATCH;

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
            router_logits: ctx.alloc_zeroed(bmax * expert_count * 4)?,
            top_ids: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            top_wts: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            hit_slots: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            miss_cnts: ctx.alloc_zeroed(bmax * 4)?,
            shexp_g: ctx.alloc_zeroed(bmax * n_ff_shexp * 4)?,
            shexp_u: ctx.alloc_zeroed(bmax * n_ff_shexp * 4)?,
            shexp_d: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            ind_inter: ctx.alloc_zeroed(bmax * expert_used_count * n_ff_exp * 4)?,
            moe_gpu_acc: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            moe_cpu: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            ple_emb: ctx.alloc_zeroed(bmax * n_embd * 4)?,
            cur_q8: ctx.alloc_zeroed(bmax * (n_embd / 32) * Q8_1_BLOCK_BYTES)?,
            x_q8: ctx.alloc_zeroed(
                bmax * (hc_dim.max(q_dim).max(ssm_inner_size).max(n_embd) / 32) * Q8_1_BLOCK_BYTES,
            )?,
            moe_offsets: ctx.alloc_zeroed((expert_count + 1) * 4)?,
            moe_sorted_toks: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            moe_sorted_k: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            moe_sorted_wts: ctx.alloc_zeroed(bmax * expert_used_count * 4)?,
            grouped_inter_q8: ctx.alloc_zeroed(
                bmax * expert_used_count * (n_ff_exp / 32) * Q8_1_BLOCK_BYTES,
            )?,
            moe_dn_tmp: ctx.alloc_zeroed(bmax * expert_used_count * n_embd * 4)?,
        };

        let max_in_dim = hc_dim.max(q_dim).max(ssm_inner_size).max(n_embd);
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
            kept_blocks: ctx.alloc_zeroed(QSA_TOP_K_BLOCKS * 4)?,
            qsa_n_kept: ctx.alloc_zeroed(4)?,
            cur_q8: DualBuf::alloc(ctx, (n_embd / 32) * Q8_1_BLOCK_BYTES)?,
            x_q8: DualBuf::alloc(ctx, (max_in_dim / 32) * Q8_1_BLOCK_BYTES)?,
            ind_inter_q8: DualBuf::alloc(ctx, expert_used_count * (n_ff_exp / 32) * Q8_1_BLOCK_BYTES)?,
            kv_k_ptrs0,
            kv_v_ptrs0,
            idx_ptrs0,
            kv_k_ptrs1,
            kv_v_ptrs1,
            idx_ptrs1,
            layer_out: DualBuf::alloc(ctx, n_embd * 4)?,
            router_logits: DualBuf::alloc(ctx, expert_count * 4)?,
            top_ids: DualBuf::alloc(ctx, expert_used_count * 4)?,
            top_wts: DualBuf::alloc(ctx, expert_used_count * 4)?,
            hit_slots: DualBuf::alloc(ctx, expert_used_count * 4)?,
            miss_cnt: DualBuf::alloc(ctx, 4)?,
            total_misses: ctx.alloc_zeroed(4)?,
            shexp_g: DualBuf::alloc(ctx, n_ff_shexp * 4)?,
            shexp_u: DualBuf::alloc(ctx, n_ff_shexp * 4)?,
            shexp_d: DualBuf::alloc(ctx, n_embd * 4)?,
            ind_inter: DualBuf::alloc(ctx, expert_used_count * n_ff_exp * 4)?,
            moe_gpu_acc: DualBuf::alloc(ctx, n_embd * 4)?,
            moe_cpu: DualBuf::alloc(ctx, n_embd * 4)?,
            ple_emb: DualBuf::alloc(ctx, n_embd * 4)?,
            ple_key_raw: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_val_raw: ctx.alloc_zeroed(n_embd * 4)?,
            ple_key: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_query: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_gated: ctx.alloc_zeroed(hc_dim * 4)?,
            ple_normed: ctx.alloc_zeroed(hc_dim * 4)?,
            step_meta: ctx.alloc_zeroed(8)?,
            ptrs_snap: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            ptrs0: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            ptrs1: ctx.alloc_zeroed(MAX_GRAPH_SLABS * 8)?,
            lora_mid: ctx.alloc_zeroed(64 * 4)?,
            logits: DualBuf::alloc(ctx, vocab_size * 4)?,
            arg_vals: ctx.alloc_zeroed(256 * 4)?,
            arg_idxs: ctx.alloc_zeroed(256 * 4)?,
            arg_out_v: DualBuf::alloc(ctx, 4)?,
            arg_out_i: DualBuf::alloc(ctx, 4)?,
            mtp_enorm: ctx.alloc_zeroed(n_embd * 4)?,
            mtp_hnorm: ctx.alloc_zeroed(hc_dim * 4)?,
            mtp_eh_cat: ctx.alloc_zeroed(2 * n_embd * 4)?,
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
            top_ids: [ctx.alloc_pinned(expert_used_count)?, ctx.alloc_pinned(expert_used_count)?],
            top_wts: [ctx.alloc_pinned(expert_used_count)?, ctx.alloc_pinned(expert_used_count)?],
            miss_cnt: [ctx.alloc_pinned(1)?, ctx.alloc_pinned(1)?],
            total_misses: ctx.alloc_pinned(1)?,
            arg_i: [ctx.alloc_pinned(1)?, ctx.alloc_pinned(1)?],
            logits: ctx.alloc_pinned(vocab_size)?,
            step_meta: ctx.alloc_pinned(2)?,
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
            b_top_ids: ctx.alloc_pinned(bmax * expert_used_count)?,
            b_top_wts: ctx.alloc_pinned(bmax * expert_used_count)?,
            b_hit_slots: ctx.alloc_pinned(bmax * expert_used_count)?,
            b_miss_cnts: ctx.alloc_pinned(bmax)?,
            b_kept_blocks: ctx.alloc_pinned(128 * QSA_TOP_K_BLOCKS)?,
        };

        // Compute tight per-stage 256-byte-aligned slot_stride and dynamic GDDR7 HotExpertCache size
        // AFTER all trunk/LM/MTP/scratch allocations so we pack maximum experts with 2.2 GiB headroom.
        let mut expert_triples: Vec<(usize, usize, usize)> =
            Vec::with_capacity(layers.len() + usize::from(mtp.is_some()));
        for l in &layers {
            expert_triples.push((
                n_ff_exp * l.moe.gate_exps.row_bytes,
                n_ff_exp * l.moe.up_exps.row_bytes,
                n_embd * l.moe.down_exps.row_bytes,
            ));
        }
        if let Some(ref m) = mtp {
            expert_triples.push((
                n_ff_exp * m.block.moe.gate_exps.row_bytes,
                n_ff_exp * m.block.moe.up_exps.row_bytes,
                n_embd * m.block.moe.down_exps.row_bytes,
            ));
        }
        let layer_strides: Vec<usize> = expert_triples
            .iter()
            .map(|&(g, u, d)| align256(g) + align256(u) + align256(d))
            .collect();
        let stage_slot_stride = compute_stage_slot_stride(&expert_triples);
        let max_stage_experts =
            (layers.len() + usize::from(mtp.is_some())) * EXPERTS_PER_LAYER;
        let (free_vram_bytes, _) = ctx.mem_info_bytes()?;
        let hot_cache = if hot_cache_slots == 0 {
            GpuHotExpertCache::new_dynamic_exact(
                ctx,
                &layer_strides,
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
            GpuHotExpertCache::new_with_stride(ctx, resolved_slots, stage_slot_stride)?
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
            promote_on_miss: true,
            yarn_scale: 1.0,
            qsa_evicted_blocks_total: 0,
            qsa_sparse_steps: 0,
            usb4_promote_threshold: 0,
            usb4_miss_counts: vec![0u16; (layer_end - layer_start + 1) * expert_count],
            pending_usb4_promotions: Vec::with_capacity(1024),
            last_k2_misses: 1,
            kv_vram_page_budget: usize::MAX,
            kv_pages_spilled_to_ddr5: 0,
            kv_pages_hydrated_from_ddr5: 0,
            kv_access_clock: 1,
            use_mmvq: std::env::var_os("CRUCIBLE_DISABLE_MMVQ").is_none(),
            use_mmq: std::env::var_os("CRUCIBLE_DISABLE_MMQ").is_none(),
        })
    }

    pub fn new_branch(&self, pool: &mut GpuSlabPool<'ctx>) -> Result<HybridCowBranch, String> {
        self.ctx.set_current()?;
        let n_kv_total = self.n_kv_layers + if self.has_lm_and_mtp { 1 } else { 0 };
        HybridCowBranch::new(
            self.ctx,
            pool,
            &self.cfg,
            self.n_ssm_layers,
            n_kv_total,
            self.hc_mult,
        )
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
        }
    }

    pub fn set_use_mmq(&mut self, enabled: bool) {
        self.use_mmq = enabled;
    }

    pub fn reset_fast_path_stats(&mut self) {
        self.fast_path_commits = 0;
        self.fast_path_rollbacks = 0;
        self.graph_replays = 0;
        self.graph_rollbacks = 0;
    }

    /// Startup bulk pre-warming (`V34`): populates `HotExpertCache` up to capacity using
    /// double-buffered pinned H2D transfers, packing complete `512/512` layers first so
    /// fully-resident layers bypass per-layer `ev_lookup` synchronization completely.
    ///
    /// Returns `(experts_loaded, full_512_layers, elapsed_ms)`.
    pub fn prewarm_hot_cache(&mut self) -> Result<(usize, usize, f64), String> {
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
                let m = &self.layers[local_layer].moe;
                (m.gate_exps, m.up_exps, m.down_exps)
            } else if let Some(ref mtp) = self.mtp {
                let m = &mtp.block.moe;
                (m.gate_exps, m.up_exps, m.down_exps)
            } else {
                continue;
            };
            let g_eb = n_ff * g_view.row_bytes;
            let u_eb = n_ff * u_view.row_bytes;
            let d_eb = n_embd * d_view.row_bytes;
            let g_al = align256(g_eb);
            let u_al = align256(u_eb);
            let mut eid = 0usize;
            while eid < EXPERTS_PER_LAYER {
                let b_len = (EXPERTS_PER_LAYER - eid).min(PREWARM_BATCH);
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
            self.gguf.evict_range(g_view.off, EXPERTS_PER_LAYER * g_eb);
            self.gguf.evict_range(u_view.off, EXPERTS_PER_LAYER * u_eb);
            self.gguf.evict_range(d_view.off, EXPERTS_PER_LAYER * d_eb);
        }

        // Phase 2: Pre-warm any remaining unpinned partial layers into the shared LRU arena
        let shared_cap = self.hot_cache.capacity;
        if shared_cap > 0 && !unpinned_layers.is_empty() {
            let sub_plan = plan_prewarm_layers(unpinned_layers.len(), false, shared_cap);
            for (rel_idx, count) in sub_plan {
                let local_layer = unpinned_layers[rel_idx];
                let (g_view, u_view, d_view) = if local_layer < n_trunk {
                    let m = &self.layers[local_layer].moe;
                    (m.gate_exps, m.up_exps, m.down_exps)
                } else if let Some(ref mtp) = self.mtp {
                    let m = &mtp.block.moe;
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
            let embd_row_b = (n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
            let embd_len = self.cfg.vocab_size.saturating_mul(embd_row_b);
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
                if ple.table_off + ple.table_len <= raw.len() {
                    let mut p = ple.table_off;
                    let end = ple.table_off + ple.table_len;
                    while p < end {
                        acc = acc.wrapping_add(raw[p]);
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
        Ok(Blk47WeightRefs {
            attn_output_ptr,
            hc_ffn_norm_ptr: layer.hc_ffn.norm.ptr,
            hc_ffn_down_ptr: layer.hc_ffn.down.buf.ptr,
            hc_ffn_up_ptr: layer.hc_ffn.up.buf.ptr,
            hc_ffn_inject_ptr: layer.hc_ffn.inject.as_ref().unwrap().buf.ptr,
            shexp_gate_inp_ptr: layer.moe.shexp_gate_inp.ptr,
            shexp_gate_ptr: layer.moe.shexp_gate.buf.ptr,
            shexp_up_ptr: layer.moe.shexp_up.buf.ptr,
            shexp_down_ptr: layer.moe.shexp_down.buf.ptr,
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
        let moe = &self.layers[0].moe;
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
        if self.use_mmvq {
            self.launch_quantize_q8_1(self.sc.cur.ptr(slot), self.sc.cur_q8.ptr(slot), 1, n_embd)?;
        }
        Ok(())
    }

    pub(crate) fn launch_hc_mix_k2(&self, hc: &GpuHcMixer<'ctx>) -> Result<(), String> {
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
        if self.use_mmvq {
            self.launch_quantize_q8_1(self.sc.cur.ptr(0), self.sc.cur_q8.ptr(0), 1, n_embd)?;
            self.launch_quantize_q8_1(self.sc.cur.ptr(1), self.sc.cur_q8.ptr(1), 1, n_embd)?;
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
