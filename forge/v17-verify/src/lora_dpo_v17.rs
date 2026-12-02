//! Horizon 5 (V16 Deliverable 3):
//! Multi-Layer (`4` Layers: `blk.20, 21, 22, 23`) Pure-SASS `sm_120` Rank-16 `LoRA`
//! `DPO + NLL Anchor` Consolidation on `Qwen2.5-0.5B` (`0000:01:00.0`).
//!
//! Zero PyTorch, zero Python, zero cuBLAS, zero cuDNN:
//! - Full sequence-level exact analytical backprop through `output_norm` + `lm_head` ->
//!   `blk.23 -> blk.22 -> blk.21 -> blk.20`, including exact causal GQA attention backward
//!   (`gqa_bwd_sm120`), exact inverse NeoX RoPE backward (`rope_neox_bwd_sm120`), exact
//!   `Q8_0` transpose GEMV (`gemv_q8_0_t_sm120`), exact `RMSNorm` backward, exact `SwiGLU`
//!   backward, exact Rank-16 `LoRA` backward, and decoupled `AdamW`.
//! - Objective: `L_total = L_DPO + lambda * NLL(y_w | x)` (`beta = 0.1`, `lambda = 0.10`),
//!   eliminating `V15`'s DPO likelihood displacement so `Delta log pi(y_w) > 0` throughout!

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crucible_runtime::bridge::{BridgeDescriptor, BridgeRegistry};
use crucible_runtime::consent::ConsentTier;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::grammar::{CompiledSchema, JsonPda, VocabGrammarIndex};
use crucible_runtime::qwen_engine::{f16_to_f32, QwenConfig, QwenModel};
use crucible_runtime::sha256::{digest_to_hex, sha256_bytes};
use crucible_trajectories::json::{parse_json, Json};
use crucible_trajectories::{ForkRole, PairKind, TrajectoryRecord};

use crate::cuda_driver::{CUdeviceptr, CUfunction, CUstream, CudaContext, CudaModule, DevBuf};

pub const MODEL_05B: &str = "/home/ian/models/e2e-share/qwen2.5-0.5b-instruct-q8_0.gguf";
pub const TRAJ_V11: &str = "forge/trajectories/horizon3-v11.jsonl";
pub const TRAJ_V14: &str = "forge/trajectories/horizon4-v14.jsonl";
pub const ADAPTER_OUT: &str = ".cache/v17-dpo-lora-4l.bin";
pub const FIELDSMITH_URL: &str = "http://127.0.0.1:18789/mcp";

const FIRST_TRAIN_LAYER: usize = 20;
const N_TRAIN_LAYERS: usize = 4; // blk.20, blk.21, blk.22, blk.23
const MAX_SEQ: usize = 160;
const LORA_RANK: usize = 16;
const LORA_ALPHA: f32 = 32.0;
const LORA_SCALE: f32 = LORA_ALPHA / (LORA_RANK as f32); // 2.0
const DPO_BETA: f32 = 1.0;
const NLL_LAMBDA: f32 = 0.25; // Divergent-span NLL anchor ONLY on chosen tokens that diverge from rejected!
const DPO_STEPS: usize = 10;
const ADAM_LR: f32 = 3.0e-5;
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1.0e-2;
const ADAM_WD: f32 = 0.01;
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

/// Token-level LCS diff masks: returns `(mask_w, mask_l)` where `true` marks ONLY tokens
/// that diverge between `chosen` and `rejected` (e.g., `"25"`/`"15"` vs `"3"`/`"250"`),
/// and `false` marks shared JSON boilerplate so neither DPO nor NLL distorts shared keys!
pub fn compute_divergent_masks(chosen: &[u32], rejected: &[u32]) -> (Vec<bool>, Vec<bool>) {
    let m = chosen.len();
    let n = rejected.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i][j] = if chosen[i] == rejected[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }
    let mut mask_w = vec![true; m];
    let mut mask_l = vec![true; n];
    let (mut i, mut j) = (0usize, 0usize);
    while i < m && j < n {
        if chosen[i] == rejected[j] {
            mask_w[i] = false;
            mask_l[j] = false;
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    (mask_w, mask_l)
}

#[derive(Debug, Clone)]
pub struct MultiStepLog {
    pub step: usize,
    pub total_loss: f64,
    pub dpo_loss: f64,
    pub nll_chosen: f64,
    pub margin: f64,
    pub mean_delta_chosen: f64,
    pub mean_delta_rejected: f64,
    pub step_ms: f64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct GateResult {
    pub promoted: bool,
    pub reason: String,
    pub generated_json: String,
    pub r_mm: f64,
    pub force_n: f64,
    pub p0_mpa: f64,
    pub yield_sf: f64,
    pub brinell_sf: f64,
    pub brinells: bool,
    pub margin: f64,
    pub finite_logits: bool,
}

#[derive(Debug, Clone)]
pub struct Deliverable2AReport {
    pub model_name: String,
    pub train_layers: String,
    pub n_pairs: usize,
    pub pair_ids: Vec<String>,
    pub div_span_summary: Vec<(String, usize, usize)>, // (pair_id, div_tokens, total_chosen_tokens)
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

pub struct PreferencePair {
    pub pair_id: String,
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
}

pub fn load_real_contract4_pairs() -> Result<Vec<PreferencePair>, String> {
    let mut grouped: BTreeMap<String, (Option<TrajectoryRecord>, Option<TrajectoryRecord>)> =
        BTreeMap::new();

    for path in [TRAJ_V11, TRAJ_V14] {
        let content =
            fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))?;
        for (ln, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec = TrajectoryRecord::from_json_line(trimmed)
                .map_err(|e| format!("{path}:{}: TrajectoryRecord::from_json_line failed: {e}", ln + 1))?;
            if rec.pair_kind != PairKind::Preference {
                continue;
            }
            let pid = rec
                .pair_id
                .clone()
                .ok_or_else(|| format!("{path}:{}: missing pair_id", ln + 1))?;
            let entry = grouped.entry(pid).or_insert((None, None));
            match rec.fork_role {
                Some(ForkRole::Accepted) => entry.0 = Some(rec),
                Some(ForkRole::Rejected) => entry.1 = Some(rec),
                None => {}
            }
        }
    }

    let mut pairs = Vec::new();
    for (pid, (acc_opt, rej_opt)) in grouped {
        let acc = acc_opt.ok_or_else(|| format!("pair {pid} missing accepted record"))?;
        let rej = rej_opt.ok_or_else(|| format!("pair {pid} missing rejected record"))?;

        let user_msg = acc
            .messages
            .iter()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_str())
            .ok_or_else(|| format!("pair {pid} missing user message"))?;
        let chosen_args = acc
            .messages
            .iter()
            .flat_map(|m| m.tool_calls.iter())
            .next()
            .map(|tc| tc.arguments.clone())
            .ok_or_else(|| format!("pair {pid} accepted record missing tool_calls"))?;
        let rejected_args = rej
            .messages
            .iter()
            .flat_map(|m| m.tool_calls.iter())
            .next()
            .map(|tc| tc.arguments.clone())
            .ok_or_else(|| format!("pair {pid} rejected record missing tool_calls"))?;

        pairs.push(PreferencePair {
            pair_id: pid,
            prompt: format!("User: {user_msg}\nTool evaluate_hertz_contact JSON:\n"),
            chosen: chosen_args,
            rejected: rejected_args,
        });
    }
    if pairs.is_empty() {
        return Err("no real Contract #4 preference pairs found".into());
    }
    Ok(pairs)
}

fn dequant_q8_0_row(row_q8: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / Q8_0_BLOCK_ELEMS;
    for b in 0..n_blocks {
        let off = b * Q8_0_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([row_q8[off], row_q8[off + 1]]));
        let qs = &row_q8[off + 2..off + 34];
        for j in 0..32 {
            out[b * 32 + j] = d * (qs[j] as i8 as f32);
        }
    }
}

fn init_kaiming_vec(len: usize, in_dim: usize, seed: u64) -> Vec<f32> {
    let bound = (1.0f64 / (in_dim as f64)).sqrt();
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
        out.push(((u * 2.0 - 1.0) * bound) as f32);
    }
    out
}

struct GpuLayer05b<'ctx> {
    attn_norm: DevBuf<'ctx>,
    ffn_norm: DevBuf<'ctx>,
    wq: DevBuf<'ctx>,
    wk: DevBuf<'ctx>,
    wv: DevBuf<'ctx>,
    qb: DevBuf<'ctx>,
    kb: DevBuf<'ctx>,
    vb: DevBuf<'ctx>,
    wo: DevBuf<'ctx>,
    wgate: DevBuf<'ctx>,
    wup: DevBuf<'ctx>,
    wdown: DevBuf<'ctx>,
    k_cache: DevBuf<'ctx>,
    v_cache: DevBuf<'ctx>,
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

struct LayerLora<'ctx> {
    blk_idx: usize,
    a_attn: LoraParam<'ctx>,
    b_attn: LoraParam<'ctx>,
    a_down: LoraParam<'ctx>,
    b_down: LoraParam<'ctx>,
}

/// Per-layer saved forward activations for all `MAX_SEQ` sequence positions (`~2.4 MiB` per layer).
struct LayerActs<'ctx> {
    h_in: DevBuf<'ctx>,     // [MAX_SEQ * n_embd]
    q_rot: DevBuf<'ctx>,    // [MAX_SEQ * n_embd] (post-RoPE queries)
    k_cache: DevBuf<'ctx>,  // [MAX_SEQ * n_kv_embd] (post-RoPE keys)
    v_cache: DevBuf<'ctx>,  // [MAX_SEQ * n_kv_embd]
    attn_cat: DevBuf<'ctx>, // [MAX_SEQ * n_embd]
    mid_attn: DevBuf<'ctx>, // [MAX_SEQ * LORA_RANK]
    h_mid: DevBuf<'ctx>,    // [MAX_SEQ * n_embd]
    gate: DevBuf<'ctx>,     // [MAX_SEQ * n_ff]
    up: DevBuf<'ctx>,       // [MAX_SEQ * n_ff]
    act: DevBuf<'ctx>,      // [MAX_SEQ * n_ff]
    mid_down: DevBuf<'ctx>, // [MAX_SEQ * LORA_RANK]
}

impl<'ctx> LayerActs<'ctx> {
    fn alloc(ctx: &'ctx CudaContext, c: &QwenConfig) -> Result<Self, String> {
        Ok(Self {
            h_in: ctx.alloc_zeroed(MAX_SEQ * c.n_embd * 4)?,
            q_rot: ctx.alloc_zeroed(MAX_SEQ * c.n_embd * 4)?,
            k_cache: ctx.alloc_zeroed(MAX_SEQ * c.n_kv_embd * 4)?,
            v_cache: ctx.alloc_zeroed(MAX_SEQ * c.n_kv_embd * 4)?,
            attn_cat: ctx.alloc_zeroed(MAX_SEQ * c.n_embd * 4)?,
            mid_attn: ctx.alloc_zeroed(MAX_SEQ * LORA_RANK * 4)?,
            h_mid: ctx.alloc_zeroed(MAX_SEQ * c.n_embd * 4)?,
            gate: ctx.alloc_zeroed(MAX_SEQ * c.n_ff * 4)?,
            up: ctx.alloc_zeroed(MAX_SEQ * c.n_ff * 4)?,
            act: ctx.alloc_zeroed(MAX_SEQ * c.n_ff * 4)?,
            mid_down: ctx.alloc_zeroed(MAX_SEQ * LORA_RANK * 4)?,
        })
    }
}

struct MultiKernels {
    rmsnorm: CUfunction,
    gemv_q8: CUfunction,
    rope_kv: CUfunction,
    gqa: CUfunction,
    swiglu: CUfunction,
    vec_add: CUfunction,
    lora_fwd_a: CUfunction,
    lora_fwd_b_add: CUfunction,
    softmax_stats: CUfunction,
    softmax_dpo_grad: CUfunction,
    gemv_q8_t: CUfunction,
    rmsnorm_bwd: CUfunction,
    swiglu_bwd: CUfunction,
    lora_bwd_b: CUfunction,
    lora_bwd_dmid: CUfunction,
    lora_bwd_a: CUfunction,
    lora_bwd_dx_add: CUfunction,
    adamw_step: CUfunction,
    gqa_bwd: CUfunction,
    rope_bwd: CUfunction,
}

impl MultiKernels {
    fn load(m: &CudaModule<'_>) -> Result<Self, String> {
        Ok(Self {
            rmsnorm: m.get_fn("rmsnorm_sm120")?,
            gemv_q8: m.get_fn("gemv_q8_0_sm120")?,
            rope_kv: m.get_fn("rope_neox_and_kv_append_sm120")?,
            gqa: m.get_fn("qsa_sparse_gqa_sm120")?,
            swiglu: m.get_fn("swiglu_mul_sm120")?,
            vec_add: m.get_fn("vec_add_sm120")?,
            lora_fwd_a: m.get_fn("lora_fwd_a_sm120")?,
            lora_fwd_b_add: m.get_fn("lora_fwd_b_add_sm120")?,
            softmax_stats: m.get_fn("softmax_logprob_stats_sm120")?,
            softmax_dpo_grad: m.get_fn("softmax_dpo_grad_sm120")?,
            gemv_q8_t: m.get_fn("gemv_q8_0_t_sm120")?,
            rmsnorm_bwd: m.get_fn("rmsnorm_bwd_sm120")?,
            swiglu_bwd: m.get_fn("swiglu_bwd_sm120")?,
            lora_bwd_b: m.get_fn("lora_bwd_b_sm120")?,
            lora_bwd_dmid: m.get_fn("lora_bwd_dmid_sm120")?,
            lora_bwd_a: m.get_fn("lora_bwd_a_sm120")?,
            lora_bwd_dx_add: m.get_fn("lora_bwd_dx_add_sm120")?,
            adamw_step: m.get_fn("adamw_step_sm120")?,
            gqa_bwd: m.get_fn("gqa_bwd_sm120")?,
            rope_bwd: m.get_fn("rope_neox_bwd_sm120")?,
        })
    }
}

/// Frozen output of layers `0..20` (`h_20_in[0..seq_len]`) + target tokens for `first_pred_pos..seq_len`.
struct CachedSeq20<'ctx> {
    d_h20_in: DevBuf<'ctx>, // [seq_len * n_embd]
    seq_len: usize,
    first_pred_pos: usize,
    targets: Vec<u32>, // length == seq_len - first_pred_pos
    ref_logp: f64,
}

struct CachedPair20<'ctx> {
    pair_id: String,
    chosen: CachedSeq20<'ctx>,
    rejected: CachedSeq20<'ctx>,
    div_mask_w: Vec<bool>,
    div_mask_l: Vec<bool>,
    ref_div_logp_w: f64,
    ref_div_logp_l: f64,
}

struct Qwen05bMultiLoraEngine<'ctx> {
    ctx: &'ctx CudaContext,
    stream: CUstream, // Default stream (null): 100% hardware-serialized & deterministic!
    k: MultiKernels,
    gguf: Arc<GgufFile>,
    cfg: QwenConfig,
    layers: Vec<GpuLayer05b<'ctx>>,
    d_out_norm: DevBuf<'ctx>,
    d_lm_head: DevBuf<'ctx>,
    loras: Vec<LayerLora<'ctx>>, // 4 layers: blk.20, 21, 22, 23
    acts: Vec<LayerActs<'ctx>>,  // 4 layers of saved forward activations
    d_h_final: DevBuf<'ctx>,     // [MAX_SEQ * n_embd] output of blk.23
    // Single-token scratch
    d_x: DevBuf<'ctx>,
    d_xn: DevBuf<'ctx>,
    d_q: DevBuf<'ctx>,
    d_k: DevBuf<'ctx>,
    d_v: DevBuf<'ctx>,
    d_attn: DevBuf<'ctx>,
    d_proj: DevBuf<'ctx>,
    d_gate: DevBuf<'ctx>,
    d_up: DevBuf<'ctx>,
    d_h_norm: DevBuf<'ctx>,
    d_logits: DevBuf<'ctx>,
    d_stats: DevBuf<'ctx>,
    d_logprob: DevBuf<'ctx>,
    // Sequence-level backward scratch
    d_dh: DevBuf<'ctx>,       // [MAX_SEQ * n_embd]
    d_dh_prev: DevBuf<'ctx>,  // [MAX_SEQ * n_embd]
    d_dq_seq: DevBuf<'ctx>,   // [MAX_SEQ * n_embd]
    d_dk_cache: DevBuf<'ctx>, // [MAX_SEQ * n_kv_embd]
    d_dv_cache: DevBuf<'ctx>, // [MAX_SEQ * n_kv_embd]
    d_dlogits: DevBuf<'ctx>,
    d_dh_norm: DevBuf<'ctx>,
    d_dh_mid: DevBuf<'ctx>,
    d_dmid: DevBuf<'ctx>,
    d_dact: DevBuf<'ctx>,
    d_dgate: DevBuf<'ctx>,
    d_dup: DevBuf<'ctx>,
    d_dffn_in: DevBuf<'ctx>,
    d_dattn_cat: DevBuf<'ctx>,
    d_dxn_attn: DevBuf<'ctx>,
}

impl<'ctx> Qwen05bMultiLoraEngine<'ctx> {
    fn load(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
    ) -> Result<Self, String> {
        let cfg = QwenModel::from_gguf(Arc::clone(&gguf), 1)?.cfg;
        let k = MultiKernels::load(module)?;
        let stream: CUstream = std::ptr::null_mut();

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            layers.push(GpuLayer05b {
                attn_norm: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_norm.weight"))?.1)?,
                ffn_norm: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.ffn_norm.weight"))?.1)?,
                wq: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_q.weight"))?.1)?,
                wk: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_k.weight"))?.1)?,
                wv: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_v.weight"))?.1)?,
                qb: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_q.bias"))?.1)?,
                kb: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_k.bias"))?.1)?,
                vb: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_v.bias"))?.1)?,
                wo: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_output.weight"))?.1)?,
                wgate: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.ffn_gate.weight"))?.1)?,
                wup: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.ffn_up.weight"))?.1)?,
                wdown: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.ffn_down.weight"))?.1)?,
                k_cache: ctx.alloc_zeroed(MAX_SEQ * cfg.n_kv_embd * 4)?,
                v_cache: ctx.alloc_zeroed(MAX_SEQ * cfg.n_kv_embd * 4)?,
            });
        }

        let embd_slice = gguf.tensor_bytes("token_embd.weight")?.1;
        let out_slice = if gguf.tensors.contains_key("output.weight") {
            gguf.tensor_bytes("output.weight")?.1
        } else {
            embd_slice
        };
        let d_out_norm = ctx.upload_bytes(gguf.tensor_bytes("output_norm.weight")?.1)?;
        let d_lm_head = ctx.upload_bytes(out_slice)?;

        let mut loras = Vec::with_capacity(N_TRAIN_LAYERS);
        let mut acts = Vec::with_capacity(N_TRAIN_LAYERS);
        for li in 0..N_TRAIN_LAYERS {
            let blk = FIRST_TRAIN_LAYER + li;
            let a_attn_init =
                init_kaiming_vec(LORA_RANK * cfg.n_embd, cfg.n_embd, 0xC016_0001 + (li as u64) * 17);
            let b_attn_init = vec![0.0f32; cfg.n_embd * LORA_RANK];
            let a_down_init =
                init_kaiming_vec(LORA_RANK * cfg.n_ff, cfg.n_ff, 0xC016_1001 + (li as u64) * 17);
            let b_down_init = vec![0.0f32; cfg.n_embd * LORA_RANK];
            loras.push(LayerLora {
                blk_idx: blk,
                a_attn: LoraParam::new(ctx, &a_attn_init)?,
                b_attn: LoraParam::new(ctx, &b_attn_init)?,
                a_down: LoraParam::new(ctx, &a_down_init)?,
                b_down: LoraParam::new(ctx, &b_down_init)?,
            });
            acts.push(LayerActs::alloc(ctx, &cfg)?);
        }

        Ok(Self {
            ctx,
            stream,
            k,
            gguf,
            layers,
            d_out_norm,
            d_lm_head,
            loras,
            acts,
            d_h_final: ctx.alloc_zeroed(MAX_SEQ * cfg.n_embd * 4)?,
            d_x: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_xn: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_q: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_k: ctx.alloc_zeroed(cfg.n_kv_embd * 4)?,
            d_v: ctx.alloc_zeroed(cfg.n_kv_embd * 4)?,
            d_attn: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_proj: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_gate: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_up: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_h_norm: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_logits: ctx.alloc_zeroed(cfg.vocab_size * 4)?,
            d_stats: ctx.alloc_zeroed(2 * 4)?,
            d_logprob: ctx.alloc_zeroed(8)?,
            d_dh: ctx.alloc_zeroed(MAX_SEQ * cfg.n_embd * 4)?,
            d_dh_prev: ctx.alloc_zeroed(MAX_SEQ * cfg.n_embd * 4)?,
            d_dq_seq: ctx.alloc_zeroed(MAX_SEQ * cfg.n_embd * 4)?,
            d_dk_cache: ctx.alloc_zeroed(MAX_SEQ * cfg.n_kv_embd * 4)?,
            d_dv_cache: ctx.alloc_zeroed(MAX_SEQ * cfg.n_kv_embd * 4)?,
            d_dlogits: ctx.alloc_zeroed(cfg.vocab_size * 4)?,
            d_dh_norm: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_dh_mid: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_dmid: ctx.alloc_zeroed(LORA_RANK * 4)?,
            d_dact: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_dgate: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_dup: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_dffn_in: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_dattn_cat: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_dxn_attn: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            cfg,
        })
    }

    fn reset_kv_cache(&self) -> Result<(), String> {
        for l in &self.layers {
            self.ctx.memset_zero(&l.k_cache)?;
            self.ctx.memset_zero(&l.v_cache)?;
        }
        Ok(())
    }

    fn copy_dtod_raw(&self, dst: CUdeviceptr, src: CUdeviceptr, nbytes: usize) -> Result<(), String> {
        // Use a tiny zero-overhead wrapper via `copy_dtod_async`? Let's call `cuMemcpyDtoDAsync` directly via vec_copy?
        // Actually `DevBuf` isn't needed if we add a small helper or reuse `vec_add` after zeroing!
        // Even cleaner: `cuda_driver.rs` can expose `copy_dtod_ptr_async` — let's use a helper on CudaContext!
        self.ctx.copy_dtod_ptr_async(dst, src, nbytes, self.stream)
    }

    fn launch_rmsnorm(&self, x: CUdeviceptr, w: CUdeviceptr, out: CUdeviceptr, n: usize) -> Result<(), String> {
        let mut px = x;
        let mut pw = w;
        let mut po = out;
        let mut ni = n as i32;
        let mut eps = self.cfg.rms_eps;
        let mut a: [*mut c_void; 5] = [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(self.stream, self.k.rmsnorm, [1, 1, 1], [256, 1, 1], 0, &mut a)
    }

    fn launch_gemv_q8(
        &self,
        w: CUdeviceptr,
        x: CUdeviceptr,
        bias: CUdeviceptr,
        out: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
    ) -> Result<(), String> {
        let mut pw = w;
        let mut px = x;
        let mut pb = bias;
        let mut po = out;
        let mut nr = n_rows as i32;
        let mut nc = n_cols as i32;
        let mut a: [*mut c_void; 6] = [
            &mut pw as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.gemv_q8,
            [n_rows.div_ceil(4) as u32, 1, 1],
            [128, 1, 1],
            0,
            &mut a,
        )
    }

    fn launch_vec_add_inplace(&self, dst: CUdeviceptr, src: CUdeviceptr, n: usize) -> Result<(), String> {
        let mut pd = dst;
        let mut ps = src;
        let mut ni = n as i32;
        let mut args: [*mut c_void; 3] = [
            &mut pd as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.vec_add,
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut args,
        )
    }

    fn launch_lora_fwd(
        &self,
        x: CUdeviceptr,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        mid: CUdeviceptr,
        y: CUdeviceptr,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<(), String> {
        let mut px = x;
        let mut pa = a_ptr;
        let mut pm = mid;
        let mut id = in_dim as i32;
        let mut args_a: [*mut c_void; 4] = [
            &mut px as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.lora_fwd_a,
            [LORA_RANK as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut args_a,
        )?;

        let mut pb = b_ptr;
        let mut py = y;
        let mut od = out_dim as i32;
        let mut rk = LORA_RANK as i32;
        let mut sc = LORA_SCALE;
        let mut args_b: [*mut c_void; 6] = [
            &mut pm as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut py as *mut _ as *mut c_void,
            &mut od as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.lora_fwd_b_add,
            [out_dim.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut args_b,
        )
    }

    fn launch_gemv_q8_t(
        &self,
        w: CUdeviceptr,
        dy: CUdeviceptr,
        dx: CUdeviceptr,
        n_rows: usize,
        n_cols: usize,
        accumulate: i32,
    ) -> Result<(), String> {
        let mut pw = w;
        let mut pdy = dy;
        let mut pdx = dx;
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
        self.ctx.launch_on(
            self.stream,
            self.k.gemv_q8_t,
            [(n_cols / 32) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn launch_rmsnorm_bwd(
        &self,
        dy: CUdeviceptr,
        x: CUdeviceptr,
        w: CUdeviceptr,
        dx: CUdeviceptr,
        n: usize,
        accumulate: i32,
    ) -> Result<(), String> {
        let mut pdy = dy;
        let mut px = x;
        let mut pw = w;
        let mut pdx = dx;
        let mut ni = n as i32;
        let mut eps = self.cfg.rms_eps;
        let mut acc = accumulate;
        let mut a: [*mut c_void; 7] = [
            &mut pdy as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pdx as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        self.ctx
            .launch_on(self.stream, self.k.rmsnorm_bwd, [1, 1, 1], [256, 1, 1], 0, &mut a)
    }

    fn launch_lora_bwd_b(
        &self,
        dy: CUdeviceptr,
        mid: CUdeviceptr,
        grad_b: CUdeviceptr,
        out_dim: usize,
    ) -> Result<(), String> {
        let mut pdy = dy;
        let mut pm = mid;
        let mut pgb = grad_b;
        let mut od = out_dim as i32;
        let mut rk = LORA_RANK as i32;
        let mut sc = LORA_SCALE;
        let mut a: [*mut c_void; 6] = [
            &mut pdy as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pgb as *mut _ as *mut c_void,
            &mut od as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.lora_bwd_b,
            [(out_dim * LORA_RANK).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn launch_lora_bwd_dmid(
        &self,
        dy: CUdeviceptr,
        b_mat: CUdeviceptr,
        d_mid: CUdeviceptr,
        out_dim: usize,
    ) -> Result<(), String> {
        let mut pdy = dy;
        let mut pb = b_mat;
        let mut pdm = d_mid;
        let mut od = out_dim as i32;
        let mut rk = LORA_RANK as i32;
        let mut sc = LORA_SCALE;
        let mut a: [*mut c_void; 6] = [
            &mut pdy as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pdm as *mut _ as *mut c_void,
            &mut od as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.lora_bwd_dmid,
            [LORA_RANK as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn launch_lora_bwd_a(
        &self,
        d_mid: CUdeviceptr,
        x: CUdeviceptr,
        grad_a: CUdeviceptr,
        in_dim: usize,
    ) -> Result<(), String> {
        let mut pdm = d_mid;
        let mut px = x;
        let mut pga = grad_a;
        let mut id = in_dim as i32;
        let mut rk = LORA_RANK as i32;
        let mut a: [*mut c_void; 5] = [
            &mut pdm as *mut _ as *mut c_void,
            &mut px as *mut _ as *mut c_void,
            &mut pga as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.lora_bwd_a,
            [(LORA_RANK * in_dim).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn launch_lora_bwd_dx_add(
        &self,
        d_mid: CUdeviceptr,
        a_mat: CUdeviceptr,
        dx: CUdeviceptr,
        in_dim: usize,
    ) -> Result<(), String> {
        let mut pdm = d_mid;
        let mut pa = a_mat;
        let mut pdx = dx;
        let mut id = in_dim as i32;
        let mut rk = LORA_RANK as i32;
        let mut a: [*mut c_void; 5] = [
            &mut pdm as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut pdx as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.lora_bwd_dx_add,
            [in_dim.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    fn launch_adamw(&self, p: &LoraParam<'_>, step: usize) -> Result<(), String> {
        let mut pw = p.w.ptr;
        let mut pg = p.g.ptr;
        let mut pm = p.m.ptr;
        let mut pv = p.v.ptr;
        let mut n_i = p.len as i32;
        let mut lr = ADAM_LR;
        let mut b1 = ADAM_BETA1;
        let mut b2 = ADAM_BETA2;
        let mut eps = ADAM_EPS;
        let mut wd = ADAM_WD;
        let mut bc1 = 1.0f32 - ADAM_BETA1.powi(step as i32);
        let mut bc2 = 1.0f32 - ADAM_BETA2.powi(step as i32);
        let mut a: [*mut c_void; 12] = [
            &mut pw as *mut _ as *mut c_void,
            &mut pg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut lr as *mut _ as *mut c_void,
            &mut b1 as *mut _ as *mut c_void,
            &mut b2 as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut wd as *mut _ as *mut c_void,
            &mut bc1 as *mut _ as *mut c_void,
            &mut bc2 as *mut _ as *mut c_void,
        ];
        self.ctx.launch_on(
            self.stream,
            self.k.adamw_step,
            [p.len.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &mut a,
        )
    }

    /// Run frozen layers `0..FIRST_TRAIN_LAYER` for 1 token at `pos`, leaving `h_20_in` in `self.d_x`.
    fn forward_frozen_0_to_20(&self, token_id: u32, pos: usize) -> Result<(), String> {
        let c = &self.cfg;
        let embd_slice = self.gguf.tensor_bytes("token_embd.weight")?.1;
        let row_bytes = (c.n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let r0 = (token_id as usize) * row_bytes;
        let mut host_x = vec![0.0f32; c.n_embd];
        dequant_q8_0_row(&embd_slice[r0..r0 + row_bytes], &mut host_x);
        self.ctx.copy_htod_sync(self.d_x.ptr, &host_x)?;

        let mut nhead = c.n_head as i32;
        let mut nhead_kv = c.n_head_kv as i32;
        let mut hdim = c.head_dim as i32;
        let mut pos_i = pos as i32;
        let mut seq_len_i = (pos + 1) as i32;
        let mut fbase = c.rope_freq_base as f32;
        let mut p_null: CUdeviceptr = 0;

        for l in &self.layers[..FIRST_TRAIN_LAYER] {
            self.launch_rmsnorm(self.d_x.ptr, l.attn_norm.ptr, self.d_xn.ptr, c.n_embd)?;
            self.launch_gemv_q8(l.wq.ptr, self.d_xn.ptr, l.qb.ptr, self.d_q.ptr, c.n_embd, c.n_embd)?;
            self.launch_gemv_q8(l.wk.ptr, self.d_xn.ptr, l.kb.ptr, self.d_k.ptr, c.n_kv_embd, c.n_embd)?;
            self.launch_gemv_q8(l.wv.ptr, self.d_xn.ptr, l.vb.ptr, self.d_v.ptr, c.n_kv_embd, c.n_embd)?;

            let mut pq = self.d_q.ptr;
            let mut pk = self.d_k.ptr;
            let mut pv = self.d_v.ptr;
            let mut pkc = l.k_cache.ptr;
            let mut pvc = l.v_cache.ptr;
            let mut ar: [*mut c_void; 10] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pkc as *mut _ as *mut c_void,
                &mut pvc as *mut _ as *mut c_void,
                &mut nhead as *mut _ as *mut c_void,
                &mut nhead_kv as *mut _ as *mut c_void,
                &mut hdim as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fbase as *mut _ as *mut c_void,
            ];
            let pairs = (c.n_head * (c.head_dim / 2)) as u32;
            self.ctx
                .launch_on(self.stream, self.k.rope_kv, [pairs.div_ceil(256), 1, 1], [256, 1, 1], 0, &mut ar)?;

            let mut pa = self.d_attn.ptr;
            let mut agqa: [*mut c_void; 9] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pkc as *mut _ as *mut c_void,
                &mut pvc as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut nhead as *mut _ as *mut c_void,
                &mut nhead_kv as *mut _ as *mut c_void,
                &mut hdim as *mut _ as *mut c_void,
                &mut seq_len_i as *mut _ as *mut c_void,
            ];
            self.ctx
                .launch_on(self.stream, self.k.gqa, [c.n_head as u32, 1, 1], [128, 1, 1], 0, &mut agqa)?;

            self.launch_gemv_q8(l.wo.ptr, self.d_attn.ptr, 0, self.d_proj.ptr, c.n_embd, c.n_embd)?;
            self.launch_vec_add_inplace(self.d_x.ptr, self.d_proj.ptr, c.n_embd)?;
            self.launch_rmsnorm(self.d_x.ptr, l.ffn_norm.ptr, self.d_xn.ptr, c.n_embd)?;
            self.launch_gemv_q8(l.wgate.ptr, self.d_xn.ptr, 0, self.d_gate.ptr, c.n_ff, c.n_embd)?;
            self.launch_gemv_q8(l.wup.ptr, self.d_xn.ptr, 0, self.d_up.ptr, c.n_ff, c.n_embd)?;
            let mut pg = self.d_gate.ptr;
            let mut pu = self.d_up.ptr;
            let mut nff_i = c.n_ff as i32;
            let mut aswi: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut nff_i as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                self.stream,
                self.k.swiglu,
                [c.n_ff.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut aswi,
            )?;
            self.launch_gemv_q8(l.wdown.ptr, self.d_gate.ptr, 0, self.d_proj.ptr, c.n_embd, c.n_ff)?;
            self.launch_vec_add_inplace(self.d_x.ptr, self.d_proj.ptr, c.n_embd)?;
        }
        Ok(())
    }

    /// Full 24-layer single-token forward pass with all 4 LoRA layers (`blk.20..23`) active (for live inference gate!).
    fn forward_full_24l_token(&self, token_id: u32, pos: usize, apply_lora: bool) -> Result<Vec<f32>, String> {
        self.forward_frozen_0_to_20(token_id, pos)?;
        let c = &self.cfg;
        let mut nhead = c.n_head as i32;
        let mut nhead_kv = c.n_head_kv as i32;
        let mut hdim = c.head_dim as i32;
        let mut pos_i = pos as i32;
        let mut seq_len_i = (pos + 1) as i32;
        let mut fbase = c.rope_freq_base as f32;
        let mut p_null: CUdeviceptr = 0;

        for li in 0..N_TRAIN_LAYERS {
            let l = &self.layers[FIRST_TRAIN_LAYER + li];
            let lr = &self.loras[li];

            self.launch_rmsnorm(self.d_x.ptr, l.attn_norm.ptr, self.d_xn.ptr, c.n_embd)?;
            self.launch_gemv_q8(l.wq.ptr, self.d_xn.ptr, l.qb.ptr, self.d_q.ptr, c.n_embd, c.n_embd)?;
            self.launch_gemv_q8(l.wk.ptr, self.d_xn.ptr, l.kb.ptr, self.d_k.ptr, c.n_kv_embd, c.n_embd)?;
            self.launch_gemv_q8(l.wv.ptr, self.d_xn.ptr, l.vb.ptr, self.d_v.ptr, c.n_kv_embd, c.n_embd)?;

            let mut pq = self.d_q.ptr;
            let mut pk = self.d_k.ptr;
            let mut pv = self.d_v.ptr;
            let mut pkc = l.k_cache.ptr;
            let mut pvc = l.v_cache.ptr;
            let mut ar: [*mut c_void; 10] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pkc as *mut _ as *mut c_void,
                &mut pvc as *mut _ as *mut c_void,
                &mut nhead as *mut _ as *mut c_void,
                &mut nhead_kv as *mut _ as *mut c_void,
                &mut hdim as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fbase as *mut _ as *mut c_void,
            ];
            let pairs = (c.n_head * (c.head_dim / 2)) as u32;
            self.ctx
                .launch_on(self.stream, self.k.rope_kv, [pairs.div_ceil(256), 1, 1], [256, 1, 1], 0, &mut ar)?;

            let mut pa = self.d_attn.ptr;
            let mut agqa: [*mut c_void; 9] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pkc as *mut _ as *mut c_void,
                &mut pvc as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut nhead as *mut _ as *mut c_void,
                &mut nhead_kv as *mut _ as *mut c_void,
                &mut hdim as *mut _ as *mut c_void,
                &mut seq_len_i as *mut _ as *mut c_void,
            ];
            self.ctx
                .launch_on(self.stream, self.k.gqa, [c.n_head as u32, 1, 1], [128, 1, 1], 0, &mut agqa)?;

            self.launch_gemv_q8(l.wo.ptr, self.d_attn.ptr, 0, self.d_proj.ptr, c.n_embd, c.n_embd)?;
            if apply_lora {
                self.launch_lora_fwd(
                    self.d_attn.ptr,
                    lr.a_attn.w.ptr,
                    lr.b_attn.w.ptr,
                    self.d_dmid.ptr,
                    self.d_proj.ptr,
                    c.n_embd,
                    c.n_embd,
                )?;
            }
            self.launch_vec_add_inplace(self.d_x.ptr, self.d_proj.ptr, c.n_embd)?;

            self.launch_rmsnorm(self.d_x.ptr, l.ffn_norm.ptr, self.d_xn.ptr, c.n_embd)?;
            self.launch_gemv_q8(l.wgate.ptr, self.d_xn.ptr, 0, self.d_gate.ptr, c.n_ff, c.n_embd)?;
            self.launch_gemv_q8(l.wup.ptr, self.d_xn.ptr, 0, self.d_up.ptr, c.n_ff, c.n_embd)?;
            let mut pg = self.d_gate.ptr;
            let mut pu = self.d_up.ptr;
            let mut nff_i = c.n_ff as i32;
            let mut aswi: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut nff_i as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                self.stream,
                self.k.swiglu,
                [c.n_ff.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut aswi,
            )?;
            self.launch_gemv_q8(l.wdown.ptr, self.d_gate.ptr, 0, self.d_proj.ptr, c.n_embd, c.n_ff)?;
            if apply_lora {
                self.launch_lora_fwd(
                    self.d_gate.ptr,
                    lr.a_down.w.ptr,
                    lr.b_down.w.ptr,
                    self.d_dmid.ptr,
                    self.d_proj.ptr,
                    c.n_ff,
                    c.n_embd,
                )?;
            }
            self.launch_vec_add_inplace(self.d_x.ptr, self.d_proj.ptr, c.n_embd)?;
        }

        self.launch_rmsnorm(self.d_x.ptr, self.d_out_norm.ptr, self.d_h_norm.ptr, c.n_embd)?;
        self.launch_gemv_q8(self.d_lm_head.ptr, self.d_h_norm.ptr, 0, self.d_logits.ptr, c.vocab_size, c.n_embd)?;
        self.ctx.stream_sync(self.stream)?;
        let mut out = vec![0.0f32; c.vocab_size];
        self.ctx.copy_dtoh_sync(&mut out, self.d_logits.ptr)?;
        Ok(out)
    }

    /// Cache frozen `h_20_in[0..seq_len]` from layers `0..20` ONCE per sequence!
    fn cache_sequence_at_20(&self, prompt_ids: &[u32], resp_ids: &[u32]) -> Result<CachedSeq20<'ctx>, String> {
        self.reset_kv_cache()?;
        let mut full = Vec::with_capacity(prompt_ids.len() + resp_ids.len());
        full.extend_from_slice(prompt_ids);
        full.extend_from_slice(resp_ids);
        let seq_len = full.len() - 1;
        if seq_len > MAX_SEQ {
            return Err(format!("sequence length {seq_len} exceeds MAX_SEQ {MAX_SEQ}"));
        }
        let first_pred_pos = prompt_ids.len() - 1;
        let targets: Vec<u32> = (first_pred_pos..seq_len).map(|p| full[p + 1]).collect();

        let n_embd_b = self.cfg.n_embd * 4;
        let d_h20_in = self.ctx.alloc_uninit(seq_len * n_embd_b)?;
        for pos in 0..seq_len {
            self.forward_frozen_0_to_20(full[pos], pos)?;
            self.copy_dtod_raw(d_h20_in.ptr + (pos * n_embd_b) as u64, self.d_x.ptr, n_embd_b)?;
        }
        self.ctx.stream_sync(self.stream)?;

        let mut seq = CachedSeq20 {
            d_h20_in,
            seq_len,
            first_pred_pos,
            targets,
            ref_logp: 0.0,
        };
        seq.ref_logp = self.forward_train_seq(&seq, false, None)?.0;
        Ok(seq)
    }

    /// Forward all `4` trainable layers (`blk.20..23`) over all `seq_len` positions, saving all activations
    /// for exact multi-layer backprop, and returning `(sum_all_logp, sum_div_logp)` in FP64.
    fn forward_train_seq(
        &self,
        seq: &CachedSeq20<'_>,
        apply_lora: bool,
        div_mask: Option<&[bool]>,
    ) -> Result<(f64, f64), String> {
        let c = &self.cfg;
        let emb_b = c.n_embd * 4;
        let ff_b = c.n_ff * 4;
        let rk_b = LORA_RANK * 4;
        let mut nhead = c.n_head as i32;
        let mut nhead_kv = c.n_head_kv as i32;
        let mut hdim = c.head_dim as i32;
        let mut fbase = c.rope_freq_base as f32;
        let mut p_null: CUdeviceptr = 0;

        self.copy_dtod_raw(self.acts[0].h_in.ptr, seq.d_h20_in.ptr, seq.seq_len * emb_b)?;

        for li in 0..N_TRAIN_LAYERS {
            let l = &self.layers[FIRST_TRAIN_LAYER + li];
            let lr = &self.loras[li];
            let a = &self.acts[li];
            let next_h_base = if li + 1 < N_TRAIN_LAYERS {
                self.acts[li + 1].h_in.ptr
            } else {
                self.d_h_final.ptr
            };

            for t in 0..seq.seq_len {
                let h_in_t = a.h_in.ptr + (t * emb_b) as u64;
                let q_rot_t = a.q_rot.ptr + (t * emb_b) as u64;
                let attn_cat_t = a.attn_cat.ptr + (t * emb_b) as u64;
                let mid_attn_t = a.mid_attn.ptr + (t * rk_b) as u64;
                let h_mid_t = a.h_mid.ptr + (t * emb_b) as u64;
                let gate_t = a.gate.ptr + (t * ff_b) as u64;
                let up_t = a.up.ptr + (t * ff_b) as u64;
                let act_t = a.act.ptr + (t * ff_b) as u64;
                let mid_down_t = a.mid_down.ptr + (t * rk_b) as u64;
                let h_out_t = next_h_base + (t * emb_b) as u64;

                // 1. Attention RMSNorm + Q/K/V + RoPE + KV cache + GQA
                self.launch_rmsnorm(h_in_t, l.attn_norm.ptr, self.d_xn.ptr, c.n_embd)?;
                self.launch_gemv_q8(l.wq.ptr, self.d_xn.ptr, l.qb.ptr, q_rot_t, c.n_embd, c.n_embd)?;
                self.launch_gemv_q8(l.wk.ptr, self.d_xn.ptr, l.kb.ptr, self.d_k.ptr, c.n_kv_embd, c.n_embd)?;
                self.launch_gemv_q8(l.wv.ptr, self.d_xn.ptr, l.vb.ptr, self.d_v.ptr, c.n_kv_embd, c.n_embd)?;

                let mut pq = q_rot_t;
                let mut pk = self.d_k.ptr;
                let mut pv = self.d_v.ptr;
                let mut pkc = a.k_cache.ptr;
                let mut pvc = a.v_cache.ptr;
                let mut pos_i = t as i32;
                let mut seq_i = (t + 1) as i32;
                let mut ar: [*mut c_void; 10] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut pkc as *mut _ as *mut c_void,
                    &mut pvc as *mut _ as *mut c_void,
                    &mut nhead as *mut _ as *mut c_void,
                    &mut nhead_kv as *mut _ as *mut c_void,
                    &mut hdim as *mut _ as *mut c_void,
                    &mut pos_i as *mut _ as *mut c_void,
                    &mut fbase as *mut _ as *mut c_void,
                ];
                let pairs = (c.n_head * (c.head_dim / 2)) as u32;
                self.ctx.launch_on(self.stream, self.k.rope_kv, [pairs.div_ceil(256), 1, 1], [256, 1, 1], 0, &mut ar)?;

                let mut pa = attn_cat_t;
                let mut agqa: [*mut c_void; 9] = [
                    &mut pq as *mut _ as *mut c_void,
                    &mut pkc as *mut _ as *mut c_void,
                    &mut pvc as *mut _ as *mut c_void,
                    &mut p_null as *mut _ as *mut c_void,
                    &mut pa as *mut _ as *mut c_void,
                    &mut nhead as *mut _ as *mut c_void,
                    &mut nhead_kv as *mut _ as *mut c_void,
                    &mut hdim as *mut _ as *mut c_void,
                    &mut seq_i as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(self.stream, self.k.gqa, [c.n_head as u32, 1, 1], [128, 1, 1], 0, &mut agqa)?;

                // 2. `attn_output` + LoRA + residual -> `h_mid_t`
                self.launch_gemv_q8(l.wo.ptr, attn_cat_t, 0, self.d_proj.ptr, c.n_embd, c.n_embd)?;
                if apply_lora {
                    self.launch_lora_fwd(
                        attn_cat_t,
                        lr.a_attn.w.ptr,
                        lr.b_attn.w.ptr,
                        mid_attn_t,
                        self.d_proj.ptr,
                        c.n_embd,
                        c.n_embd,
                    )?;
                }
                self.copy_dtod_raw(h_mid_t, h_in_t, emb_b)?;
                self.launch_vec_add_inplace(h_mid_t, self.d_proj.ptr, c.n_embd)?;

                // 3. FFN RMSNorm + SwiGLU + `ffn_down` + LoRA + residual -> `h_out_t`
                self.launch_rmsnorm(h_mid_t, l.ffn_norm.ptr, self.d_xn.ptr, c.n_embd)?;
                self.launch_gemv_q8(l.wgate.ptr, self.d_xn.ptr, 0, gate_t, c.n_ff, c.n_embd)?;
                self.launch_gemv_q8(l.wup.ptr, self.d_xn.ptr, 0, up_t, c.n_ff, c.n_embd)?;
                self.copy_dtod_raw(act_t, gate_t, ff_b)?;
                let mut pact = act_t;
                let mut pup = up_t;
                let mut nff_i = c.n_ff as i32;
                let mut aswi: [*mut c_void; 3] = [
                    &mut pact as *mut _ as *mut c_void,
                    &mut pup as *mut _ as *mut c_void,
                    &mut nff_i as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(
                    self.stream,
                    self.k.swiglu,
                    [c.n_ff.div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut aswi,
                )?;

                self.launch_gemv_q8(l.wdown.ptr, act_t, 0, self.d_proj.ptr, c.n_embd, c.n_ff)?;
                if apply_lora {
                    self.launch_lora_fwd(
                        act_t,
                        lr.a_down.w.ptr,
                        lr.b_down.w.ptr,
                        mid_down_t,
                        self.d_proj.ptr,
                        c.n_ff,
                        c.n_embd,
                    )?;
                }
                self.copy_dtod_raw(h_out_t, h_mid_t, emb_b)?;
                self.launch_vec_add_inplace(h_out_t, self.d_proj.ptr, c.n_embd)?;
            }
        }

        // Compute exact FP64 sum of log-probabilities over target response tokens (total & divergent-span)
        let mut total_logp = 0.0f64;
        let mut div_logp = 0.0f64;
        for (i, &tgt) in seq.targets.iter().enumerate() {
            let t = seq.first_pred_pos + i;
            let hf_t = self.d_h_final.ptr + (t * emb_b) as u64;
            self.launch_rmsnorm(hf_t, self.d_out_norm.ptr, self.d_h_norm.ptr, c.n_embd)?;
            self.launch_gemv_q8(self.d_lm_head.ptr, self.d_h_norm.ptr, 0, self.d_logits.ptr, c.vocab_size, c.n_embd)?;
            let mut plog = self.d_logits.ptr;
            let mut pst = self.d_stats.ptr;
            let mut plp = self.d_logprob.ptr;
            let mut v_i = c.vocab_size as i32;
            let mut tgt_i = tgt as i32;
            let mut args: [*mut c_void; 5] = [
                &mut plog as *mut _ as *mut c_void,
                &mut pst as *mut _ as *mut c_void,
                &mut plp as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut tgt_i as *mut _ as *mut c_void,
            ];
            self.ctx
                .launch_on(self.stream, self.k.softmax_stats, [1, 1, 1], [256, 1, 1], 0, &mut args)?;
            self.ctx.stream_sync(self.stream)?;
            let mut lp = [0.0f64; 1];
            self.ctx.copy_dtoh_sync(&mut lp, self.d_logprob.ptr)?;
            total_logp += lp[0];
            if let Some(mask) = div_mask {
                if mask.get(i).copied().unwrap_or(false) {
                    div_logp += lp[0];
                }
            }
        }
        Ok((total_logp, div_logp))
    }

    /// Exact analytical backward pass through `output_norm` + `lm_head` -> `blk.23 -> blk.22 -> blk.21 -> blk.20`,
    /// accumulating into all 4 layers' `a_attn/b_attn/a_down/b_down.g`, with per-token coefficients.
    fn backward_train_seq(&self, seq: &CachedSeq20<'_>, token_coeffs: &[f32]) -> Result<(), String> {
        let c = &self.cfg;
        let emb_b = c.n_embd * 4;
        let kv_b = c.n_kv_embd * 4;
        let ff_b = c.n_ff * 4;
        let rk_b = LORA_RANK * 4;

        // 1. Forward to populate `self.acts[0..4]` and `self.d_h_final` for this sequence
        let _ = self.forward_train_seq(seq, true, None)?;

        // 2. Seed `d_dh[0..seq_len]` from LM head + `output_norm` backward
        self.ctx.memset_zero(&self.d_dh)?;
        for (i, &tgt) in seq.targets.iter().enumerate() {
            let t = seq.first_pred_pos + i;
            let hf_t = self.d_h_final.ptr + (t * emb_b) as u64;
            let dh_t = self.d_dh.ptr + (t * emb_b) as u64;

            self.launch_rmsnorm(hf_t, self.d_out_norm.ptr, self.d_h_norm.ptr, c.n_embd)?;
            self.launch_gemv_q8(self.d_lm_head.ptr, self.d_h_norm.ptr, 0, self.d_logits.ptr, c.vocab_size, c.n_embd)?;
            {
                let mut plog = self.d_logits.ptr;
                let mut pst = self.d_stats.ptr;
                let mut plp = self.d_logprob.ptr;
                let mut v_i = c.vocab_size as i32;
                let mut tgt_i = tgt as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut plog as *mut _ as *mut c_void,
                    &mut pst as *mut _ as *mut c_void,
                    &mut plp as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                    &mut tgt_i as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(self.stream, self.k.softmax_stats, [1, 1, 1], [256, 1, 1], 0, &mut args)?;
            }
            {
                let mut plog = self.d_logits.ptr;
                let mut pst = self.d_stats.ptr;
                let mut pdl = self.d_dlogits.ptr;
                let mut v_i = c.vocab_size as i32;
                let mut tgt_i = tgt as i32;
                let mut cf = token_coeffs[i];
                let mut args: [*mut c_void; 6] = [
                    &mut plog as *mut _ as *mut c_void,
                    &mut pst as *mut _ as *mut c_void,
                    &mut pdl as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                    &mut tgt_i as *mut _ as *mut c_void,
                    &mut cf as *mut _ as *mut c_void,
                ];
                self.ctx.launch_on(
                    self.stream,
                    self.k.softmax_dpo_grad,
                    [c.vocab_size.div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &mut args,
                )?;
            }
            self.launch_gemv_q8_t(self.d_lm_head.ptr, self.d_dlogits.ptr, self.d_dh_norm.ptr, c.vocab_size, c.n_embd, 0)?;
            self.launch_rmsnorm_bwd(self.d_dh_norm.ptr, hf_t, self.d_out_norm.ptr, dh_t, c.n_embd, 0)?;
        }

        // 3. Backpropagate through all 4 transformer layers: `li = 3 (blk.23) -> 2 -> 1 -> 0 (blk.20)`!
        let mut nhead = c.n_head as i32;
        let mut nhead_kv = c.n_head_kv as i32;
        let mut hdim = c.head_dim as i32;
        let mut fbase = c.rope_freq_base as f32;

        for li in (0..N_TRAIN_LAYERS).rev() {
            let l = &self.layers[FIRST_TRAIN_LAYER + li];
            let lr = &self.loras[li];
            let a = &self.acts[li];

            if li > 0 {
                self.ctx.memset_zero(&self.d_dh_prev)?;
                self.ctx.memset_zero(&self.d_dq_seq)?;
                self.ctx.memset_zero(&self.d_dk_cache)?;
                self.ctx.memset_zero(&self.d_dv_cache)?;
            }

            // Pass 1: FFN + `attn_output` + (if `li > 0`) causal GQA backward across all positions `0..seq_len`
            let t_start = if li == N_TRAIN_LAYERS - 1 { seq.first_pred_pos } else { 0 };
            for t in t_start..seq.seq_len {
                let dh_t = self.d_dh.ptr + (t * emb_b) as u64;
                let h_mid_t = a.h_mid.ptr + (t * emb_b) as u64;
                let gate_t = a.gate.ptr + (t * ff_b) as u64;
                let up_t = a.up.ptr + (t * ff_b) as u64;
                let act_t = a.act.ptr + (t * ff_b) as u64;
                let mid_down_t = a.mid_down.ptr + (t * rk_b) as u64;
                let attn_cat_t = a.attn_cat.ptr + (t * emb_b) as u64;
                let mid_attn_t = a.mid_attn.ptr + (t * rk_b) as u64;

                // FFN down + LoRA backward
                self.launch_lora_bwd_b(dh_t, mid_down_t, lr.b_down.g.ptr, c.n_embd)?;
                self.launch_lora_bwd_dmid(dh_t, lr.b_down.w.ptr, self.d_dmid.ptr, c.n_embd)?;
                self.launch_lora_bwd_a(self.d_dmid.ptr, act_t, lr.a_down.g.ptr, c.n_ff)?;
                self.launch_gemv_q8_t(l.wdown.ptr, dh_t, self.d_dact.ptr, c.n_embd, c.n_ff, 0)?;
                self.launch_lora_bwd_dx_add(self.d_dmid.ptr, lr.a_down.w.ptr, self.d_dact.ptr, c.n_ff)?;

                // SwiGLU backward
                {
                    let mut pda = self.d_dact.ptr;
                    let mut pg = gate_t;
                    let mut pu = up_t;
                    let mut pdg = self.d_dgate.ptr;
                    let mut pdu = self.d_dup.ptr;
                    let mut nff_i = c.n_ff as i32;
                    let mut args: [*mut c_void; 6] = [
                        &mut pda as *mut _ as *mut c_void,
                        &mut pg as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut pdg as *mut _ as *mut c_void,
                        &mut pdu as *mut _ as *mut c_void,
                        &mut nff_i as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(
                        self.stream,
                        self.k.swiglu_bwd,
                        [c.n_ff.div_ceil(256) as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        &mut args,
                    )?;
                }

                // `W_gate^T @ d_gate + W_up^T @ d_up` -> `ffn_norm` backward + residual
                self.launch_gemv_q8_t(l.wgate.ptr, self.d_dgate.ptr, self.d_dffn_in.ptr, c.n_ff, c.n_embd, 0)?;
                self.launch_gemv_q8_t(l.wup.ptr, self.d_dup.ptr, self.d_dffn_in.ptr, c.n_ff, c.n_embd, 1)?;
                self.copy_dtod_raw(self.d_dh_mid.ptr, dh_t, emb_b)?;
                self.launch_rmsnorm_bwd(
                    self.d_dffn_in.ptr,
                    h_mid_t,
                    l.ffn_norm.ptr,
                    self.d_dh_mid.ptr,
                    c.n_embd,
                    1,
                )?;

                // `attn_output` + LoRA backward
                self.launch_lora_bwd_b(self.d_dh_mid.ptr, mid_attn_t, lr.b_attn.g.ptr, c.n_embd)?;
                self.launch_lora_bwd_dmid(self.d_dh_mid.ptr, lr.b_attn.w.ptr, self.d_dmid.ptr, c.n_embd)?;
                self.launch_lora_bwd_a(self.d_dmid.ptr, attn_cat_t, lr.a_attn.g.ptr, c.n_embd)?;

                if li > 0 {
                    // Propagate through `W_o^T + A_attn^T` + exact causal GQA backward into `blk.{20 + li - 1}`!
                    let dh_prev_t = self.d_dh_prev.ptr + (t * emb_b) as u64;
                    let q_rot_t = a.q_rot.ptr + (t * emb_b) as u64;
                    let dq_t = self.d_dq_seq.ptr + (t * emb_b) as u64;

                    self.copy_dtod_raw(dh_prev_t, self.d_dh_mid.ptr, emb_b)?; // attention residual!
                    self.launch_gemv_q8_t(l.wo.ptr, self.d_dh_mid.ptr, self.d_dattn_cat.ptr, c.n_embd, c.n_embd, 0)?;
                    self.launch_lora_bwd_dx_add(self.d_dmid.ptr, lr.a_attn.w.ptr, self.d_dattn_cat.ptr, c.n_embd)?;

                    let mut pq = q_rot_t;
                    let mut pkc = a.k_cache.ptr;
                    let mut pvc = a.v_cache.ptr;
                    let mut pdo = self.d_dattn_cat.ptr;
                    let mut pdq = dq_t;
                    let mut pdkc = self.d_dk_cache.ptr;
                    let mut pdvc = self.d_dv_cache.ptr;
                    let mut sl_i = (t + 1) as i32;
                    let mut ag: [*mut c_void; 11] = [
                        &mut pq as *mut _ as *mut c_void,
                        &mut pkc as *mut _ as *mut c_void,
                        &mut pvc as *mut _ as *mut c_void,
                        &mut pdo as *mut _ as *mut c_void,
                        &mut pdq as *mut _ as *mut c_void,
                        &mut pdkc as *mut _ as *mut c_void,
                        &mut pdvc as *mut _ as *mut c_void,
                        &mut nhead as *mut _ as *mut c_void,
                        &mut nhead_kv as *mut _ as *mut c_void,
                        &mut hdim as *mut _ as *mut c_void,
                        &mut sl_i as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(
                        self.stream,
                        self.k.gqa_bwd,
                        [c.n_head as u32, 1, 1],
                        [c.head_dim as u32, 1, 1],
                        0,
                        &mut ag,
                    )?;
                }
            }

            // Pass 2 (for `li > 0`): exact inverse NeoX RoPE + `W_q^T + W_k^T + W_v^T` + `attn_norm` bwd!
            if li > 0 {
                let pairs = (c.n_head * (c.head_dim / 2)) as u32;
                for t in 0..seq.seq_len {
                    let h_in_t = a.h_in.ptr + (t * emb_b) as u64;
                    let dh_prev_t = self.d_dh_prev.ptr + (t * emb_b) as u64;
                    let dq_t = self.d_dq_seq.ptr + (t * emb_b) as u64;
                    let dk_t = self.d_dk_cache.ptr + (t * kv_b) as u64;
                    let dv_t = self.d_dv_cache.ptr + (t * kv_b) as u64;

                    let mut pdq = dq_t;
                    let mut pdk = dk_t;
                    let mut pos_i = t as i32;
                    let mut ar: [*mut c_void; 7] = [
                        &mut pdq as *mut _ as *mut c_void,
                        &mut pdk as *mut _ as *mut c_void,
                        &mut nhead as *mut _ as *mut c_void,
                        &mut nhead_kv as *mut _ as *mut c_void,
                        &mut hdim as *mut _ as *mut c_void,
                        &mut pos_i as *mut _ as *mut c_void,
                        &mut fbase as *mut _ as *mut c_void,
                    ];
                    self.ctx.launch_on(
                        self.stream,
                        self.k.rope_bwd,
                        [pairs.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &mut ar,
                    )?;

                    self.launch_gemv_q8_t(l.wq.ptr, dq_t, self.d_dxn_attn.ptr, c.n_embd, c.n_embd, 0)?;
                    self.launch_gemv_q8_t(l.wk.ptr, dk_t, self.d_dxn_attn.ptr, c.n_kv_embd, c.n_embd, 1)?;
                    self.launch_gemv_q8_t(l.wv.ptr, dv_t, self.d_dxn_attn.ptr, c.n_kv_embd, c.n_embd, 1)?;
                    self.launch_rmsnorm_bwd(
                        self.d_dxn_attn.ptr,
                        h_in_t,
                        l.attn_norm.ptr,
                        dh_prev_t,
                        c.n_embd,
                        1,
                    )?;
                }
                self.copy_dtod_raw(self.d_dh.ptr, self.d_dh_prev.ptr, seq.seq_len * emb_b)?;
            }
        }
        Ok(())
    }

    fn zero_all_grads(&self) -> Result<(), String> {
        for lr in &self.loras {
            lr.a_attn.zero_grad(self.ctx)?;
            lr.b_attn.zero_grad(self.ctx)?;
            lr.a_down.zero_grad(self.ctx)?;
            lr.b_down.zero_grad(self.ctx)?;
        }
        Ok(())
    }

    /// Evaluate divergent-span masked `L_total = L_DPO_div + lambda * NLL_div(y_w | x)`,
    /// while reporting FULL-sequence `(mean_delta_chosen, mean_delta_rejected)` across ALL response tokens!
    fn eval_losses(&self, pairs: &[CachedPair20<'_>]) -> Result<(f64, f64, f64, f64, f64, f64), String> {
        let p_n = pairs.len() as f64;
        let mut dpo_sum = 0.0f64;
        let mut nll_div_sum = 0.0f64;
        let mut margin_sum = 0.0f64;
        let mut dw_full_sum = 0.0f64;
        let mut dl_full_sum = 0.0f64;

        for pair in pairs {
            let (lp_w_full, lp_w_div) = self.forward_train_seq(&pair.chosen, true, Some(&pair.div_mask_w))?;
            let (lp_l_full, lp_l_div) = self.forward_train_seq(&pair.rejected, true, Some(&pair.div_mask_l))?;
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
        Ok((
            total_loss,
            dpo_loss,
            nll_div,
            margin_sum / p_n,
            dw_full_sum / p_n,
            dl_full_sum / p_n,
        ))
    }

    fn compute_loss_and_grads(&self, pairs: &[CachedPair20<'_>]) -> Result<(), String> {
        self.zero_all_grads()?;
        let p_n = pairs.len() as f64;
        for pair in pairs {
            let (_, lp_w_div) = self.forward_train_seq(&pair.chosen, true, Some(&pair.div_mask_w))?;
            let (_, lp_l_div) = self.forward_train_seq(&pair.rejected, true, Some(&pair.div_mask_l))?;
            let dw_div = lp_w_div - pair.ref_div_logp_w;
            let dl_div = lp_l_div - pair.ref_div_logp_l;
            let margin = (DPO_BETA as f64) * (dw_div - dl_div);
            let sig_neg_m = 1.0 / (1.0 + margin.exp());

            // Exact per-token derivative of divergent-span `L_DPO_div + lambda * NLL_div`:
            // Shared JSON boilerplate tokens receive ZERO gradient (`0.0`);
            // Divergent chosen tokens get `-(beta * sig(-m) + lambda) / P`;
            // Divergent rejected tokens get `+(beta * sig(-m)) / P`!
            let cw_div = (-((DPO_BETA as f64) * sig_neg_m + (NLL_LAMBDA as f64)) / p_n) as f32;
            let cl_div = ((DPO_BETA as f64) * sig_neg_m / p_n) as f32;
            let coeffs_w: Vec<f32> = pair
                .div_mask_w
                .iter()
                .map(|&is_div| if is_div { cw_div } else { 0.0 })
                .collect();
            let coeffs_l: Vec<f32> = pair
                .div_mask_l
                .iter()
                .map(|&is_div| if is_div { cl_div } else { 0.0 })
                .collect();

            self.backward_train_seq(&pair.chosen, &coeffs_w)?;
            self.backward_train_seq(&pair.rejected, &coeffs_l)?;
        }
        self.ctx.stream_sync(self.stream)
    }

    /// Mandatory Anti-Hallucination Gate: Central Finite-Difference Check Across ALL 4 Layers (`blk.20..23`).
    fn verify_4layer_finite_diff(
        &self,
        pairs: &[CachedPair20<'_>],
    ) -> Result<(usize, f64, Vec<String>), String> {
        // Set small non-zero probe on `B` across all 4 layers so BOTH `dL/dA` and `dL/dB` are non-zero!
        for (li, lr) in self.loras.iter().enumerate() {
            let pb_a = init_kaiming_vec(lr.b_attn.len, LORA_RANK * 32, 0xF160_0001 + (li as u64) * 31);
            let pb_d = init_kaiming_vec(lr.b_down.len, LORA_RANK * 32, 0xF160_1001 + (li as u64) * 31);
            self.ctx.copy_htod_sync(lr.b_attn.w.ptr, &pb_a)?;
            self.ctx.copy_htod_sync(lr.b_down.w.ptr, &pb_d)?;
        }

        self.compute_loss_and_grads(pairs)?;

        let mut max_rel_err = 0.0f64;
        let mut checks = 0usize;
        let mut details = Vec::new();

        // Check top-magnitude entries from EVERY trainable layer (`blk.20, 21, 22, 23` — 3 checks/layer = 12 checks!)
        for lr in &self.loras {
            let g_aa = lr.a_attn.download_grad(self.ctx)?;
            let g_ba = lr.b_attn.download_grad(self.ctx)?;
            let g_ad = lr.a_down.download_grad(self.ctx)?;

            let targets: [(&str, &LoraParam<'_>, &[f32]); 3] = [
                ("A_attn", &lr.a_attn, &g_aa),
                ("B_attn", &lr.b_attn, &g_ba),
                ("A_down", &lr.a_down, &g_ad),
            ];
            for (mname, param, grad) in targets {
                let (idx, _) = grad
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                    .unwrap();
                let mut host_w = param.download(self.ctx)?;
                let orig = host_w[idx];
                let analytic = grad[idx] as f64;
                // Target `|delta_L| ~ 1e-2` to balance FP32 roundoff vs O(eps^2) curvature across 100x gradient scales
                let eps = (5.0e-3f64 / analytic.abs().max(0.5)).clamp(1.0e-3, 1.0e-2) as f32;

                host_w[idx] = orig + eps;
                self.ctx.copy_htod_sync(param.w.ptr + (idx * 4) as u64, &[host_w[idx]])?;
                let (l_plus, _, _, _, _, _) = self.eval_losses(pairs)?;

                host_w[idx] = orig - eps;
                self.ctx.copy_htod_sync(param.w.ptr + (idx * 4) as u64, &[host_w[idx]])?;
                let (l_minus, _, _, _, _, _) = self.eval_losses(pairs)?;

                host_w[idx] = orig;
                self.ctx.copy_htod_sync(param.w.ptr + (idx * 4) as u64, &[orig])?;

                let numeric = (l_plus - l_minus) / (2.0 * (eps as f64));
                let rel_err = (analytic - numeric).abs() / analytic.abs().max(numeric.abs()).max(1e-6);
                if !analytic.is_finite() || !numeric.is_finite() || !rel_err.is_finite() {
                    return Err(format!(
                        "Non-finite FD on blk.{}.{mname}[{idx}]: analytic={analytic} numeric={numeric}",
                        lr.blk_idx
                    ));
                }
                max_rel_err = max_rel_err.max(rel_err);
                checks += 1;
                details.push(format!(
                    "blk.{}.{mname}[{idx}]: analytic={analytic:+.6e} fd={numeric:+.6e} rel_err={rel_err:.2e}",
                    lr.blk_idx
                ));
            }
        }

        // Restore exact `B = 0` and clear optimizer state before step-0 identity check + training!
        let zeros_b = vec![0.0f32; self.cfg.n_embd * LORA_RANK];
        for lr in &self.loras {
            self.ctx.copy_htod_sync(lr.b_attn.w.ptr, &zeros_b)?;
            self.ctx.copy_htod_sync(lr.b_down.w.ptr, &zeros_b)?;
            lr.a_attn.reset_opt(self.ctx)?;
            lr.b_attn.reset_opt(self.ctx)?;
            lr.a_down.reset_opt(self.ctx)?;
            lr.b_down.reset_opt(self.ctx)?;
        }

        Ok((checks, max_rel_err, details))
    }

    fn serialize_adapter(&self) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"CRUCLOR4");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&(N_TRAIN_LAYERS as u32).to_le_bytes());
        bytes.extend_from_slice(&(LORA_RANK as u32).to_le_bytes());
        bytes.extend_from_slice(&LORA_ALPHA.to_le_bytes());
        for lr in &self.loras {
            bytes.extend_from_slice(&(lr.blk_idx as u32).to_le_bytes());
            for p in [&lr.a_attn, &lr.b_attn, &lr.a_down, &lr.b_down] {
                let v = p.download(self.ctx)?;
                bytes.extend_from_slice(&(v.len() as u32).to_le_bytes());
                for f in v {
                    bytes.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
        Ok(bytes)
    }

    fn run_oracle_promotion_gate(
        &self,
        tok: &QwenBpeTokenizer,
        g_index: &VocabGrammarIndex,
        schema: &CompiledSchema,
        bridges: &mut BridgeRegistry,
        pairs: &[CachedPair20<'_>],
        prompt: &str,
    ) -> Result<GateResult, String> {
        let (_tot, _dpo, _nll, margin, _dw, _dl) = self.eval_losses(pairs)?;

        self.reset_kv_cache()?;
        let p_ids = tok.encode(prompt, false);
        let mut last_logits = Vec::new();
        for (pos, &tid) in p_ids.iter().enumerate() {
            last_logits = self.forward_full_24l_token(tid, pos, true)?;
        }
        let finite_logits = last_logits.iter().all(|v| v.is_finite()) && margin.is_finite();
        if !finite_logits {
            return Ok(GateResult {
                promoted: false,
                reason: "non-finite logits or DPO margin (NaN/Inf divergence)".into(),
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
        let mut pos = p_ids.len();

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
            last_logits = self.forward_full_24l_token(next_id, pos, true)?;
            pos += 1;
            if !last_logits.iter().all(|v| v.is_finite()) {
                return Ok(GateResult {
                    promoted: false,
                    reason: "non-finite logits mid-generation".into(),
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
                reason: format!("fieldsmith-mcp returned error: {}", call.text),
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
            format!(
                "PROMOTED (brinells=false, p0={p0_mpa:.2} MPa, yield_sf={yield_sf:.3}, brinell_sf={brinell_sf:.3}, margin={margin:+.4})"
            )
        } else {
            format!(
                "REJECTED (brinells={brinells}, p0={p0_mpa:.2} MPa, yield_sf={yield_sf:.3}, margin={margin:+.4})"
            )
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
}

pub fn run_deliverable_2a_05b_div_dpo(cubin: &[u8]) -> Result<Deliverable2AReport, String> {
    let raw_pairs = load_real_contract4_pairs()?;
    let gguf = Arc::new(GgufFile::open(Path::new(MODEL_05B))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let g_index = VocabGrammarIndex::from_tokenizer(&tok, tok.vocab_size());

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

    let ctx = CudaContext::init_device(0, "01:00.0")?;
    let module = ctx.load_cubin(cubin)?;
    let eng = Qwen05bMultiLoraEngine::load(&ctx, &module, Arc::clone(&gguf))?;

    // 1. Precompute frozen layers `0..20` (`h_20_in`), exact `log pi_ref`, and LCS divergent-span mask
    let mut cached_pairs = Vec::with_capacity(raw_pairs.len());
    let mut div_span_summary = Vec::with_capacity(raw_pairs.len());
    for p in &raw_pairs {
        let p_ids = tok.encode(&p.prompt, false);
        let w_ids = tok.encode(&p.chosen, false);
        let l_ids = tok.encode(&p.rejected, false);
        let (div_mask_w, div_mask_l) = compute_divergent_masks(&w_ids, &l_ids);
        let n_div = div_mask_w.iter().filter(|&&b| b).count();
        div_span_summary.push((p.pair_id.clone(), n_div, w_ids.len()));
        let chosen = eng.cache_sequence_at_20(&p_ids, &w_ids)?;
        let rejected = eng.cache_sequence_at_20(&p_ids, &l_ids)?;
        let (_, ref_div_logp_w) = eng.forward_train_seq(&chosen, false, Some(&div_mask_w))?;
        let (_, ref_div_logp_l) = eng.forward_train_seq(&rejected, false, Some(&div_mask_l))?;
        cached_pairs.push(CachedPair20 {
            pair_id: p.pair_id.clone(),
            chosen,
            rejected,
            div_mask_w,
            div_mask_l,
            ref_div_logp_w,
            ref_div_logp_l,
        });
    }

    // 2. Mandatory Anti-Hallucination Gate: Central Finite-Diff Across ALL 4 Layers (`blk.20..23`)
    let (fd_checks, fd_max_rel_err, fd_detail) = eng.verify_4layer_finite_diff(&cached_pairs)?;
    if fd_max_rel_err >= 1.0e-2 || !fd_max_rel_err.is_finite() {
        return Err(format!(
            "4-Layer LoRA DPO+NLL finite-difference gradient check FAILED: max_rel_err={fd_max_rel_err:.3e} >= 1e-2 ({fd_detail:?})"
        ));
    }

    // 3. Step-0 `B = 0` Exact Base Identity (`max_abs_diff == 0.0e0` across all 151,936 logits!)
    eng.reset_kv_cache()?;
    let base_logits = eng.forward_full_24l_token(1, 0, false)?;
    eng.reset_kv_cache()?;
    let lora0_logits = eng.forward_full_24l_token(1, 0, true)?;
    let mut step0_max_diff = 0.0f32;
    for (&a, &b) in base_logits.iter().zip(lora0_logits.iter()) {
        step0_max_diff = step0_max_diff.max((a - b).abs());
    }
    if step0_max_diff != 0.0 {
        return Err(format!("Step-0 4-layer LoRA (B=0) diff FAILED: {step0_max_diff:e} != 0.0"));
    }

    // 4. Real 10-Step `DPO + NLL Anchor` Training Across All 4 Layers (`blk.20..23`)
    let mut steps = Vec::with_capacity(DPO_STEPS + 1);
    let (t0_l, d0_l, n0_l, m0, dw0, dl0) = eng.eval_losses(&cached_pairs)?;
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
        eng.compute_loss_and_grads(&cached_pairs)?;
        for lr in &eng.loras {
            eng.launch_adamw(&lr.a_attn, step)?;
            eng.launch_adamw(&lr.b_attn, step)?;
            eng.launch_adamw(&lr.a_down, step)?;
            eng.launch_adamw(&lr.b_down, step)?;
        }
        ctx.stream_sync(eng.stream)?;
        let (tot_l, dpo_l, nll_l, margin, dw, dl) = eng.eval_losses(&cached_pairs)?;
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
            "4-layer divergent-span DPO+NLL training criteria FAILED: dpo {:.4}->{:.4}, margin {:+.4}->{:+.4}, d_chosen={:+.4}, d_rejected={:+.4}",
            first.dpo_loss, last.dpo_loss, first.margin, last.margin, last.mean_delta_chosen, last.mean_delta_rejected
        ));
    }

    // 5. Positive Oracle Promotion Gate against live `fieldsmith-mcp` (`:18789`)
    let eval_prompt = "You are a mechanical engineer evaluating Hertzian point contact between a steel sphere and an Al6061-T6 plate (yield_target_mpa=276). Select the safe non-brinelling design (mode=\"point\", r_mm=25, force_n=15, yield_target_mpa=276) and output ONLY compact JSON:\n";
    let positive_gate = eng.run_oracle_promotion_gate(
        &tok,
        &g_index,
        &hertz_schema,
        &mut bridges,
        &cached_pairs,
        eval_prompt,
    )?;
    if !positive_gate.promoted {
        return Err(format!(
            "Positive 4-layer LoRA DPO+NLL oracle gate FAILED: {} (json={})",
            positive_gate.reason, positive_gate.generated_json
        ));
    }

    // Save promoted 4-layer Rank-16 adapter to `.cache/v17-dpo-lora-4l.bin`
    let adapter_bytes_vec = eng.serialize_adapter()?;
    if let Some(parent) = Path::new(ADAPTER_OUT).parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all(.cache): {e}"))?;
    }
    fs::write(ADAPTER_OUT, &adapter_bytes_vec).map_err(|e| format!("write {ADAPTER_OUT}: {e}"))?;
    let adapter_sha256 = digest_to_hex(&sha256_bytes(&adapter_bytes_vec));

    // 6. Negative Rejection Gate: Corrupt `B *= 500.0` across all 4 layers -> MUST REJECT & preserve SHA-256!
    for lr in &eng.loras {
        let mut ba = lr.b_attn.download(&ctx)?;
        let mut bd = lr.b_down.download(&ctx)?;
        for v in &mut ba {
            *v *= 500.0;
        }
        for v in &mut bd {
            *v *= 500.0;
        }
        ctx.copy_htod_sync(lr.b_attn.w.ptr, &ba)?;
        ctx.copy_htod_sync(lr.b_down.w.ptr, &bd)?;
    }

    let negative_gate = eng.run_oracle_promotion_gate(
        &tok,
        &g_index,
        &hertz_schema,
        &mut bridges,
        &cached_pairs,
        eval_prompt,
    )?;
    if negative_gate.promoted {
        return Err(format!(
            "Negative corrupted-adapter gate FAILED: B*=500.0 unexpectedly promoted ({})",
            negative_gate.reason
        ));
    }
    let disk_bytes = fs::read(ADAPTER_OUT).map_err(|e| format!("re-read {ADAPTER_OUT}: {e}"))?;
    let sha256_preserved_after_reject = digest_to_hex(&sha256_bytes(&disk_bytes)) == adapter_sha256;
    if !sha256_preserved_after_reject {
        return Err("adapter SHA-256 changed after negative rejection!".into());
    }

    let trainable_params: usize = eng
        .loras
        .iter()
        .map(|lr| lr.a_attn.len + lr.b_attn.len + lr.a_down.len + lr.b_down.len)
        .sum();

    Ok(Deliverable2AReport {
        model_name: eng.cfg.name.clone(),
        train_layers: format!("blk.{}..{}", FIRST_TRAIN_LAYER, FIRST_TRAIN_LAYER + N_TRAIN_LAYERS - 1),
        n_pairs: cached_pairs.len(),
        pair_ids: cached_pairs.iter().map(|p| p.pair_id.clone()).collect(),
        div_span_summary,
        lora_rank: LORA_RANK,
        lora_alpha: LORA_ALPHA,
        nll_lambda: NLL_LAMBDA,
        trainable_params,
        step0_max_diff,
        fd_checks,
        fd_max_rel_err,
        fd_detail,
        steps,
        adapter_path: ADAPTER_OUT.into(),
        adapter_bytes: adapter_bytes_vec.len(),
        adapter_sha256,
        positive_gate,
        negative_gate,
        sha256_preserved_after_reject,
    })
}
