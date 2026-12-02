//! Horizon 5 Pre-Flight (V15 Deliverable 2):
//! Pure-SASS `sm_120` Rank-16 `LoRA` DPO Offline Consolidation on real Contract #4 trajectories
//! (`forge/trajectories/horizon3-v11.jsonl` + `forge/trajectories/horizon4-v14.jsonl`) on `0000:01:00.0`.
//!
//! Zero PyTorch, zero Python, zero cuBLAS, zero cuDNN — 100% custom `sm_120` SASS forward,
//! exact analytical backprop (`softmax_dpo_grad` -> `gemv_q8_0_t` -> `rmsnorm_bwd` -> `swiglu_bwd`
//! -> `lora_bwd` -> `adamw_step`), central finite-difference gradient gate (`max_rel_err < 1e-2`),
//! and live `fieldsmith-mcp` (`:18789`) positive promotion + negative corruption rejection gate.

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
pub const ADAPTER_OUT: &str = ".cache/v15-dpo-lora.bin";
pub const FIELDSMITH_URL: &str = "http://127.0.0.1:18789/mcp";

const LORA_RANK: usize = 16;
const LORA_ALPHA: f32 = 32.0;
const LORA_SCALE: f32 = LORA_ALPHA / (LORA_RANK as f32); // 2.0
const DPO_BETA: f32 = 0.1;
const DPO_STEPS: usize = 10;
const ADAM_LR: f32 = 2.5e-4;
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1.0e-8;
const ADAM_WD: f32 = 0.01;
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

#[derive(Debug, Clone)]
pub struct DpoStepLog {
    pub step: usize,
    pub loss: f64,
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
pub struct Deliverable2Report {
    pub model_name: String,
    pub n_pairs: usize,
    pub pair_ids: Vec<String>,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub trainable_params: usize,
    pub step0_max_diff: f32,
    pub fd_checks: usize,
    pub fd_max_rel_err: f64,
    pub fd_detail: Vec<String>,
    pub steps: Vec<DpoStepLog>,
    pub adapter_path: String,
    pub adapter_bytes: usize,
    pub adapter_sha256: String,
    pub positive_gate: GateResult,
    pub negative_gate: GateResult,
    pub sha256_preserved_after_reject: bool,
}

struct PreferencePair {
    pair_id: String,
    prompt: String,
    chosen: String,
    rejected: String,
}

fn load_real_contract4_pairs() -> Result<Vec<PreferencePair>, String> {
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
        return Err("no real Contract #4 preference pairs found in forge/trajectories/".into());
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

/// Deterministic Kaiming-style PRNG (SplitMix64 -> uniform `[-bound, +bound]`).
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
        let u = ((z >> 11) as f64) / ((1u64 << 53) as f64); // [0, 1)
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

struct LoraKernels {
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
}

impl LoraKernels {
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
        })
    }
}

/// Cached frozen hidden inputs into `blk.23.attn_output` for one completion token:
/// `h_in` (`[896]`, residual entering `blk.23`) and `attn_cat` (`[896]`, causal GQA output).
struct CachedTokenState<'ctx> {
    d_h_in: DevBuf<'ctx>,
    d_attn_cat: DevBuf<'ctx>,
    target_id: u32,
}

struct CachedSequence<'ctx> {
    tokens: Vec<CachedTokenState<'ctx>>,
    ref_logp: f64,
}

struct CachedPair<'ctx> {
    pair_id: String,
    chosen: CachedSequence<'ctx>,
    rejected: CachedSequence<'ctx>,
}

struct Qwen05bLoraEngine<'ctx> {
    ctx: &'ctx CudaContext,
    stream: CUstream, // Default stream (null): 100% hardware-serialized with memset/HtoD/DtoH!
    k: LoraKernels,
    gguf: Arc<GgufFile>,
    cfg: QwenConfig,
    layers: Vec<GpuLayer05b<'ctx>>,
    d_out_norm: DevBuf<'ctx>,
    d_lm_head: DevBuf<'ctx>,
    // Rank-16 LoRA adapters on final block (`blk.23.attn_output` and `blk.23.ffn_down`)
    a_attn: LoraParam<'ctx>,
    b_attn: LoraParam<'ctx>,
    a_down: LoraParam<'ctx>,
    b_down: LoraParam<'ctx>,
    // Forward scratch
    d_x: DevBuf<'ctx>,
    d_xn: DevBuf<'ctx>,
    d_q: DevBuf<'ctx>,
    d_k: DevBuf<'ctx>,
    d_v: DevBuf<'ctx>,
    d_attn: DevBuf<'ctx>,
    d_proj: DevBuf<'ctx>,
    d_h_mid: DevBuf<'ctx>,
    d_ffn_in: DevBuf<'ctx>,
    d_gate: DevBuf<'ctx>,
    d_up: DevBuf<'ctx>,
    d_act: DevBuf<'ctx>,
    d_h_out: DevBuf<'ctx>,
    d_h_norm: DevBuf<'ctx>,
    d_logits: DevBuf<'ctx>,
    d_mid_attn: DevBuf<'ctx>,
    d_mid_down: DevBuf<'ctx>,
    d_stats: DevBuf<'ctx>,
    d_logprob: DevBuf<'ctx>,
    // Backward scratch
    d_dlogits: DevBuf<'ctx>,
    d_dh_norm: DevBuf<'ctx>,
    d_dh_out: DevBuf<'ctx>,
    d_dh_mid: DevBuf<'ctx>,
    d_dmid: DevBuf<'ctx>,
    d_dact: DevBuf<'ctx>,
    d_dgate: DevBuf<'ctx>,
    d_dup: DevBuf<'ctx>,
    d_dffn_in: DevBuf<'ctx>,
}

impl<'ctx> Qwen05bLoraEngine<'ctx> {
    fn load(
        ctx: &'ctx CudaContext,
        module: &CudaModule<'ctx>,
        gguf: Arc<GgufFile>,
        max_ctx: usize,
    ) -> Result<Self, String> {
        let cfg = QwenModel::from_gguf(Arc::clone(&gguf), 1)?.cfg;
        let k = LoraKernels::load(module)?;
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
                k_cache: ctx.alloc_zeroed(max_ctx * cfg.n_kv_embd * 4)?,
                v_cache: ctx.alloc_zeroed(max_ctx * cfg.n_kv_embd * 4)?,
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

        // Rank-16 LoRA adapters: Kaiming A, exact zero B -> 0.0 diff at step 0!
        let a_attn_init = init_kaiming_vec(LORA_RANK * cfg.n_embd, cfg.n_embd, 0xC001_5090_0001);
        let b_attn_init = vec![0.0f32; cfg.n_embd * LORA_RANK];
        let a_down_init = init_kaiming_vec(LORA_RANK * cfg.n_ff, cfg.n_ff, 0xC001_5090_0002);
        let b_down_init = vec![0.0f32; cfg.n_embd * LORA_RANK];

        Ok(Self {
            ctx,
            stream,
            k,
            gguf,
            layers,
            d_out_norm,
            d_lm_head,
            a_attn: LoraParam::new(ctx, &a_attn_init)?,
            b_attn: LoraParam::new(ctx, &b_attn_init)?,
            a_down: LoraParam::new(ctx, &a_down_init)?,
            b_down: LoraParam::new(ctx, &b_down_init)?,
            d_x: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_xn: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_q: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_k: ctx.alloc_zeroed(cfg.n_kv_embd * 4)?,
            d_v: ctx.alloc_zeroed(cfg.n_kv_embd * 4)?,
            d_attn: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_proj: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_h_mid: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_ffn_in: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_gate: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_up: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_act: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_h_out: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_h_norm: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_logits: ctx.alloc_zeroed(cfg.vocab_size * 4)?,
            d_mid_attn: ctx.alloc_zeroed(LORA_RANK * 4)?,
            d_mid_down: ctx.alloc_zeroed(LORA_RANK * 4)?,
            d_stats: ctx.alloc_zeroed(2 * 4)?,
            d_logprob: ctx.alloc_zeroed(8)?,
            d_dlogits: ctx.alloc_zeroed(cfg.vocab_size * 4)?,
            d_dh_norm: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_dh_out: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_dh_mid: ctx.alloc_zeroed(cfg.n_embd * 4)?,
            d_dmid: ctx.alloc_zeroed(LORA_RANK * 4)?,
            d_dact: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_dgate: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_dup: ctx.alloc_zeroed(cfg.n_ff * 4)?,
            d_dffn_in: ctx.alloc_zeroed(cfg.n_embd * 4)?,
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

    fn launch_vec_add_copy(&self, a: &DevBuf<'_>, b_ptr: CUdeviceptr, out: &DevBuf<'_>, n: usize) -> Result<(), String> {
        self.ctx.copy_dtod_async(out, a, n * 4, self.stream)?;
        self.launch_vec_add_inplace(out.ptr, b_ptr, n)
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

    /// Run frozen layers `0..22` + `blk.23` pre-attention (`RMSNorm -> Q/K/V -> RoPE+KV -> GQA`),
    /// leaving `h_in` in `self.d_x` and `attn_cat` in `self.d_attn`.
    fn forward_frozen_prefix(&self, token_id: u32, pos: usize) -> Result<(), String> {
        let c = &self.cfg;
        let embd_slice = self.gguf.tensor_bytes("token_embd.weight")?.1;
        let row_bytes = (c.n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let r0 = (token_id as usize) * row_bytes;
        let mut host_x = vec![0.0f32; c.n_embd];
        dequant_q8_0_row(&embd_slice[r0..r0 + row_bytes], &mut host_x);
        self.ctx.stream_sync(self.stream)?;
        self.ctx.copy_htod_sync(self.d_x.ptr, &host_x)?;

        let mut nhead = c.n_head as i32;
        let mut nhead_kv = c.n_head_kv as i32;
        let mut hdim = c.head_dim as i32;
        let mut pos_i = pos as i32;
        let mut seq_len_i = (pos + 1) as i32;
        let mut fbase = c.rope_freq_base as f32;
        let mut p_null: CUdeviceptr = 0;
        let last_l = c.n_layer - 1;

        for (li, l) in self.layers.iter().enumerate() {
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
            self.ctx.launch_on(
                self.stream,
                self.k.rope_kv,
                [pairs.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &mut ar,
            )?;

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
            self.ctx.launch_on(
                self.stream,
                self.k.gqa,
                [c.n_head as u32, 1, 1],
                [128, 1, 1],
                0,
                &mut agqa,
            )?;

            if li == last_l {
                // Stop right before `blk.23.attn_output`!
                break;
            }

            // Complete frozen layer `li` (`attn_output` + FFN)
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

    /// Forward trainable `blk.23` (`attn_output + LoRA` -> `FFN + LoRA` -> `output_norm` -> `lm_head`).
    fn forward_trainable_head(
        &self,
        h_in: &DevBuf<'_>,
        attn_cat_ptr: CUdeviceptr,
        apply_lora: bool,
    ) -> Result<(), String> {
        let c = &self.cfg;
        let l = self.layers.last().unwrap();

        // 1. `proj_o = W_o @ attn_cat + scale * B_attn @ (A_attn @ attn_cat)`
        self.launch_gemv_q8(l.wo.ptr, attn_cat_ptr, 0, self.d_proj.ptr, c.n_embd, c.n_embd)?;
        if apply_lora {
            self.launch_lora_fwd(
                attn_cat_ptr,
                self.a_attn.w.ptr,
                self.b_attn.w.ptr,
                self.d_mid_attn.ptr,
                self.d_proj.ptr,
                c.n_embd,
                c.n_embd,
            )?;
        }
        // 2. `h_mid = h_in + proj_o`
        self.launch_vec_add_copy(h_in, self.d_proj.ptr, &self.d_h_mid, c.n_embd)?;

        // 3. `ffn_in = RMSNorm(h_mid, ffn_norm)`
        self.launch_rmsnorm(self.d_h_mid.ptr, l.ffn_norm.ptr, self.d_ffn_in.ptr, c.n_embd)?;

        // 4. `gate = W_gate @ ffn_in`, `up = W_up @ ffn_in`, `act = silu(gate) * up` (preserving `gate`!)
        self.launch_gemv_q8(l.wgate.ptr, self.d_ffn_in.ptr, 0, self.d_gate.ptr, c.n_ff, c.n_embd)?;
        self.launch_gemv_q8(l.wup.ptr, self.d_ffn_in.ptr, 0, self.d_up.ptr, c.n_ff, c.n_embd)?;
        self.ctx
            .copy_dtod_async(&self.d_act, &self.d_gate, c.n_ff * 4, self.stream)?;
        let mut pact = self.d_act.ptr;
        let mut pup = self.d_up.ptr;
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

        // 5. `proj_d = W_down @ act + scale * B_down @ (A_down @ act)`
        self.launch_gemv_q8(l.wdown.ptr, self.d_act.ptr, 0, self.d_proj.ptr, c.n_embd, c.n_ff)?;
        if apply_lora {
            self.launch_lora_fwd(
                self.d_act.ptr,
                self.a_down.w.ptr,
                self.b_down.w.ptr,
                self.d_mid_down.ptr,
                self.d_proj.ptr,
                c.n_ff,
                c.n_embd,
            )?;
        }
        // 6. `h_out = h_mid + proj_d`
        self.launch_vec_add_copy(&self.d_h_mid, self.d_proj.ptr, &self.d_h_out, c.n_embd)?;

        // 7. `h_norm = RMSNorm(h_out, output_norm)` -> `logits = W_lm @ h_norm`
        self.launch_rmsnorm(self.d_h_out.ptr, self.d_out_norm.ptr, self.d_h_norm.ptr, c.n_embd)?;
        self.launch_gemv_q8(
            self.d_lm_head.ptr,
            self.d_h_norm.ptr,
            0,
            self.d_logits.ptr,
            c.vocab_size,
            c.n_embd,
        )
    }

    fn forward_full_token_logits(&self, token_id: u32, pos: usize, apply_lora: bool) -> Result<Vec<f32>, String> {
        self.forward_frozen_prefix(token_id, pos)?;
        self.forward_trainable_head(&self.d_x, self.d_attn.ptr, apply_lora)?;
        self.ctx.stream_sync(self.stream)?;
        let mut out = vec![0.0f32; self.cfg.vocab_size];
        self.ctx.copy_dtoh_sync(&mut out, self.d_logits.ptr)?;
        Ok(out)
    }

    /// Precompute frozen hidden states `(h_in, attn_cat)` for all target tokens of `(prompt + resp)`.
    fn cache_sequence(&self, prompt_ids: &[u32], resp_ids: &[u32]) -> Result<CachedSequence<'ctx>, String> {
        self.reset_kv_cache()?;
        let mut full = Vec::with_capacity(prompt_ids.len() + resp_ids.len());
        full.extend_from_slice(prompt_ids);
        full.extend_from_slice(resp_ids);

        let mut tokens = Vec::with_capacity(resp_ids.len());
        let first_pred_pos = prompt_ids.len() - 1;
        let last_pred_pos = full.len() - 2;

        for pos in 0..=last_pred_pos {
            self.forward_frozen_prefix(full[pos], pos)?;
            if pos >= first_pred_pos {
                let d_h_in = self.ctx.alloc_uninit(self.cfg.n_embd * 4)?;
                let d_attn_cat = self.ctx.alloc_uninit(self.cfg.n_embd * 4)?;
                self.ctx.copy_dtod_async(&d_h_in, &self.d_x, self.cfg.n_embd * 4, self.stream)?;
                self.ctx
                    .copy_dtod_async(&d_attn_cat, &self.d_attn, self.cfg.n_embd * 4, self.stream)?;
                tokens.push(CachedTokenState {
                    d_h_in,
                    d_attn_cat,
                    target_id: full[pos + 1],
                });
            }
        }
        self.ctx.stream_sync(self.stream)?;
        let ref_logp = self.eval_seq_logprob(&tokens, false)?;
        Ok(CachedSequence { tokens, ref_logp })
    }

    fn eval_token_logprob(&self, tok: &CachedTokenState<'_>, apply_lora: bool) -> Result<f64, String> {
        self.forward_trainable_head(&tok.d_h_in, tok.d_attn_cat.ptr, apply_lora)?;
        let mut plog = self.d_logits.ptr;
        let mut pst = self.d_stats.ptr;
        let mut plp = self.d_logprob.ptr;
        let mut v_i = self.cfg.vocab_size as i32;
        let mut tgt_i = tok.target_id as i32;
        let mut a: [*mut c_void; 5] = [
            &mut plog as *mut _ as *mut c_void,
            &mut pst as *mut _ as *mut c_void,
            &mut plp as *mut _ as *mut c_void,
            &mut v_i as *mut _ as *mut c_void,
            &mut tgt_i as *mut _ as *mut c_void,
        ];
        self.ctx
            .launch_on(self.stream, self.k.softmax_stats, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        self.ctx.stream_sync(self.stream)?;
        let mut lp = [0.0f64; 1];
        self.ctx.copy_dtoh_sync(&mut lp, self.d_logprob.ptr)?;
        Ok(lp[0])
    }

    fn eval_seq_logprob(&self, tokens: &[CachedTokenState<'_>], apply_lora: bool) -> Result<f64, String> {
        let mut sum = 0.0f64;
        for t in tokens {
            sum += self.eval_token_logprob(t, apply_lora)?;
        }
        Ok(sum)
    }

    /// Exact analytical backward pass on `sm_120` for one token, accumulating into `a_attn/b_attn/a_down/b_down.g`.
    fn backward_token_accumulate(&self, tok: &CachedTokenState<'_>, coeff: f32) -> Result<(), String> {
        let c = &self.cfg;
        let l = self.layers.last().unwrap();
        let st = self.stream;

        // Forward to populate intermediate activations + softmax stats
        self.forward_trainable_head(&tok.d_h_in, tok.d_attn_cat.ptr, true)?;
        {
            let mut plog = self.d_logits.ptr;
            let mut pst = self.d_stats.ptr;
            let mut plp = self.d_logprob.ptr;
            let mut v_i = c.vocab_size as i32;
            let mut tgt_i = tok.target_id as i32;
            let mut a: [*mut c_void; 5] = [
                &mut plog as *mut _ as *mut c_void,
                &mut pst as *mut _ as *mut c_void,
                &mut plp as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut tgt_i as *mut _ as *mut c_void,
            ];
            self.ctx
                .launch_on(st, self.k.softmax_stats, [1, 1, 1], [256, 1, 1], 0, &mut a)?;
        }

        // 1. `d_logits[v] = coeff * (1_{v==target} - softmax[v])`
        {
            let mut plog = self.d_logits.ptr;
            let mut pst = self.d_stats.ptr;
            let mut pdl = self.d_dlogits.ptr;
            let mut v_i = c.vocab_size as i32;
            let mut tgt_i = tok.target_id as i32;
            let mut cf = coeff;
            let mut a: [*mut c_void; 6] = [
                &mut plog as *mut _ as *mut c_void,
                &mut pst as *mut _ as *mut c_void,
                &mut pdl as *mut _ as *mut c_void,
                &mut v_i as *mut _ as *mut c_void,
                &mut tgt_i as *mut _ as *mut c_void,
                &mut cf as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                self.k.softmax_dpo_grad,
                [c.vocab_size.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut a,
            )?;
        }

        // 2. `d_h_norm = W_lm^T @ d_logits`
        self.launch_gemv_q8_t(self.d_lm_head.ptr, self.d_dlogits.ptr, self.d_dh_norm.ptr, c.vocab_size, c.n_embd, 0)?;

        // 3. `d_h_out = RMSNorm_bwd(d_h_norm, h_out, out_norm)`
        self.launch_rmsnorm_bwd(
            self.d_dh_norm.ptr,
            self.d_h_out.ptr,
            self.d_out_norm.ptr,
            self.d_dh_out.ptr,
            c.n_embd,
            0,
        )?;

        // 4. `blk.23.ffn_down` + LoRA backward (`d_proj_d = d_h_out`)
        self.launch_lora_bwd_b(self.d_dh_out.ptr, self.d_mid_down.ptr, self.b_down.g.ptr, c.n_embd)?;
        self.launch_lora_bwd_dmid(self.d_dh_out.ptr, self.b_down.w.ptr, self.d_dmid.ptr, c.n_embd)?;
        self.launch_lora_bwd_a(self.d_dmid.ptr, self.d_act.ptr, self.a_down.g.ptr, c.n_ff)?;
        self.launch_gemv_q8_t(l.wdown.ptr, self.d_dh_out.ptr, self.d_dact.ptr, c.n_embd, c.n_ff, 0)?;
        self.launch_lora_bwd_dx_add(self.d_dmid.ptr, self.a_down.w.ptr, self.d_dact.ptr, c.n_ff)?;

        // 5. SwiGLU backward -> `(d_gate, d_up)`
        {
            let mut pda = self.d_dact.ptr;
            let mut pg = self.d_gate.ptr;
            let mut pu = self.d_up.ptr;
            let mut pdg = self.d_dgate.ptr;
            let mut pdu = self.d_dup.ptr;
            let mut nff_i = c.n_ff as i32;
            let mut a: [*mut c_void; 6] = [
                &mut pda as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut pdg as *mut _ as *mut c_void,
                &mut pdu as *mut _ as *mut c_void,
                &mut nff_i as *mut _ as *mut c_void,
            ];
            self.ctx.launch_on(
                st,
                self.k.swiglu_bwd,
                [c.n_ff.div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &mut a,
            )?;
        }

        // 6. `d_ffn_in = W_gate^T @ d_gate + W_up^T @ d_up`
        self.launch_gemv_q8_t(l.wgate.ptr, self.d_dgate.ptr, self.d_dffn_in.ptr, c.n_ff, c.n_embd, 0)?;
        self.launch_gemv_q8_t(l.wup.ptr, self.d_dup.ptr, self.d_dffn_in.ptr, c.n_ff, c.n_embd, 1)?;

        // 7. `d_h_mid = d_h_out + RMSNorm_bwd(d_ffn_in, h_mid, ffn_norm)`
        self.ctx.copy_dtod_async(&self.d_dh_mid, &self.d_dh_out, c.n_embd * 4, st)?;
        self.launch_rmsnorm_bwd(
            self.d_dffn_in.ptr,
            self.d_h_mid.ptr,
            l.ffn_norm.ptr,
            self.d_dh_mid.ptr,
            c.n_embd,
            1,
        )?;

        // 8. `blk.23.attn_output` LoRA backward (`d_proj_o = d_h_mid`)
        self.launch_lora_bwd_b(self.d_dh_mid.ptr, self.d_mid_attn.ptr, self.b_attn.g.ptr, c.n_embd)?;
        self.launch_lora_bwd_dmid(self.d_dh_mid.ptr, self.b_attn.w.ptr, self.d_dmid.ptr, c.n_embd)?;
        self.launch_lora_bwd_a(self.d_dmid.ptr, tok.d_attn_cat.ptr, self.a_attn.g.ptr, c.n_embd)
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

    fn eval_dpo_loss(&self, pairs: &[CachedPair<'_>]) -> Result<(f64, f64, f64, f64), String> {
        let p_n = pairs.len() as f64;
        let mut loss_sum = 0.0f64;
        let mut margin_sum = 0.0f64;
        let mut dw_sum = 0.0f64;
        let mut dl_sum = 0.0f64;
        for pair in pairs {
            let lp_w = self.eval_seq_logprob(&pair.chosen.tokens, true)?;
            let lp_l = self.eval_seq_logprob(&pair.rejected.tokens, true)?;
            let dw = lp_w - pair.chosen.ref_logp;
            let dl = lp_l - pair.rejected.ref_logp;
            let margin = (DPO_BETA as f64) * (dw - dl);
            // Stable `-log(sigmoid(margin)) = softplus(-margin)`
            let neg_m = -margin;
            let lp = if neg_m > 30.0 {
                neg_m
            } else if neg_m < -30.0 {
                neg_m.exp()
            } else {
                (1.0 + neg_m.exp()).ln()
            };
            loss_sum += lp;
            margin_sum += margin;
            dw_sum += dw;
            dl_sum += dl;
        }
        Ok((loss_sum / p_n, margin_sum / p_n, dw_sum / p_n, dl_sum / p_n))
    }

    fn zero_all_grads(&self) -> Result<(), String> {
        self.a_attn.zero_grad(self.ctx)?;
        self.b_attn.zero_grad(self.ctx)?;
        self.a_down.zero_grad(self.ctx)?;
        self.b_down.zero_grad(self.ctx)
    }

    fn compute_dpo_loss_and_grads(&self, pairs: &[CachedPair<'_>]) -> Result<(f64, f64, f64, f64), String> {
        self.zero_all_grads()?;
        let p_n = pairs.len() as f64;
        let mut loss_sum = 0.0f64;
        let mut margin_sum = 0.0f64;
        let mut dw_sum = 0.0f64;
        let mut dl_sum = 0.0f64;

        for pair in pairs {
            let lp_w = self.eval_seq_logprob(&pair.chosen.tokens, true)?;
            let lp_l = self.eval_seq_logprob(&pair.rejected.tokens, true)?;
            let dw = lp_w - pair.chosen.ref_logp;
            let dl = lp_l - pair.rejected.ref_logp;
            let margin = (DPO_BETA as f64) * (dw - dl);
            let neg_m = -margin;
            let lp = if neg_m > 30.0 {
                neg_m
            } else if neg_m < -30.0 {
                neg_m.exp()
            } else {
                (1.0 + neg_m.exp()).ln()
            };
            let sig_neg_m = 1.0 / (1.0 + margin.exp());
            let coeff_w = (-(DPO_BETA as f64) * sig_neg_m / p_n) as f32;
            let coeff_l = ((DPO_BETA as f64) * sig_neg_m / p_n) as f32;

            for t in &pair.chosen.tokens {
                self.backward_token_accumulate(t, coeff_w)?;
            }
            for t in &pair.rejected.tokens {
                self.backward_token_accumulate(t, coeff_l)?;
            }

            loss_sum += lp;
            margin_sum += margin;
            dw_sum += dw;
            dl_sum += dl;
        }
        self.ctx.stream_sync(self.stream)?;
        Ok((loss_sum / p_n, margin_sum / p_n, dw_sum / p_n, dl_sum / p_n))
    }

    /// Central finite-difference verification of `∂L_DPO/∂A_attn`, `∂L_DPO/∂B_attn`, `∂L_DPO/∂A_down`, `∂L_DPO/∂B_down`.
    fn verify_finite_difference_gradients(
        &self,
        pairs: &[CachedPair<'_>],
    ) -> Result<(usize, f64, Vec<String>), String> {
        // Temporarily set small non-zero B so both dL/dA and dL/dB are strongly non-zero!
        let probe_b_attn = init_kaiming_vec(self.b_attn.len, LORA_RANK * 16, 0xF1D1_0001);
        let probe_b_down = init_kaiming_vec(self.b_down.len, LORA_RANK * 16, 0xF1D1_0002);
        self.ctx.copy_htod_sync(self.b_attn.w.ptr, &probe_b_attn)?;
        self.ctx.copy_htod_sync(self.b_down.w.ptr, &probe_b_down)?;

        let _ = self.compute_dpo_loss_and_grads(pairs)?;
        let g_aa = self.a_attn.download_grad(self.ctx)?;
        let g_ba = self.b_attn.download_grad(self.ctx)?;
        let g_ad = self.a_down.download_grad(self.ctx)?;
        let g_bd = self.b_down.download_grad(self.ctx)?;

        let eps = 5.0e-3f32;
        let mut max_rel_err = 0.0f64;
        let mut checks = 0usize;
        let mut details = Vec::new();

        // Pick top-magnitude gradient indices in each of the 4 adapter matrices (2 per matrix = 8 checks)
        let matrices: [(&str, &LoraParam<'_>, &[f32]); 4] = [
            ("A_attn", &self.a_attn, &g_aa),
            ("B_attn", &self.b_attn, &g_ba),
            ("A_down", &self.a_down, &g_ad),
            ("B_down", &self.b_down, &g_bd),
        ];

        for (name, param, grad) in matrices {
            let mut ranked: Vec<(usize, f32)> = grad
                .iter()
                .enumerate()
                .map(|(i, &g)| (i, g.abs()))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut host_w = param.download(self.ctx)?;

            for &(idx, _) in ranked.iter().take(2) {
                let orig = host_w[idx];
                let analytic = grad[idx] as f64;

                host_w[idx] = orig + eps;
                self.ctx.copy_htod_sync(param.w.ptr + (idx * 4) as u64, &[host_w[idx]])?;
                let (loss_plus, _, _, _) = self.eval_dpo_loss(pairs)?;

                host_w[idx] = orig - eps;
                self.ctx.copy_htod_sync(param.w.ptr + (idx * 4) as u64, &[host_w[idx]])?;
                let (loss_minus, _, _, _) = self.eval_dpo_loss(pairs)?;

                host_w[idx] = orig;
                self.ctx.copy_htod_sync(param.w.ptr + (idx * 4) as u64, &[orig])?;

                let numeric = (loss_plus - loss_minus) / (2.0 * (eps as f64));
                let rel_err = (analytic - numeric).abs() / analytic.abs().max(numeric.abs()).max(1e-6);
                max_rel_err = max_rel_err.max(rel_err);
                checks += 1;
                details.push(format!(
                    "{name}[{idx}]: analytic={analytic:+.6e} fd={numeric:+.6e} rel_err={rel_err:.2e}"
                ));
            }
        }

        // Restore exact B = 0 and clear optimizer state before step-0 parity check + training!
        let zeros_b = vec![0.0f32; self.b_attn.len];
        self.ctx.copy_htod_sync(self.b_attn.w.ptr, &zeros_b)?;
        self.ctx.copy_htod_sync(self.b_down.w.ptr, &zeros_b)?;
        self.a_attn.reset_opt(self.ctx)?;
        self.b_attn.reset_opt(self.ctx)?;
        self.a_down.reset_opt(self.ctx)?;
        self.b_down.reset_opt(self.ctx)?;

        Ok((checks, max_rel_err, details))
    }

    fn serialize_adapter(&self) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"CRUCLORA");
        bytes.extend_from_slice(&1u32.to_le_bytes()); // version
        bytes.extend_from_slice(&(LORA_RANK as u32).to_le_bytes());
        bytes.extend_from_slice(&LORA_ALPHA.to_le_bytes());
        for p in [&self.a_attn, &self.b_attn, &self.a_down, &self.b_down] {
            let v = p.download(self.ctx)?;
            bytes.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for f in v {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    /// Run PDA JSON-Schema constrained decode on the live LoRA-adapted `Qwen2.5-0.5B` and verify
    /// against live `fieldsmith-mcp` (`:18789`) + DPO margin + finite logits.
    fn run_oracle_promotion_gate(
        &self,
        tok: &QwenBpeTokenizer,
        g_index: &VocabGrammarIndex,
        schema: &CompiledSchema,
        bridges: &mut BridgeRegistry,
        pairs: &[CachedPair<'_>],
        prompt: &str,
    ) -> Result<GateResult, String> {
        let (_loss, margin, _dw, _dl) = self.eval_dpo_loss(pairs)?;

        self.reset_kv_cache()?;
        let p_ids = tok.encode(prompt, false);
        let mut last_logits = Vec::new();
        for (pos, &tid) in p_ids.iter().enumerate() {
            last_logits = self.forward_full_token_logits(tid, pos, true)?;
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

        for _ in 0..128 {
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
            last_logits = self.forward_full_token_logits(next_id, pos, true)?;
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

pub fn run_deliverable_2(cubin: &[u8]) -> Result<Deliverable2Report, String> {
    let raw_pairs = load_real_contract4_pairs()?;
    let gguf = Arc::new(GgufFile::open(Path::new(MODEL_05B))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let g_index = VocabGrammarIndex::from_tokenizer(&tok, tok.vocab_size());

    // 4-field `V11`/`V14` `evaluate_hertz_contact` PDA JSON-Schema (`151,936` vocab)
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
    let eng = Qwen05bLoraEngine::load(&ctx, &module, Arc::clone(&gguf), 256)?;

    // 1. Precompute frozen hidden states `(h_in, attn_cat)` & exact `log pi_ref` for all real pairs
    let mut cached_pairs = Vec::with_capacity(raw_pairs.len());
    for p in &raw_pairs {
        let p_ids = tok.encode(&p.prompt, false);
        let w_ids = tok.encode(&p.chosen, false);
        let l_ids = tok.encode(&p.rejected, false);
        let chosen = eng.cache_sequence(&p_ids, &w_ids)?;
        let rejected = eng.cache_sequence(&p_ids, &l_ids)?;
        cached_pairs.push(CachedPair {
            pair_id: p.pair_id.clone(),
            chosen,
            rejected,
        });
    }

    // 2. Mandatory Anti-Hallucination Gate: Central Finite-Difference Gradient Check (`max_rel_err < 1e-2`)
    let (fd_checks, fd_max_rel_err, fd_detail) = eng.verify_finite_difference_gradients(&cached_pairs)?;
    if fd_max_rel_err >= 1.0e-2 || !fd_max_rel_err.is_finite() {
        return Err(format!(
            "LoRA DPO finite-difference gradient check FAILED: max_rel_err={fd_max_rel_err:.3e} >= 1e-2 ({fd_detail:?})"
        ));
    }

    // 3. Step-0 `B = 0` Exact Base Identity Proof (`max_abs_diff == 0.0`)
    let test_tok = &cached_pairs[0].chosen.tokens[0];
    eng.forward_trainable_head(&test_tok.d_h_in, test_tok.d_attn_cat.ptr, false)?;
    ctx.stream_sync(eng.stream)?;
    let mut base_logits = vec![0.0f32; eng.cfg.vocab_size];
    ctx.copy_dtoh_sync(&mut base_logits, eng.d_logits.ptr)?;

    eng.forward_trainable_head(&test_tok.d_h_in, test_tok.d_attn_cat.ptr, true)?;
    ctx.stream_sync(eng.stream)?;
    let mut lora0_logits = vec![0.0f32; eng.cfg.vocab_size];
    ctx.copy_dtoh_sync(&mut lora0_logits, eng.d_logits.ptr)?;

    let mut step0_max_diff = 0.0f32;
    for (&a, &b) in base_logits.iter().zip(lora0_logits.iter()) {
        step0_max_diff = step0_max_diff.max((a - b).abs());
    }
    if step0_max_diff > 0.0 {
        return Err(format!(
            "Step-0 LoRA (B=0) diff vs frozen base FAILED: max_diff={step0_max_diff:e} != 0.0"
        ));
    }

    // 4. Real DPO Training (`beta = 0.1`, decoupled AdamW, `10` steps) on `0000:01:00.0`
    let mut steps = Vec::with_capacity(DPO_STEPS + 1);
    let (l0, m0, dw0, dl0) = eng.eval_dpo_loss(&cached_pairs)?;
    steps.push(DpoStepLog {
        step: 0,
        loss: l0,
        margin: m0,
        mean_delta_chosen: dw0,
        mean_delta_rejected: dl0,
        step_ms: 0.0,
    });

    for step in 1..=DPO_STEPS {
        let t0 = Instant::now();
        let _ = eng.compute_dpo_loss_and_grads(&cached_pairs)?;
        eng.launch_adamw(&eng.a_attn, step)?;
        eng.launch_adamw(&eng.b_attn, step)?;
        eng.launch_adamw(&eng.a_down, step)?;
        eng.launch_adamw(&eng.b_down, step)?;
        ctx.stream_sync(eng.stream)?;
        let (loss, margin, dw, dl) = eng.eval_dpo_loss(&cached_pairs)?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        steps.push(DpoStepLog {
            step,
            loss,
            margin,
            mean_delta_chosen: dw,
            mean_delta_rejected: dl,
            step_ms,
        });
    }

    let first_loss = steps.first().unwrap().loss;
    let final_loss = steps.last().unwrap().loss;
    let first_margin = steps.first().unwrap().margin;
    let final_margin = steps.last().unwrap().margin;
    if !(final_loss < first_loss) || !(final_margin > first_margin) {
        return Err(format!(
            "DPO optimization did not improve: loss {first_loss:.6} -> {final_loss:.6}, margin {first_margin:+.6} -> {final_margin:+.6}"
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
            "Positive LoRA DPO oracle promotion gate FAILED: {} (json={})",
            positive_gate.reason, positive_gate.generated_json
        ));
    }

    // Persist promoted consolidated Rank-16 adapter to `.cache/v15-dpo-lora.bin`
    let adapter_bytes_vec = eng.serialize_adapter()?;
    if let Some(parent) = Path::new(ADAPTER_OUT).parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all(.cache): {e}"))?;
    }
    fs::write(ADAPTER_OUT, &adapter_bytes_vec)
        .map_err(|e| format!("write {ADAPTER_OUT}: {e}"))?;
    let adapter_sha256 = digest_to_hex(&sha256_bytes(&adapter_bytes_vec));

    // 6. Negative Rejection Gate: Corrupt `B *= 500.0` -> MUST be cleanly REJECTED without overwriting!
    let mut b_attn_corrupt = eng.b_attn.download(&ctx)?;
    let mut b_down_corrupt = eng.b_down.download(&ctx)?;
    for v in &mut b_attn_corrupt {
        *v *= 500.0;
    }
    for v in &mut b_down_corrupt {
        *v *= 500.0;
    }
    ctx.copy_htod_sync(eng.b_attn.w.ptr, &b_attn_corrupt)?;
    ctx.copy_htod_sync(eng.b_down.w.ptr, &b_down_corrupt)?;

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
            "Negative corrupted-adapter gate FAILED: B*=500.0 was unexpectedly promoted ({})",
            negative_gate.reason
        ));
    }
    // Verify `.cache/v15-dpo-lora.bin` was NOT overwritten
    let disk_bytes = fs::read(ADAPTER_OUT).map_err(|e| format!("re-read {ADAPTER_OUT}: {e}"))?;
    let sha_after = digest_to_hex(&sha256_bytes(&disk_bytes));
    let sha256_preserved_after_reject = sha_after == adapter_sha256;
    if !sha256_preserved_after_reject {
        return Err("adapter SHA-256 changed after negative rejection!".into());
    }

    let trainable_params = eng.a_attn.len + eng.b_attn.len + eng.a_down.len + eng.b_down.len;
    Ok(Deliverable2Report {
        model_name: eng.cfg.name.clone(),
        n_pairs: cached_pairs.len(),
        pair_ids: cached_pairs.iter().map(|p| p.pair_id.clone()).collect(),
        lora_rank: LORA_RANK,
        lora_alpha: LORA_ALPHA,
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
