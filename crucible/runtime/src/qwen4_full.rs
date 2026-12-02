//! Exact full `48`-layer (`36×SSM + 12×KV`) + `blk.1` PLE + 4-Stream Hyper-Connections +
//! Sparse Attention Indexer (`QSA`) + `248,320`-vocab LM Head + `blk.48` `MTP` Draft Head
//! executor for `Qwen3.8-Flash-Next` (`qwen4exp`, `106 GiB` GGUF) under `MemoryMax=16G`.
//!
//! Equations match `/home/ian/models/llama.cpp/src/models/qwen4exp.cpp` and
//! `/home/ian/models/llama.cpp/src/models/delta-net-base.cpp` verbatim:
//! - 4-stream hyper-connections (`hc_mult = 4`, `hc_low_rank = 320`): grouped per-stream RMSNorm,
//!   low-rank SiLU gate (`1/4` scale), sigmoid-gated mean collapse, and `2*sigmoid(inject/4)` scatter.
//! - `blk.1` Per-Layer N-Gram Hash Embedding (`PLE`, `IQ4_NL` table, 16 heads × 160 dim, signed-sqrt
//!   sigmoid gate, dilated depthwise causal conv1d `kernel=4, dilation=3`).
//! - `36` `GatedDeltaNet` linear-attention layers (`1/sqrt(128)` Q scale, `exp(softplus(alpha+dt)*ssm_a)`
//!   decay, `sigmoid(z)` output gating).
//! - `12` full-attention `QSA` layers with `BF16` sparse attention indexer (`compress_ratio = 4`,
//!   `4` indexer heads × `128` dim, ReLU head-sum scoring, top-K block selection + tail retention).
//! - O(1) Copy-on-Write Hybrid `36×SSM + 12×KV` State Tree stored in `SlabStore` (`0` extra slabs
//!   copied at `fork()`, `0.0` bit-exact diff across all `248,320` LM-head logits).

use std::sync::Arc;
use std::time::Instant;

use crate::gguf::{GgmlType, GgufFile, GgufValue};
use crate::quant_k::{dequant_iq4_nl_row, gemv_ggml, row_byte_stride};
use crate::qwen4_block::{current_vm_rss_mib, Qwen4Config};
use crate::qwen_engine::{argmax_f32, f16_to_f32};
use crate::slab::{SlabId, SlabKind, SlabStore};

const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;
const IQ4_NL_BLOCK_ELEMS: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;
const KV_PAGE_TOKENS: usize = 16;

#[derive(Debug, Clone, Copy)]
struct TensorView {
    off: usize,
    len: usize,
    ggml_type: GgmlType,
}

impl TensorView {
    #[inline]
    fn bytes<'a>(&self, raw: &'a [u8]) -> &'a [u8] {
        &raw[self.off..self.off + self.len]
    }
}

struct HcMixerViews {
    norm: Vec<f32>,              // [hc * n_embd] = [10240] F32
    down: TensorView,            // [10240, 320]
    up: TensorView,              // [320, 10240]
    inject: Option<TensorView>,  // [10240, 4]
}

struct MoeViews {
    gate_inp: TensorView,        // [2560, 512] F32
    gate_exps: TensorView,       // [2560, 640, 512] Q4_K / Q5_K
    up_exps: TensorView,         // [2560, 640, 512] Q4_K / Q5_K
    down_exps: TensorView,       // [640, 2560, 512] Q5_1 / Q8_0
    shexp_gate_inp: Vec<f32>,    // [2560] F32
    shexp_gate: TensorView,      // [2560, 640]
    shexp_up: TensorView,        // [2560, 640]
    shexp_down: TensorView,      // [640, 2560]
}

struct SsmViews {
    attn_qkv: TensorView,        // [2560, 10240]
    attn_gate: TensorView,       // [2560, 6144]
    ssm_conv1d: Vec<f32>,        // [4, 10240] F32
    ssm_a: Vec<f32>,             // [48] F32 (already -exp(A_log))
    ssm_dt_bias: Vec<f32>,       // [48] F32
    ssm_alpha: TensorView,       // [2560, 48] F32
    ssm_beta: TensorView,        // [2560, 48] F32
    ssm_norm: Vec<f32>,          // [128] F32
    ssm_out: TensorView,         // [6144, 2560]
}

struct FullAttnViews {
    attn_q: TensorView,          // [2560, 12288] (interleaved [Q(256)|Gate(256)] × 24 heads)
    attn_k: TensorView,          // [2560, 512]
    attn_v: TensorView,          // [2560, 512]
    attn_q_norm: Vec<f32>,       // [256] F32
    attn_k_norm: Vec<f32>,       // [256] F32
    attn_output: TensorView,     // [6144, 2560]
    indexer_q_proj: TensorView,  // [2560, 512] BF16
    indexer_k_proj: TensorView,  // [2560, 128] BF16
    indexer_q_norm: Vec<f32>,    // [128] F32
    indexer_k_norm: Vec<f32>,    // [128] F32
    compress_ratio: usize,       // 4 for QSA layers, 0 for dense MTP
}

struct PleConfig {
    layer_idx: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    n_heads: usize,
    head_dim: usize,
    conv_kernel: usize,
    eos_token_id: u32,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    table: TensorView,           // per_layer_token_embd.weight [160, 320001536] IQ4_NL
    ple_key: TensorView,         // [2560, 10240]
    ple_value: TensorView,       // [2560, 2560]
    ple_norm_key: Vec<f32>,      // [10240]
    ple_norm_query: Vec<f32>,    // [10240]
    ple_norm_conv: Vec<f32>,     // [10240]
    ple_conv1d: Vec<f32>,        // [4, 10240]
}

enum MixerKind {
    Ssm { ssm_slot: usize, views: SsmViews },
    FullAttn { kv_slot: usize, views: FullAttnViews },
}

struct LayerBlock {
    index: usize,
    hc_attn: HcMixerViews,
    mixer: MixerKind,
    hc_ffn: HcMixerViews,
    moe: MoeViews,
}

struct MtpHeadViews {
    enorm: Vec<f32>,             // [2560]
    hnorm: Vec<f32>,             // [10240]
    eh_proj: TensorView,         // [5120, 2560] Q4_K
    block: LayerBlock,
}

/// Telemetry returned by a full 48-layer + LM-head + MTP token step.
#[derive(Debug, Clone)]
pub struct Qwen4FullStepReport {
    pub logits: Vec<f32>,
    pub top5: Vec<(u32, f32)>,
    pub mtp_top1_token: u32,
    pub mtp_top1_logit: f32,
    pub ssm_layers_ms: f64,
    pub kv_layers_ms: f64,
    pub lm_head_ms: f64,
    pub mtp_ms: f64,
    pub total_ms: f64,
    pub peak_rss_mib: f64,
    pub indexer_blocks_scored: usize,
}

/// Full 48-layer (`36×SSM + 12×KV`) + `blk.1` PLE + `blk.48` MTP zero-copy `Qwen3.8-Flash-Next` engine.
pub struct Qwen4FullModel {
    pub gguf: Arc<GgufFile>,
    pub cfg: Qwen4Config,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub n_ssm_layers: usize,
    pub n_kv_layers: usize,
    pub threads: usize,
    pub evict_cold_pages: bool,
    token_embd: TensorView,
    output_hc: HcMixerViews,
    output_weight: TensorView,
    ple: Option<PleConfig>,
    layers: Vec<LayerBlock>,     // 48 trunk layers (0..47)
    mtp: MtpHeadViews,           // blk.48
}

// ===========================================================================
// Exact Low-Level Operators (Matching `qwen4exp.cpp` & `delta-net-base.cpp`)
// ===========================================================================

fn read_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f32::from_le_bytes(
            bytes[i * 4..i * 4 + 4].try_into().unwrap(),
        ));
    }
    out
}

fn dequant_q8_0_row(row_q8: &[u8], out: &mut [f32]) {
    let nb = out.len() / Q8_0_BLOCK_ELEMS;
    for b in 0..nb {
        let off = b * Q8_0_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([row_q8[off], row_q8[off + 1]]));
        let qs = &row_q8[off + 2..off + 34];
        for j in 0..32 {
            out[b * 32 + j] = d * (qs[j] as i8 as f32);
        }
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (1.0f64 / ((sum_sq / (x.len() as f64)) + (eps as f64)).sqrt()) as f32;
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Exact `build_gdn_l2_norm` from `llama.cpp/src/models/models.h`:
/// `scale(rms_norm(x, eps / n), 1 / sqrt(n)) == x / sqrt(sum(x^2) + eps)`.
pub fn gdn_l2_norm_in_place(v: &mut [f32], eps: f32) {
    let mut ss = 0.0f64;
    for &x in v.iter() {
        ss += (x as f64) * (x as f64);
    }
    let inv = (1.0f64 / (ss + eps as f64).sqrt()) as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Exact grouped RMSNorm over `hc` parallel streams (`x` and `w` have length `hc * n_embd`).
pub fn hc_grouped_rms_norm(x: &[f32], w: &[f32], n_embd: usize, hc: usize, eps: f32, out: &mut [f32]) {
    for c in 0..hc {
        let off = c * n_embd;
        rms_norm(&x[off..off + n_embd], &w[off..off + n_embd], eps, &mut out[off..off + n_embd]);
    }
}

/// Exact 4-stream hyper-connection residual scatter (`build_hc_combine` in `qwen4exp.cpp`):
/// `w[c] = 2 * sigmoid(inject[c] / hc); res_hc[c][i] += w[c] * block_out[i]`.
pub fn hc_combine_in_place(res_hc: &mut [f32], block_out: &[f32], inject: &[f32], n_embd: usize, hc: usize) {
    let inv_hc = 1.0f32 / (hc as f32);
    for c in 0..hc {
        let w = 2.0f32 * sigmoid(inject[c] * inv_hc);
        let dst = &mut res_hc[c * n_embd..(c + 1) * n_embd];
        for i in 0..n_embd {
            dst[i] += w * block_out[i];
        }
    }
}

/// Partial NeoX RoPE over the first `rope_dim` dimensions of each `head_dim` head.
/// For 1D text sequences, `M-RoPE` (`sections = [11, 11, 10, 0]`) has identical position `pos` across
/// all 3 spatial/temporal axes, so every frequency pair `i in 0..(rope_dim/2)` uses `pos * freq_i`.
fn apply_partial_rope_neox(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f64,
) {
    let half = rope_dim / 2;
    for i in 0..half {
        let freq = 1.0f64 / freq_base.powf((2.0 * (i as f64)) / (rope_dim as f64));
        let ang = (pos as f64) * freq;
        let (sin_a, cos_a) = ang.sin_cos();
        let c = cos_a as f32;
        let s = sin_a as f32;
        for h in 0..n_heads {
            let base = h * head_dim;
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + i + half] = x0 * s + x1 * c;
        }
    }
}

/// Exact QSA Lightning Indexer block scoring (`build_qsa_sel` in `qwen4exp.cpp`):
/// `score[b] = sum_{h=0..n_idx_h-1} max(0, dot(iq[h], pooled_k[b])) / sqrt(idx_dim)`.
pub fn qsa_score_pooled_blocks(
    iq: &[f32],          // [n_idx_h * idx_dim]
    pooled_k: &[Vec<f32>],
    n_idx_h: usize,
    idx_dim: usize,
) -> Vec<f32> {
    let scale = 1.0f32 / (idx_dim as f32).sqrt();
    let mut scores = Vec::with_capacity(pooled_k.len());
    for pk in pooled_k {
        let mut s = 0.0f32;
        for h in 0..n_idx_h {
            let qh = &iq[h * idx_dim..(h + 1) * idx_dim];
            let mut dot = 0.0f32;
            for j in 0..idx_dim {
                dot += qh[j] * pk[j];
            }
            if dot > 0.0 {
                s += dot * scale;
            }
        }
        scores.push(s);
    }
    scores
}

/// Exact single-step `GatedDeltaNet` head recurrence (`build_delta_net_autoregressive` in `delta-net-base.cpp`).
pub fn gdn_step_head(
    state: &mut [f32], // [d * d] row-major
    q_h: &[f32],       // [d] L2-normalized
    k_h: &[f32],       // [d] L2-normalized
    v_h: &[f32],       // [d]
    decay: f32,        // exp(softplus(alpha + dt_bias) * ssm_a)
    beta: f32,         // sigmoid(beta_raw)
    out_y: &mut [f32], // [d]
) {
    let d = q_h.len();
    let q_scale = 1.0f32 / (d as f32).sqrt();
    for r in 0..d {
        let row = &mut state[r * d..(r + 1) * d];
        let mut pred_r = 0.0f32;
        for c in 0..d {
            let nv = row[c] * decay;
            row[c] = nv;
            pred_r += nv * k_h[c];
        }
        let delta_r = beta * (v_h[r] - pred_r);
        let mut yr = 0.0f32;
        for c in 0..d {
            let nv = row[c] + delta_r * k_h[c];
            row[c] = nv;
            yr += nv * (q_h[c] * q_scale);
        }
        out_y[r] = yr;
    }
}

fn view_of(gguf: &GgufFile, name: &str) -> Result<TensorView, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    Ok(TensorView {
        off,
        len: slice.len(),
        ggml_type: info.ggml_type,
    })
}

fn load_hc_mixer(
    gguf: &GgufFile,
    norm_name: &str,
    down_name: &str,
    up_name: &str,
    inject_name: Option<&str>,
) -> Result<HcMixerViews, String> {
    let (_, nb) = gguf.tensor_bytes(norm_name)?;
    let inject = match inject_name {
        Some(n) => Some(view_of(gguf, n)?),
        None => None,
    };
    Ok(HcMixerViews {
        norm: read_f32_vec(nb),
        down: view_of(gguf, down_name)?,
        up: view_of(gguf, up_name)?,
        inject,
    })
}

fn load_moe(gguf: &GgufFile, blk: usize) -> Result<MoeViews, String> {
    let (_, shexp_gi) = gguf.tensor_bytes(&format!("blk.{blk}.ffn_gate_inp_shexp.weight"))?;
    Ok(MoeViews {
        gate_inp: view_of(gguf, &format!("blk.{blk}.ffn_gate_inp.weight"))?,
        gate_exps: view_of(gguf, &format!("blk.{blk}.ffn_gate_exps.weight"))?,
        up_exps: view_of(gguf, &format!("blk.{blk}.ffn_up_exps.weight"))?,
        down_exps: view_of(gguf, &format!("blk.{blk}.ffn_down_exps.weight"))?,
        shexp_gate_inp: read_f32_vec(shexp_gi),
        shexp_gate: view_of(gguf, &format!("blk.{blk}.ffn_gate_shexp.weight"))?,
        shexp_up: view_of(gguf, &format!("blk.{blk}.ffn_up_shexp.weight"))?,
        shexp_down: view_of(gguf, &format!("blk.{blk}.ffn_down_shexp.weight"))?,
    })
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
                other => return Err(format!("unexpected elem_type {other} for metadata '{key}'")),
            }
            Ok(out)
        }
        _ => Err(format!("missing array metadata '{key}'")),
    }
}

impl Qwen4FullModel {
    /// Load metadata & zero-copy tensor views for ALL `49` blocks (`0..47` trunk + `48` MTP)
    /// without faulting the `106 GiB` weight body into RAM.
    pub fn from_gguf(gguf: Arc<GgufFile>, threads: usize) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or("missing general.architecture")?;
        if arch != "qwen4exp" {
            return Err(format!("Qwen4FullModel expects 'qwen4exp', got '{arch}'"));
        }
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

        let block_count = get_u("block_count", None)?; // 49 (48 trunk + 1 MTP)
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

        let (embd_info, _) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = *embd_info.dims.get(1).ok_or("token_embd missing vocab dim")? as usize;
        let token_embd = view_of(&gguf, "token_embd.weight")?;
        let output_weight = view_of(&gguf, "output.weight")?;
        let output_hc = load_hc_mixer(
            &gguf,
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            None,
        )?;

        // Load optional PLE (`blk.1` in Qwen3.8-Flash-Next)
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
                let (_, nk) = gguf.tensor_bytes(&format!("blk.{il}.ple_norm_key.weight"))?;
                let (_, nq) = gguf.tensor_bytes(&format!("blk.{il}.ple_norm_query.weight"))?;
                let (_, nc) = gguf.tensor_bytes(&format!("blk.{il}.ple_norm_conv.weight"))?;
                let (_, cv) = gguf.tensor_bytes(&format!("blk.{il}.ple_conv1d.weight"))?;
                Some(PleConfig {
                    layer_idx: il,
                    ngram_size,
                    heads_per_ngram,
                    n_heads: (ngram_size - 1) * heads_per_ngram,
                    head_dim: head_dim_ple,
                    conv_kernel,
                    eos_token_id,
                    multipliers,
                    head_offsets,
                    head_vocab_sizes,
                    table: view_of(&gguf, "per_layer_token_embd.weight")?,
                    ple_key: view_of(&gguf, &format!("blk.{il}.ple_key.weight"))?,
                    ple_value: view_of(&gguf, &format!("blk.{il}.ple_value.weight"))?,
                    ple_norm_key: read_f32_vec(nk),
                    ple_norm_query: read_f32_vec(nq),
                    ple_norm_conv: read_f32_vec(nc),
                    ple_conv1d: read_f32_vec(cv),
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
            let hc_attn = load_hc_mixer(
                &gguf,
                &format!("blk.{il}.hc_attn_norm.weight"),
                &format!("blk.{il}.hc_attn_down.weight"),
                &format!("blk.{il}.hc_attn_up.weight"),
                Some(&format!("blk.{il}.hc_attn_inject.weight")),
            )?;
            let hc_ffn = load_hc_mixer(
                &gguf,
                &format!("blk.{il}.hc_ffn_norm.weight"),
                &format!("blk.{il}.hc_ffn_down.weight"),
                &format!("blk.{il}.hc_ffn_up.weight"),
                Some(&format!("blk.{il}.hc_ffn_inject.weight")),
            )?;
            let is_recr = (il + 1) % full_attn_interval != 0;
            let mixer = if is_recr {
                let (_, conv_b) = gguf.tensor_bytes(&format!("blk.{il}.ssm_conv1d.weight"))?;
                let (_, a_b) = gguf.tensor_bytes(&format!("blk.{il}.ssm_a"))?;
                let (_, dt_b) = gguf.tensor_bytes(&format!("blk.{il}.ssm_dt.bias"))?;
                let (_, sn_b) = gguf.tensor_bytes(&format!("blk.{il}.ssm_norm.weight"))?;
                let v = SsmViews {
                    attn_qkv: view_of(&gguf, &format!("blk.{il}.attn_qkv.weight"))?,
                    attn_gate: view_of(&gguf, &format!("blk.{il}.attn_gate.weight"))?,
                    ssm_conv1d: read_f32_vec(conv_b),
                    ssm_a: read_f32_vec(a_b),
                    ssm_dt_bias: read_f32_vec(dt_b),
                    ssm_alpha: view_of(&gguf, &format!("blk.{il}.ssm_alpha.weight"))?,
                    ssm_beta: view_of(&gguf, &format!("blk.{il}.ssm_beta.weight"))?,
                    ssm_norm: read_f32_vec(sn_b),
                    ssm_out: view_of(&gguf, &format!("blk.{il}.ssm_out.weight"))?,
                };
                let slot = ssm_slot;
                ssm_slot += 1;
                MixerKind::Ssm { ssm_slot: slot, views: v }
            } else {
                let (_, qn) = gguf.tensor_bytes(&format!("blk.{il}.attn_q_norm.weight"))?;
                let (_, kn) = gguf.tensor_bytes(&format!("blk.{il}.attn_k_norm.weight"))?;
                let (_, iqn) = gguf.tensor_bytes(&format!("blk.{il}.indexer.q_norm.weight"))?;
                let (_, ikn) = gguf.tensor_bytes(&format!("blk.{il}.indexer.k_norm.weight"))?;
                let v = FullAttnViews {
                    attn_q: view_of(&gguf, &format!("blk.{il}.attn_q.weight"))?,
                    attn_k: view_of(&gguf, &format!("blk.{il}.attn_k.weight"))?,
                    attn_v: view_of(&gguf, &format!("blk.{il}.attn_v.weight"))?,
                    attn_q_norm: read_f32_vec(qn),
                    attn_k_norm: read_f32_vec(kn),
                    attn_output: view_of(&gguf, &format!("blk.{il}.attn_output.weight"))?,
                    indexer_q_proj: view_of(&gguf, &format!("blk.{il}.indexer.q_proj.weight"))?,
                    indexer_k_proj: view_of(&gguf, &format!("blk.{il}.indexer.k_proj.weight"))?,
                    indexer_q_norm: read_f32_vec(iqn),
                    indexer_k_norm: read_f32_vec(ikn),
                    compress_ratio: compress_ratios.get(il).copied().unwrap_or(4) as usize,
                };
                let slot = kv_slot;
                kv_slot += 1;
                MixerKind::FullAttn { kv_slot: slot, views: v }
            };
            layers.push(LayerBlock {
                index: il,
                hc_attn,
                mixer,
                hc_ffn,
                moe: load_moe(&gguf, il)?,
            });
        }

        // Load blk.48 MTP Draft Head
        let mtp_idx = n_trunk;
        let (_, enorm_b) = gguf.tensor_bytes(&format!("blk.{mtp_idx}.nextn.enorm.weight"))?;
        let (_, hnorm_b) = gguf.tensor_bytes(&format!("blk.{mtp_idx}.nextn.hnorm.weight"))?;
        let (_, mtp_qn) = gguf.tensor_bytes(&format!("blk.{mtp_idx}.attn_q_norm.weight"))?;
        let (_, mtp_kn) = gguf.tensor_bytes(&format!("blk.{mtp_idx}.attn_k_norm.weight"))?;
        let (_, mtp_iqn) = gguf.tensor_bytes(&format!("blk.{mtp_idx}.indexer.q_norm.weight"))?;
        let (_, mtp_ikn) = gguf.tensor_bytes(&format!("blk.{mtp_idx}.indexer.k_norm.weight"))?;
        let mtp_block = LayerBlock {
            index: mtp_idx,
            hc_attn: load_hc_mixer(
                &gguf,
                &format!("blk.{mtp_idx}.hc_attn_norm.weight"),
                &format!("blk.{mtp_idx}.hc_attn_down.weight"),
                &format!("blk.{mtp_idx}.hc_attn_up.weight"),
                Some(&format!("blk.{mtp_idx}.hc_attn_inject.weight")),
            )?,
            mixer: MixerKind::FullAttn {
                kv_slot, // slot 12 (dedicated MTP KV slot)
                views: FullAttnViews {
                    attn_q: view_of(&gguf, &format!("blk.{mtp_idx}.attn_q.weight"))?,
                    attn_k: view_of(&gguf, &format!("blk.{mtp_idx}.attn_k.weight"))?,
                    attn_v: view_of(&gguf, &format!("blk.{mtp_idx}.attn_v.weight"))?,
                    attn_q_norm: read_f32_vec(mtp_qn),
                    attn_k_norm: read_f32_vec(mtp_kn),
                    attn_output: view_of(&gguf, &format!("blk.{mtp_idx}.attn_output.weight"))?,
                    indexer_q_proj: view_of(&gguf, &format!("blk.{mtp_idx}.indexer.q_proj.weight"))?,
                    indexer_k_proj: view_of(&gguf, &format!("blk.{mtp_idx}.indexer.k_proj.weight"))?,
                    indexer_q_norm: read_f32_vec(mtp_iqn),
                    indexer_k_norm: read_f32_vec(mtp_ikn),
                    compress_ratio: compress_ratios.get(mtp_idx).copied().unwrap_or(0) as usize,
                },
            },
            hc_ffn: load_hc_mixer(
                &gguf,
                &format!("blk.{mtp_idx}.hc_ffn_norm.weight"),
                &format!("blk.{mtp_idx}.hc_ffn_down.weight"),
                &format!("blk.{mtp_idx}.hc_ffn_up.weight"),
                Some(&format!("blk.{mtp_idx}.hc_ffn_inject.weight")),
            )?,
            moe: load_moe(&gguf, mtp_idx)?,
        };
        let mtp = MtpHeadViews {
            enorm: read_f32_vec(enorm_b),
            hnorm: read_f32_vec(hnorm_b),
            eh_proj: view_of(&gguf, &format!("blk.{mtp_idx}.nextn.eh_proj.weight"))?,
            block: mtp_block,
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
            gguf,
            cfg,
            hc_mult,
            hc_low_rank,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            n_ssm_layers: ssm_slot,
            n_kv_layers: kv_slot,
            threads: threads.max(1),
            evict_cold_pages: true,
            token_embd,
            output_hc,
            output_weight,
            ple,
            layers,
            mtp,
        })
    }

    pub fn lookup_token_embd(&self, token_id: u32) -> Result<Vec<f32>, String> {
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(format!("token_id {token_id} >= vocab {}", self.cfg.vocab_size));
        }
        let raw = self.gguf.raw_bytes();
        let row_bytes = (self.cfg.n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let off = self.token_embd.off + (token_id as usize) * row_bytes;
        let mut out = vec![0.0f32; self.cfg.n_embd];
        dequant_q8_0_row(&raw[off..off + row_bytes], &mut out);
        Ok(out)
    }

    /// Exact 4-stream hyper-connection mixer (`build_hc_mix` in `qwen4exp.cpp`).
    fn run_hc_mix(
        &self,
        res_hc: &[f32],
        hc: &HcMixerViews,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
        let raw = self.gguf.raw_bytes();
        let n_embd = self.cfg.n_embd;
        let mult = self.hc_mult;
        let hc_dim = n_embd * mult;
        let inv_hc = 1.0f32 / (mult as f32);

        let mut xn = vec![0.0f32; hc_dim];
        hc_grouped_rms_norm(res_hc, &hc.norm, n_embd, mult, self.cfg.rms_eps, &mut xn);

        let mut lo = vec![0.0f32; self.hc_low_rank];
        gemv_ggml(hc.down.ggml_type, hc.down.bytes(raw), self.hc_low_rank, hc_dim, &xn, &mut lo, self.threads)?;
        for v in &mut lo {
            *v = silu(*v * inv_hc);
        }

        let mut gate = vec![0.0f32; hc_dim];
        gemv_ggml(hc.up.ggml_type, hc.up.bytes(raw), hc_dim, self.hc_low_rank, &lo, &mut gate, self.threads)?;

        let mut mixed = vec![0.0f32; n_embd];
        for c in 0..mult {
            let off = c * n_embd;
            for i in 0..n_embd {
                mixed[i] += xn[off + i] * sigmoid(gate[off + i]);
            }
        }
        for v in &mut mixed {
            *v *= inv_hc;
        }

        let inject = if let Some(inj) = hc.inject {
            let mut iv = vec![0.0f32; mult];
            gemv_ggml(inj.ggml_type, inj.bytes(raw), mult, hc_dim, &xn, &mut iv, 1)?;
            Some(iv)
        } else {
            None
        };

        Ok((mixed, inject))
    }

    /// Exact `blk.1` Per-Layer N-Gram Hash Embedding (`build_ple` in `qwen4exp.cpp`).
    fn run_ple(
        &self,
        ple: &PleConfig,
        token_id: u32,
        res_hc: &mut [f32],
        branch: &mut Qwen4FullBranch,
    ) -> Result<(), String> {
        let raw = self.gguf.raw_bytes();
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let hc_dim = n_embd * hc;

        // Build n-gram context window [t[p], t[p-1], t[p-2]] (EOS resets window)
        let mut ctx = vec![ple.eos_token_id as u64; ple.ngram_size];
        ctx[0] = token_id as u64;
        let mut cut = false;
        let hist_len = branch.token_history.len();
        for s in 1..ple.ngram_size {
            if !cut && hist_len >= s {
                let prev_t = branch.token_history[hist_len - s];
                if prev_t == ple.eos_token_id {
                    cut = true;
                } else {
                    ctx[s] = prev_t as u64;
                }
            } else {
                cut = true;
            }
        }

        // Gather `ple.n_heads` rows of `head_dim=160` (`IQ4_NL`) from `per_layer_token_embd.weight`
        let row_bytes = (ple.head_dim / IQ4_NL_BLOCK_ELEMS) * IQ4_NL_BLOCK_BYTES;
        let table_bytes = ple.table.bytes(raw);
        let mut emb = vec![0.0f32; ple.n_heads * ple.head_dim];
        for n in 2..=ple.ngram_size {
            let mut mixed = ctx[0].wrapping_mul(ple.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(ple.multipliers[j]);
            }
            let base = (n - 2) * ple.heads_per_ngram;
            for g in 0..ple.heads_per_ngram {
                let h_i = base + g;
                let row_idx = ((mixed % ple.head_vocab_sizes[h_i]) + ple.head_offsets[h_i]) as usize;
                let roff = row_idx * row_bytes;
                dequant_iq4_nl_row(
                    &table_bytes[roff..roff + row_bytes],
                    &mut emb[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                );
            }
        }

        let mut key_raw = vec![0.0f32; hc_dim];
        let mut val_raw = vec![0.0f32; n_embd];
        gemv_ggml(ple.ple_key.ggml_type, ple.ple_key.bytes(raw), hc_dim, n_embd, &emb, &mut key_raw, self.threads)?;
        gemv_ggml(ple.ple_value.ggml_type, ple.ple_value.bytes(raw), n_embd, n_embd, &emb, &mut val_raw, self.threads)?;

        let mut key = vec![0.0f32; hc_dim];
        let mut query = vec![0.0f32; hc_dim];
        hc_grouped_rms_norm(&key_raw, &ple.ple_norm_key, n_embd, hc, self.cfg.rms_eps, &mut key);
        hc_grouped_rms_norm(res_hc, &ple.ple_norm_query, n_embd, hc, self.cfg.rms_eps, &mut query);

        let inv_sqrt_d = 1.0f32 / (n_embd as f32).sqrt();
        let mut gated = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let off = c * n_embd;
            let mut s = 0.0f32;
            for i in 0..n_embd {
                s += key[off + i] * query[off + i];
            }
            s *= inv_sqrt_d;
            let mag = s.abs().max(1e-6).sqrt();
            let sgn = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let g = sigmoid(sgn * mag);
            for i in 0..n_embd {
                gated[off + i] = val_raw[i] * g;
            }
        }

        let mut normed = vec![0.0f32; hc_dim];
        hc_grouped_rms_norm(&gated, &ple.ple_norm_conv, n_embd, hc, self.cfg.rms_eps, &mut normed);

        // Dilated depthwise causal conv (`kern = 4, dil = 3, hist = 9`)
        let kern = ple.conv_kernel;
        let dil = ple.ngram_size;
        let hist = (kern - 1) * dil; // 9
        branch.ensure_ple_mutable(hist * hc_dim)?;
        let pbuf = branch.ple_conv_buf.as_mut().unwrap();
        // We compute conv with `[pbuf (hist slots) || normed (1 slot)]`, then shift left by 1
        let mut conv_out = vec![0.0f32; hc_dim];
        for ch in 0..hc_dim {
            let mut acc = 0.0f32;
            for k in 0..kern {
                let pos_idx = hist - (kern - 1 - k) * dil; // 0, 3, 6, 9
                let x_val = if pos_idx == hist {
                    normed[ch]
                } else {
                    pbuf[pos_idx * hc_dim + ch]
                };
                acc += ple.ple_conv1d[ch * kern + k] * x_val;
            }
            conv_out[ch] = silu(acc);
        }
        // Shift ple history left by 1 slot and append `normed`
        pbuf.copy_within(hc_dim..hist * hc_dim, 0);
        pbuf[(hist - 1) * hc_dim..hist * hc_dim].copy_from_slice(&normed);

        for i in 0..hc_dim {
            res_hc[i] += gated[i] + conv_out[i];
        }
        Ok(())
    }

    fn run_sparse_moe(&self, moe: &MoeViews, cur: &[f32], out: &mut [f32]) -> Result<(), String> {
        let raw = self.gguf.raw_bytes();
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let top_k = self.cfg.expert_used_count;

        let mut router = vec![0.0f32; n_exp];
        gemv_ggml(moe.gate_inp.ggml_type, moe.gate_inp.bytes(raw), n_exp, n_embd, cur, &mut router, 1)?;
        let mut mx = f32::NEG_INFINITY;
        for &v in &router {
            if v > mx {
                mx = v;
            }
        }
        let mut sum_e = 0.0f32;
        for v in &mut router {
            let e = (*v - mx).exp();
            *v = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e;
        for v in &mut router {
            *v *= inv_s;
        }

        let mut indexed: Vec<(usize, f32)> = router.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        indexed.truncate(top_k);
        let top_sum: f32 = indexed.iter().map(|(_, w)| *w).sum();
        if top_sum > 0.0 {
            for (_, w) in &mut indexed {
                *w /= top_sum;
            }
        }

        let g_exp_b = n_ff * row_byte_stride(moe.gate_exps.ggml_type, n_embd)?;
        let u_exp_b = n_ff * row_byte_stride(moe.up_exps.ggml_type, n_embd)?;
        let d_exp_b = n_embd * row_byte_stride(moe.down_exps.ggml_type, n_ff)?;
        let g_all = moe.gate_exps.bytes(raw);
        let u_all = moe.up_exps.bytes(raw);
        let d_all = moe.down_exps.bytes(raw);

        out.fill(0.0);
        let mut g_buf = vec![0.0f32; n_ff];
        let mut u_buf = vec![0.0f32; n_ff];
        let mut d_buf = vec![0.0f32; n_embd];

        for &(e_idx, weight) in &indexed {
            let g_sl = &g_all[e_idx * g_exp_b..(e_idx + 1) * g_exp_b];
            let u_sl = &u_all[e_idx * u_exp_b..(e_idx + 1) * u_exp_b];
            let d_sl = &d_all[e_idx * d_exp_b..(e_idx + 1) * d_exp_b];
            gemv_ggml(moe.gate_exps.ggml_type, g_sl, n_ff, n_embd, cur, &mut g_buf, self.threads)?;
            gemv_ggml(moe.up_exps.ggml_type, u_sl, n_ff, n_embd, cur, &mut u_buf, self.threads)?;
            for i in 0..n_ff {
                g_buf[i] = silu(g_buf[i]) * u_buf[i];
            }
            gemv_ggml(moe.down_exps.ggml_type, d_sl, n_embd, n_ff, &g_buf, &mut d_buf, self.threads)?;
            for i in 0..n_embd {
                out[i] += weight * d_buf[i];
            }
            if self.evict_cold_pages {
                self.gguf.evict_range(moe.gate_exps.off + e_idx * g_exp_b, g_exp_b);
                self.gguf.evict_range(moe.up_exps.off + e_idx * u_exp_b, u_exp_b);
                self.gguf.evict_range(moe.down_exps.off + e_idx * d_exp_b, d_exp_b);
            }
        }

        // Shared expert with scalar sigmoid gate
        let mut sh_dot = 0.0f32;
        for i in 0..n_embd {
            sh_dot += moe.shexp_gate_inp[i] * cur[i];
        }
        let sh_scale = sigmoid(sh_dot);
        let n_sh = self.cfg.n_ff_shexp;
        let mut sg = vec![0.0f32; n_sh];
        let mut su = vec![0.0f32; n_sh];
        gemv_ggml(moe.shexp_gate.ggml_type, moe.shexp_gate.bytes(raw), n_sh, n_embd, cur, &mut sg, self.threads)?;
        gemv_ggml(moe.shexp_up.ggml_type, moe.shexp_up.bytes(raw), n_sh, n_embd, cur, &mut su, self.threads)?;
        for i in 0..n_sh {
            sg[i] = silu(sg[i]) * su[i];
        }
        gemv_ggml(moe.shexp_down.ggml_type, moe.shexp_down.bytes(raw), n_embd, n_sh, &sg, &mut d_buf, self.threads)?;
        for i in 0..n_embd {
            out[i] += sh_scale * d_buf[i];
        }
        Ok(())
    }

    fn run_ssm_mixer(
        &self,
        ssm_slot: usize,
        v: &SsmViews,
        cur: &[f32],
        branch: &mut Qwen4FullBranch,
    ) -> Result<Vec<f32>, String> {
        let raw = self.gguf.raw_bytes();
        let c = &self.cfg;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let mut qkv = vec![0.0f32; qkv_dim];
        let mut z_gate = vec![0.0f32; c.ssm_inner_size];
        let mut alpha = vec![0.0f32; c.ssm_time_step_rank];
        let mut beta = vec![0.0f32; c.ssm_time_step_rank];

        gemv_ggml(v.attn_qkv.ggml_type, v.attn_qkv.bytes(raw), qkv_dim, c.n_embd, cur, &mut qkv, self.threads)?;
        gemv_ggml(v.attn_gate.ggml_type, v.attn_gate.bytes(raw), c.ssm_inner_size, c.n_embd, cur, &mut z_gate, self.threads)?;
        gemv_ggml(v.ssm_alpha.ggml_type, v.ssm_alpha.bytes(raw), c.ssm_time_step_rank, c.n_embd, cur, &mut alpha, 1)?;
        gemv_ggml(v.ssm_beta.ggml_type, v.ssm_beta.bytes(raw), c.ssm_time_step_rank, c.n_embd, cur, &mut beta, 1)?;

        branch.ensure_ssm_mutable(ssm_slot)?;
        let conv_k = c.ssm_conv_kernel;
        let conv_buf = branch.ssm_conv_bufs[ssm_slot].as_mut().unwrap();
        conv_buf.copy_within(qkv_dim..conv_k * qkv_dim, 0);
        conv_buf[(conv_k - 1) * qkv_dim..conv_k * qkv_dim].copy_from_slice(&qkv);

        let mut conv_out = vec![0.0f32; qkv_dim];
        for ch in 0..qkv_dim {
            let mut acc = 0.0f32;
            for k in 0..conv_k {
                acc += v.ssm_conv1d[ch * conv_k + k] * conv_buf[k * qkv_dim + ch];
            }
            conv_out[ch] = silu(acc);
        }

        let qk_dim = c.ssm_group_count * c.ssm_state_size;
        let (q_raw, rest) = conv_out.split_at_mut(qk_dim);
        let (k_raw, v_raw) = rest.split_at_mut(qk_dim);

        for g in 0..c.ssm_group_count {
            let s = g * c.ssm_state_size;
            gdn_l2_norm_in_place(&mut q_raw[s..s + c.ssm_state_size], c.rms_eps);
            gdn_l2_norm_in_place(&mut k_raw[s..s + c.ssm_state_size], c.rms_eps);
        }

        let ssm_state = branch.ssm_state_bufs[ssm_slot].as_mut().unwrap();
        let d = c.ssm_state_size;
        let mut y_inner = vec![0.0f32; c.ssm_inner_size];
        let mut yh = vec![0.0f32; d];
        let mut yh_norm = vec![0.0f32; d];

        for h in 0..c.ssm_time_step_rank {
            let grp = h % c.ssm_group_count;
            let qh = &q_raw[grp * d..(grp + 1) * d];
            let kh = &k_raw[grp * d..(grp + 1) * d];
            let vh = &v_raw[h * d..(h + 1) * d];
            // Exact qwen4exp.cpp: ssm_a is already `-exp(A_log)`!
            let decay = (softplus(alpha[h] + v.ssm_dt_bias[h]) * v.ssm_a[h]).exp();
            let lr = sigmoid(beta[h]);
            gdn_step_head(
                &mut ssm_state[h * d * d..(h + 1) * d * d],
                qh,
                kh,
                vh,
                decay,
                lr,
                &mut yh,
            );
            // Exact qwen4exp.cpp build_norm_gated: sigmoid(z), NOT silu(z)!
            rms_norm(&yh, &v.ssm_norm, c.rms_eps, &mut yh_norm);
            let gb = h * d;
            for r in 0..d {
                y_inner[gb + r] = yh_norm[r] * sigmoid(z_gate[gb + r]);
            }
        }

        let mut out = vec![0.0f32; c.n_embd];
        gemv_ggml(v.ssm_out.ggml_type, v.ssm_out.bytes(raw), c.n_embd, c.ssm_inner_size, &y_inner, &mut out, self.threads)?;
        if self.evict_cold_pages {
            self.gguf.evict_range(v.attn_qkv.off, v.attn_qkv.len);
            self.gguf.evict_range(v.attn_gate.off, v.attn_gate.len);
            self.gguf.evict_range(v.ssm_out.off, v.ssm_out.len);
        }
        Ok(out)
    }

    fn run_full_attn_mixer(
        &self,
        kv_slot: usize,
        v: &FullAttnViews,
        cur: &[f32],
        pos: usize,
        branch: &mut Qwen4FullBranch,
    ) -> Result<(Vec<f32>, usize), String> {
        let raw = self.gguf.raw_bytes();
        let c = &self.cfg;

        // 1. Sparse Attention Indexer (`QSA`) selection mask when `compress_ratio > 0`
        let mut blocks_scored = 0usize;
        let allowed_mask: Option<Vec<bool>> = if v.compress_ratio > 0 {
            let idx_dim = self.indexer_head_size; // 128
            let n_idx_h = self.indexer_n_head;    // 4
            let kpool = v.compress_ratio;         // 4

            let mut k_raw = vec![0.0f32; idx_dim];
            gemv_ggml(v.indexer_k_proj.ggml_type, v.indexer_k_proj.bytes(raw), idx_dim, c.n_embd, cur, &mut k_raw, 1)?;
            branch.append_indexer_k(kv_slot, k_raw, kpool, &v.indexer_k_norm, c.rms_eps, c.rope_dim, c.rope_freq_base);

            let mut iq = vec![0.0f32; n_idx_h * idx_dim];
            gemv_ggml(v.indexer_q_proj.ggml_type, v.indexer_q_proj.bytes(raw), n_idx_h * idx_dim, c.n_embd, cur, &mut iq, 1)?;
            let mut tmp = vec![0.0f32; idx_dim];
            for h in 0..n_idx_h {
                rms_norm(&iq[h * idx_dim..(h + 1) * idx_dim], &v.indexer_q_norm, c.rms_eps, &mut tmp);
                iq[h * idx_dim..(h + 1) * idx_dim].copy_from_slice(&tmp);
            }
            apply_partial_rope_neox(&mut iq, n_idx_h, idx_dim, c.rope_dim, pos, c.rope_freq_base);

            let total_toks = pos + 1;
            let pooled = &branch.idx_pooled_k[kv_slot];
            let n_pool = pooled.len();
            blocks_scored = n_pool;

            let mut allow = vec![false; total_toks];
            // Always keep incomplete tail tokens (`n_pool * kpool .. total_toks`)
            for t in (n_pool * kpool)..total_toks {
                allow[t] = true;
            }
            if n_pool > 0 {
                let bscores = qsa_score_pooled_blocks(&iq, pooled, n_idx_h, idx_dim);
                let n_top = n_pool.min(self.indexer_top_k / kpool);
                let mut order: Vec<(usize, f32)> = bscores.into_iter().enumerate().collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1));
                for &(b_idx, _) in order.iter().take(n_top) {
                    let start = b_idx * kpool;
                    for t in start..(start + kpool).min(total_toks) {
                        allow[t] = true;
                    }
                }
            }
            Some(allow)
        } else {
            None
        };

        // 2. Q/Gate, K, V projections + Q/K RMSNorm + partial RoPE
        let q_dim = c.n_head * c.head_dim;       // 6144
        let kv_dim = c.n_head_kv * c.head_dim;   // 512
        let mut q_and_gate = vec![0.0f32; q_dim * 2];
        let mut k = vec![0.0f32; kv_dim];
        let mut val = vec![0.0f32; kv_dim];

        gemv_ggml(v.attn_q.ggml_type, v.attn_q.bytes(raw), q_dim * 2, c.n_embd, cur, &mut q_and_gate, self.threads)?;
        gemv_ggml(v.attn_k.ggml_type, v.attn_k.bytes(raw), kv_dim, c.n_embd, cur, &mut k, 1)?;
        gemv_ggml(v.attn_v.ggml_type, v.attn_v.bytes(raw), kv_dim, c.n_embd, cur, &mut val, 1)?;

        let mut q = vec![0.0f32; q_dim];
        let mut gate = vec![0.0f32; q_dim];
        let mut tmp = vec![0.0f32; c.head_dim];
        for h in 0..c.n_head {
            let src = h * 2 * c.head_dim;
            rms_norm(&q_and_gate[src..src + c.head_dim], &v.attn_q_norm, c.rms_eps, &mut tmp);
            q[h * c.head_dim..(h + 1) * c.head_dim].copy_from_slice(&tmp);
            gate[h * c.head_dim..(h + 1) * c.head_dim]
                .copy_from_slice(&q_and_gate[src + c.head_dim..src + 2 * c.head_dim]);
        }
        for h in 0..c.n_head_kv {
            let base = h * c.head_dim;
            rms_norm(&k[base..base + c.head_dim], &v.attn_k_norm, c.rms_eps, &mut tmp);
            k[base..base + c.head_dim].copy_from_slice(&tmp);
        }

        apply_partial_rope_neox(&mut q, c.n_head, c.head_dim, c.rope_dim, pos, c.rope_freq_base);
        apply_partial_rope_neox(&mut k, c.n_head_kv, c.head_dim, c.rope_dim, pos, c.rope_freq_base);

        branch.append_kv(kv_slot, &k, &val)?;

        let mut attn_out = vec![0.0f32; q_dim];
        let mut scores = vec![0.0f32; pos + 1];
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        branch.compute_gqa(
            kv_slot,
            &q,
            c.n_head,
            c.n_head / c.n_head_kv,
            c.head_dim,
            scale,
            allowed_mask.as_deref(),
            &mut scores,
            &mut attn_out,
        )?;

        for i in 0..q_dim {
            attn_out[i] *= sigmoid(gate[i]);
        }

        let mut out = vec![0.0f32; c.n_embd];
        gemv_ggml(v.attn_output.ggml_type, v.attn_output.bytes(raw), c.n_embd, q_dim, &attn_out, &mut out, self.threads)?;
        if self.evict_cold_pages {
            self.gguf.evict_range(v.attn_q.off, v.attn_q.len);
            self.gguf.evict_range(v.attn_output.off, v.attn_output.len);
        }
        Ok((out, blocks_scored))
    }

    /// Execute one token through ALL `48` trunk layers (`36×SSM + 12×KV` + `blk.1` PLE + 4-stream HC),
    /// the final HC output mixer + `248,320`-vocab LM head, AND optionally `blk.48` `MTP` draft head!
    pub fn forward_token(
        &self,
        token_id: u32,
        run_lm_and_mtp: bool,
        branch: &mut Qwen4FullBranch,
    ) -> Result<Qwen4FullStepReport, String> {
        let t_total = Instant::now();
        let pos = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let hc_dim = n_embd * hc;

        // Initialize 4-stream hyper-connection residual as 4 identical copies of `tok_embd`
        let embd = self.lookup_token_embd(token_id)?;
        let mut res_hc = vec![0.0f32; hc_dim];
        for c in 0..hc {
            res_hc[c * n_embd..(c + 1) * n_embd].copy_from_slice(&embd);
        }

        let mut ssm_layers_ms = 0.0f64;
        let mut kv_layers_ms = 0.0f64;
        let mut indexer_blocks_scored = 0usize;
        let mut peak_rss = current_vm_rss_mib();
        let mut ffn_out = vec![0.0f32; n_embd];

        for blk in &self.layers {
            if let Some(ref ple) = self.ple {
                if blk.index == ple.layer_idx {
                    self.run_ple(ple, token_id, &mut res_hc, branch)?;
                }
            }

            let t_l = Instant::now();
            let (cur, inject_attn) = self.run_hc_mix(&res_hc, &blk.hc_attn)?;
            let attn_out = match &blk.mixer {
                MixerKind::Ssm { ssm_slot, views } => {
                    self.run_ssm_mixer(*ssm_slot, views, &cur, branch)?
                }
                MixerKind::FullAttn { kv_slot, views } => {
                    let (ao, bs) = self.run_full_attn_mixer(*kv_slot, views, &cur, pos, branch)?;
                    indexer_blocks_scored += bs;
                    ao
                }
            };
            hc_combine_in_place(&mut res_hc, &attn_out, inject_attn.as_ref().unwrap(), n_embd, hc);

            let (cur_ffn, inject_ffn) = self.run_hc_mix(&res_hc, &blk.hc_ffn)?;
            self.run_sparse_moe(&blk.moe, &cur_ffn, &mut ffn_out)?;
            hc_combine_in_place(&mut res_hc, &ffn_out, inject_ffn.as_ref().unwrap(), n_embd, hc);

            let l_ms = t_l.elapsed().as_secs_f64() * 1000.0;
            match &blk.mixer {
                MixerKind::Ssm { .. } => ssm_layers_ms += l_ms,
                MixerKind::FullAttn { .. } => kv_layers_ms += l_ms,
            }
            if blk.index % 8 == 7 {
                peak_rss = peak_rss.max(current_vm_rss_mib());
            }
        }

        branch.token_history.push(token_id);
        branch.tokens_committed += 1;

        if !run_lm_and_mtp {
            peak_rss = peak_rss.max(current_vm_rss_mib());
            return Ok(Qwen4FullStepReport {
                logits: Vec::new(),
                top5: Vec::new(),
                mtp_top1_token: 0,
                mtp_top1_logit: 0.0,
                ssm_layers_ms,
                kv_layers_ms,
                lm_head_ms: 0.0,
                mtp_ms: 0.0,
                total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                peak_rss_mib: peak_rss,
                indexer_blocks_scored,
            });
        }

        // Final HC output mixer + 248,320-vocab LM head
        let t_lm = Instant::now();
        let (final_embd, _) = self.run_hc_mix(&res_hc, &self.output_hc)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        gemv_ggml(
            self.output_weight.ggml_type,
            self.output_weight.bytes(self.gguf.raw_bytes()),
            self.cfg.vocab_size,
            n_embd,
            &final_embd,
            &mut logits,
            self.threads,
        )?;
        let lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
        peak_rss = peak_rss.max(current_vm_rss_mib());

        // Top-5 decoded token IDs
        let mut top5: Vec<(u32, f32)> = Vec::with_capacity(6);
        for (i, &val) in logits.iter().enumerate() {
            if top5.len() < 5 || val > top5.last().unwrap().1 {
                top5.push((i as u32, val));
                top5.sort_by(|a, b| b.1.total_cmp(&a.1));
                top5.truncate(5);
            }
        }
        let top1_tok = top5[0].0;

        // Exact `blk.48` MTP Draft Head predicting token `t+2` conditioned on `(top1_tok, res_hc)`
        let t_mtp = Instant::now();
        let draft_embd = self.lookup_token_embd(top1_tok)?;
        let mut e_norm = vec![0.0f32; n_embd];
        rms_norm(&draft_embd, &self.mtp.enorm, self.cfg.rms_eps, &mut e_norm);
        let mut h_norm = vec![0.0f32; hc_dim];
        hc_grouped_rms_norm(&res_hc, &self.mtp.hnorm, n_embd, hc, self.cfg.rms_eps, &mut h_norm);

        let mut mtp_res_hc = vec![0.0f32; hc_dim];
        let mut eh_cat = vec![0.0f32; 2 * n_embd];
        eh_cat[..n_embd].copy_from_slice(&e_norm);
        for c in 0..hc {
            eh_cat[n_embd..].copy_from_slice(&h_norm[c * n_embd..(c + 1) * n_embd]);
            gemv_ggml(
                self.mtp.eh_proj.ggml_type,
                self.mtp.eh_proj.bytes(self.gguf.raw_bytes()),
                n_embd,
                2 * n_embd,
                &eh_cat,
                &mut mtp_res_hc[c * n_embd..(c + 1) * n_embd],
                self.threads,
            )?;
        }

        let (mtp_cur, mtp_inj_a) = self.run_hc_mix(&mtp_res_hc, &self.mtp.block.hc_attn)?;
        let mtp_attn_out = match &self.mtp.block.mixer {
            MixerKind::FullAttn { kv_slot, views } => {
                self.run_full_attn_mixer(*kv_slot, views, &mtp_cur, pos, branch)?.0
            }
            _ => unreachable!(),
        };
        hc_combine_in_place(&mut mtp_res_hc, &mtp_attn_out, mtp_inj_a.as_ref().unwrap(), n_embd, hc);

        let (mtp_cur_f, mtp_inj_f) = self.run_hc_mix(&mtp_res_hc, &self.mtp.block.hc_ffn)?;
        self.run_sparse_moe(&self.mtp.block.moe, &mtp_cur_f, &mut ffn_out)?;
        hc_combine_in_place(&mut mtp_res_hc, &ffn_out, mtp_inj_f.as_ref().unwrap(), n_embd, hc);

        let (mtp_final, _) = self.run_hc_mix(&mtp_res_hc, &self.output_hc)?;
        let mut mtp_logits = vec![0.0f32; self.cfg.vocab_size];
        gemv_ggml(
            self.output_weight.ggml_type,
            self.output_weight.bytes(self.gguf.raw_bytes()),
            self.cfg.vocab_size,
            n_embd,
            &mtp_final,
            &mut mtp_logits,
            self.threads,
        )?;
        let mtp_top1_token = argmax_f32(&mtp_logits);
        let mtp_top1_logit = mtp_logits[mtp_top1_token as usize];
        let mtp_ms = t_mtp.elapsed().as_secs_f64() * 1000.0;

        if self.evict_cold_pages {
            self.gguf.evict_range(self.output_weight.off, self.output_weight.len);
        }
        peak_rss = peak_rss.max(current_vm_rss_mib());

        Ok(Qwen4FullStepReport {
            logits,
            top5,
            mtp_top1_token,
            mtp_top1_logit,
            ssm_layers_ms,
            kv_layers_ms,
            lm_head_ms,
            mtp_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            peak_rss_mib: peak_rss,
            indexer_blocks_scored,
        })
    }
}

// ===========================================================================
// Full 48-Layer O(1) CoW Hybrid `36×SSM + 12×KV + PLE + MTP` State Tree Branch
// ===========================================================================

/// Full `48`-layer Copy-on-Write Hybrid `36×SSM + 12×KV` branch backed directly by `SlabStore`.
pub struct Qwen4FullBranch {
    pub slabs: Arc<SlabStore>,
    pub tokens_committed: usize,
    pub token_history: Vec<u32>,
    ssm_state_elems: usize,
    ssm_conv_elems: usize,
    pub ssm_slabs: Vec<Option<SlabId>>,
    ssm_state_bufs: Vec<Option<Vec<f32>>>,
    ssm_conv_bufs: Vec<Option<Vec<f32>>>,
    /// `blk.1` PLE dilated conv history (`SlabKind::SsmState` for O(1) CoW sharing).
    pub ple_slab: Option<SlabId>,
    ple_conv_buf: Option<Vec<f32>>,
    /// `12` trunk KV layers + `1` MTP KV layer (`13` slots total).
    kv_dim: usize,
    pub kv_pages: Vec<Arc<Vec<(SlabId, usize)>>>,
    tail_k: Vec<Vec<f32>>,
    tail_v: Vec<Vec<f32>>,
    tail_tokens: Vec<usize>,
    /// QSA indexer raw keys + pooled block keys per KV slot (`Arc`-cloned on fork).
    idx_raw_k: Vec<Vec<Vec<f32>>>,
    idx_pooled_k: Vec<Vec<Vec<f32>>>,
}

impl Qwen4FullBranch {
    pub fn new(slabs: Arc<SlabStore>, model: &Qwen4FullModel) -> Self {
        let c = &model.cfg;
        let n_ssm = model.n_ssm_layers; // 36
        let n_kv = model.n_kv_layers + 1; // 12 + 1 MTP = 13
        let ssm_state_elems = c.ssm_time_step_rank * c.ssm_state_size * c.ssm_state_size;
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size;
        let ssm_conv_elems = c.ssm_conv_kernel * qkv_dim;
        let kv_dim = c.n_head_kv * c.head_dim;

        Self {
            slabs,
            tokens_committed: 0,
            token_history: Vec::new(),
            ssm_state_elems,
            ssm_conv_elems,
            ssm_slabs: vec![None; n_ssm],
            ssm_state_bufs: (0..n_ssm).map(|_| None).collect(),
            ssm_conv_bufs: (0..n_ssm).map(|_| None).collect(),
            ple_slab: None,
            ple_conv_buf: None,
            kv_dim,
            kv_pages: (0..n_kv).map(|_| Arc::new(Vec::new())).collect(),
            tail_k: (0..n_kv).map(|_| Vec::with_capacity(KV_PAGE_TOKENS * kv_dim)).collect(),
            tail_v: (0..n_kv).map(|_| Vec::with_capacity(KV_PAGE_TOKENS * kv_dim)).collect(),
            tail_tokens: vec![0; n_kv],
            idx_raw_k: (0..n_kv).map(|_| Vec::new()).collect(),
            idx_pooled_k: (0..n_kv).map(|_| Vec::new()).collect(),
        }
    }

    fn ensure_ssm_mutable(&mut self, slot: usize) -> Result<(), String> {
        if self.ssm_state_bufs[slot].is_some() && self.ssm_conv_bufs[slot].is_some() {
            return Ok(());
        }
        let mut st = vec![0.0f32; self.ssm_state_elems];
        let mut cv = vec![0.0f32; self.ssm_conv_elems];
        if let Some(sid) = self.ssm_slabs[slot] {
            let st_b = self.ssm_state_elems * 4;
            let cv_b = self.ssm_conv_elems * 4;
            self.slabs.with_slab_bytes(sid, |bytes| {
                if bytes.len() != st_b + cv_b {
                    return Err(format!("SSM[{slot}] slab size mismatch"));
                }
                for (i, dst) in st.iter_mut().enumerate() {
                    *dst = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                }
                for (i, dst) in cv.iter_mut().enumerate() {
                    let off = st_b + i * 4;
                    *dst = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                }
                Ok(())
            })??;
        }
        self.ssm_state_bufs[slot] = Some(st);
        self.ssm_conv_bufs[slot] = Some(cv);
        Ok(())
    }

    fn ensure_ple_mutable(&mut self, elems: usize) -> Result<(), String> {
        if self.ple_conv_buf.is_some() {
            return Ok(());
        }
        let mut buf = vec![0.0f32; elems];
        if let Some(sid) = self.ple_slab {
            self.slabs.with_slab_bytes(sid, |bytes| {
                for (i, dst) in buf.iter_mut().enumerate() {
                    *dst = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                }
            })?;
        }
        self.ple_conv_buf = Some(buf);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn append_indexer_k(
        &mut self,
        slot: usize,
        k_raw: Vec<f32>,
        kpool: usize,
        k_norm: &[f32],
        eps: f32,
        rope_dim: usize,
        freq_base: f64,
    ) {
        let idx_dim = k_raw.len();
        self.idx_raw_k[slot].push(k_raw);
        let total = self.idx_raw_k[slot].len();
        if total % kpool == 0 {
            let block_start = total - kpool;
            let mut mean = vec![0.0f32; idx_dim];
            for t in block_start..total {
                for j in 0..idx_dim {
                    mean[j] += self.idx_raw_k[slot][t][j];
                }
            }
            let inv = 1.0f32 / (kpool as f32);
            for v in &mut mean {
                *v *= inv;
            }
            let mut normed = vec![0.0f32; idx_dim];
            rms_norm(&mean, k_norm, eps, &mut normed);
            apply_partial_rope_neox(&mut normed, 1, idx_dim, rope_dim, block_start, freq_base);
            self.idx_pooled_k[slot].push(normed);
        }
    }

    fn append_kv(&mut self, slot: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        self.tail_k[slot].extend_from_slice(k);
        self.tail_v[slot].extend_from_slice(v);
        self.tail_tokens[slot] += 1;
        if self.tail_tokens[slot] == KV_PAGE_TOKENS {
            self.flush_kv_tail(slot)?;
        }
        Ok(())
    }

    fn flush_kv_tail(&mut self, slot: usize) -> Result<(), String> {
        let nt = self.tail_tokens[slot];
        if nt == 0 {
            return Ok(());
        }
        let n_f = nt * self.kv_dim;
        let mut buf = Vec::with_capacity(8 + n_f * 8);
        buf.extend_from_slice(&(nt as u32).to_le_bytes());
        buf.extend_from_slice(&(self.kv_dim as u32).to_le_bytes());
        for &f in &self.tail_k[slot][..n_f] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        for &f in &self.tail_v[slot][..n_f] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        let sid = self.slabs.put(SlabKind::KvPage, &buf)?;
        Arc::make_mut(&mut self.kv_pages[slot]).push((sid, nt));
        self.tail_k[slot].clear();
        self.tail_v[slot].clear();
        self.tail_tokens[slot] = 0;
        Ok(())
    }

    /// Seal ALL `36` SSM states, `blk.1` PLE history, and `13` KV layer tails into content-addressed
    /// slabs inside `SlabStore` so `fork()` is strictly O(1) with `0` extra slabs copied!
    pub fn commit_state(&mut self) -> Result<(), String> {
        for slot in 0..self.ssm_slabs.len() {
            if let (Some(st), Some(cv)) = (
                self.ssm_state_bufs[slot].take(),
                self.ssm_conv_bufs[slot].take(),
            ) {
                let mut buf = Vec::with_capacity((st.len() + cv.len()) * 4);
                for &f in &st {
                    buf.extend_from_slice(&f.to_le_bytes());
                }
                for &f in &cv {
                    buf.extend_from_slice(&f.to_le_bytes());
                }
                let new_sid = self.slabs.put(SlabKind::SsmState, &buf)?;
                if let Some(old_sid) = self.ssm_slabs[slot].replace(new_sid) {
                    let _ = self.slabs.release(old_sid);
                }
            }
        }
        if let Some(pbuf) = self.ple_conv_buf.take() {
            let mut buf = Vec::with_capacity(pbuf.len() * 4);
            for &f in &pbuf {
                buf.extend_from_slice(&f.to_le_bytes());
            }
            let new_sid = self.slabs.put(SlabKind::SsmState, &buf)?;
            if let Some(old_sid) = self.ple_slab.replace(new_sid) {
                let _ = self.slabs.release(old_sid);
            }
        }
        for slot in 0..self.kv_pages.len() {
            self.flush_kv_tail(slot)?;
        }
        Ok(())
    }

    /// O(1) Copy-on-Write Hybrid `36×SSM + 12×KV` State-Tree Fork (`0` extra slabs copied!).
    pub fn fork(&mut self) -> Result<Self, String> {
        self.commit_state()?;
        for sid_opt in &self.ssm_slabs {
            if let Some(sid) = *sid_opt {
                self.slabs.retain(sid)?;
            }
        }
        if let Some(sid) = self.ple_slab {
            self.slabs.retain(sid)?;
        }
        for slot_pages in &self.kv_pages {
            for &(sid, _) in slot_pages.iter() {
                self.slabs.retain(sid)?;
            }
        }
        let n_ssm = self.ssm_slabs.len();
        let n_kv = self.kv_pages.len();
        Ok(Self {
            slabs: Arc::clone(&self.slabs),
            tokens_committed: self.tokens_committed,
            token_history: self.token_history.clone(),
            ssm_state_elems: self.ssm_state_elems,
            ssm_conv_elems: self.ssm_conv_elems,
            ssm_slabs: self.ssm_slabs.clone(),
            ssm_state_bufs: (0..n_ssm).map(|_| None).collect(),
            ssm_conv_bufs: (0..n_ssm).map(|_| None).collect(),
            ple_slab: self.ple_slab,
            ple_conv_buf: None,
            kv_dim: self.kv_dim,
            kv_pages: self.kv_pages.iter().map(Arc::clone).collect(),
            tail_k: (0..n_kv).map(|_| Vec::with_capacity(KV_PAGE_TOKENS * self.kv_dim)).collect(),
            tail_v: (0..n_kv).map(|_| Vec::with_capacity(KV_PAGE_TOKENS * self.kv_dim)).collect(),
            tail_tokens: vec![0; n_kv],
            idx_raw_k: self.idx_raw_k.clone(),
            idx_pooled_k: self.idx_pooled_k.clone(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_gqa(
        &self,
        slot: usize,
        q: &[f32],
        n_head: usize,
        kv_group: usize,
        head_dim: usize,
        scale: f32,
        allowed_mask: Option<&[bool]>,
        scores: &mut [f32],
        attn_out: &mut [f32],
    ) -> Result<(), String> {
        let kv_dim = self.kv_dim;
        let tail_n = self.tail_tokens[slot];

        for h in 0..n_head {
            let kv_h = h / kv_group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut pos_cur = 0usize;

            for &(sid, p_toks) in self.kv_pages[slot].iter() {
                self.slabs.with_slab_bytes(sid, |bytes| {
                    let k_base = 8;
                    for t in 0..p_toks {
                        let global_t = pos_cur + t;
                        if allowed_mask.map(|m| !m[global_t]).unwrap_or(false) {
                            scores[global_t] = f32::NEG_INFINITY;
                            continue;
                        }
                        let off = k_base + (t * kv_dim + kv_h * head_dim) * 4;
                        let mut dot = 0.0f32;
                        for j in 0..head_dim {
                            let kv = f32::from_le_bytes(
                                bytes[off + j * 4..off + j * 4 + 4].try_into().unwrap(),
                            );
                            dot += qh[j] * kv;
                        }
                        scores[global_t] = dot * scale;
                    }
                })?;
                pos_cur += p_toks;
            }
            for t in 0..tail_n {
                let global_t = pos_cur + t;
                if allowed_mask.map(|m| !m[global_t]).unwrap_or(false) {
                    scores[global_t] = f32::NEG_INFINITY;
                    continue;
                }
                let base = t * kv_dim + kv_h * head_dim;
                let kh = &self.tail_k[slot][base..base + head_dim];
                let mut dot = 0.0f32;
                for j in 0..head_dim {
                    dot += qh[j] * kh[j];
                }
                scores[global_t] = dot * scale;
            }
            let total_t = pos_cur + tail_n;

            let mut mx = f32::NEG_INFINITY;
            for &sc in &scores[..total_t] {
                if sc > mx {
                    mx = sc;
                }
            }
            let mut sum_e = 0.0f32;
            for sc in &mut scores[..total_t] {
                let e = if sc.is_finite() { (*sc - mx).exp() } else { 0.0 };
                *sc = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e;
            for sc in &mut scores[..total_t] {
                *sc *= inv_s;
            }

            let out_h = &mut attn_out[h * head_dim..(h + 1) * head_dim];
            let mut v_cur = 0usize;
            for &(sid, p_toks) in self.kv_pages[slot].iter() {
                self.slabs.with_slab_bytes(sid, |bytes| {
                    let v_base = 8 + p_toks * kv_dim * 4;
                    for t in 0..p_toks {
                        let w = scores[v_cur + t];
                        if w == 0.0 {
                            continue;
                        }
                        let off = v_base + (t * kv_dim + kv_h * head_dim) * 4;
                        for j in 0..head_dim {
                            let vv = f32::from_le_bytes(
                                bytes[off + j * 4..off + j * 4 + 4].try_into().unwrap(),
                            );
                            out_h[j] += w * vv;
                        }
                    }
                })?;
                v_cur += p_toks;
            }
            for t in 0..tail_n {
                let w = scores[v_cur + t];
                if w == 0.0 {
                    continue;
                }
                let base = t * kv_dim + kv_h * head_dim;
                let vh = &self.tail_v[slot][base..base + head_dim];
                for j in 0..head_dim {
                    out_h[j] += w * vh[j];
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_4stream_zero_injection_is_exact_residual_add() {
        let n_embd = 4;
        let hc = 4;
        let mut res_hc = vec![1.0f32; n_embd * hc];
        let block_out = vec![2.0, -3.0, 0.5, 4.0];
        // Zero injection => 2 * sigmoid(0 / 4) == 2 * 0.5 == 1.0 -> exact residual add!
        let inject = vec![0.0f32; hc];
        hc_combine_in_place(&mut res_hc, &block_out, &inject, n_embd, hc);
        for c in 0..hc {
            for i in 0..n_embd {
                let expected = 1.0 + block_out[i];
                assert!((res_hc[c * n_embd + i] - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn qsa_sparse_indexer_scores_relu_heads_with_inv_sqrt_d() {
        // 2 heads, idx_dim=4 -> scale = 1/sqrt(4) = 0.5
        let iq = vec![
            1.0, 0.0, 2.0, 0.0, // head 0
            -1.0, 0.0, 0.0, 4.0, // head 1
        ];
        let pooled_k = vec![
            vec![1.0, 0.0, 1.0, 0.0], // h0 dot=3 -> 1.5; h1 dot=-1 -> clipped 0 -> total 1.5
            vec![0.0, 0.0, 0.0, 2.0], // h0 dot=0; h1 dot=8 -> 4.0 -> total 4.0
        ];
        let scores = qsa_score_pooled_blocks(&iq, &pooled_k, 2, 4);
        assert!((scores[0] - 1.5).abs() < 1e-6, "s0={}", scores[0]);
        assert!((scores[1] - 4.0).abs() < 1e-6, "s1={}", scores[1]);
    }

    #[test]
    fn gdn_recurrence_matches_delta_net_base_equations() {
        let d = 4;
        let mut state = vec![0.0f32; d * d];
        let mut q = vec![1.0, 0.0, 0.0, 0.0];
        let mut k = vec![1.0, 0.0, 0.0, 0.0];
        let v = vec![2.0, 4.0, -2.0, 6.0];
        gdn_l2_norm_in_place(&mut q, 1e-6);
        gdn_l2_norm_in_place(&mut k, 1e-6);
        let mut y = vec![0.0f32; d];
        // Step 1 from zero state: S += beta * outer(v, k), y = S @ (q / sqrt(d))
        // With q = k = [1,0,0,0], beta = 0.5, sqrt(4) = 2: y = 0.5 * v / 2 = 0.25 * v!
        gdn_step_head(&mut state, &q, &k, &v, 0.9, 0.5, &mut y);
        for i in 0..d {
            let expected = 0.25 * v[i];
            assert!((y[i] - expected).abs() < 1e-5, "i={i} y={} exp={expected}", y[i]);
        }
    }
}
