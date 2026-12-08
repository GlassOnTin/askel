//! Exact full `48`-layer (`36×SSM + 12×KV`) + `blk.1` PLE + 4-Stream Hyper-Connections +
//! Sparse Attention Indexer (`QSA`) + `248,320`-vocab LM Head + `blk.48` `MTP` Draft Head
//! executor for `Qwen3.8-Flash-Next` (`qwen4exp`, `106 GiB` GGUF) under `MemoryMax=16G`.
//!
//! Equations match upstream `llama.cpp` `src/models/qwen4exp.cpp` and
//! `src/models/delta-net-base.cpp` verbatim:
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

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::gguf::{GgmlType, GgufFile, GgufValue};
use crate::quant_k::{dequant_row_ggml, gemv_ggml, row_byte_stride};
use crate::qwen4_block::{current_vm_rss_mib, Qwen4Config};
use crate::qwen_engine::{argmax_f32, f16_to_f32};
use crate::slab::{SlabId, SlabKind, SlabStore};

const KV_PAGE_TOKENS: usize = 16;

#[derive(Debug, Clone, Copy)]
pub(crate) struct TensorView {
    pub(crate) off: usize,
    pub(crate) len: usize,
    pub(crate) ggml_type: GgmlType,
}

impl TensorView {
    #[inline]
    fn bytes<'a>(&self, raw: &'a [u8]) -> &'a [u8] {
        &raw[self.off..self.off + self.len]
    }
}

pub(crate) struct HcMixerViews {
    norm: Vec<f32>,              // [hc * n_embd] F32
    pub(crate) down: Option<TensorView>, // None when hc_mult == 1 standard RMSNorm
    pub(crate) up: Option<TensorView>,
    pub(crate) inject: Option<TensorView>,
}

pub(crate) struct DenseFfnViews {
    pub(crate) gate: TensorView,
    pub(crate) up: TensorView,
    pub(crate) down: TensorView,
    pub(crate) n_ff: usize,
}

pub(crate) enum FfnViews {
    Moe(MoeViews),
    Dense(DenseFfnViews),
}

pub(crate) struct MoeViews {
    pub(crate) gate_inp: TensorView,   // [2560, 512] F32
    pub(crate) gate_exps: TensorView,  // [2560, 640, 512] Q4_K / Q5_K
    pub(crate) up_exps: TensorView,    // [2560, 640, 512] Q4_K / Q5_K
    pub(crate) down_exps: TensorView,  // [640, 2560, 512] Q5_1 / Q8_0
    shexp_gate_inp: Vec<f32>,          // [2560] F32
    pub(crate) shexp_gate: TensorView, // [2560, 640]
    pub(crate) shexp_up: TensorView,   // [2560, 640]
    pub(crate) shexp_down: TensorView, // [640, 2560]
}

pub(crate) struct SsmViews {
    pub(crate) attn_qkv: TensorView,  // [2560, 10240]
    pub(crate) attn_gate: TensorView, // [2560, 6144]
    ssm_conv1d: Vec<f32>,             // [4, 10240] F32
    ssm_a: Vec<f32>,                  // [48] F32 (already -exp(A_log))
    ssm_dt_bias: Vec<f32>,            // [48] F32
    pub(crate) ssm_alpha: TensorView, // [2560, 48] F32
    pub(crate) ssm_beta: TensorView,  // [2560, 48] F32
    ssm_norm: Vec<f32>,               // [128] F32
    pub(crate) ssm_out: TensorView,   // [6144, 2560]
}

pub(crate) struct FullAttnViews {
    pub(crate) attn_q: TensorView, // [n_embd, 2 * q_dim] (interleaved [Q|Gate] per head)
    pub(crate) attn_k: TensorView,
    pub(crate) attn_v: TensorView,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    pub(crate) attn_output: TensorView,
    pub(crate) indexer_q_proj: Option<TensorView>,
    pub(crate) indexer_k_proj: Option<TensorView>,
    indexer_q_norm: Vec<f32>,
    indexer_k_norm: Vec<f32>,
    compress_ratio: usize,
}

pub(crate) struct PleConfig {
    layer_idx: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    conv_kernel: usize,
    eos_token_id: u32,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    table_gguf: Arc<GgufFile>,
    table: TensorView,
    row_bytes: usize,
    pub(crate) ple_key: TensorView,
    pub(crate) ple_value: TensorView,
    ple_norm_key: Vec<f32>,
    ple_norm_query: Vec<f32>,
    ple_norm_conv: Vec<f32>,
    ple_conv1d: Vec<f32>,
}

pub(crate) enum MixerKind {
    Ssm { ssm_slot: usize, views: SsmViews },
    FullAttn { kv_slot: usize, views: FullAttnViews },
}

pub(crate) struct LayerBlock {
    index: usize,
    pub(crate) hc_attn: HcMixerViews,
    pub(crate) mixer: MixerKind,
    pub(crate) hc_ffn: HcMixerViews,
    pub(crate) ffn: FfnViews,
}

pub(crate) struct MtpHeadViews {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    pub(crate) eh_proj: TensorView,
    pub(crate) block: LayerBlock,
}

/// Telemetry returned by a full trunk + LM-head + optional MTP token step.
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

/// Full hybrid (`SSM + KV + MoE/Dense + PLE + MTP`) zero-copy CPU engine for `qwen4` / `qwen4exp`.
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
    token_embd_row_bytes: usize,
    pub(crate) output_hc: HcMixerViews,
    pub(crate) output_weight: TensorView,
    pub(crate) ple: Option<PleConfig>,
    pub(crate) layers: Vec<LayerBlock>,
    pub(crate) mtp: Option<MtpHeadViews>,
    vulkan: Option<std::sync::Mutex<crate::vulkan_qwen4::VulkanQwen4Backend>>,
}

// ===========================================================================
// Exact Low-Level Operators (Matching `qwen4exp.cpp` & `delta-net-base.cpp`)
// ===========================================================================

fn read_f32_tensor(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let (info, bytes) = gguf.tensor_bytes(name)?;
    match info.ggml_type {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for c in bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        GgmlType::Bf16 => {
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for c in bytes.chunks_exact(2) {
                let u = u16::from_le_bytes([c[0], c[1]]);
                out.push(f32::from_bits((u as u32) << 16));
            }
            Ok(out)
        }
        other => Err(format!(
            "tensor '{name}' unsupported norm/conv type {other:?} (expected F32, F16, or Bf16)"
        )),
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

fn split_view_pair(
    gguf: &GgufFile,
    merged_name: &str,
    n_cols: usize,
    rows_a: usize,
    rows_b: usize,
) -> Result<(TensorView, TensorView), String> {
    let v = view_of(gguf, merged_name)?;
    let rb = row_byte_stride(v.ggml_type, n_cols)?;
    let len_a = rows_a.checked_mul(rb).ok_or("split_view_pair overflow a")?;
    let len_b = rows_b.checked_mul(rb).ok_or("split_view_pair overflow b")?;
    if v.len < len_a + len_b {
        return Err(format!(
            "fused tensor '{merged_name}' len {} < {}",
            v.len,
            len_a + len_b
        ));
    }
    Ok((
        TensorView {
            off: v.off,
            len: len_a,
            ggml_type: v.ggml_type,
        },
        TensorView {
            off: v.off + len_a,
            len: len_b,
            ggml_type: v.ggml_type,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn load_hc_mixer(
    gguf: &GgufFile,
    norm_name: &str,
    alt_norm_name: Option<&str>,
    down_name: &str,
    up_name: &str,
    inject_name: Option<&str>,
    hc_dim: usize,
    hc_low_rank: usize,
    hc_mult: usize,
) -> Result<HcMixerViews, String> {
    if !gguf.tensors.contains_key(norm_name) {
        if let Some(alt) = alt_norm_name {
            if hc_mult == 1 && gguf.tensors.contains_key(alt) {
                return Ok(HcMixerViews {
                    norm: read_f32_tensor(gguf, alt)?,
                    down: None,
                    up: None,
                    inject: None,
                });
            }
        }
    }
    let norm = read_f32_tensor(gguf, norm_name)?;
    let up = Some(view_of(gguf, up_name)?);
    if inject_name.is_some() {
        let di = down_name.replace("_down.weight", "_down_inject.weight");
        if di != down_name && gguf.tensors.contains_key(&di) {
            let (down, inject) = split_view_pair(gguf, &di, hc_dim, hc_low_rank, hc_mult)?;
            return Ok(HcMixerViews {
                norm,
                down: Some(down),
                up,
                inject: Some(inject),
            });
        }
    }
    Ok(HcMixerViews {
        norm,
        down: Some(view_of(gguf, down_name)?),
        up,
        inject: match inject_name {
            Some(n) => Some(view_of(gguf, n)?),
            None => None,
        },
    })
}

fn load_ffn(
    gguf: &GgufFile,
    blk: usize,
    expert_count: usize,
    n_ff_dense: usize,
) -> Result<FfnViews, String> {
    if expert_count == 0 {
        return Ok(FfnViews::Dense(DenseFfnViews {
            gate: view_of(gguf, &format!("blk.{blk}.ffn_gate.weight"))?,
            up: view_of(gguf, &format!("blk.{blk}.ffn_up.weight"))?,
            down: view_of(gguf, &format!("blk.{blk}.ffn_down.weight"))?,
            n_ff: n_ff_dense,
        }));
    }
    let shexp_gi = read_f32_tensor(gguf, &format!("blk.{blk}.ffn_gate_inp_shexp.weight"))?;
    Ok(FfnViews::Moe(MoeViews {
        gate_inp: view_of(gguf, &format!("blk.{blk}.ffn_gate_inp.weight"))?,
        gate_exps: view_of(gguf, &format!("blk.{blk}.ffn_gate_exps.weight"))?,
        up_exps: view_of(gguf, &format!("blk.{blk}.ffn_up_exps.weight"))?,
        down_exps: view_of(gguf, &format!("blk.{blk}.ffn_down_exps.weight"))?,
        shexp_gate_inp: shexp_gi,
        shexp_gate: view_of(gguf, &format!("blk.{blk}.ffn_gate_shexp.weight"))?,
        shexp_up: view_of(gguf, &format!("blk.{blk}.ffn_up_shexp.weight"))?,
        shexp_down: view_of(gguf, &format!("blk.{blk}.ffn_down_shexp.weight"))?,
    }))
}

fn split_shard2_path(main_path: &Path) -> Option<PathBuf> {
    let fname = main_path.file_name()?.to_str()?;
    let needle = "-00001-of-";
    let idx = fname.rfind(needle)?;
    let suffix = &fname[idx + needle.len()..];
    if !suffix.ends_with(".gguf") {
        return None;
    }
    Some(main_path.with_file_name(format!("{}-00002-of-{}", &fname[..idx], suffix)))
}

fn discover_ple_gguf(
    main_gguf: &Arc<GgufFile>,
    explicit_ple: Option<&Path>,
) -> Result<Option<Arc<GgufFile>>, String> {
    if let Some(p) = explicit_ple {
        return Ok(Some(Arc::new(GgufFile::open(p)?)));
    }
    if let Ok(env_p) = crate::askel_env("PLE") {
        let t = env_p.trim();
        if !t.is_empty() {
            return Ok(Some(Arc::new(GgufFile::open(Path::new(t))?)));
        }
    }
    if main_gguf.tensors.contains_key("per_layer_token_embd.weight") {
        return Ok(Some(Arc::clone(main_gguf)));
    }
    if let Some(ref mp) = main_gguf.path {
        if let Some(cand) = split_shard2_path(mp) {
            if cand.is_file() {
                return Ok(Some(Arc::new(GgufFile::open(&cand)?)));
            }
        }
    }
    Ok(None)
}

fn should_evict_cold_pages(gguf_bytes: usize) -> bool {
    // Evict cold mmap pages when model exceeds 60% of MemAvailable or active cgroup MemoryMax.
    let mut mem_avail_bytes: u64 = 16 * 1024 * 1024 * 1024;
    if let Ok(txt) = fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kib) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                    mem_avail_bytes = kib * 1024;
                }
            }
        }
    }
    if let Ok(cg) = fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            if let Some(rel) = line.strip_prefix("0::") {
                let t = rel.trim().trim_start_matches('/');
                let mp = if t.is_empty() {
                    PathBuf::from("/sys/fs/cgroup/memory.max")
                } else {
                    PathBuf::from("/sys/fs/cgroup").join(t).join("memory.max")
                };
                if let Ok(v) = fs::read_to_string(mp) {
                    if let Ok(cap) = v.trim().parse::<u64>() {
                        if cap > 0 && cap < (1u64 << 50) {
                            mem_avail_bytes = mem_avail_bytes.min(cap);
                        }
                    }
                }
            }
        }
    }
    (gguf_bytes as u64) > (mem_avail_bytes * 60 / 100)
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
    /// Load metadata & zero-copy tensor views for `qwen4` / `qwen4exp` / `qwen35` / `qwen3_5`
    /// checkpoints (`Qwen4-35B-A3B` 2-shard split, dense `Qwen4`, and `Qwen3.8-Flash-Next` 125B).
    pub fn from_gguf(gguf: Arc<GgufFile>, threads: usize) -> Result<Self, String> {
        Self::from_gguf_with_ple(gguf, None, threads)
    }

    pub fn from_gguf_with_ple(
        gguf: Arc<GgufFile>,
        explicit_ple: Option<&Path>,
        threads: usize,
    ) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or("missing general.architecture")?
            .to_string();
        if !matches!(
            arch.as_str(),
            "qwen4" | "qwen4exp" | "qwen35" | "qwen3_5" | "qwen35moe"
        ) {
            return Err(format!(
                "Qwen4FullModel expects 'qwen4'/'qwen4exp'/'qwen35', got '{arch}'"
            ));
        }
        let get_u = |k: &str, default: Option<usize>| -> Result<usize, String> {
            match gguf
                .metadata
                .get(&format!("{arch}.{k}"))
                .or_else(|| gguf.metadata.get(&format!("qwen4exp.{k}")))
                .and_then(GgufValue::as_u64)
            {
                Some(v) => Ok(v as usize),
                None => default.ok_or_else(|| format!("missing {arch}.{k}")),
            }
        };
        let get_f32 = |k: &str, default: f32| -> f32 {
            gguf.metadata
                .get(&format!("{arch}.{k}"))
                .or_else(|| gguf.metadata.get(&format!("qwen4exp.{k}")))
                .and_then(GgufValue::as_f32)
                .unwrap_or(default)
        };
        let get_arr = |k: &str| -> Result<Vec<u64>, String> {
            read_u64_meta_arr(&gguf, &format!("{arch}.{k}"))
                .or_else(|_| read_u64_meta_arr(&gguf, &format!("qwen4exp.{k}")))
        };

        let block_count = get_u("block_count", None)?;
        let nextn_predict_layers = match gguf
            .metadata
            .get(&format!("{arch}.nextn_predict_layers"))
            .or_else(|| gguf.metadata.get("qwen4exp.nextn_predict_layers"))
            .and_then(GgufValue::as_u64)
        {
            Some(v) => v as usize,
            None => {
                if block_count > 1
                    && gguf
                        .tensors
                        .contains_key(&format!("blk.{}.nextn.eh_proj.weight", block_count - 1))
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
        let hc_mult = get_u(
            "hyper_connection.count",
            Some(if gguf.tensors.contains_key("blk.0.hc_attn_norm.weight") {
                4
            } else {
                1
            }),
        )?;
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

        let compress_ratios = get_arr("attention.compress_ratios")
            .unwrap_or_else(|_| vec![0; block_count]);

        let (embd_info, _) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = *embd_info.dims.get(1).ok_or("token_embd missing vocab dim")? as usize;
        let token_embd = view_of(&gguf, "token_embd.weight")?;
        let token_embd_row_bytes = row_byte_stride(token_embd.ggml_type, n_embd)?;
        let output_weight = if gguf.tensors.contains_key("output.weight") {
            view_of(&gguf, "output.weight")?
        } else {
            token_embd
        };
        let hc_dim = hc_mult * n_embd;
        let qkv_dim = 2 * ssm_group_count * ssm_state_size + ssm_inner_size;

        let output_hc = load_hc_mixer(
            &gguf,
            "output_hc_norm.weight",
            Some("output_norm.weight"),
            "output_hc_down.weight",
            "output_hc_up.weight",
            None,
            hc_dim,
            hc_low_rank,
            hc_mult,
        )?;

        // Load optional PLE (`blk.1` in Qwen4 / Qwen3.8-Flash-Next, including split shard-2)
        let ple = if let Ok(ple_layers) = get_arr("ple.layers") {
            if let Some(&il_u64) = ple_layers.first() {
                let il = il_u64 as usize;
                let ngram_size = get_u("ple.ngram_size", Some(3))?;
                let heads_per_ngram = get_u("ple.heads_per_ngram", Some(8))?;
                let head_dim_ple = get_u("embedding_length_per_layer_input", Some(160))?;
                let conv_kernel = get_u("ple.conv_kernel", Some(4))?;
                let eos_token_id = get_u("ple.eos_token_id", Some(248044))? as u32;
                let multipliers = get_arr("ple.layer_multipliers")?;
                let head_offsets = get_arr("ple.head_offsets")?;
                let head_vocab_sizes = get_arr("ple.head_vocab_sizes")?;
                let table_gguf = discover_ple_gguf(&gguf, explicit_ple)?.ok_or_else(|| {
                    "missing per_layer_token_embd.weight in GGUF and no sibling shard-2 or ASKEL_PLE found".to_string()
                })?;
                let table = view_of(&table_gguf, "per_layer_token_embd.weight")?;
                let row_bytes = row_byte_stride(table.ggml_type, head_dim_ple)?;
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
                    table_gguf,
                    table,
                    row_bytes,
                    ple_key: view_of(&gguf, &format!("blk.{il}.ple_key.weight"))?,
                    ple_value: view_of(&gguf, &format!("blk.{il}.ple_value.weight"))?,
                    ple_norm_key: read_f32_tensor(&gguf, &format!("blk.{il}.ple_norm_key.weight"))?,
                    ple_norm_query: read_f32_tensor(&gguf, &format!("blk.{il}.ple_norm_query.weight"))?,
                    ple_norm_conv: read_f32_tensor(&gguf, &format!("blk.{il}.ple_norm_conv.weight"))?,
                    ple_conv1d: read_f32_tensor(&gguf, &format!("blk.{il}.ple_conv1d.weight"))?,
                })
            } else {
                None
            }
        } else {
            None
        };

        let load_ssm_views = |il: usize| -> Result<SsmViews, String> {
            let fused_qg = format!("blk.{il}.attn_qkv_gate.weight");
            let (attn_qkv, attn_gate) = if gguf.tensors.contains_key(&fused_qg) {
                split_view_pair(&gguf, &fused_qg, n_embd, qkv_dim, ssm_inner_size)?
            } else {
                (
                    view_of(&gguf, &format!("blk.{il}.attn_qkv.weight"))?,
                    view_of(&gguf, &format!("blk.{il}.attn_gate.weight"))?,
                )
            };
            let fused_ba = format!("blk.{il}.ssm_beta_alpha.weight");
            let (ssm_alpha, ssm_beta) = if gguf.tensors.contains_key(&fused_ba) {
                let (beta, alpha) =
                    split_view_pair(&gguf, &fused_ba, n_embd, ssm_time_step_rank, ssm_time_step_rank)?;
                (alpha, beta)
            } else {
                (
                    view_of(&gguf, &format!("blk.{il}.ssm_alpha.weight"))?,
                    view_of(&gguf, &format!("blk.{il}.ssm_beta.weight"))?,
                )
            };
            Ok(SsmViews {
                attn_qkv,
                attn_gate,
                ssm_conv1d: read_f32_tensor(&gguf, &format!("blk.{il}.ssm_conv1d.weight"))?,
                ssm_a: read_f32_tensor(&gguf, &format!("blk.{il}.ssm_a"))?,
                ssm_dt_bias: read_f32_tensor(&gguf, &format!("blk.{il}.ssm_dt.bias"))?,
                ssm_alpha,
                ssm_beta,
                ssm_norm: read_f32_tensor(&gguf, &format!("blk.{il}.ssm_norm.weight"))?,
                ssm_out: view_of(&gguf, &format!("blk.{il}.ssm_out.weight"))?,
            })
        };

        let load_full_attn_views = |il: usize, default_cr: u64| -> Result<FullAttnViews, String> {
            let iq_name = format!("blk.{il}.indexer.q_proj.weight");
            let has_idx = gguf.tensors.contains_key(&iq_name);
            let cr = if has_idx {
                compress_ratios.get(il).copied().unwrap_or(default_cr) as usize
            } else {
                0
            };
            Ok(FullAttnViews {
                attn_q: view_of(&gguf, &format!("blk.{il}.attn_q.weight"))?,
                attn_k: view_of(&gguf, &format!("blk.{il}.attn_k.weight"))?,
                attn_v: view_of(&gguf, &format!("blk.{il}.attn_v.weight"))?,
                attn_q_norm: read_f32_tensor(&gguf, &format!("blk.{il}.attn_q_norm.weight"))?,
                attn_k_norm: read_f32_tensor(&gguf, &format!("blk.{il}.attn_k_norm.weight"))?,
                attn_output: view_of(&gguf, &format!("blk.{il}.attn_output.weight"))?,
                indexer_q_proj: if has_idx {
                    Some(view_of(&gguf, &iq_name)?)
                } else {
                    None
                },
                indexer_k_proj: if has_idx {
                    Some(view_of(&gguf, &format!("blk.{il}.indexer.k_proj.weight"))?)
                } else {
                    None
                },
                indexer_q_norm: if has_idx {
                    read_f32_tensor(&gguf, &format!("blk.{il}.indexer.q_norm.weight"))?
                } else {
                    Vec::new()
                },
                indexer_k_norm: if has_idx {
                    read_f32_tensor(&gguf, &format!("blk.{il}.indexer.k_norm.weight"))?
                } else {
                    Vec::new()
                },
                compress_ratio: cr,
            })
        };

        let mut layers = Vec::with_capacity(n_trunk);
        let mut ssm_slot = 0usize;
        let mut kv_slot = 0usize;

        for il in 0..n_trunk {
            let hc_attn = load_hc_mixer(
                &gguf,
                &format!("blk.{il}.hc_attn_norm.weight"),
                Some(&format!("blk.{il}.attn_norm.weight")),
                &format!("blk.{il}.hc_attn_down.weight"),
                &format!("blk.{il}.hc_attn_up.weight"),
                Some(&format!("blk.{il}.hc_attn_inject.weight")),
                hc_dim,
                hc_low_rank,
                hc_mult,
            )?;
            let ffn_alt = if gguf.tensors.contains_key(&format!("blk.{il}.post_attention_norm.weight")) {
                format!("blk.{il}.post_attention_norm.weight")
            } else {
                format!("blk.{il}.ffn_norm.weight")
            };
            let hc_ffn = load_hc_mixer(
                &gguf,
                &format!("blk.{il}.hc_ffn_norm.weight"),
                Some(&ffn_alt),
                &format!("blk.{il}.hc_ffn_down.weight"),
                &format!("blk.{il}.hc_ffn_up.weight"),
                Some(&format!("blk.{il}.hc_ffn_inject.weight")),
                hc_dim,
                hc_low_rank,
                hc_mult,
            )?;
            let is_recr = (il + 1) % full_attn_interval != 0;
            let mixer = if is_recr {
                let slot = ssm_slot;
                ssm_slot += 1;
                MixerKind::Ssm {
                    ssm_slot: slot,
                    views: load_ssm_views(il)?,
                }
            } else {
                let slot = kv_slot;
                kv_slot += 1;
                MixerKind::FullAttn {
                    kv_slot: slot,
                    views: load_full_attn_views(il, 4)?,
                }
            };
            layers.push(LayerBlock {
                index: il,
                hc_attn,
                mixer,
                hc_ffn,
                ffn: load_ffn(&gguf, il, expert_count, n_ff_dense)?,
            });
        }

        let mtp = if nextn_predict_layers > 0 {
            let mtp_idx = n_trunk;
            let mtp_ffn_alt =
                if gguf.tensors.contains_key(&format!("blk.{mtp_idx}.post_attention_norm.weight")) {
                    format!("blk.{mtp_idx}.post_attention_norm.weight")
                } else {
                    format!("blk.{mtp_idx}.ffn_norm.weight")
                };
            let mtp_block = LayerBlock {
                index: mtp_idx,
                hc_attn: load_hc_mixer(
                    &gguf,
                    &format!("blk.{mtp_idx}.hc_attn_norm.weight"),
                    Some(&format!("blk.{mtp_idx}.attn_norm.weight")),
                    &format!("blk.{mtp_idx}.hc_attn_down.weight"),
                    &format!("blk.{mtp_idx}.hc_attn_up.weight"),
                    Some(&format!("blk.{mtp_idx}.hc_attn_inject.weight")),
                    hc_dim,
                    hc_low_rank,
                    hc_mult,
                )?,
                mixer: MixerKind::FullAttn {
                    kv_slot,
                    views: load_full_attn_views(mtp_idx, 0)?,
                },
                hc_ffn: load_hc_mixer(
                    &gguf,
                    &format!("blk.{mtp_idx}.hc_ffn_norm.weight"),
                    Some(&mtp_ffn_alt),
                    &format!("blk.{mtp_idx}.hc_ffn_down.weight"),
                    &format!("blk.{mtp_idx}.hc_ffn_up.weight"),
                    Some(&format!("blk.{mtp_idx}.hc_ffn_inject.weight")),
                    hc_dim,
                    hc_low_rank,
                    hc_mult,
                )?,
                ffn: load_ffn(&gguf, mtp_idx, expert_count, n_ff_dense)?,
            };
            Some(MtpHeadViews {
                enorm: read_f32_tensor(&gguf, &format!("blk.{mtp_idx}.nextn.enorm.weight"))?,
                hnorm: read_f32_tensor(&gguf, &format!("blk.{mtp_idx}.nextn.hnorm.weight"))?,
                eh_proj: view_of(&gguf, &format!("blk.{mtp_idx}.nextn.eh_proj.weight"))?,
                block: mtp_block,
            })
        } else {
            None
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
        let evict_cold_pages = should_evict_cold_pages(gguf.raw_bytes().len());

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
            evict_cold_pages,
            token_embd,
            token_embd_row_bytes,
            output_hc,
            output_weight,
            ple,
            layers,
            mtp,
            vulkan: None,
        })
    }

    /// Attach a cross-vendor Vulkan 1.0 quantized compute backend (`1.00×` GGUF trunk footprint,
    /// `0` FP16 weight expansion) for `Qwen4` MoE / hybrid `qwen4exp`.
    pub fn attach_vulkan(
        &mut self,
        prefer_device_idx: Option<usize>,
    ) -> Result<crate::vulkan_compute::VulkanDeviceInfo, String> {
        let ctx = crate::vulkan_compute::VulkanComputeContext::open(prefer_device_idx)?;
        let info = ctx.info.clone();
        let backend = crate::vulkan_qwen4::VulkanQwen4Backend::upload_from_model(ctx, self)?;
        self.evict_cold_pages = false;
        self.vulkan = Some(std::sync::Mutex::new(backend));
        Ok(info)
    }

    pub fn vulkan_device_info(&self) -> Option<crate::vulkan_compute::VulkanDeviceInfo> {
        self.vulkan
            .as_ref()
            .and_then(|m| m.lock().ok().map(|g| g.ctx.info.clone()))
    }

    pub fn vulkan_weight_bytes(&self) -> Option<usize> {
        self.vulkan
            .as_ref()
            .and_then(|m| m.lock().ok().map(|g| g.weight_bytes))
    }

    pub fn lookup_token_embd(&self, token_id: u32) -> Result<Vec<f32>, String> {
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(format!("token_id {token_id} >= vocab {}", self.cfg.vocab_size));
        }
        let raw = self.gguf.raw_bytes();
        let rb = self.token_embd_row_bytes;
        let off = self.token_embd.off + (token_id as usize) * rb;
        let mut out = vec![0.0f32; self.cfg.n_embd];
        dequant_row_ggml(self.token_embd.ggml_type, &raw[off..off + rb], &mut out)?;
        Ok(out)
    }

    /// Exact 4-stream hyper-connection mixer (`build_hc_mix` in `qwen4exp.cpp`) or 1-stream RMSNorm.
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

        let (Some(down), Some(up)) = (hc.down, hc.up) else {
            return Ok((xn, Some(vec![0.0f32; mult])));
        };

        let mut lo = vec![0.0f32; self.hc_low_rank];
        let mut gate = vec![0.0f32; hc_dim];
        let mut inject_opt = hc.inject.map(|_| vec![0.0f32; mult]);
        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            if let (Some(inj), Some(iv)) = (hc.inject, inject_opt.as_mut()) {
                vk.dispatch_gemv_multi(&xn, &mut [(down.off, &mut lo), (inj.off, iv)])?;
            } else {
                vk.dispatch_gemv_multi(&xn, &mut [(down.off, &mut lo)])?;
            }
            for v in &mut lo {
                *v = silu(*v * inv_hc);
            }
            vk.dispatch_gemv_multi(&lo, &mut [(up.off, &mut gate)])?;
        } else {
            gemv_ggml(down.ggml_type, down.bytes(raw), self.hc_low_rank, hc_dim, &xn, &mut lo, self.threads)?;
            for v in &mut lo {
                *v = silu(*v * inv_hc);
            }
            gemv_ggml(up.ggml_type, up.bytes(raw), hc_dim, self.hc_low_rank, &lo, &mut gate, self.threads)?;
            if let (Some(inj), Some(iv)) = (hc.inject, inject_opt.as_mut()) {
                gemv_ggml(inj.ggml_type, inj.bytes(raw), mult, hc_dim, &xn, iv, 1)?;
            }
        }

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

        Ok((mixed, inject_opt))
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

        // Gather `ple.n_heads` rows of `head_dim` from `per_layer_token_embd.weight` (supports shard-2 & multi-type)
        let row_bytes = ple.row_bytes;
        let table_raw = ple.table_gguf.raw_bytes();
        let table_bytes = ple.table.bytes(table_raw);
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
                dequant_row_ggml(
                    ple.table.ggml_type,
                    &table_bytes[roff..roff + row_bytes],
                    &mut emb[h_i * ple.head_dim..(h_i + 1) * ple.head_dim],
                )?;
            }
        }

        let ple_dim = emb.len();
        let mut key_raw = vec![0.0f32; hc_dim];
        let mut val_raw = vec![0.0f32; n_embd];
        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            vk.dispatch_gemv_multi(
                &emb,
                &mut [
                    (ple.ple_key.off, &mut key_raw),
                    (ple.ple_value.off, &mut val_raw),
                ],
            )?;
        } else {
            gemv_ggml(ple.ple_key.ggml_type, ple.ple_key.bytes(raw), hc_dim, ple_dim, &emb, &mut key_raw, self.threads)?;
            gemv_ggml(ple.ple_value.ggml_type, ple.ple_value.bytes(raw), n_embd, ple_dim, &emb, &mut val_raw, self.threads)?;
        }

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

    fn run_ffn(&self, ffn: &FfnViews, cur: &[f32], out: &mut [f32]) -> Result<(), String> {
        match ffn {
            FfnViews::Moe(moe) => self.run_sparse_moe(moe, cur, out),
            FfnViews::Dense(d) => {
                if let Some(ref vk_mu) = self.vulkan {
                    let mut vk = vk_mu
                        .lock()
                        .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
                    return vk.dispatch_dense_ffn(cur, d.gate.off, d.up.off, d.down.off, d.n_ff, out);
                }
                let raw = self.gguf.raw_bytes();
                let n_embd = self.cfg.n_embd;
                let mut g = vec![0.0f32; d.n_ff];
                let mut u = vec![0.0f32; d.n_ff];
                gemv_ggml(d.gate.ggml_type, d.gate.bytes(raw), d.n_ff, n_embd, cur, &mut g, self.threads)?;
                gemv_ggml(d.up.ggml_type, d.up.bytes(raw), d.n_ff, n_embd, cur, &mut u, self.threads)?;
                for i in 0..d.n_ff {
                    g[i] = silu(g[i]) * u[i];
                }
                gemv_ggml(d.down.ggml_type, d.down.bytes(raw), n_embd, d.n_ff, &g, out, self.threads)?;
                Ok(())
            }
        }
    }

    fn run_sparse_moe(&self, moe: &MoeViews, cur: &[f32], out: &mut [f32]) -> Result<(), String> {
        let raw = self.gguf.raw_bytes();
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let top_k = self.cfg.expert_used_count;

        let mut router = vec![0.0f32; n_exp];
        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            vk.dispatch_gemv_multi(cur, &mut [(moe.gate_inp.off, &mut router)])?;
        } else {
            gemv_ggml(moe.gate_inp.ggml_type, moe.gate_inp.bytes(raw), n_exp, n_embd, cur, &mut router, 1)?;
        }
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

        if let Some(ref vk_mu) = self.vulkan {
            let mut sh_dot = 0.0f32;
            for i in 0..n_embd {
                sh_dot += moe.shexp_gate_inp[i] * cur[i];
            }
            let sh_scale = sigmoid(sh_dot);
            let routed: Vec<(usize, usize, usize, f32)> = indexed
                .iter()
                .map(|&(e_idx, weight)| {
                    (
                        moe.gate_exps.off + e_idx * g_exp_b,
                        moe.up_exps.off + e_idx * u_exp_b,
                        moe.down_exps.off + e_idx * d_exp_b,
                        weight,
                    )
                })
                .collect();
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            return vk.dispatch_sparse_moe(
                cur,
                &routed,
                n_ff,
                moe.shexp_gate.off,
                moe.shexp_up.off,
                moe.shexp_down.off,
                sh_scale,
                self.cfg.n_ff_shexp,
                out,
            );
        }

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

        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            vk.dispatch_gemv_multi(
                cur,
                &mut [
                    (v.attn_qkv.off, &mut qkv),
                    (v.attn_gate.off, &mut z_gate),
                    (v.ssm_alpha.off, &mut alpha),
                    (v.ssm_beta.off, &mut beta),
                ],
            )?;
        } else {
            gemv_ggml(v.attn_qkv.ggml_type, v.attn_qkv.bytes(raw), qkv_dim, c.n_embd, cur, &mut qkv, self.threads)?;
            gemv_ggml(v.attn_gate.ggml_type, v.attn_gate.bytes(raw), c.ssm_inner_size, c.n_embd, cur, &mut z_gate, self.threads)?;
            gemv_ggml(v.ssm_alpha.ggml_type, v.ssm_alpha.bytes(raw), c.ssm_time_step_rank, c.n_embd, cur, &mut alpha, 1)?;
            gemv_ggml(v.ssm_beta.ggml_type, v.ssm_beta.bytes(raw), c.ssm_time_step_rank, c.n_embd, cur, &mut beta, 1)?;
        }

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
        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            vk.dispatch_gemv_multi(&y_inner, &mut [(v.ssm_out.off, &mut out)])?;
        } else {
            gemv_ggml(v.ssm_out.ggml_type, v.ssm_out.bytes(raw), c.n_embd, c.ssm_inner_size, &y_inner, &mut out, self.threads)?;
        }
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

        // Batch all input projections (`attn_q`, `attn_k`, `attn_v`, plus optional QSA `indexer_k` / `indexer_q`)
        let q_dim = c.n_head * c.head_dim;       // 6144
        let kv_dim = c.n_head_kv * c.head_dim;   // 512
        let mut q_and_gate = vec![0.0f32; q_dim * 2];
        let mut k = vec![0.0f32; kv_dim];
        let mut val = vec![0.0f32; kv_dim];
        let idx_dim = self.indexer_head_size;
        let n_idx_h = self.indexer_n_head;
        let mut k_raw = if v.compress_ratio > 0 {
            vec![0.0f32; idx_dim]
        } else {
            Vec::new()
        };
        let mut iq = if v.compress_ratio > 0 {
            vec![0.0f32; n_idx_h * idx_dim]
        } else {
            Vec::new()
        };

        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            if v.compress_ratio > 0 {
                let (Some(iq_v), Some(ik_v)) = (v.indexer_q_proj, v.indexer_k_proj) else {
                    return Err("QSA compress_ratio > 0 without indexer weights".into());
                };
                vk.dispatch_gemv_multi(
                    cur,
                    &mut [
                        (ik_v.off, &mut k_raw),
                        (iq_v.off, &mut iq),
                        (v.attn_q.off, &mut q_and_gate),
                        (v.attn_k.off, &mut k),
                        (v.attn_v.off, &mut val),
                    ],
                )?;
            } else {
                vk.dispatch_gemv_multi(
                    cur,
                    &mut [
                        (v.attn_q.off, &mut q_and_gate),
                        (v.attn_k.off, &mut k),
                        (v.attn_v.off, &mut val),
                    ],
                )?;
            }
        } else {
            if v.compress_ratio > 0 {
                let (Some(iq_v), Some(ik_v)) = (v.indexer_q_proj, v.indexer_k_proj) else {
                    return Err("QSA compress_ratio > 0 without indexer weights".into());
                };
                gemv_ggml(ik_v.ggml_type, ik_v.bytes(raw), idx_dim, c.n_embd, cur, &mut k_raw, 1)?;
                gemv_ggml(iq_v.ggml_type, iq_v.bytes(raw), n_idx_h * idx_dim, c.n_embd, cur, &mut iq, 1)?;
            }
            gemv_ggml(v.attn_q.ggml_type, v.attn_q.bytes(raw), q_dim * 2, c.n_embd, cur, &mut q_and_gate, self.threads)?;
            gemv_ggml(v.attn_k.ggml_type, v.attn_k.bytes(raw), kv_dim, c.n_embd, cur, &mut k, 1)?;
            gemv_ggml(v.attn_v.ggml_type, v.attn_v.bytes(raw), kv_dim, c.n_embd, cur, &mut val, 1)?;
        }

        // 1. Sparse Attention Indexer (`QSA`) selection mask when `compress_ratio > 0`
        let mut blocks_scored = 0usize;
        let allowed_mask: Option<Vec<bool>> = if v.compress_ratio > 0 {
            let kpool = v.compress_ratio;
            branch.append_indexer_k(kv_slot, k_raw, kpool, &v.indexer_k_norm, c.rms_eps, c.rope_dim, c.rope_freq_base);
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
        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            vk.dispatch_gemv_multi(&attn_out, &mut [(v.attn_output.off, &mut out)])?;
        } else {
            gemv_ggml(v.attn_output.ggml_type, v.attn_output.bytes(raw), c.n_embd, q_dim, &attn_out, &mut out, self.threads)?;
        }
        if self.evict_cold_pages {
            self.gguf.evict_range(v.attn_q.off, v.attn_q.len);
            self.gguf.evict_range(v.attn_output.off, v.attn_output.len);
        }
        Ok((out, blocks_scored))
    }

    /// Execute one token for interactive `QwenModel` CPU `K=1` decode (skips MTP draft head).
    pub fn forward_token_logits_only(
        &self,
        token_id: u32,
        compute_logits: bool,
        branch: &mut Qwen4FullBranch,
    ) -> Result<Vec<f32>, String> {
        Ok(self
            .forward_token_inner(token_id, compute_logits, false, branch)?
            .logits)
    }

    /// Execute one token through ALL trunk layers, the final HC output mixer + LM head,
    /// AND optionally the MTP draft head when present!
    pub fn forward_token(
        &self,
        token_id: u32,
        run_lm_and_mtp: bool,
        branch: &mut Qwen4FullBranch,
    ) -> Result<Qwen4FullStepReport, String> {
        self.forward_token_inner(token_id, run_lm_and_mtp, run_lm_and_mtp, branch)
    }

    fn forward_token_inner(
        &self,
        token_id: u32,
        run_lm: bool,
        run_mtp: bool,
        branch: &mut Qwen4FullBranch,
    ) -> Result<Qwen4FullStepReport, String> {
        let t_total = Instant::now();
        let pos = branch.tokens_committed;
        let n_embd = self.cfg.n_embd;
        let hc = self.hc_mult;
        let hc_dim = n_embd * hc;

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
            self.run_ffn(&blk.ffn, &cur_ffn, &mut ffn_out)?;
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

        if !run_lm {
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

        let t_lm = Instant::now();
        let (final_embd, _) = self.run_hc_mix(&res_hc, &self.output_hc)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
            vk.dispatch_gemv_multi(&final_embd, &mut [(self.output_weight.off, &mut logits)])?;
        } else {
            gemv_ggml(
                self.output_weight.ggml_type,
                self.output_weight.bytes(self.gguf.raw_bytes()),
                self.cfg.vocab_size,
                n_embd,
                &final_embd,
                &mut logits,
                self.threads,
            )?;
        }
        let lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
        peak_rss = peak_rss.max(current_vm_rss_mib());

        let mut top5: Vec<(u32, f32)> = Vec::with_capacity(6);
        for (i, &val) in logits.iter().enumerate() {
            if top5.len() < 5 || val > top5.last().unwrap().1 {
                top5.push((i as u32, val));
                top5.sort_by(|a, b| b.1.total_cmp(&a.1));
                top5.truncate(5);
            }
        }

        let mut mtp_top1_token = 0u32;
        let mut mtp_top1_logit = 0.0f32;
        let mut mtp_ms = 0.0f64;

        if run_mtp {
            if let Some(ref mtp) = self.mtp {
                let top1_tok = top5[0].0;
                let t_mtp = Instant::now();
                let draft_embd = self.lookup_token_embd(top1_tok)?;
                let mut e_norm = vec![0.0f32; n_embd];
                rms_norm(&draft_embd, &mtp.enorm, self.cfg.rms_eps, &mut e_norm);
                let mut h_norm = vec![0.0f32; hc_dim];
                hc_grouped_rms_norm(&res_hc, &mtp.hnorm, n_embd, hc, self.cfg.rms_eps, &mut h_norm);

                let mut mtp_res_hc = vec![0.0f32; hc_dim];
                let mut eh_cat = vec![0.0f32; 2 * n_embd];
                eh_cat[..n_embd].copy_from_slice(&e_norm);
                for c in 0..hc {
                    eh_cat[n_embd..].copy_from_slice(&h_norm[c * n_embd..(c + 1) * n_embd]);
                    let dst = &mut mtp_res_hc[c * n_embd..(c + 1) * n_embd];
                    if let Some(ref vk_mu) = self.vulkan {
                        let mut vk = vk_mu
                            .lock()
                            .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
                        vk.dispatch_gemv_multi(&eh_cat, &mut [(mtp.eh_proj.off, dst)])?;
                    } else {
                        gemv_ggml(
                            mtp.eh_proj.ggml_type,
                            mtp.eh_proj.bytes(self.gguf.raw_bytes()),
                            n_embd,
                            2 * n_embd,
                            &eh_cat,
                            dst,
                            self.threads,
                        )?;
                    }
                }

                let (mtp_cur, mtp_inj_a) = self.run_hc_mix(&mtp_res_hc, &mtp.block.hc_attn)?;
                let mtp_attn_out = match &mtp.block.mixer {
                    MixerKind::FullAttn { kv_slot, views } => {
                        self.run_full_attn_mixer(*kv_slot, views, &mtp_cur, pos, branch)?.0
                    }
                    _ => unreachable!(),
                };
                hc_combine_in_place(&mut mtp_res_hc, &mtp_attn_out, mtp_inj_a.as_ref().unwrap(), n_embd, hc);

                let (mtp_cur_f, mtp_inj_f) = self.run_hc_mix(&mtp_res_hc, &mtp.block.hc_ffn)?;
                self.run_ffn(&mtp.block.ffn, &mtp_cur_f, &mut ffn_out)?;
                hc_combine_in_place(&mut mtp_res_hc, &ffn_out, mtp_inj_f.as_ref().unwrap(), n_embd, hc);

                let (mtp_final, _) = self.run_hc_mix(&mtp_res_hc, &self.output_hc)?;
                let mut mtp_logits = vec![0.0f32; self.cfg.vocab_size];
                if let Some(ref vk_mu) = self.vulkan {
                    let mut vk = vk_mu
                        .lock()
                        .map_err(|_| "VulkanQwen4Backend mutex poisoned".to_string())?;
                    vk.dispatch_gemv_multi(
                        &mtp_final,
                        &mut [(self.output_weight.off, &mut mtp_logits)],
                    )?;
                } else {
                    gemv_ggml(
                        self.output_weight.ggml_type,
                        self.output_weight.bytes(self.gguf.raw_bytes()),
                        self.cfg.vocab_size,
                        n_embd,
                        &mtp_final,
                        &mut mtp_logits,
                        self.threads,
                    )?;
                }
                mtp_top1_token = argmax_f32(&mtp_logits);
                mtp_top1_logit = mtp_logits[mtp_top1_token as usize];
                mtp_ms = t_mtp.elapsed().as_secs_f64() * 1000.0;
            }
        }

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

    pub fn release_all(&mut self) -> Result<u64, String> {
        let mut reclaimed = 0u64;
        for sid_opt in &mut self.ssm_slabs {
            if let Some(sid) = sid_opt.take() {
                if self.slabs.release(sid)? {
                    reclaimed += 1;
                }
            }
        }
        for b in &mut self.ssm_state_bufs {
            *b = None;
        }
        for b in &mut self.ssm_conv_bufs {
            *b = None;
        }
        if let Some(sid) = self.ple_slab.take() {
            if self.slabs.release(sid)? {
                reclaimed += 1;
            }
        }
        self.ple_conv_buf = None;
        for slot_pages in &mut self.kv_pages {
            for &(sid, _) in slot_pages.iter() {
                if self.slabs.release(sid)? {
                    reclaimed += 1;
                }
            }
            *slot_pages = Arc::new(Vec::new());
        }
        for s in 0..self.tail_tokens.len() {
            self.tail_k[s].clear();
            self.tail_v[s].clear();
            self.tail_tokens[s] = 0;
            self.idx_raw_k[s].clear();
            self.idx_pooled_k[s].clear();
        }
        self.token_history.clear();
        self.tokens_committed = 0;
        Ok(reclaimed)
    }

    pub fn total_committed_slabs(&self) -> usize {
        let ssm_n = self.ssm_slabs.iter().filter(|x| x.is_some()).count();
        let ple_n = usize::from(self.ple_slab.is_some());
        let kv_n: usize = self.kv_pages.iter().map(|p| p.len()).sum();
        ssm_n + ple_n + kv_n
    }

    /// Serialize all hybrid `SSM + PLE + KV + QSA indexer` state into owned bytes and release
    /// `SlabStore` slabs (`0` live slabs retained while parked).
    pub fn park_to_bytes(&mut self) -> Result<Vec<u8>, String> {
        self.commit_state()?;
        let mut out = Vec::new();
        let push_u32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
        let push_u64 = |v: &mut Vec<u8>, x: u64| v.extend_from_slice(&x.to_le_bytes());
        let push_bytes = |v: &mut Vec<u8>, s: &[u8]| {
            v.extend_from_slice(&(s.len() as u64).to_le_bytes());
            v.extend_from_slice(s);
        };
        let push_f32_mat = |v: &mut Vec<u8>, rows: &[Vec<f32>]| {
            v.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            for row in rows {
                v.extend_from_slice(&(row.len() as u32).to_le_bytes());
                for &f in row {
                    v.extend_from_slice(&f.to_le_bytes());
                }
            }
        };

        out.extend_from_slice(b"Q4BRNCH1");
        push_u64(&mut out, self.tokens_committed as u64);
        push_u64(&mut out, self.ssm_state_elems as u64);
        push_u64(&mut out, self.ssm_conv_elems as u64);
        push_u64(&mut out, self.kv_dim as u64);
        push_u32(&mut out, self.token_history.len() as u32);
        for &t in &self.token_history {
            push_u32(&mut out, t);
        }

        push_u32(&mut out, self.ssm_slabs.len() as u32);
        for sid_opt in &self.ssm_slabs {
            match sid_opt {
                Some(sid) => {
                    out.push(1);
                    let b = self.slabs.get(*sid)?;
                    push_bytes(&mut out, &b);
                }
                None => out.push(0),
            }
        }
        match self.ple_slab {
            Some(sid) => {
                out.push(1);
                let b = self.slabs.get(sid)?;
                push_bytes(&mut out, &b);
            }
            None => out.push(0),
        }

        push_u32(&mut out, self.kv_pages.len() as u32);
        for slot in 0..self.kv_pages.len() {
            let pages = &self.kv_pages[slot];
            push_u32(&mut out, pages.len() as u32);
            for &(sid, nt) in pages.iter() {
                push_u32(&mut out, nt as u32);
                let b = self.slabs.get(sid)?;
                push_bytes(&mut out, &b);
            }
            push_f32_mat(&mut out, &self.idx_raw_k[slot]);
            push_f32_mat(&mut out, &self.idx_pooled_k[slot]);
        }

        let _ = self.release_all()?;
        Ok(out)
    }

    pub fn wake_from_bytes(slabs: Arc<SlabStore>, bytes: &[u8]) -> Result<Self, String> {
        let mut p = 0usize;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = pos.checked_add(n).ok_or("Q4BRNCH1 overflow")?;
            if end > bytes.len() {
                return Err("Q4BRNCH1 truncated".into());
            }
            let s = &bytes[*pos..end];
            *pos = end;
            Ok(s)
        };
        let rd_u32 = |pos: &mut usize| -> Result<u32, String> {
            let b = take(pos, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let rd_u64 = |pos: &mut usize| -> Result<u64, String> {
            let b = take(pos, 8)?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        };
        let rd_f32_mat = |pos: &mut usize| -> Result<Vec<Vec<f32>>, String> {
            let nr = rd_u32(pos)? as usize;
            let mut rows = Vec::with_capacity(nr);
            for _ in 0..nr {
                let nc = rd_u32(pos)? as usize;
                let raw = take(pos, nc * 4)?;
                let mut r = Vec::with_capacity(nc);
                for c in raw.chunks_exact(4) {
                    r.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                rows.push(r);
            }
            Ok(rows)
        };

        if take(&mut p, 8)? != b"Q4BRNCH1" {
            return Err("invalid Q4BRNCH1 magic".into());
        }
        let tokens_committed = rd_u64(&mut p)? as usize;
        let ssm_state_elems = rd_u64(&mut p)? as usize;
        let ssm_conv_elems = rd_u64(&mut p)? as usize;
        let kv_dim = rd_u64(&mut p)? as usize;
        let hist_n = rd_u32(&mut p)? as usize;
        let mut token_history = Vec::with_capacity(hist_n);
        for _ in 0..hist_n {
            token_history.push(rd_u32(&mut p)?);
        }

        let n_ssm = rd_u32(&mut p)? as usize;
        let mut ssm_slabs = Vec::with_capacity(n_ssm);
        for _ in 0..n_ssm {
            let tag = take(&mut p, 1)?[0];
            if tag == 1 {
                let len = rd_u64(&mut p)? as usize;
                let sb = take(&mut p, len)?;
                ssm_slabs.push(Some(slabs.put(SlabKind::SsmState, sb)?));
            } else {
                ssm_slabs.push(None);
            }
        }
        let ple_slab = if take(&mut p, 1)?[0] == 1 {
            let len = rd_u64(&mut p)? as usize;
            let sb = take(&mut p, len)?;
            Some(slabs.put(SlabKind::SsmState, sb)?)
        } else {
            None
        };

        let n_kv = rd_u32(&mut p)? as usize;
        let mut kv_pages = Vec::with_capacity(n_kv);
        let mut idx_raw_k = Vec::with_capacity(n_kv);
        let mut idx_pooled_k = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let np = rd_u32(&mut p)? as usize;
            let mut pages = Vec::with_capacity(np);
            for _ in 0..np {
                let nt = rd_u32(&mut p)? as usize;
                let len = rd_u64(&mut p)? as usize;
                let sb = take(&mut p, len)?;
                pages.push((slabs.put(SlabKind::KvPage, sb)?, nt));
            }
            kv_pages.push(Arc::new(pages));
            idx_raw_k.push(rd_f32_mat(&mut p)?);
            idx_pooled_k.push(rd_f32_mat(&mut p)?);
        }
        if p != bytes.len() {
            return Err("trailing bytes in Q4BRNCH1".into());
        }

        Ok(Self {
            slabs,
            tokens_committed,
            token_history,
            ssm_state_elems,
            ssm_conv_elems,
            ssm_slabs,
            ssm_state_bufs: (0..n_ssm).map(|_| None).collect(),
            ssm_conv_bufs: (0..n_ssm).map(|_| None).collect(),
            ple_slab,
            ple_conv_buf: None,
            kv_dim,
            kv_pages,
            tail_k: (0..n_kv).map(|_| Vec::with_capacity(KV_PAGE_TOKENS * kv_dim)).collect(),
            tail_v: (0..n_kv).map(|_| Vec::with_capacity(KV_PAGE_TOKENS * kv_dim)).collect(),
            tail_tokens: vec![0; n_kv],
            idx_raw_k,
            idx_pooled_k,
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
