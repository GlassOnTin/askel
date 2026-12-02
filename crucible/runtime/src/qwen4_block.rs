//! Real zero-copy `mmap` execution of `Qwen3.8-Flash-Next` (`qwen4exp`, `106 GiB` GGUF)
//! hybrid SSM (`blk.0`), full-attention KV (`blk.3`), `512`-expert `Q4_K`/`Q5_1` MoE,
//! and `MTP` draft head (`blk.48`) blocks with O(1) Copy-on-Write Hybrid `SSM+KV` state trees.
//!
//! Touches ONLY the pages of `token_embd`, `blk.0`, `blk.3`, and `blk.48` inside the `106 GiB`
//! `mmap`, keeping RSS well below `1 GiB` (comfortably inside a `16 GiB` cgroup cap).

use std::sync::Arc;
use std::time::Instant;

use crate::gguf::{GgmlType, GgufFile, GgufValue};
use crate::quant_k::{gemv_ggml, gemv_ggml_scalar, row_byte_stride};
use crate::qwen_engine::f16_to_f32;
use crate::slab::{SlabId, SlabKind, SlabStore};

const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub name: String,
    pub block_count: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f64,
    pub rms_eps: f32,
    pub vocab_size: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub nextn_predict_layers: usize,
}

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

struct MoeViews {
    gate_inp: TensorView,        // [2560, 512] F32
    gate_exps: TensorView,       // [2560, 640, 512] Q4_K
    up_exps: TensorView,         // [2560, 640, 512] Q4_K
    down_exps: TensorView,       // [640, 2560, 512] Q5_1 or Q8_0
    shexp_gate_inp: Vec<f32>,    // [2560] F32
    shexp_gate: TensorView,      // [2560, 640] Q8_0 or Q4_K
    shexp_up: TensorView,        // [2560, 640] Q8_0 or Q4_K
    shexp_down: TensorView,      // [640, 2560] Q8_0
}

struct SsmLayerViews {
    attn_norm: Vec<f32>,         // first 2560 of hc_attn_norm [10240]
    ffn_norm: Vec<f32>,          // first 2560 of hc_ffn_norm [10240]
    attn_qkv: TensorView,        // [2560, 10240] Q8_0
    attn_gate: TensorView,       // [2560, 6144] Q8_0
    ssm_conv1d: Vec<f32>,        // [4, 10240] F32
    ssm_a: Vec<f32>,             // [48] F32
    ssm_dt_bias: Vec<f32>,       // [48] F32
    ssm_alpha: TensorView,       // [2560, 48] F32
    ssm_beta: TensorView,        // [2560, 48] F32
    ssm_norm: Vec<f32>,          // [128] F32
    ssm_out: TensorView,         // [6144, 2560] Q8_0
    moe: MoeViews,
}

struct FullAttnLayerViews {
    attn_norm: Vec<f32>,         // first 2560 of hc_attn_norm [10240]
    ffn_norm: Vec<f32>,          // first 2560 of hc_ffn_norm [10240]
    attn_q: TensorView,          // [2560, 12288] Q8_0 or Q4_K (Q + gate)
    attn_k: TensorView,          // [2560, 512] Q8_0 or Q4_K
    attn_v: TensorView,          // [2560, 512] Q8_0 or Q6_K
    attn_q_norm: Vec<f32>,       // [256] F32
    attn_k_norm: Vec<f32>,       // [256] F32
    attn_output: TensorView,     // [6144, 2560] Q8_0 or Q4_K
    indexer_q_proj: TensorView,  // [2560, 512] BF16
    moe: MoeViews,
}

struct MtpLayerViews {
    enorm: Vec<f32>,             // [2560] F32
    hnorm: Vec<f32>,             // first 2560 of [10240] F32
    eh_proj: TensorView,         // [5120, 2560] Q4_K
    attn_layer: FullAttnLayerViews,
}

/// Bench result for a real `Qwen3.8-Flash-Next` tensor slice comparing AVX-512 vs scalar.
#[derive(Debug, Clone)]
pub struct QuantSliceBench {
    pub tensor_name: String,
    pub ggml_type: GgmlType,
    pub n_rows: usize,
    pub n_cols: usize,
    pub avx512_us: f64,
    pub scalar_us: f64,
    pub speedup: f64,
    pub max_abs_diff: f32,
}

/// Output summary from one token step through real `blk.0 (SSM) -> blk.3 (KV) -> blk.48 (MTP)`.
#[derive(Debug, Clone)]
pub struct Qwen4StepOutput {
    pub blk0_hidden: Vec<f32>,
    pub blk3_hidden: Vec<f32>,
    pub blk48_mtp_hidden: Vec<f32>,
    pub blk0_selected_experts: Vec<(usize, f32)>,
    pub blk3_selected_experts: Vec<(usize, f32)>,
    pub blk48_selected_experts: Vec<(usize, f32)>,
    pub blk0_ms: f64,
    pub blk3_ms: f64,
    pub blk48_ms: f64,
}

/// Zero-copy `mmap`-backed selective block executor for `Qwen3.8-Flash-Next` (`106 GiB`).
pub struct Qwen4BlockEngine {
    pub gguf: Arc<GgufFile>,
    pub cfg: Qwen4Config,
    pub threads: usize,
    token_embd: TensorView,
    blk0_ssm: SsmLayerViews,
    blk3_attn: FullAttnLayerViews,
    blk48_mtp: MtpLayerViews,
}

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

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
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

fn l2_normalize_in_place(v: &mut [f32], eps: f32) {
    let mut ss = 0.0f64;
    for &x in v.iter() {
        ss += (x as f64) * (x as f64);
    }
    let inv = (1.0f64 / (ss + eps as f64).sqrt()) as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Partial NeoX RoPE over the first `rope_dim` dimensions of each `head_dim` head.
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

fn load_moe_views(gguf: &GgufFile, blk: usize) -> Result<MoeViews, String> {
    let (_, shexp_gi_bytes) = gguf.tensor_bytes(&format!("blk.{blk}.ffn_gate_inp_shexp.weight"))?;
    Ok(MoeViews {
        gate_inp: view_of(gguf, &format!("blk.{blk}.ffn_gate_inp.weight"))?,
        gate_exps: view_of(gguf, &format!("blk.{blk}.ffn_gate_exps.weight"))?,
        up_exps: view_of(gguf, &format!("blk.{blk}.ffn_up_exps.weight"))?,
        down_exps: view_of(gguf, &format!("blk.{blk}.ffn_down_exps.weight"))?,
        shexp_gate_inp: read_f32_vec(shexp_gi_bytes),
        shexp_gate: view_of(gguf, &format!("blk.{blk}.ffn_gate_shexp.weight"))?,
        shexp_up: view_of(gguf, &format!("blk.{blk}.ffn_up_shexp.weight"))?,
        shexp_down: view_of(gguf, &format!("blk.{blk}.ffn_down_shexp.weight"))?,
    })
}

fn load_full_attn_views(gguf: &GgufFile, blk: usize, n_embd: usize) -> Result<FullAttnLayerViews, String> {
    let (_, an_b) = gguf.tensor_bytes(&format!("blk.{blk}.hc_attn_norm.weight"))?;
    let (_, fn_b) = gguf.tensor_bytes(&format!("blk.{blk}.hc_ffn_norm.weight"))?;
    let (_, qn_b) = gguf.tensor_bytes(&format!("blk.{blk}.attn_q_norm.weight"))?;
    let (_, kn_b) = gguf.tensor_bytes(&format!("blk.{blk}.attn_k_norm.weight"))?;
    let mut attn_norm = read_f32_vec(an_b);
    attn_norm.truncate(n_embd);
    let mut ffn_norm = read_f32_vec(fn_b);
    ffn_norm.truncate(n_embd);

    Ok(FullAttnLayerViews {
        attn_norm,
        ffn_norm,
        attn_q: view_of(gguf, &format!("blk.{blk}.attn_q.weight"))?,
        attn_k: view_of(gguf, &format!("blk.{blk}.attn_k.weight"))?,
        attn_v: view_of(gguf, &format!("blk.{blk}.attn_v.weight"))?,
        attn_q_norm: read_f32_vec(qn_b),
        attn_k_norm: read_f32_vec(kn_b),
        attn_output: view_of(gguf, &format!("blk.{blk}.attn_output.weight"))?,
        indexer_q_proj: view_of(gguf, &format!("blk.{blk}.indexer.q_proj.weight"))?,
        moe: load_moe_views(gguf, blk)?,
    })
}

impl Qwen4BlockEngine {
    /// Open `Qwen3.8-Flash-Next` (`qwen4exp`) zero-copy without faulting the 106 GiB weight body.
    pub fn from_gguf(gguf: Arc<GgufFile>, threads: usize) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or("missing general.architecture")?;
        if arch != "qwen4exp" {
            return Err(format!(
                "Qwen4BlockEngine expects architecture 'qwen4exp', got '{arch}'"
            ));
        }
        let get_u = |k: &str, default: Option<usize>| -> Result<usize, String> {
            match gguf
                .metadata
                .get(&format!("qwen4exp.{k}"))
                .and_then(GgufValue::as_u64)
            {
                Some(v) => Ok(v as usize),
                None => default.ok_or_else(|| format!("missing metadata qwen4exp.{k}")),
            }
        };
        let n_embd = get_u("embedding_length", None)?;
        let n_head = get_u("attention.head_count", None)?;
        let n_head_kv = get_u("attention.head_count_kv", None)?;
        let head_dim = get_u("attention.key_length", Some(256))?;
        let rope_dim = get_u("rope.dimension_count", Some(64))?;
        let block_count = get_u("block_count", None)?;
        let expert_count = get_u("expert_count", Some(512))?;
        let expert_used_count = get_u("expert_used_count", Some(10))?;
        let n_ff_exp = get_u("expert_feed_forward_length", Some(640))?;
        let n_ff_shexp = get_u("expert_shared_feed_forward_length", Some(640))?;
        let ssm_conv_kernel = get_u("ssm.conv_kernel", Some(4))?;
        let ssm_state_size = get_u("ssm.state_size", Some(128))?;
        let ssm_group_count = get_u("ssm.group_count", Some(16))?;
        let ssm_time_step_rank = get_u("ssm.time_step_rank", Some(48))?;
        let ssm_inner_size = get_u("ssm.inner_size", Some(6144))?;
        let nextn_predict_layers = get_u("nextn_predict_layers", Some(1))?;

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

        let (embd_info, _) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = *embd_info.dims.get(1).ok_or("token_embd missing vocab dim")? as usize;
        let token_embd = view_of(&gguf, "token_embd.weight")?;

        // Load blk.0 (Hybrid SSM + 512-expert MoE)
        let (_, an0) = gguf.tensor_bytes("blk.0.hc_attn_norm.weight")?;
        let (_, fn0) = gguf.tensor_bytes("blk.0.hc_ffn_norm.weight")?;
        let (_, conv0) = gguf.tensor_bytes("blk.0.ssm_conv1d.weight")?;
        let (_, a0) = gguf.tensor_bytes("blk.0.ssm_a")?;
        let (_, dt0) = gguf.tensor_bytes("blk.0.ssm_dt.bias")?;
        let (_, sn0) = gguf.tensor_bytes("blk.0.ssm_norm.weight")?;
        let mut attn_norm_0 = read_f32_vec(an0);
        attn_norm_0.truncate(n_embd);
        let mut ffn_norm_0 = read_f32_vec(fn0);
        ffn_norm_0.truncate(n_embd);

        let blk0_ssm = SsmLayerViews {
            attn_norm: attn_norm_0,
            ffn_norm: ffn_norm_0,
            attn_qkv: view_of(&gguf, "blk.0.attn_qkv.weight")?,
            attn_gate: view_of(&gguf, "blk.0.attn_gate.weight")?,
            ssm_conv1d: read_f32_vec(conv0),
            ssm_a: read_f32_vec(a0),
            ssm_dt_bias: read_f32_vec(dt0),
            ssm_alpha: view_of(&gguf, "blk.0.ssm_alpha.weight")?,
            ssm_beta: view_of(&gguf, "blk.0.ssm_beta.weight")?,
            ssm_norm: read_f32_vec(sn0),
            ssm_out: view_of(&gguf, "blk.0.ssm_out.weight")?,
            moe: load_moe_views(&gguf, 0)?,
        };

        // Load blk.3 (Full-Attention KV + 512-expert MoE)
        let blk3_attn = load_full_attn_views(&gguf, 3, n_embd)?;

        // Load blk.48 (MTP Draft Head)
        let (_, enorm_b) = gguf.tensor_bytes("blk.48.nextn.enorm.weight")?;
        let (_, hnorm_b) = gguf.tensor_bytes("blk.48.nextn.hnorm.weight")?;
        let mut hnorm = read_f32_vec(hnorm_b);
        hnorm.truncate(n_embd);
        let blk48_mtp = MtpLayerViews {
            enorm: read_f32_vec(enorm_b),
            hnorm,
            eh_proj: view_of(&gguf, "blk.48.nextn.eh_proj.weight")?,
            attn_layer: load_full_attn_views(&gguf, 48, n_embd)?,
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
            threads: threads.max(1),
            token_embd,
            blk0_ssm,
            blk3_attn,
            blk48_mtp,
        })
    }

    /// Benchmark single-thread `AVX-512` vs scalar parity & speedup on ACTUAL `Qwen3.8-Flash-Next`
    /// weight slices (`Q4_K` expert gate, `Q5_1` expert down, `Q6_K` MTP `attn_v`, `BF16` indexer).
    pub fn bench_real_quant_kernels(&self) -> Result<Vec<QuantSliceBench>, String> {
        let raw = self.gguf.raw_bytes();
        let mut results = Vec::new();

        let specs: Vec<(&str, TensorView, usize, usize, usize)> = vec![
            (
                "blk.0.ffn_gate_exps[exp=0]",
                self.blk0_ssm.moe.gate_exps,
                self.cfg.n_ff_exp,
                self.cfg.n_embd,
                0,
            ),
            (
                "blk.0.ffn_down_exps[exp=0]",
                self.blk0_ssm.moe.down_exps,
                self.cfg.n_embd,
                self.cfg.n_ff_exp,
                0,
            ),
            (
                "blk.48.attn_v.weight",
                self.blk48_mtp.attn_layer.attn_v,
                self.cfg.n_head_kv * self.cfg.head_dim,
                self.cfg.n_embd,
                0,
            ),
            (
                "blk.3.indexer.q_proj.weight",
                self.blk3_attn.indexer_q_proj,
                512,
                self.cfg.n_embd,
                0,
            ),
        ];

        for (label, tv, n_rows, n_cols, expert_idx) in specs {
            let row_bytes = row_byte_stride(tv.ggml_type, n_cols)?;
            let mat_bytes = n_rows * row_bytes;
            let full = tv.bytes(raw);
            let slice = &full[expert_idx * mat_bytes..(expert_idx + 1) * mat_bytes];
            let mut x = vec![0.0f32; n_cols];
            for (i, v) in x.iter_mut().enumerate() {
                *v = (((i * 23 + 7) % 101) as f32 - 50.0) * 0.015;
            }
            let mut out_sc = vec![0.0f32; n_rows];
            let mut out_av = vec![0.0f32; n_rows];

            // Warmup (faults only this slice's pages)
            gemv_ggml_scalar(tv.ggml_type, slice, n_rows, n_cols, &x, &mut out_sc)?;
            gemv_ggml(tv.ggml_type, slice, n_rows, n_cols, &x, &mut out_av, 1)?;

            let iters = 25usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                gemv_ggml_scalar(tv.ggml_type, slice, n_rows, n_cols, &x, &mut out_sc)?;
            }
            let sc_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                gemv_ggml(tv.ggml_type, slice, n_rows, n_cols, &x, &mut out_av, 1)?;
            }
            let av_us = t1.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

            let mut max_diff = 0.0f32;
            for (&a, &b) in out_av.iter().zip(out_sc.iter()) {
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            results.push(QuantSliceBench {
                tensor_name: label.to_string(),
                ggml_type: tv.ggml_type,
                n_rows,
                n_cols,
                avx512_us: av_us,
                scalar_us: sc_us,
                speedup: sc_us / av_us.max(0.01),
                max_abs_diff: max_diff,
            });
        }
        Ok(results)
    }

    pub fn lookup_token_embd(&self, token_id: u32) -> Result<Vec<f32>, String> {
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(format!(
                "token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            ));
        }
        let raw = self.gguf.raw_bytes();
        let row_bytes = (self.cfg.n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let off = self.token_embd.off + (token_id as usize) * row_bytes;
        let mut out = vec![0.0f32; self.cfg.n_embd];
        dequant_q8_0_row(&raw[off..off + row_bytes], &mut out);
        Ok(out)
    }

    fn run_sparse_moe(
        &self,
        moe: &MoeViews,
        xn: &[f32],
        top_k: usize,
        out: &mut [f32],
    ) -> Result<Vec<(usize, f32)>, String> {
        let raw = self.gguf.raw_bytes();
        let n_embd = self.cfg.n_embd;
        let n_exp = self.cfg.expert_count;
        let n_ff = self.cfg.n_ff_exp;
        let k = top_k.clamp(1, n_exp);

        // 1. Router logits over all 512 experts (F32 GEMV)
        let mut router_logits = vec![0.0f32; n_exp];
        gemv_ggml(
            moe.gate_inp.ggml_type,
            moe.gate_inp.bytes(raw),
            n_exp,
            n_embd,
            xn,
            &mut router_logits,
            1,
        )?;
        // Softmax over 512 experts
        let mut mx = f32::NEG_INFINITY;
        for &v in &router_logits {
            if v > mx {
                mx = v;
            }
        }
        let mut sum_e = 0.0f32;
        for v in &mut router_logits {
            let e = (*v - mx).exp();
            *v = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e;
        for v in &mut router_logits {
            *v *= inv_s;
        }

        // Top-K selection + renormalization
        let mut indexed: Vec<(usize, f32)> = router_logits.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        indexed.truncate(k);
        let top_sum: f32 = indexed.iter().map(|(_, w)| *w).sum();
        if top_sum > 0.0 {
            for (_, w) in &mut indexed {
                *w /= top_sum;
            }
        }

        // 2. Execute ONLY the selected Top-K experts directly from zero-copy mmap
        let gate_exp_bytes = n_ff * row_byte_stride(moe.gate_exps.ggml_type, n_embd)?;
        let up_exp_bytes = n_ff * row_byte_stride(moe.up_exps.ggml_type, n_embd)?;
        let down_exp_bytes = n_embd * row_byte_stride(moe.down_exps.ggml_type, n_ff)?;
        let gate_all = moe.gate_exps.bytes(raw);
        let up_all = moe.up_exps.bytes(raw);
        let down_all = moe.down_exps.bytes(raw);

        out.fill(0.0);
        let mut g_buf = vec![0.0f32; n_ff];
        let mut u_buf = vec![0.0f32; n_ff];
        let mut d_buf = vec![0.0f32; n_embd];

        for &(e_idx, weight) in &indexed {
            let g_slice = &gate_all[e_idx * gate_exp_bytes..(e_idx + 1) * gate_exp_bytes];
            let u_slice = &up_all[e_idx * up_exp_bytes..(e_idx + 1) * up_exp_bytes];
            let d_slice = &down_all[e_idx * down_exp_bytes..(e_idx + 1) * down_exp_bytes];

            gemv_ggml(
                moe.gate_exps.ggml_type,
                g_slice,
                n_ff,
                n_embd,
                xn,
                &mut g_buf,
                self.threads,
            )?;
            gemv_ggml(
                moe.up_exps.ggml_type,
                u_slice,
                n_ff,
                n_embd,
                xn,
                &mut u_buf,
                self.threads,
            )?;
            for i in 0..n_ff {
                g_buf[i] = silu(g_buf[i]) * u_buf[i];
            }
            gemv_ggml(
                moe.down_exps.ggml_type,
                d_slice,
                n_embd,
                n_ff,
                &g_buf,
                &mut d_buf,
                self.threads,
            )?;
            for i in 0..n_embd {
                out[i] += weight * d_buf[i];
            }
        }

        // 3. Shared expert with scalar sigmoid gate
        let mut sh_gate_scalar = 0.0f32;
        for i in 0..n_embd {
            sh_gate_scalar += moe.shexp_gate_inp[i] * xn[i];
        }
        let sh_scale = sigmoid(sh_gate_scalar);
        let n_sh = self.cfg.n_ff_shexp;
        let mut sg = vec![0.0f32; n_sh];
        let mut su = vec![0.0f32; n_sh];
        gemv_ggml(
            moe.shexp_gate.ggml_type,
            moe.shexp_gate.bytes(raw),
            n_sh,
            n_embd,
            xn,
            &mut sg,
            self.threads,
        )?;
        gemv_ggml(
            moe.shexp_up.ggml_type,
            moe.shexp_up.bytes(raw),
            n_sh,
            n_embd,
            xn,
            &mut su,
            self.threads,
        )?;
        for i in 0..n_sh {
            sg[i] = silu(sg[i]) * su[i];
        }
        gemv_ggml(
            moe.shexp_down.ggml_type,
            moe.shexp_down.bytes(raw),
            n_embd,
            n_sh,
            &sg,
            &mut d_buf,
            self.threads,
        )?;
        for i in 0..n_embd {
            out[i] += sh_scale * d_buf[i];
        }

        Ok(indexed)
    }

    /// Execute real `blk.0` Hybrid Linear-Recurrent SSM (Gated DeltaNet) + `512`-expert MoE.
    fn forward_blk0_ssm(
        &self,
        x_in: &[f32],
        top_k: usize,
        branch: &mut Qwen4HybridBranch,
    ) -> Result<(Vec<f32>, Vec<(usize, f32)>), String> {
        let raw = self.gguf.raw_bytes();
        let c = &self.cfg;
        let l = &self.blk0_ssm;
        let mut x = x_in.to_vec();
        let mut xn = vec![0.0f32; c.n_embd];
        rms_norm(&x, &l.attn_norm, c.rms_eps, &mut xn);

        // 1. QKV (10240) + output gate (6144) + alpha/beta (48)
        let qkv_dim = 2 * c.ssm_group_count * c.ssm_state_size + c.ssm_inner_size; // 2048+2048+6144 = 10240
        let mut qkv = vec![0.0f32; qkv_dim];
        let mut out_gate = vec![0.0f32; c.ssm_inner_size];
        let mut alpha = vec![0.0f32; c.ssm_time_step_rank];
        let mut beta = vec![0.0f32; c.ssm_time_step_rank];

        gemv_ggml(l.attn_qkv.ggml_type, l.attn_qkv.bytes(raw), qkv_dim, c.n_embd, &xn, &mut qkv, self.threads)?;
        gemv_ggml(l.attn_gate.ggml_type, l.attn_gate.bytes(raw), c.ssm_inner_size, c.n_embd, &xn, &mut out_gate, self.threads)?;
        gemv_ggml(l.ssm_alpha.ggml_type, l.ssm_alpha.bytes(raw), c.ssm_time_step_rank, c.n_embd, &xn, &mut alpha, 1)?;
        gemv_ggml(l.ssm_beta.ggml_type, l.ssm_beta.bytes(raw), c.ssm_time_step_rank, c.n_embd, &xn, &mut beta, 1)?;

        // 2. Hydrate branch's CoW SSM state lazily before mutating
        branch.ensure_ssm_mutable()?;
        let conv_k = c.ssm_conv_kernel; // 4
        let conv_buf = branch.ssm_conv_buf.as_mut().unwrap();
        // Shift history left by 1 slot and insert newest qkv
        conv_buf.copy_within(qkv_dim..conv_k * qkv_dim, 0);
        conv_buf[(conv_k - 1) * qkv_dim..conv_k * qkv_dim].copy_from_slice(&qkv);

        // Depthwise causal conv1d [4, 10240] + SiLU
        let mut conv_out = vec![0.0f32; qkv_dim];
        for ch in 0..qkv_dim {
            let mut acc = 0.0f32;
            for k in 0..conv_k {
                // GGUF dims=[4, 10240]: ne[0]=4 is contiguous kernel dim per channel
                acc += l.ssm_conv1d[ch * conv_k + k] * conv_buf[k * qkv_dim + ch];
            }
            conv_out[ch] = silu(acc);
        }

        let qk_dim = c.ssm_group_count * c.ssm_state_size; // 2048
        let (q_raw, rest) = conv_out.split_at_mut(qk_dim);
        let (k_raw, v_raw) = rest.split_at_mut(qk_dim);

        // Per-group L2 normalization on Q and K (16 groups × 128)
        for g in 0..c.ssm_group_count {
            let s = g * c.ssm_state_size;
            l2_normalize_in_place(&mut q_raw[s..s + c.ssm_state_size], c.rms_eps);
            l2_normalize_in_place(&mut k_raw[s..s + c.ssm_state_size], c.rms_eps);
        }

        // 3. Linear-recurrent Gated DeltaNet state update across all 48 heads (48 × 128 × 128)
        let ssm_state = branch.ssm_state_buf.as_mut().unwrap();
        let d_st = c.ssm_state_size; // 128
        let mut y_inner = vec![0.0f32; c.ssm_inner_size];
        let mut pred = vec![0.0f32; d_st];
        let mut yh = vec![0.0f32; d_st];
        let mut yh_norm = vec![0.0f32; d_st];

        for h in 0..c.ssm_time_step_rank {
            let grp = h % c.ssm_group_count;
            let qh = &q_raw[grp * d_st..(grp + 1) * d_st];
            let kh = &k_raw[grp * d_st..(grp + 1) * d_st];
            let vh = &v_raw[h * d_st..(h + 1) * d_st];

            let decay = (-(l.ssm_a[h].exp()) * softplus(alpha[h] + l.ssm_dt_bias[h])).exp();
            let lr = sigmoid(beta[h]);
            let mat = &mut ssm_state[h * d_st * d_st..(h + 1) * d_st * d_st];

            // S *= decay; pred = S @ k_h
            for r in 0..d_st {
                let row = &mut mat[r * d_st..(r + 1) * d_st];
                let mut acc = 0.0f32;
                for col in 0..d_st {
                    let nv = row[col] * decay;
                    row[col] = nv;
                    acc += nv * kh[col];
                }
                pred[r] = acc;
            }
            // S += outer(lr * (v_h - pred), k_h); y_h = S @ q_h
            for r in 0..d_st {
                let delta_r = lr * (vh[r] - pred[r]);
                let row = &mut mat[r * d_st..(r + 1) * d_st];
                let mut acc = 0.0f32;
                for col in 0..d_st {
                    let nv = row[col] + delta_r * kh[col];
                    row[col] = nv;
                    acc += nv * qh[col];
                }
                yh[r] = acc;
            }
            rms_norm(&yh, &l.ssm_norm, c.rms_eps, &mut yh_norm);
            let g_base = h * d_st;
            for r in 0..d_st {
                y_inner[g_base + r] = yh_norm[r] * silu(out_gate[g_base + r]);
            }
        }

        // 4. SSM output projection (6144 -> 2560) + residual
        let mut proj = vec![0.0f32; c.n_embd];
        gemv_ggml(l.ssm_out.ggml_type, l.ssm_out.bytes(raw), c.n_embd, c.ssm_inner_size, &y_inner, &mut proj, self.threads)?;
        for i in 0..c.n_embd {
            x[i] += proj[i];
        }

        // 5. 512-expert sparse MoE + shared expert
        rms_norm(&x, &l.ffn_norm, c.rms_eps, &mut xn);
        let experts = self.run_sparse_moe(&l.moe, &xn, top_k, &mut proj)?;
        for i in 0..c.n_embd {
            x[i] += proj[i];
        }
        Ok((x, experts))
    }

    /// Execute real full-attention KV layer (`blk.3` or `blk.48`) + `512`-expert MoE.
    fn forward_full_attn(
        &self,
        l: &FullAttnLayerViews,
        kv_slot: usize,
        x_in: &[f32],
        pos: usize,
        top_k: usize,
        branch: &mut Qwen4HybridBranch,
    ) -> Result<(Vec<f32>, Vec<(usize, f32)>), String> {
        let raw = self.gguf.raw_bytes();
        let c = &self.cfg;
        let mut x = x_in.to_vec();
        let mut xn = vec![0.0f32; c.n_embd];
        rms_norm(&x, &l.attn_norm, c.rms_eps, &mut xn);

        let q_dim = c.n_head * c.head_dim;       // 24 * 256 = 6144
        let kv_dim = c.n_head_kv * c.head_dim;   // 2 * 256 = 512
        let mut q_and_gate = vec![0.0f32; q_dim * 2]; // 12288
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];

        gemv_ggml(l.attn_q.ggml_type, l.attn_q.bytes(raw), q_dim * 2, c.n_embd, &xn, &mut q_and_gate, self.threads)?;
        gemv_ggml(l.attn_k.ggml_type, l.attn_k.bytes(raw), kv_dim, c.n_embd, &xn, &mut k, 1)?;
        gemv_ggml(l.attn_v.ggml_type, l.attn_v.bytes(raw), kv_dim, c.n_embd, &xn, &mut v, 1)?;

        // Split [Q, G] per head (each head has 256 Q + 256 gate), apply Q/K RMSNorm
        let mut q = vec![0.0f32; q_dim];
        let mut gate = vec![0.0f32; q_dim];
        let mut tmp = vec![0.0f32; c.head_dim];
        for h in 0..c.n_head {
            let src = h * 2 * c.head_dim;
            rms_norm(&q_and_gate[src..src + c.head_dim], &l.attn_q_norm, c.rms_eps, &mut tmp);
            q[h * c.head_dim..(h + 1) * c.head_dim].copy_from_slice(&tmp);
            gate[h * c.head_dim..(h + 1) * c.head_dim]
                .copy_from_slice(&q_and_gate[src + c.head_dim..src + 2 * c.head_dim]);
        }
        for h in 0..c.n_head_kv {
            let base = h * c.head_dim;
            rms_norm(&k[base..base + c.head_dim], &l.attn_k_norm, c.rms_eps, &mut tmp);
            k[base..base + c.head_dim].copy_from_slice(&tmp);
        }

        apply_partial_rope_neox(&mut q, c.n_head, c.head_dim, c.rope_dim, pos, c.rope_freq_base);
        apply_partial_rope_neox(&mut k, c.n_head_kv, c.head_dim, c.rope_dim, pos, c.rope_freq_base);

        // Append K, V directly into CoW SlabStore KV cache
        branch.append_kv(kv_slot, &k, &v)?;

        // Causal GQA (24 Q heads / 2 KV heads) reading committed slabs + tail
        let mut attn_out = vec![0.0f32; q_dim];
        let mut scores = vec![0.0f32; pos + 1];
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        branch.compute_gqa(
            kv_slot,
            &q,
            c.n_head,
            c.n_head / c.n_head_kv,
            c.head_dim,
            scale,
            &mut scores,
            &mut attn_out,
        )?;

        for i in 0..q_dim {
            attn_out[i] *= sigmoid(gate[i]);
        }

        let mut proj = vec![0.0f32; c.n_embd];
        gemv_ggml(l.attn_output.ggml_type, l.attn_output.bytes(raw), c.n_embd, q_dim, &attn_out, &mut proj, self.threads)?;
        for i in 0..c.n_embd {
            x[i] += proj[i];
        }

        rms_norm(&x, &l.ffn_norm, c.rms_eps, &mut xn);
        let experts = self.run_sparse_moe(&l.moe, &xn, top_k, &mut proj)?;
        for i in 0..c.n_embd {
            x[i] += proj[i];
        }
        Ok((x, experts))
    }

    /// Execute one token through real `token_embd -> blk.0 (SSM) -> blk.3 (KV) -> blk.48 (MTP)`.
    pub fn step_token(
        &self,
        token_id: u32,
        next_draft_token_id: u32,
        top_k: usize,
        branch: &mut Qwen4HybridBranch,
    ) -> Result<Qwen4StepOutput, String> {
        let pos = branch.tokens_committed;
        let embd = self.lookup_token_embd(token_id)?;

        let t0 = Instant::now();
        let (h0, exp0) = self.forward_blk0_ssm(&embd, top_k, branch)?;
        let blk0_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let (h3, exp3) = self.forward_full_attn(&self.blk3_attn, 0, &h0, pos, top_k, branch)?;
        let blk3_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // MTP Draft Head (`blk.48`): fuse `nextn.enorm(next_embd)` || `nextn.hnorm(h3)` -> `eh_proj` (`Q4_K`)
        let t2 = Instant::now();
        let next_embd = self.lookup_token_embd(next_draft_token_id)?;
        let mut e_norm = vec![0.0f32; self.cfg.n_embd];
        let mut h_norm = vec![0.0f32; self.cfg.n_embd];
        rms_norm(&next_embd, &self.blk48_mtp.enorm, self.cfg.rms_eps, &mut e_norm);
        rms_norm(&h3, &self.blk48_mtp.hnorm, self.cfg.rms_eps, &mut h_norm);
        let mut eh_cat = Vec::with_capacity(self.cfg.n_embd * 2);
        eh_cat.extend_from_slice(&e_norm);
        eh_cat.extend_from_slice(&h_norm);
        let mut mtp_in = vec![0.0f32; self.cfg.n_embd];
        gemv_ggml(
            self.blk48_mtp.eh_proj.ggml_type,
            self.blk48_mtp.eh_proj.bytes(self.gguf.raw_bytes()),
            self.cfg.n_embd,
            self.cfg.n_embd * 2,
            &eh_cat,
            &mut mtp_in,
            self.threads,
        )?;
        let (h48, exp48) = self.forward_full_attn(
            &self.blk48_mtp.attn_layer,
            1,
            &mtp_in,
            pos,
            top_k,
            branch,
        )?;
        let blk48_ms = t2.elapsed().as_secs_f64() * 1000.0;

        branch.tokens_committed += 1;

        Ok(Qwen4StepOutput {
            blk0_hidden: h0,
            blk3_hidden: h3,
            blk48_mtp_hidden: h48,
            blk0_selected_experts: exp0,
            blk3_selected_experts: exp3,
            blk48_selected_experts: exp48,
            blk0_ms,
            blk3_ms,
            blk48_ms,
        })
    }
}

// ===========================================================================
// O(1) Copy-on-Write Hybrid SSM + KV Branch backed directly by SlabStore
// ===========================================================================

const QWEN4_KV_PAGE_TOKENS: usize = 16;

/// Real Copy-on-Write Hybrid `SSM + KV` branch for `Qwen3.8-Flash-Next` (`blk.0` SSM state +
/// `blk.3` & `blk.48` KV pages) stored as content-addressed `SlabStore` slabs.
pub struct Qwen4HybridBranch {
    pub slabs: Arc<SlabStore>,
    pub tokens_committed: usize,
    ssm_state_elems: usize, // 48 * 128 * 128 = 786,432 f32 (3.0 MiB)
    ssm_conv_elems: usize,  // 4 * 10240 = 40,960 f32 (160 KiB)
    /// Committed immutable SSM state slab (`None` until first `commit_state()`).
    pub ssm_slab: Option<SlabId>,
    /// Lazy CoW working buffers (`None` right after `commit_state()` or `fork()` -> O(1) fork!).
    ssm_state_buf: Option<Vec<f32>>,
    ssm_conv_buf: Option<Vec<f32>>,
    /// Per-KV-layer (`0 = blk.3`, `1 = blk.48`) committed immutable KV page slabs.
    kv_dim: usize,
    pub kv_pages: [Arc<Vec<(SlabId, usize)>>; 2],
    tail_k: [Vec<f32>; 2],
    tail_v: [Vec<f32>; 2],
    tail_tokens: [usize; 2],
}

impl Qwen4HybridBranch {
    pub fn new(slabs: Arc<SlabStore>, cfg: &Qwen4Config) -> Self {
        let ssm_state_elems = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        let qkv_dim = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size;
        let ssm_conv_elems = cfg.ssm_conv_kernel * qkv_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        Self {
            slabs,
            tokens_committed: 0,
            ssm_state_elems,
            ssm_conv_elems,
            ssm_slab: None,
            ssm_state_buf: Some(vec![0.0f32; ssm_state_elems]),
            ssm_conv_buf: Some(vec![0.0f32; ssm_conv_elems]),
            kv_dim,
            kv_pages: [Arc::new(Vec::new()), Arc::new(Vec::new())],
            tail_k: [
                Vec::with_capacity(QWEN4_KV_PAGE_TOKENS * kv_dim),
                Vec::with_capacity(QWEN4_KV_PAGE_TOKENS * kv_dim),
            ],
            tail_v: [
                Vec::with_capacity(QWEN4_KV_PAGE_TOKENS * kv_dim),
                Vec::with_capacity(QWEN4_KV_PAGE_TOKENS * kv_dim),
            ],
            tail_tokens: [0, 0],
        }
    }

    fn ensure_ssm_mutable(&mut self) -> Result<(), String> {
        if self.ssm_state_buf.is_some() && self.ssm_conv_buf.is_some() {
            return Ok(());
        }
        let mut st = vec![0.0f32; self.ssm_state_elems];
        let mut cv = vec![0.0f32; self.ssm_conv_elems];
        if let Some(sid) = self.ssm_slab {
            let st_bytes = self.ssm_state_elems * 4;
            let cv_bytes = self.ssm_conv_elems * 4;
            self.slabs.with_slab_bytes(sid, |bytes| {
                if bytes.len() != st_bytes + cv_bytes {
                    return Err(format!(
                        "SSM slab size mismatch: {} != {}",
                        bytes.len(),
                        st_bytes + cv_bytes
                    ));
                }
                for (i, dst) in st.iter_mut().enumerate() {
                    *dst = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                }
                for (i, dst) in cv.iter_mut().enumerate() {
                    let off = st_bytes + i * 4;
                    *dst = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                }
                Ok(())
            })??;
        }
        self.ssm_state_buf = Some(st);
        self.ssm_conv_buf = Some(cv);
        Ok(())
    }

    fn append_kv(&mut self, slot: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        self.tail_k[slot].extend_from_slice(k);
        self.tail_v[slot].extend_from_slice(v);
        self.tail_tokens[slot] += 1;
        if self.tail_tokens[slot] == QWEN4_KV_PAGE_TOKENS {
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

    /// Seal `blk.0` SSM state + `blk.3`/`blk.48` KV tails into immutable content-addressed slabs
    /// inside `SlabStore` so subsequent `fork()` calls are strictly O(1) with `0` extra slabs!
    pub fn commit_state(&mut self) -> Result<(), String> {
        if let (Some(st), Some(cv)) = (self.ssm_state_buf.take(), self.ssm_conv_buf.take()) {
            let mut buf = Vec::with_capacity((st.len() + cv.len()) * 4);
            for &f in &st {
                buf.extend_from_slice(&f.to_le_bytes());
            }
            for &f in &cv {
                buf.extend_from_slice(&f.to_le_bytes());
            }
            let new_sid = self.slabs.put(SlabKind::SsmState, &buf)?;
            if let Some(old_sid) = self.ssm_slab.replace(new_sid) {
                let _ = self.slabs.release(old_sid);
            }
        }
        self.flush_kv_tail(0)?;
        self.flush_kv_tail(1)?;
        Ok(())
    }

    /// O(1) Copy-on-Write Hybrid `SSM + KV` fork: shares the committed `3.16 MiB` `blk.0` SSM
    /// slab and all `blk.3`/`blk.48` KV page slabs via refcount retain (`0` bytes copied!).
    pub fn fork(&mut self) -> Result<Self, String> {
        self.commit_state()?;
        if let Some(sid) = self.ssm_slab {
            self.slabs.retain(sid)?;
        }
        for slot in 0..2 {
            for &(sid, _) in self.kv_pages[slot].iter() {
                self.slabs.retain(sid)?;
            }
        }
        Ok(Self {
            slabs: Arc::clone(&self.slabs),
            tokens_committed: self.tokens_committed,
            ssm_state_elems: self.ssm_state_elems,
            ssm_conv_elems: self.ssm_conv_elems,
            ssm_slab: self.ssm_slab,
            ssm_state_buf: None,
            ssm_conv_buf: None,
            kv_dim: self.kv_dim,
            kv_pages: [Arc::clone(&self.kv_pages[0]), Arc::clone(&self.kv_pages[1])],
            tail_k: [
                Vec::with_capacity(QWEN4_KV_PAGE_TOKENS * self.kv_dim),
                Vec::with_capacity(QWEN4_KV_PAGE_TOKENS * self.kv_dim),
            ],
            tail_v: [
                Vec::with_capacity(QWEN4_KV_PAGE_TOKENS * self.kv_dim),
                Vec::with_capacity(QWEN4_KV_PAGE_TOKENS * self.kv_dim),
            ],
            tail_tokens: [0, 0],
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
                        let off = k_base + (t * kv_dim + kv_h * head_dim) * 4;
                        let mut dot = 0.0f32;
                        for j in 0..head_dim {
                            let kv = f32::from_le_bytes(
                                bytes[off + j * 4..off + j * 4 + 4].try_into().unwrap(),
                            );
                            dot += qh[j] * kv;
                        }
                        scores[pos_cur + t] = dot * scale;
                    }
                })?;
                pos_cur += p_toks;
            }
            for t in 0..tail_n {
                let base = t * kv_dim + kv_h * head_dim;
                let kh = &self.tail_k[slot][base..base + head_dim];
                let mut dot = 0.0f32;
                for j in 0..head_dim {
                    dot += qh[j] * kh[j];
                }
                scores[pos_cur + t] = dot * scale;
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
                let e = (*sc - mx).exp();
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
                let base = t * kv_dim + kv_h * head_dim;
                let vh = &self.tail_v[slot][base..base + head_dim];
                for j in 0..head_dim {
                    out_h[j] += w * vh[j];
                }
            }
        }
        Ok(())
    }

    pub fn ssm_slab_bytes(&self) -> usize {
        (self.ssm_state_elems + self.ssm_conv_elems) * 4
    }
}

pub fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Read current process resident set size (`VmRSS`) in MiB from `/proc/self/status`.
pub fn current_vm_rss_mib() -> f64 {
    let Ok(txt) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<f64>() {
                    return kb / 1024.0;
                }
            }
        }
    }
    0.0
}
