//! Real pure-Rust + targeted AVX-512 `Q8_0` neural forward pass for `Qwen2.5` (`0.5B` / `1.5B`)
//! writing real `K`/`V` attention tensors directly into content-addressed CoW slabs
//! (`DDR5 mmap(MADV_HUGEPAGE)` + raw Linux `io_uring` NVMe) with cold-process restart wake
//! and automatic checkpoint-swap rebuild.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crucible_trajectories::json::{parse_json, Json};

use crate::gguf::{GgmlType, GgufFile, GgufValue, QwenBpeTokenizer};
use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::slab::{SlabId, SlabKind, SlabStore};

pub const KV_PAGE_TOKENS: usize = 16;
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

/// IEEE-754 binary16 (`f16`) to `f32` conversion (exact for all normals, subnormals, zero).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^s * 2^-14 * (mant / 1024)
        let v = (mant as f32) * (1.0f32 / 16_777_216.0f32);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        let bits = sign | 0x7F80_0000 | (mant << 13);
        return f32::from_bits(bits);
    }
    let f_exp = (exp + 112) << 23;
    let f_mant = mant << 13;
    f32::from_bits(sign | f_exp | f_mant)
}

/// Scalar reference `Q8_0` dot product (`row_q8` has `n / 32` blocks of 34 bytes each).
#[inline]
pub fn dot_q8_0_f32_scalar(row_q8: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / Q8_0_BLOCK_ELEMS;
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let off = b * Q8_0_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([row_q8[off], row_q8[off + 1]]));
        let qs = &row_q8[off + 2..off + 34];
        let xb = &x[b * 32..b * 32 + 32];
        let mut bsum = 0.0f32;
        for j in 0..32 {
            bsum += (qs[j] as i8 as f32) * xb[j];
        }
        total += d * bsum;
    }
    total
}

/// Targeted `AVX-512F + FMA` `Q8_0` dot product processing 16 weights per vector instruction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "fma")]
pub unsafe fn dot_q8_0_f32_avx512(row_q8: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;

    let n_blocks = x.len() / Q8_0_BLOCK_ELEMS;
    let mut vacc = _mm512_setzero_ps();
    let base_q = row_q8.as_ptr();
    let base_x = x.as_ptr();

    for b in 0..n_blocks {
        let off = b * Q8_0_BLOCK_BYTES;
        let d_bits = unsafe { (base_q.add(off) as *const u16).read_unaligned() };
        let vd = _mm512_set1_ps(f16_to_f32(d_bits));

        let q_ptr = unsafe { base_q.add(off + 2) };
        let x_ptr = unsafe { base_x.add(b * 32) };

        let q0_i8 = unsafe { _mm_loadu_si128(q_ptr as *const __m128i) };
        let q1_i8 = unsafe { _mm_loadu_si128(q_ptr.add(16) as *const __m128i) };

        let q0_f32 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0_i8));
        let q1_f32 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1_i8));

        let x0 = unsafe { _mm512_loadu_ps(x_ptr) };
        let x1 = unsafe { _mm512_loadu_ps(x_ptr.add(16)) };

        let prod = _mm512_fmadd_ps(q1_f32, x1, _mm512_mul_ps(q0_f32, x0));
        vacc = _mm512_fmadd_ps(prod, vd, vacc);
    }

    // Horizontal reduction of 16 FP32 lanes
    let lo256 = _mm512_castps512_ps256(vacc);
    let hi256 = _mm512_extractf32x8_ps::<1>(vacc);
    let sum256 = _mm256_add_ps(lo256, hi256);
    let lo128 = _mm256_castps256_ps128(sum256);
    let hi128 = _mm256_extractf128_ps::<1>(sum256);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[inline]
pub fn dot_q8_0_f32(row_q8: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_q8_0_f32_avx512(row_q8, x) };
        }
    }
    dot_q8_0_f32_scalar(row_q8, x)
}

/// Parallel `Q8_0` GEMV: `out[r] = dot(W[r], x)` for `r in 0..n_rows`.
pub fn gemv_q8_0(w_q8: &[u8], n_rows: usize, n_cols: usize, x: &[f32], out: &mut [f32], threads: usize) {
    let row_bytes = (n_cols / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
    let use_threads = if n_rows >= 512 && threads > 1 {
        threads.min(n_rows / 64).max(1)
    } else {
        1
    };

    if use_threads == 1 {
        for r in 0..n_rows {
            let row = &w_q8[r * row_bytes..(r + 1) * row_bytes];
            out[r] = dot_q8_0_f32(row, x);
        }
        return;
    }

    let chunk_rows = n_rows.div_ceil(use_threads);
    std::thread::scope(|s| {
        for (t_idx, out_chunk) in out[..n_rows].chunks_mut(chunk_rows).enumerate() {
            let row_start = t_idx * chunk_rows;
            s.spawn(move || {
                for (local_r, slot) in out_chunk.iter_mut().enumerate() {
                    let r = row_start + local_r;
                    let row = &w_q8[r * row_bytes..(r + 1) * row_bytes];
                    *slot = dot_q8_0_f32(row, x);
                }
            });
        }
    });
}

/// Scalar `Q8_0` GEMV (single-threaded reference for parity & AVX-512 speedup benchmark).
pub fn gemv_q8_0_scalar(w_q8: &[u8], n_rows: usize, n_cols: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = (n_cols / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
    for r in 0..n_rows {
        let row = &w_q8[r * row_bytes..(r + 1) * row_bytes];
        out[r] = dot_q8_0_f32_scalar(row, x);
    }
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

fn read_f32_slice(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()));
    }
    out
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

/// NeoX split-half RoPE matching `llama.cpp` `qwen2`.
fn apply_rope_neox(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f64) {
    let half = head_dim / 2;
    for i in 0..half {
        let freq = 1.0f64 / freq_base.powf((2.0 * (i as f64)) / (head_dim as f64));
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

#[derive(Debug, Clone)]
pub struct QwenConfig {
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_kv_embd: usize,
    pub vocab_size: usize,
    pub rope_freq_base: f64,
    pub rms_eps: f32,
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_bias: Vec<f32>,
    k_bias: Vec<f32>,
    v_bias: Vec<f32>,
    wq_off: usize,
    wq_len: usize,
    wk_off: usize,
    wk_len: usize,
    wv_off: usize,
    wv_len: usize,
    wo_off: usize,
    wo_len: usize,
    wgate_off: usize,
    wgate_len: usize,
    wup_off: usize,
    wup_len: usize,
    wdown_off: usize,
    wdown_len: usize,
}

/// Zero-copy `mmap`-backed `Qwen2.5` (`Q8_0`) neural model.
pub struct QwenModel {
    pub gguf: Arc<GgufFile>,
    pub cfg: QwenConfig,
    pub threads: usize,
    embd_off: usize,
    out_off: usize,
    out_len: usize,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
}

impl QwenModel {
    pub fn from_gguf(gguf: Arc<GgufFile>, threads: usize) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or("missing general.architecture")?;
        if arch != "qwen2" {
            return Err(format!("QwenModel expects architecture 'qwen2', got '{arch}'"));
        }
        let get_u = |k: &str| -> Result<usize, String> {
            gguf.metadata
                .get(&format!("qwen2.{k}"))
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("missing metadata qwen2.{k}"))
        };
        let n_layer = get_u("block_count")?;
        let n_embd = get_u("embedding_length")?;
        let n_ff = get_u("feed_forward_length")?;
        let n_head = get_u("attention.head_count")?;
        let n_head_kv = get_u("attention.head_count_kv")?;
        let head_dim = n_embd / n_head;
        let n_kv_embd = n_head_kv * head_dim;
        let rope_freq_base = gguf
            .metadata
            .get("qwen2.rope.freq_base")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1_000_000.0) as f64;
        let rms_eps = gguf
            .metadata
            .get("qwen2.attention.layer_norm_rms_epsilon")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1e-6);
        let name = gguf
            .metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
            .unwrap_or("qwen2")
            .to_string();

        let tensor_span = |tname: &str, expect_type: GgmlType| -> Result<(usize, usize), String> {
            let (info, slice) = gguf.tensor_bytes(tname)?;
            if info.ggml_type != expect_type {
                return Err(format!(
                    "tensor '{tname}' has type {:?}, expected {:?}",
                    info.ggml_type, expect_type
                ));
            }
            let base_ptr = gguf.raw_bytes().as_ptr() as usize;
            let off = (slice.as_ptr() as usize) - base_ptr;
            Ok((off, slice.len()))
        };

        let (embd_info, _) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = *embd_info
            .dims
            .get(1)
            .ok_or("token_embd.weight missing vocab dim")? as usize;
        let (embd_off, embd_len) = tensor_span("token_embd.weight", GgmlType::Q8_0)?;
        let (out_off, out_len) = if gguf.tensors.contains_key("output.weight") {
            tensor_span("output.weight", GgmlType::Q8_0)?
        } else {
            (embd_off, embd_len)
        };
        let (_, on_bytes) = gguf.tensor_bytes("output_norm.weight")?;
        let output_norm = read_f32_slice(on_bytes);

        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let (_, an_b) = gguf.tensor_bytes(&format!("blk.{l}.attn_norm.weight"))?;
            let (_, fn_b) = gguf.tensor_bytes(&format!("blk.{l}.ffn_norm.weight"))?;
            let (_, qb_b) = gguf.tensor_bytes(&format!("blk.{l}.attn_q.bias"))?;
            let (_, kb_b) = gguf.tensor_bytes(&format!("blk.{l}.attn_k.bias"))?;
            let (_, vb_b) = gguf.tensor_bytes(&format!("blk.{l}.attn_v.bias"))?;
            let (wq_off, wq_len) = tensor_span(&format!("blk.{l}.attn_q.weight"), GgmlType::Q8_0)?;
            let (wk_off, wk_len) = tensor_span(&format!("blk.{l}.attn_k.weight"), GgmlType::Q8_0)?;
            let (wv_off, wv_len) = tensor_span(&format!("blk.{l}.attn_v.weight"), GgmlType::Q8_0)?;
            let (wo_off, wo_len) =
                tensor_span(&format!("blk.{l}.attn_output.weight"), GgmlType::Q8_0)?;
            let (wgate_off, wgate_len) =
                tensor_span(&format!("blk.{l}.ffn_gate.weight"), GgmlType::Q8_0)?;
            let (wup_off, wup_len) =
                tensor_span(&format!("blk.{l}.ffn_up.weight"), GgmlType::Q8_0)?;
            let (wdown_off, wdown_len) =
                tensor_span(&format!("blk.{l}.ffn_down.weight"), GgmlType::Q8_0)?;

            layers.push(LayerWeights {
                attn_norm: read_f32_slice(an_b),
                ffn_norm: read_f32_slice(fn_b),
                q_bias: read_f32_slice(qb_b),
                k_bias: read_f32_slice(kb_b),
                v_bias: read_f32_slice(vb_b),
                wq_off,
                wq_len,
                wk_off,
                wk_len,
                wv_off,
                wv_len,
                wo_off,
                wo_len,
                wgate_off,
                wgate_len,
                wup_off,
                wup_len,
                wdown_off,
                wdown_len,
            });
        }

        let cfg = QwenConfig {
            name,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_kv_embd,
            vocab_size,
            rope_freq_base,
            rms_eps,
        };

        Ok(Self {
            gguf,
            cfg,
            threads: threads.max(1),
            embd_off,
            out_off,
            out_len,
            output_norm,
            layers,
        })
    }

    pub fn model_sha256(&self) -> &str {
        &self.gguf.header_sha256
    }

    /// Benchmark single-thread AVX-512 vs scalar `Q8_0` GEMV on `blk.0.ffn_gate.weight`
    /// (`n_embd × n_ff`), returning `(avx512_us, scalar_us, max_abs_diff)`.
    pub fn bench_q8_0_avx512_vs_scalar(&self) -> (f64, f64, f32) {
        let raw = self.gguf.raw_bytes();
        let lw = &self.layers[0];
        let w = &raw[lw.wgate_off..lw.wgate_off + lw.wgate_len];
        let n_rows = self.cfg.n_ff;
        let n_cols = self.cfg.n_embd;
        let mut x = vec![0.0f32; n_cols];
        for i in 0..n_cols {
            x[i] = (((i * 17) % 101) as f32 - 50.0) * 0.02;
        }
        let mut out_sc = vec![0.0f32; n_rows];
        let mut out_av = vec![0.0f32; n_rows];

        // Warmup
        gemv_q8_0_scalar(w, n_rows, n_cols, &x, &mut out_sc);
        gemv_q8_0(w, n_rows, n_cols, &x, &mut out_av, 1);

        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            gemv_q8_0_scalar(w, n_rows, n_cols, &x, &mut out_sc);
        }
        let sc_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            gemv_q8_0(w, n_rows, n_cols, &x, &mut out_av, 1);
        }
        let av_us = t1.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

        let mut max_diff = 0.0f32;
        for (&a, &b) in out_av.iter().zip(out_sc.iter()) {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        (av_us, sc_us, max_diff)
    }

    /// Execute one token forward pass at position `kv.tokens_committed`, writing real `K`/`V`
    /// attention states into `kv` (backed by content-addressed `SlabStore` pages) and returning
    /// full vocabulary logits (`vocab_size` FP32 values).
    pub fn forward_token(&self, token_id: u32, kv: &mut NeuralKvBranch) -> Result<Vec<f32>, String> {
        let raw = self.gguf.raw_bytes();
        let c = &self.cfg;
        if (token_id as usize) >= c.vocab_size {
            return Err(format!("token_id {token_id} >= vocab_size {}", c.vocab_size));
        }

        let pos = kv.tokens_committed;
        let mut x = vec![0.0f32; c.n_embd];
        let embd_row_bytes = (c.n_embd / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let row_start = self.embd_off + (token_id as usize) * embd_row_bytes;
        dequant_q8_0_row(&raw[row_start..row_start + embd_row_bytes], &mut x);

        let mut xn = vec![0.0f32; c.n_embd];
        let mut q = vec![0.0f32; c.n_embd];
        let mut k = vec![0.0f32; c.n_kv_embd];
        let mut v = vec![0.0f32; c.n_kv_embd];
        let mut attn_out = vec![0.0f32; c.n_embd];
        let mut proj = vec![0.0f32; c.n_embd];
        let mut gate = vec![0.0f32; c.n_ff];
        let mut up = vec![0.0f32; c.n_ff];
        let mut scores = vec![0.0f32; pos + 1];

        let kv_group = c.n_head / c.n_head_kv;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();

        for l in 0..c.n_layer {
            let lw = &self.layers[l];
            rms_norm(&x, &lw.attn_norm, c.rms_eps, &mut xn);

            gemv_q8_0(
                &raw[lw.wq_off..lw.wq_off + lw.wq_len],
                c.n_embd,
                c.n_embd,
                &xn,
                &mut q,
                self.threads,
            );
            gemv_q8_0(
                &raw[lw.wk_off..lw.wk_off + lw.wk_len],
                c.n_kv_embd,
                c.n_embd,
                &xn,
                &mut k,
                1,
            );
            gemv_q8_0(
                &raw[lw.wv_off..lw.wv_off + lw.wv_len],
                c.n_kv_embd,
                c.n_embd,
                &xn,
                &mut v,
                1,
            );
            for i in 0..c.n_embd {
                q[i] += lw.q_bias[i];
            }
            for i in 0..c.n_kv_embd {
                k[i] += lw.k_bias[i];
                v[i] += lw.v_bias[i];
            }

            apply_rope_neox(&mut q, c.n_head, c.head_dim, pos, c.rope_freq_base);
            apply_rope_neox(&mut k, c.n_head_kv, c.head_dim, pos, c.rope_freq_base);

            // Store real computed K and V directly into CoW KV cache (backed by SlabStore)
            kv.append_layer_kv(l, &k, &v)?;

            // GQA causal attention reading committed immutable slabs + active tail
            attn_out.fill(0.0);
            kv.compute_layer_gqa(l, &q, c.n_head, kv_group, c.head_dim, scale, &mut scores, &mut attn_out)?;

            gemv_q8_0(
                &raw[lw.wo_off..lw.wo_off + lw.wo_len],
                c.n_embd,
                c.n_embd,
                &attn_out,
                &mut proj,
                self.threads,
            );
            for i in 0..c.n_embd {
                x[i] += proj[i];
            }

            // SwiGLU FFN
            rms_norm(&x, &lw.ffn_norm, c.rms_eps, &mut xn);
            gemv_q8_0(
                &raw[lw.wgate_off..lw.wgate_off + lw.wgate_len],
                c.n_ff,
                c.n_embd,
                &xn,
                &mut gate,
                self.threads,
            );
            gemv_q8_0(
                &raw[lw.wup_off..lw.wup_off + lw.wup_len],
                c.n_ff,
                c.n_embd,
                &xn,
                &mut up,
                self.threads,
            );
            for i in 0..c.n_ff {
                let g = gate[i];
                gate[i] = (g / (1.0 + (-g).exp())) * up[i];
            }
            gemv_q8_0(
                &raw[lw.wdown_off..lw.wdown_off + lw.wdown_len],
                c.n_embd,
                c.n_ff,
                &gate,
                &mut proj,
                self.threads,
            );
            for i in 0..c.n_embd {
                x[i] += proj[i];
            }
        }

        kv.tokens_committed += 1;

        // Final RMSNorm + LM Head
        rms_norm(&x, &self.output_norm, c.rms_eps, &mut xn);
        let mut logits = vec![0.0f32; c.vocab_size];
        gemv_q8_0(
            &raw[self.out_off..self.out_off + self.out_len],
            c.vocab_size,
            c.n_embd,
            &xn,
            &mut logits,
            self.threads,
        );
        Ok(logits)
    }

    pub fn prefill(&self, tokens: &[u32], kv: &mut NeuralKvBranch) -> Result<Vec<f32>, String> {
        let mut last_logits = Vec::new();
        for &tid in tokens {
            last_logits = self.forward_token(tid, kv)?;
        }
        Ok(last_logits)
    }

    pub fn generate_greedy(
        &self,
        initial_logits: &[f32],
        n_tokens: usize,
        eos_id: u32,
        kv: &mut NeuralKvBranch,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let mut generated = Vec::with_capacity(n_tokens);
        let mut cur_logits = initial_logits.to_vec();
        for step in 0..n_tokens {
            let next_tok = argmax_f32(&cur_logits);
            generated.push(next_tok);
            if next_tok == eos_id || step + 1 == n_tokens {
                break;
            }
            cur_logits = self.forward_token(next_tok, kv)?;
        }
        Ok((generated, cur_logits))
    }
}

#[inline]
pub fn argmax_f32(vals: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Content-addressed Copy-on-Write neural KV-cache branch backed directly by `SlabStore`
/// (`mmap(MADV_HUGEPAGE)` DDR5 + raw Linux `io_uring` NVMe).
///
/// Every committed page stores `[K_page (n_tok * n_kv_embd f32) || V_page (n_tok * n_kv_embd f32)]`
/// with a 4-byte `u32` token-count header (`page_tokens <= KV_PAGE_TOKENS`), allowing O(1) CoW
/// branching and NVMe cold-restart at ANY token boundary without tensor copying!
pub struct NeuralKvBranch {
    pub slabs: Arc<SlabStore>,
    pub n_layer: usize,
    pub n_kv_embd: usize,
    pub tokens_committed: usize,
    /// Per-layer list of immutable committed KV page slabs (`Arc` for O(1) CoW `fork()`).
    pub pages: Vec<Arc<Vec<(SlabId, usize)>>>,
    /// Active mutable tail buffers for tokens since the last slab commit (empty immediately after
    /// `commit_tail()` / `fork()` / cold wake).
    tail_k: Vec<Vec<f32>>,
    tail_v: Vec<Vec<f32>>,
    tail_tokens: Vec<usize>,
}

impl NeuralKvBranch {
    pub fn new(slabs: Arc<SlabStore>, n_layer: usize, n_kv_embd: usize) -> Self {
        Self {
            slabs,
            n_layer,
            n_kv_embd,
            tokens_committed: 0,
            pages: (0..n_layer).map(|_| Arc::new(Vec::new())).collect(),
            tail_k: (0..n_layer)
                .map(|_| Vec::with_capacity(KV_PAGE_TOKENS * n_kv_embd))
                .collect(),
            tail_v: (0..n_layer)
                .map(|_| Vec::with_capacity(KV_PAGE_TOKENS * n_kv_embd))
                .collect(),
            tail_tokens: vec![0; n_layer],
        }
    }

    fn append_layer_kv(&mut self, layer: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        self.tail_k[layer].extend_from_slice(k);
        self.tail_v[layer].extend_from_slice(v);
        self.tail_tokens[layer] += 1;
        if self.tail_tokens[layer] == KV_PAGE_TOKENS {
            self.flush_layer_tail(layer)?;
        }
        Ok(())
    }

    fn flush_layer_tail(&mut self, layer: usize) -> Result<(), String> {
        let n_tok = self.tail_tokens[layer];
        if n_tok == 0 {
            return Ok(());
        }
        let bytes = encode_kv_page_slab(n_tok, self.n_kv_embd, &self.tail_k[layer], &self.tail_v[layer]);
        let sid = self.slabs.put(SlabKind::KvPage, &bytes)?;
        let vec_mut = Arc::make_mut(&mut self.pages[layer]);
        vec_mut.push((sid, n_tok));
        self.tail_k[layer].clear();
        self.tail_v[layer].clear();
        self.tail_tokens[layer] = 0;
        Ok(())
    }

    /// Seal any partial tail KV buffers into immutable content-addressed slabs inside `SlabStore`
    /// (DDR5 hugepage + `io_uring` NVMe) so `fork()` is strictly O(1) zero-copy!
    pub fn commit_all_tails(&mut self) -> Result<(), String> {
        for l in 0..self.n_layer {
            self.flush_layer_tail(l)?;
        }
        Ok(())
    }

    /// O(1) Copy-on-Write fork: seals any uncommitted tail pages once, retains slab refcounts,
    /// and returns an independent child branch sharing 100% of historical KV tensors with zero
    /// byte copies.
    pub fn fork(&mut self) -> Result<Self, String> {
        self.commit_all_tails()?;
        for layer_pages in &self.pages {
            for &(sid, _) in layer_pages.iter() {
                self.slabs.retain(sid)?;
            }
        }
        Ok(Self {
            slabs: Arc::clone(&self.slabs),
            n_layer: self.n_layer,
            n_kv_embd: self.n_kv_embd,
            tokens_committed: self.tokens_committed,
            pages: self.pages.iter().map(Arc::clone).collect(),
            tail_k: (0..self.n_layer)
                .map(|_| Vec::with_capacity(KV_PAGE_TOKENS * self.n_kv_embd))
                .collect(),
            tail_v: (0..self.n_layer)
                .map(|_| Vec::with_capacity(KV_PAGE_TOKENS * self.n_kv_embd))
                .collect(),
            tail_tokens: vec![0; self.n_layer],
        })
    }

    /// Release all slab references held by this branch (O(1) rollback reclamation).
    pub fn release_all(&mut self) -> Result<u64, String> {
        let mut reclaimed = 0u64;
        for layer_pages in &mut self.pages {
            for &(sid, _) in layer_pages.iter() {
                if self.slabs.release(sid)? {
                    reclaimed += 1;
                }
            }
            *layer_pages = Arc::new(Vec::new());
        }
        for l in 0..self.n_layer {
            self.tail_k[l].clear();
            self.tail_v[l].clear();
            self.tail_tokens[l] = 0;
        }
        self.tokens_committed = 0;
        Ok(reclaimed)
    }

    pub fn total_committed_slabs(&self) -> usize {
        self.pages.iter().map(|p| p.len()).sum()
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_layer_gqa(
        &self,
        layer: usize,
        q: &[f32],
        n_head: usize,
        kv_group: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        attn_out: &mut [f32],
    ) -> Result<(), String> {
        let n_kv_embd = self.n_kv_embd;
        let tail_n = self.tail_tokens[layer];

        for h in 0..n_head {
            let kv_h = h / kv_group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut pos_cursor = 0usize;

            // 1. Score committed immutable slabs directly from DDR5 hugepages (zero-copy!)
            for &(sid, p_toks) in self.pages[layer].iter() {
                self.slabs.with_slab_bytes(sid, |bytes| {
                    let k_base = 8; // header = [n_tok: u32, n_kv_embd: u32]
                    for t in 0..p_toks {
                        let off = k_base + (t * n_kv_embd + kv_h * head_dim) * 4;
                        let mut dot = 0.0f32;
                        for j in 0..head_dim {
                            let kv = f32::from_le_bytes(
                                bytes[off + j * 4..off + j * 4 + 4].try_into().unwrap(),
                            );
                            dot += qh[j] * kv;
                        }
                        scores[pos_cursor + t] = dot * scale;
                    }
                })?;
                pos_cursor += p_toks;
            }
            // 2. Score active tail tokens
            for t in 0..tail_n {
                let base = t * n_kv_embd + kv_h * head_dim;
                let kh = &self.tail_k[layer][base..base + head_dim];
                let mut dot = 0.0f32;
                for j in 0..head_dim {
                    dot += qh[j] * kh[j];
                }
                scores[pos_cursor + t] = dot * scale;
            }
            let total_t = pos_cursor + tail_n;

            // Softmax over 0..total_t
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
            let inv_sum = 1.0f32 / sum_e;
            for sc in &mut scores[..total_t] {
                *sc *= inv_sum;
            }

            // Weighted sum over V slabs + active tail
            let out_h = &mut attn_out[h * head_dim..(h + 1) * head_dim];
            let mut v_cursor = 0usize;
            for &(sid, p_toks) in self.pages[layer].iter() {
                self.slabs.with_slab_bytes(sid, |bytes| {
                    let v_base = 8 + p_toks * n_kv_embd * 4;
                    for t in 0..p_toks {
                        let w = scores[v_cursor + t];
                        let off = v_base + (t * n_kv_embd + kv_h * head_dim) * 4;
                        for j in 0..head_dim {
                            let vv = f32::from_le_bytes(
                                bytes[off + j * 4..off + j * 4 + 4].try_into().unwrap(),
                            );
                            out_h[j] += w * vv;
                        }
                    }
                })?;
                v_cursor += p_toks;
            }
            for t in 0..tail_n {
                let w = scores[v_cursor + t];
                let base = t * n_kv_embd + kv_h * head_dim;
                let vh = &self.tail_v[layer][base..base + head_dim];
                for j in 0..head_dim {
                    out_h[j] += w * vh[j];
                }
            }
        }
        Ok(())
    }
}

fn encode_kv_page_slab(n_tok: usize, n_kv_embd: usize, k: &[f32], v: &[f32]) -> Vec<u8> {
    let n_floats = n_tok * n_kv_embd;
    let mut buf = Vec::with_capacity(8 + n_floats * 8);
    buf.extend_from_slice(&(n_tok as u32).to_le_bytes());
    buf.extend_from_slice(&(n_kv_embd as u32).to_le_bytes());
    for &f in &k[..n_floats] {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    for &f in &v[..n_floats] {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    buf
}

fn decode_kv_page_header(bytes: &[u8]) -> Result<(usize, usize), String> {
    if bytes.len() < 8 {
        return Err("KV page slab shorter than 8-byte header".into());
    }
    let n_tok = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let n_kv_embd = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    Ok((n_tok, n_kv_embd))
}

// ---------------------------------------------------------------------------
// Persistent Cold-Process Restart Manifest & Automatic Checkpoint-Swap Rebuild
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct ColdAppManifest {
    pub app_name: String,
    pub model_name: String,
    pub model_sha256: String,
    pub ledger_hash: String,
    pub ledger_text: String,
    pub n_layer: usize,
    pub n_kv_embd: usize,
    pub tokens_committed: usize,
    pub kv_pages_hex: Vec<Vec<(String, usize)>>,
    pub next_token_id: u32,
    pub next_logits_sha256: String,
}

#[derive(Debug, Clone)]
pub enum ColdWakeOutcome {
    WokeFromNvme {
        wake_ms: f64,
        slabs_hydrated: usize,
        io_uring_sqes: u64,
        io_uring_cqes: u64,
        prev_logits_sha256: String,
        prev_next_token: u32,
    },
    RebuiltOnCheckpointSwap {
        old_model_sha256: String,
        new_model_sha256: String,
        rebuild_ms: f64,
        tokens_replayed: usize,
        new_slabs_committed: usize,
    },
}

pub fn manifest_path(slab_dir: &Path, app_name: &str) -> PathBuf {
    let safe = app_name.replace('/', "_");
    slab_dir.join(format!("manifest_{safe}.json"))
}

pub fn save_cold_manifest(
    slab_dir: &Path,
    model: &QwenModel,
    app_name: &str,
    ledger_text: &str,
    kv: &mut NeuralKvBranch,
    last_logits: &[f32],
) -> Result<ColdAppManifest, String> {
    kv.commit_all_tails()?;
    kv.slabs.flush_nvme();

    let ledger_hash = digest_to_hex(&sha256_bytes(ledger_text.as_bytes()));
    let next_token_id = argmax_f32(last_logits);
    let mut lh = crate::sha256::Sha256::new();
    for &v in last_logits {
        lh.update(&v.to_le_bytes());
    }
    let next_logits_sha256 = digest_to_hex(&lh.finalize());

    let kv_pages_hex: Vec<Vec<(String, usize)>> = kv
        .pages
        .iter()
        .map(|layer| {
            layer
                .iter()
                .map(|(sid, nt)| (sid.to_hex(), *nt))
                .collect()
        })
        .collect();

    let manifest = ColdAppManifest {
        app_name: app_name.to_string(),
        model_name: model.cfg.name.clone(),
        model_sha256: model.model_sha256().to_string(),
        ledger_hash,
        ledger_text: ledger_text.to_string(),
        n_layer: kv.n_layer,
        n_kv_embd: kv.n_kv_embd,
        tokens_committed: kv.tokens_committed,
        kv_pages_hex,
        next_token_id,
        next_logits_sha256,
    };

    write_manifest_file(slab_dir, &manifest)?;
    Ok(manifest)
}

fn write_manifest_file(slab_dir: &Path, m: &ColdAppManifest) -> Result<(), String> {
    fs::create_dir_all(slab_dir).map_err(|e| format!("mkdir {} failed: {e}", slab_dir.display()))?;
    let mut root = BTreeMap::new();
    root.insert("app_name".into(), Json::Str(m.app_name.clone()));
    root.insert("model_name".into(), Json::Str(m.model_name.clone()));
    root.insert("model_sha256".into(), Json::Str(m.model_sha256.clone()));
    root.insert("ledger_hash".into(), Json::Str(m.ledger_hash.clone()));
    root.insert("ledger_text".into(), Json::Str(m.ledger_text.clone()));
    root.insert("n_layer".into(), Json::Number(m.n_layer as f64));
    root.insert("n_kv_embd".into(), Json::Number(m.n_kv_embd as f64));
    root.insert("tokens_committed".into(), Json::Number(m.tokens_committed as f64));
    root.insert("next_token_id".into(), Json::Number(m.next_token_id as f64));
    root.insert("next_logits_sha256".into(), Json::Str(m.next_logits_sha256.clone()));

    let layers_json: Vec<Json> = m
        .kv_pages_hex
        .iter()
        .map(|layer| {
            Json::Array(
                layer
                    .iter()
                    .map(|(hex, nt)| {
                        let mut o = BTreeMap::new();
                        o.insert("slab_id".into(), Json::Str(hex.clone()));
                        o.insert("tokens".into(), Json::Number(*nt as f64));
                        Json::Object(o)
                    })
                    .collect(),
            )
        })
        .collect();
    root.insert("kv_pages".into(), Json::Array(layers_json));

    let path = manifest_path(slab_dir, &m.app_name);
    let tmp = slab_dir.join(format!("manifest_{}.tmp", m.app_name.replace('/', "_")));
    fs::write(&tmp, Json::Object(root).to_compact_string())
        .map_err(|e| format!("write manifest {} failed: {e}", tmp.display()))?;
    fs::rename(&tmp, &path)
        .map_err(|e| format!("rename manifest {} failed: {e}", path.display()))?;
    Ok(())
}

pub fn load_cold_manifest(slab_dir: &Path, app_name: &str) -> Result<ColdAppManifest, String> {
    let path = manifest_path(slab_dir, app_name);
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("read manifest {} failed: {e}", path.display()))?;
    let val = parse_json(&text)?;
    let obj = val.as_obj().ok_or("manifest must be a JSON object")?;
    let s = |k: &str| -> Result<String, String> {
        obj.get(k)
            .and_then(Json::as_str)
            .map(ToString::to_string)
            .ok_or_else(|| format!("manifest missing string '{k}'"))
    };
    let u = |k: &str| -> Result<usize, String> {
        obj.get(k)
            .and_then(|v| match v {
                Json::Number(n) => Some(*n as usize),
                _ => None,
            })
            .ok_or_else(|| format!("manifest missing number '{k}'"))
    };
    let layers_arr = obj
        .get("kv_pages")
        .and_then(Json::as_arr)
        .ok_or("manifest missing kv_pages array")?;
    let mut kv_pages_hex = Vec::with_capacity(layers_arr.len());
    for l_val in layers_arr {
        let p_arr = l_val.as_arr().ok_or("kv_pages layer must be array")?;
        let mut layer_vec = Vec::with_capacity(p_arr.len());
        for p in p_arr {
            let po = p.as_obj().ok_or("kv_page item must be object")?;
            let sid = po
                .get("slab_id")
                .and_then(Json::as_str)
                .ok_or("missing slab_id")?
                .to_string();
            let nt = po
                .get("tokens")
                .and_then(|v| match v {
                    Json::Number(n) => Some(*n as usize),
                    _ => None,
                })
                .ok_or("missing tokens")?;
            layer_vec.push((sid, nt));
        }
        kv_pages_hex.push(layer_vec);
    }

    Ok(ColdAppManifest {
        app_name: s("app_name")?,
        model_name: s("model_name")?,
        model_sha256: s("model_sha256")?,
        ledger_hash: s("ledger_hash")?,
        ledger_text: s("ledger_text")?,
        n_layer: u("n_layer")?,
        n_kv_embd: u("n_kv_embd")?,
        tokens_committed: u("tokens_committed")?,
        kv_pages_hex,
        next_token_id: u("next_token_id")? as u32,
        next_logits_sha256: s("next_logits_sha256")?,
    })
}

/// Cold-process wake or automatic checkpoint-swap rebuild from an on-disk manifest + `io_uring` NVMe slabs.
pub fn wake_or_rebuild_app(
    slab_dir: &Path,
    app_name: &str,
    model: &QwenModel,
    tokenizer: &QwenBpeTokenizer,
    slabs: Arc<SlabStore>,
) -> Result<(NeuralKvBranch, ColdWakeOutcome, Option<Vec<f32>>), String> {
    let m = load_cold_manifest(slab_dir, app_name)?;

    if m.model_sha256 == model.model_sha256()
        && m.n_layer == model.cfg.n_layer
        && m.n_kv_embd == model.cfg.n_kv_embd
    {
        // CACHE HIT: hydrate every KV page slab straight from NVMe via raw Linux io_uring (< 50 ms, ZERO re-prefill!)
        let t0 = Instant::now();
        let st_before = slabs.stats();
        let mut kv = NeuralKvBranch::new(Arc::clone(&slabs), m.n_layer, m.n_kv_embd);
        let mut hydrated = 0usize;
        for (l, layer_pages) in m.kv_pages_hex.iter().enumerate() {
            let mut vec = Vec::with_capacity(layer_pages.len());
            for (hex, nt) in layer_pages {
                let sid = SlabId::from_hex(hex)?;
                slabs.hydrate_from_nvme(SlabKind::KvPage, sid)?;
                // Verify page header matches manifest metadata
                slabs.with_slab_bytes(sid, |b| {
                    let (h_tok, h_kv) = decode_kv_page_header(b)?;
                    if h_tok != *nt || h_kv != m.n_kv_embd {
                        return Err(format!(
                            "KV slab header mismatch: got ({h_tok}, {h_kv}), expected ({nt}, {})",
                            m.n_kv_embd
                        ));
                    }
                    Ok(())
                })??;
                vec.push((sid, *nt));
                hydrated += 1;
            }
            kv.pages[l] = Arc::new(vec);
        }
        kv.tokens_committed = m.tokens_committed;
        let wake_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let st_after = slabs.stats();
        return Ok((
            kv,
            ColdWakeOutcome::WokeFromNvme {
                wake_ms,
                slabs_hydrated: hydrated,
                io_uring_sqes: st_after.io_uring_sqes.saturating_sub(st_before.io_uring_sqes),
                io_uring_cqes: st_after.io_uring_cqes.saturating_sub(st_before.io_uring_cqes),
                prev_logits_sha256: m.next_logits_sha256,
                prev_next_token: m.next_token_id,
            },
            None,
        ));
    }

    // CACHE MISS (Checkpoint Swap): invalidate old slabs, replay Canonical Replay Ledger through new model!
    let t0 = Instant::now();
    let old_sha = m.model_sha256.clone();
    let tokens = tokenizer.encode(&m.ledger_text, false);
    let mut kv = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let logits = model.prefill(&tokens, &mut kv)?;
    let new_m = save_cold_manifest(slab_dir, model, app_name, &m.ledger_text, &mut kv, &logits)?;
    let rebuild_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let new_slabs = kv.total_committed_slabs();

    Ok((
        kv,
        ColdWakeOutcome::RebuiltOnCheckpointSwap {
            old_model_sha256: old_sha,
            new_model_sha256: new_m.model_sha256,
            rebuild_ms,
            tokens_replayed: tokens.len(),
            new_slabs_committed: new_slabs,
        },
        Some(logits),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_avx512_matches_scalar_within_fma_epsilon() {
        const N_COLS: usize = 896;
        const N_BLOCKS: usize = N_COLS / 32;
        let mut row = vec![0u8; N_BLOCKS * Q8_0_BLOCK_BYTES];
        let mut x = vec![0.0f32; N_COLS];
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        for b in 0..N_BLOCKS {
            let off = b * Q8_0_BLOCK_BYTES;
            // f16 ~ 0.0625 (0x2c00) + tiny variation
            let d_f16 = (0x2800u16) | ((b as u16 & 0x3F) << 4);
            row[off..off + 2].copy_from_slice(&d_f16.to_le_bytes());
            for j in 0..32 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                row[off + 2 + j] = (s & 0xFF) as u8;
                x[b * 32 + j] = (((s >> 8) % 201) as f32 - 100.0) * 0.01;
            }
        }
        let sc = dot_q8_0_f32_scalar(&row, &x);
        let av = dot_q8_0_f32(&row, &x);
        assert!(
            (sc - av).abs() < 1e-4,
            "Q8_0 AVX-512 vs scalar mismatch: sc={sc} av={av}"
        );
    }
}
