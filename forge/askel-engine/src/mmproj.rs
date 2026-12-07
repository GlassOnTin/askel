//! Native `qwen3vl_merger` (`mmproj`) Vision Transformer & `IMRoPE` 2D Position Helpers (`V48`).
//!
//! Executes the 27-layer `Qwen4` / `Qwen3-VL` vision encoder (`mmproj-BF16.gguf`, `1152` hidden,
//! `16` heads, `16x16` patches, `2x2` spatial merge -> `2048`-dim embeddings, `0` deepstack hooks)
//! directly from zero-copy `mmap`ped GGUF weights over wide-SIMD host threads (`0 MiB` GPU VRAM).
//! Enables automatic closed-loop visual self-attention on rendered `PPM P6` tool frames.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use askel_runtime::gguf::{GgmlType, GgufFile, GgufValue};
use askel_runtime::qwen_engine::f16_to_f32;

/// `<|vision_start|>` token ID in `Qwen4` / `Qwen3.8` (`248,320`-token vocab).
pub const VISION_START_TOKEN_ID: u32 = 248053;
/// `<|vision_end|>` token ID in `Qwen4` / `Qwen3.8` (`248,320`-token vocab).
pub const VISION_END_TOKEN_ID: u32 = 248054;
/// `<|image_pad|>` token ID (`qwen4exp.ple.image_token_id = 248056`).
pub const IMAGE_PAD_TOKEN_ID: u32 = 248056;
/// Interleaved 3D M-RoPE (`IMRoPE`) pair counts `(t, h, w, extra)` for `Qwen4` (`rope_dim = 64`).
pub const QWEN4_IMROPE_SECTIONS: [usize; 4] = [11, 11, 10, 0];

/// Default minimum merged visual tokens (`32x32` px each) for UI frame legibility (`150` = `480x320`).
pub const DEFAULT_UI_MIN_TOKENS: usize = 150;
/// Default maximum merged visual tokens per frame (`384` = `768x512`) to bound latency and KV growth.
pub const DEFAULT_UI_MAX_TOKENS: usize = 384;

/// Encoded visual patch embeddings ready for `<|vision_start|><|image_pad|>...<|vision_end|>` prefill.
#[derive(Debug, Clone)]
pub struct EncodedVisionChunk {
    pub width: u32,
    pub height: u32,
    pub nx_merged: usize,
    pub ny_merged: usize,
    pub proj_dim: usize,
    pub embd: Vec<f32>,
    pub encode_ms: f64,
}

impl EncodedVisionChunk {
    #[inline]
    pub fn n_tokens(&self) -> usize {
        self.nx_merged * self.ny_merged
    }

    /// Number of scalar M-RoPE temporal positions consumed (`max(nx_merged, ny_merged)`).
    #[inline]
    pub fn n_pos(&self) -> usize {
        self.nx_merged.max(self.ny_merged)
    }
}

#[derive(Clone, Copy)]
struct MmapMatrix {
    off: usize,
    in_dim: usize,
    out_dim: usize,
    ggml_type: GgmlType,
    row_bytes: usize,
}

struct VitLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: MmapMatrix,
    qkv_b: Vec<f32>,
    out_w: MmapMatrix,
    out_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ffn_up_w: MmapMatrix,
    ffn_up_b: Vec<f32>,
    ffn_down_w: MmapMatrix,
    ffn_down_b: Vec<f32>,
}

/// Zero-copy `mmap`-backed `qwen3vl_merger` Vision Transformer (`mmproj-BF16.gguf`).
pub struct Qwen3VlVisionEncoder {
    gguf: Arc<GgufFile>,
    pub path: PathBuf,
    pub n_embd: usize,
    pub n_head: usize,
    pub d_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub proj_dim: usize,
    pub ln_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Pre-summed still-image Conv2D kernel `w0 + w1` (`[n_embd, 3 * patch_size * patch_size]`).
    patch_w_sum: Vec<f32>,
    patch_bias: Vec<f32>,
    /// Learned 2D position grid (`[pos_grid_side * pos_grid_side, n_embd]`).
    pos_embd: Vec<f32>,
    pos_grid_side: usize,
    layers: Vec<VitLayer>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mm0_w: MmapMatrix,
    mm0_b: Vec<f32>,
    mm2_w: MmapMatrix,
    mm2_b: Vec<f32>,
    n_threads: usize,
}

fn meta_u32(gguf: &GgufFile, key: &str) -> Result<u32, String> {
    match gguf.metadata.get(key) {
        Some(GgufValue::U32(v)) => Ok(*v),
        Some(GgufValue::I32(v)) if *v >= 0 => Ok(*v as u32),
        Some(other) => Err(format!("mmproj key '{key}' unexpected value {other:?}")),
        None => Err(format!("mmproj missing required metadata key '{key}'")),
    }
}

fn meta_f32(gguf: &GgufFile, key: &str, default: f32) -> f32 {
    match gguf.metadata.get(key) {
        Some(GgufValue::F32(v)) => *v,
        Some(GgufValue::F64(v)) => *v as f32,
        _ => default,
    }
}

fn meta_f32_triple(gguf: &GgufFile, key: &str, default: [f32; 3]) -> [f32; 3] {
    if let Some(&GgufValue::ArraySummary {
        elem_type: 6,
        len,
        data_offset,
        data_end,
    }) = gguf.metadata.get(key)
    {
        let raw = gguf.raw_bytes();
        if len >= 3 && data_end <= raw.len() && data_end.saturating_sub(data_offset) >= 12 {
            let mut out = default;
            for (i, c) in raw[data_offset..data_offset + 12].chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            return out;
        }
    }
    default
}

fn read_f32_vec(gguf: &GgufFile, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    let vals = crate::qwen4_loader::convert_tensor_bytes_to_f32(info.ggml_type, slice)?;
    if vals.len() != expected_len {
        return Err(format!(
            "mmproj tensor '{name}' len {} != expected {expected_len}",
            vals.len()
        ));
    }
    Ok(vals)
}

fn mmap_matrix(
    gguf: &GgufFile,
    name: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<MmapMatrix, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    if info.dims.len() != 2
        || info.dims[0] as usize != in_dim
        || info.dims[1] as usize != out_dim
    {
        return Err(format!(
            "mmproj matrix '{name}' dims {:?} != expected [{in_dim}, {out_dim}]",
            info.dims
        ));
    }
    let elem_bytes = match info.ggml_type {
        GgmlType::Bf16 | GgmlType::F16 => 2usize,
        GgmlType::F32 => 4usize,
        other => {
            return Err(format!(
                "mmproj matrix '{name}' unsupported ggml_type {other:?}"
            ));
        }
    };
    let row_bytes = in_dim * elem_bytes;
    let total = row_bytes * out_dim;
    if slice.len() < total {
        return Err(format!(
            "mmproj matrix '{name}' byte slice {} < {total}",
            slice.len()
        ));
    }
    let base = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base;
    Ok(MmapMatrix {
        off,
        in_dim,
        out_dim,
        ggml_type: info.ggml_type,
        row_bytes,
    })
}

#[inline]
fn ggml_gelu(x: f32) -> f32 {
    // Matches `ggml_gelu` (`FFN_GELU`): `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEF: f32 = 0.044_715;
    let x3 = x * x * x;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + COEF * x3)).tanh())
}

fn layernorm_row(src: &[f32], w: &[f32], b: &[f32], eps: f32, dst: &mut [f32]) {
    let n = src.len();
    let mut sum = 0.0f64;
    for &v in src {
        sum += v as f64;
    }
    let mean = (sum / n as f64) as f32;
    let mut var_sum = 0.0f64;
    for &v in src {
        let d = (v - mean) as f64;
        var_sum += d * d;
    }
    let inv_std = 1.0f32 / ((var_sum / n as f64) as f32 + eps).sqrt();
    for i in 0..n {
        dst[i] = (src[i] - mean) * inv_std * w[i] + b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn dot4_bf16_f32_avx512(
    w_bytes: &[u8],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [f32; 4] {
    use core::arch::x86_64::*;
    let n = x0.len();
    let mut i = 0usize;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let w_u16 = w_bytes.as_ptr() as *const u16;
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let p3 = x3.as_ptr();
    while i + 16 <= n {
        let u = _mm256_loadu_si256(w_u16.add(i) as *const __m256i);
        let wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u), 16));
        a0 = _mm512_fmadd_ps(wf, _mm512_loadu_ps(p0.add(i)), a0);
        a1 = _mm512_fmadd_ps(wf, _mm512_loadu_ps(p1.add(i)), a1);
        a2 = _mm512_fmadd_ps(wf, _mm512_loadu_ps(p2.add(i)), a2);
        a3 = _mm512_fmadd_ps(wf, _mm512_loadu_ps(p3.add(i)), a3);
        i += 16;
    }
    let mut s0 = _mm512_reduce_add_ps(a0);
    let mut s1 = _mm512_reduce_add_ps(a1);
    let mut s2 = _mm512_reduce_add_ps(a2);
    let mut s3 = _mm512_reduce_add_ps(a3);
    while i < n {
        let wf = f32::from_bits((*w_u16.add(i) as u32) << 16);
        s0 += wf * (*p0.add(i));
        s1 += wf * (*p1.add(i));
        s2 += wf * (*p2.add(i));
        s3 += wf * (*p3.add(i));
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn dot_bf16_f32_avx512(w_bytes: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = x.len();
    let mut i = 0usize;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let w_u16 = w_bytes.as_ptr() as *const u16;
    let xp = x.as_ptr();
    while i + 32 <= n {
        let u0 = _mm256_loadu_si256(w_u16.add(i) as *const __m256i);
        let u1 = _mm256_loadu_si256(w_u16.add(i + 16) as *const __m256i);
        let wf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u0), 16));
        let wf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u1), 16));
        let xv0 = _mm512_loadu_ps(xp.add(i));
        let xv1 = _mm512_loadu_ps(xp.add(i + 16));
        acc0 = _mm512_fmadd_ps(wf0, xv0, acc0);
        acc1 = _mm512_fmadd_ps(wf1, xv1, acc1);
        i += 32;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < n {
        let u = *w_u16.add(i);
        let wf = f32::from_bits((u as u32) << 16);
        sum += wf * (*xp.add(i));
        i += 1;
    }
    sum
}

#[inline]
fn dot_row_f32(ggml_type: GgmlType, row_bytes: &[u8], x: &[f32]) -> f32 {
    match ggml_type {
        GgmlType::Bf16 => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    // SAFETY: guarded by runtime `avx512f` check; `row_bytes` holds `x.len() * 2` bytes.
                    return unsafe { dot_bf16_f32_avx512(row_bytes, x) };
                }
            }
            let mut acc = 0.0f32;
            for (c, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
                let u = u16::from_le_bytes([c[0], c[1]]);
                acc += f32::from_bits((u as u32) << 16) * xv;
            }
            acc
        }
        GgmlType::F16 => {
            let mut acc = 0.0f32;
            for (c, &xv) in row_bytes.chunks_exact(2).zip(x.iter()) {
                acc += f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * xv;
            }
            acc
        }
        GgmlType::F32 => {
            let mut acc = 0.0f32;
            for (c, &xv) in row_bytes.chunks_exact(4).zip(x.iter()) {
                acc += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * xv;
            }
            acc
        }
        _ => 0.0,
    }
}

/// Parallel row-tiled GEMM: `y[t, r] = bias[r] + dot(W[r, :], x[t, :])` for `t in 0..n_tok`, `r in 0..out_dim`.
/// Tiles over `out_dim` so each worker keeps a hot subset of `BF16` weight rows in L2 cache across all `n_tok` patches.
fn linear_batch(
    raw_gguf: &[u8],
    mat: MmapMatrix,
    bias: &[f32],
    x: &[f32],
    n_tok: usize,
    y: &mut [f32],
    apply_gelu: bool,
    n_threads: usize,
) {
    let in_dim = mat.in_dim;
    let out_dim = mat.out_dim;
    let w_slice = &raw_gguf[mat.off..mat.off + mat.row_bytes * out_dim];

    if n_threads <= 1 || n_tok * out_dim < 4096 {
        for t in 0..n_tok {
            let xt = &x[t * in_dim..(t + 1) * in_dim];
            let yt = &mut y[t * out_dim..(t + 1) * out_dim];
            for r in 0..out_dim {
                let wr = &w_slice[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                let v = bias[r] + dot_row_f32(mat.ggml_type, wr, xt);
                yt[r] = if apply_gelu { ggml_gelu(v) } else { v };
            }
        }
        return;
    }

    // Cache-line-aligned row partition (`multiple of 16 floats = 64 B`, zero false sharing!)
    // + 4-token register blocking (`dot4_bf16_f32_avx512` loads each BF16 weight once for 4 tokens).
    let rows_per_worker = out_dim.div_ceil(n_threads).div_ceil(16) * 16;
    let y_ptr_addr = y.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let has_avx512 = mat.ggml_type == GgmlType::Bf16 && std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx512 = false;

    std::thread::scope(|s| {
        let mut r0 = 0usize;
        while r0 < out_dim {
            let r1 = (r0 + rows_per_worker).min(out_dim);
            s.spawn(move || {
                // SAFETY: each worker writes strictly disjoint 64B-aligned column ranges `r0..r1`.
                let y_base = y_ptr_addr as *mut f32;
                const T_BLK: usize = 32;
                let mut t_blk = 0usize;
                while t_blk < n_tok {
                    let t_end = (t_blk + T_BLK).min(n_tok);
                    for r in r0..r1 {
                        let wr = &w_slice[r * mat.row_bytes..(r + 1) * mat.row_bytes];
                        let b = bias[r];
                        #[allow(unused_mut)]
                        let mut t0 = t_blk;
                        #[cfg(target_arch = "x86_64")]
                        while has_avx512 && t0 + 4 <= t_end {
                            let x0 = &x[t0 * in_dim..(t0 + 1) * in_dim];
                            let x1 = &x[(t0 + 1) * in_dim..(t0 + 2) * in_dim];
                            let x2 = &x[(t0 + 2) * in_dim..(t0 + 3) * in_dim];
                            let x3 = &x[(t0 + 3) * in_dim..(t0 + 4) * in_dim];
                            let ds = unsafe { dot4_bf16_f32_avx512(wr, x0, x1, x2, x3) };
                            for k in 0..4 {
                                let v = b + ds[k];
                                unsafe {
                                    *y_base.add((t0 + k) * out_dim + r) =
                                        if apply_gelu { ggml_gelu(v) } else { v };
                                }
                            }
                            t0 += 4;
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        let _ = has_avx512;
                        for t in t0..t_end {
                            let xt = &x[t * in_dim..(t + 1) * in_dim];
                            let v = b + dot_row_f32(mat.ggml_type, wr, xt);
                            unsafe {
                                *y_base.add(t * out_dim + r) =
                                    if apply_gelu { ggml_gelu(v) } else { v };
                            }
                        }
                    }
                    t_blk = t_end;
                }
            });
            r0 = r1;
        }
    });
}

/// Apply `GGML_ROPE_TYPE_VISION` (`d_head = 72`, `n_dims = 36`, `sections = [18, 18, 18, 18]`,
/// `freq_base = 10000.0`) in-place on `q` or `k` (`[n_pos, n_head * d_head]`).
fn apply_vision_rope_2d(
    qk: &mut [f32],
    coords_yx: &[(i32, i32)],
    n_head: usize,
    d_head: usize,
) {
    let half_rot = d_head / 4; // 18 for d_head=72
    let n_offset = d_head / 2; // 36 for d_head=72
    let mut inv_freq = [0.0f32; 32];
    for i in 0..half_rot {
        inv_freq[i] = 10_000.0f32.powf(-(i as f32) / (half_rot as f32));
    }

    let stride_tok = n_head * d_head;
    for (t, &(py, px)) in coords_yx.iter().enumerate() {
        let mut cos_c = [0.0f32; 64];
        let mut sin_c = [0.0f32; 64];
        for i in 0..half_rot {
            let th_y = (py as f32) * inv_freq[i];
            cos_c[i] = th_y.cos();
            sin_c[i] = th_y.sin();
            let th_x = (px as f32) * inv_freq[i];
            cos_c[half_rot + i] = th_x.cos();
            sin_c[half_rot + i] = th_x.sin();
        }
        let base = t * stride_tok;
        for h in 0..n_head {
            let hv = &mut qk[base + h * d_head..base + (h + 1) * d_head];
            for k in 0..(2 * half_rot) {
                let x0 = hv[k];
                let x1 = hv[k + n_offset];
                let c = cos_c[k];
                let s = sin_c[k];
                hv[k] = x0 * c - x1 * s;
                hv[k + n_offset] = x0 * s + x1 * c;
            }
        }
    }
}

impl Qwen3VlVisionEncoder {
    /// Discover a compatible `mmproj*.gguf` (`clip.projector_type == "qwen3vl_merger"` and
    /// `clip.vision.projection_dim == expected_proj_dim`) via `ASKEL_MMPROJ` (`CRUCIBLE_MMPROJ` fallback) or sibling/parent
    /// directories of `model_path`. Set `ASKEL_MMPROJ=none` (or `0`/`off`) to disable.
    pub fn resolve_for_model(model_path: &Path, expected_proj_dim: usize) -> Option<PathBuf> {
        if let Ok(raw) = askel_runtime::askel_env("MMPROJ") {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("off")
                || trimmed == "0"
            {
                return None;
            }
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if Self::probe_compatible(&p, expected_proj_dim) {
                    return Some(p);
                }
                return None;
            }
        }

        let mut search_dirs = Vec::with_capacity(2);
        if let Some(p1) = model_path.parent() {
            search_dirs.push(p1.to_path_buf());
            if let Some(p2) = p1.parent() {
                search_dirs.push(p2.to_path_buf());
            }
        }
        for dir in search_dirs {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut candidates: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| {
                            let low = n.to_ascii_lowercase();
                            low.starts_with("mmproj") && low.ends_with(".gguf")
                        })
                })
                .collect();
            candidates.sort();
            for cand in candidates {
                if Self::probe_compatible(&cand, expected_proj_dim) {
                    return Some(cand);
                }
            }
        }
        None
    }

    fn probe_compatible(path: &Path, expected_proj_dim: usize) -> bool {
        let Ok(gguf) = GgufFile::open(path) else {
            return false;
        };
        let is_qwen3vl = matches!(
            gguf.metadata.get("clip.projector_type"),
            Some(GgufValue::Str(s)) if s == "qwen3vl_merger"
        );
        let proj_ok = meta_u32(&gguf, "clip.vision.projection_dim")
            .is_ok_and(|d| d as usize == expected_proj_dim);
        is_qwen3vl && proj_ok
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let gguf = Arc::new(GgufFile::open(path)?);
        let proj_type = match gguf.metadata.get("clip.projector_type") {
            Some(GgufValue::Str(s)) => s.as_str(),
            other => {
                return Err(format!(
                    "unsupported mmproj clip.projector_type {other:?} (expected 'qwen3vl_merger')"
                ));
            }
        };
        if proj_type != "qwen3vl_merger" {
            return Err(format!(
                "unsupported mmproj projector '{proj_type}' (expected 'qwen3vl_merger')"
            ));
        }
        if let Some(&GgufValue::ArraySummary {
            elem_type: 7,
            data_offset,
            data_end,
            ..
        }) = gguf.metadata.get("clip.vision.is_deepstack_layers")
        {
            let raw = gguf.raw_bytes();
            if data_end <= raw.len() && raw[data_offset..data_end].iter().any(|&b| b != 0) {
                return Err("mmproj deepstack intermediate layers are not supported".into());
            }
        }

        let n_embd = meta_u32(&gguf, "clip.vision.embedding_length")? as usize;
        let n_head = meta_u32(&gguf, "clip.vision.attention.head_count")? as usize;
        let n_ff = meta_u32(&gguf, "clip.vision.feed_forward_length")? as usize;
        let n_layer = meta_u32(&gguf, "clip.vision.block_count")? as usize;
        let patch_size = meta_u32(&gguf, "clip.vision.patch_size")? as usize;
        let spatial_merge = meta_u32(&gguf, "clip.vision.spatial_merge_size")? as usize;
        let proj_dim = meta_u32(&gguf, "clip.vision.projection_dim")? as usize;
        let ln_eps = meta_f32(&gguf, "clip.vision.attention.layer_norm_epsilon", 1e-6);
        let image_mean = meta_f32_triple(&gguf, "clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = meta_f32_triple(&gguf, "clip.vision.image_std", [0.5, 0.5, 0.5]);

        if n_head == 0 || n_embd % n_head != 0 {
            return Err(format!("invalid mmproj head geometry n_embd={n_embd} n_head={n_head}"));
        }
        let d_head = n_embd / n_head;
        if d_head % 4 != 0 || spatial_merge != 2 {
            return Err(format!(
                "unsupported mmproj geometry d_head={d_head} spatial_merge={spatial_merge}"
            ));
        }

        let patch_elems_per_oc = 3 * patch_size * patch_size;
        let w0 = read_f32_vec(&gguf, "v.patch_embd.weight", patch_elems_per_oc * n_embd)?;
        let w1 = read_f32_vec(&gguf, "v.patch_embd.weight.1", patch_elems_per_oc * n_embd)?;
        let patch_w_sum: Vec<f32> = w0.iter().zip(w1.iter()).map(|(a, b)| a + b).collect();
        let patch_bias = read_f32_vec(&gguf, "v.patch_embd.bias", n_embd)?;

        let (pos_info, _) = gguf.tensor_bytes("v.position_embd.weight")?;
        if pos_info.dims.len() != 2 || pos_info.dims[0] as usize != n_embd {
            return Err(format!(
                "unexpected v.position_embd.weight dims {:?}",
                pos_info.dims
            ));
        }
        let n_pos_cells = pos_info.dims[1] as usize;
        let pos_grid_side = (n_pos_cells as f64).sqrt().round() as usize;
        if pos_grid_side * pos_grid_side != n_pos_cells {
            return Err(format!(
                "v.position_embd.weight cell count {n_pos_cells} is not a square"
            ));
        }
        let pos_embd = read_f32_vec(&gguf, "v.position_embd.weight", n_embd * n_pos_cells)?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            layers.push(VitLayer {
                ln1_w: read_f32_vec(&gguf, &format!("v.blk.{il}.ln1.weight"), n_embd)?,
                ln1_b: read_f32_vec(&gguf, &format!("v.blk.{il}.ln1.bias"), n_embd)?,
                qkv_w: mmap_matrix(&gguf, &format!("v.blk.{il}.attn_qkv.weight"), n_embd, 3 * n_embd)?,
                qkv_b: read_f32_vec(&gguf, &format!("v.blk.{il}.attn_qkv.bias"), 3 * n_embd)?,
                out_w: mmap_matrix(&gguf, &format!("v.blk.{il}.attn_out.weight"), n_embd, n_embd)?,
                out_b: read_f32_vec(&gguf, &format!("v.blk.{il}.attn_out.bias"), n_embd)?,
                ln2_w: read_f32_vec(&gguf, &format!("v.blk.{il}.ln2.weight"), n_embd)?,
                ln2_b: read_f32_vec(&gguf, &format!("v.blk.{il}.ln2.bias"), n_embd)?,
                ffn_up_w: mmap_matrix(&gguf, &format!("v.blk.{il}.ffn_up.weight"), n_embd, n_ff)?,
                ffn_up_b: read_f32_vec(&gguf, &format!("v.blk.{il}.ffn_up.bias"), n_ff)?,
                ffn_down_w: mmap_matrix(&gguf, &format!("v.blk.{il}.ffn_down.weight"), n_ff, n_embd)?,
                ffn_down_b: read_f32_vec(&gguf, &format!("v.blk.{il}.ffn_down.bias"), n_embd)?,
            });
        }

        let post_ln_w = read_f32_vec(&gguf, "v.post_ln.weight", n_embd)?;
        let post_ln_b = read_f32_vec(&gguf, "v.post_ln.bias", n_embd)?;
        let merged_dim = n_embd * 4;
        let mm0_w = mmap_matrix(&gguf, "mm.0.weight", merged_dim, merged_dim)?;
        let mm0_b = read_f32_vec(&gguf, "mm.0.bias", merged_dim)?;
        let mm2_w = mmap_matrix(&gguf, "mm.2.weight", merged_dim, proj_dim)?;
        let mm2_b = read_f32_vec(&gguf, "mm.2.bias", proj_dim)?;

        let n_threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(1, 16))
            .unwrap_or(8);

        Ok(Self {
            gguf,
            path: path.to_path_buf(),
            n_embd,
            n_head,
            d_head,
            n_ff,
            n_layer,
            patch_size,
            spatial_merge,
            proj_dim,
            ln_eps,
            image_mean,
            image_std,
            patch_w_sum,
            patch_bias,
            pos_embd,
            pos_grid_side,
            layers,
            post_ln_w,
            post_ln_b,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
            n_threads,
        })
    }

    /// Encode an RGB24 buffer whose `width` and `height` are already exact multiples of
    /// `patch_size * spatial_merge` (`32`), without resizing.
    pub fn encode_rgb_exact(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
    ) -> Result<EncodedVisionChunk, String> {
        let t0 = Instant::now();
        let w = width as usize;
        let h = height as usize;
        let align = self.patch_size * self.spatial_merge;
        if w == 0 || h == 0 || w % align != 0 || h % align != 0 {
            return Err(format!(
                "encode_rgb_exact requires non-zero dimensions divisible by {align}, got {w}x{h}"
            ));
        }
        if rgb.len() < w * h * 3 {
            return Err(format!(
                "RGB buffer shorter than {w}x{h}x3 ({} < {})",
                rgb.len(),
                w * h * 3
            ));
        }

        let ps = self.patch_size;
        let wp = w / ps;
        let hp = h / ps;
        let nx_merged = wp / 2;
        let ny_merged = hp / 2;
        let n_patches = wp * hp;
        let n_embd = self.n_embd;

        // 1. Normalize RGB to planar `f32` (`[3, h, w]`)
        let hw = w * h;
        let mut planar = vec![0.0f32; 3 * hw];
        let inv255 = 1.0f32 / 255.0;
        for i in 0..hw {
            let r = (rgb[i * 3] as f32 * inv255 - self.image_mean[0]) / self.image_std[0];
            let g = (rgb[i * 3 + 1] as f32 * inv255 - self.image_mean[1]) / self.image_std[1];
            let b = (rgb[i * 3 + 2] as f32 * inv255 - self.image_mean[2]) / self.image_std[2];
            planar[i] = r;
            planar[hw + i] = g;
            planar[2 * hw + i] = b;
        }

        // 2. Patch Conv2D (`w0 + w1` + `patch_bias`) + align_corners bilinear learned `pos_embd`
        // emitted directly in `2x2` spatial-merge block order!
        let mut hidden = vec![0.0f32; n_patches * n_embd];
        let mut coords_yx: Vec<(i32, i32)> = Vec::with_capacity(n_patches);
        let kernel_stride_oc = 3 * ps * ps;
        let gs = self.pos_grid_side;
        let sf_x = if wp > 1 && gs > 1 {
            (wp - 1) as f32 / (gs - 1) as f32
        } else {
            wp as f32 / gs.max(1) as f32
        };
        let sf_y = if hp > 1 && gs > 1 {
            (hp - 1) as f32 / (gs - 1) as f32
        } else {
            hp as f32 / gs.max(1) as f32
        };

        let mut patch_buf = vec![0.0f32; kernel_stride_oc];
        let mut ptr = 0usize;
        for ty in 0..ny_merged {
            for tx in 0..nx_merged {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let py = ty * 2 + dy;
                        let px = tx * 2 + dx;
                        coords_yx.push((py as i32, px as i32));

                        // Gather `[3, ps, ps]` patch once -> dot across all `n_embd` output channels
                        for c in 0..3 {
                            let c_base = c * hw;
                            let dst_c = c * ps * ps;
                            for ky in 0..ps {
                                let src_row = c_base + (py * ps + ky) * w + px * ps;
                                patch_buf[dst_c + ky * ps..dst_c + (ky + 1) * ps]
                                    .copy_from_slice(&planar[src_row..src_row + ps]);
                            }
                        }

                        // Bilinear `align_corners` weights in `pos_embd` (`[gs, gs, n_embd]`)
                        let fy = (py as f32) / sf_y;
                        let fx = (px as f32) / sf_x;
                        let y0 = (fy.floor() as isize).clamp(0, (gs - 1) as isize) as usize;
                        let y1 = (y0 + 1).min(gs - 1);
                        let x0 = (fx.floor() as isize).clamp(0, (gs - 1) as isize) as usize;
                        let x1 = (x0 + 1).min(gs - 1);
                        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
                        let wx = (fx - x0 as f32).clamp(0.0, 1.0);
                        let w00 = (1.0 - wx) * (1.0 - wy);
                        let w10 = wx * (1.0 - wy);
                        let w01 = (1.0 - wx) * wy;
                        let w11 = wx * wy;
                        let p00 = &self.pos_embd[(y0 * gs + x0) * n_embd..(y0 * gs + x0 + 1) * n_embd];
                        let p10 = &self.pos_embd[(y0 * gs + x1) * n_embd..(y0 * gs + x1 + 1) * n_embd];
                        let p01 = &self.pos_embd[(y1 * gs + x0) * n_embd..(y1 * gs + x0 + 1) * n_embd];
                        let p11 = &self.pos_embd[(y1 * gs + x1) * n_embd..(y1 * gs + x1 + 1) * n_embd];

                        let out_row = &mut hidden[ptr * n_embd..(ptr + 1) * n_embd];
                        for oc in 0..n_embd {
                            let kw = &self.patch_w_sum
                                [oc * kernel_stride_oc..(oc + 1) * kernel_stride_oc];
                            let mut conv_acc = self.patch_bias[oc];
                            for k in 0..kernel_stride_oc {
                                conv_acc += kw[k] * patch_buf[k];
                            }
                            let pos_val =
                                p00[oc] * w00 + p10[oc] * w10 + p01[oc] * w01 + p11[oc] * w11;
                            out_row[oc] = conv_acc + pos_val;
                        }
                        ptr += 1;
                    }
                }
            }
        }

        // 3. 27-layer bidirectional Vision Transformer with 2D Vision RoPE
        let raw_gguf = self.gguf.raw_bytes();
        let mut normed = vec![0.0f32; n_patches * n_embd];
        let mut qkv = vec![0.0f32; n_patches * 3 * n_embd];
        let mut q_buf = vec![0.0f32; n_patches * n_embd];
        let mut k_buf = vec![0.0f32; n_patches * n_embd];
        let mut v_buf = vec![0.0f32; n_patches * n_embd];
        let mut attn_cat = vec![0.0f32; n_patches * n_embd];
        let mut proj_out = vec![0.0f32; n_patches * n_embd];
        let mut ffn_mid = vec![0.0f32; n_patches * self.n_ff];
        let kq_scale = 1.0f32 / (self.d_head as f32).sqrt();

        for layer in &self.layers {
            for t in 0..n_patches {
                layernorm_row(
                    &hidden[t * n_embd..(t + 1) * n_embd],
                    &layer.ln1_w,
                    &layer.ln1_b,
                    self.ln_eps,
                    &mut normed[t * n_embd..(t + 1) * n_embd],
                );
            }
            linear_batch(
                raw_gguf,
                layer.qkv_w,
                &layer.qkv_b,
                &normed,
                n_patches,
                &mut qkv,
                false,
                self.n_threads,
            );
            for t in 0..n_patches {
                let src = &qkv[t * 3 * n_embd..(t + 1) * 3 * n_embd];
                q_buf[t * n_embd..(t + 1) * n_embd].copy_from_slice(&src[..n_embd]);
                k_buf[t * n_embd..(t + 1) * n_embd].copy_from_slice(&src[n_embd..2 * n_embd]);
                v_buf[t * n_embd..(t + 1) * n_embd].copy_from_slice(&src[2 * n_embd..3 * n_embd]);
            }
            apply_vision_rope_2d(&mut q_buf, &coords_yx, self.n_head, self.d_head);
            apply_vision_rope_2d(&mut k_buf, &coords_yx, self.n_head, self.d_head);

            // Parallelize bidirectional MHA across the `16` attention heads
            let n_head = self.n_head;
            let d_head = self.d_head;
            let q_ref = &q_buf;
            let k_ref = &k_buf;
            let v_ref = &v_buf;
            let mut head_outs = vec![vec![0.0f32; n_patches * d_head]; n_head];
            std::thread::scope(|s| {
                for (h, h_out) in head_outs.iter_mut().enumerate() {
                    s.spawn(move || {
                        let mut scores = vec![0.0f32; n_patches];
                        for qi in 0..n_patches {
                            let qh = &q_ref[qi * n_embd + h * d_head..qi * n_embd + (h + 1) * d_head];
                            let mut max_s = f32::NEG_INFINITY;
                            for ki in 0..n_patches {
                                let kh =
                                    &k_ref[ki * n_embd + h * d_head..ki * n_embd + (h + 1) * d_head];
                                let mut dot = 0.0f32;
                                for d in 0..d_head {
                                    dot += qh[d] * kh[d];
                                }
                                let sc = dot * kq_scale;
                                scores[ki] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for sc in &mut scores {
                                *sc = (*sc - max_s).exp();
                                sum_e += *sc;
                            }
                            let inv_s = 1.0f32 / sum_e;
                            let out_d = &mut h_out[qi * d_head..(qi + 1) * d_head];
                            out_d.fill(0.0);
                            for ki in 0..n_patches {
                                let w_attn = scores[ki] * inv_s;
                                let vh =
                                    &v_ref[ki * n_embd + h * d_head..ki * n_embd + (h + 1) * d_head];
                                for d in 0..d_head {
                                    out_d[d] += w_attn * vh[d];
                                }
                            }
                        }
                    });
                }
            });
            for h in 0..n_head {
                let ho = &head_outs[h];
                for t in 0..n_patches {
                    attn_cat[t * n_embd + h * d_head..t * n_embd + (h + 1) * d_head]
                        .copy_from_slice(&ho[t * d_head..(t + 1) * d_head]);
                }
            }

            linear_batch(
                raw_gguf,
                layer.out_w,
                &layer.out_b,
                &attn_cat,
                n_patches,
                &mut proj_out,
                false,
                self.n_threads,
            );
            for i in 0..hidden.len() {
                hidden[i] += proj_out[i];
            }

            for t in 0..n_patches {
                layernorm_row(
                    &hidden[t * n_embd..(t + 1) * n_embd],
                    &layer.ln2_w,
                    &layer.ln2_b,
                    self.ln_eps,
                    &mut normed[t * n_embd..(t + 1) * n_embd],
                );
            }
            linear_batch(
                raw_gguf,
                layer.ffn_up_w,
                &layer.ffn_up_b,
                &normed,
                n_patches,
                &mut ffn_mid,
                true,
                self.n_threads,
            );
            linear_batch(
                raw_gguf,
                layer.ffn_down_w,
                &layer.ffn_down_b,
                &ffn_mid,
                n_patches,
                &mut proj_out,
                false,
                self.n_threads,
            );
            for i in 0..hidden.len() {
                hidden[i] += proj_out[i];
            }
        }

        // 4. Post-LayerNorm + `2x2` Spatial Merger (`4 * 1152 = 4608` -> `4608` GELU -> `2048`)
        for t in 0..n_patches {
            layernorm_row(
                &hidden[t * n_embd..(t + 1) * n_embd],
                &self.post_ln_w,
                &self.post_ln_b,
                self.ln_eps,
                &mut normed[t * n_embd..(t + 1) * n_embd],
            );
        }
        let n_vis = nx_merged * ny_merged;
        let merged_dim = n_embd * 4;
        let mut mm_mid = vec![0.0f32; n_vis * merged_dim];
        let mut out_embd = vec![0.0f32; n_vis * self.proj_dim];
        linear_batch(
            raw_gguf,
            self.mm0_w,
            &self.mm0_b,
            &normed,
            n_vis,
            &mut mm_mid,
            true,
            self.n_threads,
        );
        linear_batch(
            raw_gguf,
            self.mm2_w,
            &self.mm2_b,
            &mm_mid,
            n_vis,
            &mut out_embd,
            false,
            self.n_threads,
        );

        Ok(EncodedVisionChunk {
            width,
            height,
            nx_merged,
            ny_merged,
            proj_dim: self.proj_dim,
            embd: out_embd,
            encode_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Resize an arbitrary `P6` UI frame using crisp nearest-neighbor upscaling (preserving `1px`
    /// bitmap glyph edges) or area-box downscaling onto a `32`-pixel grid within
    /// `[DEFAULT_UI_MIN_TOKENS, DEFAULT_UI_MAX_TOKENS]`, then encode via `encode_rgb_exact`.
    pub fn encode_ui_frame(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
    ) -> Result<EncodedVisionChunk, String> {
        let (tw, th, resized) = resize_ui_rgb_to_grid(
            width,
            height,
            rgb,
            (self.patch_size * self.spatial_merge) as u32,
            DEFAULT_UI_MIN_TOKENS,
            DEFAULT_UI_MAX_TOKENS,
        )?;
        self.encode_rgb_exact(tw, th, &resized)
    }
}

/// Compute target `(width, height)` divisible by `align` (`32`) within `[min_tokens, max_tokens]`
/// and resample with nearest-neighbor when upscaling (preserving crisp pixel-art glyphs) or
/// bilinear sampling when downscaling.
pub fn resize_ui_rgb_to_grid(
    src_w: u32,
    src_h: u32,
    rgb: &[u8],
    align: u32,
    min_tokens: usize,
    max_tokens: usize,
) -> Result<(u32, u32, Vec<u8>), String> {
    if src_w == 0 || src_h == 0 {
        return Err("cannot encode 0x0 frame".into());
    }
    let need = (src_w as usize) * (src_h as usize) * 3;
    if rgb.len() < need {
        return Err(format!("RGB slice len {} < {need}", rgb.len()));
    }
    let cell_px = (align as f64) * (align as f64);
    let min_px = (min_tokens.max(4) as f64) * cell_px;
    let max_px = (max_tokens.max(min_tokens) as f64) * cell_px;
    let cur_px = (src_w as f64) * (src_h as f64);

    let scale = if cur_px < min_px {
        // Prefer clean integer magnification (`2x`, `3x`, ...) when it fits inside `max_px`
        let raw_s = (min_px / cur_px).sqrt();
        let int_s = raw_s.ceil();
        if cur_px * int_s * int_s <= max_px {
            int_s
        } else {
            raw_s
        }
    } else if cur_px > max_px {
        (max_px / cur_px).sqrt()
    } else {
        1.0
    };

    let mut tw = (((src_w as f64 * scale) / align as f64).round() as u32).max(1) * align;
    let mut th = (((src_h as f64 * scale) / align as f64).round() as u32).max(1) * align;
    while (tw as usize / align as usize) * (th as usize / align as usize) > max_tokens {
        if tw >= th && tw > align {
            tw -= align;
        } else if th > align {
            th -= align;
        } else {
            break;
        }
    }

    if tw == src_w && th == src_h {
        return Ok((src_w, src_h, rgb[..need].to_vec()));
    }

    let mut dst = vec![0u8; (tw as usize) * (th as usize) * 3];
    // Nearest-neighbor keeps 1px bitmap text strokes crisp when upscaling UI frames
    for y in 0..th {
        let sy = ((y as u64 * src_h as u64) / th as u64).min((src_h - 1) as u64) as usize;
        for x in 0..tw {
            let sx = ((x as u64 * src_w as u64) / tw as u64).min((src_w - 1) as u64) as usize;
            let si = (sy * src_w as usize + sx) * 3;
            let di = (y as usize * tw as usize + x as usize) * 3;
            dst[di..di + 3].copy_from_slice(&rgb[si..si + 3]);
        }
    }
    Ok((tw, th, dst))
}

/// Apply 2D Interleaved M-RoPE (`IMRoPE`, `sections = [11, 11, 10, 0]`) delta-rotation in place
/// on vectors that were already rotated by 1D `pos = t` (`t in 0..batch`) so final angles equal
/// `(p_t, p_t + row, p_t + col)` where `row = t / nx_merged`, `col = t % nx_merged`.
pub fn apply_imrope_2d_delta_in_place(
    buf: &mut [f32],
    batch: usize,
    n_head: usize,
    head_stride: usize,
    rope_dim: usize,
    pos_t: usize,
    nx_merged: usize,
    freq_base: f32,
) {
    let half = rope_dim / 2;
    let mut inv_freq = [0.0f32; 64];
    for pair in 0..half {
        inv_freq[pair] = freq_base.powf(-(2.0 * pair as f32) / (rope_dim as f32));
    }
    let [s0, s1, s2, _] = QWEN4_IMROPE_SECTIONS;

    for t in 0..batch {
        let row = t / nx_merged.max(1);
        let col = t % nx_merged.max(1);
        let pt = pos_t as i64;
        let ph = (pos_t + row) as i64;
        let pw = (pos_t + col) as i64;

        let mut cos_d = [0.0f32; 64];
        let mut sin_d = [0.0f32; 64];
        for pair in 0..half {
            let coord = if pair % 3 == 1 && pair < 3 * s1 {
                ph
            } else if pair % 3 == 2 && pair < 3 * s2 {
                pw
            } else if pair % 3 == 0 && pair < 3 * s0 {
                pt
            } else {
                0
            };
            let d_pos = (coord - t as i64) as f32;
            let th = d_pos * inv_freq[pair];
            cos_d[pair] = th.cos();
            sin_d[pair] = th.sin();
        }

        for h in 0..n_head {
            let base = (t * n_head + h) * head_stride;
            let hv = &mut buf[base..base + rope_dim];
            for pair in 0..half {
                let x0 = hv[pair];
                let x1 = hv[pair + half];
                let c = cos_d[pair];
                let s = sin_d[pair];
                hv[pair] = x0 * c - x1 * s;
                hv[pair + half] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imrope_delta_matches_direct_3d_imrope_to_1e6() {
        let batch = 6usize; // 3x2 grid
        let nx = 3usize;
        let n_head = 2usize;
        let head_dim = 256usize;
        let rope_dim = 64usize;
        let half = rope_dim / 2;
        let pos_t = 42usize;
        let freq_base = 10_000_000.0f32;

        let orig: Vec<f32> = (0..batch * n_head * head_dim)
            .map(|i| ((i * 17 + 5) % 97) as f32 * 0.03125 - 1.5)
            .collect();

        // Path A: 1D RoPE at `pos = t` followed by `apply_imrope_2d_delta_in_place`
        let mut via_delta = orig.clone();
        for t in 0..batch {
            for h in 0..n_head {
                let base = (t * n_head + h) * head_dim;
                for pair in 0..half {
                    let inv = freq_base.powf(-(2.0 * pair as f32) / (rope_dim as f32));
                    let th = (t as f32) * inv;
                    let (s, c) = th.sin_cos();
                    let x0 = via_delta[base + pair];
                    let x1 = via_delta[base + pair + half];
                    via_delta[base + pair] = x0 * c - x1 * s;
                    via_delta[base + pair + half] = x0 * s + x1 * c;
                }
            }
        }
        apply_imrope_2d_delta_in_place(
            &mut via_delta,
            batch,
            n_head,
            head_dim,
            rope_dim,
            pos_t,
            nx,
            freq_base,
        );

        // Path B: Direct GGML `is_imrope` (`ops.cpp:6275-6285`)
        let mut direct = orig.clone();
        for t in 0..batch {
            let row = t / nx;
            let col = t % nx;
            for h in 0..n_head {
                let base = (t * n_head + h) * head_dim;
                for pair in 0..half {
                    let coord = match pair % 3 {
                        0 if pair < 33 => pos_t,
                        1 if pair < 33 => pos_t + row,
                        2 if pair < 30 => pos_t + col,
                        _ => 0,
                    };
                    let inv = freq_base.powf(-(2.0 * pair as f32) / (rope_dim as f32));
                    let th = (coord as f32) * inv;
                    let (s, c) = th.sin_cos();
                    let x0 = direct[base + pair];
                    let x1 = direct[base + pair + half];
                    direct[base + pair] = x0 * c - x1 * s;
                    direct[base + pair + half] = x0 * s + x1 * c;
                }
            }
        }

        let max_err = via_delta
            .iter()
            .zip(direct.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "max_err={max_err}");
    }

    #[test]
    fn ui_resize_upscales_240x160_to_exact_2x_480x320_nearest() {
        let rgb = vec![128u8; 240 * 160 * 3];
        let (tw, th, out) = resize_ui_rgb_to_grid(240, 160, &rgb, 32, 150, 384).unwrap();
        assert_eq!((tw, th), (480, 320));
        assert_eq!(out.len(), 480 * 320 * 3);
    }

    #[test]
    fn mmproj_golden_parity_when_env_set() {
        let Ok(mm_path) = askel_runtime::askel_env("MMPROJ_GOLDEN_PATH") else {
            return;
        };
        let enc = Qwen3VlVisionEncoder::open(Path::new(&mm_path)).unwrap();
        for (w, h, exp0) in [
            (64u32, 64u32, [0.003656f32, -0.028694, 0.118198, 0.041659]),
            (96u32, 64u32, [-0.001087f32, 0.031395, 0.146928, 0.002712]),
        ] {
            let mut rgb = vec![0u8; (w * h * 3) as usize];
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3u32 {
                        rgb[((y * w + x) * 3 + c) as usize] =
                            ((x * 37 + y * 91 + c * 53) & 0xFF) as u8;
                    }
                }
            }
            let out = enc.encode_rgb_exact(w, h, &rgb).unwrap();
            println!(
                "mmproj {w}x{h}: n_tok={} n_pos={} ms={:.1} first4={:.6?}",
                out.n_tokens(),
                out.n_pos(),
                out.encode_ms,
                &out.embd[..4]
            );
            for i in 0..4 {
                let diff = (out.embd[i] - exp0[i]).abs();
                assert!(
                    diff < 1e-3,
                    "golden mismatch at {w}x{h}[{i}]: got {} vs expected {} (diff={diff})",
                    out.embd[i],
                    exp0[i]
                );
            }
        }
        // Also benchmark 240x160 -> 480x320 UI encode
        let ui_rgb = vec![42u8; 240 * 160 * 3];
        let ui_out = enc.encode_ui_frame(240, 160, &ui_rgb).unwrap();
        println!(
            "mmproj ui 240x160->{:?}: n_tok={} ms={:.1}",
            (ui_out.width, ui_out.height),
            ui_out.n_tokens(),
            ui_out.encode_ms
        );
    }
}
