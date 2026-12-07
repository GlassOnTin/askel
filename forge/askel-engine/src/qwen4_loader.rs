//! Official `Qwen4` / `Qwen4-35B-A3B` GGUF Split-Shard, Fused-Tensor, Multi-Type Upload,
//! and Engram (`per_layer_token_embd.weight`) Loader Helpers (`V41`).
//!
//! Keeps `engine.rs` modular and well under its LOC cap while supporting BOTH:
//! - `Qwen3.8-Flash-Next` (`125B`, single-file GGUF, `512` experts, unfused tensors)
//! - Official `Qwen4-35B-A3B` (`UD-Q4_K_XL` & `UD-Q8_K_XL`, 2-shard split / `--ple`, `256` experts,
//!   fused `hc_{attn,ffn}_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`, `F16` `ple_conv1d`,
//!   `IQ4_NL`/`Q8_0` `token_embd`, and multi-type `per_layer_token_embd.weight`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use askel_runtime::gguf::{GgmlType, GgufFile};
use askel_runtime::quant_k::{dequant_row_ggml, row_byte_stride};
use askel_runtime::qwen_engine::f16_to_f32;

use crate::cuda_driver::{CudaContext, DevBuf};
use crate::kernels::{GpuHcMixer, GpuTensor};

/// Convert an `F32`, `F16`, or `BF16` byte slice into owned `Vec<f32>`.
pub fn convert_tensor_bytes_to_f32(ggml_type: GgmlType, slice: &[u8]) -> Result<Vec<f32>, String> {
    match ggml_type {
        GgmlType::F32 => {
            if slice.len() % 4 != 0 {
                return Err(format!("F32 tensor byte length {} not divisible by 4", slice.len()));
            }
            let n = slice.len() / 4;
            let mut out = Vec::with_capacity(n);
            for c in slice.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        GgmlType::F16 => {
            if slice.len() % 2 != 0 {
                return Err(format!("F16 tensor byte length {} not divisible by 2", slice.len()));
            }
            let n = slice.len() / 2;
            let mut out = Vec::with_capacity(n);
            for c in slice.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        GgmlType::Bf16 => {
            if slice.len() % 2 != 0 {
                return Err(format!("BF16 tensor byte length {} not divisible by 2", slice.len()));
            }
            let n = slice.len() / 2;
            let mut out = Vec::with_capacity(n);
            for c in slice.chunks_exact(2) {
                let u = u16::from_le_bytes([c[0], c[1]]);
                out.push(f32::from_bits((u as u32) << 16));
            }
            Ok(out)
        }
        other => Err(format!(
            "upload_f32_tensor unsupported ggml_type {other:?} (expected F32, F16, or Bf16)"
        )),
    }
}

/// Upload a GPU tensor as raw bytes with `GgmlType` metadata and evict its host mmap pages.
pub(crate) fn upload_gpu_tensor<'ctx>(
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

/// Upload an `F32` (or `F16`/`BF16`, converted to `F32`) GPU tensor and evict host mmap pages.
pub(crate) fn upload_f32_tensor<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    name: &str,
) -> Result<DevBuf<'ctx>, String> {
    let (info, slice) = gguf.tensor_bytes(name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let len = slice.len();
    let buf = match info.ggml_type {
        GgmlType::F32 => ctx.upload_bytes(slice)?,
        GgmlType::F16 | GgmlType::Bf16 => {
            let f32_vals = convert_tensor_bytes_to_f32(info.ggml_type, slice)?;
            let byte_view = unsafe {
                std::slice::from_raw_parts(f32_vals.as_ptr() as *const u8, f32_vals.len() * 4)
            };
            ctx.upload_bytes(byte_view)?
        }
        other => {
            return Err(format!(
                "tensor '{name}' has unsupported type {other:?} for upload_f32_tensor"
            ));
        }
    };
    gguf.evict_range(off, len);
    Ok(buf)
}

/// Split a fused row-major quantized tensor (`[n_cols, rows_a + rows_b]`) into two contiguous
/// byte slices `(part_a, part_b)` using exact GGML row byte stride.
pub fn split_fused_tensor_slices<'a>(
    ggml_type: GgmlType,
    slice: &'a [u8],
    n_cols: usize,
    rows_a: usize,
    rows_b: usize,
) -> Result<(&'a [u8], &'a [u8]), String> {
    let rb = row_byte_stride(ggml_type, n_cols)?;
    let bytes_a = rows_a
        .checked_mul(rb)
        .ok_or("split_fused_tensor_slices bytes_a overflow")?;
    let bytes_b = rows_b
        .checked_mul(rb)
        .ok_or("split_fused_tensor_slices bytes_b overflow")?;
    let total = bytes_a
        .checked_add(bytes_b)
        .ok_or("split_fused_tensor_slices total overflow")?;
    if slice.len() < total {
        return Err(format!(
            "fused tensor byte len {} < required {} ({} + {} rows x {} B/row, {:?})",
            slice.len(),
            total,
            rows_a,
            rows_b,
            rb,
            ggml_type
        ));
    }
    Ok((&slice[..bytes_a], &slice[bytes_a..total]))
}

/// Upload a fused `[n_cols, rows_a + rows_b]` tensor split into `(GpuTensor_a, GpuTensor_b)`.
pub(crate) fn upload_split_pair<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    merged_name: &str,
    n_cols: usize,
    rows_a: usize,
    rows_b: usize,
) -> Result<(GpuTensor<'ctx>, GpuTensor<'ctx>), String> {
    let (info, slice) = gguf.tensor_bytes(merged_name)?;
    let base_ptr = gguf.raw_bytes().as_ptr() as usize;
    let off = (slice.as_ptr() as usize) - base_ptr;
    let len = slice.len();
    let (sa, sb) = split_fused_tensor_slices(info.ggml_type, slice, n_cols, rows_a, rows_b)?;
    let buf_a = ctx.upload_bytes(sa)?;
    let buf_b = ctx.upload_bytes(sb)?;
    gguf.evict_range(off, len);
    Ok((
        GpuTensor {
            buf: buf_a,
            ggml_type: info.ggml_type,
        },
        GpuTensor {
            buf: buf_b,
            ggml_type: info.ggml_type,
        },
    ))
}

/// Upload an HC mixer supporting both fused `hc_{attn,ffn}_down_inject.weight` (`[hc_dim, hc_lr + hc_mult]`)
/// and separate `down` + `inject` weights.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_hc_mixer<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    norm_name: &str,
    down_name: &str,
    up_name: &str,
    inject_name: Option<&str>,
    hc_dim: usize,
    hc_low_rank: usize,
    hc_mult: usize,
) -> Result<GpuHcMixer<'ctx>, String> {
    let norm = upload_f32_tensor(ctx, gguf, norm_name)?;
    let up = upload_gpu_tensor(ctx, gguf, up_name)?;
    if inject_name.is_some() {
        let down_inject_name = down_name.replace("_down.weight", "_down_inject.weight");
        if down_inject_name != down_name && gguf.tensors.contains_key(&down_inject_name) {
            let (down, inject) = upload_split_pair(
                ctx,
                gguf,
                &down_inject_name,
                hc_dim,
                hc_low_rank,
                hc_mult,
            )?;
            return Ok(GpuHcMixer {
                norm,
                down,
                up,
                inject: Some(inject),
            });
        }
    }
    Ok(GpuHcMixer {
        norm,
        down: upload_gpu_tensor(ctx, gguf, down_name)?,
        up,
        inject: match inject_name {
            Some(n) => Some(upload_gpu_tensor(ctx, gguf, n)?),
            None => None,
        },
    })
}

/// Upload SSM `attn_qkv` and `attn_gate`, supporting fused `blk.{il}.attn_qkv_gate.weight`
/// (`[n_embd, qkv_dim + ssm_inner_size]`) or separate `attn_qkv.weight` + `attn_gate.weight`.
pub(crate) fn upload_ssm_qkv_and_gate<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    il: usize,
    n_embd: usize,
    qkv_dim: usize,
    ssm_inner_size: usize,
) -> Result<(GpuTensor<'ctx>, GpuTensor<'ctx>), String> {
    let fused = format!("blk.{il}.attn_qkv_gate.weight");
    if gguf.tensors.contains_key(&fused) {
        return upload_split_pair(ctx, gguf, &fused, n_embd, qkv_dim, ssm_inner_size);
    }
    Ok((
        upload_gpu_tensor(ctx, gguf, &format!("blk.{il}.attn_qkv.weight"))?,
        upload_gpu_tensor(ctx, gguf, &format!("blk.{il}.attn_gate.weight"))?,
    ))
}

/// Upload SSM `ssm_alpha` and `ssm_beta`, supporting fused `blk.{il}.ssm_beta_alpha.weight`
/// (`[n_embd, 2 * tsr]`: **FIRST `tsr` rows = `ssm_beta`**, **SECOND `tsr` rows = `ssm_alpha`**
/// per upstream `qwen4exp.cpp:1125-1128`) or separate `ssm_alpha.weight` + `ssm_beta.weight`.
///
/// Returns `(ssm_alpha, ssm_beta)`.
pub(crate) fn upload_ssm_alpha_and_beta<'ctx>(
    ctx: &'ctx CudaContext,
    gguf: &GgufFile,
    il: usize,
    n_embd: usize,
    ssm_time_step_rank: usize,
) -> Result<(GpuTensor<'ctx>, GpuTensor<'ctx>), String> {
    let fused = format!("blk.{il}.ssm_beta_alpha.weight");
    if gguf.tensors.contains_key(&fused) {
        let (beta, alpha) =
            upload_split_pair(ctx, gguf, &fused, n_embd, ssm_time_step_rank, ssm_time_step_rank)?;
        return Ok((alpha, beta));
    }
    Ok((
        upload_gpu_tensor(ctx, gguf, &format!("blk.{il}.ssm_alpha.weight"))?,
        upload_gpu_tensor(ctx, gguf, &format!("blk.{il}.ssm_beta.weight"))?,
    ))
}

/// Resolve the sibling shard-2 path for a split GGUF filename ending in `-00001-of-<NNNNN>.gguf`.
pub fn split_shard2_candidate(main_path: &Path) -> Option<PathBuf> {
    let fname = main_path.file_name()?.to_str()?;
    let needle = "-00001-of-";
    let idx = fname.rfind(needle)?;
    let suffix = &fname[idx + needle.len()..];
    if !suffix.ends_with(".gguf") {
        return None;
    }
    let shard2_name = format!("{}-00002-of-{}", &fname[..idx], suffix);
    Some(main_path.with_file_name(shard2_name))
}

/// Discover and open the companion GGUF holding `per_layer_token_embd.weight`:
/// 1. Explicit `explicit_ple` path or `ASKEL_PLE` (`CRUCIBLE_PLE` fallback) env var takes precedence (allows custom Engram swaps).
/// 2. If `main_gguf` already contains `per_layer_token_embd.weight`, return `Some(Arc::clone(main_gguf))`.
/// 3. If `main_gguf.path` matches `*-00001-of-<N>.gguf` and sibling `*-00002-of-<N>.gguf` exists,
///    open it via read-only `mmap` (`0 MiB` VRAM).
pub fn discover_ple_companion_gguf(
    main_gguf: &Arc<GgufFile>,
    explicit_ple: Option<&Path>,
) -> Result<Option<Arc<GgufFile>>, String> {
    if let Some(p) = explicit_ple {
        return Ok(Some(Arc::new(GgufFile::open(p)?)));
    }
    if let Ok(env_p) = askel_runtime::askel_env("PLE") {
        let t = env_p.trim();
        if !t.is_empty() {
            return Ok(Some(Arc::new(GgufFile::open(Path::new(t))?)));
        }
    }
    if main_gguf.tensors.contains_key("per_layer_token_embd.weight") {
        return Ok(Some(Arc::clone(main_gguf)));
    }
    if let Some(ref main_path) = main_gguf.path {
        if let Some(cand) = split_shard2_candidate(main_path) {
            if cand.is_file() {
                return Ok(Some(Arc::new(GgufFile::open(&cand)?)));
            }
        }
    }
    Ok(None)
}

/// Dequantize one row from a quantized embedding or PLE table (`IQ4_NL`, `Q8_0`, `Q5_1`, `Q5_0`,
/// `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `BF16`, `F16`, `F32`) into `dst`.
#[inline]
pub fn dequant_table_row(
    ggml_type: GgmlType,
    row_bytes: &[u8],
    dst: &mut [f32],
) -> Result<(), String> {
    dequant_row_ggml(ggml_type, row_bytes, dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_shard2_candidate_resolves_standard_split_patterns() {
        let p = Path::new("/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        assert_eq!(
            split_shard2_candidate(p),
            Some(PathBuf::from(
                "/models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            ))
        );
        let p5 = Path::new("/models/foo-00001-of-00005.gguf");
        assert_eq!(
            split_shard2_candidate(p5),
            Some(PathBuf::from("/models/foo-00002-of-00005.gguf"))
        );
        assert_eq!(split_shard2_candidate(Path::new("/models/single.gguf")), None);
    }

    #[test]
    fn convert_f16_and_bf16_to_f32_is_exact() {
        // F16: 1.0 = 0x3C00, -2.5 = 0xC100
        let f16_bytes = [0x00u8, 0x3C, 0x00, 0xC1];
        let v16 = convert_tensor_bytes_to_f32(GgmlType::F16, &f16_bytes).unwrap();
        assert_eq!(v16, vec![1.0f32, -2.5f32]);

        // BF16: 1.5 = 0x3FC0, -0.5 = 0xBF00
        let bf16_bytes = [0xC0u8, 0x3F, 0x00, 0xBF];
        let vbf = convert_tensor_bytes_to_f32(GgmlType::Bf16, &bf16_bytes).unwrap();
        assert_eq!(vbf, vec![1.5f32, -0.5f32]);
    }

    #[test]
    fn split_fused_tensor_slices_matches_exact_q8_0_and_bf16_strides() {
        // ssm_beta_alpha: [2048, 64] Q8_0 -> 32 beta rows then 32 alpha rows
        let rb = row_byte_stride(GgmlType::Q8_0, 2048).unwrap();
        assert_eq!(rb, (2048 / 32) * 34);
        let mut raw = vec![0u8; 64 * rb];
        raw[0] = 0xBB; // first byte of row 0 (beta)
        raw[32 * rb] = 0xAA; // first byte of row 32 (alpha)
        let (beta, alpha) = split_fused_tensor_slices(GgmlType::Q8_0, &raw, 2048, 32, 32).unwrap();
        assert_eq!(beta.len(), 32 * rb);
        assert_eq!(alpha.len(), 32 * rb);
        assert_eq!(beta[0], 0xBB);
        assert_eq!(alpha[0], 0xAA);

        // hc_attn_down_inject: [8192, 256 + 4] Q8_0
        let hc_rb = row_byte_stride(GgmlType::Q8_0, 8192).unwrap();
        let mut hc_raw = vec![0u8; 260 * hc_rb];
        hc_raw[0] = 0x11;
        hc_raw[256 * hc_rb] = 0x22;
        let (down, inject) =
            split_fused_tensor_slices(GgmlType::Q8_0, &hc_raw, 8192, 256, 4).unwrap();
        assert_eq!(down.len(), 256 * hc_rb);
        assert_eq!(inject.len(), 4 * hc_rb);
        assert_eq!(down[0], 0x11);
        assert_eq!(inject[0], 0x22);
    }

    #[test]
    fn dequant_table_row_supports_iq4_nl_q8_0_q5_1_bf16_f16_f32() {
        let mut out = [0.0f32; 32];
        // Q8_0: d=1.0 (0x3C00), qs=[1, -2, ...]
        let mut q8 = [0u8; 34];
        q8[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q8[2] = 1u8;
        q8[3] = (-2i8) as u8;
        dequant_table_row(GgmlType::Q8_0, &q8, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -2.0);

        // IQ4_NL: d=1.0 (0x3C00), zero nibbles -> kvalues_iq4nl[0] = -127.0
        let mut iq4 = [0u8; 18];
        iq4[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        dequant_table_row(GgmlType::Iq4Nl, &iq4, &mut out).unwrap();
        assert_eq!(out[0], -127.0);
        assert_eq!(out[16], -127.0);

        // Q5_1: d=0.0, m=3.0 (0x4200) -> all 3.0
        let mut q51 = [0u8; 24];
        q51[2..4].copy_from_slice(&0x4200u16.to_le_bytes());
        dequant_table_row(GgmlType::Q5_1, &q51, &mut out).unwrap();
        assert_eq!(out[0], 3.0);
        assert_eq!(out[31], 3.0);

        // BF16: 32 x 2.0 (0x4000)
        let mut bf = [0u8; 64];
        for i in 0..32 {
            bf[i * 2..i * 2 + 2].copy_from_slice(&0x4000u16.to_le_bytes());
        }
        dequant_table_row(GgmlType::Bf16, &bf, &mut out).unwrap();
        assert_eq!(out[0], 2.0);
        assert_eq!(out[31], 2.0);
    }
}
