//! Pure-Rust + targeted `AVX-512` (`avx512f + avx512dq + avx512bw + fma`) dequantization
//! and fused dot/GEMV kernels for GGML K-quants & dense formats used by `Qwen3.8-Flash-Next`:
//!
//! - `Q4_K` (`256` elems / `144` bytes per super-block; `blk.*.ffn_{gate,up}_exps`, `blk.48.*`)
//! - `Q5_1` (`32` elems / `24` bytes per block; `blk.0..47.ffn_down_exps`)
//! - `Q6_K` (`256` elems / `210` bytes per super-block; `blk.48.attn_v`, `blk.48.hc_ffn_down`)
//! - `BF16` (`1` elem / `2` bytes; `blk.{3,48}.indexer.{q,k}_proj`)
//! - `Q8_0` (delegated to [`crate::qwen_engine`]) and `F32` (routers, norms, SSM projections).
//!
//! Block layouts match `llama.cpp` `ggml/src/ggml-quants.c` (`dequantize_row_q4_K`,
//! `dequantize_row_q5_1`, `dequantize_row_q6_K`, `get_scale_min_k4`) bit-for-bit.

use crate::gguf::GgmlType;
use crate::qwen_engine::{dot_q8_0_f32, dot_q8_0_f32_scalar, f16_to_f32};

pub const QK_K: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q5_0_BLOCK_ELEMS: usize = 32;
pub const Q5_0_BLOCK_BYTES: usize = 22;
pub const Q5_1_BLOCK_ELEMS: usize = 32;
pub const Q5_1_BLOCK_BYTES: usize = 24;
pub const IQ4_NL_BLOCK_ELEMS: usize = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// Exact GGML non-linear 4-bit lookup table (`kvalues_iq4nl[16]`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact GGML `get_scale_min_k4(j, q, &d, &m)` for 6-bit packed K-quant scales/mins.
#[inline(always)]
pub fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq")]
#[inline]
unsafe fn hsum_m512(v: core::arch::x86_64::__m512) -> f32 {
    use core::arch::x86_64::*;
    let lo256 = _mm512_castps512_ps256(v);
    let hi256 = _mm512_extractf32x8_ps::<1>(v);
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
pub fn has_avx512_quant() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Runtime-cached Armv8.2-A `dotprod` (`SDOT` / `vdotq_s32`, Cortex-A76 / Apple Silicon / Neoverse) probe.
#[inline]
pub fn has_aarch64_dotprod() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static CACHED: AtomicU8 = AtomicU8::new(0);
        match CACHED.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = std::arch::is_aarch64_feature_detected!("dotprod");
                CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

// ===========================================================================
// 1. Q4_K (256 elements, 144 bytes/super-block)
//    Layout: [d: f16 (2B), dmin: f16 (2B), scales: [u8; 12], qs: [u8; 128]]
// ===========================================================================

/// Reference GGML `Q4_K` row dequantization (`out.len() % 256 == 0`).
pub fn dequant_q4_k_row(row_q4k: &[u8], out: &mut [f32]) {
    let nb = out.len() / QK_K;
    for i in 0..nb {
        let blk = &row_q4k[i * Q4_K_BLOCK_BYTES..(i + 1) * Q4_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let min = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qs = &blk[16..144];
        let y = &mut out[i * QK_K..(i + 1) * QK_K];

        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1_u) = get_scale_min_k4(is, scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = min * (m1_u as f32);
            let d2 = d * (sc2 as f32);
            let m2 = min * (m2_u as f32);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let y_base = chunk * 64;
            for l in 0..32 {
                y[y_base + l] = d1 * ((q[l] & 0x0F) as f32) - m1;
            }
            for l in 0..32 {
                y[y_base + 32 + l] = d2 * ((q[l] >> 4) as f32) - m2;
            }
            is += 2;
        }
    }
}

/// Scalar reference `Q4_K` dot product against FP32 activation `x`.
#[inline]
pub fn dot_q4_k_f32_scalar(row_q4k: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / QK_K;
    let mut total = 0.0f32;
    for i in 0..nb {
        let blk = &row_q4k[i * Q4_K_BLOCK_BYTES..(i + 1) * Q4_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let min = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qs = &blk[16..144];
        let xb = &x[i * QK_K..(i + 1) * QK_K];

        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1_u) = get_scale_min_k4(is, scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = min * (m1_u as f32);
            let d2 = d * (sc2 as f32);
            let m2 = min * (m2_u as f32);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let x_lo = &xb[chunk * 64..chunk * 64 + 32];
            let x_hi = &xb[chunk * 64 + 32..chunk * 64 + 64];

            let mut s1_q = 0.0f32;
            let mut s1_x = 0.0f32;
            let mut s2_q = 0.0f32;
            let mut s2_x = 0.0f32;
            for l in 0..32 {
                let qb = q[l];
                s1_q += ((qb & 0x0F) as f32) * x_lo[l];
                s1_x += x_lo[l];
                s2_q += ((qb >> 4) as f32) * x_hi[l];
                s2_x += x_hi[l];
            }
            total += d1 * s1_q - m1 * s1_x + d2 * s2_q - m2 * s2_x;
            is += 2;
        }
    }
    total
}

/// Targeted `AVX-512` fused `Q4_K` dot product (16 FP32 lanes/op, zero intermediate buffers).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "avx512bw", enable = "fma")]
pub unsafe fn dot_q4_k_f32_avx512(row_q4k: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;

    let nb = x.len() / QK_K;
    let base_w = row_q4k.as_ptr();
    let base_x = x.as_ptr();
    let mask_lo = _mm512_set1_epi32(0x0F);
    let mut vacc = _mm512_setzero_ps();

    for i in 0..nb {
        let blk_ptr = unsafe { base_w.add(i * Q4_K_BLOCK_BYTES) };
        let d = f16_to_f32(unsafe { (blk_ptr as *const u16).read_unaligned() });
        let min = f16_to_f32(unsafe { (blk_ptr.add(2) as *const u16).read_unaligned() });
        let scales = unsafe { *(blk_ptr.add(4) as *const [u8; 12]) };
        let qs_ptr = unsafe { blk_ptr.add(16) };
        let xb_ptr = unsafe { base_x.add(i * QK_K) };

        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1_u) = get_scale_min_k4(is, &scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, &scales);
            let vd1 = _mm512_set1_ps(d * (sc1 as f32));
            let vm1 = _mm512_set1_ps(-(min * (m1_u as f32)));
            let vd2 = _mm512_set1_ps(d * (sc2 as f32));
            let vm2 = _mm512_set1_ps(-(min * (m2_u as f32)));

            let q_ptr = unsafe { qs_ptr.add(chunk * 32) };
            let x_lo_ptr = unsafe { xb_ptr.add(chunk * 64) };
            let x_hi_ptr = unsafe { xb_ptr.add(chunk * 64 + 32) };

            // First 16 bytes -> 16 low-nibble + 16 high-nibble weights
            let q0_u8 = unsafe { _mm_loadu_si128(q_ptr as *const __m128i) };
            let q1_u8 = unsafe { _mm_loadu_si128(q_ptr.add(16) as *const __m128i) };
            let q0_i32 = _mm512_cvtepu8_epi32(q0_u8);
            let q1_i32 = _mm512_cvtepu8_epi32(q1_u8);

            let q0_lo = _mm512_cvtepi32_ps(_mm512_and_si512(q0_i32, mask_lo));
            let q1_lo = _mm512_cvtepi32_ps(_mm512_and_si512(q1_i32, mask_lo));
            let q0_hi = _mm512_cvtepi32_ps(_mm512_srli_epi32::<4>(q0_i32));
            let q1_hi = _mm512_cvtepi32_ps(_mm512_srli_epi32::<4>(q1_i32));

            let xl0 = unsafe { _mm512_loadu_ps(x_lo_ptr) };
            let xl1 = unsafe { _mm512_loadu_ps(x_lo_ptr.add(16)) };
            let xh0 = unsafe { _mm512_loadu_ps(x_hi_ptr) };
            let xh1 = unsafe { _mm512_loadu_ps(x_hi_ptr.add(16)) };

            let sum_q_lo = _mm512_fmadd_ps(q1_lo, xl1, _mm512_mul_ps(q0_lo, xl0));
            let sum_x_lo = _mm512_add_ps(xl0, xl1);
            vacc = _mm512_fmadd_ps(sum_q_lo, vd1, vacc);
            vacc = _mm512_fmadd_ps(sum_x_lo, vm1, vacc);

            let sum_q_hi = _mm512_fmadd_ps(q1_hi, xh1, _mm512_mul_ps(q0_hi, xh0));
            let sum_x_hi = _mm512_add_ps(xh0, xh1);
            vacc = _mm512_fmadd_ps(sum_q_hi, vd2, vacc);
            vacc = _mm512_fmadd_ps(sum_x_hi, vm2, vacc);

            is += 2;
        }
    }

    unsafe { hsum_m512(vacc) }
}

/// Baseline ARMv8-A `NEON` fused `Q4_K × FP32` dot product (`vfmaq_f32` + `vaddvq_f32`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn dot_q4_k_f32_neon(row_q4k: &[u8], x: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let nb = x.len() / QK_K;
    let base_w = row_q4k.as_ptr();
    let base_x = x.as_ptr();
    let mask_lo = vdupq_n_u8(0x0F);
    let mut vacc = vdupq_n_f32(0.0);

    for i in 0..nb {
        let blk_ptr = unsafe { base_w.add(i * Q4_K_BLOCK_BYTES) };
        let d = f16_to_f32(unsafe { (blk_ptr as *const u16).read_unaligned() });
        let min = f16_to_f32(unsafe { (blk_ptr.add(2) as *const u16).read_unaligned() });
        let scales = unsafe { *(blk_ptr.add(4) as *const [u8; 12]) };
        let qs_ptr = unsafe { blk_ptr.add(16) };
        let xb_ptr = unsafe { base_x.add(i * QK_K) };

        let mut is = 0usize;
        for chunk in 0..4usize {
            let (sc1, m1_u) = get_scale_min_k4(is, &scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, &scales);
            let vd1 = vdupq_n_f32(d * (sc1 as f32));
            let vm1 = vdupq_n_f32(-(min * (m1_u as f32)));
            let vd2 = vdupq_n_f32(d * (sc2 as f32));
            let vm2 = vdupq_n_f32(-(min * (m2_u as f32)));

            let q_ptr = unsafe { qs_ptr.add(chunk * 32) };
            let x_lo = unsafe { xb_ptr.add(chunk * 64) };
            let x_hi = unsafe { xb_ptr.add(chunk * 64 + 32) };

            let mut sq_lo = vdupq_n_f32(0.0);
            let mut sx_lo = vdupq_n_f32(0.0);
            let mut sq_hi = vdupq_n_f32(0.0);
            let mut sx_hi = vdupq_n_f32(0.0);

            for h in 0..2usize {
                let q16 = unsafe { vld1q_u8(q_ptr.add(h * 16)) };
                let lo_u16 = vmovl_u8(vget_low_u8(vandq_u8(q16, mask_lo)));
                let lo_u16_h = vmovl_high_u8(vandq_u8(q16, mask_lo));
                let hi_u8 = vshrq_n_u8::<4>(q16);
                let hi_u16 = vmovl_u8(vget_low_u8(hi_u8));
                let hi_u16_h = vmovl_high_u8(hi_u8);

                let xl0 = unsafe { vld1q_f32(x_lo.add(h * 16)) };
                let xl1 = unsafe { vld1q_f32(x_lo.add(h * 16 + 4)) };
                let xl2 = unsafe { vld1q_f32(x_lo.add(h * 16 + 8)) };
                let xl3 = unsafe { vld1q_f32(x_lo.add(h * 16 + 12)) };
                sq_lo = vfmaq_f32(sq_lo, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16))), xl0);
                sq_lo = vfmaq_f32(sq_lo, vcvtq_f32_u32(vmovl_high_u16(lo_u16)), xl1);
                sq_lo = vfmaq_f32(sq_lo, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_h))), xl2);
                sq_lo = vfmaq_f32(sq_lo, vcvtq_f32_u32(vmovl_high_u16(lo_u16_h)), xl3);
                sx_lo = vaddq_f32(sx_lo, vaddq_f32(vaddq_f32(xl0, xl1), vaddq_f32(xl2, xl3)));

                let xh0 = unsafe { vld1q_f32(x_hi.add(h * 16)) };
                let xh1 = unsafe { vld1q_f32(x_hi.add(h * 16 + 4)) };
                let xh2 = unsafe { vld1q_f32(x_hi.add(h * 16 + 8)) };
                let xh3 = unsafe { vld1q_f32(x_hi.add(h * 16 + 12)) };
                sq_hi = vfmaq_f32(sq_hi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16))), xh0);
                sq_hi = vfmaq_f32(sq_hi, vcvtq_f32_u32(vmovl_high_u16(hi_u16)), xh1);
                sq_hi = vfmaq_f32(sq_hi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_h))), xh2);
                sq_hi = vfmaq_f32(sq_hi, vcvtq_f32_u32(vmovl_high_u16(hi_u16_h)), xh3);
                sx_hi = vaddq_f32(sx_hi, vaddq_f32(vaddq_f32(xh0, xh1), vaddq_f32(xh2, xh3)));
            }

            vacc = vfmaq_f32(vacc, sq_lo, vd1);
            vacc = vfmaq_f32(vacc, sx_lo, vm1);
            vacc = vfmaq_f32(vacc, sq_hi, vd2);
            vacc = vfmaq_f32(vacc, sx_hi, vm2);
            is += 2;
        }
    }
    vaddvq_f32(vacc)
}

#[inline]
pub fn dot_q4_k_f32(row_q4k: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_q4_k_f32_avx512(row_q4k, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_q4_k_f32_neon(row_q4k, x) };
    }
    #[allow(unreachable_code)]
    dot_q4_k_f32_scalar(row_q4k, x)
}

// ===========================================================================
// 2. Q5_1 (32 elements, 24 bytes/block)
//    Layout: [d: f16 (2B), m: f16 (2B), qh: u32 (4B), qs: [u8; 16]]
// ===========================================================================

/// Reference GGML `Q5_1` row dequantization (`out.len() % 32 == 0`).
pub fn dequant_q5_1_row(row_q5_1: &[u8], out: &mut [f32]) {
    let nb = out.len() / Q5_1_BLOCK_ELEMS;
    for i in 0..nb {
        let blk = &row_q5_1[i * Q5_1_BLOCK_BYTES..(i + 1) * Q5_1_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let y = &mut out[i * 32..i * 32 + 32];
        for j in 0..16 {
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let q0 = ((qs[j] & 0x0F) as u32) | xh_0;
            let q1 = ((qs[j] >> 4) as u32) | xh_1;
            y[j] = (q0 as f32) * d + m;
            y[j + 16] = (q1 as f32) * d + m;
        }
    }
}

/// Scalar reference `Q5_1` dot product against FP32 activation `x`.
#[inline]
pub fn dot_q5_1_f32_scalar(row_q5_1: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / Q5_1_BLOCK_ELEMS;
    let mut total = 0.0f32;
    for i in 0..nb {
        let blk = &row_q5_1[i * Q5_1_BLOCK_BYTES..(i + 1) * Q5_1_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let xb = &x[i * 32..i * 32 + 32];
        let mut sum_qx = 0.0f32;
        let mut sum_x = 0.0f32;
        for j in 0..16 {
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let q0 = (((qs[j] & 0x0F) as u32) | xh_0) as f32;
            let q1 = (((qs[j] >> 4) as u32) | xh_1) as f32;
            sum_qx += q0 * xb[j] + q1 * xb[j + 16];
            sum_x += xb[j] + xb[j + 16];
        }
        total += d * sum_qx + m * sum_x;
    }
    total
}

/// Targeted `AVX-512` fused `Q5_1` dot product (unpacks all 32 5-bit weights in branchless SIMD).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "avx512bw", enable = "fma")]
pub unsafe fn dot_q5_1_f32_avx512(row_q5_1: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;

    let nb = x.len() / Q5_1_BLOCK_ELEMS;
    let base_w = row_q5_1.as_ptr();
    let base_x = x.as_ptr();

    let mask_lo = _mm512_set1_epi32(0x0F);
    let bit_16 = _mm512_set1_epi32(0x10);
    // Bit positions in `qh`: lanes 0..15 read bits 0..15; lanes 16..31 read bits 16..31.
    let shifts_lo = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let shifts_hi = _mm512_setr_epi32(
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    );
    let mut vacc = _mm512_setzero_ps();

    for i in 0..nb {
        let blk_ptr = unsafe { base_w.add(i * Q5_1_BLOCK_BYTES) };
        let vd = _mm512_set1_ps(f16_to_f32(unsafe {
            (blk_ptr as *const u16).read_unaligned()
        }));
        let vm = _mm512_set1_ps(f16_to_f32(unsafe {
            (blk_ptr.add(2) as *const u16).read_unaligned()
        }));
        let qh = unsafe { (blk_ptr.add(4) as *const u32).read_unaligned() };
        let vqh = _mm512_set1_epi32(qh as i32);

        let qs_u8 = unsafe { _mm_loadu_si128(blk_ptr.add(8) as *const __m128i) };
        let qs_i32 = _mm512_cvtepu8_epi32(qs_u8);

        // Extract 5th bits into bit 4 (0x10) for both 16-element halves
        let hb0 = _mm512_and_si512(
            _mm512_slli_epi32::<4>(_mm512_srlv_epi32(vqh, shifts_lo)),
            bit_16,
        );
        let hb1 = _mm512_and_si512(
            _mm512_slli_epi32::<4>(_mm512_srlv_epi32(vqh, shifts_hi)),
            bit_16,
        );

        let q0 = _mm512_cvtepi32_ps(_mm512_or_si512(_mm512_and_si512(qs_i32, mask_lo), hb0));
        let q1 = _mm512_cvtepi32_ps(_mm512_or_si512(_mm512_srli_epi32::<4>(qs_i32), hb1));

        let x_ptr = unsafe { base_x.add(i * 32) };
        let x0 = unsafe { _mm512_loadu_ps(x_ptr) };
        let x1 = unsafe { _mm512_loadu_ps(x_ptr.add(16)) };

        let qx = _mm512_fmadd_ps(q1, x1, _mm512_mul_ps(q0, x0));
        let sx = _mm512_add_ps(x0, x1);
        vacc = _mm512_fmadd_ps(qx, vd, vacc);
        vacc = _mm512_fmadd_ps(sx, vm, vacc);
    }

    unsafe { hsum_m512(vacc) }
}

#[inline]
pub fn dot_q5_1_f32(row_q5_1: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_q5_1_f32_avx512(row_q5_1, x) };
        }
    }
    dot_q5_1_f32_scalar(row_q5_1, x)
}

// ===========================================================================
// 3. Q6_K (256 elements, 210 bytes/super-block)
//    Layout: [ql: [u8; 128], qh: [u8; 64], scales: [i8; 16], d: f16 (2B)]
// ===========================================================================

/// Reference GGML `Q6_K` row dequantization (`out.len() % 256 == 0`).
pub fn dequant_q6_k_row(row_q6k: &[u8], out: &mut [f32]) {
    let nb = out.len() / QK_K;
    for i in 0..nb {
        let blk = &row_q6k[i * Q6_K_BLOCK_BYTES..(i + 1) * Q6_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql = &blk[half * 64..half * 64 + 64];
            let qh = &blk[128 + half * 32..128 + half * 32 + 32];
            let sc = &blk[192 + half * 8..192 + half * 8 + 8];
            let y = &mut out[i * QK_K + half * 128..i * QK_K + half * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0F) | ((qh[l] & 0x03) << 4)) as i8) - 32;
                let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) as i8) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) as i8) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) as i8) - 32;
                y[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                y[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                y[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                y[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

/// Scalar reference `Q6_K` dot product against FP32 activation `x`.
#[inline]
pub fn dot_q6_k_f32_scalar(row_q6k: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / QK_K;
    let mut total = 0.0f32;
    for i in 0..nb {
        let blk = &row_q6k[i * Q6_K_BLOCK_BYTES..(i + 1) * Q6_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql = &blk[half * 64..half * 64 + 64];
            let qh = &blk[128 + half * 32..128 + half * 32 + 32];
            let sc = &blk[192 + half * 8..192 + half * 8 + 8];
            let xh = &x[i * QK_K + half * 128..i * QK_K + half * 128 + 128];
            let mut hsum = 0.0f32;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((((ql[l] & 0x0F) | ((qh[l] & 0x03) << 4)) as i32) - 32) as f32;
                let q2 = ((((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) as i32) - 32) as f32;
                let q3 = ((((ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) as i32) - 32) as f32;
                let q4 = ((((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) as i32) - 32) as f32;
                hsum += (sc[is] as i8 as f32) * q1 * xh[l]
                    + (sc[is + 2] as i8 as f32) * q2 * xh[l + 32]
                    + (sc[is + 4] as i8 as f32) * q3 * xh[l + 64]
                    + (sc[is + 6] as i8 as f32) * q4 * xh[l + 96];
            }
            total += d * hsum;
        }
    }
    total
}

/// Targeted `AVX-512` fused `Q6_K` dot product (each 16-lane chunk matches a constant scale `sc[is]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "avx512bw", enable = "fma")]
pub unsafe fn dot_q6_k_f32_avx512(row_q6k: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;

    let nb = x.len() / QK_K;
    let base_w = row_q6k.as_ptr();
    let base_x = x.as_ptr();
    let mask_4 = _mm512_set1_epi32(0x0F);
    let mask_2 = _mm512_set1_epi32(0x03);
    let v32 = _mm512_set1_epi32(32);
    let mut vacc = _mm512_setzero_ps();

    for i in 0..nb {
        let blk_ptr = unsafe { base_w.add(i * Q6_K_BLOCK_BYTES) };
        let d = f16_to_f32(unsafe { (blk_ptr.add(208) as *const u16).read_unaligned() });

        for half in 0..2 {
            let ql_base = unsafe { blk_ptr.add(half * 64) };
            let qh_base = unsafe { blk_ptr.add(128 + half * 32) };
            let sc_base = unsafe { blk_ptr.add(192 + half * 8) };
            let x_base = unsafe { base_x.add(i * QK_K + half * 128) };

            for is in 0..2 {
                let loff = is * 16;
                let ql0 = _mm512_cvtepu8_epi32(unsafe {
                    _mm_loadu_si128(ql_base.add(loff) as *const __m128i)
                });
                let ql1 = _mm512_cvtepu8_epi32(unsafe {
                    _mm_loadu_si128(ql_base.add(32 + loff) as *const __m128i)
                });
                let qh = _mm512_cvtepu8_epi32(unsafe {
                    _mm_loadu_si128(qh_base.add(loff) as *const __m128i)
                });

                let q1_i = _mm512_sub_epi32(
                    _mm512_or_si512(
                        _mm512_and_si512(ql0, mask_4),
                        _mm512_slli_epi32::<4>(_mm512_and_si512(qh, mask_2)),
                    ),
                    v32,
                );
                let q2_i = _mm512_sub_epi32(
                    _mm512_or_si512(
                        _mm512_and_si512(ql1, mask_4),
                        _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<2>(qh), mask_2)),
                    ),
                    v32,
                );
                let q3_i = _mm512_sub_epi32(
                    _mm512_or_si512(
                        _mm512_srli_epi32::<4>(ql0),
                        _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<4>(qh), mask_2)),
                    ),
                    v32,
                );
                let q4_i = _mm512_sub_epi32(
                    _mm512_or_si512(
                        _mm512_srli_epi32::<4>(ql1),
                        _mm512_slli_epi32::<4>(_mm512_and_si512(_mm512_srli_epi32::<6>(qh), mask_2)),
                    ),
                    v32,
                );

                let ds0 = _mm512_set1_ps(d * (unsafe { *sc_base.add(is) } as i8 as f32));
                let ds2 = _mm512_set1_ps(d * (unsafe { *sc_base.add(is + 2) } as i8 as f32));
                let ds4 = _mm512_set1_ps(d * (unsafe { *sc_base.add(is + 4) } as i8 as f32));
                let ds6 = _mm512_set1_ps(d * (unsafe { *sc_base.add(is + 6) } as i8 as f32));

                let x0 = unsafe { _mm512_loadu_ps(x_base.add(loff)) };
                let x1 = unsafe { _mm512_loadu_ps(x_base.add(32 + loff)) };
                let x2 = unsafe { _mm512_loadu_ps(x_base.add(64 + loff)) };
                let x3 = unsafe { _mm512_loadu_ps(x_base.add(96 + loff)) };

                vacc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(q1_i), x0), ds0, vacc);
                vacc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(q2_i), x1), ds2, vacc);
                vacc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(q3_i), x2), ds4, vacc);
                vacc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(q4_i), x3), ds6, vacc);
            }
        }
    }

    unsafe { hsum_m512(vacc) }
}

#[inline]
pub fn dot_q6_k_f32(row_q6k: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_q6_k_f32_avx512(row_q6k, x) };
        }
    }
    dot_q6_k_f32_scalar(row_q6k, x)
}

// ===========================================================================
// 4. BF16 & F32 dot products
// ===========================================================================

#[inline]
pub fn dot_bf16_f32_scalar(row_bf16: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        let bits = u16::from_le_bytes([row_bf16[i * 2], row_bf16[i * 2 + 1]]);
        sum += bf16_to_f32(bits) * xv;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "avx512bw", enable = "fma")]
pub unsafe fn dot_bf16_f32_avx512(row_bf16: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;

    let n = x.len();
    assert!(
        row_bf16.len() >= n * 2,
        "dot_bf16_f32_avx512: row_bf16 len {} < {}",
        row_bf16.len(),
        n * 2
    );
    let chunks = n / 16;
    let w_ptr = row_bf16.as_ptr();
    let x_ptr = x.as_ptr();
    let mut vacc = _mm512_setzero_ps();
    for c in 0..chunks {
        let b16 = unsafe { _mm256_loadu_si256(w_ptr.add(c * 32) as *const __m256i) };
        let w32 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(b16)));
        let xv = unsafe { _mm512_loadu_ps(x_ptr.add(c * 16)) };
        vacc = _mm512_fmadd_ps(w32, xv, vacc);
    }
    let mut total = unsafe { hsum_m512(vacc) };
    for i in (chunks * 16)..n {
        let bits = u16::from_le_bytes([row_bf16[i * 2], row_bf16[i * 2 + 1]]);
        total += bf16_to_f32(bits) * x[i];
    }
    total
}

#[inline]
pub fn dot_bf16_f32(row_bf16: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_bf16_f32_avx512(row_bf16, x) };
        }
    }
    dot_bf16_f32_scalar(row_bf16, x)
}

#[inline]
pub fn dot_f32_bytes_scalar(row_f32: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        let off = i * 4;
        let w = f32::from_le_bytes([
            row_f32[off],
            row_f32[off + 1],
            row_f32[off + 2],
            row_f32[off + 3],
        ]);
        sum += w * xv;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "fma")]
pub unsafe fn dot_f32_bytes_avx512(row_f32: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;

    let n = x.len();
    assert!(
        row_f32.len() >= n * 4,
        "dot_f32_bytes_avx512: row_f32 len {} < {}",
        row_f32.len(),
        n * 4
    );
    let w_ptr = row_f32.as_ptr() as *const f32;
    let x_ptr = x.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let w0 = unsafe { _mm512_loadu_ps(w_ptr.add(i)) };
        let x0 = unsafe { _mm512_loadu_ps(x_ptr.add(i)) };
        let w1 = unsafe { _mm512_loadu_ps(w_ptr.add(i + 16)) };
        let x1 = unsafe { _mm512_loadu_ps(x_ptr.add(i + 16)) };
        acc0 = _mm512_fmadd_ps(w0, x0, acc0);
        acc1 = _mm512_fmadd_ps(w1, x1, acc1);
        i += 32;
    }
    while i + 16 <= n {
        let w0 = unsafe { _mm512_loadu_ps(w_ptr.add(i)) };
        let x0 = unsafe { _mm512_loadu_ps(x_ptr.add(i)) };
        acc0 = _mm512_fmadd_ps(w0, x0, acc0);
        i += 16;
    }
    let mut total = unsafe { hsum_m512(_mm512_add_ps(acc0, acc1)) };
    while i < n {
        let off = i * 4;
        let w = f32::from_le_bytes([
            row_f32[off],
            row_f32[off + 1],
            row_f32[off + 2],
            row_f32[off + 3],
        ]);
        total += w * x[i];
        i += 1;
    }
    total
}

#[inline]
pub fn dot_f32_bytes(row_f32: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_f32_bytes_avx512(row_f32, x) };
        }
    }
    dot_f32_bytes_scalar(row_f32, x)
}

// ===========================================================================
// 4b. Q5_0 (32 elems, 22 B), Q5_K (256 elems, 176 B), IQ4_NL (32 elems, 18 B)
// ===========================================================================

/// Scalar `Q5_0` dot product (`[d: f16 (2B), qh: u32 (4B), qs: [u8; 16]]`).
#[inline]
pub fn dot_q5_0_f32_scalar(row_q5_0: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / Q5_0_BLOCK_ELEMS;
    let mut total = 0.0f32;
    for i in 0..nb {
        let blk = &row_q5_0[i * Q5_0_BLOCK_BYTES..(i + 1) * Q5_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let xb = &x[i * 32..i * 32 + 32];
        let mut s = 0.0f32;
        for j in 0..16 {
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let q0 = ((((qs[j] & 0x0F) as u32) | xh_0) as i32 - 16) as f32;
            let q1 = ((((qs[j] >> 4) as u32) | xh_1) as i32 - 16) as f32;
            s += q0 * xb[j] + q1 * xb[j + 16];
        }
        total += d * s;
    }
    total
}

/// Scalar `Q5_K` dot product (`[d: f16, dmin: f16, scales: [u8; 12], qh: [u8; 32], qs: [u8; 128]]`).
#[inline]
pub fn dot_q5_k_f32_scalar(row_q5k: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / QK_K;
    let mut total = 0.0f32;
    for i in 0..nb {
        let blk = &row_q5k[i * Q5_K_BLOCK_BYTES..(i + 1) * Q5_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let min = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let xb = &x[i * QK_K..(i + 1) * QK_K];

        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1_u) = get_scale_min_k4(is, scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let m1 = min * (m1_u as f32);
            let d2 = d * (sc2 as f32);
            let m2 = min * (m2_u as f32);
            let ql = &qs[chunk * 32..chunk * 32 + 32];
            let x_lo = &xb[chunk * 64..chunk * 64 + 32];
            let x_hi = &xb[chunk * 64 + 32..chunk * 64 + 64];

            let mut s1_q = 0.0f32;
            let mut s1_x = 0.0f32;
            let mut s2_q = 0.0f32;
            let mut s2_x = 0.0f32;
            for l in 0..32 {
                let q0 = ((ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 }) as f32;
                let q1 = ((ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 }) as f32;
                s1_q += q0 * x_lo[l];
                s1_x += x_lo[l];
                s2_q += q1 * x_hi[l];
                s2_x += x_hi[l];
            }
            total += d1 * s1_q - m1 * s1_x + d2 * s2_q - m2 * s2_x;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    total
}

/// Targeted `AVX-512` fused `Q5_K` dot product.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "avx512bw", enable = "fma")]
pub unsafe fn dot_q5_k_f32_avx512(row_q5k: &[u8], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;

    let nb = x.len() / QK_K;
    let base_w = row_q5k.as_ptr();
    let base_x = x.as_ptr();
    let mask_lo = _mm512_set1_epi32(0x0F);
    let v16 = _mm512_set1_epi32(16);
    let vzero = _mm512_setzero_si512();
    let mut vacc = _mm512_setzero_ps();

    for i in 0..nb {
        let blk_ptr = unsafe { base_w.add(i * Q5_K_BLOCK_BYTES) };
        let d = f16_to_f32(unsafe { (blk_ptr as *const u16).read_unaligned() });
        let min = f16_to_f32(unsafe { (blk_ptr.add(2) as *const u16).read_unaligned() });
        let scales = unsafe { *(blk_ptr.add(4) as *const [u8; 12]) };
        let qh_ptr = unsafe { blk_ptr.add(16) };
        let qs_ptr = unsafe { blk_ptr.add(48) };
        let xb_ptr = unsafe { base_x.add(i * QK_K) };

        let qh0_i32 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(qh_ptr as *const __m128i) });
        let qh1_i32 =
            _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(qh_ptr.add(16) as *const __m128i) });

        let mut is = 0usize;
        let mut u1 = 1i32;
        let mut u2 = 2i32;
        for chunk in 0..4 {
            let (sc1, m1_u) = get_scale_min_k4(is, &scales);
            let (sc2, m2_u) = get_scale_min_k4(is + 1, &scales);
            let vd1 = _mm512_set1_ps(d * (sc1 as f32));
            let vm1 = _mm512_set1_ps(-(min * (m1_u as f32)));
            let vd2 = _mm512_set1_ps(d * (sc2 as f32));
            let vm2 = _mm512_set1_ps(-(min * (m2_u as f32)));

            let vu1 = _mm512_set1_epi32(u1);
            let vu2 = _mm512_set1_epi32(u2);

            let q_ptr = unsafe { qs_ptr.add(chunk * 32) };
            let q0_i32 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(q_ptr as *const __m128i) });
            let q1_i32 =
                _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(q_ptr.add(16) as *const __m128i) });

            let m_h0_lo = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qh0_i32, vu1), vzero);
            let m_h1_lo = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qh1_i32, vu1), vzero);
            let m_h0_hi = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qh0_i32, vu2), vzero);
            let m_h1_hi = _mm512_cmpneq_epi32_mask(_mm512_and_si512(qh1_i32, vu2), vzero);

            let q0_lo = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(
                _mm512_and_si512(q0_i32, mask_lo),
                m_h0_lo,
                _mm512_and_si512(q0_i32, mask_lo),
                v16,
            ));
            let q1_lo = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(
                _mm512_and_si512(q1_i32, mask_lo),
                m_h1_lo,
                _mm512_and_si512(q1_i32, mask_lo),
                v16,
            ));
            let q0_hi = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(
                _mm512_srli_epi32::<4>(q0_i32),
                m_h0_hi,
                _mm512_srli_epi32::<4>(q0_i32),
                v16,
            ));
            let q1_hi = _mm512_cvtepi32_ps(_mm512_mask_add_epi32(
                _mm512_srli_epi32::<4>(q1_i32),
                m_h1_hi,
                _mm512_srli_epi32::<4>(q1_i32),
                v16,
            ));

            let x_lo_ptr = unsafe { xb_ptr.add(chunk * 64) };
            let x_hi_ptr = unsafe { xb_ptr.add(chunk * 64 + 32) };
            let xl0 = unsafe { _mm512_loadu_ps(x_lo_ptr) };
            let xl1 = unsafe { _mm512_loadu_ps(x_lo_ptr.add(16)) };
            let xh0 = unsafe { _mm512_loadu_ps(x_hi_ptr) };
            let xh1 = unsafe { _mm512_loadu_ps(x_hi_ptr.add(16)) };

            vacc = _mm512_fmadd_ps(_mm512_fmadd_ps(q1_lo, xl1, _mm512_mul_ps(q0_lo, xl0)), vd1, vacc);
            vacc = _mm512_fmadd_ps(_mm512_add_ps(xl0, xl1), vm1, vacc);
            vacc = _mm512_fmadd_ps(_mm512_fmadd_ps(q1_hi, xh1, _mm512_mul_ps(q0_hi, xh0)), vd2, vacc);
            vacc = _mm512_fmadd_ps(_mm512_add_ps(xh0, xh1), vm2, vacc);

            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    unsafe { hsum_m512(vacc) }
}

#[inline]
pub fn dot_q5_k_f32(row_q5k: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_q5_k_f32_avx512(row_q5k, x) };
        }
    }
    dot_q5_k_f32_scalar(row_q5k, x)
}

/// Dequantize a single `IQ4_NL` row (`out.len() % 32 == 0`; used for `per_layer_token_embd.weight`).
pub fn dequant_iq4_nl_row(row_iq4: &[u8], out: &mut [f32]) {
    let nb = out.len() / IQ4_NL_BLOCK_ELEMS;
    for i in 0..nb {
        let blk = &row_iq4[i * IQ4_NL_BLOCK_BYTES..(i + 1) * IQ4_NL_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let y = &mut out[i * 32..i * 32 + 32];
        for j in 0..16 {
            y[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
            y[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
        }
    }
}

// ===========================================================================
// 5. Unified Multi-Quant GEMV Dispatcher (AVX-512 + Scalar)
// ===========================================================================

/// Row byte stride for `(ggml_type, n_cols)`.
pub fn row_byte_stride(ggml_type: GgmlType, n_cols: usize) -> Result<usize, String> {
    let (blk_elems, blk_bytes) = ggml_type
        .block_layout()
        .ok_or_else(|| format!("unsupported GGML type {ggml_type:?}"))?;
    if n_cols % blk_elems != 0 {
        return Err(format!(
            "n_cols={n_cols} is not divisible by block_elems={blk_elems} for {ggml_type:?}"
        ));
    }
    Ok((n_cols / blk_elems) * blk_bytes)
}

#[inline]
pub fn dot_f16_f32_scalar(row_f16: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        let bits = u16::from_le_bytes([row_f16[i * 2], row_f16[i * 2 + 1]]);
        sum += f16_to_f32(bits) * xv;
    }
    sum
}

#[inline]
pub fn dot_ggml_row(ggml_type: GgmlType, row: &[u8], x: &[f32]) -> Result<f32, String> {
    match ggml_type {
        GgmlType::Q4K => Ok(dot_q4_k_f32(row, x)),
        GgmlType::Q5K => Ok(dot_q5_k_f32(row, x)),
        GgmlType::Q5_0 => Ok(dot_q5_0_f32_scalar(row, x)),
        GgmlType::Q5_1 => Ok(dot_q5_1_f32(row, x)),
        GgmlType::Q6K => Ok(dot_q6_k_f32(row, x)),
        GgmlType::Q8_0 => Ok(dot_q8_0_f32(row, x)),
        GgmlType::Bf16 => Ok(dot_bf16_f32(row, x)),
        GgmlType::F16 => Ok(dot_f16_f32_scalar(row, x)),
        GgmlType::F32 => Ok(dot_f32_bytes(row, x)),
        other => Err(format!("dot_ggml_row unsupported type {other:?}")),
    }
}

#[inline]
pub fn dot_ggml_row_scalar(ggml_type: GgmlType, row: &[u8], x: &[f32]) -> Result<f32, String> {
    match ggml_type {
        GgmlType::Q4K => Ok(dot_q4_k_f32_scalar(row, x)),
        GgmlType::Q5K => Ok(dot_q5_k_f32_scalar(row, x)),
        GgmlType::Q5_0 => Ok(dot_q5_0_f32_scalar(row, x)),
        GgmlType::Q5_1 => Ok(dot_q5_1_f32_scalar(row, x)),
        GgmlType::Q6K => Ok(dot_q6_k_f32_scalar(row, x)),
        GgmlType::Q8_0 => Ok(dot_q8_0_f32_scalar(row, x)),
        GgmlType::Bf16 => Ok(dot_bf16_f32_scalar(row, x)),
        GgmlType::F16 => Ok(dot_f16_f32_scalar(row, x)),
        GgmlType::F32 => Ok(dot_f32_bytes_scalar(row, x)),
        other => Err(format!("dot_ggml_row_scalar unsupported type {other:?}")),
    }
}

/// Multi-threaded `AVX-512` GEMV across `Q4_K`, `Q5_1`, `Q6_K`, `Q8_0`, `BF16`, `F32`.
pub fn gemv_ggml(
    ggml_type: GgmlType,
    w_bytes: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    out: &mut [f32],
    threads: usize,
) -> Result<(), String> {
    let row_bytes = row_byte_stride(ggml_type, n_cols)?;
    if w_bytes.len() < n_rows * row_bytes {
        return Err(format!(
            "gemv_ggml({ggml_type:?}) buffer too short: {} < {}",
            w_bytes.len(),
            n_rows * row_bytes
        ));
    }
    let use_threads = if n_rows >= 256 && threads > 1 {
        threads.min(n_rows / 64).max(1)
    } else {
        1
    };

    if use_threads == 1 {
        for r in 0..n_rows {
            let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
            out[r] = dot_ggml_row(ggml_type, row, x)?;
        }
        return Ok(());
    }

    let chunk_rows = n_rows.div_ceil(use_threads);
    std::thread::scope(|s| {
        for (t_idx, out_chunk) in out[..n_rows].chunks_mut(chunk_rows).enumerate() {
            let row_start = t_idx * chunk_rows;
            s.spawn(move || {
                for (local_r, slot) in out_chunk.iter_mut().enumerate() {
                    let r = row_start + local_r;
                    let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
                    *slot = dot_ggml_row(ggml_type, row, x).unwrap_or(0.0);
                }
            });
        }
    });
    Ok(())
}

/// Single-threaded scalar reference GEMV for parity & speedup benchmarking.
pub fn gemv_ggml_scalar(
    ggml_type: GgmlType,
    w_bytes: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    let row_bytes = row_byte_stride(ggml_type, n_cols)?;
    if w_bytes.len() < n_rows * row_bytes {
        return Err(format!(
            "gemv_ggml_scalar({ggml_type:?}) buffer too short: {} < {}",
            w_bytes.len(),
            n_rows * row_bytes
        ));
    }
    for r in 0..n_rows {
        let row = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        out[r] = dot_ggml_row_scalar(ggml_type, row, x)?;
    }
    Ok(())
}

/// Fast AVX-512 / ARM64 NEON FMA f32·f32 dot product over two L1-hot slices of equal length.
#[inline]
pub fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_f32_slice_avx512(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_f32_slice_neon(a, b) };
    }
    #[allow(unreachable_code)]
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_f32_slice_neon(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, unsafe { vld1q_f32(ap.add(i)) }, unsafe { vld1q_f32(bp.add(i)) });
        acc1 = vfmaq_f32(acc1, unsafe { vld1q_f32(ap.add(i + 4)) }, unsafe { vld1q_f32(bp.add(i + 4)) });
        acc2 = vfmaq_f32(acc2, unsafe { vld1q_f32(ap.add(i + 8)) }, unsafe { vld1q_f32(bp.add(i + 8)) });
        acc3 = vfmaq_f32(acc3, unsafe { vld1q_f32(ap.add(i + 12)) }, unsafe { vld1q_f32(bp.add(i + 12)) });
        i += 16;
    }
    let mut acc = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= n {
        acc = vfmaq_f32(acc, unsafe { vld1q_f32(ap.add(i)) }, unsafe { vld1q_f32(bp.add(i)) });
        i += 4;
    }
    let mut tail = vaddvq_f32(acc);
    while i < n {
        tail += a[i] * b[i];
        i += 1;
    }
    tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "fma")]
unsafe fn dot_f32_slice_avx512(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 32 <= n {
        let a0 = unsafe { _mm512_loadu_ps(ap.add(i)) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(i)) };
        let a1 = unsafe { _mm512_loadu_ps(ap.add(i + 16)) };
        let b1 = unsafe { _mm512_loadu_ps(bp.add(i + 16)) };
        acc0 = _mm512_fmadd_ps(a0, b0, acc0);
        acc1 = _mm512_fmadd_ps(a1, b1, acc1);
        i += 32;
    }
    while i + 16 <= n {
        let a0 = unsafe { _mm512_loadu_ps(ap.add(i)) };
        let b0 = unsafe { _mm512_loadu_ps(bp.add(i)) };
        acc0 = _mm512_fmadd_ps(a0, b0, acc0);
        i += 16;
    }
    let mut total = unsafe { hsum_m512(_mm512_add_ps(acc0, acc1)) };
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

/// Dequantize one GGML quantized row (`Q4_K`, `Q5_K`, `Q5_1`, `Q8_0`, `Q6_K`, `BF16`, `F32`) into
/// an L1-resident `f32` buffer so batched CPU MoE reads each expert row ONCE from DDR5 and reuses
/// it across all tokens routed to that expert.
pub fn dequant_row_ggml(ggml_type: GgmlType, row_bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    match ggml_type {
        GgmlType::Q4K => {
            dequant_q4_k_row(row_bytes, out);
            Ok(())
        }
        GgmlType::Q5K => {
            let nb = n / QK_K;
            for b in 0..nb {
                let blk = &row_bytes[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let dst = &mut out[b * QK_K..(b + 1) * QK_K];
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                    let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let qsl = &qs[chunk * 32..chunk * 32 + 32];
                    for l in 0..32 {
                        let q0 = ((qsl[l] & 0x0F) as i32) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q1 = ((qsl[l] >> 4) as i32) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[chunk * 64 + l] = d1 * (q0 as f32) - min1;
                        dst[chunk * 64 + 32 + l] = d2 * (q1 as f32) - min2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            Ok(())
        }
        GgmlType::Q5_1 => {
            let nb = n / Q5_1_BLOCK_ELEMS;
            for b in 0..nb {
                let blk = &row_bytes[b * Q5_1_BLOCK_BYTES..(b + 1) * Q5_1_BLOCK_BYTES];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let dst = &mut out[b * 32..b * 32 + 32];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let q0 = (((qs[j] & 0x0F) as u32) | xh0) as f32;
                    let q1 = (((qs[j] >> 4) as u32) | xh1) as f32;
                    dst[j] = q0 * d + m;
                    dst[j + 16] = q1 * d + m;
                }
            }
            Ok(())
        }
        GgmlType::Q6K => {
            dequant_q6_k_row(row_bytes, out);
            Ok(())
        }
        GgmlType::Q8_0 => {
            let nb = n / 32;
            for b in 0..nb {
                let blk = &row_bytes[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[b * 32..b * 32 + 32];
                for j in 0..32 {
                    dst[j] = d * ((blk[2 + j] as i8) as f32);
                }
            }
            Ok(())
        }
        GgmlType::Q5_0 => {
            let nb = n / Q5_0_BLOCK_ELEMS;
            for b in 0..nb {
                let blk = &row_bytes[b * Q5_0_BLOCK_BYTES..(b + 1) * Q5_0_BLOCK_BYTES];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let dst = &mut out[b * 32..b * 32 + 32];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let q0 = (((qs[j] & 0x0F) as u32) | xh0) as i32 - 16;
                    let q1 = (((qs[j] >> 4) as u32) | xh1) as i32 - 16;
                    dst[j] = (q0 as f32) * d;
                    dst[j + 16] = (q1 as f32) * d;
                }
            }
            Ok(())
        }
        GgmlType::Q4_0 => {
            let nb = n / 32;
            for b in 0..nb {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let dst = &mut out[b * 32..b * 32 + 32];
                for j in 0..16 {
                    let q0 = ((qs[j] & 0x0F) as i32) - 8;
                    let q1 = ((qs[j] >> 4) as i32) - 8;
                    dst[j] = (q0 as f32) * d;
                    dst[j + 16] = (q1 as f32) * d;
                }
            }
            Ok(())
        }
        GgmlType::Iq4Nl => {
            dequant_iq4_nl_row(row_bytes, out);
            Ok(())
        }
        GgmlType::Bf16 => {
            for i in 0..n {
                out[i] = bf16_to_f32(u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]));
            }
            Ok(())
        }
        GgmlType::F16 => {
            for i in 0..n {
                out[i] = f16_to_f32(u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]));
            }
            Ok(())
        }
        GgmlType::F32 => {
            for i in 0..n {
                let o = i * 4;
                out[i] = f32::from_le_bytes([row_bytes[o], row_bytes[o + 1], row_bytes[o + 2], row_bytes[o + 3]]);
            }
            Ok(())
        }
        other => Err(format!("dequant_row_ggml unsupported type {other:?}")),
    }
}

/// Compute `dots[k] = w_row . xs[k]` for all `k in 0..xs.len()` reading `w_row` ONCE from DDR5.
#[inline]
pub fn dot_ggml_row_multi(
    ggml_type: GgmlType,
    row_bytes: &[u8],
    xs: &[&[f32]],
    scratch_deq: &mut [f32],
    dots_out: &mut [f32],
) -> Result<(), String> {
    if xs.len() == 1 {
        dots_out[0] = dot_ggml_row(ggml_type, row_bytes, xs[0])?;
        return Ok(());
    }
    dequant_row_ggml(ggml_type, row_bytes, scratch_deq)?;
    for (k, &xk) in xs.iter().enumerate() {
        dots_out[k] = dot_f32_slice(scratch_deq, xk);
    }
    Ok(())
}

// ===========================================================================
// 6. V22 Fused AVX-512 VNNI Quantized Activation & Multi-Token Micro-Kernels
//    (Q8_K for Q4_K / Q5_K; Q8_0 for Q5_1 / Q8_0)
// ===========================================================================

/// Quantized 256-element activation super-block (GGML `block_q8_K` layout + precomputed 32-elem FP32 sums).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub bsums32_f32: [f32; 8],
    pub bsums: [i16; 16],
    pub qs: [i8; 256],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            bsums32_f32: [0.0; 8],
            bsums: [0; 16],
            qs: [0; 256],
        }
    }
}

/// Quantized 32-element activation block (GGML `Q8_0` compatible + exact 32-elem sum for `Q5_1` & `bsum` for `Q8_0`).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub sum_x: f32,
    pub bsum: i32,
    pub _pad: [u32; 5],
    pub qs: [i8; 32],
}

impl Default for BlockQ8_0 {
    fn default() -> Self {
        Self {
            d: 0.0,
            sum_x: 0.0,
            bsum: 0,
            _pad: [0; 5],
            qs: [0; 32],
        }
    }
}

/// Scalar reference `quantize_row_q8_k` (`x.len() % 256 == 0`).
pub fn quantize_row_q8_k_scalar(x: &[f32], out: &mut [BlockQ8K]) {
    let nb = x.len() / QK_K;
    for b in 0..nb {
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let mut amax = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let dst = &mut out[b];
        if amax == 0.0 {
            *dst = BlockQ8K::default();
            continue;
        }
        let d = amax / 127.0;
        let iscale = 127.0 / amax;
        dst.d = d;
        for j in 0..8 {
            let mut sum_f = 0.0f32;
            let mut bs0 = 0i32;
            let mut bs1 = 0i32;
            let base = j * 32;
            for l in 0..16 {
                let v0 = xb[base + l];
                let q0 = (v0 * iscale).round().clamp(-127.0, 127.0) as i8;
                dst.qs[base + l] = q0;
                sum_f += v0;
                bs0 += q0 as i32;

                let v1 = xb[base + 16 + l];
                let q1 = (v1 * iscale).round().clamp(-127.0, 127.0) as i8;
                dst.qs[base + 16 + l] = q1;
                sum_f += v1;
                bs1 += q1 as i32;
            }
            dst.bsums32_f32[j] = sum_f;
            dst.bsums[j * 2] = bs0 as i16;
            dst.bsums[j * 2 + 1] = bs1 as i16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512dq", enable = "avx512vl")]
unsafe fn quantize_row_q8_k_avx512(x: &[f32], out: &mut [BlockQ8K]) {
    use core::arch::x86_64::*;
    let nb = x.len() / QK_K;
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let xp = x.as_ptr();

    for b in 0..nb {
        let blk_x = unsafe { xp.add(b * QK_K) };
        let mut vmax0 = _mm512_setzero_ps();
        let mut vmax1 = _mm512_setzero_ps();
        for c in 0..8 {
            let v0 = unsafe { _mm512_loadu_ps(blk_x.add(c * 32)) };
            let v1 = unsafe { _mm512_loadu_ps(blk_x.add(c * 32 + 16)) };
            let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
            let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
            vmax0 = _mm512_max_ps(vmax0, a0);
            vmax1 = _mm512_max_ps(vmax1, a1);
        }
        let vmax = _mm512_max_ps(vmax0, vmax1);
        let amax = _mm512_reduce_max_ps(vmax);
        let dst = &mut out[b];
        if amax == 0.0 {
            *dst = BlockQ8K::default();
            continue;
        }
        let d = amax / 127.0;
        let iscale = 127.0 / amax;
        let viscale = _mm512_set1_ps(iscale);
        dst.d = d;
        let q_dst = dst.qs.as_mut_ptr();
        for j in 0..8 {
            let v0 = unsafe { _mm512_loadu_ps(blk_x.add(j * 32)) };
            let v1 = unsafe { _mm512_loadu_ps(blk_x.add(j * 32 + 16)) };
            let sum_v = _mm512_add_ps(v0, v1);
            dst.bsums32_f32[j] = unsafe { hsum_m512(sum_v) };

            let q0_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, viscale));
            let q1_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, viscale));
            dst.bsums[j * 2] = _mm512_reduce_add_epi32(q0_i32) as i16;
            dst.bsums[j * 2 + 1] = _mm512_reduce_add_epi32(q1_i32) as i16;

            let q0_i8 = _mm512_cvtsepi32_epi8(q0_i32);
            let q1_i8 = _mm512_cvtsepi32_epi8(q1_i32);
            unsafe {
                _mm_storeu_si128(q_dst.add(j * 32) as *mut __m128i, q0_i8);
                _mm_storeu_si128(q_dst.add(j * 32 + 16) as *mut __m128i, q1_i8);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_k_neon(x: &[f32], out: &mut [BlockQ8K]) {
    use core::arch::aarch64::*;
    let nb = x.len() / QK_K;
    let xp = x.as_ptr();
    let vmin_q = vdupq_n_s32(-127);
    let vmax_q = vdupq_n_s32(127);

    for b in 0..nb {
        let blk_x = unsafe { xp.add(b * QK_K) };
        let mut m0 = vdupq_n_f32(0.0);
        let mut m1 = vdupq_n_f32(0.0);
        let mut m2 = vdupq_n_f32(0.0);
        let mut m3 = vdupq_n_f32(0.0);
        for c in 0..16usize {
            let off = c * 16;
            m0 = vmaxq_f32(m0, vabsq_f32(unsafe { vld1q_f32(blk_x.add(off)) }));
            m1 = vmaxq_f32(m1, vabsq_f32(unsafe { vld1q_f32(blk_x.add(off + 4)) }));
            m2 = vmaxq_f32(m2, vabsq_f32(unsafe { vld1q_f32(blk_x.add(off + 8)) }));
            m3 = vmaxq_f32(m3, vabsq_f32(unsafe { vld1q_f32(blk_x.add(off + 12)) }));
        }
        let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        let dst = &mut out[b];
        if amax == 0.0 {
            *dst = BlockQ8K::default();
            continue;
        }
        let d = amax / 127.0;
        let iscale = 127.0 / amax;
        let viscale = vdupq_n_f32(iscale);
        dst.d = d;
        let q_dst = dst.qs.as_mut_ptr();

        for j in 0..8usize {
            let base = j * 32;
            let v0 = unsafe { vld1q_f32(blk_x.add(base)) };
            let v1 = unsafe { vld1q_f32(blk_x.add(base + 4)) };
            let v2 = unsafe { vld1q_f32(blk_x.add(base + 8)) };
            let v3 = unsafe { vld1q_f32(blk_x.add(base + 12)) };
            let v4 = unsafe { vld1q_f32(blk_x.add(base + 16)) };
            let v5 = unsafe { vld1q_f32(blk_x.add(base + 20)) };
            let v6 = unsafe { vld1q_f32(blk_x.add(base + 24)) };
            let v7 = unsafe { vld1q_f32(blk_x.add(base + 28)) };

            // Exact scalar left-to-right float sum order for `bsums32_f32` isn't required beyond FP32,
            // and pairwise NEON reduction keeps accuracy within 1e-6.
            let s_lo = vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3));
            let s_hi = vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(v6, v7));
            dst.bsums32_f32[j] = vaddvq_f32(vaddq_f32(s_lo, s_hi));

            let q0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v0, viscale)), vmin_q), vmax_q);
            let q1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v1, viscale)), vmin_q), vmax_q);
            let q2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v2, viscale)), vmin_q), vmax_q);
            let q3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v3, viscale)), vmin_q), vmax_q);
            let q4 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v4, viscale)), vmin_q), vmax_q);
            let q5 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v5, viscale)), vmin_q), vmax_q);
            let q6 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v6, viscale)), vmin_q), vmax_q);
            let q7 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v7, viscale)), vmin_q), vmax_q);

            dst.bsums[j * 2] = vaddvq_s32(vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3))) as i16;
            dst.bsums[j * 2 + 1] = vaddvq_s32(vaddq_s32(vaddq_s32(q4, q5), vaddq_s32(q6, q7))) as i16;

            let p01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            let p23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            let p45 = vcombine_s16(vmovn_s32(q4), vmovn_s32(q5));
            let p67 = vcombine_s16(vmovn_s32(q6), vmovn_s32(q7));
            let b_lo = vcombine_s8(vmovn_s16(p01), vmovn_s16(p23));
            let b_hi = vcombine_s8(vmovn_s16(p45), vmovn_s16(p67));
            unsafe {
                vst1q_s8(q_dst.add(base), b_lo);
                vst1q_s8(q_dst.add(base + 16), b_hi);
            }
        }
    }
}

#[inline]
pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            unsafe { quantize_row_q8_k_avx512(x, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { quantize_row_q8_k_neon(x, out) };
        return;
    }
    #[allow(unreachable_code)]
    quantize_row_q8_k_scalar(x, out);
}

/// Scalar reference `quantize_row_q8_0` (`x.len() % 32 == 0`).
pub fn quantize_row_q8_0_scalar(x: &[f32], out: &mut [BlockQ8_0]) {
    let nb = x.len() / 32;
    for b in 0..nb {
        let xb = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut sum_x = 0.0f32;
        for &v in xb {
            sum_x += v;
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let dst = &mut out[b];
        if amax == 0.0 {
            *dst = BlockQ8_0::default();
            continue;
        }
        let d = amax / 127.0;
        let iscale = 127.0 / amax;
        dst.d = d;
        dst.sum_x = sum_x;
        let mut bsum = 0i32;
        for j in 0..32 {
            let q = (xb[j] * iscale).round().clamp(-127.0, 127.0) as i8;
            dst.qs[j] = q;
            bsum += q as i32;
        }
        dst.bsum = bsum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512dq", enable = "avx512vl")]
unsafe fn quantize_row_q8_0_avx512(x: &[f32], out: &mut [BlockQ8_0]) {
    use core::arch::x86_64::*;
    let nb = x.len() / 32;
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let xp = x.as_ptr();
    for b in 0..nb {
        let v0 = unsafe { _mm512_loadu_ps(xp.add(b * 32)) };
        let v1 = unsafe { _mm512_loadu_ps(xp.add(b * 32 + 16)) };
        let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        let dst = &mut out[b];
        if amax == 0.0 {
            *dst = BlockQ8_0::default();
            continue;
        }
        let d = amax / 127.0;
        let iscale = 127.0 / amax;
        let viscale = _mm512_set1_ps(iscale);
        dst.d = d;
        dst.sum_x = unsafe { hsum_m512(_mm512_add_ps(v0, v1)) };

        let q0_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, viscale));
        let q1_i32 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, viscale));
        dst.bsum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0_i32, q1_i32));

        let q0_i8 = _mm512_cvtsepi32_epi8(q0_i32);
        let q1_i8 = _mm512_cvtsepi32_epi8(q1_i32);
        unsafe {
            _mm_storeu_si128(dst.qs.as_mut_ptr() as *mut __m128i, q0_i8);
            _mm_storeu_si128(dst.qs.as_mut_ptr().add(16) as *mut __m128i, q1_i8);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_0_neon(x: &[f32], out: &mut [BlockQ8_0]) {
    use core::arch::aarch64::*;
    let nb = x.len() / 32;
    let xp = x.as_ptr();
    let vmin_q = vdupq_n_s32(-127);
    let vmax_q = vdupq_n_s32(127);

    for b in 0..nb {
        let base = b * 32;
        let v0 = unsafe { vld1q_f32(xp.add(base)) };
        let v1 = unsafe { vld1q_f32(xp.add(base + 4)) };
        let v2 = unsafe { vld1q_f32(xp.add(base + 8)) };
        let v3 = unsafe { vld1q_f32(xp.add(base + 12)) };
        let v4 = unsafe { vld1q_f32(xp.add(base + 16)) };
        let v5 = unsafe { vld1q_f32(xp.add(base + 20)) };
        let v6 = unsafe { vld1q_f32(xp.add(base + 24)) };
        let v7 = unsafe { vld1q_f32(xp.add(base + 28)) };

        let a_lo = vmaxq_f32(
            vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
            vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)),
        );
        let a_hi = vmaxq_f32(
            vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
            vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)),
        );
        let amax = vmaxvq_f32(vmaxq_f32(a_lo, a_hi));
        let dst = &mut out[b];
        if amax == 0.0 {
            *dst = BlockQ8_0::default();
            continue;
        }
        let d = amax / 127.0;
        let iscale = 127.0 / amax;
        let viscale = vdupq_n_f32(iscale);
        dst.d = d;
        let s_lo = vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3));
        let s_hi = vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(v6, v7));
        dst.sum_x = vaddvq_f32(vaddq_f32(s_lo, s_hi));

        let q0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v0, viscale)), vmin_q), vmax_q);
        let q1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v1, viscale)), vmin_q), vmax_q);
        let q2 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v2, viscale)), vmin_q), vmax_q);
        let q3 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v3, viscale)), vmin_q), vmax_q);
        let q4 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v4, viscale)), vmin_q), vmax_q);
        let q5 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v5, viscale)), vmin_q), vmax_q);
        let q6 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v6, viscale)), vmin_q), vmax_q);
        let q7 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v7, viscale)), vmin_q), vmax_q);

        dst.bsum = vaddvq_s32(vaddq_s32(
            vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)),
            vaddq_s32(vaddq_s32(q4, q5), vaddq_s32(q6, q7)),
        ));

        let p01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
        let p23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
        let p45 = vcombine_s16(vmovn_s32(q4), vmovn_s32(q5));
        let p67 = vcombine_s16(vmovn_s32(q6), vmovn_s32(q7));
        unsafe {
            vst1q_s8(dst.qs.as_mut_ptr(), vcombine_s8(vmovn_s16(p01), vmovn_s16(p23)));
            vst1q_s8(dst.qs.as_mut_ptr().add(16), vcombine_s8(vmovn_s16(p45), vmovn_s16(p67)));
        }
    }
}

#[inline]
pub fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            unsafe { quantize_row_q8_0_avx512(x, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { quantize_row_q8_0_neon(x, out) };
        return;
    }
    #[allow(unreachable_code)]
    quantize_row_q8_0_scalar(x, out);
}

// --- Scalar references for quantized dot products ---

#[inline]
pub fn dot_q4_k_q8_k_scalar(row_q4k: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &row_q4k[i * Q4_K_BLOCK_BYTES..(i + 1) * Q4_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qs = &blk[16..144];
        let mut sum_i32 = 0i32;
        let mut sum_min = 0.0f32;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let xlo = &xb.qs[chunk * 64..chunk * 64 + 32];
            let xhi = &xb.qs[chunk * 64 + 32..chunk * 64 + 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                s1 += ((q[l] & 0x0F) as i32) * (xlo[l] as i32);
                s2 += ((q[l] >> 4) as i32) * (xhi[l] as i32);
            }
            sum_i32 += (sc1 as i32) * s1 + (sc2 as i32) * s2;
            sum_min += (m1 as f32) * xb.bsums32_f32[chunk * 2]
                + (m2 as f32) * xb.bsums32_f32[chunk * 2 + 1];
        }
        total += (d * xb.d) * (sum_i32 as f32) - dmin * sum_min;
    }
    total
}

#[inline]
pub fn dot_q5_k_q8_k_scalar(row_q5k: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &row_q5k[i * Q5_K_BLOCK_BYTES..(i + 1) * Q5_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut sum_i32 = 0i32;
        let mut sum_min = 0.0f32;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let xlo = &xb.qs[chunk * 64..chunk * 64 + 32];
            let xhi = &xb.qs[chunk * 64 + 32..chunk * 64 + 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let q0 = ((q[l] & 0x0F) as i32) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q1 = ((q[l] >> 4) as i32) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += q0 * (xlo[l] as i32);
                s2 += q1 * (xhi[l] as i32);
            }
            sum_i32 += (sc1 as i32) * s1 + (sc2 as i32) * s2;
            sum_min += (m1 as f32) * xb.bsums32_f32[chunk * 2]
                + (m2 as f32) * xb.bsums32_f32[chunk * 2 + 1];
            u1 <<= 2;
            u2 <<= 2;
        }
        total += (d * xb.d) * (sum_i32 as f32) - dmin * sum_min;
    }
    total
}

#[inline]
pub fn dot_q5_1_q8_0_scalar(row_q5_1: &[u8], x: &[BlockQ8_0]) -> f32 {
    let mut total = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &row_q5_1[i * Q5_1_BLOCK_BYTES..(i + 1) * Q5_1_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let mut s = 0i32;
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            let q0 = (((qs[j] & 0x0F) as u32) | xh0) as i32;
            let q1 = (((qs[j] >> 4) as u32) | xh1) as i32;
            s += q0 * (xb.qs[j] as i32) + q1 * (xb.qs[j + 16] as i32);
        }
        total += (d * xb.d) * (s as f32) + m * xb.sum_x;
    }
    total
}

#[inline]
pub fn dot_q8_0_q8_0_scalar(row_q8_0: &[u8], x: &[BlockQ8_0]) -> f32 {
    let mut total = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &row_q8_0[i * 34..(i + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut s = 0i32;
        for j in 0..32 {
            s += ((blk[2 + j] as i8) as i32) * (xb.qs[j] as i32);
        }
        total += (d * xb.d) * (s as f32);
    }
    total
}

#[inline]
pub fn dot_q6_k_q8_k_scalar(row_q6k: &[u8], x: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &row_q6k[i * Q6_K_BLOCK_BYTES..(i + 1) * Q6_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let mut sum_i32 = 0i32;
        for half in 0..2 {
            let ql = &blk[half * 64..half * 64 + 64];
            let qh = &blk[128 + half * 32..128 + half * 32 + 32];
            let sc = &blk[192 + half * 8..192 + half * 8 + 8];
            let xq = &xb.qs[half * 128..half * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0F) | ((qh[l] & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) as i32) - 32;
                sum_i32 += (sc[is] as i8 as i32) * q1 * (xq[l] as i32)
                    + (sc[is + 2] as i8 as i32) * q2 * (xq[l + 32] as i32)
                    + (sc[is + 4] as i8 as i32) * q3 * (xq[l + 64] as i32)
                    + (sc[is + 6] as i8 as i32) * q4 * (xq[l + 96] as i32);
            }
        }
        total += (d * xb.d) * (sum_i32 as f32);
    }
    total
}

// --- Fused AVX-512 VNNI Register-Blocked Micro-Kernels (N = 1, 2, 4, 8 tokens) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
#[inline]
unsafe fn dot8_f32_avx2(a: [f32; 8], b: &[f32; 8]) -> f32 {
    use core::arch::x86_64::*;
    let va = unsafe { _mm256_loadu_ps(a.as_ptr()) };
    let vb = unsafe { _mm256_loadu_ps(b.as_ptr()) };
    let p = _mm256_mul_ps(va, vb);
    let lo = _mm256_castps256_ps128(p);
    let hi = _mm256_extractf128_ps::<1>(p);
    let s128 = _mm_add_ps(lo, hi);
    let sh1 = _mm_movehdup_ps(s128);
    let s2 = _mm_add_ps(s128, sh1);
    let sh2 = _mm_movehl_ps(s2, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, sh2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_q4_k_q8_k_vnni_tile<const K: usize>(
    row_q4k: &[u8],
    xs: &[*const BlockQ8K; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::x86_64::*;
    let base_w = row_q4k.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = [_mm512_setzero_ps(); K];
    let mut min_acc = [0.0f32; K];

    for i in 0..nb {
        let blk = unsafe { base_w.add(i * Q4_K_BLOCK_BYTES) };
        let d = f16_to_f32(unsafe { (blk as *const u16).read_unaligned() });
        let dmin = f16_to_f32(unsafe { (blk.add(2) as *const u16).read_unaligned() });
        let scales = unsafe { *(blk.add(4) as *const [u8; 12]) };
        let qs_ptr = unsafe { blk.add(16) };

        let mut blk_acc = [vzero; K];
        let mut m_arr = [0.0f32; 8];

        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, &scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, &scales);
            m_arr[chunk * 2] = m1 as f32;
            m_arr[chunk * 2 + 1] = m2 as f32;

            let q32 = unsafe { _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i) };
            let q_lo = _mm256_and_si256(q32, mask_0f);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_0f);
            let q_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_lo), q_hi);
            let vsc = _mm512_mask_blend_epi32(
                0xFF00,
                _mm512_set1_epi32(sc1 as i32),
                _mm512_set1_epi32(sc2 as i32),
            );
            let x_off = chunk * 64;
            for k in 0..K {
                let x_blk = unsafe { &*xs[k].add(i) };
                let x_64 = unsafe { _mm512_loadu_si512(x_blk.qs.as_ptr().add(x_off) as *const __m512i) };
                let prod = _mm512_dpbusd_epi32(vzero, q_64, x_64);
                blk_acc[k] = _mm512_add_epi32(blk_acc[k], _mm512_mullo_epi32(prod, vsc));
            }
        }
        for k in 0..K {
            let x_blk = unsafe { &*xs[k].add(i) };
            let vd = _mm512_set1_ps(d * x_blk.d);
            row_acc[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk_acc[k]), vd, row_acc[k]);
            min_acc[k] -= dmin * unsafe { dot8_f32_avx2(m_arr, &x_blk.bsums32_f32) };
        }
    }
    for k in 0..K {
        out[k] = unsafe { hsum_m512(row_acc[k]) } + min_acc[k];
    }
}

/// Compute 2 raw `Q4_K` rows simultaneously against the same `BlockQ8K` vector (`NR = 1` decode),
/// sharing `x_q8k` L1d loads and hiding `vpdpbusd` latency with zero extra weight byte footprint.
#[inline]
pub fn dot_2rows_q4_k_q8_k(row0: &[u8], row1: &[u8], x_q8k: &[BlockQ8K]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return unsafe { dot_2rows_q4_k_q8_k_vnni(row0, row1, x_q8k) };
    }
    (dot_q4_k_q8_k(row0, x_q8k), dot_q4_k_q8_k(row1, x_q8k))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_2rows_q4_k_q8_k_vnni(row0: &[u8], row1: &[u8], x_q8k: &[BlockQ8K]) -> (f32, f32) {
    use core::arch::x86_64::*;
    let nb = x_q8k.len();
    let base0 = row0.as_ptr();
    let base1 = row1.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let vzero = _mm512_setzero_si512();
    let mut tot0 = 0.0f32;
    let mut tot1 = 0.0f32;

    for i in 0..nb {
        if i + 2 < nb {
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(base0.add((i + 2) * Q4_K_BLOCK_BYTES) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(base1.add((i + 2) * Q4_K_BLOCK_BYTES) as *const i8);
            }
        }
        let b0 = unsafe { base0.add(i * Q4_K_BLOCK_BYTES) };
        let b1 = unsafe { base1.add(i * Q4_K_BLOCK_BYTES) };
        let d0 = f16_to_f32(unsafe { (b0 as *const u16).read_unaligned() });
        let dmin0 = f16_to_f32(unsafe { (b0.add(2) as *const u16).read_unaligned() });
        let sc0 = unsafe { *(b0.add(4) as *const [u8; 12]) };
        let qs0 = unsafe { b0.add(16) };

        let d1 = f16_to_f32(unsafe { (b1 as *const u16).read_unaligned() });
        let dmin1 = f16_to_f32(unsafe { (b1.add(2) as *const u16).read_unaligned() });
        let sc1 = unsafe { *(b1.add(4) as *const [u8; 12]) };
        let qs1 = unsafe { b1.add(16) };

        let x_blk = unsafe { &*x_q8k.as_ptr().add(i) };
        let mut blk0 = vzero;
        let mut blk1 = vzero;
        let mut m_arr0 = [0.0f32; 8];
        let mut m_arr1 = [0.0f32; 8];

        for chunk in 0..4 {
            let x_64 = unsafe { _mm512_loadu_si512(x_blk.qs.as_ptr().add(chunk * 64) as *const __m512i) };

            let (s0a, m0a) = get_scale_min_k4(chunk * 2, &sc0);
            let (s0b, m0b) = get_scale_min_k4(chunk * 2 + 1, &sc0);
            m_arr0[chunk * 2] = m0a as f32;
            m_arr0[chunk * 2 + 1] = m0b as f32;
            let q32_0 = unsafe { _mm256_loadu_si256(qs0.add(chunk * 32) as *const __m256i) };
            let q64_0 = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_and_si256(q32_0, mask_0f)),
                _mm256_and_si256(_mm256_srli_epi16::<4>(q32_0), mask_0f),
            );
            let vsc0 = _mm512_mask_blend_epi32(
                0xFF00,
                _mm512_set1_epi32(s0a as i32),
                _mm512_set1_epi32(s0b as i32),
            );
            blk0 = _mm512_add_epi32(blk0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(vzero, q64_0, x_64), vsc0));

            let (s1a, m1a) = get_scale_min_k4(chunk * 2, &sc1);
            let (s1b, m1b) = get_scale_min_k4(chunk * 2 + 1, &sc1);
            m_arr1[chunk * 2] = m1a as f32;
            m_arr1[chunk * 2 + 1] = m1b as f32;
            let q32_1 = unsafe { _mm256_loadu_si256(qs1.add(chunk * 32) as *const __m256i) };
            let q64_1 = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_and_si256(q32_1, mask_0f)),
                _mm256_and_si256(_mm256_srli_epi16::<4>(q32_1), mask_0f),
            );
            let vsc1 = _mm512_mask_blend_epi32(
                0xFF00,
                _mm512_set1_epi32(s1a as i32),
                _mm512_set1_epi32(s1b as i32),
            );
            blk1 = _mm512_add_epi32(blk1, _mm512_mullo_epi32(_mm512_dpbusd_epi32(vzero, q64_1, x_64), vsc1));
        }

        let s0 = _mm512_reduce_add_epi32(blk0) as f32;
        let s1 = _mm512_reduce_add_epi32(blk1) as f32;
        tot0 = s0.mul_add(d0 * x_blk.d, tot0) - dmin0 * unsafe { dot8_f32_avx2(m_arr0, &x_blk.bsums32_f32) };
        tot1 = s1.mul_add(d1 * x_blk.d, tot1) - dmin1 * unsafe { dot8_f32_avx2(m_arr1, &x_blk.bsums32_f32) };
    }
    (tot0, tot1)
}

/// Compute 4 raw `Q4_K` rows simultaneously against the same `BlockQ8K` vector (`NR = 1` decode),
/// sharing `x_q8k` L1d loads across 4 rows (or 2 gate + 2 up rows in SwiGLU) with zero extra RAM.
#[inline]
pub fn dot_4rows_q4_k_q8_k(
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    x_q8k: &[BlockQ8K],
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return unsafe { dot_4rows_q4_k_q8_k_vnni(row0, row1, row2, row3, x_q8k) };
    }
    let (v0, v1) = dot_2rows_q4_k_q8_k(row0, row1, x_q8k);
    let (v2, v3) = dot_2rows_q4_k_q8_k(row2, row3, x_q8k);
    [v0, v1, v2, v3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_4rows_q4_k_q8_k_vnni(
    row0: &[u8],
    row1: &[u8],
    row2: &[u8],
    row3: &[u8],
    x_q8k: &[BlockQ8K],
) -> [f32; 4] {
    use core::arch::x86_64::*;
    let nb = x_q8k.len();
    let bases = [row0.as_ptr(), row1.as_ptr(), row2.as_ptr(), row3.as_ptr()];
    let mask_0f = _mm256_set1_epi8(0x0F);
    let vzero = _mm512_setzero_si512();
    let mut tots = [0.0f32; 4];

    for i in 0..nb {
        if i + 2 < nb {
            let pf_off = (i + 2) * Q4_K_BLOCK_BYTES;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(bases[0].add(pf_off) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(bases[1].add(pf_off) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(bases[2].add(pf_off) as *const i8);
                _mm_prefetch::<_MM_HINT_T0>(bases[3].add(pf_off) as *const i8);
            }
        }
        let off = i * Q4_K_BLOCK_BYTES;
        let b0 = unsafe { bases[0].add(off) };
        let b1 = unsafe { bases[1].add(off) };
        let b2 = unsafe { bases[2].add(off) };
        let b3 = unsafe { bases[3].add(off) };

        let d0 = f16_to_f32(unsafe { (b0 as *const u16).read_unaligned() });
        let dmin0 = f16_to_f32(unsafe { (b0.add(2) as *const u16).read_unaligned() });
        let sc0 = unsafe { *(b0.add(4) as *const [u8; 12]) };
        let qs0 = unsafe { b0.add(16) };

        let d1 = f16_to_f32(unsafe { (b1 as *const u16).read_unaligned() });
        let dmin1 = f16_to_f32(unsafe { (b1.add(2) as *const u16).read_unaligned() });
        let sc1 = unsafe { *(b1.add(4) as *const [u8; 12]) };
        let qs1 = unsafe { b1.add(16) };

        let d2 = f16_to_f32(unsafe { (b2 as *const u16).read_unaligned() });
        let dmin2 = f16_to_f32(unsafe { (b2.add(2) as *const u16).read_unaligned() });
        let sc2 = unsafe { *(b2.add(4) as *const [u8; 12]) };
        let qs2 = unsafe { b2.add(16) };

        let d3 = f16_to_f32(unsafe { (b3 as *const u16).read_unaligned() });
        let dmin3 = f16_to_f32(unsafe { (b3.add(2) as *const u16).read_unaligned() });
        let sc3 = unsafe { *(b3.add(4) as *const [u8; 12]) };
        let qs3 = unsafe { b3.add(16) };

        let x_blk = unsafe { &*x_q8k.as_ptr().add(i) };
        let mut blk0 = vzero;
        let mut blk1 = vzero;
        let mut blk2 = vzero;
        let mut blk3 = vzero;
        let mut m_arr0 = [0.0f32; 8];
        let mut m_arr1 = [0.0f32; 8];
        let mut m_arr2 = [0.0f32; 8];
        let mut m_arr3 = [0.0f32; 8];

        macro_rules! step_row {
            ($qs:ident, $sc:ident, $m_arr:ident, $blk:ident, $chunk:ident, $x_64:ident) => {{
                let (sa, ma) = get_scale_min_k4($chunk * 2, &$sc);
                let (sb, mb) = get_scale_min_k4($chunk * 2 + 1, &$sc);
                $m_arr[$chunk * 2] = ma as f32;
                $m_arr[$chunk * 2 + 1] = mb as f32;
                let q32 = unsafe { _mm256_loadu_si256($qs.add($chunk * 32) as *const __m256i) };
                let q64 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(q32, mask_0f)),
                    _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_0f),
                );
                let vsc = _mm512_mask_blend_epi32(
                    0xFF00,
                    _mm512_set1_epi32(sa as i32),
                    _mm512_set1_epi32(sb as i32),
                );
                $blk = _mm512_add_epi32(
                    $blk,
                    _mm512_mullo_epi32(_mm512_dpbusd_epi32(vzero, q64, $x_64), vsc),
                );
            }};
        }

        for chunk in 0..4 {
            let x_64 =
                unsafe { _mm512_loadu_si512(x_blk.qs.as_ptr().add(chunk * 64) as *const __m512i) };
            step_row!(qs0, sc0, m_arr0, blk0, chunk, x_64);
            step_row!(qs1, sc1, m_arr1, blk1, chunk, x_64);
            step_row!(qs2, sc2, m_arr2, blk2, chunk, x_64);
            step_row!(qs3, sc3, m_arr3, blk3, chunk, x_64);
        }

        let xd = x_blk.d;
        let s0 = _mm512_reduce_add_epi32(blk0) as f32;
        let s1 = _mm512_reduce_add_epi32(blk1) as f32;
        let s2 = _mm512_reduce_add_epi32(blk2) as f32;
        let s3 = _mm512_reduce_add_epi32(blk3) as f32;
        tots[0] = s0.mul_add(d0 * xd, tots[0]) - dmin0 * unsafe { dot8_f32_avx2(m_arr0, &x_blk.bsums32_f32) };
        tots[1] = s1.mul_add(d1 * xd, tots[1]) - dmin1 * unsafe { dot8_f32_avx2(m_arr1, &x_blk.bsums32_f32) };
        tots[2] = s2.mul_add(d2 * xd, tots[2]) - dmin2 * unsafe { dot8_f32_avx2(m_arr2, &x_blk.bsums32_f32) };
        tots[3] = s3.mul_add(d3 * xd, tots[3]) - dmin3 * unsafe { dot8_f32_avx2(m_arr3, &x_blk.bsums32_f32) };
    }
    tots
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_q5_k_q8_k_vnni_tile<const K: usize>(
    row_q5k: &[u8],
    xs: &[*const BlockQ8K; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::x86_64::*;
    let base_w = row_q5k.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let v16 = _mm256_set1_epi8(16);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = [_mm512_setzero_ps(); K];
    let mut min_acc = [0.0f32; K];

    for i in 0..nb {
        let blk = unsafe { base_w.add(i * Q5_K_BLOCK_BYTES) };
        let d = f16_to_f32(unsafe { (blk as *const u16).read_unaligned() });
        let dmin = f16_to_f32(unsafe { (blk.add(2) as *const u16).read_unaligned() });
        let scales = unsafe { *(blk.add(4) as *const [u8; 12]) };
        let qh32 = unsafe { _mm256_loadu_si256(blk.add(16) as *const __m256i) };
        let qs_ptr = unsafe { blk.add(48) };

        let mut blk_acc = [vzero; K];
        let mut m_arr = [0.0f32; 8];
        let mut u1 = 1u8;
        let mut u2 = 2u8;

        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, &scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, &scales);
            m_arr[chunk * 2] = m1 as f32;
            m_arr[chunk * 2 + 1] = m2 as f32;

            let q32 = unsafe { _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i) };
            let m_lo = _mm256_test_epi8_mask(qh32, _mm256_set1_epi8(u1 as i8));
            let m_hi = _mm256_test_epi8_mask(qh32, _mm256_set1_epi8(u2 as i8));
            let q_lo0 = _mm256_and_si256(q32, mask_0f);
            let q_hi0 = _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_0f);
            let q_lo = _mm256_mask_add_epi8(q_lo0, m_lo, q_lo0, v16);
            let q_hi = _mm256_mask_add_epi8(q_hi0, m_hi, q_hi0, v16);

            let q_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_lo), q_hi);
            let vsc = _mm512_mask_blend_epi32(
                0xFF00,
                _mm512_set1_epi32(sc1 as i32),
                _mm512_set1_epi32(sc2 as i32),
            );
            let x_off = chunk * 64;
            for k in 0..K {
                let x_blk = unsafe { &*xs[k].add(i) };
                let x_64 = unsafe { _mm512_loadu_si512(x_blk.qs.as_ptr().add(x_off) as *const __m512i) };
                let prod = _mm512_dpbusd_epi32(vzero, q_64, x_64);
                blk_acc[k] = _mm512_add_epi32(blk_acc[k], _mm512_mullo_epi32(prod, vsc));
            }
            u1 <<= 2;
            u2 <<= 2;
        }
        for k in 0..K {
            let x_blk = unsafe { &*xs[k].add(i) };
            let vd = _mm512_set1_ps(d * x_blk.d);
            row_acc[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk_acc[k]), vd, row_acc[k]);
            min_acc[k] -= dmin * unsafe { dot8_f32_avx2(m_arr, &x_blk.bsums32_f32) };
        }
    }
    for k in 0..K {
        out[k] = unsafe { hsum_m512(row_acc[k]) } + min_acc[k];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_q5_1_q8_0_vnni_tile<const K: usize>(
    row_q5_1: &[u8],
    xs: &[*const BlockQ8_0; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::x86_64::*;
    let base_w = row_q5_1.as_ptr();
    let mask_0f = _mm_set1_epi8(0x0F);
    let v16 = _mm256_set1_epi8(16);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = [_mm512_setzero_ps(); K];
    let mut m_acc = [0.0f32; K];

    let pairs = nb / 2;
    for p in 0..pairs {
        let b0 = p * 2;
        let b1 = b0 + 1;
        let blk0 = unsafe { base_w.add(b0 * Q5_1_BLOCK_BYTES) };
        let blk1 = unsafe { base_w.add(b1 * Q5_1_BLOCK_BYTES) };

        let d0 = f16_to_f32(unsafe { (blk0 as *const u16).read_unaligned() });
        let m0 = f16_to_f32(unsafe { (blk0.add(2) as *const u16).read_unaligned() });
        let qh0 = unsafe { (blk0.add(4) as *const u32).read_unaligned() };
        let qs0 = unsafe { _mm_loadu_si128(blk0.add(8) as *const __m128i) };
        let q0_32 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_and_si128(qs0, mask_0f)),
            _mm_and_si128(_mm_srli_epi16::<4>(qs0), mask_0f),
        );
        let q5_0 = _mm256_mask_add_epi8(q0_32, qh0, q0_32, v16);

        let d1 = f16_to_f32(unsafe { (blk1 as *const u16).read_unaligned() });
        let m1 = f16_to_f32(unsafe { (blk1.add(2) as *const u16).read_unaligned() });
        let qh1 = unsafe { (blk1.add(4) as *const u32).read_unaligned() };
        let qs1 = unsafe { _mm_loadu_si128(blk1.add(8) as *const __m128i) };
        let q1_32 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_and_si128(qs1, mask_0f)),
            _mm_and_si128(_mm_srli_epi16::<4>(qs1), mask_0f),
        );
        let q5_1 = _mm256_mask_add_epi8(q1_32, qh1, q1_32, v16);

        let q_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q5_0), q5_1);

        for k in 0..K {
            let xb0 = unsafe { &*xs[k].add(b0) };
            let xb1 = unsafe { &*xs[k].add(b1) };
            let x0_32 = unsafe { _mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i) };
            let x1_32 = unsafe { _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i) };
            let x_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x0_32), x1_32);
            let prod = _mm512_dpbusd_epi32(vzero, q_64, x_64);
            let vd_vec = _mm512_mask_mov_ps(
                _mm512_set1_ps(d0 * xb0.d),
                0xFF00,
                _mm512_set1_ps(d1 * xb1.d),
            );
            row_acc[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), vd_vec, row_acc[k]);
            m_acc[k] += m0 * xb0.sum_x + m1 * xb1.sum_x;
        }
    }
    for k in 0..K {
        let mut tot = unsafe { hsum_m512(row_acc[k]) } + m_acc[k];
        if nb % 2 == 1 {
            let b = nb - 1;
            let xb = unsafe { &*xs[k].add(b) };
            tot += dot_q5_1_q8_0_scalar(&row_q5_1[b * Q5_1_BLOCK_BYTES..(b + 1) * Q5_1_BLOCK_BYTES], std::slice::from_ref(xb));
        }
        out[k] = tot;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_q8_0_q8_0_vnni_tile<const K: usize>(
    row_q8_0: &[u8],
    xs: &[*const BlockQ8_0; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::x86_64::*;
    let base_w = row_q8_0.as_ptr();
    let vzero = _mm512_setzero_si512();
    let mut row_acc = [_mm512_setzero_ps(); K];

    let pairs = nb / 2;
    for p in 0..pairs {
        let b0 = p * 2;
        let b1 = b0 + 1;
        let blk0 = unsafe { base_w.add(b0 * 34) };
        let blk1 = unsafe { base_w.add(b1 * 34) };

        let d0 = f16_to_f32(unsafe { (blk0 as *const u16).read_unaligned() });
        let d1 = f16_to_f32(unsafe { (blk1 as *const u16).read_unaligned() });
        let w0_32 = unsafe { _mm256_loadu_si256(blk0.add(2) as *const __m256i) };
        let w1_32 = unsafe { _mm256_loadu_si256(blk1.add(2) as *const __m256i) };
        // Exact signed i8 x i8 via |w| (u8 in 0..=128) * sign(x, w) (i8 in -127..=127, zero bias cancellation!)
        let aw0 = _mm256_abs_epi8(w0_32);
        let aw1 = _mm256_abs_epi8(w1_32);
        let aw_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(aw0), aw1);

        for k in 0..K {
            let xb0 = unsafe { &*xs[k].add(b0) };
            let xb1 = unsafe { &*xs[k].add(b1) };
            let x0_32 = unsafe { _mm256_loadu_si256(xb0.qs.as_ptr() as *const __m256i) };
            let x1_32 = unsafe { _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i) };
            let sx0 = _mm256_sign_epi8(x0_32, w0_32);
            let sx1 = _mm256_sign_epi8(x1_32, w1_32);
            let sx_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(sx0), sx1);
            let prod = _mm512_dpbusd_epi32(vzero, aw_64, sx_64);
            let vd_vec = _mm512_mask_mov_ps(
                _mm512_set1_ps(d0 * xb0.d),
                0xFF00,
                _mm512_set1_ps(d1 * xb1.d),
            );
            row_acc[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), vd_vec, row_acc[k]);
        }
    }
    for k in 0..K {
        let mut tot = unsafe { hsum_m512(row_acc[k]) };
        if nb % 2 == 1 {
            let b = nb - 1;
            let xb = unsafe { &*xs[k].add(b) };
            tot += dot_q8_0_q8_0_scalar(&row_q8_0[b * 34..(b + 1) * 34], std::slice::from_ref(xb));
        }
        out[k] = tot;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_q6_k_q8_k_vnni_tile<const K: usize>(
    row_q6k: &[u8],
    xs: &[*const BlockQ8K; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::x86_64::*;
    let base_w = row_q6k.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let vzero = _mm512_setzero_si512();
    let idx_0_3 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let idx_4_7 = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    let idx_8_11 = _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11);
    let idx_12_15 = _mm512_setr_epi32(
        12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15,
    );
    let mut totals = [0.0f32; K];

    for i in 0..nb {
        let blk = unsafe { base_w.add(i * Q6_K_BLOCK_BYTES) };
        let d = f16_to_f32(unsafe { (blk.add(208) as *const u16).read_unaligned() });
        let sc16_i8 = unsafe { _mm_loadu_si128(blk.add(192) as *const __m128i) };
        let vsc16 = _mm512_cvtepi8_epi32(sc16_i8);
        let vsc_chunks = [
            _mm512_permutexvar_epi32(idx_0_3, vsc16),
            _mm512_permutexvar_epi32(idx_4_7, vsc16),
            _mm512_permutexvar_epi32(idx_8_11, vsc16),
            _mm512_permutexvar_epi32(idx_12_15, vsc16),
        ];

        let mut blk_acc = [vzero; K];

        for half in 0..2 {
            let ql_ptr = unsafe { blk.add(half * 64) };
            let qh_ptr = unsafe { blk.add(128 + half * 32) };
            let ql0 = unsafe { _mm256_loadu_si256(ql_ptr as *const __m256i) };
            let ql1 = unsafe { _mm256_loadu_si256(ql_ptr.add(32) as *const __m256i) };
            let qh = unsafe { _mm256_loadu_si256(qh_ptr as *const __m256i) };

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_0f),
                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_30),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_0f),
                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_30),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                _mm256_and_si256(qh, mask_30),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
            );

            let q_lo64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q1), q2);
            let q_hi64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q3), q4);
            let vsc_lo = vsc_chunks[half * 2];
            let vsc_hi = vsc_chunks[half * 2 + 1];
            let x_off_lo = half * 128;
            let x_off_hi = half * 128 + 64;

            for k in 0..K {
                let x_blk = unsafe { &*xs[k].add(i) };
                let x_lo64 = unsafe {
                    _mm512_loadu_si512(x_blk.qs.as_ptr().add(x_off_lo) as *const __m512i)
                };
                let x_hi64 = unsafe {
                    _mm512_loadu_si512(x_blk.qs.as_ptr().add(x_off_hi) as *const __m512i)
                };
                let p_lo = _mm512_dpbusd_epi32(vzero, q_lo64, x_lo64);
                let p_hi = _mm512_dpbusd_epi32(vzero, q_hi64, x_hi64);
                blk_acc[k] = _mm512_add_epi32(blk_acc[k], _mm512_mullo_epi32(p_lo, vsc_lo));
                blk_acc[k] = _mm512_add_epi32(blk_acc[k], _mm512_mullo_epi32(p_hi, vsc_hi));
            }
        }

        for k in 0..K {
            let x_blk = unsafe { &*xs[k].add(i) };
            let bsums16 = _mm512_cvtepi16_epi32(unsafe {
                _mm256_loadu_si256(x_blk.bsums.as_ptr() as *const __m256i)
            });
            let bias = _mm512_slli_epi32::<5>(_mm512_mullo_epi32(vsc16, bsums16));
            let net = _mm512_sub_epi32(blk_acc[k], bias);
            let sum_i32 = _mm512_reduce_add_epi32(net);
            totals[k] += (d * x_blk.d) * (sum_i32 as f32);
        }
    }

    *out = totals;
}

// --- Public Dispatchers (Single-Token + 8/4/2/1-Token Register-Blocked Multi-Token) ---

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_q4_k_q8_k_neon(row_q4k: &[u8], x: &[BlockQ8K]) -> f32 {
    use core::arch::aarch64::*;
    let mask_0f = vdupq_n_u8(0x0F);
    let mut total = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let blk = &row_q4k[i * Q4_K_BLOCK_BYTES..(i + 1) * Q4_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qs_ptr = blk.as_ptr().wrapping_add(16);
        let xq_ptr = xb.qs.as_ptr();
        let mut sum_i32 = 0i32;
        let mut sum_min = 0.0f32;
        for chunk in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let q0_u = unsafe { vld1q_u8(qs_ptr.add(chunk * 32)) };
            let q1_u = unsafe { vld1q_u8(qs_ptr.add(chunk * 32 + 16)) };
            let qlo0 = vreinterpretq_s8_u8(vandq_u8(q0_u, mask_0f));
            let qlo1 = vreinterpretq_s8_u8(vandq_u8(q1_u, mask_0f));
            let qhi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0_u));
            let qhi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1_u));

            let xlo0 = unsafe { vld1q_s8(xq_ptr.add(chunk * 64)) };
            let xlo1 = unsafe { vld1q_s8(xq_ptr.add(chunk * 64 + 16)) };
            let xhi0 = unsafe { vld1q_s8(xq_ptr.add(chunk * 64 + 32)) };
            let xhi1 = unsafe { vld1q_s8(xq_ptr.add(chunk * 64 + 48)) };

            let mut a1 = vpaddlq_s16(vmull_s8(vget_low_s8(qlo0), vget_low_s8(xlo0)));
            a1 = vpadalq_s16(a1, vmull_high_s8(qlo0, xlo0));
            a1 = vpadalq_s16(a1, vmull_s8(vget_low_s8(qlo1), vget_low_s8(xlo1)));
            a1 = vpadalq_s16(a1, vmull_high_s8(qlo1, xlo1));

            let mut a2 = vpaddlq_s16(vmull_s8(vget_low_s8(qhi0), vget_low_s8(xhi0)));
            a2 = vpadalq_s16(a2, vmull_high_s8(qhi0, xhi0));
            a2 = vpadalq_s16(a2, vmull_s8(vget_low_s8(qhi1), vget_low_s8(xhi1)));
            a2 = vpadalq_s16(a2, vmull_high_s8(qhi1, xhi1));

            sum_i32 += (sc1 as i32) * vaddvq_s32(a1) + (sc2 as i32) * vaddvq_s32(a2);
            sum_min += (m1 as f32) * xb.bsums32_f32[chunk * 2]
                + (m2 as f32) * xb.bsums32_f32[chunk * 2 + 1];
        }
        total += (d * xb.d) * (sum_i32 as f32) - dmin * sum_min;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_q8_0_q8_0_neon(row_q8_0: &[u8], x: &[BlockQ8_0]) -> f32 {
    use core::arch::aarch64::*;
    let mut total = 0.0f32;
    for (i, xb) in x.iter().enumerate() {
        let off = i * 34;
        let d = f16_to_f32(u16::from_le_bytes([row_q8_0[off], row_q8_0[off + 1]]));
        let qp = unsafe { row_q8_0.as_ptr().add(off + 2) as *const i8 };
        let xp = xb.qs.as_ptr();
        let q0 = unsafe { vld1q_s8(qp) };
        let q1 = unsafe { vld1q_s8(qp.add(16)) };
        let x0 = unsafe { vld1q_s8(xp) };
        let x1 = unsafe { vld1q_s8(xp.add(16)) };
        let mut acc = vpaddlq_s16(vmull_s8(vget_low_s8(q0), vget_low_s8(x0)));
        acc = vpadalq_s16(acc, vmull_high_s8(q0, x0));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(q1), vget_low_s8(x1)));
        acc = vpadalq_s16(acc, vmull_high_s8(q1, x1));
        total += (d * xb.d) * (vaddvq_s32(acc) as f32);
    }
    total
}

/// Stable-Rust single-instruction wrapper for Armv8.2-A `SDOT Vd.4S, Vn.16B, Vm.16B`
/// (`stdarch_neon_dotprod` `vdotq_s32` remains unstable in `core::arch::aarch64`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn sdotq_s32(
    mut acc: core::arch::aarch64::int32x4_t,
    a: core::arch::aarch64::int8x16_t,
    b: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    unsafe {
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// Armv8.2-A `dotprod` (`SDOT`) register-blocked `Q4_K × Q8_K` tile (`K = 1, 2, 4`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_k_q8_k_dotprod_tile<const K: usize>(
    row_q4k: &[u8],
    xs: &[*const BlockQ8K; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::aarch64::*;
    let mask_0f = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    *out = [0.0f32; K];

    for i in 0..nb {
        let blk = &row_q4k[i * Q4_K_BLOCK_BYTES..(i + 1) * Q4_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qs_ptr = blk.as_ptr().wrapping_add(16);
        let mut sum_i32 = [0i32; K];
        let mut sum_min = [0.0f32; K];

        for chunk in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let q0_u = unsafe { vld1q_u8(qs_ptr.add(chunk * 32)) };
            let q1_u = unsafe { vld1q_u8(qs_ptr.add(chunk * 32 + 16)) };
            let qlo0 = vreinterpretq_s8_u8(vandq_u8(q0_u, mask_0f));
            let qlo1 = vreinterpretq_s8_u8(vandq_u8(q1_u, mask_0f));
            let qhi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0_u));
            let qhi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1_u));

            let sc1_i = sc1 as i32;
            let sc2_i = sc2 as i32;
            let m1_f = m1 as f32;
            let m2_f = m2 as f32;

            for k in 0..K {
                let xb = unsafe { &*xs[k].add(i) };
                let xq = xb.qs.as_ptr();
                let a1 = sdotq_s32(
                    sdotq_s32(zero, qlo0, unsafe { vld1q_s8(xq.add(chunk * 64)) }),
                    qlo1,
                    unsafe { vld1q_s8(xq.add(chunk * 64 + 16)) },
                );
                let a2 = sdotq_s32(
                    sdotq_s32(zero, qhi0, unsafe { vld1q_s8(xq.add(chunk * 64 + 32)) }),
                    qhi1,
                    unsafe { vld1q_s8(xq.add(chunk * 64 + 48)) },
                );
                sum_i32[k] += sc1_i * vaddvq_s32(a1) + sc2_i * vaddvq_s32(a2);
                sum_min[k] +=
                    m1_f * xb.bsums32_f32[chunk * 2] + m2_f * xb.bsums32_f32[chunk * 2 + 1];
            }
        }
        for k in 0..K {
            let xb = unsafe { &*xs[k].add(i) };
            out[k] += (d * xb.d) * (sum_i32[k] as f32) - dmin * sum_min[k];
        }
    }
}

/// Armv8.2-A `dotprod` (`vdotq_s32` / `SDOT`) register-blocked `Q5_K × Q8_K` tile (`K = 1, 2, 4`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q5_k_q8_k_dotprod_tile<const K: usize>(
    row_q5k: &[u8],
    xs: &[*const BlockQ8K; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::aarch64::*;
    let mask_0f = vdupq_n_u8(0x0F);
    let mask_10 = vdupq_n_u8(0x10);
    let zero = vdupq_n_s32(0);
    *out = [0.0f32; K];

    for i in 0..nb {
        let blk = &row_q5k[i * Q5_K_BLOCK_BYTES..(i + 1) * Q5_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
        let qh_ptr = blk.as_ptr().wrapping_add(16);
        let qs_ptr = blk.as_ptr().wrapping_add(48);
        let qh0 = unsafe { vld1q_u8(qh_ptr) };
        let qh1 = unsafe { vld1q_u8(qh_ptr.add(16)) };

        let mut sum_i32 = [0i32; K];
        let mut sum_min = [0.0f32; K];

        for chunk in 0..4usize {
            let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
            let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
            let q0_u = unsafe { vld1q_u8(qs_ptr.add(chunk * 32)) };
            let q1_u = unsafe { vld1q_u8(qs_ptr.add(chunk * 32 + 16)) };

            let sh_lo = vdupq_n_s8(4 - (2 * chunk as i8));
            let sh_hi = vdupq_n_s8(3 - (2 * chunk as i8));

            let qlo0 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(q0_u, mask_0f),
                vandq_u8(vshlq_u8(qh0, sh_lo), mask_10),
            ));
            let qlo1 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(q1_u, mask_0f),
                vandq_u8(vshlq_u8(qh1, sh_lo), mask_10),
            ));
            let qhi0 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8::<4>(q0_u),
                vandq_u8(vshlq_u8(qh0, sh_hi), mask_10),
            ));
            let qhi1 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8::<4>(q1_u),
                vandq_u8(vshlq_u8(qh1, sh_hi), mask_10),
            ));

            let sc1_i = sc1 as i32;
            let sc2_i = sc2 as i32;
            let m1_f = m1 as f32;
            let m2_f = m2 as f32;

            for k in 0..K {
                let xb = unsafe { &*xs[k].add(i) };
                let xq = xb.qs.as_ptr();
                let a1 = sdotq_s32(
                    sdotq_s32(zero, qlo0, unsafe { vld1q_s8(xq.add(chunk * 64)) }),
                    qlo1,
                    unsafe { vld1q_s8(xq.add(chunk * 64 + 16)) },
                );
                let a2 = sdotq_s32(
                    sdotq_s32(zero, qhi0, unsafe { vld1q_s8(xq.add(chunk * 64 + 32)) }),
                    qhi1,
                    unsafe { vld1q_s8(xq.add(chunk * 64 + 48)) },
                );
                sum_i32[k] += sc1_i * vaddvq_s32(a1) + sc2_i * vaddvq_s32(a2);
                sum_min[k] +=
                    m1_f * xb.bsums32_f32[chunk * 2] + m2_f * xb.bsums32_f32[chunk * 2 + 1];
            }
        }
        for k in 0..K {
            let xb = unsafe { &*xs[k].add(i) };
            out[k] += (d * xb.d) * (sum_i32[k] as f32) - dmin * sum_min[k];
        }
    }
}

/// Armv8.2-A `dotprod` (`vdotq_s32` / `SDOT`) register-blocked `Q5_1 × Q8_0` tile (`K = 1, 2, 4`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q5_1_q8_0_dotprod_tile<const K: usize>(
    row_q5_1: &[u8],
    xs: &[*const BlockQ8_0; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::aarch64::*;
    const BIT_SEL: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit_mask = unsafe { vld1q_u8(BIT_SEL.as_ptr()) };
    let mask_0f = vdupq_n_u8(0x0F);
    let mask_10 = vdupq_n_u8(0x10);
    let zero = vdupq_n_s32(0);
    *out = [0.0f32; K];

    for i in 0..nb {
        let blk = &row_q5_1[i * Q5_1_BLOCK_BYTES..(i + 1) * Q5_1_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qs_u = unsafe { vld1q_u8(blk.as_ptr().add(8)) };

        let b_lo = vcombine_u8(vdup_n_u8(blk[4]), vdup_n_u8(blk[5]));
        let b_hi = vcombine_u8(vdup_n_u8(blk[6]), vdup_n_u8(blk[7]));
        let q0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs_u, mask_0f),
            vandq_u8(vtstq_u8(b_lo, bit_mask), mask_10),
        ));
        let q1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs_u),
            vandq_u8(vtstq_u8(b_hi, bit_mask), mask_10),
        ));

        for k in 0..K {
            let xb = unsafe { &*xs[k].add(i) };
            let xp = xb.qs.as_ptr();
            let acc = sdotq_s32(
                sdotq_s32(zero, q0, unsafe { vld1q_s8(xp) }),
                q1,
                unsafe { vld1q_s8(xp.add(16)) },
            );
            out[k] += (d * xb.d) * (vaddvq_s32(acc) as f32) + m * xb.sum_x;
        }
    }
}

/// Armv8.2-A `dotprod` (`vdotq_s32` / `SDOT`) register-blocked `Q8_0 × Q8_0` tile (`K = 1, 2, 4`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_q8_0_dotprod_tile<const K: usize>(
    row_q8_0: &[u8],
    xs: &[*const BlockQ8_0; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    *out = [0.0f32; K];

    for i in 0..nb {
        let off = i * 34;
        let d = f16_to_f32(u16::from_le_bytes([row_q8_0[off], row_q8_0[off + 1]]));
        let qp = unsafe { row_q8_0.as_ptr().add(off + 2) as *const i8 };
        let q0 = unsafe { vld1q_s8(qp) };
        let q1 = unsafe { vld1q_s8(qp.add(16)) };

        for k in 0..K {
            let xb = unsafe { &*xs[k].add(i) };
            let xp = xb.qs.as_ptr();
            let acc = sdotq_s32(
                sdotq_s32(zero, q0, unsafe { vld1q_s8(xp) }),
                q1,
                unsafe { vld1q_s8(xp.add(16)) },
            );
            out[k] += (d * xb.d) * (vaddvq_s32(acc) as f32);
        }
    }
}

/// Armv8.2-A `dotprod` (`vdotq_s32` / `SDOT`) register-blocked `Q6_K × Q8_K` tile (`K = 1, 2, 4`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q6_k_q8_k_dotprod_tile<const K: usize>(
    row_q6k: &[u8],
    xs: &[*const BlockQ8K; K],
    out: &mut [f32; K],
    nb: usize,
) {
    use core::arch::aarch64::*;
    let m0f = vdupq_n_u8(0x0F);
    let m03 = vdupq_n_u8(0x03);
    let m0c = vdupq_n_u8(0x0C);
    let m30 = vdupq_n_u8(0x30);
    let mc0 = vdupq_n_u8(0xC0);
    let c32 = vdupq_n_s8(32);
    let zero = vdupq_n_s32(0);
    *out = [0.0f32; K];

    for i in 0..nb {
        let blk = &row_q6k[i * Q6_K_BLOCK_BYTES..(i + 1) * Q6_K_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let mut sum_i32 = [0i32; K];

        for half in 0..2usize {
            let ql_ptr = unsafe { blk.as_ptr().add(half * 64) };
            let qh_ptr = unsafe { blk.as_ptr().add(128 + half * 32) };
            let sc = &blk[192 + half * 8..192 + half * 8 + 8];

            for sub in 0..2usize {
                let ql_a = unsafe { vld1q_u8(ql_ptr.add(sub * 16)) };
                let ql_b = unsafe { vld1q_u8(ql_ptr.add(32 + sub * 16)) };
                let qh_v = unsafe { vld1q_u8(qh_ptr.add(sub * 16)) };

                let q1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql_a, m0f),
                        vshlq_n_u8::<4>(vandq_u8(qh_v, m03)),
                    )),
                    c32,
                );
                let q2 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql_b, m0f),
                        vshlq_n_u8::<2>(vandq_u8(qh_v, m0c)),
                    )),
                    c32,
                );
                let q3 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql_a), vandq_u8(qh_v, m30))),
                    c32,
                );
                let q4 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql_b),
                        vshrq_n_u8::<2>(vandq_u8(qh_v, mc0)),
                    )),
                    c32,
                );

                let s1 = sc[sub] as i8 as i32;
                let s2 = sc[sub + 2] as i8 as i32;
                let s3 = sc[sub + 4] as i8 as i32;
                let s4 = sc[sub + 6] as i8 as i32;
                let x_off = half * 128 + sub * 16;

                for k in 0..K {
                    let xb = unsafe { &*xs[k].add(i) };
                    let xq = unsafe { xb.qs.as_ptr().add(x_off) };
                    let d1 = vaddvq_s32(sdotq_s32(zero, q1, unsafe { vld1q_s8(xq) }));
                    let d2 = vaddvq_s32(sdotq_s32(zero, q2, unsafe { vld1q_s8(xq.add(32)) }));
                    let d3 = vaddvq_s32(sdotq_s32(zero, q3, unsafe { vld1q_s8(xq.add(64)) }));
                    let d4 = vaddvq_s32(sdotq_s32(zero, q4, unsafe { vld1q_s8(xq.add(96)) }));
                    sum_i32[k] += s1 * d1 + s2 * d2 + s3 * d3 + s4 * d4;
                }
            }
        }
        for k in 0..K {
            let xb = unsafe { &*xs[k].add(i) };
            out[k] += (d * xb.d) * (sum_i32[k] as f32);
        }
    }
}

#[inline]
pub fn dot_q4_k_q8_k(row_q4k: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q4_k_q8_k_vnni_tile::<1>(row_q4k, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_aarch64_dotprod() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q4_k_q8_k_dotprod_tile::<1>(row_q4k, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
        return unsafe { dot_q4_k_q8_k_neon(row_q4k, x) };
    }
    #[allow(unreachable_code)]
    dot_q4_k_q8_k_scalar(row_q4k, x)
}

#[inline]
pub fn dot_q5_k_q8_k(row_q5k: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q5_k_q8_k_vnni_tile::<1>(row_q5k, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_aarch64_dotprod() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q5_k_q8_k_dotprod_tile::<1>(row_q5k, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
    }
    dot_q5_k_q8_k_scalar(row_q5k, x)
}

#[inline]
pub fn dot_q5_1_q8_0(row_q5_1: &[u8], x: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q5_1_q8_0_vnni_tile::<1>(row_q5_1, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_aarch64_dotprod() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q5_1_q8_0_dotprod_tile::<1>(row_q5_1, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
    }
    dot_q5_1_q8_0_scalar(row_q5_1, x)
}

#[inline]
pub fn dot_q8_0_q8_0(row_q8_0: &[u8], x: &[BlockQ8_0]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q8_0_q8_0_vnni_tile::<1>(row_q8_0, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_aarch64_dotprod() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q8_0_q8_0_dotprod_tile::<1>(row_q8_0, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
        return unsafe { dot_q8_0_q8_0_neon(row_q8_0, x) };
    }
    #[allow(unreachable_code)]
    dot_q8_0_q8_0_scalar(row_q8_0, x)
}

#[inline]
pub fn dot_q6_k_q8_k(row_q6k: &[u8], x: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q6_k_q8_k_vnni_tile::<1>(row_q6k, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_aarch64_dotprod() {
            let mut out = [0.0f32; 1];
            unsafe { dot_q6_k_q8_k_dotprod_tile::<1>(row_q6k, &[x.as_ptr()], &mut out, x.len()) };
            return out[0];
        }
    }
    dot_q6_k_q8_k_scalar(row_q6k, x)
}

/// Fused AVX-512 VNNI multi-token `Q4_K × Q8_K` row dot product (8/4/2/1-token register blocking).
#[inline]
pub fn dot_q4_k_q8_k_multi(row_q4k: &[u8], xs: &[&[BlockQ8K]], out: &mut [f32]) {
    let m = xs.len();
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 8 <= m {
            let ptrs = [
                xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr(),
                xs[idx + 4].as_ptr(), xs[idx + 5].as_ptr(), xs[idx + 6].as_ptr(), xs[idx + 7].as_ptr(),
            ];
            let mut tmp = [0.0f32; 8];
            unsafe { dot_q4_k_q8_k_vnni_tile::<8>(row_q4k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 8].copy_from_slice(&tmp);
            idx += 8;
        }
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q4_k_q8_k_vnni_tile::<4>(row_q4k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q4_k_q8_k_vnni_tile::<2>(row_q4k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q4_k_q8_k_vnni_tile::<1>(row_q4k, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if has_aarch64_dotprod() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q4_k_q8_k_dotprod_tile::<4>(row_q4k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q4_k_q8_k_dotprod_tile::<2>(row_q4k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q4_k_q8_k_dotprod_tile::<1>(row_q4k, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    for k in 0..m {
        out[k] = dot_q4_k_q8_k(row_q4k, xs[k]);
    }
}

/// Fused AVX-512 VNNI / ARM64 SDOT multi-token `Q5_K × Q8_K` row dot product.
#[inline]
pub fn dot_q5_k_q8_k_multi(row_q5k: &[u8], xs: &[&[BlockQ8K]], out: &mut [f32]) {
    let m = xs.len();
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 8 <= m {
            let ptrs = [
                xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr(),
                xs[idx + 4].as_ptr(), xs[idx + 5].as_ptr(), xs[idx + 6].as_ptr(), xs[idx + 7].as_ptr(),
            ];
            let mut tmp = [0.0f32; 8];
            unsafe { dot_q5_k_q8_k_vnni_tile::<8>(row_q5k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 8].copy_from_slice(&tmp);
            idx += 8;
        }
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q5_k_q8_k_vnni_tile::<4>(row_q5k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q5_k_q8_k_vnni_tile::<2>(row_q5k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q5_k_q8_k_vnni_tile::<1>(row_q5k, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if has_aarch64_dotprod() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q5_k_q8_k_dotprod_tile::<4>(row_q5k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q5_k_q8_k_dotprod_tile::<2>(row_q5k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q5_k_q8_k_dotprod_tile::<1>(row_q5k, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    for k in 0..m {
        out[k] = dot_q5_k_q8_k(row_q5k, xs[k]);
    }
}

/// Fused AVX-512 VNNI / ARM64 SDOT multi-token `Q5_1 × Q8_0` row dot product.
#[inline]
pub fn dot_q5_1_q8_0_multi(row_q5_1: &[u8], xs: &[&[BlockQ8_0]], out: &mut [f32]) {
    let m = xs.len();
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 8 <= m {
            let ptrs = [
                xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr(),
                xs[idx + 4].as_ptr(), xs[idx + 5].as_ptr(), xs[idx + 6].as_ptr(), xs[idx + 7].as_ptr(),
            ];
            let mut tmp = [0.0f32; 8];
            unsafe { dot_q5_1_q8_0_vnni_tile::<8>(row_q5_1, &ptrs, &mut tmp, nb) };
            out[idx..idx + 8].copy_from_slice(&tmp);
            idx += 8;
        }
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q5_1_q8_0_vnni_tile::<4>(row_q5_1, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q5_1_q8_0_vnni_tile::<2>(row_q5_1, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q5_1_q8_0_vnni_tile::<1>(row_q5_1, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if has_aarch64_dotprod() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q5_1_q8_0_dotprod_tile::<4>(row_q5_1, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q5_1_q8_0_dotprod_tile::<2>(row_q5_1, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q5_1_q8_0_dotprod_tile::<1>(row_q5_1, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    for k in 0..m {
        out[k] = dot_q5_1_q8_0(row_q5_1, xs[k]);
    }
}

/// Fused AVX-512 VNNI / ARM64 SDOT multi-token `Q8_0 × Q8_0` row dot product.
#[inline]
pub fn dot_q8_0_q8_0_multi(row_q8_0: &[u8], xs: &[&[BlockQ8_0]], out: &mut [f32]) {
    let m = xs.len();
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 8 <= m {
            let ptrs = [
                xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr(),
                xs[idx + 4].as_ptr(), xs[idx + 5].as_ptr(), xs[idx + 6].as_ptr(), xs[idx + 7].as_ptr(),
            ];
            let mut tmp = [0.0f32; 8];
            unsafe { dot_q8_0_q8_0_vnni_tile::<8>(row_q8_0, &ptrs, &mut tmp, nb) };
            out[idx..idx + 8].copy_from_slice(&tmp);
            idx += 8;
        }
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q8_0_q8_0_vnni_tile::<4>(row_q8_0, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q8_0_q8_0_vnni_tile::<2>(row_q8_0, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q8_0_q8_0_vnni_tile::<1>(row_q8_0, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if has_aarch64_dotprod() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q8_0_q8_0_dotprod_tile::<4>(row_q8_0, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q8_0_q8_0_dotprod_tile::<2>(row_q8_0, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q8_0_q8_0_dotprod_tile::<1>(row_q8_0, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    for k in 0..m {
        out[k] = dot_q8_0_q8_0(row_q8_0, xs[k]);
    }
}

/// Fused AVX-512 VNNI / ARM64 SDOT multi-token `Q6_K × Q8_K` row dot product.
#[inline]
pub fn dot_q6_k_q8_k_multi(row_q6k: &[u8], xs: &[&[BlockQ8K]], out: &mut [f32]) {
    let m = xs.len();
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 8 <= m {
            let ptrs = [
                xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr(),
                xs[idx + 4].as_ptr(), xs[idx + 5].as_ptr(), xs[idx + 6].as_ptr(), xs[idx + 7].as_ptr(),
            ];
            let mut tmp = [0.0f32; 8];
            unsafe { dot_q6_k_q8_k_vnni_tile::<8>(row_q6k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 8].copy_from_slice(&tmp);
            idx += 8;
        }
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q6_k_q8_k_vnni_tile::<4>(row_q6k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q6_k_q8_k_vnni_tile::<2>(row_q6k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q6_k_q8_k_vnni_tile::<1>(row_q6k, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if has_aarch64_dotprod() {
        let nb = xs[0].len();
        let mut idx = 0usize;
        while idx + 4 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr(), xs[idx + 2].as_ptr(), xs[idx + 3].as_ptr()];
            let mut tmp = [0.0f32; 4];
            unsafe { dot_q6_k_q8_k_dotprod_tile::<4>(row_q6k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 4].copy_from_slice(&tmp);
            idx += 4;
        }
        while idx + 2 <= m {
            let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
            let mut tmp = [0.0f32; 2];
            unsafe { dot_q6_k_q8_k_dotprod_tile::<2>(row_q6k, &ptrs, &mut tmp, nb) };
            out[idx..idx + 2].copy_from_slice(&tmp);
            idx += 2;
        }
        if idx < m {
            let mut tmp = [0.0f32; 1];
            unsafe { dot_q6_k_q8_k_dotprod_tile::<1>(row_q6k, &[xs[idx].as_ptr()], &mut tmp, nb) };
            out[idx] = tmp[0];
        }
        return;
    }
    for k in 0..m {
        out[k] = dot_q6_k_q8_k(row_q6k, xs[k]);
    }
}

// ===========================================================================
// 11. V29: 16-Row Interleaved AVX-512 VNNI Panel Repacking (Q4_K, Q5_K, Q6_K, Q8_0)
// ===========================================================================
//
// Each 16-row panel stores 16 output rows interleaved per 4-element k-slice into
// 64-byte aligned vectors so one `_mm512_dpbusd_epi32(acc[t], w_16x4, x_bcast[t])`
// advances 16 distinct output rows simultaneously with ZERO horizontal reductions,
// ZERO per-step f16_to_f32 conversions, and ZERO scale bit-unpacking on the hot path.

/// 16-row interleaved `Q4_K` super-block panel (`2,432 B` = `38` cache lines; `+5.5%` vs raw).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Panel16Q4K {
    pub d: [f32; 16],
    pub neg_dmin: [f32; 16],
    pub sc: [[u8; 16]; 8],
    pub min: [[u8; 16]; 8],
    pub qs: [[u8; 64]; 32],
}

impl Default for Panel16Q4K {
    fn default() -> Self {
        Self {
            d: [0.0; 16],
            neg_dmin: [0.0; 16],
            sc: [[0; 16]; 8],
            min: [[0; 16]; 8],
            qs: [[0; 64]; 32],
        }
    }
}

/// 16-row interleaved `Q5_K` super-block panel (`2,944 B` = `46` cache lines; `+4.5%` vs raw).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Panel16Q5K {
    pub d: [f32; 16],
    pub neg_dmin: [f32; 16],
    pub sc: [[u8; 16]; 8],
    pub min: [[u8; 16]; 8],
    pub qs: [[u8; 64]; 32],
    pub qh_lo: [[u64; 8]; 4],
    pub qh_hi: [[u64; 8]; 4],
}

impl Default for Panel16Q5K {
    fn default() -> Self {
        Self {
            d: [0.0; 16],
            neg_dmin: [0.0; 16],
            sc: [[0; 16]; 8],
            min: [[0; 16]; 8],
            qs: [[0; 64]; 32],
            qh_lo: [[0; 8]; 4],
            qh_hi: [[0; 8]; 4],
        }
    }
}

/// 16-row interleaved `Q6_K` super-block panel (`3,392 B` = `53` cache lines; `+0.95%` vs raw).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Panel16Q6K {
    pub d: [f32; 16],
    pub sc: [[i8; 16]; 16],
    pub ql: [[u8; 64]; 32],
    pub qh: [[u8; 64]; 16],
}

impl Default for Panel16Q6K {
    fn default() -> Self {
        Self {
            d: [0.0; 16],
            sc: [[0; 16]; 16],
            ql: [[0; 64]; 32],
            qh: [[0; 64]; 16],
        }
    }
}

/// 16-row interleaved `Q8_0` block panel (`576 B` = `9` cache lines; `+5.9%` vs raw).
/// Weights are stored shifted-unsigned (`w_u8 = (w_i8 as u8) ^ 0x80`) so `dpbusd` computes
/// exact signed `i8 x i8` via `acc - (x_blk.bsum << 7)` with zero `abs_epi8`/`sign_epi8`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Panel16Q8_0 {
    pub d: [f32; 16],
    pub qs: [[u8; 64]; 8],
}

impl Default for Panel16Q8_0 {
    fn default() -> Self {
        Self {
            d: [0.0; 16],
            qs: [[0; 64]; 8],
        }
    }
}

/// Repacked 16-row panel storage for AVX-512 VNNI GEMM/GEMV.
pub enum RepackedMatrix {
    Q4K {
        panels: Vec<Panel16Q4K>,
        n_panels: usize,
        nb: usize,
    },
    Q5K {
        panels: Vec<Panel16Q5K>,
        n_panels: usize,
        nb: usize,
    },
    Q6K {
        panels: Vec<Panel16Q6K>,
        n_panels: usize,
        nb: usize,
    },
    Q8_0 {
        panels: Vec<Panel16Q8_0>,
        n_panels: usize,
        nb: usize,
    },
}

impl RepackedMatrix {
    #[inline]
    pub fn n_panels(&self) -> usize {
        match self {
            RepackedMatrix::Q4K { n_panels, .. }
            | RepackedMatrix::Q5K { n_panels, .. }
            | RepackedMatrix::Q6K { n_panels, .. }
            | RepackedMatrix::Q8_0 { n_panels, .. } => *n_panels,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            RepackedMatrix::Q4K { panels, .. } => panels.len() * std::mem::size_of::<Panel16Q4K>(),
            RepackedMatrix::Q5K { panels, .. } => panels.len() * std::mem::size_of::<Panel16Q5K>(),
            RepackedMatrix::Q6K { panels, .. } => panels.len() * std::mem::size_of::<Panel16Q6K>(),
            RepackedMatrix::Q8_0 { panels, .. } => {
                panels.len() * std::mem::size_of::<Panel16Q8_0>()
            }
        }
    }

    /// Allocate uninitialized-zeroed panel storage for `ggml_type` (`n_rows / 16` panels).
    /// Returns `None` for unsupported types or dimensions not divisible by block size.
    pub fn alloc_for(ggml_type: GgmlType, n_rows: usize, n_cols: usize) -> Option<Self> {
        let n_panels = n_rows / 16;
        if n_panels == 0 {
            return None;
        }
        match ggml_type {
            GgmlType::Q4K if n_cols % QK_K == 0 => {
                let nb = n_cols / QK_K;
                Some(RepackedMatrix::Q4K {
                    panels: vec![Panel16Q4K::default(); n_panels * nb],
                    n_panels,
                    nb,
                })
            }
            GgmlType::Q5K if n_cols % QK_K == 0 => {
                let nb = n_cols / QK_K;
                Some(RepackedMatrix::Q5K {
                    panels: vec![Panel16Q5K::default(); n_panels * nb],
                    n_panels,
                    nb,
                })
            }
            GgmlType::Q6K if n_cols % QK_K == 0 => {
                let nb = n_cols / QK_K;
                Some(RepackedMatrix::Q6K {
                    panels: vec![Panel16Q6K::default(); n_panels * nb],
                    n_panels,
                    nb,
                })
            }
            GgmlType::Q8_0 if n_cols % 32 == 0 => {
                let nb = n_cols / 32;
                Some(RepackedMatrix::Q8_0 {
                    panels: vec![Panel16Q8_0::default(); n_panels * nb],
                    n_panels,
                    nb,
                })
            }
            _ => None,
        }
    }

    /// Repack panels `p0..p1` from raw GGUF weight slice `raw_mat` (`n_rows * row_bytes`).
    /// Safe to invoke concurrently across disjoint `[p0..p1)` ranges via raw pointer wrapper.
    pub fn repack_single_panel(&mut self, p: usize, raw_mat: &[u8], row_bytes: usize) {
        match self {
            RepackedMatrix::Q4K { panels, nb, .. } => {
                repack_panel16_q4_k(raw_mat, p * 16, row_bytes, *nb, &mut panels[p * *nb..(p + 1) * *nb]);
            }
            RepackedMatrix::Q5K { panels, nb, .. } => {
                repack_panel16_q5_k(raw_mat, p * 16, row_bytes, *nb, &mut panels[p * *nb..(p + 1) * *nb]);
            }
            RepackedMatrix::Q6K { panels, nb, .. } => {
                repack_panel16_q6_k(raw_mat, p * 16, row_bytes, *nb, &mut panels[p * *nb..(p + 1) * *nb]);
            }
            RepackedMatrix::Q8_0 { panels, nb, .. } => {
                repack_panel16_q8_0(raw_mat, p * 16, row_bytes, *nb, &mut panels[p * *nb..(p + 1) * *nb]);
            }
        }
    }

    /// Single-threaded full repack convenience helper (used by unit tests).
    pub fn from_raw(ggml_type: GgmlType, raw_mat: &[u8], n_rows: usize, n_cols: usize) -> Option<Self> {
        let row_bytes = row_byte_stride(ggml_type, n_cols).ok()?;
        let mut rep = Self::alloc_for(ggml_type, n_rows, n_cols)?;
        let np = rep.n_panels();
        for p in 0..np {
            rep.repack_single_panel(p, raw_mat, row_bytes);
        }
        Some(rep)
    }

    /// Compute 16 output rows (`panel p`) for a single token (`NR = 1` decode) using 4-way
    /// unrolled `vpdpbusd` accumulators to break the 4-cycle VNNI latency dependency chain.
    #[inline]
    pub fn dot_panel16_single(
        &self,
        p: usize,
        x_q8k: &[BlockQ8K],
        x_q8_0: &[BlockQ8_0],
        out16: &mut [f32; 16],
    ) {
        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni() {
            match self {
                RepackedMatrix::Q4K { panels, nb, .. } => {
                    let sl = &panels[p * *nb..(p + 1) * *nb];
                    unsafe { dot_panel16_q4_k_q8_k_vnni_1(sl, x_q8k.as_ptr(), out16) };
                    return;
                }
                RepackedMatrix::Q5K { panels, nb, .. } => {
                    let sl = &panels[p * *nb..(p + 1) * *nb];
                    unsafe { dot_panel16_q5_k_q8_k_vnni_1(sl, x_q8k.as_ptr(), out16) };
                    return;
                }
                RepackedMatrix::Q6K { panels, nb, .. } => {
                    let sl = &panels[p * *nb..(p + 1) * *nb];
                    unsafe { dot_panel16_q6_k_q8_k_vnni_1(sl, x_q8k.as_ptr(), out16) };
                    return;
                }
                RepackedMatrix::Q8_0 { panels, nb, .. } => {
                    let sl = &panels[p * *nb..(p + 1) * *nb];
                    unsafe { dot_panel16_q8_0_q8_0_vnni_1(sl, x_q8_0.as_ptr(), out16) };
                    return;
                }
            }
        }
        let _ = (p, x_q8k, x_q8_0, out16);
    }

    /// Compute 16 output rows (`panel p`) across `m` tokens (`out_tokens[t][0..16]`).
    #[inline]
    pub fn dot_panel16_multi(
        &self,
        p: usize,
        xs_q8k: &[&[BlockQ8K]],
        xs_q8_0: &[&[BlockQ8_0]],
        out_tokens: &mut [[f32; 16]],
    ) {
        match self {
            RepackedMatrix::Q4K { panels, nb, .. } => {
                let sl = &panels[p * *nb..(p + 1) * *nb];
                dot_panel16_q4_k_q8_k_multi(sl, xs_q8k, out_tokens);
            }
            RepackedMatrix::Q5K { panels, nb, .. } => {
                let sl = &panels[p * *nb..(p + 1) * *nb];
                dot_panel16_q5_k_q8_k_multi(sl, xs_q8k, out_tokens);
            }
            RepackedMatrix::Q6K { panels, nb, .. } => {
                let sl = &panels[p * *nb..(p + 1) * *nb];
                dot_panel16_q6_k_q8_k_multi(sl, xs_q8k, out_tokens);
            }
            RepackedMatrix::Q8_0 { panels, nb, .. } => {
                let sl = &panels[p * *nb..(p + 1) * *nb];
                dot_panel16_q8_0_q8_0_multi(sl, xs_q8_0, out_tokens);
            }
        }
    }
}

pub fn repack_panel16_q4_k(
    raw_mat: &[u8],
    r0: usize,
    row_bytes: usize,
    nb: usize,
    dst_blocks: &mut [Panel16Q4K],
) {
    for b in 0..nb {
        let pb = &mut dst_blocks[b];
        for lane in 0..16 {
            let off = (r0 + lane) * row_bytes + b * Q4_K_BLOCK_BYTES;
            let blk = &raw_mat[off..off + Q4_K_BLOCK_BYTES];
            pb.d[lane] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            pb.neg_dmin[lane] = -f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
            let qs = &blk[16..144];
            for chunk in 0..4 {
                let (s1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (s2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                pb.sc[chunk * 2][lane] = s1;
                pb.min[chunk * 2][lane] = m1;
                pb.sc[chunk * 2 + 1][lane] = s2;
                pb.min[chunk * 2 + 1][lane] = m2;
                let q_chunk = &qs[chunk * 32..chunk * 32 + 32];
                for k4 in 0..8 {
                    let dst4 = &mut pb.qs[chunk * 8 + k4][lane * 4..lane * 4 + 4];
                    dst4.copy_from_slice(&q_chunk[k4 * 4..k4 * 4 + 4]);
                }
            }
        }
    }
}

pub fn repack_panel16_q5_k(
    raw_mat: &[u8],
    r0: usize,
    row_bytes: usize,
    nb: usize,
    dst_blocks: &mut [Panel16Q5K],
) {
    for b in 0..nb {
        let pb = &mut dst_blocks[b];
        pb.qh_lo = [[0u64; 8]; 4];
        pb.qh_hi = [[0u64; 8]; 4];
        for lane in 0..16 {
            let off = (r0 + lane) * row_bytes + b * Q5_K_BLOCK_BYTES;
            let blk = &raw_mat[off..off + Q5_K_BLOCK_BYTES];
            pb.d[lane] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            pb.neg_dmin[lane] = -f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for chunk in 0..4 {
                let (s1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (s2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                pb.sc[chunk * 2][lane] = s1;
                pb.min[chunk * 2][lane] = m1;
                pb.sc[chunk * 2 + 1][lane] = s2;
                pb.min[chunk * 2 + 1][lane] = m2;
                let q_chunk = &qs[chunk * 32..chunk * 32 + 32];
                for k4 in 0..8 {
                    let dst4 = &mut pb.qs[chunk * 8 + k4][lane * 4..lane * 4 + 4];
                    dst4.copy_from_slice(&q_chunk[k4 * 4..k4 * 4 + 4]);
                    for j in 0..4 {
                        let bit_pos = lane * 4 + j;
                        let qh_byte = qh[k4 * 4 + j];
                        if (qh_byte & u1) != 0 {
                            pb.qh_lo[chunk][k4] |= 1u64 << bit_pos;
                        }
                        if (qh_byte & u2) != 0 {
                            pb.qh_hi[chunk][k4] |= 1u64 << bit_pos;
                        }
                    }
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }
}

pub fn repack_panel16_q6_k(
    raw_mat: &[u8],
    r0: usize,
    row_bytes: usize,
    nb: usize,
    dst_blocks: &mut [Panel16Q6K],
) {
    let mut q_row = [0u8; 256];
    for b in 0..nb {
        let pb = &mut dst_blocks[b];
        for lane in 0..16 {
            let off = (r0 + lane) * row_bytes + b * Q6_K_BLOCK_BYTES;
            let blk = &raw_mat[off..off + Q6_K_BLOCK_BYTES];
            pb.d[lane] = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            for sb in 0..16 {
                pb.sc[sb][lane] = blk[192 + sb] as i8;
            }
            for half in 0..2 {
                let ql = &blk[half * 64..half * 64 + 64];
                let qh = &blk[128 + half * 32..128 + half * 32 + 32];
                for l in 0..32 {
                    q_row[half * 128 + l] = (ql[l] & 0x0F) | ((qh[l] & 0x03) << 4);
                    q_row[half * 128 + l + 32] =
                        (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4);
                    q_row[half * 128 + l + 64] = (ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4);
                    q_row[half * 128 + l + 96] =
                        (ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4);
                }
            }
            for pair in 0..8 {
                let sb0 = pair * 2;
                let sb1 = sb0 + 1;
                for kp in 0..2 {
                    let k4_0 = kp * 2;
                    let k4_1 = k4_0 + 1;
                    for j in 0..4 {
                        let b_idx = lane * 4 + j;
                        let a0 = q_row[sb0 * 16 + k4_0 * 4 + j];
                        let b0 = q_row[sb1 * 16 + k4_0 * 4 + j];
                        let a1 = q_row[sb0 * 16 + k4_1 * 4 + j];
                        let b1 = q_row[sb1 * 16 + k4_1 * 4 + j];
                        pb.ql[pair * 4 + k4_0][b_idx] = (a0 & 0x0F) | ((b0 & 0x0F) << 4);
                        pb.ql[pair * 4 + k4_1][b_idx] = (a1 & 0x0F) | ((b1 & 0x0F) << 4);
                        pb.qh[pair * 2 + kp][b_idx] =
                            (a0 >> 4) | ((b0 >> 4) << 2) | ((a1 >> 4) << 4) | ((b1 >> 4) << 6);
                    }
                }
            }
        }
    }
}

pub fn repack_panel16_q8_0(
    raw_mat: &[u8],
    r0: usize,
    row_bytes: usize,
    nb: usize,
    dst_blocks: &mut [Panel16Q8_0],
) {
    for b in 0..nb {
        let pb = &mut dst_blocks[b];
        for lane in 0..16 {
            let off = (r0 + lane) * row_bytes + b * 34;
            let blk = &raw_mat[off..off + 34];
            pb.d[lane] = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..34];
            for k4 in 0..8 {
                for j in 0..4 {
                    // Exact unsigned shift: (w_i8 + 128) as u8 == raw_u8 ^ 0x80
                    pb.qs[k4][lane * 4 + j] = qs[k4 * 4 + j] ^ 0x80;
                }
            }
        }
    }
}

// --- AVX-512 VNNI 16-Row Interleaved Micro-Kernels (NR = 1, 2, 4, 8) ---

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_panel16_q4_k_q8_k_vnni<const NR: usize>(
    panel_blocks: &[Panel16Q4K],
    xs: &[*const BlockQ8K; NR],
    out: &mut [[f32; 16]; NR],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = [_mm512_setzero_ps(); NR];

    for (bi, pb) in panel_blocks.iter().enumerate() {
        if bi + 1 < panel_blocks.len() {
            let next_p = (&panel_blocks[bi + 1] as *const _) as *const i8;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(next_p);
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(256));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(512));
            }
        }
        let vd = unsafe { _mm512_load_ps(pb.d.as_ptr()) };
        let vneg_dmin = unsafe { _mm512_load_ps(pb.neg_dmin.as_ptr()) };
        let mut blk_i32 = [vzero; NR];
        let mut min_f32 = [_mm512_setzero_ps(); NR];
        for chunk in 0..4 {
            let mut acc_lo = [vzero; NR];
            let mut acc_hi = [vzero; NR];
            let x_lo_base = chunk * 64;
            let x_hi_base = x_lo_base + 32;
            let q_base = chunk * 8;
            for k4 in 0..8 {
                let p = unsafe { _mm512_load_si512(pb.qs[q_base + k4].as_ptr() as *const __m512i) };
                let w_lo = _mm512_and_si512(p, mask_0f);
                let w_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(p), mask_0f);
                let off_lo = x_lo_base + k4 * 4;
                let off_hi = x_hi_base + k4 * 4;
                for t in 0..NR {
                    let xb = unsafe { &*xs[t].add(bi) };
                    let xlo = _mm512_set1_epi32(unsafe {
                        (xb.qs.as_ptr().add(off_lo) as *const i32).read_unaligned()
                    });
                    let xhi = _mm512_set1_epi32(unsafe {
                        (xb.qs.as_ptr().add(off_hi) as *const i32).read_unaligned()
                    });
                    acc_lo[t] = _mm512_dpbusd_epi32(acc_lo[t], w_lo, xlo);
                    acc_hi[t] = _mm512_dpbusd_epi32(acc_hi[t], w_hi, xhi);
                }
            }
            let sb0 = chunk * 2;
            let sb1 = sb0 + 1;
            let sc0 = _mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(pb.sc[sb0].as_ptr() as *const __m128i)
            });
            let sc1 = _mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(pb.sc[sb1].as_ptr() as *const __m128i)
            });
            let m0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(pb.min[sb0].as_ptr() as *const __m128i)
            }));
            let m1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(pb.min[sb1].as_ptr() as *const __m128i)
            }));
            for t in 0..NR {
                let xb = unsafe { &*xs[t].add(bi) };
                blk_i32[t] = _mm512_add_epi32(blk_i32[t], _mm512_mullo_epi32(acc_lo[t], sc0));
                blk_i32[t] = _mm512_add_epi32(blk_i32[t], _mm512_mullo_epi32(acc_hi[t], sc1));
                min_f32[t] = _mm512_fmadd_ps(m0, _mm512_set1_ps(xb.bsums32_f32[sb0]), min_f32[t]);
                min_f32[t] = _mm512_fmadd_ps(m1, _mm512_set1_ps(xb.bsums32_f32[sb1]), min_f32[t]);
            }
        }
        for t in 0..NR {
            let xb = unsafe { &*xs[t].add(bi) };
            let vdx = _mm512_mul_ps(vd, _mm512_set1_ps(xb.d));
            let acc_t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk_i32[t]), vdx, row_acc[t]);
            row_acc[t] = _mm512_fmadd_ps(min_f32[t], vneg_dmin, acc_t);
        }
    }
    for t in 0..NR {
        unsafe { _mm512_storeu_ps(out[t].as_mut_ptr(), row_acc[t]) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_panel16_q5_k_q8_k_vnni<const NR: usize>(
    panel_blocks: &[Panel16Q5K],
    xs: &[*const BlockQ8K; NR],
    out: &mut [[f32; 16]; NR],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let v16 = _mm512_set1_epi8(16);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = [_mm512_setzero_ps(); NR];

    for (bi, pb) in panel_blocks.iter().enumerate() {
        if bi + 1 < panel_blocks.len() {
            let next_p = (&panel_blocks[bi + 1] as *const _) as *const i8;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(next_p);
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(256));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(512));
            }
        }
        let vd = unsafe { _mm512_load_ps(pb.d.as_ptr()) };
        let vneg_dmin = unsafe { _mm512_load_ps(pb.neg_dmin.as_ptr()) };
        let mut blk_i32 = [vzero; NR];
        let mut min_f32 = [_mm512_setzero_ps(); NR];
        for chunk in 0..4 {
            let mut acc_lo = [vzero; NR];
            let mut acc_hi = [vzero; NR];
            let x_lo_base = chunk * 64;
            let x_hi_base = x_lo_base + 32;
            let q_base = chunk * 8;
            for k4 in 0..8 {
                let p = unsafe { _mm512_load_si512(pb.qs[q_base + k4].as_ptr() as *const __m512i) };
                let w_lo0 = _mm512_and_si512(p, mask_0f);
                let w_hi0 = _mm512_and_si512(_mm512_srli_epi16::<4>(p), mask_0f);
                let w_lo = _mm512_mask_add_epi8(w_lo0, pb.qh_lo[chunk][k4], w_lo0, v16);
                let w_hi = _mm512_mask_add_epi8(w_hi0, pb.qh_hi[chunk][k4], w_hi0, v16);
                let off_lo = x_lo_base + k4 * 4;
                let off_hi = x_hi_base + k4 * 4;
                for t in 0..NR {
                    let xb = unsafe { &*xs[t].add(bi) };
                    let xlo = _mm512_set1_epi32(unsafe {
                        (xb.qs.as_ptr().add(off_lo) as *const i32).read_unaligned()
                    });
                    let xhi = _mm512_set1_epi32(unsafe {
                        (xb.qs.as_ptr().add(off_hi) as *const i32).read_unaligned()
                    });
                    acc_lo[t] = _mm512_dpbusd_epi32(acc_lo[t], w_lo, xlo);
                    acc_hi[t] = _mm512_dpbusd_epi32(acc_hi[t], w_hi, xhi);
                }
            }
            let sb0 = chunk * 2;
            let sb1 = sb0 + 1;
            let sc0 = _mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(pb.sc[sb0].as_ptr() as *const __m128i)
            });
            let sc1 = _mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(pb.sc[sb1].as_ptr() as *const __m128i)
            });
            let m0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(pb.min[sb0].as_ptr() as *const __m128i)
            }));
            let m1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(pb.min[sb1].as_ptr() as *const __m128i)
            }));
            for t in 0..NR {
                let xb = unsafe { &*xs[t].add(bi) };
                blk_i32[t] = _mm512_add_epi32(blk_i32[t], _mm512_mullo_epi32(acc_lo[t], sc0));
                blk_i32[t] = _mm512_add_epi32(blk_i32[t], _mm512_mullo_epi32(acc_hi[t], sc1));
                min_f32[t] = _mm512_fmadd_ps(m0, _mm512_set1_ps(xb.bsums32_f32[sb0]), min_f32[t]);
                min_f32[t] = _mm512_fmadd_ps(m1, _mm512_set1_ps(xb.bsums32_f32[sb1]), min_f32[t]);
            }
        }
        for t in 0..NR {
            let xb = unsafe { &*xs[t].add(bi) };
            let vdx = _mm512_mul_ps(vd, _mm512_set1_ps(xb.d));
            let acc_t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk_i32[t]), vdx, row_acc[t]);
            row_acc[t] = _mm512_fmadd_ps(min_f32[t], vneg_dmin, acc_t);
        }
    }
    for t in 0..NR {
        unsafe { _mm512_storeu_ps(out[t].as_mut_ptr(), row_acc[t]) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_panel16_q6_k_q8_k_vnni<const NR: usize>(
    panel_blocks: &[Panel16Q6K],
    xs: &[*const BlockQ8K; NR],
    out: &mut [[f32; 16]; NR],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_30 = _mm512_set1_epi8(0x30);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = [_mm512_setzero_ps(); NR];

    for (bi, pb) in panel_blocks.iter().enumerate() {
        if bi + 1 < panel_blocks.len() {
            let next_p = (&panel_blocks[bi + 1] as *const _) as *const i8;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(next_p);
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(256));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(512));
            }
        }
        let vd = unsafe { _mm512_load_ps(pb.d.as_ptr()) };
        let mut blk_i32 = [vzero; NR];
        for pair in 0..8 {
            let sb0 = pair * 2;
            let sb1 = sb0 + 1;
            let mut acc_lo = [vzero; NR];
            let mut acc_hi = [vzero; NR];
            for kp in 0..2 {
                let qh_v = unsafe {
                    _mm512_load_si512(pb.qh[pair * 2 + kp].as_ptr() as *const __m512i)
                };
                // First k4 slice in pair (k4 = kp*2)
                let k4_0 = kp * 2;
                let ql0 = unsafe {
                    _mm512_load_si512(pb.ql[pair * 4 + k4_0].as_ptr() as *const __m512i)
                };
                let w_lo0 = _mm512_or_si512(
                    _mm512_and_si512(ql0, mask_0f),
                    _mm512_and_si512(_mm512_slli_epi16::<4>(qh_v), mask_30),
                );
                let w_hi0 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), mask_0f),
                    _mm512_and_si512(_mm512_slli_epi16::<2>(qh_v), mask_30),
                );
                let off_lo0 = sb0 * 16 + k4_0 * 4;
                let off_hi0 = sb1 * 16 + k4_0 * 4;
                for t in 0..NR {
                    let xb = unsafe { &*xs[t].add(bi) };
                    let xlo = _mm512_set1_epi32(unsafe {
                        (xb.qs.as_ptr().add(off_lo0) as *const i32).read_unaligned()
                    });
                    let xhi = _mm512_set1_epi32(unsafe {
                        (xb.qs.as_ptr().add(off_hi0) as *const i32).read_unaligned()
                    });
                    acc_lo[t] = _mm512_dpbusd_epi32(acc_lo[t], w_lo0, xlo);
                    acc_hi[t] = _mm512_dpbusd_epi32(acc_hi[t], w_hi0, xhi);
                }

                // Second k4 slice in pair (k4 = kp*2 + 1)
                let k4_1 = k4_0 + 1;
                let ql1 = unsafe {
                    _mm512_load_si512(pb.ql[pair * 4 + k4_1].as_ptr() as *const __m512i)
                };
                let w_lo1 = _mm512_or_si512(
                    _mm512_and_si512(ql1, mask_0f),
                    _mm512_and_si512(qh_v, mask_30),
                );
                let w_hi1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), mask_0f),
                    _mm512_and_si512(_mm512_srli_epi16::<2>(qh_v), mask_30),
                );
                let off_lo1 = sb0 * 16 + k4_1 * 4;
                let off_hi1 = sb1 * 16 + k4_1 * 4;
                for t in 0..NR {
                    let xb = unsafe { &*xs[t].add(bi) };
                    let xlo = _mm512_set1_epi32(unsafe {
                        (xb.qs.as_ptr().add(off_lo1) as *const i32).read_unaligned()
                    });
                    let xhi = _mm512_set1_epi32(unsafe {
                        (xb.qs.as_ptr().add(off_hi1) as *const i32).read_unaligned()
                    });
                    acc_lo[t] = _mm512_dpbusd_epi32(acc_lo[t], w_lo1, xlo);
                    acc_hi[t] = _mm512_dpbusd_epi32(acc_hi[t], w_hi1, xhi);
                }
            }

            let sc0 = _mm512_cvtepi8_epi32(unsafe {
                _mm_loadu_si128(pb.sc[sb0].as_ptr() as *const __m128i)
            });
            let sc1 = _mm512_cvtepi8_epi32(unsafe {
                _mm_loadu_si128(pb.sc[sb1].as_ptr() as *const __m128i)
            });

            for t in 0..NR {
                let xb = unsafe { &*xs[t].add(bi) };
                let b0 = _mm512_set1_epi32((xb.bsums[sb0] as i32) << 5);
                let b1 = _mm512_set1_epi32((xb.bsums[sb1] as i32) << 5);
                let net_lo = _mm512_sub_epi32(acc_lo[t], b0);
                let net_hi = _mm512_sub_epi32(acc_hi[t], b1);
                blk_i32[t] = _mm512_add_epi32(blk_i32[t], _mm512_mullo_epi32(net_lo, sc0));
                blk_i32[t] = _mm512_add_epi32(blk_i32[t], _mm512_mullo_epi32(net_hi, sc1));
            }
        }
        for t in 0..NR {
            let xb = unsafe { &*xs[t].add(bi) };
            let vdx = _mm512_mul_ps(vd, _mm512_set1_ps(xb.d));
            row_acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk_i32[t]), vdx, row_acc[t]);
        }
    }
    for t in 0..NR {
        unsafe { _mm512_storeu_ps(out[t].as_mut_ptr(), row_acc[t]) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_panel16_q8_0_q8_0_vnni<const NR: usize>(
    panel_blocks: &[Panel16Q8_0],
    xs: &[*const BlockQ8_0; NR],
    out: &mut [[f32; 16]; NR],
) {
    use core::arch::x86_64::*;
    let vzero = _mm512_setzero_si512();
    let mut row_acc = [_mm512_setzero_ps(); NR];

    for (bi, pb) in panel_blocks.iter().enumerate() {
        if bi + 1 < panel_blocks.len() {
            let next_p = (&panel_blocks[bi + 1] as *const _) as *const i8;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(next_p);
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(256));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(512));
            }
        }
        let vd = unsafe { _mm512_load_ps(pb.d.as_ptr()) };
        let mut acc = [vzero; NR];
        for k4 in 0..8 {
            let w = unsafe { _mm512_load_si512(pb.qs[k4].as_ptr() as *const __m512i) };
            let off = k4 * 4;
            for t in 0..NR {
                let xb = unsafe { &*xs[t].add(bi) };
                let xv = _mm512_set1_epi32(unsafe {
                    (xb.qs.as_ptr().add(off) as *const i32).read_unaligned()
                });
                acc[t] = _mm512_dpbusd_epi32(acc[t], w, xv);
            }
        }
        for t in 0..NR {
            let xb = unsafe { &*xs[t].add(bi) };
            let bias = _mm512_set1_epi32(xb.bsum << 7);
            let net = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[t], bias));
            row_acc[t] = _mm512_fmadd_ps(net, _mm512_mul_ps(vd, _mm512_set1_ps(xb.d)), row_acc[t]);
        }
    }
    for t in 0..NR {
        unsafe { _mm512_storeu_ps(out[t].as_mut_ptr(), row_acc[t]) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_panel16_q4_k_q8_k_vnni_1(
    panel_blocks: &[Panel16Q4K],
    x: *const BlockQ8K,
    out: &mut [f32; 16],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = _mm512_setzero_ps();

    for (bi, pb) in panel_blocks.iter().enumerate() {
        if bi + 1 < panel_blocks.len() {
            let next_p = (&panel_blocks[bi + 1] as *const Panel16Q4K) as *const i8;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(next_p);
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(256));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(512));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(1024));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(1536));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(2048));
            }
        }
        let xb = unsafe { &*x.add(bi) };
        let vd = _mm512_mul_ps(unsafe { _mm512_load_ps(pb.d.as_ptr()) }, _mm512_set1_ps(xb.d));
        let vneg_dmin = unsafe { _mm512_load_ps(pb.neg_dmin.as_ptr()) };
        let mut blk_i32 = vzero;
        let mut min_f32 = _mm512_setzero_ps();
        for chunk in 0..4 {
            let mut alo0 = vzero;
            let mut ahi0 = vzero;
            let mut alo1 = vzero;
            let mut ahi1 = vzero;
            let x_lo_base = chunk * 64;
            let x_hi_base = x_lo_base + 32;
            let q_base = chunk * 8;
            let mut k4 = 0usize;
            while k4 < 8 {
                let p0 = unsafe { _mm512_load_si512(pb.qs[q_base + k4].as_ptr() as *const __m512i) };
                let p1 = unsafe { _mm512_load_si512(pb.qs[q_base + k4 + 1].as_ptr() as *const __m512i) };
                let xlo0 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(x_lo_base + k4 * 4) as *const i32).read_unaligned() });
                let xhi0 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(x_hi_base + k4 * 4) as *const i32).read_unaligned() });
                let xlo1 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(x_lo_base + (k4 + 1) * 4) as *const i32).read_unaligned() });
                let xhi1 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(x_hi_base + (k4 + 1) * 4) as *const i32).read_unaligned() });
                alo0 = _mm512_dpbusd_epi32(alo0, _mm512_and_si512(p0, mask_0f), xlo0);
                ahi0 = _mm512_dpbusd_epi32(ahi0, _mm512_and_si512(_mm512_srli_epi16::<4>(p0), mask_0f), xhi0);
                alo1 = _mm512_dpbusd_epi32(alo1, _mm512_and_si512(p1, mask_0f), xlo1);
                ahi1 = _mm512_dpbusd_epi32(ahi1, _mm512_and_si512(_mm512_srli_epi16::<4>(p1), mask_0f), xhi1);
                k4 += 2;
            }
            let sb0 = chunk * 2;
            let sb1 = sb0 + 1;
            let sc0 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(pb.sc[sb0].as_ptr() as *const __m128i) });
            let sc1 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(pb.sc[sb1].as_ptr() as *const __m128i) });
            let m0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(pb.min[sb0].as_ptr() as *const __m128i) }));
            let m1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(pb.min[sb1].as_ptr() as *const __m128i) }));
            blk_i32 = _mm512_add_epi32(blk_i32, _mm512_mullo_epi32(_mm512_add_epi32(alo0, alo1), sc0));
            blk_i32 = _mm512_add_epi32(blk_i32, _mm512_mullo_epi32(_mm512_add_epi32(ahi0, ahi1), sc1));
            min_f32 = _mm512_fmadd_ps(m0, _mm512_set1_ps(xb.bsums32_f32[sb0]), min_f32);
            min_f32 = _mm512_fmadd_ps(m1, _mm512_set1_ps(xb.bsums32_f32[sb1]), min_f32);
        }
        row_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk_i32), vd, row_acc);
        row_acc = _mm512_fmadd_ps(min_f32, vneg_dmin, row_acc);
    }
    unsafe { _mm512_storeu_ps(out.as_mut_ptr(), row_acc) };
}

/// Dedicated single-token (`NR = 1`) 4-way unrolled `Q5_K x Q8_K` AVX-512 VNNI panel kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_panel16_q5_k_q8_k_vnni_1(
    panel_blocks: &[Panel16Q5K],
    x: *const BlockQ8K,
    out: &mut [f32; 16],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let v16 = _mm512_set1_epi8(16);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = _mm512_setzero_ps();

    for (bi, pb) in panel_blocks.iter().enumerate() {
        if bi + 1 < panel_blocks.len() {
            let next_p = (&panel_blocks[bi + 1] as *const Panel16Q5K) as *const i8;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(next_p);
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(256));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(512));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(1024));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(1536));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(2048));
            }
        }
        let xb = unsafe { &*x.add(bi) };
        let vd = _mm512_mul_ps(unsafe { _mm512_load_ps(pb.d.as_ptr()) }, _mm512_set1_ps(xb.d));
        let vneg_dmin = unsafe { _mm512_load_ps(pb.neg_dmin.as_ptr()) };
        let mut blk_i32 = vzero;
        let mut min_f32 = _mm512_setzero_ps();
        for chunk in 0..4 {
            let mut alo0 = vzero;
            let mut ahi0 = vzero;
            let mut alo1 = vzero;
            let mut ahi1 = vzero;
            let x_lo_base = chunk * 64;
            let x_hi_base = x_lo_base + 32;
            let q_base = chunk * 8;
            let mut k4 = 0usize;
            while k4 < 8 {
                let p0 = unsafe { _mm512_load_si512(pb.qs[q_base + k4].as_ptr() as *const __m512i) };
                let p1 = unsafe { _mm512_load_si512(pb.qs[q_base + k4 + 1].as_ptr() as *const __m512i) };
                let w_lo0_0 = _mm512_and_si512(p0, mask_0f);
                let w_hi0_0 = _mm512_and_si512(_mm512_srli_epi16::<4>(p0), mask_0f);
                let w_lo0 = _mm512_mask_add_epi8(w_lo0_0, pb.qh_lo[chunk][k4], w_lo0_0, v16);
                let w_hi0 = _mm512_mask_add_epi8(w_hi0_0, pb.qh_hi[chunk][k4], w_hi0_0, v16);
                let w_lo1_0 = _mm512_and_si512(p1, mask_0f);
                let w_hi1_0 = _mm512_and_si512(_mm512_srli_epi16::<4>(p1), mask_0f);
                let w_lo1 = _mm512_mask_add_epi8(w_lo1_0, pb.qh_lo[chunk][k4 + 1], w_lo1_0, v16);
                let w_hi1 = _mm512_mask_add_epi8(w_hi1_0, pb.qh_hi[chunk][k4 + 1], w_hi1_0, v16);
                let xlo0 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(x_lo_base + k4 * 4) as *const i32).read_unaligned() });
                let xhi0 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(x_hi_base + k4 * 4) as *const i32).read_unaligned() });
                let xlo1 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(x_lo_base + (k4 + 1) * 4) as *const i32).read_unaligned() });
                let xhi1 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(x_hi_base + (k4 + 1) * 4) as *const i32).read_unaligned() });
                alo0 = _mm512_dpbusd_epi32(alo0, w_lo0, xlo0);
                ahi0 = _mm512_dpbusd_epi32(ahi0, w_hi0, xhi0);
                alo1 = _mm512_dpbusd_epi32(alo1, w_lo1, xlo1);
                ahi1 = _mm512_dpbusd_epi32(ahi1, w_hi1, xhi1);
                k4 += 2;
            }
            let sb0 = chunk * 2;
            let sb1 = sb0 + 1;
            let sc0 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(pb.sc[sb0].as_ptr() as *const __m128i) });
            let sc1 = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(pb.sc[sb1].as_ptr() as *const __m128i) });
            let m0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(pb.min[sb0].as_ptr() as *const __m128i) }));
            let m1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(pb.min[sb1].as_ptr() as *const __m128i) }));
            blk_i32 = _mm512_add_epi32(blk_i32, _mm512_mullo_epi32(_mm512_add_epi32(alo0, alo1), sc0));
            blk_i32 = _mm512_add_epi32(blk_i32, _mm512_mullo_epi32(_mm512_add_epi32(ahi0, ahi1), sc1));
            min_f32 = _mm512_fmadd_ps(m0, _mm512_set1_ps(xb.bsums32_f32[sb0]), min_f32);
            min_f32 = _mm512_fmadd_ps(m1, _mm512_set1_ps(xb.bsums32_f32[sb1]), min_f32);
        }
        row_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk_i32), vd, row_acc);
        row_acc = _mm512_fmadd_ps(min_f32, vneg_dmin, row_acc);
    }
    unsafe { _mm512_storeu_ps(out.as_mut_ptr(), row_acc) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_panel16_q6_k_q8_k_vnni_1(
    panel_blocks: &[Panel16Q6K],
    x: *const BlockQ8K,
    out: &mut [f32; 16],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_30 = _mm512_set1_epi8(0x30);
    let vzero = _mm512_setzero_si512();
    let mut row_acc = _mm512_setzero_ps();

    for (bi, pb) in panel_blocks.iter().enumerate() {
        if bi + 1 < panel_blocks.len() {
            let next_p = (&panel_blocks[bi + 1] as *const Panel16Q6K) as *const i8;
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(next_p);
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(256));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(512));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(1024));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(1536));
                _mm_prefetch::<_MM_HINT_T0>(next_p.add(2048));
            }
        }
        let xb = unsafe { &*x.add(bi) };
        let vd = _mm512_mul_ps(unsafe { _mm512_load_ps(pb.d.as_ptr()) }, _mm512_set1_ps(xb.d));
        let mut blk_i32 = vzero;
        for pair in 0..8 {
            let sb0 = pair * 2;
            let sb1 = sb0 + 1;
            let mut alo0 = vzero;
            let mut ahi0 = vzero;
            let mut alo1 = vzero;
            let mut ahi1 = vzero;
            for kp in 0..2 {
                let qh_v = unsafe { _mm512_load_si512(pb.qh[pair * 2 + kp].as_ptr() as *const __m512i) };
                let k4_0 = kp * 2;
                let k4_1 = k4_0 + 1;
                let ql0 = unsafe { _mm512_load_si512(pb.ql[pair * 4 + k4_0].as_ptr() as *const __m512i) };
                let ql1 = unsafe { _mm512_load_si512(pb.ql[pair * 4 + k4_1].as_ptr() as *const __m512i) };
                let w_lo0 = _mm512_or_si512(_mm512_and_si512(ql0, mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(qh_v), mask_30));
                let w_hi0 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(ql0), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<2>(qh_v), mask_30));
                let w_lo1 = _mm512_or_si512(_mm512_and_si512(ql1, mask_0f), _mm512_and_si512(qh_v, mask_30));
                let w_hi1 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(ql1), mask_0f), _mm512_and_si512(_mm512_srli_epi16::<2>(qh_v), mask_30));
                let xlo0 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(sb0 * 16 + k4_0 * 4) as *const i32).read_unaligned() });
                let xhi0 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(sb1 * 16 + k4_0 * 4) as *const i32).read_unaligned() });
                let xlo1 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(sb0 * 16 + k4_1 * 4) as *const i32).read_unaligned() });
                let xhi1 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(sb1 * 16 + k4_1 * 4) as *const i32).read_unaligned() });
                alo0 = _mm512_dpbusd_epi32(alo0, w_lo0, xlo0);
                ahi0 = _mm512_dpbusd_epi32(ahi0, w_hi0, xhi0);
                alo1 = _mm512_dpbusd_epi32(alo1, w_lo1, xlo1);
                ahi1 = _mm512_dpbusd_epi32(ahi1, w_hi1, xhi1);
            }
            let sc0 = _mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(pb.sc[sb0].as_ptr() as *const __m128i) });
            let sc1 = _mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(pb.sc[sb1].as_ptr() as *const __m128i) });
            let b0 = _mm512_set1_epi32((xb.bsums[sb0] as i32) << 5);
            let b1 = _mm512_set1_epi32((xb.bsums[sb1] as i32) << 5);
            let net0 = _mm512_sub_epi32(_mm512_add_epi32(alo0, alo1), b0);
            let net1 = _mm512_sub_epi32(_mm512_add_epi32(ahi0, ahi1), b1);
            blk_i32 = _mm512_add_epi32(blk_i32, _mm512_mullo_epi32(net0, sc0));
            blk_i32 = _mm512_add_epi32(blk_i32, _mm512_mullo_epi32(net1, sc1));
        }
        row_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(blk_i32), vd, row_acc);
    }
    unsafe { _mm512_storeu_ps(out.as_mut_ptr(), row_acc) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f",
    enable = "avx512bw",
    enable = "avx512dq",
    enable = "avx512vl",
    enable = "avx512vnni"
)]
unsafe fn dot_panel16_q8_0_q8_0_vnni_1(
    panel_blocks: &[Panel16Q8_0],
    x: *const BlockQ8_0,
    out: &mut [f32; 16],
) {
    use core::arch::x86_64::*;
    let vzero = _mm512_setzero_si512();
    let mut row_acc = _mm512_setzero_ps();

    for (bi, pb) in panel_blocks.iter().enumerate() {
        let xb = unsafe { &*x.add(bi) };
        let vd = _mm512_mul_ps(unsafe { _mm512_load_ps(pb.d.as_ptr()) }, _mm512_set1_ps(xb.d));
        let mut a0 = vzero;
        let mut a1 = vzero;
        let mut a2 = vzero;
        let mut a3 = vzero;
        let mut k4 = 0usize;
        while k4 < 8 {
            let w0 = unsafe { _mm512_load_si512(pb.qs[k4].as_ptr() as *const __m512i) };
            let w1 = unsafe { _mm512_load_si512(pb.qs[k4 + 1].as_ptr() as *const __m512i) };
            let w2 = unsafe { _mm512_load_si512(pb.qs[k4 + 2].as_ptr() as *const __m512i) };
            let w3 = unsafe { _mm512_load_si512(pb.qs[k4 + 3].as_ptr() as *const __m512i) };
            let x0 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add(k4 * 4) as *const i32).read_unaligned() });
            let x1 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add((k4 + 1) * 4) as *const i32).read_unaligned() });
            let x2 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add((k4 + 2) * 4) as *const i32).read_unaligned() });
            let x3 = _mm512_set1_epi32(unsafe { (xb.qs.as_ptr().add((k4 + 3) * 4) as *const i32).read_unaligned() });
            a0 = _mm512_dpbusd_epi32(a0, w0, x0);
            a1 = _mm512_dpbusd_epi32(a1, w1, x1);
            a2 = _mm512_dpbusd_epi32(a2, w2, x2);
            a3 = _mm512_dpbusd_epi32(a3, w3, x3);
            k4 += 4;
        }
        let sum = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
        let bias = _mm512_set1_epi32(xb.bsum << 7);
        let net = _mm512_cvtepi32_ps(_mm512_sub_epi32(sum, bias));
        row_acc = _mm512_fmadd_ps(net, vd, row_acc);
    }
    unsafe { _mm512_storeu_ps(out.as_mut_ptr(), row_acc) };
}

macro_rules! impl_panel16_multi_dispatch {
    ($fn_name:ident, $panel_ty:ty, $blk_ty:ty, $kernel_vnni:ident) => {
        #[inline]
        pub fn $fn_name(panel_blocks: &[$panel_ty], xs: &[&[$blk_ty]], out: &mut [[f32; 16]]) {
            let m = xs.len();
            if m == 0 {
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if has_avx512_vnni() {
                let mut idx = 0usize;
                while idx + 8 <= m {
                    let ptrs = [
                        xs[idx].as_ptr(),
                        xs[idx + 1].as_ptr(),
                        xs[idx + 2].as_ptr(),
                        xs[idx + 3].as_ptr(),
                        xs[idx + 4].as_ptr(),
                        xs[idx + 5].as_ptr(),
                        xs[idx + 6].as_ptr(),
                        xs[idx + 7].as_ptr(),
                    ];
                    let mut tmp = [[0.0f32; 16]; 8];
                    unsafe { $kernel_vnni::<8>(panel_blocks, &ptrs, &mut tmp) };
                    out[idx..idx + 8].copy_from_slice(&tmp);
                    idx += 8;
                }
                while idx + 4 <= m {
                    let ptrs = [
                        xs[idx].as_ptr(),
                        xs[idx + 1].as_ptr(),
                        xs[idx + 2].as_ptr(),
                        xs[idx + 3].as_ptr(),
                    ];
                    let mut tmp = [[0.0f32; 16]; 4];
                    unsafe { $kernel_vnni::<4>(panel_blocks, &ptrs, &mut tmp) };
                    out[idx..idx + 4].copy_from_slice(&tmp);
                    idx += 4;
                }
                while idx + 2 <= m {
                    let ptrs = [xs[idx].as_ptr(), xs[idx + 1].as_ptr()];
                    let mut tmp = [[0.0f32; 16]; 2];
                    unsafe { $kernel_vnni::<2>(panel_blocks, &ptrs, &mut tmp) };
                    out[idx..idx + 2].copy_from_slice(&tmp);
                    idx += 2;
                }
                if idx < m {
                    let mut tmp = [[0.0f32; 16]; 1];
                    unsafe { $kernel_vnni::<1>(panel_blocks, &[xs[idx].as_ptr()], &mut tmp) };
                    out[idx] = tmp[0];
                }
                return;
            }
            let _ = (panel_blocks, out);
        }
    };
}

impl_panel16_multi_dispatch!(
    dot_panel16_q4_k_q8_k_multi,
    Panel16Q4K,
    BlockQ8K,
    dot_panel16_q4_k_q8_k_vnni
);
impl_panel16_multi_dispatch!(
    dot_panel16_q5_k_q8_k_multi,
    Panel16Q5K,
    BlockQ8K,
    dot_panel16_q5_k_q8_k_vnni
);
impl_panel16_multi_dispatch!(
    dot_panel16_q6_k_q8_k_multi,
    Panel16Q6K,
    BlockQ8K,
    dot_panel16_q6_k_q8_k_vnni
);
impl_panel16_multi_dispatch!(
    dot_panel16_q8_0_q8_0_multi,
    Panel16Q8_0,
    BlockQ8_0,
    dot_panel16_q8_0_q8_0_vnni
);

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16_simple(v: f32) -> u16 {
        // Exact for powers of two / simple test constants like 0.5, 0.25, 0.125, 1.0, -0.5
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = (bits >> 13) & 0x03FF;
        if v == 0.0 {
            return sign;
        }
        let h_exp = ((exp + 15) as u16) << 10;
        sign | h_exp | (mant as u16)
    }

    #[test]
    fn ggml_k4_scale_min_bit_packing_exact() {
        let mut scales = [0u8; 12];
        // j=0..3: 6-bit d in scales[j] & 63, 6-bit m in scales[j+4] & 63
        // j=4..7: low 4 bits in scales[j+4] (d=low nibble, m=high nibble),
        //         high 2 bits in scales[j-4] >> 6 (for d) and scales[j] >> 6 (for m)
        // Construct known (d, m) for all 8 sub-blocks:
        let expected: [(u8, u8); 8] = [
            (13, 7),
            (42, 19),
            (63, 0),
            (1, 55),
            (53, 29), // 53 = 0b11_0101, 29 = 0b01_1101
            (18, 62), // 18 = 0b01_0010, 62 = 0b11_1110
            (37, 11), // 37 = 0b10_0101, 11 = 0b00_1011
            (9, 44),  // 9  = 0b00_1001, 44 = 0b10_1100
        ];
        for j in 0..4 {
            scales[j] = expected[j].0 | ((expected[j + 4].0 >> 4) << 6);
            scales[j + 4] = expected[j].1 | ((expected[j + 4].1 >> 4) << 6);
            scales[j + 8] = (expected[j + 4].0 & 0x0F) | ((expected[j + 4].1 & 0x0F) << 4);
        }
        for j in 0..8 {
            assert_eq!(get_scale_min_k4(j, &scales), expected[j], "sub-block {j}");
        }
    }

    #[test]
    fn q4_k_dequant_and_avx512_parity() {
        const N: usize = 512;
        let mut row = vec![0u8; (N / QK_K) * Q4_K_BLOCK_BYTES];
        let mut x = vec![0.0f32; N];
        let mut s = 0xA1B2_C3D4_E5F6_0719u64;
        for b in 0..(N / QK_K) {
            let blk = &mut row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&f32_to_f16_simple(0.001953125).to_le_bytes()); // 2^-9 (neural scale)
            blk[2..4].copy_from_slice(&f32_to_f16_simple(0.0009765625).to_le_bytes());
            for byte in &mut blk[4..144] {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *byte = (s & 0xFF) as u8;
            }
        }
        for xv in &mut x {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *xv = (((s % 201) as f32) - 100.0) * 0.01;
        }
        let mut deq = vec![0.0f32; N];
        dequant_q4_k_row(&row, &mut deq);
        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let sc = dot_q4_k_f32_scalar(&row, &x);
        let av = dot_q4_k_f32(&row, &x);
        assert!((ref_dot - sc).abs() < 1e-4, "ref={ref_dot} sc={sc}");
        assert!((sc - av).abs() < 1e-5, "Q4_K AVX-512 diff: sc={sc} av={av}");
        let mut x_q8k = vec![BlockQ8K::default(); N / QK_K];
        quantize_row_q8_k(&x, &mut x_q8k);
        let d1 = dot_q4_k_q8_k(&row, &x_q8k);
        let (r0, r1) = dot_2rows_q4_k_q8_k(&row, &row, &x_q8k);
        assert!((d1 - r0).abs() < 1e-6 && (d1 - r1).abs() < 1e-6, "2rows diff: d1={d1} r0={r0} r1={r1}");
    }

    #[test]
    fn q5_1_dequant_and_avx512_parity() {
        const N: usize = 640;
        let mut row = vec![0u8; (N / Q5_1_BLOCK_ELEMS) * Q5_1_BLOCK_BYTES];
        let mut x = vec![0.0f32; N];
        let mut s = 0x5151_ABCD_1234_9876u64;
        for b in 0..(N / Q5_1_BLOCK_ELEMS) {
            let blk = &mut row[b * Q5_1_BLOCK_BYTES..(b + 1) * Q5_1_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&f32_to_f16_simple(0.0625).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16_simple(-0.25).to_le_bytes());
            for byte in &mut blk[4..24] {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *byte = (s & 0xFF) as u8;
            }
        }
        for xv in &mut x {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *xv = (((s % 201) as f32) - 100.0) * 0.01;
        }
        let mut deq = vec![0.0f32; N];
        dequant_q5_1_row(&row, &mut deq);
        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let sc = dot_q5_1_f32_scalar(&row, &x);
        let av = dot_q5_1_f32(&row, &x);
        assert!((ref_dot - sc).abs() < 1e-4, "ref={ref_dot} sc={sc}");
        assert!((sc - av).abs() < 1e-5, "Q5_1 AVX-512 diff: sc={sc} av={av}");
    }

    #[test]
    fn q6_k_dequant_and_avx512_parity() {
        const N: usize = 512;
        let mut row = vec![0u8; (N / QK_K) * Q6_K_BLOCK_BYTES];
        let mut x = vec![0.0f32; N];
        let mut s = 0x6666_F00D_CAFE_BABEu64;
        for b in 0..(N / QK_K) {
            let blk = &mut row[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
            for byte in &mut blk[0..208] {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *byte = (s & 0xFF) as u8;
            }
            blk[208..210].copy_from_slice(&f32_to_f16_simple(0.00048828125).to_le_bytes()); // 2^-11 (neural scale)
        }
        for xv in &mut x {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *xv = (((s % 201) as f32) - 100.0) * 0.01;
        }
        let mut deq = vec![0.0f32; N];
        dequant_q6_k_row(&row, &mut deq);
        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let sc = dot_q6_k_f32_scalar(&row, &x);
        let av = dot_q6_k_f32(&row, &x);
        assert!((ref_dot - sc).abs() < 1e-4, "ref={ref_dot} sc={sc}");
        assert!((sc - av).abs() < 1e-5, "Q6_K AVX-512 diff: sc={sc} av={av}");
    }

    #[test]
    fn bf16_avx512_parity() {
        const N: usize = 512;
        let mut row = vec![0u8; N * 2];
        let mut x = vec![0.0f32; N];
        for i in 0..N {
            let v = (((i * 29) % 101) as f32 - 50.0) * 0.02;
            let bf = (v.to_bits() >> 16) as u16;
            row[i * 2..i * 2 + 2].copy_from_slice(&bf.to_le_bytes());
            x[i] = (((i * 13) % 89) as f32 - 44.0) * 0.015;
        }
        let sc = dot_bf16_f32_scalar(&row, &x);
        let av = dot_bf16_f32(&row, &x);
        assert!((sc - av).abs() < 1e-5, "BF16 AVX-512 diff: sc={sc} av={av}");
    }

    #[test]
    fn vnni_q4_k_q5_k_q5_1_q8_0_single_and_multi_parity() {
        // Test 15 tokens to exercise ALL 8 + 4 + 2 + 1 register-blocked VNNI tiles!
        const M: usize = 15;
        const N_EMBD: usize = 2560; // exact Qwen3.8 n_embd (10 QK_K blocks)
        const N_FF: usize = 640;    // exact Qwen3.8 n_ff (20 Q8_0/Q5_1 blocks)
        let mut s = 0xDEAD_BEEF_CAFE_2222u64;
        let mut next_u64 = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };

        // Build M random activation vectors for N_EMBD and N_FF
        let mut xs_embd = vec![vec![0.0f32; N_EMBD]; M];
        let mut xs_q8k = vec![vec![BlockQ8K::default(); N_EMBD / QK_K]; M];
        let mut xs_ff = vec![vec![0.0f32; N_FF]; M];
        let mut xs_q8_0 = vec![vec![BlockQ8_0::default(); N_FF / 32]; M];
        for k in 0..M {
            for v in &mut xs_embd[k] {
                *v = (((next_u64() % 2001) as f32) - 1000.0) * 0.002;
            }
            quantize_row_q8_k(&xs_embd[k], &mut xs_q8k[k]);
            for v in &mut xs_ff[k] {
                *v = (((next_u64() % 2001) as f32) - 1000.0) * 0.002;
            }
            quantize_row_q8_0(&xs_ff[k], &mut xs_q8_0[k]);
        }

        // 1. Q4_K x Q8_K
        let mut row_q4k = vec![0u8; (N_EMBD / QK_K) * Q4_K_BLOCK_BYTES];
        for b in 0..(N_EMBD / QK_K) {
            let blk = &mut row_q4k[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&f32_to_f16_simple(0.001953125).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16_simple(0.0009765625).to_le_bytes());
            for byte in &mut blk[4..144] {
                *byte = (next_u64() & 0xFF) as u8;
            }
        }
        let q8k_refs: Vec<&[BlockQ8K]> = xs_q8k.iter().map(|v| v.as_slice()).collect();
        let mut deq_q4k = vec![0.0f32; N_EMBD];
        dequant_q4_k_row(&row_q4k, &mut deq_q4k);
        let wn_q4k = deq_q4k.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut out_q4k = vec![0.0f32; M];
        dot_q4_k_q8_k_multi(&row_q4k, &q8k_refs, &mut out_q4k);
        for k in 0..M {
            let s1 = dot_q4_k_q8_k(&row_q4k, &xs_q8k[k]);
            let s_sc = dot_q4_k_q8_k_scalar(&row_q4k, &xs_q8k[k]);
            let fp_ref = dot_q4_k_f32_scalar(&row_q4k, &xs_embd[k]);
            let xn = xs_embd[k].iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((out_q4k[k] - s_sc).abs() < 1e-4, "Q4_K multi vs scalar k={k}: {} vs {}", out_q4k[k], s_sc);
            assert!((s1 - s_sc).abs() < 1e-4, "Q4_K single vs scalar k={k}: {} vs {}", s1, s_sc);
            let nerr = (out_q4k[k] - fp_ref).abs() / (wn_q4k * xn).max(1e-6);
            assert!(nerr < 2e-3, "Q4_K Q8_K vs FP32 ref k={k}: {} vs {} (nerr={nerr})", out_q4k[k], fp_ref);
        }

        // 2. Q5_K x Q8_K
        let mut row_q5k = vec![0u8; (N_EMBD / QK_K) * Q5_K_BLOCK_BYTES];
        for b in 0..(N_EMBD / QK_K) {
            let blk = &mut row_q5k[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&f32_to_f16_simple(0.001953125).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16_simple(0.0009765625).to_le_bytes());
            for byte in &mut blk[4..176] {
                *byte = (next_u64() & 0xFF) as u8;
            }
        }
        let mut deq_q5k = vec![0.0f32; N_EMBD];
        dequant_row_ggml(GgmlType::Q5K, &row_q5k, &mut deq_q5k).unwrap();
        let wn_q5k = deq_q5k.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut out_q5k = vec![0.0f32; M];
        dot_q5_k_q8_k_multi(&row_q5k, &q8k_refs, &mut out_q5k);
        for k in 0..M {
            let s1 = dot_q5_k_q8_k(&row_q5k, &xs_q8k[k]);
            let s_sc = dot_q5_k_q8_k_scalar(&row_q5k, &xs_q8k[k]);
            let fp_ref = dot_q5_k_f32_scalar(&row_q5k, &xs_embd[k]);
            let xn = xs_embd[k].iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((out_q5k[k] - s_sc).abs() < 1e-4, "Q5_K multi vs scalar k={k}: {} vs {}", out_q5k[k], s_sc);
            assert!((s1 - s_sc).abs() < 1e-4, "Q5_K single vs scalar k={k}: {} vs {}", s1, s_sc);
            let nerr = (out_q5k[k] - fp_ref).abs() / (wn_q5k * xn).max(1e-6);
            assert!(nerr < 2e-3, "Q5_K Q8_K vs FP32 ref k={k}: {} vs {} (nerr={nerr})", out_q5k[k], fp_ref);
        }

        // 3. Q5_1 x Q8_0
        let mut row_q5_1 = vec![0u8; (N_FF / 32) * Q5_1_BLOCK_BYTES];
        for b in 0..(N_FF / 32) {
            let blk = &mut row_q5_1[b * Q5_1_BLOCK_BYTES..(b + 1) * Q5_1_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&f32_to_f16_simple(0.0625).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16_simple(-0.25).to_le_bytes());
            for byte in &mut blk[4..24] {
                *byte = (next_u64() & 0xFF) as u8;
            }
        }
        let mut deq_q5_1 = vec![0.0f32; N_FF];
        dequant_q5_1_row(&row_q5_1, &mut deq_q5_1);
        let wn_q5_1 = deq_q5_1.iter().map(|v| v * v).sum::<f32>().sqrt();
        let q8_0_refs: Vec<&[BlockQ8_0]> = xs_q8_0.iter().map(|v| v.as_slice()).collect();
        let mut out_q5_1 = vec![0.0f32; M];
        dot_q5_1_q8_0_multi(&row_q5_1, &q8_0_refs, &mut out_q5_1);
        for k in 0..M {
            let s1 = dot_q5_1_q8_0(&row_q5_1, &xs_q8_0[k]);
            let s_sc = dot_q5_1_q8_0_scalar(&row_q5_1, &xs_q8_0[k]);
            let fp_ref = dot_q5_1_f32_scalar(&row_q5_1, &xs_ff[k]);
            let xn = xs_ff[k].iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((out_q5_1[k] - s_sc).abs() < 1e-4, "Q5_1 multi vs scalar k={k}: {} vs {}", out_q5_1[k], s_sc);
            assert!((s1 - s_sc).abs() < 1e-4, "Q5_1 single vs scalar k={k}: {} vs {}", s1, s_sc);
            let nerr = (out_q5_1[k] - fp_ref).abs() / (wn_q5_1 * xn).max(1e-6);
            assert!(nerr < 2e-3, "Q5_1 Q8_0 vs FP32 ref k={k}: {} vs {} (nerr={nerr})", out_q5_1[k], fp_ref);
        }

        // 4. Q8_0 x Q8_0
        let mut row_q8_0 = vec![0u8; (N_FF / 32) * 34];
        for b in 0..(N_FF / 32) {
            let blk = &mut row_q8_0[b * 34..(b + 1) * 34];
            blk[0..2].copy_from_slice(&f32_to_f16_simple(0.0625).to_le_bytes());
            for byte in &mut blk[2..34] {
                *byte = (next_u64() & 0xFF) as u8;
            }
        }
        let mut deq_q8_0 = vec![0.0f32; N_FF];
        dequant_row_ggml(GgmlType::Q8_0, &row_q8_0, &mut deq_q8_0).unwrap();
        let wn_q8_0 = deq_q8_0.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut out_q8_0 = vec![0.0f32; M];
        dot_q8_0_q8_0_multi(&row_q8_0, &q8_0_refs, &mut out_q8_0);
        for k in 0..M {
            let s1 = dot_q8_0_q8_0(&row_q8_0, &xs_q8_0[k]);
            let s_sc = dot_q8_0_q8_0_scalar(&row_q8_0, &xs_q8_0[k]);
            let fp_ref = dot_q8_0_f32_scalar(&row_q8_0, &xs_ff[k]);
            let xn = xs_ff[k].iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((out_q8_0[k] - s_sc).abs() < 1e-4, "Q8_0 multi vs scalar k={k}: {} vs {}", out_q8_0[k], s_sc);
            assert!((s1 - s_sc).abs() < 1e-4, "Q8_0 single vs scalar k={k}: {} vs {}", s1, s_sc);
            let nerr = (out_q8_0[k] - fp_ref).abs() / (wn_q8_0 * xn).max(1e-6);
            assert!(nerr < 2e-3, "Q8_0 Q8_0 vs FP32 ref k={k}: {} vs {} (nerr={nerr})", out_q8_0[k], fp_ref);
        }

        // 5. Q6_K x Q8_K
        let mut row_q6k = vec![0u8; (N_EMBD / QK_K) * Q6_K_BLOCK_BYTES];
        for b in 0..(N_EMBD / QK_K) {
            let blk = &mut row_q6k[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
            for byte in &mut blk[0..208] {
                *byte = (next_u64() & 0xFF) as u8;
            }
            blk[208..210].copy_from_slice(&f32_to_f16_simple(0.00048828125).to_le_bytes());
        }
        let mut deq_q6k = vec![0.0f32; N_EMBD];
        dequant_q6_k_row(&row_q6k, &mut deq_q6k);
        let wn_q6k = deq_q6k.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut out_q6k = vec![0.0f32; M];
        dot_q6_k_q8_k_multi(&row_q6k, &q8k_refs, &mut out_q6k);
        for k in 0..M {
            let s1 = dot_q6_k_q8_k(&row_q6k, &xs_q8k[k]);
            let s_sc = dot_q6_k_q8_k_scalar(&row_q6k, &xs_q8k[k]);
            let fp_ref = dot_q6_k_f32_scalar(&row_q6k, &xs_embd[k]);
            let xn = xs_embd[k].iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((out_q6k[k] - s_sc).abs() < 1e-4, "Q6_K multi vs scalar k={k}: {} vs {}", out_q6k[k], s_sc);
            assert!((s1 - s_sc).abs() < 1e-4, "Q6_K single vs scalar k={k}: {} vs {}", s1, s_sc);
            let nerr = (out_q6k[k] - fp_ref).abs() / (wn_q6k * xn).max(1e-6);
            assert!(nerr < 2e-3, "Q6_K Q8_K vs FP32 ref k={k}: {} vs {} (nerr={nerr})", out_q6k[k], fp_ref);
        }
    }

    #[test]
    fn vnni_adversarial_edge_case_fuzz_all_four_formats() {
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut rng = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        // 1. Test odd and even block counts (including tail paths) + zero scales + extreme spikes + sign flips
        for &nb_k in &[1usize, 3, 5] {
            let n = nb_k * QK_K;
            // Construct 13 adversarial activation vectors (covering K=8+4+1 tile decomposition!)
            let mut xs_f32: Vec<Vec<f32>> = Vec::with_capacity(13);
            xs_f32.push(vec![0.0; n]); // all zero
            xs_f32.push(vec![1e4; n]); // extreme positive saturation stress
            xs_f32.push(vec![-1e4; n]); // extreme negative saturation stress
            xs_f32.push((0..n).map(|i| if i % 2 == 0 { 1e3 } else { -1e3 }).collect()); // alternating sign flips
            xs_f32.push((0..n).map(|i| if i == 7 { 5000.0 } else { 1e-4 }).collect()); // outlier spike
            xs_f32.push((0..n).map(|i| if i % 32 == 0 { -250.0 } else { 0.01 * ((i % 7) as f32 - 3.0) }).collect());
            while xs_f32.len() < 13 {
                xs_f32.push(
                    (0..n)
                        .map(|_| {
                            let r = ((rng() >> 16) as i32 % 2001) as f32 / 100.0;
                            if (rng() & 31) == 0 { r * 100.0 } else { r }
                        })
                        .collect(),
                );
            }
            let xs_q8k: Vec<Vec<BlockQ8K>> = xs_f32
                .iter()
                .map(|x| {
                    let mut q = vec![BlockQ8K::default(); nb_k];
                    quantize_row_q8_k(x, &mut q);
                    q
                })
                .collect();
            let q8k_refs: Vec<&[BlockQ8K]> = xs_q8k.iter().map(|v| v.as_slice()).collect();

            // Q4_K with zero-scale block + max-scale block + random blocks
            let mut row_q4k = vec![0u8; nb_k * Q4_K_BLOCK_BYTES];
            for b in 0..nb_k {
                let blk = &mut row_q4k[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
                if b == 0 {
                    // Explicit zero d and dmin
                    blk[0..4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    blk[0..2].copy_from_slice(&f32_to_f16_simple(0.5).to_le_bytes());
                    blk[2..4].copy_from_slice(&f32_to_f16_simple(0.25).to_le_bytes());
                }
                for byte in &mut blk[4..Q4_K_BLOCK_BYTES] {
                    *byte = if b == 1 { 0xFF } else { (rng() & 0xFF) as u8 };
                }
            }
            let mut out = vec![0.0f32; xs_q8k.len()];
            dot_q4_k_q8_k_multi(&row_q4k, &q8k_refs, &mut out);
            for (k, &got) in out.iter().enumerate() {
                let sc = dot_q4_k_q8_k_scalar(&row_q4k, &xs_q8k[k]);
                let s1 = dot_q4_k_q8_k(&row_q4k, &xs_q8k[k]);
                assert!(got.is_finite() && sc.is_finite());
                let tol = 1e-4f32.max(sc.abs() * 1e-5);
                assert!((got - sc).abs() <= tol, "Q4_K fuzz nb={nb_k} k={k}: multi={got} scalar={sc}");
                assert!((s1 - sc).abs() <= tol, "Q4_K fuzz nb={nb_k} k={k}: single={s1} scalar={sc}");
            }

            // Q5_K with zero-scale block + all-ones qh/qs overflow stress + random blocks
            let mut row_q5k = vec![0u8; nb_k * Q5_K_BLOCK_BYTES];
            for b in 0..nb_k {
                let blk = &mut row_q5k[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
                if b == 0 {
                    blk[0..4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    blk[0..2].copy_from_slice(&f32_to_f16_simple(0.5).to_le_bytes());
                    blk[2..4].copy_from_slice(&f32_to_f16_simple(0.25).to_le_bytes());
                }
                for byte in &mut blk[4..Q5_K_BLOCK_BYTES] {
                    *byte = if b == 1 { 0xFF } else { (rng() & 0xFF) as u8 };
                }
            }
            dot_q5_k_q8_k_multi(&row_q5k, &q8k_refs, &mut out);
            for (k, &got) in out.iter().enumerate() {
                let sc = dot_q5_k_q8_k_scalar(&row_q5k, &xs_q8k[k]);
                let s1 = dot_q5_k_q8_k(&row_q5k, &xs_q8k[k]);
                assert!(got.is_finite() && sc.is_finite());
                let tol = 1e-4f32.max(sc.abs() * 1e-5);
                assert!((got - sc).abs() <= tol, "Q5_K fuzz nb={nb_k} k={k}: multi={got} scalar={sc}");
                assert!((s1 - sc).abs() <= tol, "Q5_K fuzz nb={nb_k} k={k}: single={s1} scalar={sc}");
            }

            // Q6_K with zero-scale block + extreme signed scales (-128 / +127) + all-ones qh/ql + random blocks
            let mut row_q6k = vec![0u8; nb_k * Q6_K_BLOCK_BYTES];
            for b in 0..nb_k {
                let blk = &mut row_q6k[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
                for byte in &mut blk[0..192] {
                    *byte = if b == 1 { 0xFF } else { (rng() & 0xFF) as u8 };
                }
                for (si, byte) in blk[192..208].iter_mut().enumerate() {
                    *byte = if b == 1 {
                        if si % 2 == 0 { 0x80 } else { 0x7F }
                    } else {
                        (rng() & 0xFF) as u8
                    };
                }
                if b == 0 {
                    blk[208..210].copy_from_slice(&[0, 0]);
                } else {
                    blk[208..210].copy_from_slice(&f32_to_f16_simple(0.25).to_le_bytes());
                }
            }
            dot_q6_k_q8_k_multi(&row_q6k, &q8k_refs, &mut out);
            for (k, &got) in out.iter().enumerate() {
                let sc = dot_q6_k_q8_k_scalar(&row_q6k, &xs_q8k[k]);
                let s1 = dot_q6_k_q8_k(&row_q6k, &xs_q8k[k]);
                assert!(got.is_finite() && sc.is_finite());
                let tol = 1e-4f32.max(sc.abs() * 1e-5);
                assert!((got - sc).abs() <= tol, "Q6_K fuzz nb={nb_k} k={k}: multi={got} scalar={sc}");
                assert!((s1 - sc).abs() <= tol, "Q6_K fuzz nb={nb_k} k={k}: single={s1} scalar={sc}");
            }
        }

        // 2. Q5_1 & Q8_0 with odd and even block counts (1, 3, 7, 20) stressing odd-tail path + saturation
        for &nb_32 in &[1usize, 3, 7, 20] {
            let n = nb_32 * 32;
            let mut xs_f32: Vec<Vec<f32>> = vec![
                vec![0.0; n],
                vec![1e4; n],
                vec![-1e4; n],
                (0..n).map(|i| if i % 2 == 0 { 100.0 } else { -100.0 }).collect(),
                (0..n).map(|i| if i == n - 1 { 9999.0 } else { -0.001 }).collect(),
            ];
            while xs_f32.len() < 13 {
                xs_f32.push(
                    (0..n)
                        .map(|_| ((rng() >> 16) as i32 % 4001 - 2000) as f32 * 0.05)
                        .collect(),
                );
            }
            let xs_q8: Vec<Vec<BlockQ8_0>> = xs_f32
                .iter()
                .map(|x| {
                    let mut q = vec![BlockQ8_0::default(); nb_32];
                    quantize_row_q8_0(x, &mut q);
                    q
                })
                .collect();
            let q8_refs: Vec<&[BlockQ8_0]> = xs_q8.iter().map(|v| v.as_slice()).collect();

            // Q5_1
            let mut row_q5_1 = vec![0u8; nb_32 * Q5_1_BLOCK_BYTES];
            for b in 0..nb_32 {
                let blk = &mut row_q5_1[b * Q5_1_BLOCK_BYTES..(b + 1) * Q5_1_BLOCK_BYTES];
                if b == 0 {
                    blk[0..4].copy_from_slice(&[0, 0, 0, 0]);
                } else {
                    blk[0..2].copy_from_slice(&f32_to_f16_simple(0.25).to_le_bytes());
                    blk[2..4].copy_from_slice(&f32_to_f16_simple(-0.5).to_le_bytes());
                }
                for byte in &mut blk[4..Q5_1_BLOCK_BYTES] {
                    *byte = if b == nb_32 - 1 { 0xFF } else { (rng() & 0xFF) as u8 };
                }
            }
            let mut out = vec![0.0f32; xs_q8.len()];
            dot_q5_1_q8_0_multi(&row_q5_1, &q8_refs, &mut out);
            for (k, &got) in out.iter().enumerate() {
                let sc = dot_q5_1_q8_0_scalar(&row_q5_1, &xs_q8[k]);
                let s1 = dot_q5_1_q8_0(&row_q5_1, &xs_q8[k]);
                assert!(got.is_finite() && sc.is_finite());
                let tol = 1e-4f32.max(sc.abs() * 1e-5);
                assert!((got - sc).abs() <= tol, "Q5_1 fuzz nb={nb_32} k={k}: multi={got} scalar={sc}");
                assert!((s1 - sc).abs() <= tol, "Q5_1 fuzz nb={nb_32} k={k}: single={s1} scalar={sc}");
            }

            // Q8_0 (including -128 i8 weights stressing w ^ 0x80 + bsum correction!)
            let mut row_q8_0 = vec![0u8; nb_32 * 34];
            for b in 0..nb_32 {
                let blk = &mut row_q8_0[b * 34..(b + 1) * 34];
                if b == 0 {
                    blk[0..2].copy_from_slice(&[0, 0]);
                } else {
                    blk[0..2].copy_from_slice(&f32_to_f16_simple(0.125).to_le_bytes());
                }
                for byte in &mut blk[2..34] {
                    *byte = if b == nb_32 - 1 {
                        0x80 // i8::MIN = -128
                    } else if b == 1 {
                        0x7F // i8::MAX = +127
                    } else {
                        (rng() & 0xFF) as u8
                    };
                }
            }
            dot_q8_0_q8_0_multi(&row_q8_0, &q8_refs, &mut out);
            for (k, &got) in out.iter().enumerate() {
                let sc = dot_q8_0_q8_0_scalar(&row_q8_0, &xs_q8[k]);
                let s1 = dot_q8_0_q8_0(&row_q8_0, &xs_q8[k]);
                assert!(got.is_finite() && sc.is_finite());
                let tol = 1e-4f32.max(sc.abs() * 1e-5);
                assert!((got - sc).abs() <= tol, "Q8_0 fuzz nb={nb_32} k={k}: multi={got} scalar={sc}");
                assert!((s1 - sc).abs() <= tol, "Q8_0 fuzz nb={nb_32} k={k}: single={s1} scalar={sc}");
            }
        }
    }

    #[test]
    fn repacked_panel16_vnni_matches_unpacked_all_four_formats_and_adversarial_edges() {
        if !has_avx512_vnni() {
            return;
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rng = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        // Test arbitrary row counts (m = 1, 7, 15, 16, 17, 64 -> tail fallback + multi-panel)
        // and token batch counts (NR = 1, 4, 8, 16) across Q4_K, Q5_K, Q6_K, Q8_0!
        let n_cols = 512usize; // 2 QK_K super-blocks, 16 Q8_0 blocks
        let nb_k = n_cols / QK_K;
        let nb_32 = n_cols / 32;

        // 16 adversarial activation vectors covering 0, +1e4, -1e4, alternating, spikes, random
        let mut xs_f32: Vec<Vec<f32>> = vec![
            vec![0.0; n_cols],
            vec![1e4; n_cols],
            vec![-1e4; n_cols],
            (0..n_cols).map(|i| if i % 2 == 0 { 1e3 } else { -1e3 }).collect(),
            (0..n_cols).map(|i| if i == 19 { 8000.0 } else { -1e-3 }).collect(),
            (0..n_cols).map(|i| if i % 16 == 0 { -500.0 } else { ((i % 9) as f32 - 4.0) * 0.2 }).collect(),
        ];
        while xs_f32.len() < 16 {
            xs_f32.push(
                (0..n_cols)
                    .map(|_| ((rng() >> 16) as i32 % 4001 - 2000) as f32 * 0.05)
                    .collect(),
            );
        }
        let xs_q8k: Vec<Vec<BlockQ8K>> = xs_f32
            .iter()
            .map(|x| {
                let mut q = vec![BlockQ8K::default(); nb_k];
                quantize_row_q8_k(x, &mut q);
                q
            })
            .collect();
        let xs_q8_0: Vec<Vec<BlockQ8_0>> = xs_f32
            .iter()
            .map(|x| {
                let mut q = vec![BlockQ8_0::default(); nb_32];
                quantize_row_q8_0(x, &mut q);
                q
            })
            .collect();

        for &n_rows in &[1usize, 7, 15, 16, 17, 64] {
            for &ty in &[GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
                let row_bytes = row_byte_stride(ty, n_cols).unwrap();
                let mut raw = vec![0u8; n_rows * row_bytes];
                for r in 0..n_rows {
                    let row = &mut raw[r * row_bytes..(r + 1) * row_bytes];
                    match ty {
                        GgmlType::Q4K => {
                            for b in 0..nb_k {
                                let blk = &mut row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
                                if r == 0 && b == 0 {
                                    blk[0..4].fill(0);
                                } else {
                                    let sc = if r == 1 { 4.0 } else { 0.25 };
                                    blk[0..2].copy_from_slice(&f32_to_f16_simple(sc).to_le_bytes());
                                    blk[2..4].copy_from_slice(&f32_to_f16_simple(sc * 0.5).to_le_bytes());
                                }
                                for byte in &mut blk[4..Q4_K_BLOCK_BYTES] {
                                    *byte = if r == 2 { 0xFF } else if r == 3 { 0x00 } else { (rng() & 0xFF) as u8 };
                                }
                            }
                        }
                        GgmlType::Q5K => {
                            for b in 0..nb_k {
                                let blk = &mut row[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
                                if r == 0 && b == 0 {
                                    blk[0..4].fill(0);
                                } else {
                                    let sc = if r == 1 { 4.0 } else { 0.25 };
                                    blk[0..2].copy_from_slice(&f32_to_f16_simple(sc).to_le_bytes());
                                    blk[2..4].copy_from_slice(&f32_to_f16_simple(sc * 0.5).to_le_bytes());
                                }
                                for byte in &mut blk[4..Q5_K_BLOCK_BYTES] {
                                    *byte = if r == 2 { 0xFF } else if r == 3 { 0x00 } else { (rng() & 0xFF) as u8 };
                                }
                            }
                        }
                        GgmlType::Q6K => {
                            for b in 0..nb_k {
                                let blk = &mut row[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
                                for byte in &mut blk[0..192] {
                                    *byte = if r == 2 { 0xFF } else if r == 3 { 0x00 } else { (rng() & 0xFF) as u8 };
                                }
                                for (si, byte) in blk[192..208].iter_mut().enumerate() {
                                    *byte = if r == 1 {
                                        if si % 2 == 0 { 0x80 } else { 0x7F }
                                    } else {
                                        (rng() & 0xFF) as u8
                                    };
                                }
                                if r == 0 && b == 0 {
                                    blk[208..210].fill(0);
                                } else {
                                    blk[208..210].copy_from_slice(&f32_to_f16_simple(0.25).to_le_bytes());
                                }
                            }
                        }
                        GgmlType::Q8_0 => {
                            for b in 0..nb_32 {
                                let blk = &mut row[b * 34..(b + 1) * 34];
                                if r == 0 && b == 0 {
                                    blk[0..2].fill(0);
                                } else {
                                    blk[0..2].copy_from_slice(&f32_to_f16_simple(0.25).to_le_bytes());
                                }
                                for byte in &mut blk[2..34] {
                                    *byte = if r == 1 {
                                        0x80 // i8::MIN (-128)
                                    } else if r == 2 {
                                        0x7F // i8::MAX (+127)
                                    } else if r == 3 {
                                        0x00
                                    } else if r == 4 {
                                        0xFF // -1
                                    } else {
                                        (rng() & 0xFF) as u8
                                    };
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                }

                let rep = RepackedMatrix::from_raw(ty, &raw, n_rows, n_cols);
                if n_rows < 16 {
                    assert!(rep.is_none(), "expected None for n_rows={n_rows} < 16");
                    continue;
                }
                let rep = rep.unwrap();
                assert_eq!(rep.n_panels(), n_rows / 16);

                for &nr in &[1usize, 4, 8, 16] {
                    let q8k_refs: Vec<&[BlockQ8K]> = xs_q8k[..nr].iter().map(|v| v.as_slice()).collect();
                    let q8_0_refs: Vec<&[BlockQ8_0]> = xs_q8_0[..nr].iter().map(|v| v.as_slice()).collect();
                    let mut panel_out = vec![[0.0f32; 16]; nr];

                    for p in 0..rep.n_panels() {
                        rep.dot_panel16_multi(p, &q8k_refs, &q8_0_refs, &mut panel_out);
                        if nr == 1 {
                            let mut s1 = [0.0f32; 16];
                            rep.dot_panel16_single(p, &xs_q8k[0], &xs_q8_0[0], &mut s1);
                            assert_eq!(s1, panel_out[0], "single vs multi mismatch {ty:?} p={p}");
                        }
                        for t in 0..nr {
                            for lane in 0..16 {
                                let r = p * 16 + lane;
                                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                                let ref_v = match ty {
                                    GgmlType::Q4K => dot_q4_k_q8_k_scalar(row, &xs_q8k[t]),
                                    GgmlType::Q5K => dot_q5_k_q8_k_scalar(row, &xs_q8k[t]),
                                    GgmlType::Q6K => dot_q6_k_q8_k_scalar(row, &xs_q8k[t]),
                                    GgmlType::Q8_0 => dot_q8_0_q8_0_scalar(row, &xs_q8_0[t]),
                                    _ => unreachable!(),
                                };
                                let got = panel_out[t][lane];
                                assert!(got.is_finite() && ref_v.is_finite());
                                let tol = 5e-3f32.max(ref_v.abs() * 2e-5);
                                assert!(
                                    (got - ref_v).abs() <= tol,
                                    "repacked {ty:?} n_rows={n_rows} nr={nr} p={p} t={t} lane={lane}: got={got} ref={ref_v} diff={}",
                                    (got - ref_v).abs()
                                );
                            }
                        }
                    }
                }
            }
        }

        // Exact integer identity check on single-block Q8_0 (0.000e0 diff including i8::MIN = -128!)
        let mut raw_1blk = vec![0u8; 16 * 34];
        for lane in 0..16 {
            let blk = &mut raw_1blk[lane * 34..(lane + 1) * 34];
            blk[0..2].copy_from_slice(&f32_to_f16_simple(1.0).to_le_bytes());
            for j in 0..32 {
                blk[2 + j] = match lane {
                    0 => 0x80, // -128
                    1 => 0x7F, // +127
                    2 => 0xFF, // -1
                    3 => 0x00, // 0
                    _ => ((lane * 17 + j * 13) & 0xFF) as u8,
                };
            }
        }
        let rep1 = RepackedMatrix::from_raw(GgmlType::Q8_0, &raw_1blk, 16, 32).unwrap();
        let mut x1 = BlockQ8_0 { d: 1.0, ..BlockQ8_0::default() };
        for j in 0..32 {
            let q = if j % 2 == 0 { 127i8 } else { -127i8 };
            x1.qs[j] = q;
            x1.bsum += q as i32;
        }
        let mut out1 = [0.0f32; 16];
        rep1.dot_panel16_single(0, &[], &[x1], &mut out1);
        for lane in 0..16 {
            let sc = dot_q8_0_q8_0_scalar(&raw_1blk[lane * 34..(lane + 1) * 34], &[x1]);
            assert_eq!(out1[lane], sc, "Q8_0 single-block integer identity mismatch at lane={lane}");
        }
    }
}
