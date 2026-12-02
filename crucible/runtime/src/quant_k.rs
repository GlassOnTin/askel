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

#[inline]
pub fn dot_q4_k_f32(row_q4k: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_q4_k_f32_avx512(row_q4k, x) };
        }
    }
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
    let chunks = n / 16;
    let w_ptr = row_f32.as_ptr() as *const f32;
    let x_ptr = x.as_ptr();
    let mut vacc = _mm512_setzero_ps();
    for c in 0..chunks {
        let wv = unsafe { _mm512_loadu_ps(w_ptr.add(c * 16)) };
        let xv = unsafe { _mm512_loadu_ps(x_ptr.add(c * 16)) };
        vacc = _mm512_fmadd_ps(wv, xv, vacc);
    }
    let mut total = unsafe { hsum_m512(vacc) };
    for i in (chunks * 16)..n {
        let off = i * 4;
        let w = f32::from_le_bytes([
            row_f32[off],
            row_f32[off + 1],
            row_f32[off + 2],
            row_f32[off + 3],
        ]);
        total += w * x[i];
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
pub fn dot_ggml_row(ggml_type: GgmlType, row: &[u8], x: &[f32]) -> Result<f32, String> {
    match ggml_type {
        GgmlType::Q4K => Ok(dot_q4_k_f32(row, x)),
        GgmlType::Q5K => Ok(dot_q5_k_f32(row, x)),
        GgmlType::Q5_0 => Ok(dot_q5_0_f32_scalar(row, x)),
        GgmlType::Q5_1 => Ok(dot_q5_1_f32(row, x)),
        GgmlType::Q6K => Ok(dot_q6_k_f32(row, x)),
        GgmlType::Q8_0 => Ok(dot_q8_0_f32(row, x)),
        GgmlType::Bf16 => Ok(dot_bf16_f32(row, x)),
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

/// Fast AVX-512 FMA f32·f32 dot product over two L1-hot slices of equal length.
#[inline]
pub fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            return unsafe { dot_f32_slice_avx512(a, b) };
        }
    }
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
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
        GgmlType::Bf16 => {
            for i in 0..n {
                out[i] = bf16_to_f32(u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]));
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
}
