#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
//! Real pure-Rust + targeted `AVX-512 VNNI` multi-quant (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q5_1`,
//! `BF16`, `F16`, `F32`) neural forward pass for `Qwen2.5` and `Qwen3` (`qwen2` / `qwen3`),
//! writing real `K`/`V` attention tensors directly into content-addressed CoW slabs
//! (`DDR5 mmap(MADV_HUGEPAGE)` + raw Linux `io_uring` NVMe) with cold-process restart wake
//! and automatic checkpoint-swap rebuild.

use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use askel_trajectories::json::{parse_json, Json};

use crate::gguf::{GgmlType, GgufFile, GgufValue, QwenBpeTokenizer};
use crate::quant_k::{
    dequant_row_ggml, dot_2rows_q4_k_q8_k, dot_4rows_q4_k_q8_k, dot_bf16_f32, dot_f16_f32_scalar,
    dot_f32_bytes, dot_f32_slice, dot_ggml_row_multi, dot_q4_k_q8_k, dot_q4_k_q8_k_multi,
    dot_q5_0_f32_scalar, dot_q5_1_q8_0, dot_q5_1_q8_0_multi, dot_q5_k_q8_k, dot_q5_k_q8_k_multi,
    dot_q6_k_q8_k, dot_q6_k_q8_k_multi, dot_q8_0_q8_0, dot_q8_0_q8_0_multi, gemv_ggml,
    gemv_ggml_scalar, has_avx512_vnni, quantize_row_q8_0, quantize_row_q8_k,
    repack_panel16_q4_k, repack_panel16_q5_k, repack_panel16_q6_k, repack_panel16_q8_0,
    row_byte_stride, BlockQ8K, BlockQ8_0, RepackedMatrix, QK_K,
};
#[cfg(target_arch = "x86_64")]
use crate::quant_k::has_avx512_quant;
use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::slab::{SlabId, SlabKind, SlabStore};

pub const KV_PAGE_TOKENS: usize = 16;
pub const PREFILL_BATCH_SIZE: usize = 128;
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

/// Inline `< 1.5`-ULP IEEE-754 `expf` (Cody-Waite range reduction + degree-6 minimax polynomial).
/// Eliminates ~950K `CALL expf@PLT` SysV caller-saved `ZMM0..ZMM31` clobbers per decoded token.
#[inline(always)]
fn expf_inline_ulp1(x: f32) -> f32 {
    if x <= -87.336_54 {
        return 0.0;
    }
    if x >= 88.722_84 {
        return f32::INFINITY;
    }
    const INV_LN2: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let kf = (x * INV_LN2).round_ties_even();
    let r = (kf * (-LN2_HI) + x) + kf * (-LN2_LO);
    let k = kf as i32;
    let p = 1.987_569_1e-4f32
        .mul_add(r, 1.398_199_95e-3)
        .mul_add(r, 8.333_452e-3)
        .mul_add(r, 4.166_579_6e-2)
        .mul_add(r, 1.666_666_6e-1)
        .mul_add(r, 0.5)
        .mul_add(r * r, r + 1.0);
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    p * scale
}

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

/// Baseline ARMv8-A `NEON` `Q8_0` dot product (`vfmaq_f32` + `vaddvq_f32`, zero runtime gating needed).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn dot_q8_0_f32_neon(row_q8: &[u8], x: &[f32]) -> f32 {
    use core::arch::aarch64::*;
    let n_blocks = x.len() / Q8_0_BLOCK_ELEMS;
    let base_q = row_q8.as_ptr();
    let base_x = x.as_ptr();
    let mut vacc0 = vdupq_n_f32(0.0);
    let mut vacc1 = vdupq_n_f32(0.0);

    for b in 0..n_blocks {
        let off = b * Q8_0_BLOCK_BYTES;
        let d = f16_to_f32(unsafe { (base_q.add(off) as *const u16).read_unaligned() });
        let vd = vdupq_n_f32(d);
        let q_ptr = unsafe { base_q.add(off + 2) as *const i8 };
        let x_ptr = unsafe { base_x.add(b * 32) };

        for half in 0..2usize {
            let q16 = unsafe { vld1q_s8(q_ptr.add(half * 16)) };
            let q_lo_16 = vmovl_s8(vget_low_s8(q16));
            let q_hi_16 = vmovl_high_s8(q16);
            let q0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_lo_16)));
            let q1 = vcvtq_f32_s32(vmovl_high_s16(q_lo_16));
            let q2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q_hi_16)));
            let q3 = vcvtq_f32_s32(vmovl_high_s16(q_hi_16));

            let xb = unsafe { x_ptr.add(half * 16) };
            let s0 = vfmaq_f32(
                vmulq_f32(q0, unsafe { vld1q_f32(xb) }),
                q1,
                unsafe { vld1q_f32(xb.add(4)) },
            );
            let s1 = vfmaq_f32(
                vmulq_f32(q2, unsafe { vld1q_f32(xb.add(8)) }),
                q3,
                unsafe { vld1q_f32(xb.add(12)) },
            );
            vacc0 = vfmaq_f32(vacc0, s0, vd);
            vacc1 = vfmaq_f32(vacc1, s1, vd);
        }
    }
    vaddvq_f32(vaddq_f32(vacc0, vacc1))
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
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_q8_0_f32_neon(row_q8, x) };
    }
    #[allow(unreachable_code)]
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

fn read_tensor_f32(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let (info, bytes) = gguf.tensor_bytes(name)?;
    let n: usize = info.dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0.0f32; n];
    match info.ggml_type {
        GgmlType::F32 => {
            for i in 0..n {
                out[i] = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            }
            Ok(out)
        }
        GgmlType::F16 => {
            for i in 0..n {
                out[i] = f16_to_f32(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]));
            }
            Ok(out)
        }
        GgmlType::Bf16 => {
            for i in 0..n {
                let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                out[i] = f32::from_bits((bits as u32) << 16);
            }
            Ok(out)
        }
        other => Err(format!("tensor '{name}' unsupported 1D type {other:?}")),
    }
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() && x.len() >= 16 {
            unsafe { rms_norm_avx512(x, weight, eps, out) };
            return;
        }
    }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "fma")]
unsafe fn rms_norm_avx512(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();
    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        let v0 = _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(xp.add(i)) });
        let v1 = _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(xp.add(i + 8)) });
        acc0 = _mm512_fmadd_pd(v0, v0, acc0);
        acc1 = _mm512_fmadd_pd(v1, v1, acc1);
        i += 16;
    }
    let mut sum_sq = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
    while i < n {
        let vf = x[i] as f64;
        sum_sq += vf * vf;
        i += 1;
    }
    let inv_rms = (1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt()) as f32;
    let vinv = _mm512_set1_ps(inv_rms);
    let mut j = 0usize;
    while j + 16 <= n {
        let xv = unsafe { _mm512_loadu_ps(xp.add(j)) };
        let wv = unsafe { _mm512_loadu_ps(wp.add(j)) };
        unsafe { _mm512_storeu_ps(op.add(j), _mm512_mul_ps(_mm512_mul_ps(xv, vinv), wv)) };
        j += 16;
    }
    while j < n {
        out[j] = x[j] * inv_rms * weight[j];
        j += 1;
    }
}

/// In-place per-head RMSNorm (used by `Qwen3` `attn_q_norm` and `attn_k_norm`).
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let mut sum_sq = 0.0f64;
    for &v in x.iter() {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (1.0f64 / ((sum_sq / (x.len() as f64)) + (eps as f64)).sqrt()) as f32;
    for i in 0..x.len() {
        x[i] = x[i] * inv_rms * weight[i];
    }
}

/// Apply per-head RMSNorm across `n_heads` contiguous `head_dim`-wide heads.
pub fn apply_per_head_rms_norm(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) {
    for h in 0..n_heads {
        rms_norm_inplace(&mut vec[h * head_dim..(h + 1) * head_dim], weight, eps);
    }
}

/// NeoX split-half RoPE matching `llama.cpp` `qwen2` / `qwen3`.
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

#[inline]
fn axpy_f32_slice(w: f32, v: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            unsafe { axpy_f32_slice_avx512(w, v, out) };
            return;
        }
    }
    for (o, &vv) in out.iter_mut().zip(v.iter()) {
        *o += w * vv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "fma")]
unsafe fn axpy_f32_slice_avx512(w: f32, v: &[f32], out: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = v.len().min(out.len());
    let vw = _mm512_set1_ps(w);
    let vp = v.as_ptr();
    let op = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let ov = unsafe { _mm512_loadu_ps(op.add(i)) };
        let vv = unsafe { _mm512_loadu_ps(vp.add(i)) };
        unsafe { _mm512_storeu_ps(op.add(i), _mm512_fmadd_ps(vw, vv, ov)) };
        i += 16;
    }
    while i < n {
        out[i] += w * v[i];
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Lightweight Persistent Spin-Then-Park Thread Pool (std::thread + atomics)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}
impl<T> SendMutPtr<T> {
    #[inline]
    fn ptr(self) -> *mut T {
        self.0
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

const JOB_RING_SIZE: usize = 64;

#[repr(align(64))]
struct DynamicJobSlot {
    job_epoch: AtomicU64,
    cursor: AtomicUsize,
    total_rows: AtomicUsize,
    step: AtomicUsize,
    tiles_total: AtomicUsize,
    tiles_done: AtomicUsize,
    active_workers: AtomicUsize,
    tile_fn: UnsafeCell<Option<fn(usize, usize, *const ())>>,
    tile_ctx: UnsafeCell<*const ()>,
}

impl DynamicJobSlot {
    fn new() -> Self {
        Self {
            job_epoch: AtomicU64::new(0),
            cursor: AtomicUsize::new(0),
            total_rows: AtomicUsize::new(0),
            step: AtomicUsize::new(1),
            tiles_total: AtomicUsize::new(0),
            tiles_done: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            tile_fn: UnsafeCell::new(None),
            tile_ctx: UnsafeCell::new(std::ptr::null()),
        }
    }
}

struct PoolInner {
    n_threads: usize,
    epoch: CachePadded<AtomicU64>,
    completed_epoch: CachePadded<AtomicU64>,
    parked: CachePadded<AtomicUsize>,
    shutdown: AtomicBool,
    slots: [DynamicJobSlot; JOB_RING_SIZE],
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

unsafe impl Send for PoolInner {}
unsafe impl Sync for PoolInner {}

/// Persistent spin-then-park thread pool with a wait-free straggler-skipping `DynamicJobSlot` ring.
/// Unpreempted threads steal all remaining tiles and advance immediately once `tiles_done == tiles_total`,
/// never stalling on an OS-preempted worker thread while guaranteeing stack-closure lifetime safety.
pub struct CpuMatmulPool {
    inner: Arc<PoolInner>,
    dispatch_mu: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

impl CpuMatmulPool {
    pub fn new(threads: usize) -> Self {
        let n_threads = threads.max(1);
        let inner = Arc::new(PoolInner {
            n_threads,
            epoch: CachePadded(AtomicU64::new(0)),
            completed_epoch: CachePadded(AtomicU64::new(0)),
            parked: CachePadded(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            slots: core::array::from_fn(|_| DynamicJobSlot::new()),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));
        for _tid in 1..n_threads {
            let shared = Arc::clone(&inner);
            workers.push(thread::spawn(move || {
                let mut seen_epoch = 0u64;
                loop {
                    let mut cur_epoch = shared.epoch.0.load(Ordering::Acquire);
                    if cur_epoch == seen_epoch {
                        for spin in 0..65_536u32 {
                            std::hint::spin_loop();
                            cur_epoch = shared.epoch.0.load(Ordering::Acquire);
                            if cur_epoch != seen_epoch || shared.shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            if (spin & 0x3FFF) == 0x3FFF {
                                thread::yield_now();
                            }
                        }
                    }
                    if shared.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    if cur_epoch == seen_epoch {
                        shared.parked.0.fetch_add(1, Ordering::SeqCst);
                        let mut guard = shared.park_mu.lock().unwrap();
                        loop {
                            cur_epoch = shared.epoch.0.load(Ordering::SeqCst);
                            if cur_epoch != seen_epoch || shared.shutdown.load(Ordering::SeqCst) {
                                break;
                            }
                            guard = shared.park_cv.wait(guard).unwrap();
                        }
                        drop(guard);
                        shared.parked.0.fetch_sub(1, Ordering::SeqCst);
                        if shared.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                    }
                    seen_epoch = cur_epoch;
                    if shared.completed_epoch.0.load(Ordering::Acquire) >= cur_epoch {
                        continue;
                    }
                    let slot = &shared.slots[(cur_epoch as usize) % JOB_RING_SIZE];
                    slot.active_workers.fetch_add(1, Ordering::AcqRel);
                    if shared.completed_epoch.0.load(Ordering::Acquire) < cur_epoch
                        && slot.job_epoch.load(Ordering::Acquire) == cur_epoch
                    {
                        let f = unsafe { (*slot.tile_fn.get()).unwrap() };
                        let ctx = unsafe { *slot.tile_ctx.get() };
                        let total = slot.total_rows.load(Ordering::Relaxed);
                        let step = slot.step.load(Ordering::Relaxed);
                        let n_tiles = slot.tiles_total.load(Ordering::Relaxed);
                        loop {
                            let t_idx = slot.cursor.fetch_add(1, Ordering::Relaxed);
                            if t_idx >= n_tiles {
                                break;
                            }
                            let r0 = t_idx * step;
                            let r1 = (r0 + step).min(total);
                            f(r0, r1, ctx);
                            slot.tiles_done.fetch_add(1, Ordering::Release);
                        }
                    }
                    slot.active_workers.fetch_sub(1, Ordering::Release);
                }
            }));
        }
        Self {
            inner,
            dispatch_mu: Mutex::new(()),
            workers,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.inner.n_threads
    }

    /// Execute `f(slice_id, n_threads)` across `0..n_threads` partitions using dynamic work-stealing.
    #[inline]
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        let nt = self.inner.n_threads;
        if nt <= 1 {
            f(0, 1);
            return;
        }
        self.run_dynamic_rows(nt, 1, |s0, _| f(s0, nt));
    }

    /// Dynamic atomic work-stealing over `[0, total_rows)` in `tile_rows` increments.
    /// Advances the instant `tiles_done == tiles_total` without waiting on OS-preempted threads.
    #[inline]
    pub fn run_dynamic_rows<F: Fn(usize, usize) + Sync>(
        &self,
        total_rows: usize,
        tile_rows: usize,
        body: F,
    ) {
        if total_rows == 0 {
            return;
        }
        let step = tile_rows.max(1);
        if self.inner.n_threads <= 1 || total_rows <= step {
            body(0, total_rows);
            return;
        }
        fn trampoline<F: Fn(usize, usize) + Sync>(r0: usize, r1: usize, ctx: *const ()) {
            let func = unsafe { &*(ctx as *const F) };
            func(r0, r1);
        }
        let _guard = self.dispatch_mu.lock().unwrap();
        let next_ep = self.inner.epoch.0.load(Ordering::Relaxed) + 1;
        let slot = &self.inner.slots[(next_ep as usize) % JOB_RING_SIZE];
        while slot.active_workers.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        let n_tiles = total_rows.div_ceil(step);
        unsafe {
            *slot.tile_fn.get() = Some(trampoline::<F>);
            *slot.tile_ctx.get() = (&body as *const F) as *const ();
        }
        slot.total_rows.store(total_rows, Ordering::Relaxed);
        slot.step.store(step, Ordering::Relaxed);
        slot.tiles_total.store(n_tiles, Ordering::Relaxed);
        slot.cursor.store(0, Ordering::Relaxed);
        slot.tiles_done.store(0, Ordering::Relaxed);
        slot.job_epoch.store(next_ep, Ordering::Release);
        self.inner.epoch.0.store(next_ep, Ordering::Release);
        if self.inner.parked.0.load(Ordering::Acquire) > 0 {
            let _p = self.inner.park_mu.lock().unwrap();
            self.inner.park_cv.notify_all();
        }
        loop {
            let t_idx = slot.cursor.fetch_add(1, Ordering::Relaxed);
            if t_idx >= n_tiles {
                break;
            }
            let r0 = t_idx * step;
            let r1 = (r0 + step).min(total_rows);
            body(r0, r1);
            slot.tiles_done.fetch_add(1, Ordering::Release);
        }
        let mut wait_spins = 0u32;
        while slot.tiles_done.load(Ordering::Acquire) < n_tiles {
            std::hint::spin_loop();
            wait_spins += 1;
            if (wait_spins & 0x3FFF) == 0 {
                thread::yield_now();
            }
        }
        self.inner
            .completed_epoch
            .0
            .store(next_ep, Ordering::Release);
        while slot.active_workers.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for CpuMatmulPool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        let _guard = self.dispatch_mu.lock().unwrap();
        self.inner.shutdown.store(true, Ordering::SeqCst);
        {
            let _p = self.inner.park_mu.lock().unwrap();
            self.inner.park_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Typed Multi-Quant Matrix View (Q4_K / Q5_K / Q6_K / Q8_0 / Q5_1 / BF16 / F16 / F32)
// ---------------------------------------------------------------------------

/// Returns `true` when load-time 16-row AVX-512 VNNI tile repacking is enabled.
/// Automatically disabled on non-AVX-512-VNNI CPUs or when `CRUCIBLE_CPU_REPACK=0`.
#[inline]
pub fn cpu_repack_enabled() -> bool {
    if !has_avx512_vnni() {
        return false;
    }
    crate::askel_env("CPU_REPACK")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// Zero-copy view of a 2D weight matrix `[n_rows, n_cols]` inside an `mmap`-backed GGUF file,
/// with optional load-time 16-row interleaved AVX-512 VNNI panel repacking.
#[derive(Clone)]
pub struct QuantMatrix {
    pub ggml_type: GgmlType,
    pub off: usize,
    pub len: usize,
    pub n_rows: usize,
    pub n_cols: usize,
    pub row_bytes: usize,
    pub repacked: Option<Arc<RepackedMatrix>>,
}

impl QuantMatrix {
    pub fn from_gguf(
        gguf: &GgufFile,
        tname: &str,
        expect_rows: usize,
        expect_cols: usize,
    ) -> Result<Self, String> {
        let (info, slice) = gguf.tensor_bytes(tname)?;
        match info.ggml_type {
            GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q8_0
            | GgmlType::Q5_1
            | GgmlType::Q5_0
            | GgmlType::Bf16
            | GgmlType::F16
            | GgmlType::F32 => {}
            other => {
                return Err(format!(
                    "tensor '{tname}' has unsupported quant type {other:?}"
                ));
            }
        }
        let row_bytes = row_byte_stride(info.ggml_type, expect_cols)?;
        let need = expect_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("tensor '{tname}' size overflow"))?;
        if slice.len() < need {
            return Err(format!(
                "tensor '{tname}' ({:?}) byte len {} < expected {} ({expect_rows}x{expect_cols})",
                info.ggml_type,
                slice.len(),
                need
            ));
        }
        let base_ptr = gguf.raw_bytes().as_ptr() as usize;
        let off = (slice.as_ptr() as usize) - base_ptr;
        Ok(Self {
            ggml_type: info.ggml_type,
            off,
            len: need,
            n_rows: expect_rows,
            n_cols: expect_cols,
            row_bytes,
            repacked: None,
        })
    }

    /// Parallel load-time repacking of all complete 16-row panels via `pool`.
    /// Returns extra bytes allocated (`0` if unsupported or `< 16` rows).
    pub fn repack_parallel(&mut self, raw: &[u8], pool: &CpuMatmulPool) -> usize {
        let Some(mut rep) = RepackedMatrix::alloc_for(self.ggml_type, self.n_rows, self.n_cols)
        else {
            return 0;
        };
        let raw_mat = &raw[self.off..self.off + self.len];
        let row_bytes = self.row_bytes;
        let n_panels = rep.n_panels();
        match &mut rep {
            RepackedMatrix::Q4K { panels, nb, .. } => {
                let nb_v = *nb;
                let ptr = SendMutPtr(panels.as_mut_ptr());
                pool.run(|tid, nt| {
                    let chunk = n_panels.div_ceil(nt);
                    let p0 = (tid * chunk).min(n_panels);
                    let p1 = (p0 + chunk).min(n_panels);
                    for p in p0..p1 {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(ptr.ptr().add(p * nb_v), nb_v)
                        };
                        repack_panel16_q4_k(raw_mat, p * 16, row_bytes, nb_v, dst);
                    }
                });
            }
            RepackedMatrix::Q5K { panels, nb, .. } => {
                let nb_v = *nb;
                let ptr = SendMutPtr(panels.as_mut_ptr());
                pool.run(|tid, nt| {
                    let chunk = n_panels.div_ceil(nt);
                    let p0 = (tid * chunk).min(n_panels);
                    let p1 = (p0 + chunk).min(n_panels);
                    for p in p0..p1 {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(ptr.ptr().add(p * nb_v), nb_v)
                        };
                        repack_panel16_q5_k(raw_mat, p * 16, row_bytes, nb_v, dst);
                    }
                });
            }
            RepackedMatrix::Q6K { panels, nb, .. } => {
                let nb_v = *nb;
                let ptr = SendMutPtr(panels.as_mut_ptr());
                pool.run(|tid, nt| {
                    let chunk = n_panels.div_ceil(nt);
                    let p0 = (tid * chunk).min(n_panels);
                    let p1 = (p0 + chunk).min(n_panels);
                    for p in p0..p1 {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(ptr.ptr().add(p * nb_v), nb_v)
                        };
                        repack_panel16_q6_k(raw_mat, p * 16, row_bytes, nb_v, dst);
                    }
                });
            }
            RepackedMatrix::Q8_0 { panels, nb, .. } => {
                let nb_v = *nb;
                let ptr = SendMutPtr(panels.as_mut_ptr());
                pool.run(|tid, nt| {
                    let chunk = n_panels.div_ceil(nt);
                    let p0 = (tid * chunk).min(n_panels);
                    let p1 = (p0 + chunk).min(n_panels);
                    for p in p0..p1 {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(ptr.ptr().add(p * nb_v), nb_v)
                        };
                        repack_panel16_q8_0(raw_mat, p * 16, row_bytes, nb_v, dst);
                    }
                });
            }
        }
        let bytes = rep.byte_len();
        self.repacked = Some(Arc::new(rep));
        bytes
    }

    #[inline]
    pub fn needs_q8k(&self) -> bool {
        matches!(self.ggml_type, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
    }

    #[inline]
    pub fn needs_q8_0(&self) -> bool {
        matches!(self.ggml_type, GgmlType::Q8_0 | GgmlType::Q5_1)
    }

    #[inline]
    pub fn row_slice<'a>(&self, raw: &'a [u8], r: usize) -> &'a [u8] {
        let start = self.off + r * self.row_bytes;
        &raw[start..start + self.row_bytes]
    }

    #[inline]
    pub fn dequant_row(&self, raw: &[u8], r: usize, out: &mut [f32]) -> Result<(), String> {
        dequant_row_ggml(self.ggml_type, self.row_slice(raw, r), out)
    }

    #[inline]
    pub fn dot_row_vnni(
        &self,
        raw: &[u8],
        r: usize,
        x_f32: &[f32],
        x_q8k: &[BlockQ8K],
        x_q8_0: &[BlockQ8_0],
    ) -> f32 {
        let row = self.row_slice(raw, r);
        match self.ggml_type {
            GgmlType::Q4K => dot_q4_k_q8_k(row, x_q8k),
            GgmlType::Q5K => dot_q5_k_q8_k(row, x_q8k),
            GgmlType::Q6K => dot_q6_k_q8_k(row, x_q8k),
            GgmlType::Q8_0 => dot_q8_0_q8_0(row, x_q8_0),
            GgmlType::Q5_1 => dot_q5_1_q8_0(row, x_q8_0),
            GgmlType::Q5_0 => dot_q5_0_f32_scalar(row, x_f32),
            GgmlType::Bf16 => dot_bf16_f32(row, x_f32),
            GgmlType::F16 => dot_f16_f32_scalar(row, x_f32),
            GgmlType::F32 => dot_f32_bytes(row, x_f32),
            _ => 0.0,
        }
    }

    #[inline]
    pub fn dot_row_multi_vnni(
        &self,
        raw: &[u8],
        r: usize,
        xs_f32: &[&[f32]],
        xs_q8k: &[&[BlockQ8K]],
        xs_q8_0: &[&[BlockQ8_0]],
        scratch_deq: &mut [f32],
        out: &mut [f32],
    ) {
        let row = self.row_slice(raw, r);
        match self.ggml_type {
            GgmlType::Q4K => dot_q4_k_q8_k_multi(row, xs_q8k, out),
            GgmlType::Q5K => dot_q5_k_q8_k_multi(row, xs_q8k, out),
            GgmlType::Q6K => dot_q6_k_q8_k_multi(row, xs_q8k, out),
            GgmlType::Q8_0 => dot_q8_0_q8_0_multi(row, xs_q8_0, out),
            GgmlType::Q5_1 => dot_q5_1_q8_0_multi(row, xs_q8_0, out),
            _ => {
                let _ = dot_ggml_row_multi(self.ggml_type, row, xs_f32, scratch_deq, out);
            }
        }
    }

    /// Evaluate output rows `r0..r1` for a single token (`NR = 1` decode), writing into `dst[r0..r1]`.
    /// Uses compact raw GGUF weight rows (minimal DDR5 footprint + 2-row shared `x_q8k` VNNI for `Q4_K`),
    /// reserving 16-row `RepackedMatrix` panels for compute-bound batched prefill (`B >= 2`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub unsafe fn eval_rows_single_vnni(
        &self,
        raw: &[u8],
        r0: usize,
        r1: usize,
        x_f32: &[f32],
        x_q8k: &[BlockQ8K],
        x_q8_0: &[BlockQ8_0],
        bias: Option<&[f32]>,
        dst: *mut f32,
    ) {
        let mut r = r0;
        if let Some(ref rep) = self.repacked {
            let max_aligned = (rep.n_panels() * 16).min(r1);
            if r % 16 == 0 {
                let mut out16 = [0.0f32; 16];
                while r + 16 <= max_aligned {
                    rep.dot_panel16_single(r / 16, x_q8k, x_q8_0, &mut out16);
                    if let Some(b) = bias {
                        for i in 0..16 {
                            out16[i] += b[r + i];
                        }
                    }
                    unsafe { std::ptr::copy_nonoverlapping(out16.as_ptr(), dst.add(r), 16) };
                    r += 16;
                }
            }
        } else if self.ggml_type == GgmlType::Q4K {
            while r + 4 <= r1 {
                let [mut v0, mut v1, mut v2, mut v3] = dot_4rows_q4_k_q8_k(
                    self.row_slice(raw, r),
                    self.row_slice(raw, r + 1),
                    self.row_slice(raw, r + 2),
                    self.row_slice(raw, r + 3),
                    x_q8k,
                );
                if let Some(b) = bias {
                    v0 += b[r];
                    v1 += b[r + 1];
                    v2 += b[r + 2];
                    v3 += b[r + 3];
                }
                unsafe {
                    *dst.add(r) = v0;
                    *dst.add(r + 1) = v1;
                    *dst.add(r + 2) = v2;
                    *dst.add(r + 3) = v3;
                }
                r += 4;
            }
            while r + 2 <= r1 {
                let (mut v0, mut v1) =
                    dot_2rows_q4_k_q8_k(self.row_slice(raw, r), self.row_slice(raw, r + 1), x_q8k);
                if let Some(b) = bias {
                    v0 += b[r];
                    v1 += b[r + 1];
                }
                unsafe {
                    *dst.add(r) = v0;
                    *dst.add(r + 1) = v1;
                }
                r += 2;
            }
        }
        while r < r1 {
            let mut val = self.dot_row_vnni(raw, r, x_f32, x_q8k, x_q8_0);
            if let Some(b) = bias {
                val += b[r];
            }
            unsafe { *dst.add(r) = val };
            r += 1;
        }
    }

    /// Evaluate output rows `r0..r1` for a single token (`NR = 1` decode), accumulating directly
    /// into `dst[r0..r1]` (`dst[r] += dot(W[r], x)`), fusing residual adds into `wo`/`wdown`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub unsafe fn eval_rows_single_vnni_add(
        &self,
        raw: &[u8],
        r0: usize,
        r1: usize,
        x_f32: &[f32],
        x_q8k: &[BlockQ8K],
        x_q8_0: &[BlockQ8_0],
        dst: *mut f32,
    ) {
        let mut r = r0;
        if let Some(ref rep) = self.repacked {
            let max_aligned = (rep.n_panels() * 16).min(r1);
            if r % 16 == 0 {
                let mut out16 = [0.0f32; 16];
                while r + 16 <= max_aligned {
                    rep.dot_panel16_single(r / 16, x_q8k, x_q8_0, &mut out16);
                    for i in 0..16 {
                        unsafe { *dst.add(r + i) += out16[i] };
                    }
                    r += 16;
                }
            }
        } else if self.ggml_type == GgmlType::Q4K {
            while r + 4 <= r1 {
                let [v0, v1, v2, v3] = dot_4rows_q4_k_q8_k(
                    self.row_slice(raw, r),
                    self.row_slice(raw, r + 1),
                    self.row_slice(raw, r + 2),
                    self.row_slice(raw, r + 3),
                    x_q8k,
                );
                unsafe {
                    *dst.add(r) += v0;
                    *dst.add(r + 1) += v1;
                    *dst.add(r + 2) += v2;
                    *dst.add(r + 3) += v3;
                }
                r += 4;
            }
            while r + 2 <= r1 {
                let (v0, v1) =
                    dot_2rows_q4_k_q8_k(self.row_slice(raw, r), self.row_slice(raw, r + 1), x_q8k);
                unsafe {
                    *dst.add(r) += v0;
                    *dst.add(r + 1) += v1;
                }
                r += 2;
            }
        }
        while r < r1 {
            let val = self.dot_row_vnni(raw, r, x_f32, x_q8k, x_q8_0);
            unsafe { *dst.add(r) += val };
            r += 1;
        }
    }

    /// Evaluate output rows `r0..r1` across `m` tokens (`dst[t * dst_stride + r]`), optionally
    /// adding bias or accumulating into existing `dst` (`add_to_dst = true` for residual projections).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub unsafe fn eval_rows_multi_vnni(
        &self,
        raw: &[u8],
        r0: usize,
        r1: usize,
        xs_f32: &[&[f32]],
        xs_q8k: &[&[BlockQ8K]],
        xs_q8_0: &[&[BlockQ8_0]],
        bias: Option<&[f32]>,
        add_to_dst: bool,
        dst: *mut f32,
        dst_stride: usize,
    ) {
        let m = xs_f32.len();
        let mut r = r0;
        if let Some(ref rep) = self.repacked {
            let max_aligned = (rep.n_panels() * 16).min(r1);
            if r % 16 == 0 && r + 16 <= max_aligned {
                let mut tmp16 = [[0.0f32; 16]; PREFILL_BATCH_SIZE];
                while r + 16 <= max_aligned {
                    rep.dot_panel16_multi(r / 16, xs_q8k, xs_q8_0, &mut tmp16[..m]);
                    if add_to_dst {
                        for t in 0..m {
                            let row_p = unsafe { dst.add(t * dst_stride + r) };
                            for i in 0..16 {
                                unsafe { *row_p.add(i) += tmp16[t][i] };
                            }
                        }
                    } else if let Some(b) = bias {
                        let b16 = &b[r..r + 16];
                        for t in 0..m {
                            let row_p = unsafe { dst.add(t * dst_stride + r) };
                            for i in 0..16 {
                                unsafe { *row_p.add(i) = tmp16[t][i] + b16[i] };
                            }
                        }
                    } else {
                        for t in 0..m {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    tmp16[t].as_ptr(),
                                    dst.add(t * dst_stride + r),
                                    16,
                                );
                            }
                        }
                    }
                    r += 16;
                }
            }
        }
        if r < r1 {
            let mut tmp = [0.0f32; PREFILL_BATCH_SIZE];
            let mut deq = if !self.needs_q8k() && !self.needs_q8_0() {
                vec![0.0f32; self.n_cols]
            } else {
                Vec::new()
            };
            while r < r1 {
                self.dot_row_multi_vnni(raw, r, xs_f32, xs_q8k, xs_q8_0, &mut deq, &mut tmp[..m]);
                if add_to_dst {
                    for t in 0..m {
                        unsafe { *dst.add(t * dst_stride + r) += tmp[t] };
                    }
                } else {
                    let b = bias.map_or(0.0, |v| v[r]);
                    for t in 0..m {
                        unsafe { *dst.add(t * dst_stride + r) = tmp[t] + b };
                    }
                }
                r += 1;
            }
        }
    }
}

#[inline]
fn row_range_aligned(total_rows: usize, tid: usize, n_threads: usize) -> (usize, usize) {
    let n_panels = total_rows / 16;
    if n_panels >= n_threads {
        let p0 = (tid * n_panels) / n_threads;
        let p1 = ((tid + 1) * n_panels) / n_threads;
        let start = p0 * 16;
        let end = if tid + 1 == n_threads {
            total_rows
        } else {
            p1 * 16
        };
        return (start, end);
    }
    let chunk = total_rows.div_ceil(n_threads).div_ceil(16) * 16;
    let start = (tid * chunk).min(total_rows);
    let end = (start + chunk).min(total_rows);
    (start, end)
}

#[derive(Debug, Clone)]
pub struct QwenConfig {
    pub arch: String,
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_q_embd: usize,
    pub n_kv_embd: usize,
    pub vocab_size: usize,
    pub rope_freq_base: f64,
    pub rms_eps: f32,
}

pub(crate) struct LayerWeights {
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) ffn_norm: Vec<f32>,
    pub(crate) q_bias: Option<Vec<f32>>,
    pub(crate) k_bias: Option<Vec<f32>>,
    pub(crate) v_bias: Option<Vec<f32>>,
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    pub(crate) wq: QuantMatrix,
    pub(crate) wk: QuantMatrix,
    pub(crate) wv: QuantMatrix,
    pub(crate) wo: QuantMatrix,
    pub(crate) wgate: QuantMatrix,
    pub(crate) wup: QuantMatrix,
    pub(crate) wdown: QuantMatrix,
}

/// Zero-copy read-only view of one committed `SlabStore` KV page or active tail buffer.
#[derive(Clone, Copy)]
struct KvPageView {
    k_ptr: *const f32,
    v_ptr: *const f32,
    k_f16: *const u16,
    v_f16: *const u16,
    n_toks: usize,
    start_pos: usize,
}
unsafe impl Send for KvPageView {}
unsafe impl Sync for KvPageView {}

const MAX_GQA_STRIPES: usize = 16;

/// Reusable per-call scratch buffers for single-token decode (eliminates per-token `Vec` and
/// `600 KiB` `mmap`/`munmap` logits allocation overhead across `generate_greedy` loops).
struct DecodeScratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_hidden: Vec<f32>,
    raw_slab_ptrs: Vec<(*const u8, usize, usize)>,
    kv_pages: Vec<KvPageView>,
    gqa_stripe_acc: Vec<f32>,
    gqa_stripe_m: Vec<f32>,
    gqa_stripe_l: Vec<f32>,
    q8k_embd: Vec<BlockQ8K>,
    q8_0_embd: Vec<BlockQ8_0>,
    q8k_q: Vec<BlockQ8K>,
    q8_0_q: Vec<BlockQ8_0>,
    q8k_ff: Vec<BlockQ8K>,
    q8_0_ff: Vec<BlockQ8_0>,
    logits: Vec<f32>,
}

impl DecodeScratch {
    fn new(c: &QwenConfig) -> Self {
        Self {
            x: vec![0.0f32; c.n_embd],
            xn: vec![0.0f32; c.n_embd],
            q: vec![0.0f32; c.n_q_embd],
            k: vec![0.0f32; c.n_kv_embd],
            v: vec![0.0f32; c.n_kv_embd],
            attn_out: vec![0.0f32; c.n_q_embd],
            ffn_hidden: vec![0.0f32; c.n_ff],
            raw_slab_ptrs: Vec::with_capacity(64),
            kv_pages: Vec::with_capacity(64),
            gqa_stripe_acc: vec![0.0f32; MAX_GQA_STRIPES * c.n_head * c.head_dim],
            gqa_stripe_m: vec![f32::NEG_INFINITY; MAX_GQA_STRIPES * c.n_head],
            gqa_stripe_l: vec![0.0f32; MAX_GQA_STRIPES * c.n_head],
            q8k_embd: if c.n_embd % QK_K == 0 { vec![BlockQ8K::default(); c.n_embd / QK_K] } else { Vec::new() },
            q8_0_embd: if c.n_embd % 32 == 0 { vec![BlockQ8_0::default(); c.n_embd / 32] } else { Vec::new() },
            q8k_q: if c.n_q_embd % QK_K == 0 { vec![BlockQ8K::default(); c.n_q_embd / QK_K] } else { Vec::new() },
            q8_0_q: if c.n_q_embd % 32 == 0 { vec![BlockQ8_0::default(); c.n_q_embd / 32] } else { Vec::new() },
            q8k_ff: if c.n_ff % QK_K == 0 { vec![BlockQ8K::default(); c.n_ff / QK_K] } else { Vec::new() },
            q8_0_ff: if c.n_ff % 32 == 0 { vec![BlockQ8_0::default(); c.n_ff / 32] } else { Vec::new() },
            logits: Vec::new(),
        }
    }
}

/// Zero-copy `mmap`-backed `Qwen2.5` / `Qwen3` multi-quant (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q5_1`/`BF16`/`F16`/`F32`)
/// neural model with persistent spin-then-park `AVX-512 VNNI` thread pool and optional 16-row panel repacking.
pub struct QwenModel {
    pub gguf: Arc<GgufFile>,
    pub cfg: QwenConfig,
    pub threads: usize,
    pub repack_ms: f64,
    pub repack_bytes: usize,
    pool: CpuMatmulPool,
    embd: QuantMatrix,
    out_mat: QuantMatrix,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    hybrid: Option<Box<crate::qwen4_full::Qwen4FullModel>>,
    vulkan: Option<Mutex<crate::vulkan_compute::VulkanQwenBackend>>,
}

impl QwenModel {
    pub fn from_gguf(gguf: Arc<GgufFile>, threads: usize) -> Result<Self, String> {
        Self::from_gguf_with_repack(gguf, threads, cpu_repack_enabled())
    }

    pub fn from_gguf_with_repack(
        gguf: Arc<GgufFile>,
        threads: usize,
        enable_repack: bool,
    ) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or("missing general.architecture")?
            .to_string();
        if matches!(
            arch.as_str(),
            "qwen4" | "qwen4exp" | "qwen35" | "qwen3_5" | "qwen35moe"
        ) {
            let threads = threads.max(1);
            let h = crate::qwen4_full::Qwen4FullModel::from_gguf(Arc::clone(&gguf), threads)?;
            let c4 = &h.cfg;
            let cfg = QwenConfig {
                arch,
                name: c4.name.clone(),
                n_layer: h.n_kv_layers,
                n_embd: c4.n_embd,
                n_ff: c4.n_ff_exp.max(c4.n_ff_shexp),
                n_head: c4.n_head,
                n_head_kv: c4.n_head_kv,
                head_dim: c4.head_dim,
                n_q_embd: c4.n_head * c4.head_dim,
                n_kv_embd: c4.n_head_kv * c4.head_dim,
                vocab_size: c4.vocab_size,
                rope_freq_base: c4.rope_freq_base,
                rms_eps: c4.rms_eps,
            };
            let embd = QuantMatrix {
                off: 0,
                len: 0,
                ggml_type: GgmlType::F32,
                n_rows: 0,
                n_cols: 0,
                row_bytes: 0,
                repacked: None,
            };
            let out_mat = embd.clone();
            return Ok(Self {
                gguf,
                cfg,
                threads,
                repack_ms: 0.0,
                repack_bytes: 0,
                pool: CpuMatmulPool::new(1),
                embd,
                out_mat,
                output_norm: Vec::new(),
                layers: Vec::new(),
                hybrid: Some(Box::new(h)),
                vulkan: None,
            });
        }
        if arch != "qwen2" && arch != "qwen3" {
            return Err(format!(
                "QwenModel expects architecture 'qwen2', 'qwen3', or 'qwen4'/'qwen4exp', got '{arch}'"
            ));
        }
        let get_u = |k: &str| -> Result<usize, String> {
            gguf.metadata
                .get(&format!("{arch}.{k}"))
                .and_then(GgufValue::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("missing metadata {arch}.{k}"))
        };
        let n_layer = get_u("block_count")?;
        let n_embd = get_u("embedding_length")?;
        let n_ff = get_u("feed_forward_length")?;
        let n_head = get_u("attention.head_count")?;
        let n_head_kv = get_u("attention.head_count_kv")?;
        let head_dim = gguf
            .metadata
            .get(&format!("{arch}.attention.key_length"))
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head);
        let n_q_embd = n_head * head_dim;
        let n_kv_embd = n_head_kv * head_dim;
        let rope_freq_base = gguf
            .metadata
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(GgufValue::as_f32)
            .unwrap_or(1_000_000.0) as f64;
        let rms_eps = gguf
            .metadata
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(GgufValue::as_f32)
            .unwrap_or(1e-6);
        let name = gguf
            .metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
            .unwrap_or(&arch)
            .to_string();

        let (embd_info, _) = gguf.tensor_bytes("token_embd.weight")?;
        let vocab_size = *embd_info
            .dims
            .get(1)
            .ok_or("token_embd.weight missing vocab dim")? as usize;
        let embd = QuantMatrix::from_gguf(&gguf, "token_embd.weight", vocab_size, n_embd)?;
        let mut out_mat = if gguf.tensors.contains_key("output.weight") {
            QuantMatrix::from_gguf(&gguf, "output.weight", vocab_size, n_embd)?
        } else {
            embd.clone()
        };
        let output_norm = read_tensor_f32(&gguf, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let attn_norm = read_tensor_f32(&gguf, &format!("blk.{l}.attn_norm.weight"))?;
            let ffn_norm = read_tensor_f32(&gguf, &format!("blk.{l}.ffn_norm.weight"))?;
            let qb_name = format!("blk.{l}.attn_q.bias");
            let kb_name = format!("blk.{l}.attn_k.bias");
            let vb_name = format!("blk.{l}.attn_v.bias");
            let q_bias = if gguf.tensors.contains_key(&qb_name) {
                Some(read_tensor_f32(&gguf, &qb_name)?)
            } else {
                None
            };
            let k_bias = if gguf.tensors.contains_key(&kb_name) {
                Some(read_tensor_f32(&gguf, &kb_name)?)
            } else {
                None
            };
            let v_bias = if gguf.tensors.contains_key(&vb_name) {
                Some(read_tensor_f32(&gguf, &vb_name)?)
            } else {
                None
            };
            let qn_name = format!("blk.{l}.attn_q_norm.weight");
            let kn_name = format!("blk.{l}.attn_k_norm.weight");
            let q_norm = if gguf.tensors.contains_key(&qn_name) {
                Some(read_tensor_f32(&gguf, &qn_name)?)
            } else {
                None
            };
            let k_norm = if gguf.tensors.contains_key(&kn_name) {
                Some(read_tensor_f32(&gguf, &kn_name)?)
            } else {
                None
            };

            let wq = QuantMatrix::from_gguf(&gguf, &format!("blk.{l}.attn_q.weight"), n_q_embd, n_embd)?;
            let wk = QuantMatrix::from_gguf(&gguf, &format!("blk.{l}.attn_k.weight"), n_kv_embd, n_embd)?;
            let wv = QuantMatrix::from_gguf(&gguf, &format!("blk.{l}.attn_v.weight"), n_kv_embd, n_embd)?;
            let wo = QuantMatrix::from_gguf(&gguf, &format!("blk.{l}.attn_output.weight"), n_embd, n_q_embd)?;
            let wgate = QuantMatrix::from_gguf(&gguf, &format!("blk.{l}.ffn_gate.weight"), n_ff, n_embd)?;
            let wup = QuantMatrix::from_gguf(&gguf, &format!("blk.{l}.ffn_up.weight"), n_ff, n_embd)?;
            let wdown = QuantMatrix::from_gguf(&gguf, &format!("blk.{l}.ffn_down.weight"), n_embd, n_ff)?;

            layers.push(LayerWeights {
                attn_norm,
                ffn_norm,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                wq,
                wk,
                wv,
                wo,
                wgate,
                wup,
                wdown,
            });
        }

        let cfg = QwenConfig {
            arch,
            name,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_q_embd,
            n_kv_embd,
            vocab_size,
            rope_freq_base,
            rms_eps,
        };

        let threads = threads.max(1);
        let pool = CpuMatmulPool::new(threads);

        let mut repack_ms = 0.0f64;
        let mut repack_bytes = 0usize;
        if enable_repack && has_avx512_vnni() {
            let t_rep = Instant::now();
            let raw = gguf.raw_bytes();
            // Skip repacking `embd` (`token_embd.weight`) since it is a row lookup, not a GEMM.
            repack_bytes += out_mat.repack_parallel(raw, &pool);
            for lw in &mut layers {
                repack_bytes += lw.wq.repack_parallel(raw, &pool);
                repack_bytes += lw.wk.repack_parallel(raw, &pool);
                repack_bytes += lw.wv.repack_parallel(raw, &pool);
                repack_bytes += lw.wo.repack_parallel(raw, &pool);
                repack_bytes += lw.wgate.repack_parallel(raw, &pool);
                repack_bytes += lw.wup.repack_parallel(raw, &pool);
                repack_bytes += lw.wdown.repack_parallel(raw, &pool);
            }
            repack_ms = t_rep.elapsed().as_secs_f64() * 1000.0;
        }

        Ok(Self {
            gguf,
            cfg,
            threads,
            repack_ms,
            repack_bytes,
            pool,
            embd,
            out_mat,
            output_norm,
            layers,
            hybrid: None,
            vulkan: None,
        })
    }

    pub(crate) fn layers_slice(&self) -> &[LayerWeights] {
        &self.layers
    }

    pub(crate) fn out_mat_ref(&self) -> &QuantMatrix {
        &self.out_mat
    }

    /// Attach a zero-link-dependency Vulkan 1.0 quantized compute backend (`AMD RADV`, `Intel ANV`,
    /// `Apple MoltenVK`, Windows `vulkan-1.dll`) for dense `Qwen2.5`/`Qwen3` OR hybrid `Qwen4` MoE (`qwen4exp`).
    pub fn attach_vulkan(
        &mut self,
        prefer_device_idx: Option<usize>,
    ) -> Result<crate::vulkan_compute::VulkanDeviceInfo, String> {
        if let Some(ref mut h) = self.hybrid {
            return h.attach_vulkan(prefer_device_idx);
        }
        let ctx = crate::vulkan_compute::VulkanComputeContext::open(prefer_device_idx)?;
        let info = ctx.info.clone();
        let backend = crate::vulkan_compute::VulkanQwenBackend::upload_from_model(ctx, self)?;
        self.vulkan = Some(Mutex::new(backend));
        Ok(info)
    }

    pub fn vulkan_device_info(&self) -> Option<crate::vulkan_compute::VulkanDeviceInfo> {
        if let Some(ref h) = self.hybrid {
            return h.vulkan_device_info();
        }
        self.vulkan
            .as_ref()
            .and_then(|m| m.lock().ok().map(|g| g.ctx.info.clone()))
    }

    pub fn vulkan_weight_bytes(&self) -> Option<usize> {
        if let Some(ref h) = self.hybrid {
            return h.vulkan_weight_bytes();
        }
        self.vulkan
            .as_ref()
            .and_then(|m| m.lock().ok().map(|g| g.weight_bytes))
    }

    pub fn model_sha256(&self) -> &str {
        &self.gguf.header_sha256
    }

    pub fn primary_weight_type(&self) -> GgmlType {
        self.layers
            .first()
            .map(|l| l.wgate.ggml_type)
            .unwrap_or(self.embd.ggml_type)
    }

    /// Benchmark single-thread AVX-512 vs scalar GEMV on `blk.0.ffn_gate.weight`
    /// (`n_embd × n_ff`), returning `(avx512_us, scalar_us, max_abs_diff)`.
    pub fn bench_q8_0_avx512_vs_scalar(&self) -> (f64, f64, f32) {
        let raw = self.gguf.raw_bytes();
        let mat = &self.layers[0].wgate;
        let w = &raw[mat.off..mat.off + mat.len];
        let n_rows = mat.n_rows;
        let n_cols = mat.n_cols;
        let mut x = vec![0.0f32; n_cols];
        for i in 0..n_cols {
            x[i] = (((i * 17) % 101) as f32 - 50.0) * 0.02;
        }
        let mut out_sc = vec![0.0f32; n_rows];
        let mut out_av = vec![0.0f32; n_rows];

        if mat.ggml_type == GgmlType::Q8_0 {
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
                max_diff = max_diff.max((a - b).abs());
            }
            return (av_us, sc_us, max_diff);
        }

        let _ = gemv_ggml_scalar(mat.ggml_type, w, n_rows, n_cols, &x, &mut out_sc);
        let _ = gemv_ggml(mat.ggml_type, w, n_rows, n_cols, &x, &mut out_av, 1);

        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = gemv_ggml_scalar(mat.ggml_type, w, n_rows, n_cols, &x, &mut out_sc);
        }
        let sc_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            let _ = gemv_ggml(mat.ggml_type, w, n_rows, n_cols, &x, &mut out_av, 1);
        }
        let av_us = t1.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

        let mut max_diff = 0.0f32;
        for (&a, &b) in out_av.iter().zip(out_sc.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        (av_us, sc_us, max_diff)
    }

    #[inline]
    fn matvec_vnni(
        &self,
        raw: &[u8],
        mat: &QuantMatrix,
        x_f32: &[f32],
        x_q8k: &[BlockQ8K],
        x_q8_0: &[BlockQ8_0],
        out: &mut [f32],
    ) {
        let n_rows = mat.n_rows;
        if self.pool.num_threads() <= 1 || n_rows < 128 {
            unsafe {
                mat.eval_rows_single_vnni(raw, 0, n_rows, x_f32, x_q8k, x_q8_0, None, out.as_mut_ptr());
            }
            return;
        }
        let tile = if n_rows >= 32_768 {
            256
        } else if n_rows >= 4_096 {
            64
        } else {
            32
        };
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        self.pool.run_dynamic_rows(n_rows, tile, |r0, r1| {
            unsafe {
                mat.eval_rows_single_vnni(raw, r0, r1, x_f32, x_q8k, x_q8_0, None, out_ptr.ptr());
            }
        });
    }

    #[inline]
    fn matvec_vnni_add(
        &self,
        raw: &[u8],
        mat: &QuantMatrix,
        x_f32: &[f32],
        x_q8k: &[BlockQ8K],
        x_q8_0: &[BlockQ8_0],
        out: &mut [f32],
    ) {
        let n_rows = mat.n_rows;
        if self.pool.num_threads() <= 1 || n_rows < 128 {
            unsafe {
                mat.eval_rows_single_vnni_add(raw, 0, n_rows, x_f32, x_q8k, x_q8_0, out.as_mut_ptr());
            }
            return;
        }
        let tile = if n_rows >= 4_096 { 64 } else { 32 };
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        self.pool.run_dynamic_rows(n_rows, tile, |r0, r1| {
            unsafe {
                mat.eval_rows_single_vnni_add(raw, r0, r1, x_f32, x_q8k, x_q8_0, out_ptr.ptr());
            }
        });
    }

    /// Execute one token forward pass using reusable `DecodeScratch` (zero per-token heap allocs).
    fn forward_token_with_scratch(
        &self,
        token_id: u32,
        kv: &mut NeuralKvBranch,
        compute_logits: bool,
        sc: &mut DecodeScratch,
    ) -> Result<(), String> {
        if let Some(ref h) = self.hybrid {
            let hb = kv.hybrid.get_or_insert_with(|| {
                Box::new(crate::qwen4_full::Qwen4FullBranch::new(
                    Arc::clone(&kv.slabs),
                    h,
                ))
            });
            sc.logits = h.forward_token_logits_only(token_id, compute_logits, hb)?;
            kv.tokens_committed = hb.tokens_committed;
            return Ok(());
        }
        let raw = self.gguf.raw_bytes();
        let c = &self.cfg;
        if (token_id as usize) >= c.vocab_size {
            return Err(format!("token_id {token_id} >= vocab_size {}", c.vocab_size));
        }

        let pos = kv.tokens_committed;
        let total_t = pos + 1;
        self.embd.dequant_row(raw, token_id as usize, &mut sc.x)?;

        let kv_group = c.n_head / c.n_head_kv;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let nt = self.pool.num_threads();

        if let Some(ref vk_mu) = self.vulkan {
            let mut vk = vk_mu
                .lock()
                .map_err(|_| "VulkanQwenBackend mutex poisoned".to_string())?;
            vk.write_initial_x(&sc.x);
            for l in 0..c.n_layer {
                let lw = &self.layers[l];
                rms_norm(&sc.x, &lw.attn_norm, c.rms_eps, &mut sc.xn);
                vk.dispatch_qkv_batch(l, 1, &sc.xn, &mut sc.q, &mut sc.k, &mut sc.v)?;

                if let Some(ref qn) = lw.q_norm {
                    apply_per_head_rms_norm(&mut sc.q, c.n_head, c.head_dim, qn, c.rms_eps);
                }
                if let Some(ref kn) = lw.k_norm {
                    apply_per_head_rms_norm(&mut sc.k, c.n_head_kv, c.head_dim, kn, c.rms_eps);
                }
                apply_rope_neox(&mut sc.q, c.n_head, c.head_dim, pos, c.rope_freq_base);
                apply_rope_neox(&mut sc.k, c.n_head_kv, c.head_dim, pos, c.rope_freq_base);

                kv.append_layer_kv(l, &sc.k, &sc.v)?;
                kv.resolve_layer_kv_pages(l, &mut sc.raw_slab_ptrs, &mut sc.kv_pages)?;

                let mut m_buf = [f32::NEG_INFINITY; 32];
                let mut l_buf = [0.0f32; 32];
                let mut m_heap = Vec::new();
                let mut l_heap = Vec::new();
                let (m_sl, l_sl) = if kv_group <= 32 {
                    (&mut m_buf[..kv_group], &mut l_buf[..kv_group])
                } else {
                    m_heap.resize(kv_group, f32::NEG_INFINITY);
                    l_heap.resize(kv_group, 0.0);
                    (&mut m_heap[..], &mut l_heap[..])
                };
                for kv_h in 0..c.n_head_kv {
                    let h0 = kv_h * kv_group;
                    let out_sl = &mut sc.attn_out[h0 * c.head_dim..(h0 + kv_group) * c.head_dim];
                    gqa_group_paged_range(
                        &sc.q[h0 * c.head_dim..(h0 + kv_group) * c.head_dim],
                        &sc.kv_pages,
                        kv_h,
                        kv_group,
                        c.head_dim,
                        c.n_kv_embd,
                        0,
                        total_t,
                        scale,
                        out_sl,
                        m_sl,
                        l_sl,
                    );
                    for g in 0..kv_group {
                        let inv_l = if l_sl[g] > 0.0 { 1.0 / l_sl[g] } else { 0.0 };
                        let row = &mut out_sl[g * c.head_dim..(g + 1) * c.head_dim];
                        for v in row.iter_mut() {
                            *v *= inv_l;
                        }
                    }
                }

                vk.dispatch_wo_residual_batch(l, 1, &sc.attn_out, &mut sc.x)?;
                rms_norm(&sc.x, &lw.ffn_norm, c.rms_eps, &mut sc.xn);
                vk.dispatch_ffn_swiglu_residual_batch(l, 1, &sc.xn, &mut sc.x)?;
            }
            kv.tokens_committed += 1;
            if !compute_logits {
                return Ok(());
            }
            rms_norm(&sc.x, &self.output_norm, c.rms_eps, &mut sc.xn);
            if sc.logits.len() != c.vocab_size {
                sc.logits.resize(c.vocab_size, 0.0);
            }
            vk.dispatch_logits(&sc.xn, &mut sc.logits)?;
            return Ok(());
        }

        for l in 0..c.n_layer {
            let lw = &self.layers[l];
            rms_norm(&sc.x, &lw.attn_norm, c.rms_eps, &mut sc.xn);

            // Quantize xn ONCE for Q, K, and V
            if lw.wq.needs_q8k() || lw.wk.needs_q8k() || lw.wv.needs_q8k() {
                quantize_row_q8_k(&sc.xn, &mut sc.q8k_embd);
            }
            if lw.wq.needs_q8_0() || lw.wk.needs_q8_0() || lw.wv.needs_q8_0() {
                quantize_row_q8_0(&sc.xn, &mut sc.q8_0_embd);
            }

            // Fused single-barrier Q + K + V projection
            let total_qkv = c.n_q_embd + 2 * c.n_kv_embd;
            let q_ptr = SendMutPtr(sc.q.as_mut_ptr());
            let k_ptr = SendMutPtr(sc.k.as_mut_ptr());
            let v_ptr = SendMutPtr(sc.v.as_mut_ptr());
            let q_bias = lw.q_bias.as_deref();
            let k_bias = lw.k_bias.as_deref();
            let v_bias = lw.v_bias.as_deref();
            let xn_ref = &sc.xn;
            let q8k_ref = &sc.q8k_embd;
            let q8_0_ref = &sc.q8_0_embd;
            self.pool.run_dynamic_rows(total_qkv, 32, |r0, r1| {
                let q_end = c.n_q_embd;
                let k_end = q_end + c.n_kv_embd;
                if r0 < q_end {
                    let s0 = r0;
                    let s1 = r1.min(q_end);
                    unsafe {
                        lw.wq.eval_rows_single_vnni(
                            raw, s0, s1, xn_ref, q8k_ref, q8_0_ref, q_bias, q_ptr.ptr(),
                        );
                    }
                }
                if r1 > q_end && r0 < k_end {
                    let s0 = r0.max(q_end) - q_end;
                    let s1 = r1.min(k_end) - q_end;
                    unsafe {
                        lw.wk.eval_rows_single_vnni(
                            raw, s0, s1, xn_ref, q8k_ref, q8_0_ref, k_bias, k_ptr.ptr(),
                        );
                    }
                }
                if r1 > k_end {
                    let s0 = r0.max(k_end) - k_end;
                    let s1 = r1 - k_end;
                    unsafe {
                        lw.wv.eval_rows_single_vnni(
                            raw, s0, s1, xn_ref, q8k_ref, q8_0_ref, v_bias, v_ptr.ptr(),
                        );
                    }
                }
            });

            // Optional Qwen3 per-head Q/K RMSNorm before RoPE
            if let Some(ref qn) = lw.q_norm {
                apply_per_head_rms_norm(&mut sc.q, c.n_head, c.head_dim, qn, c.rms_eps);
            }
            if let Some(ref kn) = lw.k_norm {
                apply_per_head_rms_norm(&mut sc.k, c.n_head_kv, c.head_dim, kn, c.rms_eps);
            }

            apply_rope_neox(&mut sc.q, c.n_head, c.head_dim, pos, c.rope_freq_base);
            apply_rope_neox(&mut sc.k, c.n_head_kv, c.head_dim, pos, c.rope_freq_base);

            kv.append_layer_kv(l, &sc.k, &sc.v)?;

            // Zero-copy direct read-only page view over SlabStore hugepages + active tail (0 bytes copied!)
            kv.resolve_layer_kv_pages(l, &mut sc.raw_slab_ptrs, &mut sc.kv_pages)?;

            // GQA group-fused single-pass online-softmax AVX-512 attention:
            // All `kv_group` query heads sharing `kv_h` read each cached (K[p], V[p]) row ONCE.
            // Striped across `(kv_h, pos_stripe)` when `nt > n_head_kv` so all CPU cores execute.
            let n_stripes = if total_t >= 256 && nt > 1 {
                ((nt * 2) / c.n_head_kv).clamp(1, MAX_GQA_STRIPES)
            } else if total_t >= 64 && nt > 1 {
                (nt / c.n_head_kv).clamp(1, MAX_GQA_STRIPES)
            } else {
                1
            };
            let n_tasks = c.n_head_kv * n_stripes;
            if n_tasks > 1 && total_t >= 32 && nt > 1 {
                let q_ref = &sc.q;
                let pages_ref = &sc.kv_pages;
                let n_kv_embd = c.n_kv_embd;
                let head_dim = c.head_dim;
                let n_head = c.n_head;
                let acc_ptr = SendMutPtr(sc.gqa_stripe_acc.as_mut_ptr());
                let m_ptr = SendMutPtr(sc.gqa_stripe_m.as_mut_ptr());
                let l_ptr = SendMutPtr(sc.gqa_stripe_l.as_mut_ptr());
                self.pool.run_dynamic_rows(n_tasks, 1, |t0, t1| {
                    for task in t0..t1 {
                        let kv_h = task / n_stripes;
                        let stripe = task % n_stripes;
                        let p0 = (stripe * total_t) / n_stripes;
                        let p1 = ((stripe + 1) * total_t) / n_stripes;
                        let h0 = kv_h * kv_group;
                        let m_base = stripe * n_head + h0;
                        let acc_base = (stripe * n_head + h0) * head_dim;
                        unsafe {
                            let acc_sl = std::slice::from_raw_parts_mut(
                                acc_ptr.ptr().add(acc_base),
                                kv_group * head_dim,
                            );
                            let m_sl = std::slice::from_raw_parts_mut(m_ptr.ptr().add(m_base), kv_group);
                            let l_sl = std::slice::from_raw_parts_mut(l_ptr.ptr().add(m_base), kv_group);
                            gqa_group_paged_range(
                                &q_ref[h0 * head_dim..(h0 + kv_group) * head_dim],
                                pages_ref,
                                kv_h,
                                kv_group,
                                head_dim,
                                n_kv_embd,
                                p0,
                                p1,
                                scale,
                                acc_sl,
                                m_sl,
                                l_sl,
                            );
                        }
                    }
                });
                merge_gqa_stripes(
                    &sc.gqa_stripe_acc,
                    &sc.gqa_stripe_m,
                    &sc.gqa_stripe_l,
                    n_stripes,
                    c.n_head,
                    c.head_dim,
                    &mut sc.attn_out,
                );
            } else {
                let mut m_buf = [f32::NEG_INFINITY; 32];
                let mut l_buf = [0.0f32; 32];
                let mut m_heap = Vec::new();
                let mut l_heap = Vec::new();
                let (m_sl, l_sl) = if kv_group <= 32 {
                    (&mut m_buf[..kv_group], &mut l_buf[..kv_group])
                } else {
                    m_heap.resize(kv_group, f32::NEG_INFINITY);
                    l_heap.resize(kv_group, 0.0);
                    (&mut m_heap[..], &mut l_heap[..])
                };
                for kv_h in 0..c.n_head_kv {
                    let h0 = kv_h * kv_group;
                    let out_sl = &mut sc.attn_out[h0 * c.head_dim..(h0 + kv_group) * c.head_dim];
                    gqa_group_paged_range(
                        &sc.q[h0 * c.head_dim..(h0 + kv_group) * c.head_dim],
                        &sc.kv_pages,
                        kv_h,
                        kv_group,
                        c.head_dim,
                        c.n_kv_embd,
                        0,
                        total_t,
                        scale,
                        out_sl,
                        m_sl,
                        l_sl,
                    );
                    for g in 0..kv_group {
                        let inv_l = if l_sl[g] > 0.0 { 1.0 / l_sl[g] } else { 0.0 };
                        let row = &mut out_sl[g * c.head_dim..(g + 1) * c.head_dim];
                        for v in row.iter_mut() {
                            *v *= inv_l;
                        }
                    }
                }
            }

            if lw.wo.needs_q8k() {
                quantize_row_q8_k(&sc.attn_out, &mut sc.q8k_q);
            }
            if lw.wo.needs_q8_0() {
                quantize_row_q8_0(&sc.attn_out, &mut sc.q8_0_q);
            }
            self.matvec_vnni_add(raw, &lw.wo, &sc.attn_out, &sc.q8k_q, &sc.q8_0_q, &mut sc.x);

            // Fused SwiGLU FFN: quantize xn ONCE, run wgate + wup + silu in a single barrier!
            rms_norm(&sc.x, &lw.ffn_norm, c.rms_eps, &mut sc.xn);
            if lw.wgate.needs_q8k() || lw.wup.needs_q8k() {
                quantize_row_q8_k(&sc.xn, &mut sc.q8k_embd);
            }
            if lw.wgate.needs_q8_0() || lw.wup.needs_q8_0() {
                quantize_row_q8_0(&sc.xn, &mut sc.q8_0_embd);
            }
            let ffn_ptr = SendMutPtr(sc.ffn_hidden.as_mut_ptr());
            let xn_ref = &sc.xn;
            let q8k_ref = &sc.q8k_embd;
            let q8_0_ref = &sc.q8_0_embd;
            self.pool.run_dynamic_rows(c.n_ff, 64, |r0, r1| {
                let p = ffn_ptr.ptr();
                let mut r = r0;
                if let (Some(rg), Some(ru)) = (&lw.wgate.repacked, &lw.wup.repacked) {
                    let max_aligned = (rg.n_panels().min(ru.n_panels()) * 16).min(r1);
                    if r % 16 == 0 {
                        let mut g16 = [0.0f32; 16];
                        let mut u16 = [0.0f32; 16];
                        while r + 16 <= max_aligned {
                            rg.dot_panel16_single(r / 16, q8k_ref, q8_0_ref, &mut g16);
                            ru.dot_panel16_single(r / 16, q8k_ref, q8_0_ref, &mut u16);
                            for i in 0..16 {
                                let g = g16[i];
                                unsafe {
                                    *p.add(r + i) = (g / (1.0 + expf_inline_ulp1(-g))) * u16[i]
                                };
                            }
                            r += 16;
                        }
                    }
                } else if lw.wgate.ggml_type == GgmlType::Q4K && lw.wup.ggml_type == GgmlType::Q4K {
                    while r + 2 <= r1 {
                        let [g0, g1, u0, u1] = dot_4rows_q4_k_q8_k(
                            lw.wgate.row_slice(raw, r),
                            lw.wgate.row_slice(raw, r + 1),
                            lw.wup.row_slice(raw, r),
                            lw.wup.row_slice(raw, r + 1),
                            q8k_ref,
                        );
                        unsafe {
                            *p.add(r) = (g0 / (1.0 + expf_inline_ulp1(-g0))) * u0;
                            *p.add(r + 1) = (g1 / (1.0 + expf_inline_ulp1(-g1))) * u1;
                        }
                        r += 2;
                    }
                }
                while r < r1 {
                    let g = lw.wgate.dot_row_vnni(raw, r, xn_ref, q8k_ref, q8_0_ref);
                    let u = lw.wup.dot_row_vnni(raw, r, xn_ref, q8k_ref, q8_0_ref);
                    unsafe {
                        *p.add(r) = (g / (1.0 + (-g).exp())) * u;
                    }
                    r += 1;
                }
            });

            if lw.wdown.needs_q8k() {
                quantize_row_q8_k(&sc.ffn_hidden, &mut sc.q8k_ff);
            }
            if lw.wdown.needs_q8_0() {
                quantize_row_q8_0(&sc.ffn_hidden, &mut sc.q8_0_ff);
            }
            self.matvec_vnni_add(raw, &lw.wdown, &sc.ffn_hidden, &sc.q8k_ff, &sc.q8_0_ff, &mut sc.x);
        }

        kv.tokens_committed += 1;

        if !compute_logits {
            return Ok(());
        }

        rms_norm(&sc.x, &self.output_norm, c.rms_eps, &mut sc.xn);
        if self.out_mat.needs_q8k() {
            quantize_row_q8_k(&sc.xn, &mut sc.q8k_embd);
        }
        if self.out_mat.needs_q8_0() {
            quantize_row_q8_0(&sc.xn, &mut sc.q8_0_embd);
        }
        if sc.logits.len() != c.vocab_size {
            sc.logits.resize(c.vocab_size, 0.0);
        }
        self.matvec_vnni(raw, &self.out_mat, &sc.xn, &sc.q8k_embd, &sc.q8_0_embd, &mut sc.logits);
        Ok(())
    }

    /// Execute one token forward pass at position `kv.tokens_committed`, writing real `K`/`V`
    /// attention states into `kv` (backed by content-addressed `SlabStore` pages).
    /// Set `compute_logits = false` to skip the LM head on non-final sequential prefill tokens.
    pub fn forward_token_ex(
        &self,
        token_id: u32,
        kv: &mut NeuralKvBranch,
        compute_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let mut sc = DecodeScratch::new(&self.cfg);
        self.forward_token_with_scratch(token_id, kv, compute_logits, &mut sc)?;
        Ok(sc.logits)
    }

    /// Execute one token forward pass at position `kv.tokens_committed`, writing real `K`/`V`
    /// attention states into `kv` (backed by content-addressed `SlabStore` pages) and returning
    /// full vocabulary logits (`vocab_size` FP32 values).
    pub fn forward_token(&self, token_id: u32, kv: &mut NeuralKvBranch) -> Result<Vec<f32>, String> {
        self.forward_token_ex(token_id, kv, true)
    }

    /// Multi-threaded batched prompt prefill (`B <= PREFILL_BATCH_SIZE`, default `64`):
    /// quantizes activations ONCE per projection, streams each quantized weight row ONCE across
    /// `8`-token `AVX-512 VNNI` register-blocked tiles, writes identical `KV_PAGE_TOKENS = 16`
    /// slabs into `kv`, and computes LM-head logits only for the final token when
    /// `compute_last_logits` is true.
    pub fn forward_tokens_batched(
        &self,
        tokens: &[u32],
        kv: &mut NeuralKvBranch,
        compute_last_logits: bool,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if self.hybrid.is_some() || tokens.len() == 1 {
            let last_idx = tokens.len() - 1;
            let mut sc = DecodeScratch::new(&self.cfg);
            for (i, &tid) in tokens.iter().enumerate() {
                self.forward_token_with_scratch(
                    tid,
                    kv,
                    compute_last_logits && i == last_idx,
                    &mut sc,
                )?;
            }
            return Ok(sc.logits);
        }

        let raw = self.gguf.raw_bytes();
        let c = &self.cfg;
        for &tid in tokens {
            if (tid as usize) >= c.vocab_size {
                return Err(format!("token_id {tid} >= vocab_size {}", c.vocab_size));
            }
        }

        let max_m = tokens.len().min(PREFILL_BATCH_SIZE);
        let mut x_batch = vec![0.0f32; max_m * c.n_embd];
        let mut xn_batch = vec![0.0f32; max_m * c.n_embd];
        let mut q_batch = vec![0.0f32; max_m * c.n_q_embd];
        let mut k_batch = vec![0.0f32; max_m * c.n_kv_embd];
        let mut v_batch = vec![0.0f32; max_m * c.n_kv_embd];
        let mut attn_batch = vec![0.0f32; max_m * c.n_q_embd];
        let mut ffn_batch = vec![0.0f32; max_m * c.n_ff];

        let nb_q8k_embd = if c.n_embd % QK_K == 0 { c.n_embd / QK_K } else { 0 };
        let nb_q8_0_embd = if c.n_embd % 32 == 0 { c.n_embd / 32 } else { 0 };
        let nb_q8k_q = if c.n_q_embd % QK_K == 0 { c.n_q_embd / QK_K } else { 0 };
        let nb_q8_0_q = if c.n_q_embd % 32 == 0 { c.n_q_embd / 32 } else { 0 };
        let nb_q8k_ff = if c.n_ff % QK_K == 0 { c.n_ff / QK_K } else { 0 };
        let nb_q8_0_ff = if c.n_ff % 32 == 0 { c.n_ff / 32 } else { 0 };

        let mut q8k_embd = vec![BlockQ8K::default(); max_m * nb_q8k_embd];
        let mut q8_0_embd = vec![BlockQ8_0::default(); max_m * nb_q8_0_embd];
        let mut q8k_q = vec![BlockQ8K::default(); max_m * nb_q8k_q];
        let mut q8_0_q = vec![BlockQ8_0::default(); max_m * nb_q8_0_q];
        let mut q8k_ff = vec![BlockQ8K::default(); max_m * nb_q8k_ff];
        let mut q8_0_ff = vec![BlockQ8_0::default(); max_m * nb_q8_0_ff];

        let mut raw_slab_ptrs: Vec<(*const u8, usize, usize)> = Vec::with_capacity(64);
        let mut kv_pages: Vec<KvPageView> = Vec::with_capacity(64);

        let kv_group = c.n_head / c.n_head_kv;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..tokens.len().min(offset + PREFILL_BATCH_SIZE)];
            let m = chunk.len();
            let pos0 = kv.tokens_committed;

            for (t, &tid) in chunk.iter().enumerate() {
                self.embd
                    .dequant_row(raw, tid as usize, &mut x_batch[t * c.n_embd..(t + 1) * c.n_embd])?;
            }
            if let Some(ref vk_mu) = self.vulkan {
                let mut vk = vk_mu
                    .lock()
                    .map_err(|_| "VulkanQwenBackend mutex poisoned".to_string())?;
                vk.write_initial_x(&x_batch[..m * c.n_embd]);
            }

            for l in 0..c.n_layer {
                let lw = &self.layers[l];

                if let Some(ref vk_mu) = self.vulkan {
                    for t in 0..m {
                        rms_norm(
                            &x_batch[t * c.n_embd..(t + 1) * c.n_embd],
                            &lw.attn_norm,
                            c.rms_eps,
                            &mut xn_batch[t * c.n_embd..(t + 1) * c.n_embd],
                        );
                    }
                    let mut vk = vk_mu
                        .lock()
                        .map_err(|_| "VulkanQwenBackend mutex poisoned".to_string())?;
                    vk.dispatch_qkv_batch(
                        l,
                        m,
                        &xn_batch[..m * c.n_embd],
                        &mut q_batch[..m * c.n_q_embd],
                        &mut k_batch[..m * c.n_kv_embd],
                        &mut v_batch[..m * c.n_kv_embd],
                    )?;
                } else {
                    // 1. RMSNorm + Activation Quantization across all m tokens in parallel
                    let need_qkv_q8k = lw.wq.needs_q8k() || lw.wk.needs_q8k() || lw.wv.needs_q8k();
                    let need_qkv_q8_0 = lw.wq.needs_q8_0() || lw.wk.needs_q8_0() || lw.wv.needs_q8_0();
                    {
                        let xn_ptr = SendMutPtr(xn_batch.as_mut_ptr());
                        let q8k_ptr = SendMutPtr(q8k_embd.as_mut_ptr());
                        let q8_0_ptr = SendMutPtr(q8_0_embd.as_mut_ptr());
                        let x_ref = &x_batch[..m * c.n_embd];
                        let norm_w = &lw.attn_norm;
                        self.pool.run(|tid, nt| {
                            let t_chunk = m.div_ceil(nt);
                            let t0 = (tid * t_chunk).min(m);
                            let t1 = (t0 + t_chunk).min(m);
                            for t in t0..t1 {
                                let xt = &x_ref[t * c.n_embd..(t + 1) * c.n_embd];
                                let xnt = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        xn_ptr.ptr().add(t * c.n_embd),
                                        c.n_embd,
                                    )
                                };
                                rms_norm(xt, norm_w, c.rms_eps, xnt);
                                if need_qkv_q8k {
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            q8k_ptr.ptr().add(t * nb_q8k_embd),
                                            nb_q8k_embd,
                                        )
                                    };
                                    quantize_row_q8_k(xnt, dst);
                                }
                                if need_qkv_q8_0 {
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            q8_0_ptr.ptr().add(t * nb_q8_0_embd),
                                            nb_q8_0_embd,
                                        )
                                    };
                                    quantize_row_q8_0(xnt, dst);
                                }
                            }
                        });
                    }

                    // 2. Fused Batched Q + K + V GEMM (each weight row streamed ONCE across m tokens!)
                    {
                        let xs_f32: Vec<&[f32]> = (0..m)
                            .map(|t| &xn_batch[t * c.n_embd..(t + 1) * c.n_embd])
                            .collect();
                        let xs_q8k: Vec<&[BlockQ8K]> = if need_qkv_q8k {
                            (0..m)
                                .map(|t| &q8k_embd[t * nb_q8k_embd..(t + 1) * nb_q8k_embd])
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let xs_q8_0: Vec<&[BlockQ8_0]> = if need_qkv_q8_0 {
                            (0..m)
                                .map(|t| &q8_0_embd[t * nb_q8_0_embd..(t + 1) * nb_q8_0_embd])
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let total_qkv = c.n_q_embd + 2 * c.n_kv_embd;
                        let q_ptr = SendMutPtr(q_batch.as_mut_ptr());
                        let k_ptr = SendMutPtr(k_batch.as_mut_ptr());
                        let v_ptr = SendMutPtr(v_batch.as_mut_ptr());
                        let q_bias = lw.q_bias.as_deref();
                        let k_bias = lw.k_bias.as_deref();
                        let v_bias = lw.v_bias.as_deref();
                        self.pool.run(|tid, nt| {
                            let (r0, r1) = row_range_aligned(total_qkv, tid, nt);
                            let q_end = c.n_q_embd;
                            let k_end = q_end + c.n_kv_embd;
                            if r0 < q_end {
                                let s0 = r0;
                                let s1 = r1.min(q_end);
                                unsafe {
                                    lw.wq.eval_rows_multi_vnni(
                                        raw, s0, s1, &xs_f32, &xs_q8k, &xs_q8_0, q_bias, false,
                                        q_ptr.ptr(), c.n_q_embd,
                                    );
                                }
                            }
                            if r1 > q_end && r0 < k_end {
                                let s0 = r0.max(q_end) - q_end;
                                let s1 = r1.min(k_end) - q_end;
                                unsafe {
                                    lw.wk.eval_rows_multi_vnni(
                                        raw, s0, s1, &xs_f32, &xs_q8k, &xs_q8_0, k_bias, false,
                                        k_ptr.ptr(), c.n_kv_embd,
                                    );
                                }
                            }
                            if r1 > k_end {
                                let s0 = r0.max(k_end) - k_end;
                                let s1 = r1 - k_end;
                                unsafe {
                                    lw.wv.eval_rows_multi_vnni(
                                        raw, s0, s1, &xs_f32, &xs_q8k, &xs_q8_0, v_bias, false,
                                        v_ptr.ptr(), c.n_kv_embd,
                                    );
                                }
                            }
                        });
                    }
                }

                // 3. Optional Qwen3 per-head Q/K RMSNorm + NeoX RoPE across all m tokens
                {
                    let q_ptr = SendMutPtr(q_batch.as_mut_ptr());
                    let k_ptr = SendMutPtr(k_batch.as_mut_ptr());
                    let q_norm = lw.q_norm.as_deref();
                    let k_norm = lw.k_norm.as_deref();
                    self.pool.run(|tid, nt| {
                        let t_chunk = m.div_ceil(nt);
                        let t0 = (tid * t_chunk).min(m);
                        let t1 = (t0 + t_chunk).min(m);
                        for t in t0..t1 {
                            let qt = unsafe {
                                std::slice::from_raw_parts_mut(
                                    q_ptr.ptr().add(t * c.n_q_embd),
                                    c.n_q_embd,
                                )
                            };
                            let kt = unsafe {
                                std::slice::from_raw_parts_mut(
                                    k_ptr.ptr().add(t * c.n_kv_embd),
                                    c.n_kv_embd,
                                )
                            };
                            if let Some(qn) = q_norm {
                                apply_per_head_rms_norm(qt, c.n_head, c.head_dim, qn, c.rms_eps);
                            }
                            if let Some(kn) = k_norm {
                                apply_per_head_rms_norm(kt, c.n_head_kv, c.head_dim, kn, c.rms_eps);
                            }
                            apply_rope_neox(qt, c.n_head, c.head_dim, pos0 + t, c.rope_freq_base);
                            apply_rope_neox(kt, c.n_head_kv, c.head_dim, pos0 + t, c.rope_freq_base);
                        }
                    });
                }

                // 4. Append all m (K_t, V_t) into content-addressed CoW KV slabs in exact order
                for t in 0..m {
                    kv.append_layer_kv(
                        l,
                        &k_batch[t * c.n_kv_embd..(t + 1) * c.n_kv_embd],
                        &v_batch[t * c.n_kv_embd..(t + 1) * c.n_kv_embd],
                    )?;
                }

                // 5. Zero-copy paged group-fused single-pass online-softmax causal GQA across all m tokens
                kv.resolve_layer_kv_pages(l, &mut raw_slab_ptrs, &mut kv_pages)?;
                {
                    let attn_ptr = SendMutPtr(attn_batch.as_mut_ptr());
                    let q_ref = &q_batch[..m * c.n_q_embd];
                    let pages_ref = &kv_pages;
                    let total_groups = m * c.n_head_kv;
                    self.pool.run(|tid, nt| {
                        let mut m_buf = [f32::NEG_INFINITY; 32];
                        let mut l_buf = [0.0f32; 32];
                        let mut m_heap = Vec::new();
                        let mut l_heap = Vec::new();
                        let mut job = tid;
                        while job < total_groups {
                            let t = job / c.n_head_kv;
                            let kv_h = job % c.n_head_kv;
                            let causal_len = pos0 + t + 1;
                            let q_off = t * c.n_q_embd + kv_h * kv_group * c.head_dim;
                            let out_sl = unsafe {
                                std::slice::from_raw_parts_mut(
                                    attn_ptr.ptr().add(q_off),
                                    kv_group * c.head_dim,
                                )
                            };
                            let (m_sl, l_sl) = if kv_group <= 32 {
                                (&mut m_buf[..kv_group], &mut l_buf[..kv_group])
                            } else {
                                m_heap.resize(kv_group, f32::NEG_INFINITY);
                                l_heap.resize(kv_group, 0.0);
                                (&mut m_heap[..], &mut l_heap[..])
                            };
                            gqa_group_paged_range(
                                &q_ref[q_off..q_off + kv_group * c.head_dim],
                                pages_ref,
                                kv_h,
                                kv_group,
                                c.head_dim,
                                c.n_kv_embd,
                                0,
                                causal_len,
                                scale,
                                out_sl,
                                m_sl,
                                l_sl,
                            );
                            for g in 0..kv_group {
                                let inv_l = if l_sl[g] > 0.0 { 1.0 / l_sl[g] } else { 0.0 };
                                let row = &mut out_sl[g * c.head_dim..(g + 1) * c.head_dim];
                                for v in row.iter_mut() {
                                    *v *= inv_l;
                                }
                            }
                            job += nt;
                        }
                    });
                }

                if let Some(ref vk_mu) = self.vulkan {
                    {
                        let mut vk = vk_mu
                            .lock()
                            .map_err(|_| "VulkanQwenBackend mutex poisoned".to_string())?;
                        vk.dispatch_wo_residual_batch(
                            l,
                            m,
                            &attn_batch[..m * c.n_q_embd],
                            &mut x_batch[..m * c.n_embd],
                        )?;
                    }
                    for t in 0..m {
                        rms_norm(
                            &x_batch[t * c.n_embd..(t + 1) * c.n_embd],
                            &lw.ffn_norm,
                            c.rms_eps,
                            &mut xn_batch[t * c.n_embd..(t + 1) * c.n_embd],
                        );
                    }
                    let mut vk = vk_mu
                        .lock()
                        .map_err(|_| "VulkanQwenBackend mutex poisoned".to_string())?;
                    vk.dispatch_ffn_swiglu_residual_batch(
                        l,
                        m,
                        &xn_batch[..m * c.n_embd],
                        &mut x_batch[..m * c.n_embd],
                    )?;
                    continue;
                }

                // 6. Quantize attn_batch -> Batched W_o GEMM + residual add into x_batch
                let need_wo_q8k = lw.wo.needs_q8k();
                let need_wo_q8_0 = lw.wo.needs_q8_0();
                if need_wo_q8k || need_wo_q8_0 {
                    let q8k_ptr = SendMutPtr(q8k_q.as_mut_ptr());
                    let q8_0_ptr = SendMutPtr(q8_0_q.as_mut_ptr());
                    let a_ref = &attn_batch[..m * c.n_q_embd];
                    self.pool.run(|tid, nt| {
                        let t_chunk = m.div_ceil(nt);
                        let t0 = (tid * t_chunk).min(m);
                        let t1 = (t0 + t_chunk).min(m);
                        for t in t0..t1 {
                            let at = &a_ref[t * c.n_q_embd..(t + 1) * c.n_q_embd];
                            if need_wo_q8k {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        q8k_ptr.ptr().add(t * nb_q8k_q),
                                        nb_q8k_q,
                                    )
                                };
                                quantize_row_q8_k(at, dst);
                            }
                            if need_wo_q8_0 {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        q8_0_ptr.ptr().add(t * nb_q8_0_q),
                                        nb_q8_0_q,
                                    )
                                };
                                quantize_row_q8_0(at, dst);
                            }
                        }
                    });
                }
                {
                    let xs_f32: Vec<&[f32]> = (0..m)
                        .map(|t| &attn_batch[t * c.n_q_embd..(t + 1) * c.n_q_embd])
                        .collect();
                    let xs_q8k: Vec<&[BlockQ8K]> = if need_wo_q8k {
                        (0..m)
                            .map(|t| &q8k_q[t * nb_q8k_q..(t + 1) * nb_q8k_q])
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let xs_q8_0: Vec<&[BlockQ8_0]> = if need_wo_q8_0 {
                        (0..m)
                            .map(|t| &q8_0_q[t * nb_q8_0_q..(t + 1) * nb_q8_0_q])
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let x_ptr = SendMutPtr(x_batch.as_mut_ptr());
                    self.pool.run(|tid, nt| {
                        let (r0, r1) = row_range_aligned(c.n_embd, tid, nt);
                        unsafe {
                            lw.wo.eval_rows_multi_vnni(
                                raw, r0, r1, &xs_f32, &xs_q8k, &xs_q8_0, None, true,
                                x_ptr.ptr(), c.n_embd,
                            );
                        }
                    });
                }

                // 7. FFN RMSNorm + Quantize -> Fused Batched Gate + Up + SwiGLU
                let need_ff_q8k = lw.wgate.needs_q8k() || lw.wup.needs_q8k();
                let need_ff_q8_0 = lw.wgate.needs_q8_0() || lw.wup.needs_q8_0();
                {
                    let xn_ptr = SendMutPtr(xn_batch.as_mut_ptr());
                    let q8k_ptr = SendMutPtr(q8k_embd.as_mut_ptr());
                    let q8_0_ptr = SendMutPtr(q8_0_embd.as_mut_ptr());
                    let x_ref = &x_batch[..m * c.n_embd];
                    let norm_w = &lw.ffn_norm;
                    self.pool.run(|tid, nt| {
                        let t_chunk = m.div_ceil(nt);
                        let t0 = (tid * t_chunk).min(m);
                        let t1 = (t0 + t_chunk).min(m);
                        for t in t0..t1 {
                            let xt = &x_ref[t * c.n_embd..(t + 1) * c.n_embd];
                            let xnt = unsafe {
                                std::slice::from_raw_parts_mut(
                                    xn_ptr.ptr().add(t * c.n_embd),
                                    c.n_embd,
                                )
                            };
                            rms_norm(xt, norm_w, c.rms_eps, xnt);
                            if need_ff_q8k {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        q8k_ptr.ptr().add(t * nb_q8k_embd),
                                        nb_q8k_embd,
                                    )
                                };
                                quantize_row_q8_k(xnt, dst);
                            }
                            if need_ff_q8_0 {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        q8_0_ptr.ptr().add(t * nb_q8_0_embd),
                                        nb_q8_0_embd,
                                    )
                                };
                                quantize_row_q8_0(xnt, dst);
                            }
                        }
                    });
                }
                {
                    let xs_f32: Vec<&[f32]> = (0..m)
                        .map(|t| &xn_batch[t * c.n_embd..(t + 1) * c.n_embd])
                        .collect();
                    let xs_q8k: Vec<&[BlockQ8K]> = if need_ff_q8k {
                        (0..m)
                            .map(|t| &q8k_embd[t * nb_q8k_embd..(t + 1) * nb_q8k_embd])
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let xs_q8_0: Vec<&[BlockQ8_0]> = if need_ff_q8_0 {
                        (0..m)
                            .map(|t| &q8_0_embd[t * nb_q8_0_embd..(t + 1) * nb_q8_0_embd])
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let ffn_ptr = SendMutPtr(ffn_batch.as_mut_ptr());
                    self.pool.run(|tid, nt| {
                        let (r0, r1) = row_range_aligned(c.n_ff, tid, nt);
                        let mut r = r0;
                        if let (Some(rg), Some(ru)) = (&lw.wgate.repacked, &lw.wup.repacked) {
                            let max_aligned = (rg.n_panels().min(ru.n_panels()) * 16).min(r1);
                            if r % 16 == 0 && r + 16 <= max_aligned {
                                let mut g16 = [[0.0f32; 16]; PREFILL_BATCH_SIZE];
                                let mut u16 = [[0.0f32; 16]; PREFILL_BATCH_SIZE];
                                while r + 16 <= max_aligned {
                                    rg.dot_panel16_multi(r / 16, &xs_q8k, &xs_q8_0, &mut g16[..m]);
                                    ru.dot_panel16_multi(r / 16, &xs_q8k, &xs_q8_0, &mut u16[..m]);
                                    for t in 0..m {
                                        let dst_p = unsafe { ffn_ptr.ptr().add(t * c.n_ff + r) };
                                        for i in 0..16 {
                                            let g = g16[t][i];
                                            unsafe { *dst_p.add(i) = (g / (1.0 + (-g).exp())) * u16[t][i] };
                                        }
                                    }
                                    r += 16;
                                }
                            }
                        }
                        if r < r1 {
                            let mut tmp_g = [0.0f32; PREFILL_BATCH_SIZE];
                            let mut tmp_u = [0.0f32; PREFILL_BATCH_SIZE];
                            let mut deq = Vec::new();
                            while r < r1 {
                                if (!lw.wgate.needs_q8k() && !lw.wgate.needs_q8_0())
                                    || (!lw.wup.needs_q8k() && !lw.wup.needs_q8_0())
                                {
                                    if deq.len() != c.n_embd {
                                        deq.resize(c.n_embd, 0.0);
                                    }
                                }
                                lw.wgate.dot_row_multi_vnni(
                                    raw, r, &xs_f32, &xs_q8k, &xs_q8_0, &mut deq, &mut tmp_g[..m],
                                );
                                lw.wup.dot_row_multi_vnni(
                                    raw, r, &xs_f32, &xs_q8k, &xs_q8_0, &mut deq, &mut tmp_u[..m],
                                );
                                for t in 0..m {
                                    let g = tmp_g[t];
                                    let act = (g / (1.0 + (-g).exp())) * tmp_u[t];
                                    unsafe { *ffn_ptr.ptr().add(t * c.n_ff + r) = act };
                                }
                                r += 1;
                            }
                        }
                    });
                }

                // 8. Quantize ffn_batch -> Batched W_down GEMM + residual add into x_batch
                let need_dn_q8k = lw.wdown.needs_q8k();
                let need_dn_q8_0 = lw.wdown.needs_q8_0();
                if need_dn_q8k || need_dn_q8_0 {
                    let q8k_ptr = SendMutPtr(q8k_ff.as_mut_ptr());
                    let q8_0_ptr = SendMutPtr(q8_0_ff.as_mut_ptr());
                    let f_ref = &ffn_batch[..m * c.n_ff];
                    self.pool.run(|tid, nt| {
                        let t_chunk = m.div_ceil(nt);
                        let t0 = (tid * t_chunk).min(m);
                        let t1 = (t0 + t_chunk).min(m);
                        for t in t0..t1 {
                            let ft = &f_ref[t * c.n_ff..(t + 1) * c.n_ff];
                            if need_dn_q8k {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        q8k_ptr.ptr().add(t * nb_q8k_ff),
                                        nb_q8k_ff,
                                    )
                                };
                                quantize_row_q8_k(ft, dst);
                            }
                            if need_dn_q8_0 {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        q8_0_ptr.ptr().add(t * nb_q8_0_ff),
                                        nb_q8_0_ff,
                                    )
                                };
                                quantize_row_q8_0(ft, dst);
                            }
                        }
                    });
                }
                {
                    let xs_f32: Vec<&[f32]> = (0..m)
                        .map(|t| &ffn_batch[t * c.n_ff..(t + 1) * c.n_ff])
                        .collect();
                    let xs_q8k: Vec<&[BlockQ8K]> = if need_dn_q8k {
                        (0..m)
                            .map(|t| &q8k_ff[t * nb_q8k_ff..(t + 1) * nb_q8k_ff])
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let xs_q8_0: Vec<&[BlockQ8_0]> = if need_dn_q8_0 {
                        (0..m)
                            .map(|t| &q8_0_ff[t * nb_q8_0_ff..(t + 1) * nb_q8_0_ff])
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let x_ptr = SendMutPtr(x_batch.as_mut_ptr());
                    self.pool.run(|tid, nt| {
                        let (r0, r1) = row_range_aligned(c.n_embd, tid, nt);
                        unsafe {
                            lw.wdown.eval_rows_multi_vnni(
                                raw, r0, r1, &xs_f32, &xs_q8k, &xs_q8_0, None, true,
                                x_ptr.ptr(), c.n_embd,
                            );
                        }
                    });
                }
            }

            kv.tokens_committed += m;
            offset += m;

            if offset == tokens.len() && compute_last_logits {
                let last_x = &x_batch[(m - 1) * c.n_embd..m * c.n_embd];
                let last_xn = &mut xn_batch[..c.n_embd];
                rms_norm(last_x, &self.output_norm, c.rms_eps, last_xn);
                let mut logits = vec![0.0f32; c.vocab_size];
                if let Some(ref vk_mu) = self.vulkan {
                    let mut vk = vk_mu
                        .lock()
                        .map_err(|_| "VulkanQwenBackend mutex poisoned".to_string())?;
                    vk.dispatch_logits(last_xn, &mut logits)?;
                    return Ok(logits);
                }
                let q8k_slice = &mut q8k_embd[..nb_q8k_embd];
                let q8_0_slice = &mut q8_0_embd[..nb_q8_0_embd];
                if self.out_mat.needs_q8k() {
                    quantize_row_q8_k(last_xn, q8k_slice);
                }
                if self.out_mat.needs_q8_0() {
                    quantize_row_q8_0(last_xn, q8_0_slice);
                }
                self.matvec_vnni(raw, &self.out_mat, last_xn, q8k_slice, q8_0_slice, &mut logits);
                return Ok(logits);
            }
        }

        Ok(Vec::new())
    }

    /// Prefill prompt tokens using batched multi-threaded `AVX-512 VNNI` GEMM (`B = 64`).
    pub fn prefill(&self, tokens: &[u32], kv: &mut NeuralKvBranch) -> Result<Vec<f32>, String> {
        self.forward_tokens_batched(tokens, kv, true)
    }

    /// Reference sequential token-by-token prefill (computes LM head only on the final token).
    pub fn prefill_sequential(
        &self,
        tokens: &[u32],
        kv: &mut NeuralKvBranch,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let last_idx = tokens.len() - 1;
        let mut sc = DecodeScratch::new(&self.cfg);
        for (i, &tid) in tokens.iter().enumerate() {
            self.forward_token_with_scratch(tid, kv, i == last_idx, &mut sc)?;
        }
        Ok(sc.logits)
    }

    pub fn generate_greedy(
        &self,
        initial_logits: &[f32],
        n_tokens: usize,
        eos_id: u32,
        kv: &mut NeuralKvBranch,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        self.generate_greedy_streaming(initial_logits, n_tokens, eos_id, kv, |_| {})
    }

    pub fn generate_greedy_streaming<F: FnMut(u32)>(
        &self,
        initial_logits: &[f32],
        n_tokens: usize,
        eos_id: u32,
        kv: &mut NeuralKvBranch,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let mut generated = Vec::with_capacity(n_tokens);
        let mut sc = DecodeScratch::new(&self.cfg);
        sc.logits.extend_from_slice(initial_logits);
        for step in 0..n_tokens {
            let next_tok = argmax_f32(&sc.logits);
            generated.push(next_tok);
            on_token(next_tok);
            if next_tok == eos_id || step + 1 == n_tokens {
                break;
            }
            self.forward_token_with_scratch(next_tok, kv, true, &mut sc)?;
        }
        Ok((generated, sc.logits))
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
    tail_k_f16: Vec<Vec<u16>>,
    tail_v_f16: Vec<Vec<u16>>,
    tail_tokens: Vec<usize>,
    cached_views: Vec<Vec<KvPageView>>,
    cached_f16_pages: Vec<Vec<Arc<Vec<u16>>>>,
    encode_buf: Vec<u8>,
    pub hybrid: Option<Box<crate::qwen4_full::Qwen4FullBranch>>,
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
            tail_k_f16: (0..n_layer)
                .map(|_| Vec::with_capacity(KV_PAGE_TOKENS * n_kv_embd))
                .collect(),
            tail_v_f16: (0..n_layer)
                .map(|_| Vec::with_capacity(KV_PAGE_TOKENS * n_kv_embd))
                .collect(),
            tail_tokens: vec![0; n_layer],
            cached_views: (0..n_layer).map(|_| Vec::with_capacity(64)).collect(),
            cached_f16_pages: (0..n_layer).map(|_| Vec::with_capacity(64)).collect(),
            encode_buf: Vec::with_capacity(KV_SLAB_HEADER_BYTES + KV_PAGE_TOKENS * n_kv_embd * 8),
            hybrid: None,
        }
    }

    fn append_layer_kv(&mut self, layer: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        self.tail_k[layer].extend_from_slice(k);
        self.tail_v[layer].extend_from_slice(v);
        extend_f32_as_f16(k, &mut self.tail_k_f16[layer]);
        extend_f32_as_f16(v, &mut self.tail_v_f16[layer]);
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
        encode_kv_page_slab_into(
            n_tok,
            self.n_kv_embd,
            &self.tail_k[layer],
            &self.tail_v[layer],
            &mut self.encode_buf,
        );
        let sid = self.slabs.put(SlabKind::KvPage, &self.encode_buf)?;
        let vec_mut = Arc::make_mut(&mut self.pages[layer]);
        vec_mut.push((sid, n_tok));
        self.tail_k[layer].clear();
        self.tail_v[layer].clear();
        self.tail_k_f16[layer].clear();
        self.tail_v_f16[layer].clear();
        self.tail_tokens[layer] = 0;
        Ok(())
    }

    /// Seal any partial tail KV buffers into immutable content-addressed slabs inside `SlabStore`
    /// (DDR5 hugepage + `io_uring` NVMe) so `fork()` is strictly O(1) zero-copy!
    pub fn commit_all_tails(&mut self) -> Result<(), String> {
        if let Some(ref mut hb) = self.hybrid {
            hb.commit_state()?;
        }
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
        let forked_hybrid = match self.hybrid.as_mut() {
            Some(hb) => Some(Box::new(hb.fork()?)),
            None => None,
        };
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
            tail_k_f16: (0..self.n_layer)
                .map(|_| Vec::with_capacity(KV_PAGE_TOKENS * self.n_kv_embd))
                .collect(),
            tail_v_f16: (0..self.n_layer)
                .map(|_| Vec::with_capacity(KV_PAGE_TOKENS * self.n_kv_embd))
                .collect(),
            tail_tokens: vec![0; self.n_layer],
            cached_views: self.cached_views.clone(),
            cached_f16_pages: self.cached_f16_pages.clone(),
            encode_buf: Vec::with_capacity(
                KV_SLAB_HEADER_BYTES + KV_PAGE_TOKENS * self.n_kv_embd * 8,
            ),
            hybrid: forked_hybrid,
        })
    }

    /// Release all slab references held by this branch (O(1) rollback reclamation).
    pub fn release_all(&mut self) -> Result<u64, String> {
        let mut reclaimed = 0u64;
        if let Some(mut hb) = self.hybrid.take() {
            reclaimed += hb.release_all()?;
        }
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
            self.tail_k_f16[l].clear();
            self.tail_v_f16[l].clear();
            self.tail_tokens[l] = 0;
            self.cached_views[l].clear();
            self.cached_f16_pages[l].clear();
        }
        self.tokens_committed = 0;
        Ok(reclaimed)
    }

    pub fn total_committed_slabs(&self) -> usize {
        let dense: usize = self.pages.iter().map(|p| p.len()).sum();
        let hyb: usize = self
            .hybrid
            .as_ref()
            .map(|h| h.total_committed_slabs())
            .unwrap_or(0);
        dense + hyb
    }

    /// Resolve all committed KV slabs + active tail for `layer` into zero-copy read-only
    /// `KvPageView` pointers, incrementally caching append-only `SlabStore` pointers so 15/16 of
    /// decode steps perform zero mutex acquisitions and zero `SlabId` HashMap lookups.
    fn resolve_layer_kv_pages(
        &mut self,
        layer: usize,
        raw_ptrs: &mut Vec<(*const u8, usize, usize)>,
        out_pages: &mut Vec<KvPageView>,
    ) -> Result<usize, String> {
        let n_kv_embd = self.n_kv_embd;
        let committed_len = self.pages[layer].len();
        if self.cached_views[layer].len() > committed_len {
            self.cached_views[layer].clear();
            self.cached_f16_pages[layer].clear();
        }
        let cached_len = self.cached_views[layer].len();
        if cached_len < committed_len {
            let mut cursor = self.cached_views[layer]
                .last()
                .map(|v| v.start_pos + v.n_toks)
                .unwrap_or(0);
            self.slabs
                .resolve_live_slab_ptrs(&self.pages[layer][cached_len..], raw_ptrs)?;
            self.cached_views[layer].reserve(raw_ptrs.len());
            self.cached_f16_pages[layer].reserve(raw_ptrs.len());
            for &(base, byte_len, p_toks) in raw_ptrs.iter() {
                let n_floats = p_toks * n_kv_embd;
                let hdr = if byte_len >= KV_SLAB_HEADER_BYTES + n_floats * 8 {
                    KV_SLAB_HEADER_BYTES
                } else {
                    8
                };
                debug_assert!(byte_len >= hdr + n_floats * 8);
                let k_ptr = unsafe { base.add(hdr) as *const f32 };
                let v_ptr = unsafe { base.add(hdr + n_floats * 4) as *const f32 };
                let mut f16_kv = Vec::with_capacity(n_floats * 2);
                let k_sl = unsafe { std::slice::from_raw_parts(k_ptr, n_floats) };
                let v_sl = unsafe { std::slice::from_raw_parts(v_ptr, n_floats) };
                extend_f32_as_f16(k_sl, &mut f16_kv);
                extend_f32_as_f16(v_sl, &mut f16_kv);
                let arc_f16 = Arc::new(f16_kv);
                let k_f16 = arc_f16.as_ptr();
                let v_f16 = unsafe { k_f16.add(n_floats) };
                self.cached_f16_pages[layer].push(arc_f16);
                self.cached_views[layer].push(KvPageView {
                    k_ptr,
                    v_ptr,
                    k_f16,
                    v_f16,
                    n_toks: p_toks,
                    start_pos: cursor,
                });
                cursor += p_toks;
            }
        }
        out_pages.clear();
        out_pages.extend_from_slice(&self.cached_views[layer]);
        let mut cursor = out_pages
            .last()
            .map(|v| v.start_pos + v.n_toks)
            .unwrap_or(0);
        let tail_n = self.tail_tokens[layer];
        if tail_n > 0 {
            out_pages.push(KvPageView {
                k_ptr: self.tail_k[layer].as_ptr(),
                v_ptr: self.tail_v[layer].as_ptr(),
                k_f16: self.tail_k_f16[layer].as_ptr(),
                v_f16: self.tail_v_f16[layer].as_ptr(),
                n_toks: tail_n,
                start_pos: cursor,
            });
            cursor += tail_n;
        }
        Ok(cursor)
    }
}

#[inline]
pub(crate) fn f32_to_f16_bits_pub(v: f32) -> u16 {
    f32_to_f16_bits(v)
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_m = (m >> shift) as u16;
        let round = ((m >> (shift - 1)) & 1) as u16;
        return sign | (half_m + round);
    }
    let round = ((mant >> 12) & 1) as u16;
    let res = sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16);
    res.wrapping_add(round)
}

#[inline]
fn extend_f32_as_f16(src: &[f32], dst: &mut Vec<u16>) {
    let base = dst.len();
    dst.resize(base + src.len(), 0);
    let out = &mut dst[base..];
    #[cfg(target_arch = "x86_64")]
    if has_avx512_quant() {
        unsafe { convert_f32_to_f16_avx512(src, out) };
        return;
    }
    for (o, &v) in out.iter_mut().zip(src.iter()) {
        *o = f32_to_f16_bits(v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "f16c")]
unsafe fn convert_f32_to_f16_avx512(src: &[f32], dst: &mut [u16]) {
    use core::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let v = unsafe { _mm512_loadu_ps(sp.add(i)) };
        let h = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        unsafe { _mm256_storeu_si256(dp.add(i) as *mut __m256i, h) };
        i += 16;
    }
    while i < n {
        dst[i] = f32_to_f16_bits(src[i]);
        i += 1;
    }
}

/// 64-byte KV slab header so both `K` and `V` payload pointers inside `HugepageArena` are
/// 64-byte cache-line and `AVX-512` ZMM aligned (`0` split-cache-line loads).
const KV_SLAB_HEADER_BYTES: usize = 64;

fn encode_kv_page_slab_into(
    n_tok: usize,
    n_kv_embd: usize,
    k: &[f32],
    v: &[f32],
    buf: &mut Vec<u8>,
) {
    let n_floats = n_tok * n_kv_embd;
    let total = KV_SLAB_HEADER_BYTES + n_floats * 8;
    buf.resize(total, 0);
    buf[0..4].copy_from_slice(&(n_tok as u32).to_le_bytes());
    buf[4..8].copy_from_slice(&(n_kv_embd as u32).to_le_bytes());
    buf[8..KV_SLAB_HEADER_BYTES].fill(0);
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(
            k.as_ptr() as *const u8,
            buf.as_mut_ptr().add(KV_SLAB_HEADER_BYTES),
            n_floats * 4,
        );
        std::ptr::copy_nonoverlapping(
            v.as_ptr() as *const u8,
            buf.as_mut_ptr().add(KV_SLAB_HEADER_BYTES + n_floats * 4),
            n_floats * 4,
        );
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (i, &f) in k[..n_floats].iter().enumerate() {
            let off = KV_SLAB_HEADER_BYTES + i * 4;
            buf[off..off + 4].copy_from_slice(&f.to_le_bytes());
        }
        for (i, &f) in v[..n_floats].iter().enumerate() {
            let off = KV_SLAB_HEADER_BYTES + n_floats * 4 + i * 4;
            buf[off..off + 4].copy_from_slice(&f.to_le_bytes());
        }
    }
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

/// GQA group-fused single-pass online-softmax over zero-copy `SlabStore` KV pages for one
/// `(kv_h, [p_start, p_end))` stripe. Processes all `kv_group` query heads sharing `kv_h` in a
/// single pass over each cached `(K[p], V[p])` vector with software prefetching (`_mm_prefetch`).
#[allow(clippy::too_many_arguments)]
fn gqa_group_paged_range(
    q_group: &[f32],
    pages: &[KvPageView],
    kv_h: usize,
    kv_group: usize,
    head_dim: usize,
    n_kv_embd: usize,
    p_start: usize,
    p_end: usize,
    scale: f32,
    acc_out: &mut [f32],
    m_out: &mut [f32],
    l_out: &mut [f32],
) {
    acc_out.fill(0.0);
    m_out.fill(f32::NEG_INFINITY);
    l_out.fill(0.0);
    if p_start >= p_end {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx512_quant() && head_dim % 16 == 0 && kv_group <= 8 {
        unsafe {
            match kv_group {
                1 => gqa_group_paged_range_avx512_const::<1>(
                    q_group, pages, kv_h, head_dim, n_kv_embd, p_start, p_end, scale, acc_out,
                    m_out, l_out,
                ),
                2 => gqa_group_paged_range_avx512_const::<2>(
                    q_group, pages, kv_h, head_dim, n_kv_embd, p_start, p_end, scale, acc_out,
                    m_out, l_out,
                ),
                3 => gqa_group_paged_range_avx512_const::<3>(
                    q_group, pages, kv_h, head_dim, n_kv_embd, p_start, p_end, scale, acc_out,
                    m_out, l_out,
                ),
                4 => gqa_group_paged_range_avx512_const::<4>(
                    q_group, pages, kv_h, head_dim, n_kv_embd, p_start, p_end, scale, acc_out,
                    m_out, l_out,
                ),
                5 => gqa_group_paged_range_avx512_const::<5>(
                    q_group, pages, kv_h, head_dim, n_kv_embd, p_start, p_end, scale, acc_out,
                    m_out, l_out,
                ),
                6 => gqa_group_paged_range_avx512_const::<6>(
                    q_group, pages, kv_h, head_dim, n_kv_embd, p_start, p_end, scale, acc_out,
                    m_out, l_out,
                ),
                7 => gqa_group_paged_range_avx512_const::<7>(
                    q_group, pages, kv_h, head_dim, n_kv_embd, p_start, p_end, scale, acc_out,
                    m_out, l_out,
                ),
                8 => gqa_group_paged_range_avx512_const::<8>(
                    q_group, pages, kv_h, head_dim, n_kv_embd, p_start, p_end, scale, acc_out,
                    m_out, l_out,
                ),
                _ => unreachable!(),
            }
        }
        return;
    }

    let kv_off = kv_h * head_dim;
    for page in pages {
        let pg_end = page.start_pos + page.n_toks;
        if pg_end <= p_start {
            continue;
        }
        if page.start_pos >= p_end {
            break;
        }
        let lo = p_start.saturating_sub(page.start_pos);
        let hi = (p_end - page.start_pos).min(page.n_toks);
        for local_p in lo..hi {
            let off = local_p * n_kv_embd + kv_off;
            let k_row = unsafe { std::slice::from_raw_parts(page.k_ptr.add(off), head_dim) };
            let v_row = unsafe { std::slice::from_raw_parts(page.v_ptr.add(off), head_dim) };
            for g in 0..kv_group {
                let qh = &q_group[g * head_dim..(g + 1) * head_dim];
                let s = dot_f32_slice(qh, k_row) * scale;
                let m_old = m_out[g];
                let out_g = &mut acc_out[g * head_dim..(g + 1) * head_dim];
                if s > m_old {
                    let alpha = if m_old.is_finite() { (m_old - s).exp() } else { 0.0 };
                    m_out[g] = s;
                    l_out[g] = l_out[g] * alpha + 1.0;
                    for d in 0..head_dim {
                        out_g[d] = out_g[d] * alpha + v_row[d];
                    }
                } else {
                    let w = (s - m_old).exp();
                    l_out[g] += w;
                    axpy_f32_slice(w, v_row, out_g);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn gqa_group_paged_range_avx512_const<const G: usize>(
    q_group: &[f32],
    pages: &[KvPageView],
    kv_h: usize,
    head_dim: usize,
    n_kv_embd: usize,
    p_start: usize,
    p_end: usize,
    scale: f32,
    acc_out: &mut [f32],
    m_out: &mut [f32],
    l_out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let kv_off = kv_h * head_dim;
    let q_ptr = q_group.as_ptr();
    let acc_ptr = acc_out.as_mut_ptr();
    let total_ctx = pages.last().map(|pg| pg.start_pos + pg.n_toks).unwrap_or(p_end);
    let use_f16 = total_ctx >= 256 && pages.first().is_some_and(|pg| !pg.k_f16.is_null());
    let head_bytes = if use_f16 { head_dim * 2 } else { head_dim * 4 };
    let first_pg = pages.partition_point(|pg| pg.start_pos + pg.n_toks <= p_start);

    for (rel_idx, page) in pages[first_pg..].iter().enumerate() {
        if page.start_pos >= p_end {
            break;
        }
        let pg_idx = first_pg + rel_idx;
        let lo = p_start.saturating_sub(page.start_pos);
        let hi = (p_end - page.start_pos).min(page.n_toks);
        for local_p in lo..hi {
            if local_p + 2 < hi {
                let pf_off = (local_p + 2) * n_kv_embd + kv_off;
                unsafe {
                    let (kp, vp) = if use_f16 {
                        (page.k_f16.add(pf_off) as *const i8, page.v_f16.add(pf_off) as *const i8)
                    } else {
                        (page.k_ptr.add(pf_off) as *const i8, page.v_ptr.add(pf_off) as *const i8)
                    };
                    let mut cl = 0usize;
                    while cl < head_bytes {
                        _mm_prefetch::<_MM_HINT_T0>(kp.add(cl));
                        _mm_prefetch::<_MM_HINT_T0>(vp.add(cl));
                        cl += 64;
                    }
                }
            } else if pg_idx + 1 < pages.len() && pages[pg_idx + 1].start_pos < p_end {
                let next_pg = &pages[pg_idx + 1];
                unsafe {
                    let (kp, vp) = if use_f16 {
                        (next_pg.k_f16.add(kv_off) as *const i8, next_pg.v_f16.add(kv_off) as *const i8)
                    } else {
                        (next_pg.k_ptr.add(kv_off) as *const i8, next_pg.v_ptr.add(kv_off) as *const i8)
                    };
                    let mut cl = 0usize;
                    while cl < head_bytes {
                        _mm_prefetch::<_MM_HINT_T0>(kp.add(cl));
                        _mm_prefetch::<_MM_HINT_T0>(vp.add(cl));
                        cl += 64;
                    }
                }
            }

            let off = local_p * n_kv_embd + kv_off;
            let mut dot_acc = [_mm512_setzero_ps(); G];
            if use_f16 {
                let k_h = unsafe { page.k_f16.add(off) };
                let mut d = 0usize;
                while d < head_dim {
                    let kv = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(k_h.add(d) as *const __m256i) });
                    for g in 0..G {
                        let qv = unsafe { _mm512_loadu_ps(q_ptr.add(g * head_dim + d)) };
                        dot_acc[g] = _mm512_fmadd_ps(qv, kv, dot_acc[g]);
                    }
                    d += 16;
                }
            } else {
                let k_p = unsafe { page.k_ptr.add(off) };
                let mut d = 0usize;
                while d < head_dim {
                    let kv = unsafe { _mm512_loadu_ps(k_p.add(d)) };
                    for g in 0..G {
                        let qv = unsafe { _mm512_loadu_ps(q_ptr.add(g * head_dim + d)) };
                        dot_acc[g] = _mm512_fmadd_ps(qv, kv, dot_acc[g]);
                    }
                    d += 16;
                }
            }

            let mut va = [_mm512_setzero_ps(); G];
            let mut vw = [_mm512_setzero_ps(); G];
            let mut any_rescaled = false;
            let mut any_nonzero = false;
            for g in 0..G {
                let s = _mm512_reduce_add_ps(dot_acc[g]) * scale;
                let m_old = m_out[g];
                if s > m_old {
                    let a = if m_old.is_finite() {
                        expf_inline_ulp1(m_old - s)
                    } else {
                        0.0
                    };
                    m_out[g] = s;
                    l_out[g] = l_out[g] * a + 1.0;
                    va[g] = _mm512_set1_ps(a);
                    vw[g] = _mm512_set1_ps(1.0);
                    any_rescaled = true;
                    any_nonzero = true;
                } else {
                    let w = expf_inline_ulp1(s - m_old);
                    l_out[g] += w;
                    va[g] = _mm512_set1_ps(1.0);
                    vw[g] = _mm512_set1_ps(w);
                    if w != 0.0 {
                        any_nonzero = true;
                    }
                }
            }
            if !any_nonzero {
                continue;
            }

            if use_f16 {
                let v_h = unsafe { page.v_f16.add(off) };
                let mut d = 0usize;
                if any_rescaled {
                    while d < head_dim {
                        let vv = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(v_h.add(d) as *const __m256i) });
                        for g in 0..G {
                            let ap = unsafe { acc_ptr.add(g * head_dim + d) };
                            let cur = unsafe { _mm512_loadu_ps(ap) };
                            let scaled = _mm512_mul_ps(cur, va[g]);
                            unsafe { _mm512_storeu_ps(ap, _mm512_fmadd_ps(vw[g], vv, scaled)) };
                        }
                        d += 16;
                    }
                } else {
                    while d < head_dim {
                        let vv = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(v_h.add(d) as *const __m256i) });
                        for g in 0..G {
                            let ap = unsafe { acc_ptr.add(g * head_dim + d) };
                            let cur = unsafe { _mm512_loadu_ps(ap) };
                            unsafe { _mm512_storeu_ps(ap, _mm512_fmadd_ps(vw[g], vv, cur)) };
                        }
                        d += 16;
                    }
                }
            } else {
                let v_p = unsafe { page.v_ptr.add(off) };
                let mut d = 0usize;
                if any_rescaled {
                    while d < head_dim {
                        let vv = unsafe { _mm512_loadu_ps(v_p.add(d)) };
                        for g in 0..G {
                            let ap = unsafe { acc_ptr.add(g * head_dim + d) };
                            let cur = unsafe { _mm512_loadu_ps(ap) };
                            let scaled = _mm512_mul_ps(cur, va[g]);
                            unsafe { _mm512_storeu_ps(ap, _mm512_fmadd_ps(vw[g], vv, scaled)) };
                        }
                        d += 16;
                    }
                } else {
                    while d < head_dim {
                        let vv = unsafe { _mm512_loadu_ps(v_p.add(d)) };
                        for g in 0..G {
                            let ap = unsafe { acc_ptr.add(g * head_dim + d) };
                            let cur = unsafe { _mm512_loadu_ps(ap) };
                            unsafe { _mm512_storeu_ps(ap, _mm512_fmadd_ps(vw[g], vv, cur)) };
                        }
                        d += 16;
                    }
                }
            }
        }
    }
}

/// Exact online-softmax merge across `n_stripes` partial `(m, l, acc)` attention stripes.
fn merge_gqa_stripes(
    stripe_acc: &[f32],
    stripe_m: &[f32],
    stripe_l: &[f32],
    n_stripes: usize,
    n_head: usize,
    head_dim: usize,
    attn_out: &mut [f32],
) {
    for h in 0..n_head {
        let mut m_max = f32::NEG_INFINITY;
        for s in 0..n_stripes {
            let ms = stripe_m[s * n_head + h];
            if ms > m_max {
                m_max = ms;
            }
        }
        let mut l_tot = 0.0f32;
        let mut scales = [0.0f32; MAX_GQA_STRIPES];
        for s in 0..n_stripes {
            let ls = stripe_l[s * n_head + h];
            if ls > 0.0 {
                let w = (stripe_m[s * n_head + h] - m_max).exp();
                scales[s] = w;
                l_tot += ls * w;
            }
        }
        let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };
        let out_h = &mut attn_out[h * head_dim..(h + 1) * head_dim];
        out_h.fill(0.0);
        for s in 0..n_stripes {
            let w = scales[s] * inv_l;
            if w != 0.0 {
                let base = (s * n_head + h) * head_dim;
                axpy_f32_slice(w, &stripe_acc[base..base + head_dim], out_h);
            }
        }
    }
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

    #[test]
    fn qwen3_per_head_qk_rmsnorm_exact() {
        let n_head = 4usize;
        let head_dim = 8usize;
        let eps = 1e-6f32;
        let weight: Vec<f32> = (0..head_dim).map(|i| 0.5 + 0.1 * (i as f32)).collect();
        let mut q: Vec<f32> = (0..n_head * head_dim)
            .map(|i| ((i as f32) - 12.5) * 0.25)
            .collect();
        let orig = q.clone();
        apply_per_head_rms_norm(&mut q, n_head, head_dim, &weight, eps);

        // Verify each head independently normalized against its own RMS, not global RMS
        for h in 0..n_head {
            let src = &orig[h * head_dim..(h + 1) * head_dim];
            let got = &q[h * head_dim..(h + 1) * head_dim];
            let mut expected = vec![0.0f32; head_dim];
            rms_norm(src, &weight, eps, &mut expected);
            for j in 0..head_dim {
                assert!(
                    (got[j] - expected[j]).abs() < 1e-6,
                    "head {h} dim {j}: got={} expected={}",
                    got[j],
                    expected[j]
                );
            }
        }
    }

    #[test]
    fn mixed_quant_matrix_and_matmul_pool_parity() {
        use crate::quant_k::{
            Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
        };
        const N_ROWS: usize = 64;
        const N_COLS: usize = 256;
        const M: usize = 11;

        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let f16_half = 0x3800u16.to_le_bytes(); // 0.5f16
        let f16_qtr = 0x3400u16.to_le_bytes();  // 0.25f16

        let xs: Vec<Vec<f32>> = (0..M)
            .map(|_| {
                (0..N_COLS)
                    .map(|_| ((next_u64() % 2001) as f32 - 1000.0) * 0.002)
                    .collect()
            })
            .collect();
        let xs_q8k: Vec<Vec<BlockQ8K>> = xs
            .iter()
            .map(|x| {
                let mut q = vec![BlockQ8K::default(); N_COLS / QK_K];
                quantize_row_q8_k(x, &mut q);
                q
            })
            .collect();
        let xs_q8_0: Vec<Vec<BlockQ8_0>> = xs
            .iter()
            .map(|x| {
                let mut q = vec![BlockQ8_0::default(); N_COLS / 32];
                quantize_row_q8_0(x, &mut q);
                q
            })
            .collect();
        let xs_f32_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let xs_q8k_refs: Vec<&[BlockQ8K]> = xs_q8k.iter().map(|v| v.as_slice()).collect();
        let xs_q8_0_refs: Vec<&[BlockQ8_0]> = xs_q8_0.iter().map(|v| v.as_slice()).collect();

        let cases: &[(GgmlType, usize)] = &[
            (GgmlType::Q4K, Q4_K_BLOCK_BYTES),
            (GgmlType::Q5K, Q5_K_BLOCK_BYTES),
            (GgmlType::Q6K, Q6_K_BLOCK_BYTES),
            (GgmlType::Q8_0, (N_COLS / 32) * 34),
            (GgmlType::F32, N_COLS * 4),
        ];

        let pool = CpuMatmulPool::new(4);
        for &(ty, row_bytes) in cases {
            let mut raw = vec![0u8; N_ROWS * row_bytes];
            for r in 0..N_ROWS {
                let row = &mut raw[r * row_bytes..(r + 1) * row_bytes];
                match ty {
                    GgmlType::Q4K | GgmlType::Q5K => {
                        row[0..2].copy_from_slice(&f16_half);
                        row[2..4].copy_from_slice(&f16_qtr);
                        for b in &mut row[4..] {
                            *b = (next_u64() & 0xFF) as u8;
                        }
                    }
                    GgmlType::Q6K => {
                        for b in &mut row[..208] {
                            *b = (next_u64() & 0xFF) as u8;
                        }
                        row[208..210].copy_from_slice(&f16_qtr);
                    }
                    GgmlType::Q8_0 => {
                        for b in 0..(N_COLS / 32) {
                            let blk = &mut row[b * 34..(b + 1) * 34];
                            blk[0..2].copy_from_slice(&f16_qtr);
                            for byte in &mut blk[2..34] {
                                *byte = (next_u64() & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::F32 => {
                        for c in 0..N_COLS {
                            let v = ((next_u64() % 2001) as f32 - 1000.0) * 0.001;
                            row[c * 4..c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
            }

            let mut mat = QuantMatrix {
                ggml_type: ty,
                off: 0,
                len: raw.len(),
                n_rows: N_ROWS,
                n_cols: N_COLS,
                row_bytes,
                repacked: None,
            };
            if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
                && has_avx512_vnni()
            {
                let rep_bytes = mat.repack_parallel(&raw, &pool);
                assert!(rep_bytes > 0, "{ty:?} expected non-zero repacked bytes");
            }

            // Compute multi-token batched outputs across CpuMatmulPool (exercising 16-row repacked path!)
            let mut out_mt = vec![0.0f32; M * N_ROWS];
            let out_ptr = SendMutPtr(out_mt.as_mut_ptr());
            pool.run(|tid, nt| {
                let (r0, r1) = row_range_aligned(N_ROWS, tid, nt);
                unsafe {
                    mat.eval_rows_multi_vnni(
                        &raw,
                        r0,
                        r1,
                        &xs_f32_refs,
                        &xs_q8k_refs,
                        &xs_q8_0_refs,
                        None,
                        false,
                        out_ptr.ptr(),
                        N_ROWS,
                    );
                }
            });

            // Also verify single-token repacked eval_rows_single_vnni parity against unpacked dot_row_vnni
            let mut out_s1_repacked = vec![0.0f32; N_ROWS];
            unsafe {
                mat.eval_rows_single_vnni(
                    &raw,
                    0,
                    N_ROWS,
                    &xs[0],
                    &xs_q8k[0],
                    &xs_q8_0[0],
                    None,
                    out_s1_repacked.as_mut_ptr(),
                );
            }

            // Verify exact parity with single-token VNNI and dequantized FP32 reference
            let mut deq_row = vec![0.0f32; N_COLS];
            for r in 0..N_ROWS {
                mat.dequant_row(&raw, r, &mut deq_row).unwrap();
                let s1_ref = mat.dot_row_vnni(&raw, r, &xs[0], &xs_q8k[0], &xs_q8_0[0]);
                let tol_s1 = 1e-3f32.max(s1_ref.abs() * 1e-5);
                assert!(
                    (out_s1_repacked[r] - s1_ref).abs() <= tol_s1,
                    "{ty:?} repacked single vs unpacked r={r}: {} vs {}",
                    out_s1_repacked[r],
                    s1_ref
                );
                for t in 0..M {
                    let got_mt = out_mt[t * N_ROWS + r];
                    let got_s1 = mat.dot_row_vnni(&raw, r, &xs[t], &xs_q8k[t], &xs_q8_0[t]);
                    let tol_mt = 1e-3f32.max(got_s1.abs() * 1e-5);
                    assert!(
                        (got_mt - got_s1).abs() <= tol_mt,
                        "{ty:?} r={r} t={t}: mt={got_mt} s1={got_s1}"
                    );
                    let fp_ref = dot_f32_slice(&deq_row, &xs[t]);
                    let wn = deq_row.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let xn = xs[t].iter().map(|v| v * v).sum::<f32>().sqrt();
                    let nerr = (got_mt - fp_ref).abs() / (wn * xn).max(1e-6);
                    assert!(
                        nerr < 5e-3,
                        "{ty:?} r={r} t={t}: vnni={got_mt} fp_ref={fp_ref} nerr={nerr}"
                    );
                }
            }
        }
    }

    #[test]
    fn repacked_vs_unrepacked_and_batched_vs_sequential_forward_parity() {
        use crate::quant_k::Q4_K_BLOCK_BYTES;

        // Build a valid minimal in-memory GGUF v3 Qwen2 model (2 layers, n_embd=256, n_ff=256, vocab=64)
        // with mixed Q4_K, Q6_K, and Q8_0 tensors so CI tests full forward-pass repacked parity offline!
        let n_embd = 256usize;
        let n_ff = 256usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let head_dim = 64usize;
        let n_kv = n_head_kv * head_dim; // 128
        let vocab = 64usize;
        let n_layer = 2usize;

        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut rng = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        let make_f32_vec = |n: usize, val: f32| -> Vec<u8> {
            let mut b = Vec::with_capacity(n * 4);
            for _ in 0..n {
                b.extend_from_slice(&val.to_le_bytes());
            }
            b
        };
        let f16_small = 0x2400u16.to_le_bytes(); // 2^-6 = 0.015625
        let f16_tiny = 0x2000u16.to_le_bytes();  // 2^-7 = 0.0078125
        let mut make_quant = |ty: GgmlType, rows: usize, cols: usize| -> Vec<u8> {
            let rb = row_byte_stride(ty, cols).unwrap();
            let mut buf = vec![0u8; rows * rb];
            for r in 0..rows {
                let row = &mut buf[r * rb..(r + 1) * rb];
                match ty {
                    GgmlType::Q4K => {
                        row[0..2].copy_from_slice(&f16_small);
                        row[2..4].copy_from_slice(&f16_tiny);
                        for byte in &mut row[4..Q4_K_BLOCK_BYTES] {
                            *byte = (rng() & 0x3F) as u8;
                        }
                    }
                    GgmlType::Q6K => {
                        for byte in &mut row[..192] {
                            *byte = (rng() & 0xFF) as u8;
                        }
                        for byte in &mut row[192..208] {
                            *byte = (((rng() % 17) as i8) - 8) as u8;
                        }
                        row[208..210].copy_from_slice(&f16_tiny);
                    }
                    GgmlType::Q8_0 => {
                        for b in 0..(cols / 32) {
                            let blk = &mut row[b * 34..(b + 1) * 34];
                            blk[0..2].copy_from_slice(&f16_tiny);
                            for byte in &mut blk[2..34] {
                                *byte = (((rng() % 33) as i8) - 16) as u8;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            buf
        };

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        tensors.push(("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], GgmlType::Q4K, make_quant(GgmlType::Q4K, vocab, n_embd)));
        tensors.push(("output.weight".into(), vec![n_embd as u64, vocab as u64], GgmlType::Q6K, make_quant(GgmlType::Q6K, vocab, n_embd)));
        tensors.push(("output_norm.weight".into(), vec![n_embd as u64], GgmlType::F32, make_f32_vec(n_embd, 1.0)));
        for l in 0..n_layer {
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![n_embd as u64], GgmlType::F32, make_f32_vec(n_embd, 1.0)));
            tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![n_embd as u64], GgmlType::F32, make_f32_vec(n_embd, 1.0)));
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![n_embd as u64, n_embd as u64], GgmlType::Q4K, make_quant(GgmlType::Q4K, n_embd, n_embd)));
            tensors.push((format!("blk.{l}.attn_k.weight"), vec![n_embd as u64, n_kv as u64], GgmlType::Q8_0, make_quant(GgmlType::Q8_0, n_kv, n_embd)));
            tensors.push((format!("blk.{l}.attn_v.weight"), vec![n_embd as u64, n_kv as u64], GgmlType::Q6K, make_quant(GgmlType::Q6K, n_kv, n_embd)));
            tensors.push((format!("blk.{l}.attn_output.weight"), vec![n_embd as u64, n_embd as u64], GgmlType::Q4K, make_quant(GgmlType::Q4K, n_embd, n_embd)));
            tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], GgmlType::Q4K, make_quant(GgmlType::Q4K, n_ff, n_embd)));
            tensors.push((format!("blk.{l}.ffn_up.weight"), vec![n_embd as u64, n_ff as u64], GgmlType::Q8_0, make_quant(GgmlType::Q8_0, n_ff, n_embd)));
            tensors.push((format!("blk.{l}.ffn_down.weight"), vec![n_ff as u64, n_embd as u64], GgmlType::Q6K, make_quant(GgmlType::Q6K, n_embd, n_ff)));
        }

        // Serialize GGUF v3 file to a temp path
        let mut bytes = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let n_kv_meta = 8u64;
        bytes.extend_from_slice(&n_kv_meta.to_le_bytes());

        // Metadata entries (type 8 = String, type 4 = U32, type 6 = F32)
        push_str(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut bytes, "qwen2");
        for (k, v) in [
            ("qwen2.block_count", n_layer as u32),
            ("qwen2.embedding_length", n_embd as u32),
            ("qwen2.feed_forward_length", n_ff as u32),
            ("qwen2.attention.head_count", n_head as u32),
            ("qwen2.attention.head_count_kv", n_head_kv as u32),
        ] {
            push_str(&mut bytes, k);
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        push_str(&mut bytes, "qwen2.rope.freq_base");
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&1_000_000.0f32.to_le_bytes());
        push_str(&mut bytes, "qwen2.attention.layer_norm_rms_epsilon");
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&1e-6f32.to_le_bytes());

        // Tensor infos (32-byte aligned offsets)
        let mut data_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, ty, data) in &tensors {
            data_off = (data_off + 31) & !31;
            offsets.push(data_off);
            push_str(&mut bytes, name);
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                bytes.extend_from_slice(&d.to_le_bytes());
            }
            bytes.extend_from_slice(&(*ty as u32).to_le_bytes());
            bytes.extend_from_slice(&data_off.to_le_bytes());
            data_off += data.len() as u64;
        }
        // Align start of tensor data section to 32 bytes
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        let data_base = bytes.len();
        for (idx, (_, _, _, data)) in tensors.iter().enumerate() {
            let target_len = data_base + offsets[idx] as usize;
            bytes.resize(target_len, 0);
            bytes.extend_from_slice(data);
        }

        let tmp = std::env::temp_dir().join(format!("crucible-v29-synth-{}.gguf", std::process::id()));
        fs::write(&tmp, &bytes).unwrap();
        let gguf = Arc::new(GgufFile::open(&tmp).unwrap());

        let m_rep = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), 4, true).unwrap();
        let m_raw = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), 4, false).unwrap();
        if has_avx512_vnni() {
            assert!(m_rep.repack_bytes > 0, "expected repacked panels");
        }
        assert_eq!(m_raw.repack_bytes, 0);

        let prompt: Vec<u32> = (0..19u32).map(|i| (i * 7 + 3) % (vocab as u32)).collect();
        let slabs1 = Arc::new(SlabStore::new(4 * 1024 * 1024, None).unwrap());
        let slabs2 = Arc::new(SlabStore::new(4 * 1024 * 1024, None).unwrap());
        let slabs3 = Arc::new(SlabStore::new(4 * 1024 * 1024, None).unwrap());
        let mut kv_rep = NeuralKvBranch::new(slabs1, n_layer, n_kv);
        let mut kv_raw = NeuralKvBranch::new(slabs2, n_layer, n_kv);
        let mut kv_seq = NeuralKvBranch::new(slabs3, n_layer, n_kv);

        let log_rep = m_rep.prefill(&prompt, &mut kv_rep).unwrap();
        let log_raw = m_raw.prefill(&prompt, &mut kv_raw).unwrap();
        let log_seq = m_rep.prefill_sequential(&prompt, &mut kv_seq).unwrap();

        assert_eq!(argmax_f32(&log_rep), argmax_f32(&log_raw));
        assert_eq!(argmax_f32(&log_rep), argmax_f32(&log_seq));
        let max_rep_vs_raw = log_rep.iter().zip(&log_raw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_bat_vs_seq = log_rep.iter().zip(&log_seq).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_rep_vs_raw < 1e-3, "repacked vs raw forward diff={max_rep_vs_raw:.3e}");
        assert!(max_bat_vs_seq < 1e-3, "batched vs seq forward diff={max_bat_vs_seq:.3e}");

        // Verify 3 greedy decode steps match between repacked and un-repacked
        let (toks_rep, _) = m_rep.generate_greedy(&log_rep, 3, u32::MAX, &mut kv_rep).unwrap();
        let (toks_raw, _) = m_raw.generate_greedy(&log_raw, 3, u32::MAX, &mut kv_raw).unwrap();
        assert_eq!(toks_rep, toks_raw);

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn cpu_gqa_group_fused_striped_matches_scalar_reference() {
        let n_head = 12usize;
        let n_head_kv = 2usize;
        let kv_group = n_head / n_head_kv;
        let head_dim = 128usize;
        let n_kv_embd = n_head_kv * head_dim;
        let total_t = 97usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut s = 0xCAFE_BABE_1234_5678u64;
        let mut next_f = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s % 2001) as f32) - 1000.0) * 0.002
        };

        let q: Vec<f32> = (0..n_head * head_dim).map(|_| next_f()).collect();
        let k_all: Vec<f32> = (0..total_t * n_kv_embd).map(|_| next_f()).collect();
        let v_all: Vec<f32> = (0..total_t * n_kv_embd).map(|_| next_f()).collect();

        // Store into real NeuralKvBranch (multiple 16-tok slabs + partial tail)
        let slabs = Arc::new(SlabStore::new(4 * 1024 * 1024, None).unwrap());
        let mut kv = NeuralKvBranch::new(slabs, 1, n_kv_embd);
        for p in 0..total_t {
            kv.append_layer_kv(
                0,
                &k_all[p * n_kv_embd..(p + 1) * n_kv_embd],
                &v_all[p * n_kv_embd..(p + 1) * n_kv_embd],
            )
            .unwrap();
        }
        let mut raw_ptrs = Vec::new();
        let mut pages = Vec::new();
        let got_t = kv.resolve_layer_kv_pages(0, &mut raw_ptrs, &mut pages).unwrap();
        assert_eq!(got_t, total_t);
        assert_eq!(pages.len(), 7); // 6 committed 16-tok slabs + 1 tail token

        // Scalar 2-pass reference
        let mut ref_out = vec![0.0f32; n_head * head_dim];
        for h in 0..n_head {
            let kv_h = h / kv_group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut scores = vec![0.0f32; total_t];
            let mut mx = f32::NEG_INFINITY;
            for p in 0..total_t {
                let kb = p * n_kv_embd + kv_h * head_dim;
                let sc: f32 = qh.iter().zip(&k_all[kb..kb + head_dim]).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores[p] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let sum_e: f32 = scores.iter_mut().map(|v| { *v = (*v - mx).exp(); *v }).sum();
            let out_h = &mut ref_out[h * head_dim..(h + 1) * head_dim];
            for p in 0..total_t {
                let w = scores[p] / sum_e;
                let vb = p * n_kv_embd + kv_h * head_dim;
                for d in 0..head_dim {
                    out_h[d] += w * v_all[vb + d];
                }
            }
        }

        // Striped 8-stripe group-fused zero-copy paged GQA
        let n_stripes = 8usize;
        let mut stripe_acc = vec![0.0f32; n_stripes * n_head * head_dim];
        let mut stripe_m = vec![f32::NEG_INFINITY; n_stripes * n_head];
        let mut stripe_l = vec![0.0f32; n_stripes * n_head];
        for kv_h in 0..n_head_kv {
            let h0 = kv_h * kv_group;
            for st in 0..n_stripes {
                let p0 = (st * total_t) / n_stripes;
                let p1 = ((st + 1) * total_t) / n_stripes;
                let acc_b = (st * n_head + h0) * head_dim;
                let m_b = st * n_head + h0;
                gqa_group_paged_range(
                    &q[h0 * head_dim..(h0 + kv_group) * head_dim],
                    &pages,
                    kv_h,
                    kv_group,
                    head_dim,
                    n_kv_embd,
                    p0,
                    p1,
                    scale,
                    &mut stripe_acc[acc_b..acc_b + kv_group * head_dim],
                    &mut stripe_m[m_b..m_b + kv_group],
                    &mut stripe_l[m_b..m_b + kv_group],
                );
            }
        }
        let mut fast_out = vec![0.0f32; n_head * head_dim];
        merge_gqa_stripes(&stripe_acc, &stripe_m, &stripe_l, n_stripes, n_head, head_dim, &mut fast_out);

        let max_diff = ref_out.iter().zip(&fast_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "striped GQA max_diff={max_diff:.3e}");
    }
}
