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

use crucible_trajectories::json::{parse_json, Json};

use crate::gguf::{GgmlType, GgufFile, GgufValue, QwenBpeTokenizer};
use crate::quant_k::{
    dequant_row_ggml, dot_bf16_f32, dot_f16_f32_scalar, dot_f32_bytes, dot_f32_slice,
    dot_ggml_row_multi, dot_q4_k_q8_k, dot_q4_k_q8_k_multi, dot_q5_0_f32_scalar, dot_q5_1_q8_0,
    dot_q5_1_q8_0_multi, dot_q5_k_q8_k, dot_q5_k_q8_k_multi, dot_q6_k_q8_k, dot_q6_k_q8_k_multi,
    dot_q8_0_q8_0, dot_q8_0_q8_0_multi, gemv_ggml, gemv_ggml_scalar, has_avx512_quant,
    quantize_row_q8_0, quantize_row_q8_k, row_byte_stride, BlockQ8K, BlockQ8_0, QK_K,
};
use crate::sha256::{digest_to_hex, sha256_bytes};
use crate::slab::{SlabId, SlabKind, SlabStore};

pub const KV_PAGE_TOKENS: usize = 16;
pub const PREFILL_BATCH_SIZE: usize = 64;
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

#[inline]
fn axpy_f32_bytes(w: f32, v_bytes: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_quant() {
            unsafe { axpy_f32_bytes_avx512(w, v_bytes, out) };
            return;
        }
    }
    for (j, o) in out.iter_mut().enumerate() {
        let off = j * 4;
        let vv = f32::from_le_bytes([
            v_bytes[off],
            v_bytes[off + 1],
            v_bytes[off + 2],
            v_bytes[off + 3],
        ]);
        *o += w * vv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512dq", enable = "fma")]
unsafe fn axpy_f32_bytes_avx512(w: f32, v_bytes: &[u8], out: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = out.len();
    let vw = _mm512_set1_ps(w);
    let vp = v_bytes.as_ptr() as *const f32;
    let op = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let ov = unsafe { _mm512_loadu_ps(op.add(i)) };
        let vv = unsafe { _mm512_loadu_ps(vp.add(i)) };
        unsafe { _mm512_storeu_ps(op.add(i), _mm512_fmadd_ps(vw, vv, ov)) };
        i += 16;
    }
    while i < n {
        let off = i * 4;
        let vv = f32::from_le_bytes([
            v_bytes[off],
            v_bytes[off + 1],
            v_bytes[off + 2],
            v_bytes[off + 3],
        ]);
        out[i] += w * vv;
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

struct PoolInner {
    n_threads: usize,
    epoch: AtomicU64,
    done: AtomicUsize,
    parked: AtomicUsize,
    shutdown: AtomicBool,
    job_fn: UnsafeCell<Option<fn(usize, usize, *const ())>>,
    job_ctx: UnsafeCell<*const ()>,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

unsafe impl Send for PoolInner {}
unsafe impl Sync for PoolInner {}

/// Persistent spin-then-park thread pool for low-latency CPU GEMV and batched GEMM.
/// Eliminates per-matmul `std::thread::scope` spawn/join overhead while parking cleanly
/// at 0% CPU between inference calls.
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
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job_fn: UnsafeCell::new(None),
            job_ctx: UnsafeCell::new(std::ptr::null()),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let shared = Arc::clone(&inner);
            workers.push(thread::spawn(move || {
                let mut seen_epoch = 0u64;
                loop {
                    // Brief hot spin between back-to-back layer matmuls (~150 us)
                    let mut cur_epoch = shared.epoch.load(Ordering::Acquire);
                    if cur_epoch == seen_epoch {
                        for _ in 0..20_000 {
                            std::hint::spin_loop();
                            cur_epoch = shared.epoch.load(Ordering::Acquire);
                            if cur_epoch != seen_epoch || shared.shutdown.load(Ordering::Acquire) {
                                break;
                            }
                        }
                    }
                    if shared.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    if cur_epoch == seen_epoch {
                        shared.parked.fetch_add(1, Ordering::SeqCst);
                        let mut guard = shared.park_mu.lock().unwrap();
                        loop {
                            cur_epoch = shared.epoch.load(Ordering::SeqCst);
                            if cur_epoch != seen_epoch || shared.shutdown.load(Ordering::SeqCst) {
                                break;
                            }
                            guard = shared.park_cv.wait(guard).unwrap();
                        }
                        drop(guard);
                        shared.parked.fetch_sub(1, Ordering::SeqCst);
                        if shared.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                    }
                    seen_epoch = cur_epoch;
                    let f = unsafe { (*shared.job_fn.get()).unwrap() };
                    let ctx = unsafe { *shared.job_ctx.get() };
                    f(tid, shared.n_threads, ctx);
                    shared.done.fetch_add(1, Ordering::Release);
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

    /// Execute `f(tid, n_threads)` across all `n_threads` (main thread is `tid = 0`).
    #[inline]
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        let n_threads = self.inner.n_threads;
        if n_threads <= 1 {
            f(0, 1);
            return;
        }
        fn trampoline<F: Fn(usize, usize) + Sync>(tid: usize, n: usize, ctx: *const ()) {
            let func = unsafe { &*(ctx as *const F) };
            func(tid, n);
        }
        let _guard = self.dispatch_mu.lock().unwrap();
        let n_workers = n_threads - 1;
        unsafe {
            *self.inner.job_fn.get() = Some(trampoline::<F>);
            *self.inner.job_ctx.get() = (&f as *const F) as *const ();
        }
        self.inner.done.store(0, Ordering::Relaxed);
        self.inner.epoch.fetch_add(1, Ordering::SeqCst);
        if self.inner.parked.load(Ordering::SeqCst) > 0 {
            let _p = self.inner.park_mu.lock().unwrap();
            self.inner.park_cv.notify_all();
        }
        // Main thread runs slice 0
        f(0, n_threads);
        while self.inner.done.load(Ordering::Acquire) < n_workers {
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

/// Zero-copy view of a 2D weight matrix `[n_rows, n_cols]` inside an `mmap`-backed GGUF file.
#[derive(Debug, Clone, Copy)]
pub struct QuantMatrix {
    pub ggml_type: GgmlType,
    pub off: usize,
    pub len: usize,
    pub n_rows: usize,
    pub n_cols: usize,
    pub row_bytes: usize,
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
        })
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
}

#[inline]
fn row_range_aligned(total_rows: usize, tid: usize, n_threads: usize) -> (usize, usize) {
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

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wq: QuantMatrix,
    wk: QuantMatrix,
    wv: QuantMatrix,
    wo: QuantMatrix,
    wgate: QuantMatrix,
    wup: QuantMatrix,
    wdown: QuantMatrix,
}

/// Zero-copy `mmap`-backed `Qwen2.5` / `Qwen3` multi-quant (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q5_1`/`BF16`/`F16`/`F32`)
/// neural model with persistent spin-then-park `AVX-512 VNNI` thread pool.
pub struct QwenModel {
    pub gguf: Arc<GgufFile>,
    pub cfg: QwenConfig,
    pub threads: usize,
    pool: CpuMatmulPool,
    embd: QuantMatrix,
    out_mat: QuantMatrix,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
}

impl QwenModel {
    pub fn from_gguf(gguf: Arc<GgufFile>, threads: usize) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or("missing general.architecture")?
            .to_string();
        if arch != "qwen2" && arch != "qwen3" {
            return Err(format!(
                "QwenModel expects architecture 'qwen2' or 'qwen3', got '{arch}'"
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
        let out_mat = if gguf.tensors.contains_key("output.weight") {
            QuantMatrix::from_gguf(&gguf, "output.weight", vocab_size, n_embd)?
        } else {
            embd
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

        Ok(Self {
            gguf,
            cfg,
            threads,
            pool,
            embd,
            out_mat,
            output_norm,
            layers,
        })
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
        let mat = self.layers[0].wgate;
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
        mat: QuantMatrix,
        x_f32: &[f32],
        x_q8k: &[BlockQ8K],
        x_q8_0: &[BlockQ8_0],
        out: &mut [f32],
    ) {
        let n_rows = mat.n_rows;
        if self.pool.num_threads() <= 1 || n_rows < 128 {
            for r in 0..n_rows {
                out[r] = mat.dot_row_vnni(raw, r, x_f32, x_q8k, x_q8_0);
            }
            return;
        }
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        self.pool.run(|tid, nt| {
            let (r0, r1) = row_range_aligned(n_rows, tid, nt);
            let p = out_ptr.ptr();
            for r in r0..r1 {
                unsafe {
                    *p.add(r) = mat.dot_row_vnni(raw, r, x_f32, x_q8k, x_q8_0);
                }
            }
        });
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
        let raw = self.gguf.raw_bytes();
        let c = &self.cfg;
        if (token_id as usize) >= c.vocab_size {
            return Err(format!("token_id {token_id} >= vocab_size {}", c.vocab_size));
        }

        let pos = kv.tokens_committed;
        let mut x = vec![0.0f32; c.n_embd];
        self.embd.dequant_row(raw, token_id as usize, &mut x)?;

        let mut xn = vec![0.0f32; c.n_embd];
        let mut q = vec![0.0f32; c.n_q_embd];
        let mut k = vec![0.0f32; c.n_kv_embd];
        let mut v = vec![0.0f32; c.n_kv_embd];
        let mut attn_out = vec![0.0f32; c.n_q_embd];
        let mut proj = vec![0.0f32; c.n_embd];
        let mut ffn_hidden = vec![0.0f32; c.n_ff];
        let mut scores = vec![0.0f32; pos + 1];

        let mut q8k_embd = if c.n_embd % QK_K == 0 {
            vec![BlockQ8K::default(); c.n_embd / QK_K]
        } else {
            Vec::new()
        };
        let mut q8_0_embd = if c.n_embd % 32 == 0 {
            vec![BlockQ8_0::default(); c.n_embd / 32]
        } else {
            Vec::new()
        };
        let mut q8k_q = if c.n_q_embd % QK_K == 0 {
            vec![BlockQ8K::default(); c.n_q_embd / QK_K]
        } else {
            Vec::new()
        };
        let mut q8_0_q = if c.n_q_embd % 32 == 0 {
            vec![BlockQ8_0::default(); c.n_q_embd / 32]
        } else {
            Vec::new()
        };
        let mut q8k_ff = if c.n_ff % QK_K == 0 {
            vec![BlockQ8K::default(); c.n_ff / QK_K]
        } else {
            Vec::new()
        };
        let mut q8_0_ff = if c.n_ff % 32 == 0 {
            vec![BlockQ8_0::default(); c.n_ff / 32]
        } else {
            Vec::new()
        };

        let kv_group = c.n_head / c.n_head_kv;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();

        for l in 0..c.n_layer {
            let lw = &self.layers[l];
            rms_norm(&x, &lw.attn_norm, c.rms_eps, &mut xn);

            // Quantize xn ONCE for Q, K, and V
            if lw.wq.needs_q8k() || lw.wk.needs_q8k() || lw.wv.needs_q8k() {
                quantize_row_q8_k(&xn, &mut q8k_embd);
            }
            if lw.wq.needs_q8_0() || lw.wk.needs_q8_0() || lw.wv.needs_q8_0() {
                quantize_row_q8_0(&xn, &mut q8_0_embd);
            }

            // Fused single-barrier Q + K + V projection
            let total_qkv = c.n_q_embd + 2 * c.n_kv_embd;
            let q_ptr = SendMutPtr(q.as_mut_ptr());
            let k_ptr = SendMutPtr(k.as_mut_ptr());
            let v_ptr = SendMutPtr(v.as_mut_ptr());
            let q_bias = lw.q_bias.as_deref();
            let k_bias = lw.k_bias.as_deref();
            let v_bias = lw.v_bias.as_deref();
            self.pool.run(|tid, nt| {
                let (r0, r1) = row_range_aligned(total_qkv, tid, nt);
                for g_r in r0..r1 {
                    if g_r < c.n_q_embd {
                        let r = g_r;
                        let mut val = lw.wq.dot_row_vnni(raw, r, &xn, &q8k_embd, &q8_0_embd);
                        if let Some(b) = q_bias {
                            val += b[r];
                        }
                        unsafe { *q_ptr.ptr().add(r) = val };
                    } else if g_r < c.n_q_embd + c.n_kv_embd {
                        let r = g_r - c.n_q_embd;
                        let mut val = lw.wk.dot_row_vnni(raw, r, &xn, &q8k_embd, &q8_0_embd);
                        if let Some(b) = k_bias {
                            val += b[r];
                        }
                        unsafe { *k_ptr.ptr().add(r) = val };
                    } else {
                        let r = g_r - c.n_q_embd - c.n_kv_embd;
                        let mut val = lw.wv.dot_row_vnni(raw, r, &xn, &q8k_embd, &q8_0_embd);
                        if let Some(b) = v_bias {
                            val += b[r];
                        }
                        unsafe { *v_ptr.ptr().add(r) = val };
                    }
                }
            });

            // Optional Qwen3 per-head Q/K RMSNorm before RoPE
            if let Some(ref qn) = lw.q_norm {
                apply_per_head_rms_norm(&mut q, c.n_head, c.head_dim, qn, c.rms_eps);
            }
            if let Some(ref kn) = lw.k_norm {
                apply_per_head_rms_norm(&mut k, c.n_head_kv, c.head_dim, kn, c.rms_eps);
            }

            apply_rope_neox(&mut q, c.n_head, c.head_dim, pos, c.rope_freq_base);
            apply_rope_neox(&mut k, c.n_head_kv, c.head_dim, pos, c.rope_freq_base);

            kv.append_layer_kv(l, &k, &v)?;

            attn_out.fill(0.0);
            kv.compute_layer_gqa_causal(
                l,
                &q,
                pos + 1,
                c.n_head,
                kv_group,
                c.head_dim,
                scale,
                &mut scores,
                &mut attn_out,
            )?;

            if lw.wo.needs_q8k() {
                quantize_row_q8_k(&attn_out, &mut q8k_q);
            }
            if lw.wo.needs_q8_0() {
                quantize_row_q8_0(&attn_out, &mut q8_0_q);
            }
            self.matvec_vnni(raw, lw.wo, &attn_out, &q8k_q, &q8_0_q, &mut proj);
            for i in 0..c.n_embd {
                x[i] += proj[i];
            }

            // Fused SwiGLU FFN: quantize xn ONCE, run wgate + wup + silu in a single barrier!
            rms_norm(&x, &lw.ffn_norm, c.rms_eps, &mut xn);
            if lw.wgate.needs_q8k() || lw.wup.needs_q8k() {
                quantize_row_q8_k(&xn, &mut q8k_embd);
            }
            if lw.wgate.needs_q8_0() || lw.wup.needs_q8_0() {
                quantize_row_q8_0(&xn, &mut q8_0_embd);
            }
            let ffn_ptr = SendMutPtr(ffn_hidden.as_mut_ptr());
            self.pool.run(|tid, nt| {
                let (r0, r1) = row_range_aligned(c.n_ff, tid, nt);
                let p = ffn_ptr.ptr();
                for r in r0..r1 {
                    let g = lw.wgate.dot_row_vnni(raw, r, &xn, &q8k_embd, &q8_0_embd);
                    let u = lw.wup.dot_row_vnni(raw, r, &xn, &q8k_embd, &q8_0_embd);
                    unsafe {
                        *p.add(r) = (g / (1.0 + (-g).exp())) * u;
                    }
                }
            });

            if lw.wdown.needs_q8k() {
                quantize_row_q8_k(&ffn_hidden, &mut q8k_ff);
            }
            if lw.wdown.needs_q8_0() {
                quantize_row_q8_0(&ffn_hidden, &mut q8_0_ff);
            }
            self.matvec_vnni(raw, lw.wdown, &ffn_hidden, &q8k_ff, &q8_0_ff, &mut proj);
            for i in 0..c.n_embd {
                x[i] += proj[i];
            }
        }

        kv.tokens_committed += 1;

        if !compute_logits {
            return Ok(Vec::new());
        }

        rms_norm(&x, &self.output_norm, c.rms_eps, &mut xn);
        if self.out_mat.needs_q8k() {
            quantize_row_q8_k(&xn, &mut q8k_embd);
        }
        if self.out_mat.needs_q8_0() {
            quantize_row_q8_0(&xn, &mut q8_0_embd);
        }
        let mut logits = vec![0.0f32; c.vocab_size];
        self.matvec_vnni(raw, self.out_mat, &xn, &q8k_embd, &q8_0_embd, &mut logits);
        Ok(logits)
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
        if tokens.len() == 1 {
            return self.forward_token_ex(tokens[0], kv, compute_last_logits);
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

        let mut layer_k_flat: Vec<f32> = Vec::new();
        let mut layer_v_flat: Vec<f32> = Vec::new();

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

            let total_seq_len = pos0 + m;
            if layer_k_flat.len() < total_seq_len * c.n_kv_embd {
                layer_k_flat.resize(total_seq_len * c.n_kv_embd, 0.0);
                layer_v_flat.resize(total_seq_len * c.n_kv_embd, 0.0);
            }

            for l in 0..c.n_layer {
                let lw = &self.layers[l];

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
                        let mut tmp = [0.0f32; PREFILL_BATCH_SIZE];
                        let mut deq = Vec::new();
                        for g_r in r0..r1 {
                            if g_r < c.n_q_embd {
                                let r = g_r;
                                if !lw.wq.needs_q8k() && !lw.wq.needs_q8_0() && deq.len() != c.n_embd {
                                    deq.resize(c.n_embd, 0.0);
                                }
                                lw.wq.dot_row_multi_vnni(
                                    raw,
                                    r,
                                    &xs_f32,
                                    &xs_q8k,
                                    &xs_q8_0,
                                    &mut deq,
                                    &mut tmp[..m],
                                );
                                let b = q_bias.map_or(0.0, |v| v[r]);
                                for t in 0..m {
                                    unsafe { *q_ptr.ptr().add(t * c.n_q_embd + r) = tmp[t] + b };
                                }
                            } else if g_r < c.n_q_embd + c.n_kv_embd {
                                let r = g_r - c.n_q_embd;
                                if !lw.wk.needs_q8k() && !lw.wk.needs_q8_0() && deq.len() != c.n_embd {
                                    deq.resize(c.n_embd, 0.0);
                                }
                                lw.wk.dot_row_multi_vnni(
                                    raw,
                                    r,
                                    &xs_f32,
                                    &xs_q8k,
                                    &xs_q8_0,
                                    &mut deq,
                                    &mut tmp[..m],
                                );
                                let b = k_bias.map_or(0.0, |v| v[r]);
                                for t in 0..m {
                                    unsafe { *k_ptr.ptr().add(t * c.n_kv_embd + r) = tmp[t] + b };
                                }
                            } else {
                                let r = g_r - c.n_q_embd - c.n_kv_embd;
                                if !lw.wv.needs_q8k() && !lw.wv.needs_q8_0() && deq.len() != c.n_embd {
                                    deq.resize(c.n_embd, 0.0);
                                }
                                lw.wv.dot_row_multi_vnni(
                                    raw,
                                    r,
                                    &xs_f32,
                                    &xs_q8k,
                                    &xs_q8_0,
                                    &mut deq,
                                    &mut tmp[..m],
                                );
                                let b = v_bias.map_or(0.0, |v| v[r]);
                                for t in 0..m {
                                    unsafe { *v_ptr.ptr().add(t * c.n_kv_embd + r) = tmp[t] + b };
                                }
                            }
                        }
                    });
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

                // 5. Materialize contiguous lock-free K/V view for layer l and run parallel causal GQA
                kv.copy_layer_kv_flat(
                    l,
                    &mut layer_k_flat[..total_seq_len * c.n_kv_embd],
                    &mut layer_v_flat[..total_seq_len * c.n_kv_embd],
                )?;
                {
                    let attn_ptr = SendMutPtr(attn_batch.as_mut_ptr());
                    let q_ref = &q_batch[..m * c.n_q_embd];
                    let k_flat = &layer_k_flat[..total_seq_len * c.n_kv_embd];
                    let v_flat = &layer_v_flat[..total_seq_len * c.n_kv_embd];
                    let total_jobs = m * c.n_head;
                    self.pool.run(|tid, nt| {
                        let job_chunk = total_jobs.div_ceil(nt);
                        let j0 = (tid * job_chunk).min(total_jobs);
                        let j1 = (j0 + job_chunk).min(total_jobs);
                        let mut scores = vec![0.0f32; total_seq_len];
                        for job in j0..j1 {
                            let t = job / c.n_head;
                            let h = job % c.n_head;
                            let kv_h = h / kv_group;
                            let causal_len = pos0 + t + 1;
                            let qh = &q_ref[t * c.n_q_embd + h * c.head_dim
                                ..t * c.n_q_embd + (h + 1) * c.head_dim];
                            let mut mx = f32::NEG_INFINITY;
                            for p in 0..causal_len {
                                let kb = p * c.n_kv_embd + kv_h * c.head_dim;
                                let sc = dot_f32_slice(qh, &k_flat[kb..kb + c.head_dim]) * scale;
                                scores[p] = sc;
                                if sc > mx {
                                    mx = sc;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for sc in &mut scores[..causal_len] {
                                let e = (*sc - mx).exp();
                                *sc = e;
                                sum_e += e;
                            }
                            let inv_sum = 1.0f32 / sum_e;
                            let out_h = unsafe {
                                std::slice::from_raw_parts_mut(
                                    attn_ptr.ptr().add(t * c.n_q_embd + h * c.head_dim),
                                    c.head_dim,
                                )
                            };
                            out_h.fill(0.0);
                            for p in 0..causal_len {
                                let w = scores[p] * inv_sum;
                                let vb = p * c.n_kv_embd + kv_h * c.head_dim;
                                axpy_f32_slice(w, &v_flat[vb..vb + c.head_dim], out_h);
                            }
                        }
                    });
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
                        let mut tmp = [0.0f32; PREFILL_BATCH_SIZE];
                        let mut deq = if !need_wo_q8k && !need_wo_q8_0 {
                            vec![0.0f32; c.n_q_embd]
                        } else {
                            Vec::new()
                        };
                        for r in r0..r1 {
                            lw.wo.dot_row_multi_vnni(
                                raw,
                                r,
                                &xs_f32,
                                &xs_q8k,
                                &xs_q8_0,
                                &mut deq,
                                &mut tmp[..m],
                            );
                            for t in 0..m {
                                unsafe { *x_ptr.ptr().add(t * c.n_embd + r) += tmp[t] };
                            }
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
                        let mut tmp_g = [0.0f32; PREFILL_BATCH_SIZE];
                        let mut tmp_u = [0.0f32; PREFILL_BATCH_SIZE];
                        let mut deq = Vec::new();
                        for r in r0..r1 {
                            if (!lw.wgate.needs_q8k() && !lw.wgate.needs_q8_0())
                                || (!lw.wup.needs_q8k() && !lw.wup.needs_q8_0())
                            {
                                if deq.len() != c.n_embd {
                                    deq.resize(c.n_embd, 0.0);
                                }
                            }
                            lw.wgate.dot_row_multi_vnni(
                                raw,
                                r,
                                &xs_f32,
                                &xs_q8k,
                                &xs_q8_0,
                                &mut deq,
                                &mut tmp_g[..m],
                            );
                            lw.wup.dot_row_multi_vnni(
                                raw,
                                r,
                                &xs_f32,
                                &xs_q8k,
                                &xs_q8_0,
                                &mut deq,
                                &mut tmp_u[..m],
                            );
                            for t in 0..m {
                                let g = tmp_g[t];
                                let act = (g / (1.0 + (-g).exp())) * tmp_u[t];
                                unsafe { *ffn_ptr.ptr().add(t * c.n_ff + r) = act };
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
                        let mut tmp = [0.0f32; PREFILL_BATCH_SIZE];
                        let mut deq = if !need_dn_q8k && !need_dn_q8_0 {
                            vec![0.0f32; c.n_ff]
                        } else {
                            Vec::new()
                        };
                        for r in r0..r1 {
                            lw.wdown.dot_row_multi_vnni(
                                raw,
                                r,
                                &xs_f32,
                                &xs_q8k,
                                &xs_q8_0,
                                &mut deq,
                                &mut tmp[..m],
                            );
                            for t in 0..m {
                                unsafe { *x_ptr.ptr().add(t * c.n_embd + r) += tmp[t] };
                            }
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
                let q8k_slice = &mut q8k_embd[..nb_q8k_embd];
                let q8_0_slice = &mut q8_0_embd[..nb_q8_0_embd];
                if self.out_mat.needs_q8k() {
                    quantize_row_q8_k(last_xn, q8k_slice);
                }
                if self.out_mat.needs_q8_0() {
                    quantize_row_q8_0(last_xn, q8_0_slice);
                }
                let mut logits = vec![0.0f32; c.vocab_size];
                self.matvec_vnni(raw, self.out_mat, last_xn, q8k_slice, q8_0_slice, &mut logits);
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
        let mut last_logits = Vec::new();
        for (i, &tid) in tokens.iter().enumerate() {
            last_logits = self.forward_token_ex(tid, kv, i == last_idx)?;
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
        let mut cur_logits = initial_logits.to_vec();
        for step in 0..n_tokens {
            let next_tok = argmax_f32(&cur_logits);
            generated.push(next_tok);
            on_token(next_tok);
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

    /// Copy all K and V vectors for `layer` (committed slabs + active tail) into flat contiguous
    /// buffers so batched causal GQA can run lock-free across all CPU threads.
    fn copy_layer_kv_flat(
        &self,
        layer: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<usize, String> {
        let n_kv_embd = self.n_kv_embd;
        let mut cursor = 0usize;
        for &(sid, p_toks) in self.pages[layer].iter() {
            let n_floats = p_toks * n_kv_embd;
            let dst_off = cursor * n_kv_embd;
            self.slabs.with_slab_bytes(sid, |bytes| {
                let k_bytes = &bytes[8..8 + n_floats * 4];
                let v_bytes = &bytes[8 + n_floats * 4..8 + n_floats * 8];
                for i in 0..n_floats {
                    let o = i * 4;
                    k_out[dst_off + i] = f32::from_le_bytes([
                        k_bytes[o],
                        k_bytes[o + 1],
                        k_bytes[o + 2],
                        k_bytes[o + 3],
                    ]);
                    v_out[dst_off + i] = f32::from_le_bytes([
                        v_bytes[o],
                        v_bytes[o + 1],
                        v_bytes[o + 2],
                        v_bytes[o + 3],
                    ]);
                }
            })?;
            cursor += p_toks;
        }
        let tail_n = self.tail_tokens[layer];
        if tail_n > 0 {
            let n_floats = tail_n * n_kv_embd;
            let dst_off = cursor * n_kv_embd;
            k_out[dst_off..dst_off + n_floats].copy_from_slice(&self.tail_k[layer][..n_floats]);
            v_out[dst_off..dst_off + n_floats].copy_from_slice(&self.tail_v[layer][..n_floats]);
            cursor += tail_n;
        }
        Ok(cursor)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_layer_gqa_causal(
        &self,
        layer: usize,
        q: &[f32],
        max_len: usize,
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

            // 1. Score committed immutable slabs directly from DDR5 hugepages (AVX-512 FMA!)
            for &(sid, p_toks) in self.pages[layer].iter() {
                if pos_cursor >= max_len {
                    break;
                }
                let take = p_toks.min(max_len - pos_cursor);
                self.slabs.with_slab_bytes(sid, |bytes| {
                    let k_base = 8; // header = [n_tok: u32, n_kv_embd: u32]
                    for t in 0..take {
                        let off = k_base + (t * n_kv_embd + kv_h * head_dim) * 4;
                        let dot = dot_f32_bytes(&bytes[off..off + head_dim * 4], qh);
                        scores[pos_cursor + t] = dot * scale;
                    }
                })?;
                pos_cursor += take;
            }
            // 2. Score active tail tokens
            let tail_take = tail_n.min(max_len.saturating_sub(pos_cursor));
            for t in 0..tail_take {
                let base = t * n_kv_embd + kv_h * head_dim;
                let kh = &self.tail_k[layer][base..base + head_dim];
                scores[pos_cursor + t] = dot_f32_slice(qh, kh) * scale;
            }
            let total_t = pos_cursor + tail_take;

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

            // Weighted sum over V slabs + active tail (AVX-512 FMA!)
            let out_h = &mut attn_out[h * head_dim..(h + 1) * head_dim];
            let mut v_cursor = 0usize;
            for &(sid, p_toks) in self.pages[layer].iter() {
                if v_cursor >= total_t {
                    break;
                }
                let take = p_toks.min(total_t - v_cursor);
                self.slabs.with_slab_bytes(sid, |bytes| {
                    let v_base = 8 + p_toks * n_kv_embd * 4;
                    for t in 0..take {
                        let w = scores[v_cursor + t];
                        let off = v_base + (t * n_kv_embd + kv_h * head_dim) * 4;
                        axpy_f32_bytes(w, &bytes[off..off + head_dim * 4], out_h);
                    }
                })?;
                v_cursor += take;
            }
            let tail_v_take = tail_n.min(total_t.saturating_sub(v_cursor));
            for t in 0..tail_v_take {
                let w = scores[v_cursor + t];
                let base = t * n_kv_embd + kv_h * head_dim;
                let vh = &self.tail_v[layer][base..base + head_dim];
                axpy_f32_slice(w, vh, out_h);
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

            let mat = QuantMatrix {
                ggml_type: ty,
                off: 0,
                len: raw.len(),
                n_rows: N_ROWS,
                n_cols: N_COLS,
                row_bytes,
            };

            // Compute multi-token batched outputs across CpuMatmulPool
            let mut out_mt = vec![0.0f32; M * N_ROWS];
            let out_ptr = SendMutPtr(out_mt.as_mut_ptr());
            pool.run(|tid, nt| {
                let (r0, r1) = row_range_aligned(N_ROWS, tid, nt);
                let mut tmp = [0.0f32; M];
                let mut deq = vec![0.0f32; N_COLS];
                for r in r0..r1 {
                    mat.dot_row_multi_vnni(
                        &raw,
                        r,
                        &xs_f32_refs,
                        &xs_q8k_refs,
                        &xs_q8_0_refs,
                        &mut deq,
                        &mut tmp,
                    );
                    for t in 0..M {
                        unsafe { *out_ptr.ptr().add(t * N_ROWS + r) = tmp[t] };
                    }
                }
            });

            // Verify exact parity with single-token VNNI and dequantized FP32 reference
            let mut deq_row = vec![0.0f32; N_COLS];
            for r in 0..N_ROWS {
                mat.dequant_row(&raw, r, &mut deq_row).unwrap();
                for t in 0..M {
                    let got_mt = out_mt[t * N_ROWS + r];
                    let got_s1 = mat.dot_row_vnni(&raw, r, &xs[t], &xs_q8k[t], &xs_q8_0[t]);
                    assert!(
                        (got_mt - got_s1).abs() < 1e-4,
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
}
