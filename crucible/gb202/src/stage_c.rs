//! Horizon 2 Stage C (`V7`) bare-metal Blackwell `GB202` (`sm_120`) primitive suite,
//! `>= 16 MiB` bulk Copy Engine DMA throughput benchmark on `2 MiB` `GMMU` V3 large pages,
//! and composed 4-prefill + 4-decode Hybrid-SSM + Paged-Attention + Sparse-MoE + LoRA block.
//!
//! Zero hardcoded expected output hashes live anywhere in this crate: every standalone
//! primitive and every composed-block output (`final_hidden`, `ssm_state`, `kv_pages`,
//! `router_expert_ids`) is checked live against an honest CPU FP64 reference, and its
//! live `FNV-1a-64` digest is emitted for bit-exact Plane C (`0000:01:00.0`) parity audit.

use core::ptr::write_volatile;
use core::sync::atomic::{fence, Ordering};

use crate::bindings_595_99_02::QmdV05_00;
use crate::bundle::{FwBundleView, SassKernelDesc, StageCKernel, STAGE_C_KERNEL_COUNT};
use crate::channel::GpfifoChannel;
use crate::gb202::DmaArena;
use crate::gmmu::{GmmuAperture, GmmuV3Space};
use crate::limb::{
    HybridStateSnapshot, KvPageHandle, KvPageTableHandle, LimbError, MmioBus, SsmStateHandle,
};
use crate::rm::RmClient;
use crate::stage_b::{build_qmd_v05, fnv1a64, invalidate_tlb, write_cb0};

// ---------------------------------------------------------------------------
// Stage C Dimensions & Bulk DMA Constants (match plane_c_parity.py 1:1)
// ---------------------------------------------------------------------------
pub const BULK_DMA_BYTES: usize = 16 * 1024 * 1024; // 16 MiB (8 x 2 MiB large pages)
const PAGE_2M: usize = 2 * 1024 * 1024;

pub const MAT_M: usize = 16;
pub const MAT_N: usize = 64;
pub const MAT_K: usize = 128;
pub const BLOCK_K: usize = 32;
pub const LORA_RANK: usize = 8;
pub const LORA_SCALE: f32 = 0.25;

pub const DIM: usize = 128;
pub const N_HEADS: usize = 4;
pub const HEAD_DIM: usize = 32;
pub const STATE_DIM: usize = 16;
pub const D_FF: usize = 64;
pub const N_EXPERTS: usize = 16;
pub const TOP_K: usize = 4;
pub const KV_PAGE_TOKENS: usize = 4;
pub const PREFILL_TOKENS: usize = 4;
pub const DECODE_TOKENS: usize = 4;
pub const TOTAL_TOKENS: usize = PREFILL_TOKENS + DECODE_TOKENS; // 8 (crosses 2 VRAM KV pages)
pub const RMS_EPS: f32 = 1e-5;

const SSM_STATE_ELEMS: usize = N_HEADS * STATE_DIM * HEAD_DIM; // 2048 f32 = 8 KiB
const KV_PAGE_ELEMS: usize = 2 * KV_PAGE_TOKENS * DIM; // 1024 f32 = 4 KiB per page

// ---------------------------------------------------------------------------
// Stage C GPU Virtual Address Map (cleanly disjoint from Stage B's 0x1_0000_0000)
// ---------------------------------------------------------------------------
const VA_C_BULK_SRC: u64 = 0x0000_0002_0000_0000; // 16 MiB, 2 MiB-aligned
const VA_C_BULK_VRAM: u64 = 0x0000_0002_0200_0000; // 16 MiB, 2 MiB-aligned
const VA_C_BULK_DST: u64 = 0x0000_0002_0400_0000; // 16 MiB, 2 MiB-aligned

const VA_C_CODE_BASE: u64 = 0x0000_0002_1000_0000; // 8 x 64 KiB slots
const VA_C_CODE_STRIDE: u64 = 0x0001_0000;

const VA_C_QMD_BASE: u64 = 0x0000_0002_1100_0000; // 128 x 512 B = 64 KiB
const VA_C_CB_BASE: u64 = 0x0000_0002_1101_0000; // 80 x 4 KiB = 320 KiB
const QMD_SLOTS: usize = 128;
const CB_SLOTS: usize = 80;
const QMD_STRIDE: usize = 512;

// Persistent VRAM state addresses (Horizon 3 CoW Hybrid State Tree handles)
const VRAM_BULK_OFFSET: u64 = 0x0020_0000; // +2 MiB (2 MiB-aligned)
const VRAM_SSM_STATE_OFFSET: u64 = 0x0120_0000; // +18 MiB (8 KiB)
const VRAM_KV_PAGE0_OFFSET: u64 = 0x0121_0000; // +18 MiB + 64 KiB (4 KiB)
const VRAM_KV_PAGE1_OFFSET: u64 = 0x0122_0000; // +18 MiB + 128 KiB (4 KiB)

const VA_C_STATE_SSM: u64 = 0x0000_0002_1200_0000;
const VA_C_STATE_KV0: u64 = 0x0000_0002_1201_0000;
const VA_C_STATE_KV1: u64 = 0x0000_0002_1202_0000;

const VA_C_DATA_BASE: u64 = 0x0000_0002_2000_0000;

/// Per-primitive standalone verification metrics.
#[derive(Debug, Clone, Copy)]
pub struct PrimitiveMetrics {
    pub gpu_fnv1a64: u64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
    pub elapsed_us: u64,
    pub passed: bool,
}

impl PrimitiveMetrics {
    pub const fn empty() -> Self {
        Self {
            gpu_fnv1a64: 0,
            max_abs_err: 0.0,
            rel_l2_err: 0.0,
            elapsed_us: 0,
            passed: false,
        }
    }
}

/// Complete structured Stage C (`V7`) execution telemetry.
#[derive(Debug, Clone, Copy)]
pub struct StageCReport {
    pub last_stage: &'static str,
    pub error: Option<LimbError>,
    // Bulk Copy Engine DMA benchmark on 2 MiB GMMU V3 large pages
    pub bulk_dma_bytes: usize,
    pub gmmu_2m_pages: usize,
    pub bulk_src_fnv1a64: u64,
    pub bulk_dst_fnv1a64: u64,
    pub bulk_bit_exact: bool,
    pub bulk_h2d_ns: u64,
    pub bulk_d2h_ns: u64,
    pub bulk_h2d_mb_s: u32,
    pub bulk_d2h_mb_s: u32,
    // Standalone sm_120 primitives
    pub rmsnorm_rope: PrimitiveMetrics,
    pub bf16_mma_lora: PrimitiveMetrics,
    pub fp8_e4m3: PrimitiveMetrics,
    pub q4_0_lora: PrimitiveMetrics,
    // Composed 4-prefill + 4-decode Hybrid Block
    pub prefill_tokens: u32,
    pub decode_tokens: u32,
    pub hybrid_total_us: u64,
    pub final_hidden_fnv1a64: u64,
    pub final_hidden_max_abs_err: f64,
    pub final_hidden_rel_l2_err: f64,
    pub ssm_state_fnv1a64: u64,
    pub ssm_state_max_abs_err: f64,
    pub ssm_state_rel_l2_err: f64,
    pub kv_pages_fnv1a64: u64,
    pub kv_page0_fnv1a64: u64,
    pub kv_page1_fnv1a64: u64,
    pub kv_pages_max_abs_err: f64,
    pub kv_pages_rel_l2_err: f64,
    pub router_expert_ids: [[u32; TOP_K]; TOTAL_TOKENS],
    pub router_exact_match: bool,
    pub hybrid_state: HybridStateSnapshot,
    pub arena_bytes_used: usize,
    pub diag_rc_except: u32,
    pub diag_rc_addr: u64,
}

impl StageCReport {
    pub const fn empty() -> Self {
        Self {
            last_stage: "unstarted",
            error: None,
            bulk_dma_bytes: BULK_DMA_BYTES,
            gmmu_2m_pages: 0,
            bulk_src_fnv1a64: 0,
            bulk_dst_fnv1a64: 0,
            bulk_bit_exact: false,
            bulk_h2d_ns: 0,
            bulk_d2h_ns: 0,
            bulk_h2d_mb_s: 0,
            bulk_d2h_mb_s: 0,
            rmsnorm_rope: PrimitiveMetrics::empty(),
            bf16_mma_lora: PrimitiveMetrics::empty(),
            fp8_e4m3: PrimitiveMetrics::empty(),
            q4_0_lora: PrimitiveMetrics::empty(),
            prefill_tokens: PREFILL_TOKENS as u32,
            decode_tokens: DECODE_TOKENS as u32,
            hybrid_total_us: 0,
            final_hidden_fnv1a64: 0,
            final_hidden_max_abs_err: 0.0,
            final_hidden_rel_l2_err: 0.0,
            ssm_state_fnv1a64: 0,
            ssm_state_max_abs_err: 0.0,
            ssm_state_rel_l2_err: 0.0,
            kv_pages_fnv1a64: 0,
            kv_page0_fnv1a64: 0,
            kv_page1_fnv1a64: 0,
            kv_pages_max_abs_err: 0.0,
            kv_pages_rel_l2_err: 0.0,
            router_expert_ids: [[0; TOP_K]; TOTAL_TOKENS],
            router_exact_match: false,
            hybrid_state: HybridStateSnapshot::empty(),
            arena_bytes_used: 0,
            diag_rc_except: 0,
            diag_rc_addr: 0,
        }
    }

    pub const fn all_passed(&self) -> bool {
        self.error.is_none()
            && self.bulk_dma_bytes >= BULK_DMA_BYTES
            && self.gmmu_2m_pages >= 24
            && self.bulk_bit_exact
            && self.bulk_h2d_ns > 0
            && self.bulk_d2h_ns > 0
            && self.rmsnorm_rope.passed
            && self.bf16_mma_lora.passed
            && self.fp8_e4m3.passed
            && self.q4_0_lora.passed
            && self.router_exact_match
            && self.final_hidden_rel_l2_err < 1e-4
            && self.ssm_state_rel_l2_err < 1e-4
            && self.kv_pages_rel_l2_err < 1e-4
            && self.hybrid_state.tokens_committed == TOTAL_TOKENS as u32
            && self.hybrid_state.kv_pages.num_pages == 2
            && self.hybrid_state.ssm_state.vram_phys != 0
    }
}

// ---------------------------------------------------------------------------
// Pure `no_std` IEEE-754 f64 Math Helpers (verified against std in unit tests)
// ---------------------------------------------------------------------------
#[inline]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[inline]
pub fn floor_f64(x: f64) -> f64 {
    let i = x as i64;
    let f = i as f64;
    if f > x {
        (i - 1) as f64
    } else {
        f
    }
}

pub fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = f64::from_bits((x.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..7 {
        y = 0.5 * (y + x / y);
    }
    y
}

pub fn exp_f64(x: f64) -> f64 {
    const LN2: f64 = core::f64::consts::LN_2;
    const INV_LN2: f64 = core::f64::consts::LOG2_E;
    if x > 709.0 {
        return f64::INFINITY;
    }
    if x < -709.0 {
        return 0.0;
    }
    let kf = floor_f64(x * INV_LN2 + 0.5);
    let k = kf as i32;
    let r = x - kf * LN2;
    // 14-term Taylor series for exp(r), |r| <= 0.347 -> error < 1e-16
    let mut term = 1.0f64;
    let mut sum = 1.0f64;
    let mut n = 1;
    while n <= 14 {
        term *= r / (n as f64);
        sum += term;
        n += 1;
    }
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    sum * scale
}

pub fn sincos_f64(x: f64) -> (f64, f64) {
    const PI: f64 = core::f64::consts::PI;
    const TWO_PI: f64 = 2.0 * PI;
    const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
    let k = floor_f64((x + PI) / TWO_PI);
    let mut r = x - k * TWO_PI; // in [-pi, pi]
    let mut cos_sign = 1.0f64;
    if r > HALF_PI {
        r = PI - r;
        cos_sign = -1.0;
    } else if r < -HALF_PI {
        r = -PI - r;
        cos_sign = -1.0;
    }
    // Now r in [-pi/2, pi/2]
    let r2 = r * r;
    // sin(r) = r * (1 - r^2/6 + r^4/120 - ...)
    let mut s_term = r;
    let mut s_sum = r;
    let mut c_term = 1.0f64;
    let mut c_sum = 1.0f64;
    let mut n = 1;
    while n <= 11 {
        let d_sin = ((2 * n) * (2 * n + 1)) as f64;
        s_term *= -r2 / d_sin;
        s_sum += s_term;
        let d_cos = ((2 * n - 1) * (2 * n)) as f64;
        c_term *= -r2 / d_cos;
        c_sum += c_term;
        n += 1;
    }
    (s_sum, cos_sign * c_sum)
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Quantization Helpers (bit-exact with plane_c_parity.py)
// ---------------------------------------------------------------------------
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_f32(&mut self, scale: f64) -> f32 {
        let raw = (self.next_u64() % 255) as i32 - 127;
        ((raw as f64) * (scale / 128.0f64)) as f32
    }
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

#[inline]
pub fn bf16_to_f64(h: u16) -> f64 {
    f32::from_bits((h as u32) << 16) as f64
}

pub fn e4m3_to_f64(byte: u8) -> f64 {
    let sign = if (byte & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((byte >> 3) & 0xF) as i32;
    let mant = (byte & 0x7) as f64;
    if exp == 0xF && (byte & 0x7) == 0x7 {
        return f64::NAN;
    }
    if exp == 0 {
        sign * (mant / 8.0) * (1.0 / 64.0)
    } else {
        let pow2 = f64::from_bits(((exp - 7 + 1023) as u64) << 52);
        sign * (1.0 + mant / 8.0) * pow2
    }
}

pub fn build_e4m3_lut() -> [f64; 256] {
    let mut lut = [0.0f64; 256];
    let mut b = 0usize;
    while b < 256 {
        lut[b] = e4m3_to_f64(b as u8);
        b += 1;
    }
    lut
}

pub fn f64_to_e4m3(mut v: f64, lut: &[f64; 256]) -> u8 {
    if v > 448.0 {
        v = 448.0;
    } else if v < -448.0 {
        v = -448.0;
    }
    let mut best_b = 0u8;
    let mut best_err = 1e30f64;
    let mut b = 0usize;
    while b < 256 {
        if (b & 0x7F) != 0x7F {
            let err = abs_f64(lut[b] - v);
            if err < best_err {
                best_err = err;
                best_b = b as u8;
            }
        }
        b += 1;
    }
    best_b
}

pub fn fill_f32_vec(seed: u64, dst: &mut [f32], scale: f64) {
    let mut rng = XorShift64::new(seed);
    for slot in dst.iter_mut() {
        *slot = rng.next_f32(scale);
    }
}

pub fn fill_gamma_vec(seed: u64, dst: &mut [f32], scale: f64) {
    let mut rng = XorShift64::new(seed);
    for slot in dst.iter_mut() {
        *slot = (1.0f64 + rng.next_f32(scale) as f64) as f32;
    }
}

pub fn fill_bf16_vec(seed: u64, dst: &mut [u16], scale: f64) {
    let mut rng = XorShift64::new(seed);
    for slot in dst.iter_mut() {
        *slot = f32_to_bf16(rng.next_f32(scale));
    }
}

pub fn fill_rope_tables(max_seq: usize, head_dim: usize, cos_tab: &mut [f32], sin_tab: &mut [f32]) {
    let half = head_dim / 2;
    // 10000^(-2/32) = 10000^(-1/16) = 10^(-1/4) = 1 / sqrt(sqrt(10))
    let inv_step = 1.0f64 / sqrt_f64(sqrt_f64(10.0f64));
    for pos in 0..max_seq {
        let mut freq = 1.0f64;
        for i in 0..half {
            let ang = (pos as f64) * freq;
            let (s, c) = sincos_f64(ang);
            cos_tab[pos * half + i] = c as f32;
            sin_tab[pos * half + i] = s as f32;
            freq *= inv_step;
        }
    }
}

pub fn fill_fp8_blocks(
    seed: u64,
    n: usize,
    k: usize,
    scale: f64,
    fp8_out: &mut [u8],
    scales_out: &mut [f32],
    lut: &[f64; 256],
) {
    let mut rng = XorShift64::new(seed);
    let num_blocks = k / BLOCK_K;
    let mut blk_vals = [0.0f32; BLOCK_K];
    for row in 0..n {
        for blk in 0..num_blocks {
            let mut m_abs = 0.0f64;
            for i in 0..BLOCK_K {
                let v = rng.next_f32(scale);
                blk_vals[i] = v;
                let av = abs_f64(v as f64);
                if av > m_abs {
                    m_abs = av;
                }
            }
            let sc = (if m_abs > 1e-6 { m_abs / 240.0 } else { 1.0 }) as f32;
            scales_out[row * num_blocks + blk] = sc;
            let base = row * k + blk * BLOCK_K;
            for i in 0..BLOCK_K {
                fp8_out[base + i] = f64_to_e4m3((blk_vals[i] as f64) / (sc as f64), lut);
            }
        }
    }
}

pub fn fill_q4_0_blocks(
    seed: u64,
    n: usize,
    k: usize,
    scale: f64,
    nibbles_out: &mut [u8],
    scales_out: &mut [f32],
) {
    let mut rng = XorShift64::new(seed);
    let num_blocks = k / BLOCK_K;
    let mut blk_vals = [0.0f32; BLOCK_K];
    for row in 0..n {
        for blk in 0..num_blocks {
            let mut m_abs = 0.0f64;
            for i in 0..BLOCK_K {
                let v = rng.next_f32(scale);
                blk_vals[i] = v;
                let av = abs_f64(v as f64);
                if av > m_abs {
                    m_abs = av;
                }
            }
            let sc = (if m_abs > 1e-6 { m_abs / 7.0 } else { 1.0 }) as f32;
            scales_out[row * num_blocks + blk] = sc;
            for bi in 0..16 {
                let v0 = (blk_vals[bi * 2] as f64) / (sc as f64);
                let v1 = (blk_vals[bi * 2 + 1] as f64) / (sc as f64);
                let q0 = (floor_f64(v0 + 0.5) as i32).clamp(-8, 7) + 8;
                let q1 = (floor_f64(v1 + 0.5) as i32).clamp(-8, 7) + 8;
                nibbles_out[row * (k / 2) + blk * 16 + bi] = ((q1 as u8) << 4) | ((q0 as u8) & 0xF);
            }
        }
    }
}

fn error_metrics(gpu_vals: &[f32], ref_f64: &[f64]) -> (f64, f64) {
    let mut max_abs = 0.0f64;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &r) in gpu_vals.iter().zip(ref_f64.iter()) {
        let d = abs_f64((g as f64) - r);
        if d > max_abs {
            max_abs = d;
        }
        num += d * d;
        den += r * r;
    }
    let rel_l2 = if den > 0.0 {
        sqrt_f64(num / den)
    } else {
        sqrt_f64(num)
    };
    (max_abs, rel_l2)
}

// ---------------------------------------------------------------------------
// Live CPU FP64 Reference Math (honest verification, zero hardcoded hashes)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
fn cpu_rmsnorm_rope(
    x: &[f64],
    gamma: &[f32],
    cos_tab: Option<&[f32]>,
    sin_tab: Option<&[f32]>,
    n_tokens: usize,
    dim: usize,
    head_dim: usize,
    pos_offset: usize,
    eps: f64,
    out: &mut [f64],
) {
    let half = head_dim / 2;
    let mut normed = [0.0f64; DIM];
    for t in 0..n_tokens {
        let mut sum_sq = 0.0f64;
        for d in 0..dim {
            let v = x[t * dim + d];
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / sqrt_f64(sum_sq / (dim as f64) + eps);
        for d in 0..dim {
            normed[d] = x[t * dim + d] * inv_rms * (gamma[d] as f64);
        }
        if let (Some(ct), Some(st)) = (cos_tab, sin_tab) {
            let pos = pos_offset + t;
            for h in 0..(dim / head_dim) {
                let hb = h * head_dim;
                for i in 0..half {
                    let c = ct[pos * half + i] as f64;
                    let s = st[pos * half + i] as f64;
                    let x0 = normed[hb + i];
                    let x1 = normed[hb + i + half];
                    out[t * dim + hb + i] = x0 * c - x1 * s;
                    out[t * dim + hb + i + half] = x0 * s + x1 * c;
                }
            }
        } else {
            out[t * dim..(t + 1) * dim].copy_from_slice(&normed[..dim]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_matmul_bf16_lora(
    x_bf16: &[u16],
    w_bf16: &[u16],
    lora_a: &[f32],
    lora_b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    rank: usize,
    lora_scale: f64,
    out: &mut [f64],
) {
    for row in 0..m {
        let mut h_lora = [0.0f64; LORA_RANK];
        for r in 0..rank {
            let mut dot = 0.0f64;
            for kk in 0..k {
                dot += bf16_to_f64(x_bf16[row * k + kk]) * (lora_a[r * k + kk] as f64);
            }
            h_lora[r] = dot;
        }
        for col in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += bf16_to_f64(x_bf16[row * k + kk]) * bf16_to_f64(w_bf16[col * k + kk]);
            }
            for r in 0..rank {
                acc += lora_scale * h_lora[r] * (lora_b[col * rank + r] as f64);
            }
            out[row * n + col] = acc;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_matmul_fp8(
    x: &[f32],
    w_fp8: &[u8],
    w_scales: &[f32],
    lut: &[f64; 256],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f64],
) {
    let num_blocks = k / BLOCK_K;
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                let w = lut[w_fp8[col * k + kk] as usize]
                    * (w_scales[col * num_blocks + kk / BLOCK_K] as f64);
                acc += (x[row * k + kk] as f64) * w;
            }
            out[row * n + col] = acc;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_matmul_q4_0_lora(
    x: &[f32],
    w_nibbles: &[u8],
    w_scales: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    rank: usize,
    lora_scale: f64,
    out: &mut [f64],
) {
    let num_blocks = k / BLOCK_K;
    for row in 0..m {
        let mut h_lora = [0.0f64; LORA_RANK];
        for r in 0..rank {
            let mut dot = 0.0f64;
            for kk in 0..k {
                dot += (x[row * k + kk] as f64) * (lora_a[r * k + kk] as f64);
            }
            h_lora[r] = dot;
        }
        for col in 0..n {
            let mut acc = 0.0f64;
            for blk in 0..num_blocks {
                let sc = w_scales[col * num_blocks + blk] as f64;
                let mut bacc = 0.0f64;
                for bi in 0..16 {
                    let byte = w_nibbles[col * (k / 2) + blk * 16 + bi];
                    let q0 = ((byte & 0xF) as i32 - 8) as f64;
                    let q1 = (((byte >> 4) & 0xF) as i32 - 8) as f64;
                    bacc += (x[row * k + blk * 32 + bi * 2] as f64) * q0;
                    bacc += (x[row * k + blk * 32 + bi * 2 + 1] as f64) * q1;
                }
                acc += bacc * sc;
            }
            for r in 0..rank {
                acc += lora_scale * h_lora[r] * (lora_b[col * rank + r] as f64);
            }
            out[row * n + col] = acc;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_ssm_step(
    x: &[f64],
    residual: &[f64],
    w_in: &[u16],
    w_out: &[u16],
    ssm_state: &mut [f64],
    out: &mut [f64],
) {
    let n_hs = N_HEADS * STATE_DIM;
    let off_k = n_hs * DIM;
    let off_v = 2 * n_hs * DIM;
    let off_g = off_v + DIM * DIM;
    let inv_sqrt_s = 1.0 / sqrt_f64(STATE_DIM as f64);

    let mut q = [0.0f64; N_HEADS * STATE_DIM];
    let mut k = [0.0f64; N_HEADS * STATE_DIM];
    let mut v = [0.0f64; DIM];
    let mut alpha = [0.0f64; N_HEADS];
    let mut y = [0.0f64; DIM];

    for i in 0..n_hs {
        let mut dq = 0.0f64;
        let mut dk = 0.0f64;
        for d in 0..DIM {
            dq += x[d] * bf16_to_f64(w_in[i * DIM + d]);
            dk += x[d] * bf16_to_f64(w_in[off_k + i * DIM + d]);
        }
        q[i] = dq;
        k[i] = dk * inv_sqrt_s;
    }
    for i in 0..DIM {
        let mut dv = 0.0f64;
        for d in 0..DIM {
            dv += x[d] * bf16_to_f64(w_in[off_v + i * DIM + d]);
        }
        v[i] = dv;
    }
    for h in 0..N_HEADS {
        let mut dg = 0.0f64;
        for d in 0..DIM {
            dg += x[d] * bf16_to_f64(w_in[off_g + h * DIM + d]);
        }
        alpha[h] = 1.0 / (1.0 + exp_f64(-dg));
    }
    for h in 0..N_HEADS {
        for j in 0..HEAD_DIM {
            let mut acc = 0.0f64;
            for i in 0..STATE_DIM {
                let sidx = h * STATE_DIM * HEAD_DIM + i * HEAD_DIM + j;
                let s_new = alpha[h] * ssm_state[sidx] + k[h * STATE_DIM + i] * v[h * HEAD_DIM + j];
                ssm_state[sidx] = s_new;
                acc += q[h * STATE_DIM + i] * s_new;
            }
            y[h * HEAD_DIM + j] = acc;
        }
    }
    for d in 0..DIM {
        let mut acc = residual[d];
        for kk in 0..DIM {
            acc += y[kk] * bf16_to_f64(w_out[d * DIM + kk]);
        }
        out[d] = acc;
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_paged_attn_step(
    x: &[f64],
    residual: &[f64],
    w_qkv: &[u16],
    w_o: &[u16],
    kv_p0: &mut [f64],
    kv_p1: &mut [f64],
    pos: usize,
    out: &mut [f64],
) {
    let mut q = [0.0f64; DIM];
    let mut k = [0.0f64; DIM];
    let mut v = [0.0f64; DIM];
    for d in 0..DIM {
        let mut dq = 0.0f64;
        let mut dk = 0.0f64;
        let mut dv = 0.0f64;
        for kk in 0..DIM {
            dq += x[kk] * bf16_to_f64(w_qkv[d * DIM + kk]);
            dk += x[kk] * bf16_to_f64(w_qkv[(DIM + d) * DIM + kk]);
            dv += x[kk] * bf16_to_f64(w_qkv[(2 * DIM + d) * DIM + kk]);
        }
        q[d] = dq;
        k[d] = dk;
        v[d] = dv;
    }
    let p_idx = pos / KV_PAGE_TOKENS;
    let slot = pos % KV_PAGE_TOKENS;
    let v_off = KV_PAGE_TOKENS * DIM;
    {
        let page = if p_idx == 0 { &mut *kv_p0 } else { &mut *kv_p1 };
        for d in 0..DIM {
            page[slot * DIM + d] = k[d];
            page[v_off + slot * DIM + d] = v[d];
        }
    }

    let inv_sqrt = 1.0 / sqrt_f64(HEAD_DIM as f64);
    let mut attn_out = [0.0f64; DIM];
    let mut scores = [0.0f64; TOTAL_TOKENS];
    let mut probs = [0.0f64; TOTAL_TOKENS];

    for h in 0..N_HEADS {
        let mut mx = -1e30f64;
        for p in 0..=pos {
            let pp = p / KV_PAGE_TOKENS;
            let ps = p % KV_PAGE_TOKENS;
            let page = if pp == 0 { &*kv_p0 } else { &*kv_p1 };
            let mut dot = 0.0f64;
            for j in 0..HEAD_DIM {
                dot += q[h * HEAD_DIM + j] * page[ps * DIM + h * HEAD_DIM + j];
            }
            let sc = dot * inv_sqrt;
            scores[p] = sc;
            if sc > mx {
                mx = sc;
            }
        }
        let mut se = 0.0f64;
        for p in 0..=pos {
            let e = exp_f64(scores[p] - mx);
            probs[p] = e;
            se += e;
        }
        for p in 0..=pos {
            probs[p] /= se;
        }
        for j in 0..HEAD_DIM {
            let mut val = 0.0f64;
            for p in 0..=pos {
                let pp = p / KV_PAGE_TOKENS;
                let ps = p % KV_PAGE_TOKENS;
                let page = if pp == 0 { &*kv_p0 } else { &*kv_p1 };
                val += probs[p] * page[v_off + ps * DIM + h * HEAD_DIM + j];
            }
            attn_out[h * HEAD_DIM + j] = val;
        }
    }
    for d in 0..DIM {
        let mut acc = residual[d];
        for kk in 0..DIM {
            acc += attn_out[kk] * bf16_to_f64(w_o[d * DIM + kk]);
        }
        out[d] = acc;
    }
}

fn cpu_moe_router_topk(x: &[f64], w_router: &[f32]) -> ([u32; TOP_K], [f64; TOP_K]) {
    let mut logits = [0.0f64; N_EXPERTS];
    for e in 0..N_EXPERTS {
        let mut dot = 0.0f64;
        for d in 0..DIM {
            dot += x[d] * (w_router[e * DIM + d] as f64);
        }
        logits[e] = dot;
    }
    let mut used = [false; N_EXPERTS];
    let mut sel_id = [0u32; TOP_K];
    let mut sel_val = [0.0f64; TOP_K];
    for k in 0..TOP_K {
        let mut best_e = 0usize;
        let mut best_v = -1e30f64;
        for e in 0..N_EXPERTS {
            if !used[e] && logits[e] > best_v {
                best_v = logits[e];
                best_e = e;
            }
        }
        used[best_e] = true;
        sel_id[k] = best_e as u32;
        sel_val[k] = best_v;
    }
    let mut mx = sel_val[0];
    for k in 1..TOP_K {
        if sel_val[k] > mx {
            mx = sel_val[k];
        }
    }
    let mut exps = [0.0f64; TOP_K];
    let mut s = 0.0f64;
    for k in 0..TOP_K {
        exps[k] = exp_f64(sel_val[k] - mx);
        s += exps[k];
    }
    for k in 0..TOP_K {
        exps[k] /= s;
    }
    (sel_id, exps)
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_swiglu_step(
    x: &[f64],
    residual: &[f64],
    ids: &[u32; TOP_K],
    weights: &[f64; TOP_K],
    w_gate: &[u16],
    w_up: &[u16],
    w_down: &[u16],
    lora_a: &[f32],
    lora_b: &[f32],
    out: &mut [f64],
) {
    let mut acc = [0.0f64; DIM];
    acc.copy_from_slice(residual);
    let mut act = [0.0f64; D_FF];
    for k_idx in 0..TOP_K {
        let e = ids[k_idx] as usize;
        let wk = weights[k_idx];
        let eb = e * D_FF * DIM;
        for f in 0..D_FF {
            let mut g = 0.0f64;
            let mut u = 0.0f64;
            for d in 0..DIM {
                g += x[d] * bf16_to_f64(w_gate[eb + f * DIM + d]);
                u += x[d] * bf16_to_f64(w_up[eb + f * DIM + d]);
            }
            act[f] = (g / (1.0 + exp_f64(-g))) * u;
        }
        for d in 0..DIM {
            let mut oe = 0.0f64;
            for f in 0..D_FF {
                oe += act[f] * bf16_to_f64(w_down[eb + d * D_FF + f]);
            }
            acc[d] += wk * oe;
        }
    }
    let mut h_lora = [0.0f64; LORA_RANK];
    for r in 0..LORA_RANK {
        let mut dot = 0.0f64;
        for d in 0..DIM {
            dot += x[d] * (lora_a[r * DIM + d] as f64);
        }
        h_lora[r] = dot;
    }
    for d in 0..DIM {
        let mut dl = 0.0f64;
        for r in 0..LORA_RANK {
            dl += h_lora[r] * (lora_b[d * LORA_RANK + r] as f64);
        }
        out[d] = acc[d] + (LORA_SCALE as f64) * dl;
    }
}

// ---------------------------------------------------------------------------
// Bump GPU VA + DMA Allocator & Synchronous Rotating QMD Launcher
// ---------------------------------------------------------------------------
struct StageCGpuBuf {
    ptr: *mut u8,
    va: u64,
}

impl StageCGpuBuf {
    fn as_f32_slice_mut(&self, len: usize) -> &mut [f32] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut f32, len) }
    }
    fn as_f32_slice(&self, len: usize) -> &[f32] {
        unsafe { core::slice::from_raw_parts(self.ptr as *const f32, len) }
    }
    fn as_u16_slice_mut(&self, len: usize) -> &mut [u16] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut u16, len) }
    }
    fn as_u16_slice(&self, len: usize) -> &[u16] {
        unsafe { core::slice::from_raw_parts(self.ptr as *const u16, len) }
    }
    fn as_u32_slice(&self, len: usize) -> &[u32] {
        unsafe { core::slice::from_raw_parts(self.ptr as *const u32, len) }
    }
    fn as_u64_slice_mut(&self, len: usize) -> &mut [u64] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr as *mut u64, len) }
    }
    fn as_u8_slice_mut(&self, len: usize) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, len) }
    }
    fn as_u8_slice(&self, len: usize) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr as *const u8, len) }
    }
}

struct StageCAlloc {
    next_va: u64,
}

impl StageCAlloc {
    const fn new() -> Self {
        Self {
            next_va: VA_C_DATA_BASE,
        }
    }

    fn alloc_mapped(
        &mut self,
        arena: &mut DmaArena,
        gmmu: &mut GmmuV3Space,
        bytes: usize,
    ) -> Result<StageCGpuBuf, LimbError> {
        let aligned = (bytes + 4095) & !4095;
        let (ptr, phys) = arena.alloc_pages(aligned)?;
        let va = self.next_va;
        self.next_va += aligned as u64;
        gmmu.map_range_4k(arena, va, phys, aligned as u64, GmmuAperture::SysMemCoh, false)?;
        Ok(StageCGpuBuf { ptr, va })
    }
}

struct QmdPool {
    qmd_ptr: *mut u8,
    cb_ptr: *mut u8,
    slot: usize,
}

impl QmdPool {
    #[allow(clippy::too_many_arguments)]
    fn launch_sync<M: MmioBus>(
        &mut self,
        bus: &M,
        chan: &mut GpfifoChannel,
        stage: &'static str,
        code_va: u64,
        desc: &SassKernelDesc,
        grid: (u32, u32, u32),
        cta: (u32, u32, u32),
        params: &[u8],
    ) -> Result<u64, LimbError> {
        let q_idx = self.slot % QMD_SLOTS;
        let c_idx = self.slot % CB_SLOTS;
        self.slot += 1;

        let qmd_va = VA_C_QMD_BASE + (q_idx * QMD_STRIDE) as u64;
        let cb_va = VA_C_CB_BASE + (c_idx * 4096) as u64;
        let qmd_dst = unsafe { self.qmd_ptr.add(q_idx * QMD_STRIDE) };
        let cb_dst = unsafe { self.cb_ptr.add(c_idx * 4096) };

        unsafe {
            write_cb0(cb_dst, grid, cta, desc.param_cb_offset, params);
        }
        let seq = chan.next_sem_value();
        let qmd = build_qmd_v05(
            code_va,
            desc,
            grid,
            cta,
            cb_va,
            0x400,
            Some(chan.sem_va()),
            seq,
        );
        unsafe {
            write_volatile(qmd_dst as *mut QmdV05_00, qmd);
        }
        fence(Ordering::SeqCst);
        chan.dispatch_qmd_async(bus, qmd_va);
        let us = chan.wait_sem(bus, stage, seq, 4_000_000)?;
        fence(Ordering::Acquire);
        Ok(us)
    }
}

struct ParamBuf {
    buf: [u8; 128],
    len: usize,
}

impl ParamBuf {
    const fn new() -> Self {
        Self {
            buf: [0u8; 128],
            len: 0,
        }
    }
    fn u64(&mut self, v: u64) {
        self.buf[self.len..self.len + 8].copy_from_slice(&v.to_le_bytes());
        self.len += 8;
    }
    fn u32(&mut self, v: u32) {
        self.buf[self.len..self.len + 4].copy_from_slice(&v.to_le_bytes());
        self.len += 4;
    }
    fn f32(&mut self, v: f32) {
        self.buf[self.len..self.len + 4].copy_from_slice(&v.to_le_bytes());
        self.len += 4;
    }
    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// Execute Horizon 2 Stage C (`V7`) on the already-live Blackwell `GB202` GSP,
/// `GMMU` V3, Copy Engine (`0xCAB5`), and recovered `BLACKWELL_COMPUTE_B` (`0xCEC0`)
/// channels.
#[allow(clippy::too_many_arguments)]
pub fn run_stage_c<M: MmioBus>(
    bus: &M,
    rm: &mut RmClient<'_>,
    gmmu: &mut GmmuV3Space,
    arena: &mut DmaArena,
    ce_chan: &mut GpfifoChannel,
    gr_chan: &mut GpfifoChannel,
    bundle: &FwBundleView<'_>,
    vram_base_phys: u64,
    rep: &mut StageCReport,
) -> Result<(), LimbError> {
    // -----------------------------------------------------------------------
    // 1. >= 16 MiB Bulk Weight Copy Engine DMA on 2 MiB GMMU V3 Large Pages
    // -----------------------------------------------------------------------
    let (bulk_src_ptr, bulk_src_phys) = arena.alloc_aligned(BULK_DMA_BYTES, PAGE_2M)?;
    let (bulk_dst_ptr, bulk_dst_phys) = arena.alloc_aligned(BULK_DMA_BYTES, PAGE_2M)?;
    let bulk_vram_phys = vram_base_phys + VRAM_BULK_OFFSET;

    gmmu.map_range_2m(
        arena,
        VA_C_BULK_SRC,
        bulk_src_phys,
        BULK_DMA_BYTES as u64,
        GmmuAperture::SysMemCoh,
        false,
    )?;
    gmmu.map_range_2m(
        arena,
        VA_C_BULK_VRAM,
        bulk_vram_phys,
        BULK_DMA_BYTES as u64,
        GmmuAperture::VidMem,
        true,
    )?;
    gmmu.map_range_2m(
        arena,
        VA_C_BULK_DST,
        bulk_dst_phys,
        BULK_DMA_BYTES as u64,
        GmmuAperture::SysMemCoh,
        false,
    )?;
    invalidate_tlb(bus, rm)?;
    rep.gmmu_2m_pages = gmmu.mapped_pages_2m();

    // Fill 16 MiB weight payload deterministically and hash live
    let src_u64 = unsafe { core::slice::from_raw_parts_mut(bulk_src_ptr as *mut u64, BULK_DMA_BYTES / 8) };
    let mut rng_bulk = XorShift64::new(0xC0DE_57A6_EC16_0001);
    for w in src_u64.iter_mut() {
        *w = rng_bulk.next_u64();
    }
    fence(Ordering::SeqCst);
    let src_bytes = unsafe { core::slice::from_raw_parts(bulk_src_ptr, BULK_DMA_BYTES) };
    rep.bulk_src_fnv1a64 = fnv1a64(src_bytes);

    rep.bulk_h2d_ns = ce_chan.copy_dma_bulk_ns(
        bus,
        VA_C_BULK_SRC,
        VA_C_BULK_VRAM,
        BULK_DMA_BYTES as u32,
        "bulk_dma_16m_h2d",
    )?;
    rep.bulk_d2h_ns = ce_chan.copy_dma_bulk_ns(
        bus,
        VA_C_BULK_VRAM,
        VA_C_BULK_DST,
        BULK_DMA_BYTES as u32,
        "bulk_dma_16m_d2h",
    )?;
    fence(Ordering::Acquire);
    let dst_bytes = unsafe { core::slice::from_raw_parts(bulk_dst_ptr, BULK_DMA_BYTES) };
    rep.bulk_dst_fnv1a64 = fnv1a64(dst_bytes);
    rep.bulk_bit_exact = rep.bulk_src_fnv1a64 == rep.bulk_dst_fnv1a64;
    if rep.bulk_h2d_ns > 0 {
        // bytes / ns == GB/s; (bytes * 1000) / ns == MB/s (SI 10^6 B/s)
        rep.bulk_h2d_mb_s = ((BULK_DMA_BYTES as u128 * 1000u128) / (rep.bulk_h2d_ns as u128)) as u32;
    }
    if rep.bulk_d2h_ns > 0 {
        rep.bulk_d2h_mb_s = ((BULK_DMA_BYTES as u128 * 1000u128) / (rep.bulk_d2h_ns as u128)) as u32;
    }
    if !rep.bulk_bit_exact {
        return Err(LimbError::VerificationMismatch {
            stage: "bulk_dma_16m",
            expected: rep.bulk_src_fnv1a64,
            observed: rep.bulk_dst_fnv1a64,
        });
    }
    rep.last_stage = "bulk_dma_16m_ok";

    // -----------------------------------------------------------------------
    // 2. Map All 8 Stage C `sm_120` Kernels + Rotating QMD/CB0 Pools
    // -----------------------------------------------------------------------
    let kernels = [
        StageCKernel::RmsNormRope,
        StageCKernel::MatMulBf16MmaLora,
        StageCKernel::MatMulFp8E4m3,
        StageCKernel::MatMulQ4Lora,
        StageCKernel::MoeRouterTopK,
        StageCKernel::MoeSwigluCombine,
        StageCKernel::PagedCausalAttn,
        StageCKernel::SsmRecurrentStep,
    ];
    let mut kdescs = [SassKernelDesc::zeroed(); STAGE_C_KERNEL_COUNT];
    let mut kvas = [0u64; STAGE_C_KERNEL_COUNT];

    for (idx, k) in kernels.iter().enumerate() {
        let (desc, code, _code_phys) = bundle.stage_c_kernel(*k);
        // Reserve 1 extra zeroed 4 KiB I$ prefetch guard page after `.text` so
        // Blackwell's SM instruction prefetcher never faults past the page boundary.
        let aligned = ((code.len() + 4095) & !4095) + 4096;
        let (ptr, phys) = arena.alloc_pages(aligned)?;
        unsafe {
            core::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
        }
        let va = VA_C_CODE_BASE + (idx as u64) * VA_C_CODE_STRIDE;
        gmmu.map_range_4k(arena, va, phys, aligned as u64, GmmuAperture::SysMemCoh, true)?;
        kdescs[idx] = desc;
        kvas[idx] = va;
    }

    let (qmd_ptr, qmd_phys) = arena.alloc_pages(QMD_SLOTS * QMD_STRIDE)?;
    let (cb_ptr, cb_phys) = arena.alloc_pages(CB_SLOTS * 4096)?;
    gmmu.map_range_4k(
        arena,
        VA_C_QMD_BASE,
        qmd_phys,
        (QMD_SLOTS * QMD_STRIDE) as u64,
        GmmuAperture::SysMemCoh,
        false,
    )?;
    gmmu.map_range_4k(
        arena,
        VA_C_CB_BASE,
        cb_phys,
        (CB_SLOTS * 4096) as u64,
        GmmuAperture::SysMemCoh,
        false,
    )?;

    // Persistent VRAM state allocations (cleanly separated from transient activations)
    let vram_ssm_phys = vram_base_phys + VRAM_SSM_STATE_OFFSET;
    let vram_kv0_phys = vram_base_phys + VRAM_KV_PAGE0_OFFSET;
    let vram_kv1_phys = vram_base_phys + VRAM_KV_PAGE1_OFFSET;
    gmmu.map_range_4k(
        arena,
        VA_C_STATE_SSM,
        vram_ssm_phys,
        (SSM_STATE_ELEMS * 4) as u64,
        GmmuAperture::VidMem,
        true,
    )?;
    gmmu.map_range_4k(
        arena,
        VA_C_STATE_KV0,
        vram_kv0_phys,
        (KV_PAGE_ELEMS * 4) as u64,
        GmmuAperture::VidMem,
        true,
    )?;
    gmmu.map_range_4k(
        arena,
        VA_C_STATE_KV1,
        vram_kv1_phys,
        (KV_PAGE_ELEMS * 4) as u64,
        GmmuAperture::VidMem,
        true,
    )?;

    let mut pool = QmdPool {
        qmd_ptr,
        cb_ptr,
        slot: 0,
    };
    let mut alloc = StageCAlloc::new();
    let e4m3_lut = build_e4m3_lut();

    // Scratch CPU FP64 buffer allocated from arena (zero stack bloat!)
    let (cpu_ref_ptr, _) = arena.alloc_pages(16 * 1024)?; // up to 2048 f64
    let cpu_ref_buf = unsafe { core::slice::from_raw_parts_mut(cpu_ref_ptr as *mut f64, 2048) };

    // -----------------------------------------------------------------------
    // 3. Standalone Primitive #1: RMSNorm + RoPE (4 tokens x 128)
    // -----------------------------------------------------------------------
    let b_rms_x = alloc.alloc_mapped(arena, gmmu, 4 * DIM * 4)?;
    let b_rms_g = alloc.alloc_mapped(arena, gmmu, DIM * 4)?;
    let b_cos = alloc.alloc_mapped(arena, gmmu, TOTAL_TOKENS * (HEAD_DIM / 2) * 4)?;
    let b_sin = alloc.alloc_mapped(arena, gmmu, TOTAL_TOKENS * (HEAD_DIM / 2) * 4)?;
    let b_rms_out = alloc.alloc_mapped(arena, gmmu, 4 * DIM * 4)?;

    fill_f32_vec(0x7001, b_rms_x.as_f32_slice_mut(4 * DIM), 1.0);
    fill_gamma_vec(0x7002, b_rms_g.as_f32_slice_mut(DIM), 0.25);
    fill_rope_tables(
        TOTAL_TOKENS,
        HEAD_DIM,
        b_cos.as_f32_slice_mut(TOTAL_TOKENS * (HEAD_DIM / 2)),
        b_sin.as_f32_slice_mut(TOTAL_TOKENS * (HEAD_DIM / 2)),
    );

    // -----------------------------------------------------------------------
    // 4. Standalone Primitives #2-#4: BF16 MMA+LoRA, FP8 E4M3, Q4_0+LoRA
    // -----------------------------------------------------------------------
    let b_bf16_x = alloc.alloc_mapped(arena, gmmu, MAT_M * MAT_K * 2)?;
    let b_bf16_w = alloc.alloc_mapped(arena, gmmu, MAT_N * MAT_K * 2)?;
    let b_lora_a = alloc.alloc_mapped(arena, gmmu, LORA_RANK * MAT_K * 4)?;
    let b_lora_b = alloc.alloc_mapped(arena, gmmu, MAT_N * LORA_RANK * 4)?;
    let b_bf16_out = alloc.alloc_mapped(arena, gmmu, MAT_M * MAT_N * 4)?;
    fill_bf16_vec(0x7101, b_bf16_x.as_u16_slice_mut(MAT_M * MAT_K), 0.5);
    fill_bf16_vec(0x7102, b_bf16_w.as_u16_slice_mut(MAT_N * MAT_K), 0.5);
    fill_f32_vec(0x7103, b_lora_a.as_f32_slice_mut(LORA_RANK * MAT_K), 0.25);
    fill_f32_vec(0x7104, b_lora_b.as_f32_slice_mut(MAT_N * LORA_RANK), 0.25);

    let b_fp8_x = alloc.alloc_mapped(arena, gmmu, MAT_M * MAT_K * 4)?;
    let b_fp8_w = alloc.alloc_mapped(arena, gmmu, MAT_N * MAT_K)?;
    let b_fp8_sc = alloc.alloc_mapped(arena, gmmu, MAT_N * (MAT_K / BLOCK_K) * 4)?;
    let b_fp8_out = alloc.alloc_mapped(arena, gmmu, MAT_M * MAT_N * 4)?;
    fill_f32_vec(0x7201, b_fp8_x.as_f32_slice_mut(MAT_M * MAT_K), 0.5);
    fill_fp8_blocks(
        0x7202,
        MAT_N,
        MAT_K,
        0.5,
        b_fp8_w.as_u8_slice_mut(MAT_N * MAT_K),
        b_fp8_sc.as_f32_slice_mut(MAT_N * (MAT_K / BLOCK_K)),
        &e4m3_lut,
    );

    let b_q4_x = alloc.alloc_mapped(arena, gmmu, MAT_M * MAT_K * 4)?;
    let b_q4_nib = alloc.alloc_mapped(arena, gmmu, MAT_N * (MAT_K / 2))?;
    let b_q4_sc = alloc.alloc_mapped(arena, gmmu, MAT_N * (MAT_K / BLOCK_K) * 4)?;
    let b_q4_out = alloc.alloc_mapped(arena, gmmu, MAT_M * MAT_N * 4)?;
    fill_f32_vec(0x7301, b_q4_x.as_f32_slice_mut(MAT_M * MAT_K), 0.5);
    fill_q4_0_blocks(
        0x7302,
        MAT_N,
        MAT_K,
        0.5,
        b_q4_nib.as_u8_slice_mut(MAT_N * (MAT_K / 2)),
        b_q4_sc.as_f32_slice_mut(MAT_N * (MAT_K / BLOCK_K)),
    );

    // -----------------------------------------------------------------------
    // 5. Composed Hybrid Block Weights, Persistent Page Table & Staging Buffers
    // -----------------------------------------------------------------------
    let n_hs = N_HEADS * STATE_DIM;
    let b_g1 = alloc.alloc_mapped(arena, gmmu, DIM * 4)?;
    let b_g2 = alloc.alloc_mapped(arena, gmmu, DIM * 4)?;
    let b_g3 = alloc.alloc_mapped(arena, gmmu, DIM * 4)?;
    let b_ssm_in = alloc.alloc_mapped(arena, gmmu, (2 * n_hs + DIM + N_HEADS) * DIM * 2)?;
    let b_ssm_out = alloc.alloc_mapped(arena, gmmu, DIM * DIM * 2)?;
    let b_qkv = alloc.alloc_mapped(arena, gmmu, 3 * DIM * DIM * 2)?;
    let b_wo = alloc.alloc_mapped(arena, gmmu, DIM * DIM * 2)?;
    let b_router = alloc.alloc_mapped(arena, gmmu, N_EXPERTS * DIM * 4)?;
    let b_wg = alloc.alloc_mapped(arena, gmmu, N_EXPERTS * D_FF * DIM * 2)?;
    let b_wu = alloc.alloc_mapped(arena, gmmu, N_EXPERTS * D_FF * DIM * 2)?;
    let b_wd = alloc.alloc_mapped(arena, gmmu, N_EXPERTS * DIM * D_FF * 2)?;
    let b_mla = alloc.alloc_mapped(arena, gmmu, LORA_RANK * DIM * 4)?;
    let b_mlb = alloc.alloc_mapped(arena, gmmu, DIM * LORA_RANK * 4)?;
    let b_kv_pt = alloc.alloc_mapped(arena, gmmu, 16)?;
    let b_cur = alloc.alloc_mapped(arena, gmmu, DIM * 4)?;
    let b_tmp1 = alloc.alloc_mapped(arena, gmmu, DIM * 4)?;
    let b_tmp2 = alloc.alloc_mapped(arena, gmmu, DIM * 4)?;
    let b_eids = alloc.alloc_mapped(arena, gmmu, TOP_K * 4)?;
    let b_ewts = alloc.alloc_mapped(arena, gmmu, TOP_K * 4)?;
    let b_stage_zero = alloc.alloc_mapped(arena, gmmu, SSM_STATE_ELEMS * 4)?;
    let b_stage_ssm = alloc.alloc_mapped(arena, gmmu, SSM_STATE_ELEMS * 4)?;
    let b_stage_kv0 = alloc.alloc_mapped(arena, gmmu, KV_PAGE_ELEMS * 4)?;
    let b_stage_kv1 = alloc.alloc_mapped(arena, gmmu, KV_PAGE_ELEMS * 4)?;

    fill_gamma_vec(0x8001, b_g1.as_f32_slice_mut(DIM), 0.15);
    fill_gamma_vec(0x8002, b_g2.as_f32_slice_mut(DIM), 0.15);
    fill_gamma_vec(0x8003, b_g3.as_f32_slice_mut(DIM), 0.15);
    fill_bf16_vec(0x8010, b_ssm_in.as_u16_slice_mut((2 * n_hs + DIM + N_HEADS) * DIM), 0.18);
    fill_bf16_vec(0x8011, b_ssm_out.as_u16_slice_mut(DIM * DIM), 0.18);
    fill_bf16_vec(0x8020, b_qkv.as_u16_slice_mut(3 * DIM * DIM), 0.18);
    fill_bf16_vec(0x8021, b_wo.as_u16_slice_mut(DIM * DIM), 0.18);
    fill_f32_vec(0x8030, b_router.as_f32_slice_mut(N_EXPERTS * DIM), 0.25);
    fill_bf16_vec(0x8031, b_wg.as_u16_slice_mut(N_EXPERTS * D_FF * DIM), 0.18);
    fill_bf16_vec(0x8032, b_wu.as_u16_slice_mut(N_EXPERTS * D_FF * DIM), 0.18);
    fill_bf16_vec(0x8033, b_wd.as_u16_slice_mut(N_EXPERTS * DIM * D_FF), 0.18);
    fill_f32_vec(0x8040, b_mla.as_f32_slice_mut(LORA_RANK * DIM), 0.2);
    fill_f32_vec(0x8041, b_mlb.as_f32_slice_mut(DIM * LORA_RANK), 0.2);
    let kv_pt_slice = b_kv_pt.as_u64_slice_mut(2);
    kv_pt_slice[0] = VA_C_STATE_KV0;
    kv_pt_slice[1] = VA_C_STATE_KV1;

    // Single TLB invalidation covers all Stage C code, QMD, CB, state, and data mappings
    fence(Ordering::SeqCst);
    invalidate_tlb(bus, rm)?;

    // --- Execute Standalone #1: RMSNorm + RoPE ---
    {
        let mut p = ParamBuf::new();
        p.u64(b_rms_x.va);
        p.u64(b_rms_g.va);
        p.u64(b_cos.va);
        p.u64(b_sin.va);
        p.u64(b_rms_out.va);
        p.u32(4);
        p.u32(DIM as u32);
        p.u32(HEAD_DIM as u32);
        p.u32(0);
        p.f32(RMS_EPS);
        let us = pool.launch_sync(
            bus,
            gr_chan,
            "stage_c_rmsnorm_rope",
            kvas[0],
            &kdescs[0],
            (4, 1, 1),
            (DIM as u32, 1, 1),
            p.as_bytes(),
        )?;
        let gpu_hash = fnv1a64(b_rms_out.as_u8_slice(4 * DIM * 4));
        let mut x_f64 = [0.0f64; 4 * DIM];
        for i in 0..(4 * DIM) {
            x_f64[i] = b_rms_x.as_f32_slice(4 * DIM)[i] as f64;
        }
        cpu_rmsnorm_rope(
            &x_f64,
            b_rms_g.as_f32_slice(DIM),
            Some(b_cos.as_f32_slice(TOTAL_TOKENS * (HEAD_DIM / 2))),
            Some(b_sin.as_f32_slice(TOTAL_TOKENS * (HEAD_DIM / 2))),
            4,
            DIM,
            HEAD_DIM,
            0,
            RMS_EPS as f64,
            &mut cpu_ref_buf[..4 * DIM],
        );
        let (mx, rl2) = error_metrics(b_rms_out.as_f32_slice(4 * DIM), &cpu_ref_buf[..4 * DIM]);
        rep.rmsnorm_rope = PrimitiveMetrics {
            gpu_fnv1a64: gpu_hash,
            max_abs_err: mx,
            rel_l2_err: rl2,
            elapsed_us: us,
            passed: rl2 < 1e-5 && mx < 1e-4,
        };
        if !rep.rmsnorm_rope.passed {
            return Err(LimbError::VerificationMismatch {
                stage: "stage_c_rmsnorm_rope",
                expected: 0,
                observed: gpu_hash,
            });
        }
    }
    rep.last_stage = "rmsnorm_rope_ok";

    // --- Execute Standalone #2: BF16 Hardware Tensor Core MMA + LoRA ---
    {
        let mut p = ParamBuf::new();
        p.u64(b_bf16_x.va);
        p.u64(b_bf16_w.va);
        p.u64(b_lora_a.va);
        p.u64(b_lora_b.va);
        p.u64(b_bf16_out.va);
        p.u32(MAT_M as u32);
        p.u32(MAT_N as u32);
        p.u32(MAT_K as u32);
        p.u32(LORA_RANK as u32);
        p.f32(LORA_SCALE);
        let us = pool.launch_sync(
            bus,
            gr_chan,
            "stage_c_bf16_mma_lora",
            kvas[1],
            &kdescs[1],
            ((MAT_N / 8) as u32, (MAT_M / 16) as u32, 1),
            (32, 1, 1),
            p.as_bytes(),
        )?;
        let gpu_hash = fnv1a64(b_bf16_out.as_u8_slice(MAT_M * MAT_N * 4));
        cpu_matmul_bf16_lora(
            b_bf16_x.as_u16_slice(MAT_M * MAT_K),
            b_bf16_w.as_u16_slice(MAT_N * MAT_K),
            b_lora_a.as_f32_slice(LORA_RANK * MAT_K),
            b_lora_b.as_f32_slice(MAT_N * LORA_RANK),
            MAT_M,
            MAT_N,
            MAT_K,
            LORA_RANK,
            LORA_SCALE as f64,
            &mut cpu_ref_buf[..MAT_M * MAT_N],
        );
        let (mx, rl2) =
            error_metrics(b_bf16_out.as_f32_slice(MAT_M * MAT_N), &cpu_ref_buf[..MAT_M * MAT_N]);
        rep.bf16_mma_lora = PrimitiveMetrics {
            gpu_fnv1a64: gpu_hash,
            max_abs_err: mx,
            rel_l2_err: rl2,
            elapsed_us: us,
            passed: rl2 < 1e-5 && mx < 1e-4,
        };
        if !rep.bf16_mma_lora.passed {
            return Err(LimbError::VerificationMismatch {
                stage: "stage_c_bf16_mma_lora",
                expected: 0,
                observed: gpu_hash,
            });
        }
    }
    rep.last_stage = "bf16_mma_lora_ok";

    // --- Execute Standalone #3: FP8 E4M3 Hardware Unpack Block-Scaled MatMul ---
    {
        let mut p = ParamBuf::new();
        p.u64(b_fp8_x.va);
        p.u64(b_fp8_w.va);
        p.u64(b_fp8_sc.va);
        p.u64(b_fp8_out.va);
        p.u32(MAT_M as u32);
        p.u32(MAT_N as u32);
        p.u32(MAT_K as u32);
        p.u32(BLOCK_K as u32);
        let us = pool.launch_sync(
            bus,
            gr_chan,
            "stage_c_fp8_e4m3",
            kvas[2],
            &kdescs[2],
            ((MAT_N / 16) as u32, (MAT_M / 16) as u32, 1),
            (16, 16, 1),
            p.as_bytes(),
        )?;
        let gpu_hash = fnv1a64(b_fp8_out.as_u8_slice(MAT_M * MAT_N * 4));
        cpu_matmul_fp8(
            b_fp8_x.as_f32_slice(MAT_M * MAT_K),
            b_fp8_w.as_u8_slice(MAT_N * MAT_K),
            b_fp8_sc.as_f32_slice(MAT_N * (MAT_K / BLOCK_K)),
            &e4m3_lut,
            MAT_M,
            MAT_N,
            MAT_K,
            &mut cpu_ref_buf[..MAT_M * MAT_N],
        );
        let (mx, rl2) =
            error_metrics(b_fp8_out.as_f32_slice(MAT_M * MAT_N), &cpu_ref_buf[..MAT_M * MAT_N]);
        rep.fp8_e4m3 = PrimitiveMetrics {
            gpu_fnv1a64: gpu_hash,
            max_abs_err: mx,
            rel_l2_err: rl2,
            elapsed_us: us,
            passed: rl2 < 1e-5 && mx < 1e-4,
        };
        if !rep.fp8_e4m3.passed {
            return Err(LimbError::VerificationMismatch {
                stage: "stage_c_fp8_e4m3",
                expected: 0,
                observed: gpu_hash,
            });
        }
    }
    rep.last_stage = "fp8_e4m3_ok";

    // --- Execute Standalone #4: Q4_0 Block-Scaled Dequant MatMul + LoRA ---
    {
        let mut p = ParamBuf::new();
        p.u64(b_q4_x.va);
        p.u64(b_q4_nib.va);
        p.u64(b_q4_sc.va);
        p.u64(b_lora_a.va);
        p.u64(b_lora_b.va);
        p.u64(b_q4_out.va);
        p.u32(MAT_M as u32);
        p.u32(MAT_N as u32);
        p.u32(MAT_K as u32);
        p.u32(LORA_RANK as u32);
        p.f32(LORA_SCALE);
        let us = pool.launch_sync(
            bus,
            gr_chan,
            "stage_c_q4_0_lora",
            kvas[3],
            &kdescs[3],
            ((MAT_N / 16) as u32, (MAT_M / 16) as u32, 1),
            (16, 16, 1),
            p.as_bytes(),
        )?;
        let gpu_hash = fnv1a64(b_q4_out.as_u8_slice(MAT_M * MAT_N * 4));
        cpu_matmul_q4_0_lora(
            b_q4_x.as_f32_slice(MAT_M * MAT_K),
            b_q4_nib.as_u8_slice(MAT_N * (MAT_K / 2)),
            b_q4_sc.as_f32_slice(MAT_N * (MAT_K / BLOCK_K)),
            b_lora_a.as_f32_slice(LORA_RANK * MAT_K),
            b_lora_b.as_f32_slice(MAT_N * LORA_RANK),
            MAT_M,
            MAT_N,
            MAT_K,
            LORA_RANK,
            LORA_SCALE as f64,
            &mut cpu_ref_buf[..MAT_M * MAT_N],
        );
        let (mx, rl2) =
            error_metrics(b_q4_out.as_f32_slice(MAT_M * MAT_N), &cpu_ref_buf[..MAT_M * MAT_N]);
        rep.q4_0_lora = PrimitiveMetrics {
            gpu_fnv1a64: gpu_hash,
            max_abs_err: mx,
            rel_l2_err: rl2,
            elapsed_us: us,
            passed: rl2 < 1e-5 && mx < 1e-4,
        };
        if !rep.q4_0_lora.passed {
            return Err(LimbError::VerificationMismatch {
                stage: "stage_c_q4_0_lora",
                expected: 0,
                observed: gpu_hash,
            });
        }
    }
    rep.last_stage = "q4_0_lora_ok";

    // -----------------------------------------------------------------------
    // 6. Composed Hybrid Block: 4-Prefill + 4-Decode across Persistent VRAM State
    //    RMSNorm+RoPE -> Hybrid SSM (VRAM S) -> RMSNorm+RoPE -> Paged Causal Attn
    //    (2 VRAM KV pages) -> RMSNorm -> Sparse Grouped MoE (E=16, K=4, SwiGLU) + LoRA
    // -----------------------------------------------------------------------
    // Zero persistent VRAM state tensors via Copy Engine before step 0
    ce_chan.copy_dma_1d(
        bus,
        b_stage_zero.va,
        VA_C_STATE_SSM,
        (SSM_STATE_ELEMS * 4) as u32,
        "zero_vram_ssm",
    )?;
    ce_chan.copy_dma_1d(
        bus,
        b_stage_zero.va,
        VA_C_STATE_KV0,
        (KV_PAGE_ELEMS * 4) as u32,
        "zero_vram_kv0",
    )?;
    ce_chan.copy_dma_1d(
        bus,
        b_stage_zero.va,
        VA_C_STATE_KV1,
        (KV_PAGE_ELEMS * 4) as u32,
        "zero_vram_kv1",
    )?;

    // Allocate arena-backed CPU FP64 state + token collection buffers
    let (prefill_ptr, _) = arena.alloc_pages(PREFILL_TOKENS * DIM * 4)?;
    let prefill_x = unsafe { core::slice::from_raw_parts_mut(prefill_ptr as *mut f32, PREFILL_TOKENS * DIM) };
    fill_f32_vec(0x8100, prefill_x, 0.6);

    let (gpu_hist_ptr, _) = arena.alloc_pages(TOTAL_TOKENS * DIM * 4)?;
    let gpu_hist = unsafe { core::slice::from_raw_parts_mut(gpu_hist_ptr as *mut f32, TOTAL_TOKENS * DIM) };
    let (cpu_hist_ptr, _) = arena.alloc_pages(TOTAL_TOKENS * DIM * 8)?;
    let cpu_hist = unsafe { core::slice::from_raw_parts_mut(cpu_hist_ptr as *mut f64, TOTAL_TOKENS * DIM) };
    let (cpu_ssm_ptr, _) = arena.alloc_pages(SSM_STATE_ELEMS * 8)?;
    let cpu_ssm = unsafe { core::slice::from_raw_parts_mut(cpu_ssm_ptr as *mut f64, SSM_STATE_ELEMS) };
    let (cpu_kv0_ptr, _) = arena.alloc_pages(KV_PAGE_ELEMS * 8)?;
    let cpu_kv0 = unsafe { core::slice::from_raw_parts_mut(cpu_kv0_ptr as *mut f64, KV_PAGE_ELEMS) };
    let (cpu_kv1_ptr, _) = arena.alloc_pages(KV_PAGE_ELEMS * 8)?;
    let cpu_kv1 = unsafe { core::slice::from_raw_parts_mut(cpu_kv1_ptr as *mut f64, KV_PAGE_ELEMS) };

    let mut tok_c = [0.0f64; DIM];
    let mut c1 = [0.0f64; DIM];
    let mut c2 = [0.0f64; DIM];
    let mut c3 = [0.0f64; DIM];
    let mut c4 = [0.0f64; DIM];
    let mut c5 = [0.0f64; DIM];
    let mut c_out = [0.0f64; DIM];
    let mut router_all_match = true;

    let t_hybrid_start = bus.now_us();
    for pos in 0..TOTAL_TOKENS {
        if pos < PREFILL_TOKENS {
            let src = &prefill_x[pos * DIM..(pos + 1) * DIM];
            b_cur.as_f32_slice_mut(DIM).copy_from_slice(src);
            for d in 0..DIM {
                tok_c[d] = src[d] as f64;
            }
        } else {
            // Autoregressive decode feeds step (pos - 1)'s output back into cur
            let prev = &gpu_hist[(pos - 1) * DIM..pos * DIM];
            b_cur.as_f32_slice_mut(DIM).copy_from_slice(prev);
            tok_c.copy_from_slice(&c_out);
        }
        fence(Ordering::SeqCst);

        // Step 1: RMSNorm + RoPE -> tmp1
        {
            let mut p = ParamBuf::new();
            p.u64(b_cur.va);
            p.u64(b_g1.va);
            p.u64(b_cos.va);
            p.u64(b_sin.va);
            p.u64(b_tmp1.va);
            p.u32(1);
            p.u32(DIM as u32);
            p.u32(HEAD_DIM as u32);
            p.u32(pos as u32);
            p.f32(RMS_EPS);
            pool.launch_sync(
                bus,
                gr_chan,
                "hybrid_rmsnorm1",
                kvas[0],
                &kdescs[0],
                (1, 1, 1),
                (DIM as u32, 1, 1),
                p.as_bytes(),
            )?;
        }

        // Step 2: Hybrid Recurrent SSM (updates VA_C_STATE_SSM in VRAM) -> tmp2
        {
            let mut p = ParamBuf::new();
            p.u64(b_tmp1.va);
            p.u64(b_cur.va);
            p.u64(b_ssm_in.va);
            p.u64(b_ssm_out.va);
            p.u64(VA_C_STATE_SSM);
            p.u64(b_tmp2.va);
            p.u32(DIM as u32);
            p.u32(N_HEADS as u32);
            p.u32(STATE_DIM as u32);
            p.u32(HEAD_DIM as u32);
            pool.launch_sync(
                bus,
                gr_chan,
                "hybrid_ssm",
                kvas[7],
                &kdescs[7],
                (1, 1, 1),
                (DIM as u32, 1, 1),
                p.as_bytes(),
            )?;
        }

        // Step 3: RMSNorm + RoPE -> tmp1
        {
            let mut p = ParamBuf::new();
            p.u64(b_tmp2.va);
            p.u64(b_g2.va);
            p.u64(b_cos.va);
            p.u64(b_sin.va);
            p.u64(b_tmp1.va);
            p.u32(1);
            p.u32(DIM as u32);
            p.u32(HEAD_DIM as u32);
            p.u32(pos as u32);
            p.f32(RMS_EPS);
            pool.launch_sync(
                bus,
                gr_chan,
                "hybrid_rmsnorm2",
                kvas[0],
                &kdescs[0],
                (1, 1, 1),
                (DIM as u32, 1, 1),
                p.as_bytes(),
            )?;
        }

        // Step 4: Paged Causal Attention (writes K/V into VRAM pages 0/1) -> cur
        {
            let mut p = ParamBuf::new();
            p.u64(b_tmp1.va);
            p.u64(b_tmp2.va);
            p.u64(b_qkv.va);
            p.u64(b_wo.va);
            p.u64(b_kv_pt.va);
            p.u64(b_cur.va);
            p.u32(pos as u32);
            p.u32(DIM as u32);
            p.u32(N_HEADS as u32);
            p.u32(HEAD_DIM as u32);
            p.u32(KV_PAGE_TOKENS as u32);
            pool.launch_sync(
                bus,
                gr_chan,
                "hybrid_paged_attn",
                kvas[6],
                &kdescs[6],
                (1, 1, 1),
                (DIM as u32, 1, 1),
                p.as_bytes(),
            )?;
        }

        // Step 5: Pure RMSNorm (cos == 0) -> tmp1
        {
            let mut p = ParamBuf::new();
            p.u64(b_cur.va);
            p.u64(b_g3.va);
            p.u64(0);
            p.u64(0);
            p.u64(b_tmp1.va);
            p.u32(1);
            p.u32(DIM as u32);
            p.u32(HEAD_DIM as u32);
            p.u32(pos as u32);
            p.f32(RMS_EPS);
            pool.launch_sync(
                bus,
                gr_chan,
                "hybrid_rmsnorm3",
                kvas[0],
                &kdescs[0],
                (1, 1, 1),
                (DIM as u32, 1, 1),
                p.as_bytes(),
            )?;
        }

        // Step 6: Sparse MoE Router Top-K -> eids, ewts
        {
            let mut p = ParamBuf::new();
            p.u64(b_tmp1.va);
            p.u64(b_router.va);
            p.u64(b_eids.va);
            p.u64(b_ewts.va);
            p.u32(1);
            p.u32(DIM as u32);
            p.u32(N_EXPERTS as u32);
            p.u32(TOP_K as u32);
            pool.launch_sync(
                bus,
                gr_chan,
                "hybrid_moe_router",
                kvas[4],
                &kdescs[4],
                (1, 1, 1),
                (32, 1, 1),
                p.as_bytes(),
            )?;
        }

        // Step 7: Sparse Grouped MoE SwiGLU + Active LoRA + Residual(cur) -> tmp2
        {
            let mut p = ParamBuf::new();
            p.u64(b_tmp1.va);
            p.u64(b_cur.va);
            p.u64(b_eids.va);
            p.u64(b_ewts.va);
            p.u64(b_wg.va);
            p.u64(b_wu.va);
            p.u64(b_wd.va);
            p.u64(b_mla.va);
            p.u64(b_mlb.va);
            p.u64(b_tmp2.va);
            p.u32(1);
            p.u32(DIM as u32);
            p.u32(D_FF as u32);
            p.u32(TOP_K as u32);
            p.u32(LORA_RANK as u32);
            p.f32(LORA_SCALE);
            pool.launch_sync(
                bus,
                gr_chan,
                "hybrid_moe_swiglu",
                kvas[5],
                &kdescs[5],
                (1, 1, 1),
                (DIM as u32, 1, 1),
                p.as_bytes(),
            )?;
        }

        gpu_hist[pos * DIM..(pos + 1) * DIM].copy_from_slice(b_tmp2.as_f32_slice(DIM));
        let gpu_eids = b_eids.as_u32_slice(TOP_K);
        for k in 0..TOP_K {
            rep.router_expert_ids[pos][k] = gpu_eids[k];
        }

        // Mirror exact step on CPU FP64 reference
        cpu_rmsnorm_rope(
            &tok_c,
            b_g1.as_f32_slice(DIM),
            Some(b_cos.as_f32_slice(TOTAL_TOKENS * (HEAD_DIM / 2))),
            Some(b_sin.as_f32_slice(TOTAL_TOKENS * (HEAD_DIM / 2))),
            1,
            DIM,
            HEAD_DIM,
            pos,
            RMS_EPS as f64,
            &mut c1,
        );
        cpu_ssm_step(
            &c1,
            &tok_c,
            b_ssm_in.as_u16_slice((2 * n_hs + DIM + N_HEADS) * DIM),
            b_ssm_out.as_u16_slice(DIM * DIM),
            cpu_ssm,
            &mut c2,
        );
        cpu_rmsnorm_rope(
            &c2,
            b_g2.as_f32_slice(DIM),
            Some(b_cos.as_f32_slice(TOTAL_TOKENS * (HEAD_DIM / 2))),
            Some(b_sin.as_f32_slice(TOTAL_TOKENS * (HEAD_DIM / 2))),
            1,
            DIM,
            HEAD_DIM,
            pos,
            RMS_EPS as f64,
            &mut c3,
        );
        cpu_paged_attn_step(
            &c3,
            &c2,
            b_qkv.as_u16_slice(3 * DIM * DIM),
            b_wo.as_u16_slice(DIM * DIM),
            cpu_kv0,
            cpu_kv1,
            pos,
            &mut c4,
        );
        cpu_rmsnorm_rope(
            &c4,
            b_g3.as_f32_slice(DIM),
            None,
            None,
            1,
            DIM,
            HEAD_DIM,
            pos,
            RMS_EPS as f64,
            &mut c5,
        );
        let (c_ids, c_wts) = cpu_moe_router_topk(&c5, b_router.as_f32_slice(N_EXPERTS * DIM));
        if c_ids != rep.router_expert_ids[pos] {
            router_all_match = false;
        }
        cpu_moe_swiglu_step(
            &c5,
            &c4,
            &c_ids,
            &c_wts,
            b_wg.as_u16_slice(N_EXPERTS * D_FF * DIM),
            b_wu.as_u16_slice(N_EXPERTS * D_FF * DIM),
            b_wd.as_u16_slice(N_EXPERTS * DIM * D_FF),
            b_mla.as_f32_slice(LORA_RANK * DIM),
            b_mlb.as_f32_slice(DIM * LORA_RANK),
            &mut c_out,
        );
        cpu_hist[pos * DIM..(pos + 1) * DIM].copy_from_slice(&c_out);
    }
    rep.hybrid_total_us = bus.now_us().saturating_sub(t_hybrid_start);
    rep.router_exact_match = router_all_match;

    // Read back persistent VRAM state tensors via Copy Engine DMA
    ce_chan.copy_dma_1d(
        bus,
        VA_C_STATE_SSM,
        b_stage_ssm.va,
        (SSM_STATE_ELEMS * 4) as u32,
        "readback_vram_ssm",
    )?;
    ce_chan.copy_dma_1d(
        bus,
        VA_C_STATE_KV0,
        b_stage_kv0.va,
        (KV_PAGE_ELEMS * 4) as u32,
        "readback_vram_kv0",
    )?;
    ce_chan.copy_dma_1d(
        bus,
        VA_C_STATE_KV1,
        b_stage_kv1.va,
        (KV_PAGE_ELEMS * 4) as u32,
        "readback_vram_kv1",
    )?;
    fence(Ordering::Acquire);

    // Live FNV-1a-64 digests & honest CPU FP64 errors
    let gpu_hist_bytes = unsafe {
        core::slice::from_raw_parts(gpu_hist_ptr as *const u8, TOTAL_TOKENS * DIM * 4)
    };
    rep.final_hidden_fnv1a64 = fnv1a64(gpu_hist_bytes);
    let (h_mx, h_rl2) = error_metrics(gpu_hist, cpu_hist);
    rep.final_hidden_max_abs_err = h_mx;
    rep.final_hidden_rel_l2_err = h_rl2;

    let ssm_bytes = b_stage_ssm.as_u8_slice(SSM_STATE_ELEMS * 4);
    rep.ssm_state_fnv1a64 = fnv1a64(ssm_bytes);
    let (s_mx, s_rl2) = error_metrics(b_stage_ssm.as_f32_slice(SSM_STATE_ELEMS), cpu_ssm);
    rep.ssm_state_max_abs_err = s_mx;
    rep.ssm_state_rel_l2_err = s_rl2;

    let kv0_bytes = b_stage_kv0.as_u8_slice(KV_PAGE_ELEMS * 4);
    let kv1_bytes = b_stage_kv1.as_u8_slice(KV_PAGE_ELEMS * 4);
    rep.kv_page0_fnv1a64 = fnv1a64(kv0_bytes);
    rep.kv_page1_fnv1a64 = fnv1a64(kv1_bytes);
    // Combined FNV-1a-64 over kv0_bytes || kv1_bytes
    let mut h_kv = 0xcbf2_9ce4_8422_2325u64;
    for &b in kv0_bytes.iter().chain(kv1_bytes.iter()) {
        h_kv ^= b as u64;
        h_kv = h_kv.wrapping_mul(0x0100_0000_01b3);
    }
    rep.kv_pages_fnv1a64 = h_kv;

    // Combined KV pages FP64 error
    let mut kv_max = 0.0f64;
    let mut kv_num = 0.0f64;
    let mut kv_den = 0.0f64;
    for (&g, &r) in b_stage_kv0
        .as_f32_slice(KV_PAGE_ELEMS)
        .iter()
        .zip(cpu_kv0.iter())
        .chain(
            b_stage_kv1
                .as_f32_slice(KV_PAGE_ELEMS)
                .iter()
                .zip(cpu_kv1.iter()),
        )
    {
        let d = abs_f64((g as f64) - r);
        if d > kv_max {
            kv_max = d;
        }
        kv_num += d * d;
        kv_den += r * r;
    }
    rep.kv_pages_max_abs_err = kv_max;
    rep.kv_pages_rel_l2_err = if kv_den > 0.0 {
        sqrt_f64(kv_num / kv_den)
    } else {
        sqrt_f64(kv_num)
    };

    // Populate clean Horizon 3 CoW Hybrid State Tree handles
    let mut pages = [KvPageHandle::empty(); 4];
    pages[0] = KvPageHandle {
        page_index: 0,
        gpu_va: VA_C_STATE_KV0,
        vram_phys: vram_kv0_phys,
        bytes: (KV_PAGE_ELEMS * 4) as u32,
        fnv1a64: rep.kv_page0_fnv1a64,
    };
    pages[1] = KvPageHandle {
        page_index: 1,
        gpu_va: VA_C_STATE_KV1,
        vram_phys: vram_kv1_phys,
        bytes: (KV_PAGE_ELEMS * 4) as u32,
        fnv1a64: rep.kv_page1_fnv1a64,
    };
    rep.hybrid_state = HybridStateSnapshot {
        kv_pages: KvPageTableHandle {
            page_table_va: b_kv_pt.va,
            page_tokens: KV_PAGE_TOKENS as u32,
            num_pages: 2,
            pages,
        },
        ssm_state: SsmStateHandle {
            gpu_va: VA_C_STATE_SSM,
            vram_phys: vram_ssm_phys,
            bytes: (SSM_STATE_ELEMS * 4) as u32,
            n_heads: N_HEADS as u32,
            state_dim: STATE_DIM as u32,
            head_dim: HEAD_DIM as u32,
            fnv1a64: rep.ssm_state_fnv1a64,
        },
        tokens_committed: TOTAL_TOKENS as u32,
    };

    if !rep.router_exact_match {
        return Err(LimbError::VerificationMismatch {
            stage: "hybrid_moe_router",
            expected: 1,
            observed: 0,
        });
    }
    if rep.final_hidden_rel_l2_err >= 1e-4
        || rep.ssm_state_rel_l2_err >= 1e-4
        || rep.kv_pages_rel_l2_err >= 1e-4
    {
        return Err(LimbError::VerificationMismatch {
            stage: "hybrid_block_fp64_err",
            expected: 0,
            observed: rep.final_hidden_fnv1a64,
        });
    }

    rep.arena_bytes_used = arena.bytes_used();
    rep.last_stage = "stage_c_complete";
    Ok(())
}
