//! Horizon 4 Stage D (`V31`): Live Bare-Metal `0000:49:00.0` `vfio-pci` Production
//! `qwen4_sm120.cubin` `QMDV05_00` Compute Limb + Hardware Copy-Engine (`0xCAB5`)
//! VRAM-to-VRAM CoW SSM State Fork & Rollback.
//!
//! Pure `#![no_std]`: parses the unmodified production `target/qwen4_sm120.cubin`
//! ELF directly inside the PVH guest via `parse_cubin_kernel_spec`, loads each
//! kernel's `.text.<name>` with an explicit 4 KiB zeroed I$ prefetch guard page,
//! uploads deterministic inputs/weights to VRAM via `BLACKWELL_DMA_COPY_B` (`0xCAB5`),
//! dispatches `QMDV05_00` (`384 B`) on `BLACKWELL_COMPUTE_B` (`0xCEC0`), verifies
//! against live `#![no_std]` CPU FP64/FP32 references (zero hardcoded expected FNV
//! hashes), and executes GPU-resident VRAM-to-VRAM CoW SSM fork & rollback.

use core::ptr::write_volatile;
use core::sync::atomic::{fence, Ordering};

use crate::bindings_595_99_02::QmdV05_00;
use crate::bundle::{FwBundleView, SassKernelDesc};
use crate::channel::{read_ptimer_ns, GpfifoChannel};
use crate::gb202::DmaArena;
use crate::gmmu::{GmmuAperture, GmmuV3Space};
use crate::kernels_qwen4::{parse_cubin_kernel_spec, Sm120KernelSpec};
use crate::limb::{LimbError, MmioBus};
use crate::rm::RmClient;
use crate::stage_b::{build_qmd_v05, fnv1a64, invalidate_tlb, write_cb0};
use crate::stage_c::{abs_f64, exp_f64, sqrt_f64, XorShift64};

// ---------------------------------------------------------------------------
// Public Problem Sizes & Kernel Roster (shared with Plane C comparator!)
// ---------------------------------------------------------------------------
pub const STAGE_D_KERNEL_COUNT: usize = 6;

pub const STAGE_D_KERNEL_NAMES: [&str; STAGE_D_KERNEL_COUNT] = [
    "rmsnorm_sm120",
    "gemv_q4_k_sm120",
    "gemv_q6_k_sm120",
    "gemv_q8_0_sm120",
    "swiglu_mul_sm120",
    "gdn_recurrence_sm120",
];

pub const RMSNORM_N: usize = 2048;
pub const RMSNORM_EPS: f32 = 1e-6;

pub const GEMV_ROWS: usize = 64;
pub const GEMV_COLS: usize = 512;
pub const GEMV_Q4K_BYTES: usize = GEMV_ROWS * (GEMV_COLS / 256) * 144; // 18,432 B
pub const GEMV_Q6K_BYTES: usize = GEMV_ROWS * (GEMV_COLS / 256) * 210; // 26,880 B
pub const GEMV_Q80_BYTES: usize = GEMV_ROWS * (GEMV_COLS / 32) * 34; // 34,816 B

pub const SWIGLU_N: usize = 2048;

pub const GDN_V_HEADS: usize = 4;
pub const GDN_K_HEADS: usize = 2;
pub const GDN_HEAD_DIM: usize = 128;
pub const GDN_EPS: f32 = 1e-6;
pub const GDN_SSM_ELEMS: usize = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM; // 65,536 f32
pub const GDN_SSM_BYTES: usize = GDN_SSM_ELEMS * 4; // 262,144 B (256 KiB)
pub const GDN_Q_ELEMS: usize = GDN_K_HEADS * GDN_HEAD_DIM; // 256 f32
pub const GDN_V_ELEMS: usize = GDN_V_HEADS * GDN_HEAD_DIM; // 512 f32

// ---------------------------------------------------------------------------
// Disjoint Stage D GPU Virtual Address & VRAM Layout (0x3_0000_0000+)
// ---------------------------------------------------------------------------
const VRAM_STAGE_D_OFFSET: u64 = 20 * 1024 * 1024; // +20 MiB inside 48 MiB VidMem alloc (2 MiB aligned)
const VRAM_STAGE_D_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB single large page

const VA_D_CODE_BASE: u64 = 0x0000_0003_0000_0000;
const VA_D_CODE_STRIDE: u64 = 0x0001_0000; // 64 KiB per kernel slot

const VA_D_QMD_BASE: u64 = 0x0000_0003_0100_0000;
const VA_D_CB_BASE: u64 = 0x0000_0003_0110_0000;
const QMD_SLOTS: usize = 32;
const CB_SLOTS: usize = 32;
const QMD_STRIDE: usize = 512;

const VA_D_VRAM_BASE: u64 = 0x0000_0003_1000_0000;
const VA_D_STAGE_BASE: u64 = 0x0000_0003_2000_0000;
const STAGE_BUF_BYTES: usize = 512 * 1024; // 512 KiB reusable SysMemCoh staging

// VRAM offsets inside VA_D_VRAM_BASE (all 4 KiB-aligned; SSM buffers 64 KiB-aligned)
const OFF_RMS_X: u64 = 0x00_0000;
const OFF_RMS_W: u64 = 0x00_2000;
const OFF_RMS_OUT: u64 = 0x00_4000;

const OFF_GEMV_X: u64 = 0x01_0000;
const OFF_GEMV_BIAS: u64 = 0x01_1000;
const OFF_GEMV_OUT: u64 = 0x01_2000;
const OFF_GEMV_Q4K_W: u64 = 0x02_0000;
const OFF_GEMV_Q6K_W: u64 = 0x03_0000;
const OFF_GEMV_Q80_W: u64 = 0x04_0000;

const OFF_SWIGLU_GATE: u64 = 0x05_0000;
const OFF_SWIGLU_UP: u64 = 0x05_2000;

const OFF_GDN_Q: u64 = 0x06_0000;
const OFF_GDN_K: u64 = 0x06_1000;
const OFF_GDN_V: u64 = 0x06_2000;
const OFF_GDN_Z: u64 = 0x06_3000;
const OFF_GDN_ALPHA: u64 = 0x06_4000;
const OFF_GDN_BETA: u64 = 0x06_5000;
const OFF_GDN_SSM_A: u64 = 0x06_6000;
const OFF_GDN_DT_BIAS: u64 = 0x06_7000;
const OFF_GDN_SSM_NORM: u64 = 0x06_8000;
const OFF_GDN_Y_OUT: u64 = 0x06_9000;

const OFF_GDN_SSM_PARENT: u64 = 0x08_0000; // 256 KiB (64 KiB aligned)
const OFF_GDN_SSM_BRANCH: u64 = 0x0C_0000; // 256 KiB (64 KiB aligned)

// ---------------------------------------------------------------------------
// Structured Report Types
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, Copy)]
pub struct StageDKernelResult {
    pub name: &'static str,
    pub text_len: u64,
    pub reg_count: u32,
    pub barrier_count: u32,
    pub shared_mem_bytes: u32,
    pub param_cb_offset: u32,
    pub gpu_fnv1a64: u64,
    pub max_abs_err: f64,
    pub rel_l2_err: f64,
    pub gpu_ns: u64,
    pub passed: bool,
}

impl StageDKernelResult {
    pub const fn empty(name: &'static str) -> Self {
        Self {
            name,
            text_len: 0,
            reg_count: 0,
            barrier_count: 0,
            shared_mem_bytes: 0,
            param_cb_offset: 0,
            gpu_fnv1a64: 0,
            max_abs_err: 0.0,
            rel_l2_err: 0.0,
            gpu_ns: 0,
            passed: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StageDReport {
    pub last_stage: &'static str,
    pub error: Option<LimbError>,
    pub cubin_bytes: u64,
    pub kernels_parsed: u32,
    pub rmsnorm: StageDKernelResult,
    pub gemv_q4_k: StageDKernelResult,
    pub gemv_q6_k: StageDKernelResult,
    pub gemv_q8_0: StageDKernelResult,
    pub swiglu_mul: StageDKernelResult,
    pub gdn_step1: StageDKernelResult,
    pub gdn_step2: StageDKernelResult,
    // Hardware Copy-Engine (0xCAB5) VRAM-to-VRAM CoW SSM state fork & rollback
    pub cow_ssm_bytes: u64,
    pub cow_fork_v2v_ns: u64,
    pub cow_rollback_v2v_ns: u64,
    pub cow_parent_fnv_before: u64,
    pub cow_parent_fnv_after: u64,
    pub cow_branch_fnv_after: u64,
    pub cow_branch_fnv_restored: u64,
    pub cow_parent_max_abs_err: f64,
    pub cow_rollback_max_abs_err: f64,
    pub cow_parent_bit_exact: bool,
    pub cow_branch_diverged: bool,
    pub cow_rollback_bit_exact: bool,
    pub total_us: u64,
    pub diag_rc_except: u32,
    pub diag_rc_addr: u64,
}

impl StageDReport {
    pub const fn empty() -> Self {
        Self {
            last_stage: "init",
            error: None,
            cubin_bytes: 0,
            kernels_parsed: 0,
            rmsnorm: StageDKernelResult::empty("rmsnorm_sm120"),
            gemv_q4_k: StageDKernelResult::empty("gemv_q4_k_sm120"),
            gemv_q6_k: StageDKernelResult::empty("gemv_q6_k_sm120"),
            gemv_q8_0: StageDKernelResult::empty("gemv_q8_0_sm120"),
            swiglu_mul: StageDKernelResult::empty("swiglu_mul_sm120"),
            gdn_step1: StageDKernelResult::empty("gdn_recurrence_sm120"),
            gdn_step2: StageDKernelResult::empty("gdn_recurrence_sm120_step2"),
            cow_ssm_bytes: GDN_SSM_BYTES as u64,
            cow_fork_v2v_ns: 0,
            cow_rollback_v2v_ns: 0,
            cow_parent_fnv_before: 0,
            cow_parent_fnv_after: 0,
            cow_branch_fnv_after: 0,
            cow_branch_fnv_restored: 0,
            cow_parent_max_abs_err: 0.0,
            cow_rollback_max_abs_err: 0.0,
            cow_parent_bit_exact: false,
            cow_branch_diverged: false,
            cow_rollback_bit_exact: false,
            total_us: 0,
            diag_rc_except: 0,
            diag_rc_addr: 0,
        }
    }

    pub const fn all_passed(&self) -> bool {
        self.error.is_none()
            && self.cubin_bytes > 0
            && self.kernels_parsed == STAGE_D_KERNEL_COUNT as u32
            && self.rmsnorm.passed
            && self.gemv_q4_k.passed
            && self.gemv_q6_k.passed
            && self.gemv_q8_0.passed
            && self.swiglu_mul.passed
            && self.gdn_step1.passed
            && self.gdn_step2.passed
            && self.cow_parent_bit_exact
            && self.cow_branch_diverged
            && self.cow_rollback_bit_exact
            && self.cow_fork_v2v_ns > 0
            && self.cow_rollback_v2v_ns > 0
            && self.diag_rc_except == 0
    }
}

// ---------------------------------------------------------------------------
// Pure `#![no_std]` IEEE-754 FP16 & Natural Log Helpers
// ---------------------------------------------------------------------------

/// Convert IEEE-754 binary16 bits to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
        f32::from_bits(bits)
    } else if exp == 31 {
        let bits = sign | (0xFFu32 << 23) | (mant << 13);
        f32::from_bits(bits)
    } else {
        let bits = sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13);
        f32::from_bits(bits)
    }
}

/// Convert normal finite `f32` to IEEE-754 binary16 bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp > 15 {
        return sign | 0x7BFF; // clamp to max finite f16
    }
    if exp < -14 {
        return sign; // flush tiny values to signed zero
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let round = (mant + 0x0000_0FFF + ((mant >> 13) & 1)) >> 13;
    sign | (h_exp + (round as u16))
}

/// Pure `#![no_std]` natural logarithm `ln(x)` for `x > 0` using IEEE-754 exponent
/// extraction + `atanh` series (error `< 1e-15`).
pub fn ln_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    const LN2: f64 = core::f64::consts::LN_2;
    let bits = x.to_bits();
    let mut exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    // Normalize m into [sqrt(0.5), sqrt(2)] so |y| = |(m-1)/(m+1)| <= 0.1716
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = y;
    let mut k = 3u32;
    while k <= 21 {
        term *= y2;
        sum += term / (k as f64);
        k += 2;
    }
    2.0 * sum + (exp as f64) * LN2
}

#[inline]
fn rng_f32_range(rng: &mut XorShift64, lo: f32, hi: f32) -> f32 {
    let u = (rng.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0);
    lo + u * (hi - lo)
}

#[inline]
fn rng_u8(rng: &mut XorShift64) -> u8 {
    (rng.next_u64() >> 56) as u8
}

// ---------------------------------------------------------------------------
// Deterministic Input & Quantized Weight Generators (shared with Plane C!)
// ---------------------------------------------------------------------------

pub fn fill_rmsnorm_inputs(x: &mut [f32], w: &mut [f32]) {
    let mut rng = XorShift64::new(0x5631_0001_CAFE_0001);
    for v in x.iter_mut() {
        *v = rng_f32_range(&mut rng, -2.0, 2.0);
    }
    for v in w.iter_mut() {
        *v = rng_f32_range(&mut rng, 0.25, 1.75);
    }
}

pub fn fill_gemv_x(x: &mut [f32]) {
    let mut rng = XorShift64::new(0x5631_0002_CAFE_0002);
    for v in x.iter_mut() {
        *v = rng_f32_range(&mut rng, -1.5, 1.5);
    }
}

pub fn fill_gemv_q4_k_weights(w: &mut [u8]) {
    let mut rng = XorShift64::new(0x5631_0003_CAFE_0003);
    let n_blks = w.len() / 144;
    for b in 0..n_blks {
        let blk = &mut w[b * 144..(b + 1) * 144];
        let d = f32_to_f16(rng_f32_range(&mut rng, 0.005, 0.04));
        let dmin = f32_to_f16(rng_f32_range(&mut rng, 0.002, 0.02));
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin.to_le_bytes());
        for byte in &mut blk[4..144] {
            *byte = rng_u8(&mut rng);
        }
    }
}

pub fn fill_gemv_q6_k_weights(w: &mut [u8]) {
    let mut rng = XorShift64::new(0x5631_0004_CAFE_0004);
    let n_blks = w.len() / 210;
    for b in 0..n_blks {
        let blk = &mut w[b * 210..(b + 1) * 210];
        for byte in &mut blk[0..208] {
            *byte = rng_u8(&mut rng);
        }
        let d = f32_to_f16(rng_f32_range(&mut rng, 0.002, 0.02));
        blk[208..210].copy_from_slice(&d.to_le_bytes());
    }
}

pub fn fill_gemv_q8_0_weights(w: &mut [u8], bias: &mut [f32]) {
    let mut rng = XorShift64::new(0x5631_0005_CAFE_0005);
    let n_blks = w.len() / 34;
    for b in 0..n_blks {
        let blk = &mut w[b * 34..(b + 1) * 34];
        let d = f32_to_f16(rng_f32_range(&mut rng, 0.002, 0.02));
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for byte in &mut blk[2..34] {
            *byte = rng_u8(&mut rng);
        }
    }
    for v in bias.iter_mut() {
        *v = rng_f32_range(&mut rng, -0.5, 0.5);
    }
}

pub fn fill_swiglu_inputs(gate: &mut [f32], up: &mut [f32]) {
    let mut rng = XorShift64::new(0x5631_0006_CAFE_0006);
    for v in gate.iter_mut() {
        *v = rng_f32_range(&mut rng, -3.0, 3.0);
    }
    for v in up.iter_mut() {
        *v = rng_f32_range(&mut rng, -2.0, 2.0);
    }
}

pub fn fill_gdn_init_state(
    ssm: &mut [f32],
    ssm_a: &mut [f32],
    dt_bias: &mut [f32],
    ssm_norm: &mut [f32],
) {
    let mut rng = XorShift64::new(0x5631_0007_CAFE_0007);
    for v in ssm.iter_mut() {
        *v = rng_f32_range(&mut rng, -0.25, 0.25);
    }
    for v in ssm_a.iter_mut() {
        *v = rng_f32_range(&mut rng, -1.5, -0.2); // -exp(A_log) < 0
    }
    for v in dt_bias.iter_mut() {
        *v = rng_f32_range(&mut rng, -0.5, 0.5);
    }
    for v in ssm_norm.iter_mut() {
        *v = rng_f32_range(&mut rng, 0.5, 1.5);
    }
}

pub fn fill_gdn_step_inputs(
    step: u64,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    z: &mut [f32],
    alpha: &mut [f32],
    beta: &mut [f32],
) {
    let mut rng = XorShift64::new(0x5631_0008_CAFE_0008 ^ (step.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    for x in q.iter_mut() {
        *x = rng_f32_range(&mut rng, -1.5, 1.5);
    }
    for x in k.iter_mut() {
        *x = rng_f32_range(&mut rng, -1.5, 1.5);
    }
    for x in v.iter_mut() {
        *x = rng_f32_range(&mut rng, -1.5, 1.5);
    }
    for x in z.iter_mut() {
        *x = rng_f32_range(&mut rng, -2.0, 2.0);
    }
    for x in alpha.iter_mut() {
        *x = rng_f32_range(&mut rng, -1.0, 1.0);
    }
    for x in beta.iter_mut() {
        *x = rng_f32_range(&mut rng, -1.0, 1.0);
    }
}

// ---------------------------------------------------------------------------
// Live `#![no_std]` CPU FP64/FP32 References (Zero Hardcoded Output Hashes)
// ---------------------------------------------------------------------------

pub fn cpu_ref_rmsnorm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len();
    let mut sq = 0.0f64;
    for &v in x {
        let d = v as f64;
        sq += d * d;
    }
    let inv_rms = 1.0 / sqrt_f64(sq / (n as f64) + (eps as f64));
    for i in 0..n {
        out[i] = ((x[i] as f64) * inv_rms * (w[i] as f64)) as f32;
    }
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

pub fn cpu_ref_gemv_q4_k(w: &[u8], x: &[f32], out: &mut [f32], n_rows: usize, n_cols: usize) {
    let nb = n_cols / 256;
    let row_bytes = nb * 144;
    for row in 0..n_rows {
        let w_row = &w[row * row_bytes..(row + 1) * row_bytes];
        let mut acc = 0.0f64;
        for b in 0..nb {
            let blk = &w_row[b * 144..(b + 1) * 144];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            let xb = &x[b * 256..(b + 1) * 256];
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, scales);
                let d1 = d * (sc1 as f64);
                let min1 = dmin * (m1 as f64);
                let d2 = d * (sc2 as f64);
                let min2 = dmin * (m2 as f64);
                for lane in 0..32 {
                    let qb = qs[chunk * 32 + lane];
                    acc += (d1 * ((qb & 0x0F) as f64) - min1) * (xb[chunk * 64 + lane] as f64);
                    acc += (d2 * ((qb >> 4) as f64) - min2) * (xb[chunk * 64 + 32 + lane] as f64);
                }
            }
        }
        out[row] = acc as f32;
    }
}

pub fn cpu_ref_gemv_q6_k(w: &[u8], x: &[f32], out: &mut [f32], n_rows: usize, n_cols: usize) {
    let nb = n_cols / 256;
    let row_bytes = nb * 210;
    for row in 0..n_rows {
        let w_row = &w[row * row_bytes..(row + 1) * row_bytes];
        let mut acc = 0.0f64;
        for b in 0..nb {
            let blk = &w_row[b * 210..(b + 1) * 210];
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
            for half in 0..2 {
                let ql = &blk[half * 64..half * 64 + 64];
                let qh = &blk[128 + half * 32..128 + half * 32 + 32];
                let sc = &blk[192 + half * 8..192 + half * 8 + 8];
                let xh = &x[b * 256 + half * 128..b * 256 + half * 128 + 128];
                for lane in 0..32 {
                    let is = lane >> 4;
                    let qhl = qh[lane];
                    let q1 = (((ql[lane] & 0x0F) | ((qhl & 0x03) << 4)) as i32) - 32;
                    let q2 = (((ql[lane + 32] & 0x0F) | (((qhl >> 2) & 0x03) << 4)) as i32) - 32;
                    let q3 = (((ql[lane] >> 4) | (((qhl >> 4) & 0x03) << 4)) as i32) - 32;
                    let q4 = (((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03) << 4)) as i32) - 32;
                    let s0 = (sc[is] as i8) as f64;
                    let s2 = (sc[is + 2] as i8) as f64;
                    let s4 = (sc[is + 4] as i8) as f64;
                    let s6 = (sc[is + 6] as i8) as f64;
                    acc += d
                        * (s0 * (q1 as f64) * (xh[lane] as f64)
                            + s2 * (q2 as f64) * (xh[lane + 32] as f64)
                            + s4 * (q3 as f64) * (xh[lane + 64] as f64)
                            + s6 * (q4 as f64) * (xh[lane + 96] as f64));
                }
            }
        }
        out[row] = acc as f32;
    }
}

pub fn cpu_ref_gemv_q8_0(
    w: &[u8],
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    n_rows: usize,
    n_cols: usize,
) {
    let nb = n_cols / 32;
    let row_bytes = nb * 34;
    for row in 0..n_rows {
        let w_row = &w[row * row_bytes..(row + 1) * row_bytes];
        let mut acc = 0.0f64;
        for b in 0..nb {
            let blk = &w_row[b * 34..(b + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
            for lane in 0..32 {
                let q = (blk[2 + lane] as i8) as f64;
                acc += d * q * (x[b * 32 + lane] as f64);
            }
        }
        if let Some(bv) = bias {
            acc += bv[row] as f64;
        }
        out[row] = acc as f32;
    }
}

pub fn cpu_ref_swiglu_mul(gate: &mut [f32], up: &[f32]) {
    for i in 0..gate.len() {
        let g = gate[i] as f64;
        let silu = g / (1.0 + exp_f64(-g));
        gate[i] = (silu * (up[i] as f64)) as f32;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_ref_gdn_recurrence(
    ssm_state: &mut [f32],
    q_raw: &[f32],
    k_raw: &[f32],
    v_raw: &[f32],
    z_gate: &[f32],
    alpha: &[f32],
    beta: &[f32],
    ssm_a: &[f32],
    dt_bias: &[f32],
    ssm_norm: &[f32],
    y_out: &mut [f32],
    num_v_heads: usize,
    num_k_heads: usize,
    eps: f32,
) {
    let mut sq = [0.0f64; GDN_HEAD_DIM];
    let mut sk = [0.0f64; GDN_HEAD_DIM];
    let mut sy = [0.0f64; GDN_HEAD_DIM];
    let inv_sqrt_128 = 1.0 / sqrt_f64(128.0);
    for h in 0..num_v_heads {
        let grp = h % num_k_heads;
        let mut qsq = 0.0f64;
        let mut ksq = 0.0f64;
        for r in 0..GDN_HEAD_DIM {
            let qv = q_raw[grp * GDN_HEAD_DIM + r] as f64;
            let kv = k_raw[grp * GDN_HEAD_DIM + r] as f64;
            qsq += qv * qv;
            ksq += kv * kv;
        }
        let q_inv = (1.0 / sqrt_f64(qsq + (eps as f64))) * inv_sqrt_128;
        let k_inv = 1.0 / sqrt_f64(ksq + (eps as f64));
        for r in 0..GDN_HEAD_DIM {
            sq[r] = (q_raw[grp * GDN_HEAD_DIM + r] as f64) * q_inv;
            sk[r] = (k_raw[grp * GDN_HEAD_DIM + r] as f64) * k_inv;
        }
        let sp_in = (alpha[h] as f64) + (dt_bias[h] as f64);
        let sp = if sp_in > 20.0 {
            sp_in
        } else {
            ln_f64(1.0 + exp_f64(sp_in))
        };
        let decay = exp_f64(sp * (ssm_a[h] as f64));
        let lr = 1.0 / (1.0 + exp_f64(-(beta[h] as f64)));

        let mut ysq = 0.0f64;
        for r in 0..GDN_HEAD_DIM {
            let base = (h * GDN_HEAD_DIM + r) * GDN_HEAD_DIM;
            let mut pred = 0.0f64;
            for c in 0..GDN_HEAD_DIM {
                let nv = (ssm_state[base + c] as f64) * decay;
                ssm_state[base + c] = nv as f32;
                pred += nv * sk[c];
            }
            let vr = v_raw[h * GDN_HEAD_DIM + r] as f64;
            let delta = lr * (vr - pred);
            let mut yr = 0.0f64;
            for c in 0..GDN_HEAD_DIM {
                let nv = (ssm_state[base + c] as f64) + delta * sk[c];
                ssm_state[base + c] = nv as f32;
                yr += nv * sq[c];
            }
            sy[r] = yr;
            ysq += yr * yr;
        }
        let y_inv_rms = 1.0 / sqrt_f64(ysq / (GDN_HEAD_DIM as f64) + (eps as f64));
        for r in 0..GDN_HEAD_DIM {
            let z = z_gate[h * GDN_HEAD_DIM + r] as f64;
            let sig = 1.0 / (1.0 + exp_f64(-z));
            y_out[h * GDN_HEAD_DIM + r] = (sy[r] * y_inv_rms * (ssm_norm[r] as f64) * sig) as f32;
        }
    }
}

pub fn error_metrics_f32(gpu: &[f32], cpu: &[f32]) -> (f64, f64) {
    let n = gpu.len().min(cpu.len());
    let mut max_abs = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for i in 0..n {
        let g = gpu[i] as f64;
        let c = cpu[i] as f64;
        if !g.is_finite() || !c.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        let d = abs_f64(g - c);
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += d * d;
        ref_sq += c * c;
    }
    let rel = if ref_sq > 0.0 {
        sqrt_f64(diff_sq / ref_sq)
    } else {
        sqrt_f64(diff_sq)
    };
    (max_abs, rel)
}

#[inline]
pub fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

// ---------------------------------------------------------------------------
// Internal QMD & Param Packing Helpers
// ---------------------------------------------------------------------------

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
    fn i32(&mut self, v: i32) {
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

struct StageDQmdPool {
    qmd_ptr: *mut u8,
    cb_ptr: *mut u8,
    slot: usize,
}

impl StageDQmdPool {
    #[allow(clippy::too_many_arguments)]
    fn launch_timed_ns<M: MmioBus>(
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

        let qmd_va = VA_D_QMD_BASE + (q_idx * QMD_STRIDE) as u64;
        let cb_va = VA_D_CB_BASE + (c_idx * 4096) as u64;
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
        let t0 = read_ptimer_ns(bus);
        chan.dispatch_qmd_async(bus, qmd_va);
        chan.wait_sem(bus, stage, seq, 4_000_000)?;
        let t1 = read_ptimer_ns(bus);
        fence(Ordering::Acquire);
        Ok(t1.saturating_sub(t0))
    }
}

#[inline]
fn align4k(n: usize) -> usize {
    (n + 4095) & !4095
}

/// Upload `len_bytes` from `stage_ptr` (`VA_D_STAGE_BASE`) to `vram_va` via `BLACKWELL_DMA_COPY_B`.
fn h2d_copy<M: MmioBus>(
    bus: &M,
    ce_chan: &mut GpfifoChannel,
    vram_va: u64,
    len_bytes: usize,
    stage: &'static str,
) -> Result<u64, LimbError> {
    fence(Ordering::SeqCst);
    ce_chan.copy_dma_bulk_ns(bus, VA_D_STAGE_BASE, vram_va, len_bytes as u32, stage)
}

/// Download `len_bytes` from `vram_va` to `stage_ptr` (`VA_D_STAGE_BASE`) via `BLACKWELL_DMA_COPY_B`.
fn d2h_copy<M: MmioBus>(
    bus: &M,
    ce_chan: &mut GpfifoChannel,
    vram_va: u64,
    len_bytes: usize,
    stage: &'static str,
) -> Result<u64, LimbError> {
    let ns = ce_chan.copy_dma_bulk_ns(bus, vram_va, VA_D_STAGE_BASE, len_bytes as u32, stage)?;
    fence(Ordering::Acquire);
    Ok(ns)
}

fn fill_result_meta(dst: &mut StageDKernelResult, spec: &Sm120KernelSpec) {
    dst.text_len = spec.text_len;
    dst.reg_count = spec.reg_count;
    dst.barrier_count = spec.barrier_count;
    dst.shared_mem_bytes = spec.shared_mem_bytes;
    dst.param_cb_offset = spec.param_cb_offset;
}

/// Execute Horizon 4 Stage D (`V31`): live in-guest parsing and `QMDV05_00` dispatch
/// of 6 production kernels from unmodified `qwen4_sm120.cubin` on bare-metal `GB202`,
/// plus hardware Copy-Engine (`0xCAB5`) VRAM-to-VRAM CoW SSM state fork & rollback.
#[allow(clippy::too_many_arguments)]
pub fn run_stage_d<M: MmioBus>(
    bus: &M,
    rm: &mut RmClient<'_>,
    gmmu: &mut GmmuV3Space,
    arena: &mut DmaArena,
    ce_chan: &mut GpfifoChannel,
    gr_chan: &mut GpfifoChannel,
    bundle: &FwBundleView<'_>,
    vram_base_phys: u64,
    rep: &mut StageDReport,
) -> Result<(), LimbError> {
    let t_start = bus.now_us();
    let cubin = bundle.qwen4_cubin().ok_or(LimbError::InvalidFirmwareBundle(
        "bundle missing qwen4_sm120.cubin payload",
    ))?;
    rep.cubin_bytes = cubin.len() as u64;
    rep.last_stage = "parse_cubin";

    // 1. Parse all 6 production kernels live from the packed unmodified ELF CUBIN
    let mut specs = [Sm120KernelSpec {
        text_off: 0,
        text_len: 0,
        reg_count: 0,
        barrier_count: 0,
        shared_mem_bytes: 0,
        param_cb_offset: 0x380,
        param_total_bytes: 0,
        param_count: 0,
        params: [crate::kernels_qwen4::Sm120KernelParam::zeroed(); crate::kernels_qwen4::MAX_KERNEL_PARAMS],
    }; STAGE_D_KERNEL_COUNT];
    let mut code_vas = [0u64; STAGE_D_KERNEL_COUNT];

    for (idx, &kname) in STAGE_D_KERNEL_NAMES.iter().enumerate() {
        let spec = parse_cubin_kernel_spec(cubin, kname)
            .map_err(LimbError::InvalidFirmwareBundle)?;
        specs[idx] = spec;

        // Allocate `.text.<name>` rounded up to 4 KiB + 4 KiB zeroed I$ prefetch guard page
        let text_slice = &cubin[spec.text_off as usize..(spec.text_off + spec.text_len) as usize];
        let map_bytes = align4k(text_slice.len()) + 4096;
        let (code_ptr, code_phys) = arena.alloc_pages(map_bytes)?;
        unsafe {
            core::ptr::write_bytes(code_ptr, 0, map_bytes);
            core::ptr::copy_nonoverlapping(text_slice.as_ptr(), code_ptr, text_slice.len());
        }
        let va = VA_D_CODE_BASE + (idx as u64) * VA_D_CODE_STRIDE;
        gmmu.map_range_4k(arena, va, code_phys, map_bytes as u64, GmmuAperture::SysMemCoh, false)?;
        code_vas[idx] = va;
    }
    rep.kernels_parsed = STAGE_D_KERNEL_COUNT as u32;
    fill_result_meta(&mut rep.rmsnorm, &specs[0]);
    fill_result_meta(&mut rep.gemv_q4_k, &specs[1]);
    fill_result_meta(&mut rep.gemv_q6_k, &specs[2]);
    fill_result_meta(&mut rep.gemv_q8_0, &specs[3]);
    fill_result_meta(&mut rep.swiglu_mul, &specs[4]);
    fill_result_meta(&mut rep.gdn_step1, &specs[5]);
    fill_result_meta(&mut rep.gdn_step2, &specs[5]);
    rep.last_stage = "code_mapped";

    // 2. Map QMD pool, CB0 pool, 512 KiB SysMemCoh staging buffer, and 2 MiB VidMem pool
    let (qmd_ptr, qmd_phys) = arena.alloc_pages(QMD_SLOTS * QMD_STRIDE)?;
    let (cb_ptr, cb_phys) = arena.alloc_pages(CB_SLOTS * 4096)?;
    let (stage_ptr, stage_phys) = arena.alloc_pages(STAGE_BUF_BYTES)?;
    gmmu.map_range_4k(
        arena,
        VA_D_QMD_BASE,
        qmd_phys,
        (QMD_SLOTS * QMD_STRIDE) as u64,
        GmmuAperture::SysMemCoh,
        false,
    )?;
    gmmu.map_range_4k(
        arena,
        VA_D_CB_BASE,
        cb_phys,
        (CB_SLOTS * 4096) as u64,
        GmmuAperture::SysMemCoh,
        false,
    )?;
    gmmu.map_range_4k(
        arena,
        VA_D_STAGE_BASE,
        stage_phys,
        STAGE_BUF_BYTES as u64,
        GmmuAperture::SysMemCoh,
        false,
    )?;
    gmmu.map_range_2m(
        arena,
        VA_D_VRAM_BASE,
        vram_base_phys + VRAM_STAGE_D_OFFSET,
        VRAM_STAGE_D_BYTES,
        GmmuAperture::VidMem,
        true,
    )?;
    invalidate_tlb(bus, rm)?;

    // Allocate CPU-only scratch pages from DmaArena so we never overflow the bare-metal stack!
    let (scratch_a_ptr, _) = arena.alloc_pages(GDN_SSM_BYTES)?; // 256 KiB (CPU SSM ref / weights)
    let (scratch_b_ptr, _) = arena.alloc_pages(GDN_SSM_BYTES)?; // 256 KiB (parent snapshot)
    let (scratch_c_ptr, _) = arena.alloc_pages(64 * 1024)?; // 64 KiB (aux vectors)

    let mut qmds = StageDQmdPool {
        qmd_ptr,
        cb_ptr,
        slot: 0,
    };

    // -----------------------------------------------------------------------
    // Kernel 1: `rmsnorm_sm120` (N = 2048, grid = (1,1,1), block = (256,1,1))
    // -----------------------------------------------------------------------
    rep.last_stage = "rmsnorm_sm120";
    {
        let x_cpu = unsafe { core::slice::from_raw_parts_mut(scratch_c_ptr as *mut f32, RMSNORM_N) };
        let w_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(8192) as *mut f32, RMSNORM_N)
        };
        let ref_out = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(16384) as *mut f32, RMSNORM_N)
        };
        fill_rmsnorm_inputs(x_cpu, w_cpu);
        cpu_ref_rmsnorm(x_cpu, w_cpu, ref_out, RMSNORM_EPS);

        let stage_f32 = unsafe { core::slice::from_raw_parts_mut(stage_ptr as *mut f32, RMSNORM_N) };
        stage_f32.copy_from_slice(x_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_RMS_X, RMSNORM_N * 4, "v31_rms_x_h2d")?;
        stage_f32.copy_from_slice(w_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_RMS_W, RMSNORM_N * 4, "v31_rms_w_h2d")?;

        let mut p = ParamBuf::new();
        p.u64(VA_D_VRAM_BASE + OFF_RMS_X);
        p.u64(VA_D_VRAM_BASE + OFF_RMS_W);
        p.u64(VA_D_VRAM_BASE + OFF_RMS_OUT);
        p.i32(RMSNORM_N as i32);
        p.f32(RMSNORM_EPS);
        let desc = specs[0].to_sass_desc();
        rep.rmsnorm.gpu_ns = qmds.launch_timed_ns(
            bus,
            gr_chan,
            "v31_rmsnorm",
            code_vas[0],
            &desc,
            (1, 1, 1),
            (256, 1, 1),
            p.as_bytes(),
        )?;

        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_RMS_OUT, RMSNORM_N * 4, "v31_rms_out_d2h")?;
        let gpu_out = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, RMSNORM_N) };
        let (max_abs, rel_l2) = error_metrics_f32(gpu_out, ref_out);
        rep.rmsnorm.gpu_fnv1a64 = fnv1a64(f32_slice_as_bytes(gpu_out));
        rep.rmsnorm.max_abs_err = max_abs;
        rep.rmsnorm.rel_l2_err = rel_l2;
        rep.rmsnorm.passed = rel_l2 < 1e-4;
    }

    // Shared GEMV input vector `x[512]`
    let gemv_x_cpu = unsafe { core::slice::from_raw_parts_mut(scratch_c_ptr as *mut f32, GEMV_COLS) };
    fill_gemv_x(gemv_x_cpu);
    {
        let stage_f32 = unsafe { core::slice::from_raw_parts_mut(stage_ptr as *mut f32, GEMV_COLS) };
        stage_f32.copy_from_slice(gemv_x_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GEMV_X, GEMV_COLS * 4, "v31_gemv_x_h2d")?;
    }

    // -----------------------------------------------------------------------
    // Kernel 2: `gemv_q4_k_sm120` (64x512, grid=(16,1,1), block=(128,1,1))
    // -----------------------------------------------------------------------
    rep.last_stage = "gemv_q4_k_sm120";
    {
        let w_cpu = unsafe { core::slice::from_raw_parts_mut(scratch_a_ptr, GEMV_Q4K_BYTES) };
        let ref_out = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(8192) as *mut f32, GEMV_ROWS)
        };
        fill_gemv_q4_k_weights(w_cpu);
        cpu_ref_gemv_q4_k(w_cpu, gemv_x_cpu, ref_out, GEMV_ROWS, GEMV_COLS);

        let stage_u8 = unsafe { core::slice::from_raw_parts_mut(stage_ptr, GEMV_Q4K_BYTES) };
        stage_u8.copy_from_slice(w_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GEMV_Q4K_W, GEMV_Q4K_BYTES, "v31_q4k_w_h2d")?;

        let mut p = ParamBuf::new();
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_Q4K_W);
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_X);
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_OUT);
        p.i32(GEMV_ROWS as i32);
        p.i32(GEMV_COLS as i32);
        let desc = specs[1].to_sass_desc();
        rep.gemv_q4_k.gpu_ns = qmds.launch_timed_ns(
            bus,
            gr_chan,
            "v31_gemv_q4_k",
            code_vas[1],
            &desc,
            ((GEMV_ROWS / 4) as u32, 1, 1),
            (128, 1, 1),
            p.as_bytes(),
        )?;

        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GEMV_OUT, GEMV_ROWS * 4, "v31_q4k_out_d2h")?;
        let gpu_out = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GEMV_ROWS) };
        let (max_abs, rel_l2) = error_metrics_f32(gpu_out, ref_out);
        rep.gemv_q4_k.gpu_fnv1a64 = fnv1a64(f32_slice_as_bytes(gpu_out));
        rep.gemv_q4_k.max_abs_err = max_abs;
        rep.gemv_q4_k.rel_l2_err = rel_l2;
        rep.gemv_q4_k.passed = rel_l2 < 1e-4;
    }

    // -----------------------------------------------------------------------
    // Kernel 3: `gemv_q6_k_sm120` (64x512, grid=(16,1,1), block=(128,1,1))
    // -----------------------------------------------------------------------
    rep.last_stage = "gemv_q6_k_sm120";
    {
        let w_cpu = unsafe { core::slice::from_raw_parts_mut(scratch_a_ptr, GEMV_Q6K_BYTES) };
        let ref_out = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(8192) as *mut f32, GEMV_ROWS)
        };
        fill_gemv_q6_k_weights(w_cpu);
        cpu_ref_gemv_q6_k(w_cpu, gemv_x_cpu, ref_out, GEMV_ROWS, GEMV_COLS);

        let stage_u8 = unsafe { core::slice::from_raw_parts_mut(stage_ptr, GEMV_Q6K_BYTES) };
        stage_u8.copy_from_slice(w_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GEMV_Q6K_W, GEMV_Q6K_BYTES, "v31_q6k_w_h2d")?;

        let mut p = ParamBuf::new();
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_Q6K_W);
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_X);
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_OUT);
        p.i32(GEMV_ROWS as i32);
        p.i32(GEMV_COLS as i32);
        let desc = specs[2].to_sass_desc();
        rep.gemv_q6_k.gpu_ns = qmds.launch_timed_ns(
            bus,
            gr_chan,
            "v31_gemv_q6_k",
            code_vas[2],
            &desc,
            ((GEMV_ROWS / 4) as u32, 1, 1),
            (128, 1, 1),
            p.as_bytes(),
        )?;

        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GEMV_OUT, GEMV_ROWS * 4, "v31_q6k_out_d2h")?;
        let gpu_out = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GEMV_ROWS) };
        let (max_abs, rel_l2) = error_metrics_f32(gpu_out, ref_out);
        rep.gemv_q6_k.gpu_fnv1a64 = fnv1a64(f32_slice_as_bytes(gpu_out));
        rep.gemv_q6_k.max_abs_err = max_abs;
        rep.gemv_q6_k.rel_l2_err = rel_l2;
        rep.gemv_q6_k.passed = rel_l2 < 1e-4;
    }

    // -----------------------------------------------------------------------
    // Kernel 4: `gemv_q8_0_sm120` (64x512 + bias, grid=(16,1,1), block=(128,1,1))
    // -----------------------------------------------------------------------
    rep.last_stage = "gemv_q8_0_sm120";
    {
        let w_cpu = unsafe { core::slice::from_raw_parts_mut(scratch_a_ptr, GEMV_Q80_BYTES) };
        let bias_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(4096) as *mut f32, GEMV_ROWS)
        };
        let ref_out = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(8192) as *mut f32, GEMV_ROWS)
        };
        fill_gemv_q8_0_weights(w_cpu, bias_cpu);
        cpu_ref_gemv_q8_0(w_cpu, gemv_x_cpu, Some(bias_cpu), ref_out, GEMV_ROWS, GEMV_COLS);

        let stage_u8 = unsafe { core::slice::from_raw_parts_mut(stage_ptr, GEMV_Q80_BYTES) };
        stage_u8.copy_from_slice(w_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GEMV_Q80_W, GEMV_Q80_BYTES, "v31_q80_w_h2d")?;
        let stage_bias = unsafe { core::slice::from_raw_parts_mut(stage_ptr as *mut f32, GEMV_ROWS) };
        stage_bias.copy_from_slice(bias_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GEMV_BIAS, GEMV_ROWS * 4, "v31_q80_b_h2d")?;

        let mut p = ParamBuf::new();
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_Q80_W);
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_X);
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_BIAS);
        p.u64(VA_D_VRAM_BASE + OFF_GEMV_OUT);
        p.i32(GEMV_ROWS as i32);
        p.i32(GEMV_COLS as i32);
        let desc = specs[3].to_sass_desc();
        rep.gemv_q8_0.gpu_ns = qmds.launch_timed_ns(
            bus,
            gr_chan,
            "v31_gemv_q8_0",
            code_vas[3],
            &desc,
            ((GEMV_ROWS / 4) as u32, 1, 1),
            (128, 1, 1),
            p.as_bytes(),
        )?;

        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GEMV_OUT, GEMV_ROWS * 4, "v31_q80_out_d2h")?;
        let gpu_out = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GEMV_ROWS) };
        let (max_abs, rel_l2) = error_metrics_f32(gpu_out, ref_out);
        rep.gemv_q8_0.gpu_fnv1a64 = fnv1a64(f32_slice_as_bytes(gpu_out));
        rep.gemv_q8_0.max_abs_err = max_abs;
        rep.gemv_q8_0.rel_l2_err = rel_l2;
        rep.gemv_q8_0.passed = rel_l2 < 1e-4;
    }

    // -----------------------------------------------------------------------
    // Kernel 5: `swiglu_mul_sm120` (N = 2048, grid=(8,1,1), block=(256,1,1))
    // -----------------------------------------------------------------------
    rep.last_stage = "swiglu_mul_sm120";
    {
        let gate_cpu = unsafe { core::slice::from_raw_parts_mut(scratch_c_ptr as *mut f32, SWIGLU_N) };
        let up_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(8192) as *mut f32, SWIGLU_N)
        };
        fill_swiglu_inputs(gate_cpu, up_cpu);

        let stage_f32 = unsafe { core::slice::from_raw_parts_mut(stage_ptr as *mut f32, SWIGLU_N) };
        stage_f32.copy_from_slice(gate_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_SWIGLU_GATE, SWIGLU_N * 4, "v31_swi_g_h2d")?;
        stage_f32.copy_from_slice(up_cpu);
        h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_SWIGLU_UP, SWIGLU_N * 4, "v31_swi_u_h2d")?;

        cpu_ref_swiglu_mul(gate_cpu, up_cpu);

        let mut p = ParamBuf::new();
        p.u64(VA_D_VRAM_BASE + OFF_SWIGLU_GATE);
        p.u64(VA_D_VRAM_BASE + OFF_SWIGLU_UP);
        p.i32(SWIGLU_N as i32);
        let desc = specs[4].to_sass_desc();
        rep.swiglu_mul.gpu_ns = qmds.launch_timed_ns(
            bus,
            gr_chan,
            "v31_swiglu_mul",
            code_vas[4],
            &desc,
            ((SWIGLU_N / 256) as u32, 1, 1),
            (256, 1, 1),
            p.as_bytes(),
        )?;

        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_SWIGLU_GATE, SWIGLU_N * 4, "v31_swi_out_d2h")?;
        let gpu_out = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, SWIGLU_N) };
        let (max_abs, rel_l2) = error_metrics_f32(gpu_out, gate_cpu);
        rep.swiglu_mul.gpu_fnv1a64 = fnv1a64(f32_slice_as_bytes(gpu_out));
        rep.swiglu_mul.max_abs_err = max_abs;
        rep.swiglu_mul.rel_l2_err = rel_l2;
        rep.swiglu_mul.passed = rel_l2 < 1e-4;
    }

    // -----------------------------------------------------------------------
    // Kernel 6 + CoW Fork/Rollback: `gdn_recurrence_sm120` (4 v-heads, 2 k-heads, 128 dim)
    // -----------------------------------------------------------------------
    rep.last_stage = "gdn_recurrence_step1";
    {
        let ssm_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_a_ptr as *mut f32, GDN_SSM_ELEMS)
        };
        let parent_snap = unsafe {
            core::slice::from_raw_parts_mut(scratch_b_ptr as *mut f32, GDN_SSM_ELEMS)
        };
        let q_cpu = unsafe { core::slice::from_raw_parts_mut(scratch_c_ptr as *mut f32, GDN_Q_ELEMS) };
        let k_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(4096) as *mut f32, GDN_Q_ELEMS)
        };
        let v_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(8192) as *mut f32, GDN_V_ELEMS)
        };
        let z_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(12288) as *mut f32, GDN_V_ELEMS)
        };
        let alpha_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(16384) as *mut f32, GDN_V_HEADS)
        };
        let beta_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(16640) as *mut f32, GDN_V_HEADS)
        };
        let ssm_a_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(16896) as *mut f32, GDN_V_HEADS)
        };
        let dt_bias_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(17152) as *mut f32, GDN_V_HEADS)
        };
        let ssm_norm_cpu = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(20480) as *mut f32, GDN_HEAD_DIM)
        };
        let y_ref = unsafe {
            core::slice::from_raw_parts_mut(scratch_c_ptr.add(24576) as *mut f32, GDN_V_ELEMS)
        };

        fill_gdn_init_state(ssm_cpu, ssm_a_cpu, dt_bias_cpu, ssm_norm_cpu);
        fill_gdn_step_inputs(1, q_cpu, k_cpu, v_cpu, z_cpu, alpha_cpu, beta_cpu);

        // Upload initial SSM state + constant head params + step 1 inputs to VRAM
        let upload_f32 = |bus: &M, ce_chan: &mut GpfifoChannel, data: &[f32], off: u64, tag: &'static str| -> Result<(), LimbError> {
            let dst = unsafe { core::slice::from_raw_parts_mut(stage_ptr as *mut f32, data.len()) };
            dst.copy_from_slice(data);
            h2d_copy(bus, ce_chan, VA_D_VRAM_BASE + off, data.len() * 4, tag)?;
            Ok(())
        };
        upload_f32(bus, ce_chan, ssm_cpu, OFF_GDN_SSM_PARENT, "v31_gdn_ssm_h2d")?;
        upload_f32(bus, ce_chan, ssm_a_cpu, OFF_GDN_SSM_A, "v31_gdn_a_h2d")?;
        upload_f32(bus, ce_chan, dt_bias_cpu, OFF_GDN_DT_BIAS, "v31_gdn_dt_h2d")?;
        upload_f32(bus, ce_chan, ssm_norm_cpu, OFF_GDN_SSM_NORM, "v31_gdn_norm_h2d")?;
        upload_f32(bus, ce_chan, q_cpu, OFF_GDN_Q, "v31_gdn_q1_h2d")?;
        upload_f32(bus, ce_chan, k_cpu, OFF_GDN_K, "v31_gdn_k1_h2d")?;
        upload_f32(bus, ce_chan, v_cpu, OFF_GDN_V, "v31_gdn_v1_h2d")?;
        upload_f32(bus, ce_chan, z_cpu, OFF_GDN_Z, "v31_gdn_z1_h2d")?;
        upload_f32(bus, ce_chan, alpha_cpu, OFF_GDN_ALPHA, "v31_gdn_al1_h2d")?;
        upload_f32(bus, ce_chan, beta_cpu, OFF_GDN_BETA, "v31_gdn_be1_h2d")?;

        cpu_ref_gdn_recurrence(
            ssm_cpu,
            q_cpu,
            k_cpu,
            v_cpu,
            z_cpu,
            alpha_cpu,
            beta_cpu,
            ssm_a_cpu,
            dt_bias_cpu,
            ssm_norm_cpu,
            y_ref,
            GDN_V_HEADS,
            GDN_K_HEADS,
            GDN_EPS,
        );

        let build_gdn_params = |ssm_va: u64| -> ParamBuf {
            let mut p = ParamBuf::new();
            p.u64(ssm_va);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_Q);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_K);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_V);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_Z);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_ALPHA);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_BETA);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_SSM_A);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_DT_BIAS);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_SSM_NORM);
            p.u64(VA_D_VRAM_BASE + OFF_GDN_Y_OUT);
            p.i32(GDN_K_HEADS as i32);
            p.f32(GDN_EPS);
            p
        };

        let desc = specs[5].to_sass_desc();
        let p1 = build_gdn_params(VA_D_VRAM_BASE + OFF_GDN_SSM_PARENT);
        rep.gdn_step1.gpu_ns = qmds.launch_timed_ns(
            bus,
            gr_chan,
            "v31_gdn_step1",
            code_vas[5],
            &desc,
            (GDN_V_HEADS as u32, 1, 1),
            (GDN_HEAD_DIM as u32, 1, 1),
            p1.as_bytes(),
        )?;

        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GDN_Y_OUT, GDN_V_ELEMS * 4, "v31_gdn_y1_d2h")?;
        let gpu_y1 = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GDN_V_ELEMS) };
        let (max_abs, rel_l2) = error_metrics_f32(gpu_y1, y_ref);
        rep.gdn_step1.gpu_fnv1a64 = fnv1a64(f32_slice_as_bytes(gpu_y1));
        rep.gdn_step1.max_abs_err = max_abs;
        rep.gdn_step1.rel_l2_err = rel_l2;
        rep.gdn_step1.passed = rel_l2 < 1e-4;

        // Snapshot `ssm_parent` before CoW fork
        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GDN_SSM_PARENT, GDN_SSM_BYTES, "v31_cow_p0_d2h")?;
        let gpu_parent0 = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GDN_SSM_ELEMS) };
        parent_snap.copy_from_slice(gpu_parent0);
        rep.cow_parent_fnv_before = fnv1a64(f32_slice_as_bytes(parent_snap));

        // Hardware Copy-Engine (0xCAB5) VRAM-to-VRAM CoW Fork (`ssm_parent -> ssm_branch`)
        rep.last_stage = "cow_v2v_fork";
        rep.cow_fork_v2v_ns = ce_chan.copy_dma_bulk_ns(
            bus,
            VA_D_VRAM_BASE + OFF_GDN_SSM_PARENT,
            VA_D_VRAM_BASE + OFF_GDN_SSM_BRANCH,
            GDN_SSM_BYTES as u32,
            "v31_cow_fork_v2v",
        )?;

        // Mutate `ssm_branch` with Step 2 of `gdn_recurrence_sm120`
        rep.last_stage = "gdn_recurrence_step2";
        fill_gdn_step_inputs(2, q_cpu, k_cpu, v_cpu, z_cpu, alpha_cpu, beta_cpu);
        upload_f32(bus, ce_chan, q_cpu, OFF_GDN_Q, "v31_gdn_q2_h2d")?;
        upload_f32(bus, ce_chan, k_cpu, OFF_GDN_K, "v31_gdn_k2_h2d")?;
        upload_f32(bus, ce_chan, v_cpu, OFF_GDN_V, "v31_gdn_v2_h2d")?;
        upload_f32(bus, ce_chan, z_cpu, OFF_GDN_Z, "v31_gdn_z2_h2d")?;
        upload_f32(bus, ce_chan, alpha_cpu, OFF_GDN_ALPHA, "v31_gdn_al2_h2d")?;
        upload_f32(bus, ce_chan, beta_cpu, OFF_GDN_BETA, "v31_gdn_be2_h2d")?;

        cpu_ref_gdn_recurrence(
            ssm_cpu,
            q_cpu,
            k_cpu,
            v_cpu,
            z_cpu,
            alpha_cpu,
            beta_cpu,
            ssm_a_cpu,
            dt_bias_cpu,
            ssm_norm_cpu,
            y_ref,
            GDN_V_HEADS,
            GDN_K_HEADS,
            GDN_EPS,
        );

        let p2 = build_gdn_params(VA_D_VRAM_BASE + OFF_GDN_SSM_BRANCH);
        rep.gdn_step2.gpu_ns = qmds.launch_timed_ns(
            bus,
            gr_chan,
            "v31_gdn_step2",
            code_vas[5],
            &desc,
            (GDN_V_HEADS as u32, 1, 1),
            (GDN_HEAD_DIM as u32, 1, 1),
            p2.as_bytes(),
        )?;

        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GDN_Y_OUT, GDN_V_ELEMS * 4, "v31_gdn_y2_d2h")?;
        let gpu_y2 = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GDN_V_ELEMS) };
        let (max_abs2, rel_l2_2) = error_metrics_f32(gpu_y2, y_ref);
        rep.gdn_step2.gpu_fnv1a64 = fnv1a64(f32_slice_as_bytes(gpu_y2));
        rep.gdn_step2.max_abs_err = max_abs2;
        rep.gdn_step2.rel_l2_err = rel_l2_2;
        rep.gdn_step2.passed = rel_l2_2 < 1e-4;

        // Verify branch mutated (hash != parent)
        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GDN_SSM_BRANCH, GDN_SSM_BYTES, "v31_cow_b1_d2h")?;
        let gpu_branch1 = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GDN_SSM_ELEMS) };
        rep.cow_branch_fnv_after = fnv1a64(f32_slice_as_bytes(gpu_branch1));
        rep.cow_branch_diverged = rep.cow_branch_fnv_after != rep.cow_parent_fnv_before;

        // Verify `ssm_parent` remained bit-exact (0.000e0) untouched in VRAM!
        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GDN_SSM_PARENT, GDN_SSM_BYTES, "v31_cow_p1_d2h")?;
        let gpu_parent1 = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GDN_SSM_ELEMS) };
        rep.cow_parent_fnv_after = fnv1a64(f32_slice_as_bytes(gpu_parent1));
        let (p_max_abs, _) = error_metrics_f32(gpu_parent1, parent_snap);
        rep.cow_parent_max_abs_err = p_max_abs;
        rep.cow_parent_bit_exact =
            rep.cow_parent_fnv_after == rep.cow_parent_fnv_before && p_max_abs == 0.0;

        // Hardware Copy-Engine (0xCAB5) VRAM-to-VRAM CoW Rollback (`ssm_parent -> ssm_branch`)
        rep.last_stage = "cow_v2v_rollback";
        rep.cow_rollback_v2v_ns = ce_chan.copy_dma_bulk_ns(
            bus,
            VA_D_VRAM_BASE + OFF_GDN_SSM_PARENT,
            VA_D_VRAM_BASE + OFF_GDN_SSM_BRANCH,
            GDN_SSM_BYTES as u32,
            "v31_cow_rollback_v2v",
        )?;

        d2h_copy(bus, ce_chan, VA_D_VRAM_BASE + OFF_GDN_SSM_BRANCH, GDN_SSM_BYTES, "v31_cow_b2_d2h")?;
        let gpu_restored = unsafe { core::slice::from_raw_parts(stage_ptr as *const f32, GDN_SSM_ELEMS) };
        rep.cow_branch_fnv_restored = fnv1a64(f32_slice_as_bytes(gpu_restored));
        let (r_max_abs, _) = error_metrics_f32(gpu_restored, parent_snap);
        rep.cow_rollback_max_abs_err = r_max_abs;
        rep.cow_rollback_bit_exact =
            rep.cow_branch_fnv_restored == rep.cow_parent_fnv_before && r_max_abs == 0.0;
    }

    rep.total_us = bus.now_us().saturating_sub(t_start);
    rep.last_stage = "stage_d_complete";
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nostd_f16_and_ln_helpers_are_accurate() {
        for &v in &[0.0f32, 0.005, 0.0125, 0.25, 1.0, -3.5, 42.0] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                abs_f64((back - v) as f64) <= abs_f64(v as f64) * 1e-3 + 1e-5,
                "f16 roundtrip mismatch for {v}: got {back}"
            );
        }
        for &x in &[0.01f64, 0.25, 0.5, 1.0, 1.5, 2.0, 10.0, 100.0] {
            let got = ln_f64(x);
            let exp_back = exp_f64(got);
            assert!(
                abs_f64(exp_back - x) < x * 1e-12,
                "ln_f64({x})={got} exp={exp_back}"
            );
        }
    }

    #[test]
    fn cpu_refs_and_generators_are_deterministic_and_finite() {
        let mut x = [0.0f32; RMSNORM_N];
        let mut w = [0.0f32; RMSNORM_N];
        let mut out = [0.0f32; RMSNORM_N];
        fill_rmsnorm_inputs(&mut x, &mut w);
        cpu_ref_rmsnorm(&x, &w, &mut out, RMSNORM_EPS);
        assert!(out.iter().all(|v| v.is_finite()));
        assert_ne!(fnv1a64(f32_slice_as_bytes(&out)), 0);

        let mut gx = [0.0f32; GEMV_COLS];
        fill_gemv_x(&mut gx);
        let mut w4 = [0u8; GEMV_Q4K_BYTES];
        let mut o4 = [0.0f32; GEMV_ROWS];
        fill_gemv_q4_k_weights(&mut w4);
        cpu_ref_gemv_q4_k(&w4, &gx, &mut o4, GEMV_ROWS, GEMV_COLS);
        assert!(o4.iter().all(|v| v.is_finite()));

        let mut w6 = [0u8; GEMV_Q6K_BYTES];
        let mut o6 = [0.0f32; GEMV_ROWS];
        fill_gemv_q6_k_weights(&mut w6);
        cpu_ref_gemv_q6_k(&w6, &gx, &mut o6, GEMV_ROWS, GEMV_COLS);
        assert!(o6.iter().all(|v| v.is_finite()));

        let mut w8 = [0u8; GEMV_Q80_BYTES];
        let mut b8 = [0.0f32; GEMV_ROWS];
        let mut o8 = [0.0f32; GEMV_ROWS];
        fill_gemv_q8_0_weights(&mut w8, &mut b8);
        cpu_ref_gemv_q8_0(&w8, &gx, Some(&b8), &mut o8, GEMV_ROWS, GEMV_COLS);
        assert!(o8.iter().all(|v| v.is_finite()));

        let mut gate = [0.0f32; SWIGLU_N];
        let mut up = [0.0f32; SWIGLU_N];
        fill_swiglu_inputs(&mut gate, &mut up);
        cpu_ref_swiglu_mul(&mut gate, &up);
        assert!(gate.iter().all(|v| v.is_finite()));
    }
}
