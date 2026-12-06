//! Horizon 2 Stage B (`V6`) bare-metal Blackwell `GB202` execution pipeline:
//!
//! 1. Calibrate guest TSC against hardware `NV_PTIMER` (`1 tick = 1 ns`).
//! 2. Cold-path GSP-RM setup (`NV01_ROOT_CLIENT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`,
//!    externally-owned `FERMI_VASPACE_A` + 5-level `GMMU` V3 `SET_PAGE_DIRECTORY`,
//!    `BLACKWELL_USERMODE_A`, real `NV01_MEMORY_LOCAL_USER` VRAM allocation).
//! 3. Hot-path `Copy Engine` (`BLACKWELL_DMA_COPY_B = 0xCAB5`) `256 KiB`
//!    `sysmem -> VRAM -> sysmem` DMA round-trip (zero GSP RPC on hot path).
//! 4. Real `sm_120` compute `QMDV05_00` launches (`BLACKWELL_COMPUTE_B = 0xCEC0`):
//!    - Vector-AXPY (`N = 4096`) bit-exact parity vs CPU + Plane C (`0000:01:00.0`).
//!    - Tiled `32×32` shared-memory FP32 GEMM bit-exact parity vs CPU + Plane C.
//!    - `128` back-to-back user-mode doorbell latency measurements (calibrated `ns`).
//! 5. Deliberate `GMMU` unmapped-VA fault injection (`0x0000_00DE_ADBE_EF00`),
//!    real `NV_VGPU_MSG_EVENT_RC_TRIGGERED` (`0x1004`) telemetry capture, clean
//!    channel teardown + fresh channel creation, and verified clean post-recovery
//!    `sm_120` AXPY dispatch.

use core::ptr::write_volatile;
use core::sync::atomic::{fence, Ordering};

use crate::bindings_595_99_02::*;
use crate::bundle::{FwBundleView, SassKernelDesc};
use crate::channel::{read_ptimer_ns, GpfifoChannel};
use crate::gb202::{DmaArena, Gb202Limb};
use crate::gmmu::{GmmuAperture, GmmuV3Space};
use crate::limb::{LimbError, MmioBus};
use crate::rm::{RcFaultEvent, RmClient};

// Deterministic RM object handles
const H_CLIENT: u32 = 0xC1D0_0001;
const H_DEVICE: u32 = 0xC1D0_0002;
const H_SUBDEV: u32 = 0xC1D0_0003;
const H_VASPACE: u32 = 0xC1D0_0004;
const H_USERMODE: u32 = 0xC1D0_0005;
const H_VRAM_MEM: u32 = 0xC1D0_0006;

const H_TSG_CE: u32 = 0xC1D0_0010;
const H_CHAN_CE: u32 = 0xC1D0_0011;
const H_OBJ_CE: u32 = 0xC1D0_0012;

const H_TSG_GR: u32 = 0xC1D0_0020;
const H_CHAN_GR: u32 = 0xC1D0_0021;
const H_OBJ_GR: u32 = 0xC1D0_0022;

const H_TSG_RECOV: u32 = 0xC1D0_0030;
const H_CHAN_RECOV: u32 = 0xC1D0_0031;
const H_OBJ_RECOV: u32 = 0xC1D0_0032;

// Clean 40-bit-safe GPU virtual address map (`0x0000_0001_0000_0000` = 4 GiB)
const VA_CE_GPFIFO: u64 = 0x0000_0001_0000_0000;
const VA_CE_PB: u64 = 0x0000_0001_0001_0000;
const VA_CE_SEM: u64 = 0x0000_0001_0002_0000;
const VA_DMA_SRC: u64 = 0x0000_0001_0010_0000;
const VA_DMA_DST: u64 = 0x0000_0001_0020_0000;
const VA_VRAM_BUF: u64 = 0x0000_0001_0030_0000;
const VA_VRAM_INST: u64 = 0x0000_0001_0040_0000;

const VA_GR_GPFIFO: u64 = 0x0000_0001_0100_0000;
const VA_GR_PB: u64 = 0x0000_0001_0101_0000;
const VA_GR_SEM: u64 = 0x0000_0001_0102_0000;
const VA_GR_SPAN: u64 = 0x0000_0001_0104_0000;
const VA_GR_LOCAL_MEM: u64 = 0x0000_0001_0108_0000;
const VA_GR_CTX_BASE: u64 = 0x0000_0002_0000_0000;

const VA_RECOV_GPFIFO: u64 = 0x0000_0001_0800_0000;
const VA_RECOV_PB: u64 = 0x0000_0001_0801_0000;
const VA_RECOV_SEM: u64 = 0x0000_0001_0802_0000;
const VA_RECOV_CTX_BASE: u64 = 0x0000_0002_4000_0000;

const VA_CODE_AXPY: u64 = 0x0000_0001_1000_0000;
const VA_CODE_GEMM: u64 = 0x0000_0001_1001_0000;
const VA_CODE_FAULT: u64 = 0x0000_0001_1002_0000;

const VA_QMD_AXPY: u64 = 0x0000_0001_1100_0000;
const VA_CB_AXPY: u64 = 0x0000_0001_1101_0000;
const VA_AXPY_X: u64 = 0x0000_0001_1102_0000;
const VA_AXPY_Y: u64 = 0x0000_0001_1103_0000;

const VA_QMD_GEMM: u64 = 0x0000_0001_1200_0000;
const VA_CB_GEMM: u64 = 0x0000_0001_1201_0000;
const VA_GEMM_A: u64 = 0x0000_0001_1202_0000;
const VA_GEMM_B: u64 = 0x0000_0001_1203_0000;
const VA_GEMM_C: u64 = 0x0000_0001_1204_0000;

const VA_QMD_LAT: u64 = 0x0000_0001_1300_0000;
const VA_CB_LAT: u64 = 0x0000_0001_1301_0000;
const VA_QMD_FAULT: u64 = 0x0000_0001_1400_0000;
const VA_CB_FAULT: u64 = 0x0000_0001_1401_0000;

// Shared / Local virtual windows (high unmapped aperture windows used by SM address space decoding)
const VA_SHARED_WINDOW: u64 = 0x0000_0004_0000_0000;
const VA_LOCAL_WINDOW: u64 = 0x0000_0005_0000_0000;

// Deliberately unmapped GPU VA for GMMU fault injection proof
pub const DELIBERATE_FAULT_VA: u64 = 0x0000_00DE_ADBE_EF00;

pub const DMA_TEST_BYTES: usize = 256 * 1024; // 256 KiB
pub const VRAM_ALLOC_BYTES: u64 = 48 * 1024 * 1024; // 48 MiB (Stage B + Stage C 16 MiB bulk DMA + VRAM KV/SSM state)
pub const AXPY_N: usize = 4096;
pub const AXPY_ALPHA: f32 = 2.75;
pub const GEMM_N: usize = 32;
pub const LATENCY_SAMPLES: usize = 128;

/// FNV-1a 64-bit hash for bit-exact payload verification.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Complete structured Stage B (`V6`) execution telemetry.
#[derive(Debug, Clone, Copy)]
pub struct StageBReport {
    pub last_stage: &'static str,
    pub error: Option<LimbError>,
    pub tsc_mhz: u32,
    pub ptimer_delta_ns: u64,
    pub mthdbuf_size: u32,
    pub vram_alloc_phys: u64,
    pub gmmu_root_phys: u64,
    pub gmmu_mapped_pages: usize,
    pub gmmu_table_pages: usize,
    // Copy Engine DMA proof
    pub ce_chid: u32,
    pub ce_doorbell_token: u32,
    pub dma_bytes: usize,
    pub dma_src_fnv1a64: u64,
    pub dma_dst_fnv1a64: u64,
    pub dma_bit_exact: bool,
    pub dma_h2d_us: u64,
    pub dma_d2h_us: u64,
    // Compute QMD proof
    pub gr_chid: u32,
    pub gr_doorbell_token: u32,
    pub gr_promoted_buffers: u32,
    pub axpy_cpu_fnv1a64: u64,
    pub axpy_gpu_fnv1a64: u64,
    pub axpy_bit_exact: bool,
    pub axpy_us: u64,
    pub gemm_cpu_fnv1a64: u64,
    pub gemm_gpu_fnv1a64: u64,
    pub gemm_bit_exact: bool,
    pub gemm_us: u64,
    // Hot-path user-mode doorbell latency sweep
    pub dispatch_samples: usize,
    pub dispatch_min_ns: u64,
    pub dispatch_median_ns: u64,
    pub dispatch_p95_ns: u64,
    pub dispatch_max_ns: u64,
    pub dispatch_total_gpu_us: u64,
    // Deliberate GMMU fault injection + recovery proof
    pub fault_target_va: u64,
    pub fault_event: Option<RcFaultEvent>,
    pub fault_xid_msg: [u8; 160],
    pub fault_xid_len: usize,
    pub mmu_fault_queued_count: u32,
    pub recovery_us: u64,
    pub recovery_chid: u32,
    pub recovery_axpy_fnv1a64: u64,
    pub recovery_bit_exact: bool,
    pub arena_bytes_used: usize,
    // Post-run GSP / GR diagnostics
    pub diag_last_async_fn: u32,
    pub diag_async_count: u32,
    pub diag_statq_wptr: u32,
    pub diag_statq_rptr: u32,
    pub diag_gsp_cpuctl: u32,
    pub diag_gr_main_sz: u32,
    pub diag_gr_main_align: u32,
}

impl StageBReport {
    pub const fn empty() -> Self {
        Self {
            last_stage: "unstarted",
            error: None,
            tsc_mhz: 0,
            ptimer_delta_ns: 0,
            mthdbuf_size: 0,
            vram_alloc_phys: 0,
            gmmu_root_phys: 0,
            gmmu_mapped_pages: 0,
            gmmu_table_pages: 0,
            ce_chid: 0,
            ce_doorbell_token: 0,
            dma_bytes: DMA_TEST_BYTES,
            dma_src_fnv1a64: 0,
            dma_dst_fnv1a64: 0,
            dma_bit_exact: false,
            dma_h2d_us: 0,
            dma_d2h_us: 0,
            gr_chid: 0,
            gr_doorbell_token: 0,
            gr_promoted_buffers: 0,
            axpy_cpu_fnv1a64: 0,
            axpy_gpu_fnv1a64: 0,
            axpy_bit_exact: false,
            axpy_us: 0,
            gemm_cpu_fnv1a64: 0,
            gemm_gpu_fnv1a64: 0,
            gemm_bit_exact: false,
            gemm_us: 0,
            dispatch_samples: 0,
            dispatch_min_ns: 0,
            dispatch_median_ns: 0,
            dispatch_p95_ns: 0,
            dispatch_max_ns: 0,
            dispatch_total_gpu_us: 0,
            fault_target_va: DELIBERATE_FAULT_VA,
            fault_event: None,
            fault_xid_msg: [0u8; 160],
            fault_xid_len: 0,
            mmu_fault_queued_count: 0,
            recovery_us: 0,
            recovery_chid: 0,
            recovery_axpy_fnv1a64: 0,
            recovery_bit_exact: false,
            arena_bytes_used: 0,
            diag_last_async_fn: 0,
            diag_async_count: 0,
            diag_statq_wptr: 0,
            diag_statq_rptr: 0,
            diag_gsp_cpuctl: 0,
            diag_gr_main_sz: 0,
            diag_gr_main_align: 0,
        }
    }

    pub fn fault_xid_str(&self) -> &str {
        core::str::from_utf8(&self.fault_xid_msg[..self.fault_xid_len]).unwrap_or("")
    }

    pub const fn all_passed(&self) -> bool {
        let fault_ok = match self.fault_event {
            Some(ev) => {
                ev.except_type == 31
                    && ev.mmu_fault_addr == (DELIBERATE_FAULT_VA & !0xFFFu64)
            }
            None => false,
        };
        self.error.is_none()
            && self.dma_bit_exact
            && self.axpy_bit_exact
            && self.gemm_bit_exact
            && self.dispatch_samples >= 100
            && self.dispatch_median_ns < 1_000
            && fault_ok
            && self.recovery_bit_exact
            && self.recovery_us < 1_000_000
    }
}

/// Calibrate guest TSC against GPU hardware `NV_PTIMER` (`1 tick = 1 ns`) over ~5 ms.
/// Returns `(tsc_khz, ptimer_delta_ns)`.
fn calibrate_tsc_against_ptimer<M: MmioBus>(bus: &M) -> (u64, u64) {
    let pt0 = read_ptimer_ns(bus);
    let tsc0 = bus.rdtsc();
    loop {
        let pt1 = read_ptimer_ns(bus);
        let dt_ns = pt1.saturating_sub(pt0);
        if dt_ns >= 5_000_000 {
            let tsc1 = bus.rdtsc();
            let dt_tsc = tsc1.saturating_sub(tsc0);
            // tsc_khz = dt_tsc * 1_000_000 / dt_ns
            let tsc_khz = ((dt_tsc as u128) * 1_000_000u128 / (dt_ns as u128)) as u64;
            return (tsc_khz.max(100_000), dt_ns);
        }
        bus.spin_hint();
    }
}

#[inline]
fn tsc_cycles_to_ns(cycles: u64, tsc_khz: u64) -> u64 {
    ((cycles as u128) * 1_000_000u128 / (tsc_khz as u128)) as u64
}

/// Execute the full Stage B (`V6`) bare-metal execution & fault-recovery pipeline.
pub fn run_stage_b<M: MmioBus>(
    limb: &mut Gb202Limb<M>,
    bundle: &FwBundleView<'_>,
    arena: &mut DmaArena,
) -> StageBReport {
    let mut rep = StageBReport::empty();
    let res = run_stage_b_inner(limb, bundle, arena, &mut rep, None, None);
    if let Err(e) = res {
        rep.error = Some(e);
    }
    rep.arena_bytes_used = arena.bytes_used();
    rep
}

/// Execute Stage B (`V6`) followed immediately by Stage C (`V7`) on the live
/// Blackwell `GB202` GSP, `GMMU` V3, Copy Engine, and recovered Compute channel.
pub fn run_stage_b_and_c<M: MmioBus>(
    limb: &mut Gb202Limb<M>,
    bundle: &FwBundleView<'_>,
    arena: &mut DmaArena,
) -> (StageBReport, crate::stage_c::StageCReport) {
    let mut rep_b = StageBReport::empty();
    let mut rep_c = crate::stage_c::StageCReport::empty();
    let res = run_stage_b_inner(limb, bundle, arena, &mut rep_b, Some(&mut rep_c), None);
    if let Err(e) = res {
        if rep_b.last_stage == "recovery_dispatch_ok" {
            rep_c.error = Some(e);
        } else {
            rep_b.error = Some(e);
        }
    }
    rep_b.arena_bytes_used = arena.bytes_used();
    rep_c.arena_bytes_used = arena.bytes_used();
    (rep_b, rep_c)
}

/// Execute Stage B (`V6`), Stage C (`V7`), and Stage D (`V31` production
/// `qwen4_sm120.cubin` `QMDV05_00` + hardware VRAM-to-VRAM CoW SSM fork/rollback).
pub fn run_stage_b_c_d<M: MmioBus>(
    limb: &mut Gb202Limb<M>,
    bundle: &FwBundleView<'_>,
    arena: &mut DmaArena,
) -> (
    StageBReport,
    crate::stage_c::StageCReport,
    crate::stage_d::StageDReport,
) {
    let mut rep_b = StageBReport::empty();
    let mut rep_c = crate::stage_c::StageCReport::empty();
    let mut rep_d = crate::stage_d::StageDReport::empty();
    let res = run_stage_b_inner(
        limb,
        bundle,
        arena,
        &mut rep_b,
        Some(&mut rep_c),
        Some(&mut rep_d),
    );
    if let Err(e) = res {
        if rep_b.last_stage != "recovery_dispatch_ok" {
            rep_b.error = Some(e);
        } else if rep_c.last_stage != "stage_c_complete" {
            rep_c.error = Some(e);
        } else {
            rep_d.error = Some(e);
        }
    }
    rep_b.arena_bytes_used = arena.bytes_used();
    rep_c.arena_bytes_used = arena.bytes_used();
    (rep_b, rep_c, rep_d)
}

#[allow(clippy::too_many_arguments)]
fn alloc_gpfifo_channel<M: MmioBus>(
    bus: &M,
    rm: &mut RmClient<'_>,
    gmmu: &mut GmmuV3Space,
    arena: &mut DmaArena,
    h_tsg: u32,
    h_chan: u32,
    req_chid: u32,
    engine_type: u32,
    mthdbuf_size: u32,
    inst_vram_phys: u64,
    va_gpfifo: u64,
    va_pb: u64,
    va_sem: u64,
) -> Result<GpfifoChannel, LimbError> {
    // 1. Allocate TSG (`KEPLER_CHANNEL_GROUP_A = 0xA06C`)
    let mut tsg_params = NvChannelGroupAllocationParameters::zeroed();
    tsg_params.hVASpace = H_VASPACE;
    tsg_params.engineType = engine_type;
    rm.rm_alloc(
        bus,
        H_CLIENT,
        H_DEVICE,
        h_tsg,
        KEPLER_CHANNEL_GROUP_A,
        Some(&mut tsg_params),
    )?;

    // 2. Allocate channel memory descriptors (USERD/mthdbuf in coherent sysmem;
    //    instanceMem/ramfcMem in VRAM `ADDR_FBMEM` per `kernel_channel_gm107.c:209-214`).
    let (userd_ptr, userd_phys) = arena.alloc_pages(4096)?;
    let mthdbuf_alloc = (mthdbuf_size.max(4096) as usize + 4095) & !4095;
    let (_mthd_ptr, mthd_phys) = arena.alloc_pages(mthdbuf_alloc)?;

    const GPFIFO_ENTRIES: u32 = 256;
    let (gpfifo_ptr, gpfifo_phys) = arena.alloc_pages(4096)?;
    const PB_BYTES: usize = 64 * 1024;
    let (pb_ptr, pb_phys) = arena.alloc_pages(PB_BYTES)?;
    let (sem_ptr, sem_phys) = arena.alloc_pages(4096)?;

    // Map GPFIFO, pushbuffer, and semaphore into our GMMU V3 page tables (uncached sysmem for immediate visibility)
    gmmu.map_range_4k(arena, va_gpfifo, gpfifo_phys, 4096, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, va_pb, pb_phys, PB_BYTES as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, va_sem, sem_phys, 4096, GmmuAperture::SysMemCoh, false)?;

    // 3. Allocate hardware channel via `GSP_RM_ALLOC` (`103`) with `NV_CHANNEL_ALLOC_PARAMS`
    //    (per `rpc.h:250`: `IS_FW_CLIENT` uses `AllocWithHandle` -> `GSP_RM_ALLOC`).
    let mut ch_params = NvChannelAllocParams::zeroed();
    ch_params.gpFifoOffset = va_gpfifo;
    ch_params.gpFifoEntries = GPFIFO_ENTRIES;
    let pin_chid = req_chid + 8;
    ch_params.flags = (1u32 << 21) // NVOS04_FLAGS_CHANNEL_USERD_INDEX_PAGE_FIXED_TRUE
        | (((pin_chid / 8) & 0x1FF) << 12)
        | (((pin_chid % 8) & 0x7) << 8);
    // Per `kernel_channel.c:421`: TSG channels inherit `hVASpace` from parent TSG
    // and must pass `hVASpace = 0` (`NV01_NULL_OBJECT`).
    ch_params.hVASpace = 0;
    ch_params.engineType = engine_type;
    ch_params.cid = pin_chid;
    ch_params.subDeviceId = 0;
    // NV_KERNELCHANNEL_ALLOC_INTERNALFLAGS:
    //   PRIVILEGE_KERNEL (2) | ERROR_NOTIFIER_TYPE_NONE (1<<2) | ECC_ERROR_NOTIFIER_TYPE_NONE (1<<4)
    ch_params.internalFlags = (1u32 << 4) | (1u32 << 2) | 0x2;
    ch_params.ProcessID = 1;

    ch_params.instanceMem = NvMemoryDescParams {
        base: inst_vram_phys,
        size: 4096,
        addressSpace: ADDR_FBMEM,
        cacheAttrib: NV_MEMORY_UNCACHED,
    };
    ch_params.userdMem = NvMemoryDescParams {
        base: userd_phys,
        size: core::mem::size_of::<Nvca6fControl>() as u64, // 512 B (`BlackwellBControlGPFifo`)
        addressSpace: ADDR_SYSMEM,
        cacheAttrib: NV_MEMORY_CACHED,
    };
    ch_params.ramfcMem = NvMemoryDescParams {
        base: inst_vram_phys,
        size: 0x200,
        addressSpace: ADDR_FBMEM,
        cacheAttrib: NV_MEMORY_UNCACHED,
    };
    ch_params.mthdbufMem = NvMemoryDescParams {
        base: mthd_phys,
        size: mthdbuf_alloc as u64,
        addressSpace: ADDR_SYSMEM,
        cacheAttrib: NV_MEMORY_CACHED,
    };
    ch_params.errorNotifierMem = NvMemoryDescParams::zeroed();

    rm.rm_alloc(
        bus,
        H_CLIENT,
        h_tsg,
        h_chan,
        BLACKWELL_CHANNEL_GPFIFO_B,
        Some(&mut ch_params),
    )?;
    let chid = ch_params.cid;

    // 4. Query user-mode `workSubmitToken` for `BAR0 + NV_VIRTUAL_FUNCTION_DOORBELL`
    let mut tok_params = NvC36fCtrlGpfifoGetWorkSubmitTokenParams { workSubmitToken: 0 };
    rm.rm_control(
        bus,
        H_CLIENT,
        h_chan,
        NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
        &mut tok_params,
    )?;

    Ok(unsafe {
        GpfifoChannel::new(
            chid,
            tok_params.workSubmitToken,
            gpfifo_ptr as *mut u32,
            GPFIFO_ENTRIES,
            userd_ptr as *mut Nvca6fControl,
            pb_ptr as *mut u32,
            va_pb,
            PB_BYTES / 4,
            sem_ptr as *mut u32,
            va_sem,
        )
    })
}

fn schedule_tsg<M: MmioBus>(bus: &M, rm: &mut RmClient<'_>, h_tsg: u32) -> Result<(), LimbError> {
    let mut sched = NvA06cCtrlGpfifoScheduleParams {
        bEnable: 1,
        bSkipSubmit: 0,
        bSkipEnable: 0,
    };
    rm.rm_control(bus, H_CLIENT, h_tsg, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &mut sched)
}

/// Hardware GPU MMU TLB/PDE invalidation via `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE`
/// (`BAR0 + 0x00B8_30B0`, matching `kgmmuCommitTlbInvalidate_GB100` in `kern_gmmu_gb100.c`).
pub(crate) fn invalidate_tlb<M: MmioBus>(bus: &M, _rm: &mut RmClient<'_>) -> Result<(), LimbError> {
    fence(Ordering::SeqCst);
    let start = bus.now_us();
    while (bus.read32(NV_PF_MMU_INVALIDATE) & (1u32 << 31)) != 0 {
        if bus.now_us().saturating_sub(start) >= 1_000_000 {
            return Err(LimbError::ChannelTimeout {
                stage: "mmu_tlb_invalidate_pre",
                expected: 0,
                observed: 1,
            });
        }
        bus.spin_hint();
    }
    // ALL_VA_TRUE (1<<0) | ALL_PDB_TRUE (1<<1) | SYS_MEMBAR_TRUE (1<<6)
    // | ACK_GLOBALLY (1<<7) | CACHE_LEVEL_ALL (0<<24) | TRIGGER_TRUE (1<<31)
    let trigger = (1u32 << 31) | (1u32 << 7) | (1u32 << 6) | (1u32 << 1) | 1u32;
    bus.write32(NV_PF_MMU_INVALIDATE, trigger);
    let start2 = bus.now_us();
    while (bus.read32(NV_PF_MMU_INVALIDATE) & (1u32 << 31)) != 0 {
        if bus.now_us().saturating_sub(start2) >= 1_000_000 {
            return Err(LimbError::ChannelTimeout {
                stage: "mmu_tlb_invalidate_post",
                expected: 0,
                observed: 1,
            });
        }
        bus.spin_hint();
    }
    Ok(())
}

/// Query GSP-RM's allocated GR context buffers via `NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO`,
/// map every returned buffer into our externally-owned 5-level `GMMU` V3 VASpace, flush HW TLB,
/// and bind their GPU virtual addresses via `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (matching
/// `nvGpuOpsGetChannelResources` + `nvGpuOpsBindChannelResources` in `nv_gpu_ops.c:10803-11033`).
#[allow(clippy::too_many_arguments)]
fn bind_gsp_gr_context_buffers<M: MmioBus>(
    bus: &M,
    rm: &mut RmClient<'_>,
    gmmu: &mut GmmuV3Space,
    arena: &mut DmaArena,
    h_tsg: u32,
    h_chan: u32,
    ctx_va_base: u64,
    diag_type_mask: &mut u32,
    diag_meta: &mut u32,
) -> Result<u32, LimbError> {
    let (scratch_ptr, _) = arena.alloc_pages(24 * 1024)?;
    let req_buf = unsafe { core::slice::from_raw_parts_mut(scratch_ptr, 8192) };
    let resp_buf = unsafe { core::slice::from_raw_parts_mut(scratch_ptr.add(8192), 8192) };
    let info_ptr = unsafe { scratch_ptr.add(16384) as *mut Nv2080CtrlGrGetCtxBufferInfoParams };
    unsafe {
        core::ptr::write_bytes(info_ptr as *mut u8, 0, core::mem::size_of::<Nv2080CtrlGrGetCtxBufferInfoParams>());
        (*info_ptr).hUserClient = H_CLIENT;
        (*info_ptr).hChannel = h_chan;
    }
    let info = unsafe { &mut *info_ptr };
    rm.rm_control_with_scratch(
        bus,
        H_CLIENT,
        H_SUBDEV,
        NV2080_CTRL_CMD_GR_GET_CTX_BUFFER_INFO,
        info,
        req_buf,
        resp_buf,
    )?;

    let count = (info.bufferCount as usize).min(NV2080_CTRL_GR_MAX_CTX_BUFFER_COUNT);
    let mut promote = Nv2080CtrlGpuPromoteCtxParams::zeroed();
    promote.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
    promote.hClient = H_CLIENT;
    promote.hChanClient = H_CLIENT;
    promote.hObject = h_chan;

    let mut type_mask = 0u32;
    let mut non_contig = 0u32;
    let mut mapped = 0usize;
    let mut cur_va = ctx_va_base;
    for i in 0..count {
        let bi = info.ctxBufferInfo[i];
        if bi.bufferType < 32 {
            type_mask |= 1u32 << bi.bufferType;
        }
        if bi.bIsContigous == 0 {
            non_contig += 1;
        }
        let align = bi.alignment.max(0x20_0000); // at least 2 MiB aligned
        cur_va = (cur_va + align - 1) & !(align - 1);
        let map_sz = (bi.size + 4095) & !4095;
        let aperture = if bi.aperture == 1 {
            GmmuAperture::SysMemCoh
        } else {
            GmmuAperture::VidMem
        };
        let cached = matches!(aperture, GmmuAperture::VidMem);
        gmmu.map_range_4k_opts(arena, cur_va, bi.physAddr, map_sz, aperture, cached, true)?;
        if mapped < NV2080_CTRL_GPU_PROMOTE_CONTEXT_MAX_ENTRIES {
            promote.promoteEntry[mapped].bufferId = bi.bufferType as u16;
            promote.promoteEntry[mapped].gpuVirtAddr = cur_va;
            mapped += 1;
        }
        cur_va = (cur_va + map_sz + 0x20_0000 - 1) & !0x1F_FFFF;
    }
    *diag_type_mask = type_mask;
    *diag_meta = ((count as u32) << 16) | (non_contig & 0xFFFF);

    invalidate_tlb(bus, rm)?;

    if mapped > 0 {
        // First promote all non-MAIN buffers individually (so PATCH / CBs / PRIV_ACCESS_MAP
        // are bound before MAIN), then promote MAIN last.
        let mut ok_mask = 0u32;
        let mut first_err_id = 0u32;
        let mut first_err_status = 0u32;
        let mut main_idx: Option<usize> = None;
        for i in 0..mapped {
            let bid = promote.promoteEntry[i].bufferId as u32;
            if bid == NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_MAIN as u32 {
                main_idx = Some(i);
                continue;
            }
            *diag_type_mask = ok_mask | ((bid & 0xFF) << 24);
            *diag_meta = ((i as u32) << 24) | ((first_err_id & 0xFF) << 16) | (first_err_status & 0xFFFF);
            let mut one = Nv2080CtrlGpuPromoteCtxParams::zeroed();
            one.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
            one.hChanClient = H_CLIENT;
            one.hObject = h_chan;
            one.entryCount = 1;
            one.promoteEntry[0] = promote.promoteEntry[i];
            match rm.rm_control(
                bus,
                H_CLIENT,
                H_SUBDEV,
                NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
                &mut one,
            ) {
                Ok(()) => {
                    if bid < 24 {
                        ok_mask |= 1u32 << bid;
                    }
                }
                Err(LimbError::RmControlFailed { status, .. }) => {
                    if first_err_status == 0 {
                        first_err_id = bid;
                        first_err_status = status;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        *diag_type_mask = ok_mask;
        *diag_meta = (first_err_id << 16) | (first_err_status & 0xFFFF);
        if let Some(mi) = main_idx {
            let mut one = Nv2080CtrlGpuPromoteCtxParams::zeroed();
            one.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
            one.hChanClient = H_CLIENT;
            one.hObject = h_chan;
            one.entryCount = 1;
            one.promoteEntry[0] = promote.promoteEntry[mi];
            match rm.rm_control(
                bus,
                H_CLIENT,
                H_SUBDEV,
                NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
                &mut one,
            ) {
                Ok(()) => {
                    ok_mask |= 1u32 << NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_MAIN;
                    *diag_type_mask = ok_mask;
                }
                Err(LimbError::RmControlFailed { status: st1, .. }) => {
                    // Retry MAIN against parent TSG handle if channel handle returned OBJECT_NOT_FOUND
                    let mut two = one;
                    two.hObject = h_tsg;
                    match rm.rm_control(
                        bus,
                        H_CLIENT,
                        H_SUBDEV,
                        NV2080_CTRL_CMD_GPU_PROMOTE_CTX,
                        &mut two,
                    ) {
                        Ok(()) => {
                            ok_mask |= 1u32 << NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ID_MAIN;
                            *diag_type_mask = ok_mask;
                            *diag_meta = 0xDEAD_0000 | (st1 & 0xFFFF);
                        }
                        Err(LimbError::RmControlFailed { status: st2, .. }) => {
                            *diag_meta = ((st1 & 0xFFFF) << 16) | (st2 & 0xFFFF);
                        }
                        Err(e) => return Err(e),
                    }
                }
                Err(e) => return Err(e),
            }
        }
        return Ok(ok_mask.count_ones());
    }
    Ok(0)
}

/// Build a `QMDV05_00` descriptor for a real Blackwell `sm_120` kernel launch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_qmd_v05(
    code_va: u64,
    desc: &SassKernelDesc,
    grid: (u32, u32, u32),
    cta: (u32, u32, u32),
    cb0_va: u64,
    cb0_size: u32,
    sem_va: Option<u64>,
    sem_val: u32,
) -> QmdV05_00 {
    let mut q = QmdV05_00::zeroed();
    q.set_field(QMDV05_QMD_TYPE, NVCEC0_QMDV05_00_QMD_TYPE_GRID_CTA);
    q.set_field(QMDV05_QMD_MAJOR_VERSION, 5);
    q.set_field(QMDV05_QMD_MINOR_VERSION, 0);
    // Blackwell sm_120 = major 12, minor 0 -> 0xC0
    q.set_field(QMDV05_SASS_VERSION, 0xC0);
    q.set_field(QMDV05_API_VISIBLE_CALL_LIMIT, NVCEC0_QMDV05_00_API_VISIBLE_CALL_LIMIT_NO_CHECK);
    q.set_field(QMDV05_SAMPLER_INDEX, NVCEC0_QMDV05_00_SAMPLER_INDEX_INDEPENDENTLY);

    // Invalidate shader I$/D$/C$ on launch
    q.set_field(QMDV05_INVALIDATE_SHADER_DATA_CACHE, 1);
    q.set_field(QMDV05_INVALIDATE_INSTRUCTION_CACHE, 1);
    q.set_field(QMDV05_INVALIDATE_SHADER_CONSTANT_CACHE, 1);

    // Program address shifted right by 4 bits (16-byte aligned)
    let prog_s4 = code_va >> 4;
    q.set_field(QMDV05_PROGRAM_ADDRESS_LOWER_SHIFTED4, prog_s4 as u32);
    q.set_field(QMDV05_PROGRAM_ADDRESS_UPPER_SHIFTED4, (prog_s4 >> 32) as u32);

    // Grid & CTA dimensions
    q.set_field(QMDV05_GRID_WIDTH, grid.0);
    q.set_field(QMDV05_GRID_HEIGHT, grid.1);
    q.set_field(QMDV05_GRID_DEPTH, grid.2);
    q.set_field(QMDV05_CTA_THREAD_DIMENSION0, cta.0);
    q.set_field(QMDV05_CTA_THREAD_DIMENSION1, cta.1);
    q.set_field(QMDV05_CTA_THREAD_DIMENSION2, cta.2);

    // Registers, barriers, and shared memory (Blackwell sm_120 SM carve-out encoding:
    // config = (carveout_KiB * 1024 / 4096) + 1 for valid carve-outs {32, 64, 100} KiB -> {9, 17, 26=0x1a}).
    q.set_field(QMDV05_REGISTER_COUNT, desc.reg_count);
    q.set_field(QMDV05_BARRIER_COUNT, desc.barrier_count);
    if desc.shared_mem_bytes > 0 {
        let smem_aligned = (desc.shared_mem_bytes + 127) & !127;
        let carveout_kib = if smem_aligned <= 32 * 1024 {
            32u32
        } else if smem_aligned <= 64 * 1024 {
            64u32
        } else {
            100u32
        };
        let smem_cfg = (carveout_kib * 1024 / 4096) + 1;
        q.set_field(QMDV05_SHARED_MEMORY_SIZE_SHIFTED7, smem_aligned >> 7);
        q.set_field(QMDV05_MIN_SM_CONFIG_SHARED_MEM_SIZE, smem_cfg);
        q.set_field(QMDV05_TARGET_SM_CONFIG_SHARED_MEM_SIZE, smem_cfg);
        q.set_field(QMDV05_MAX_SM_CONFIG_SHARED_MEM_SIZE, 0x1a);
    }

    // Constant buffer 0 (`c[0x0]`: grid/block dims @ 0x360, params @ 0x380)
    q.set_constant_buffer(0, cb0_va, cb0_size);

    // Optional completion semaphore release 0 with FE_SYSMEMBAR
    if let Some(sva) = sem_va {
        q.set_release_enable(0, true);
        q.set_release_structure_size(0, NVCEC0_QMDV05_00_RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD);
        q.set_release_membar_type(0, NVCEC0_QMDV05_00_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR);
        q.set_field(QMDV05_RELEASE_SEMAPHORE0_ADDR_LOWER, sva as u32);
        q.set_field(QMDV05_RELEASE_SEMAPHORE0_ADDR_UPPER, (sva >> 32) as u32);
        q.set_field(QMDV05_RELEASE_SEMAPHORE0_PAYLOAD_LOWER, sem_val);
        q.set_field(QMDV05_RELEASE_SEMAPHORE0_PAYLOAD_UPPER, 0);
    }

    q
}

/// Write Blackwell `sm_120` `c[0x0]` header (`blockDim` @ `0x360`, `gridDim` @ `0x36c`)
/// and kernel parameters starting at `param_cb_offset` (`0x380`).
pub(crate) unsafe fn write_cb0(
    cb_ptr: *mut u8,
    grid: (u32, u32, u32),
    cta: (u32, u32, u32),
    param_offset: u32,
    param_bytes: &[u8],
) {
    unsafe {
        core::ptr::write_bytes(cb_ptr, 0, 1024);
        let write_u32 = |off: usize, v: u32| {
            write_volatile(cb_ptr.add(off) as *mut u32, v);
        };
        write_u32(0x360, cta.0);
        write_u32(0x364, cta.1);
        write_u32(0x368, cta.2);
        write_u32(0x36C, grid.0);
        write_u32(0x370, grid.1);
        write_u32(0x374, grid.2);
        core::ptr::copy_nonoverlapping(
            param_bytes.as_ptr(),
            cb_ptr.add(param_offset as usize),
            param_bytes.len(),
        );
    }
    fence(Ordering::SeqCst);
}

fn run_stage_b_inner<M: MmioBus>(
    limb: &mut Gb202Limb<M>,
    bundle: &FwBundleView<'_>,
    arena: &mut DmaArena,
    rep: &mut StageBReport,
    rep_c: Option<&mut crate::stage_c::StageCReport>,
    rep_d: Option<&mut crate::stage_d::StageDReport>,
) -> Result<(), LimbError> {
    // 0. Calibrate guest TSC against hardware NV_PTIMER (1 tick = 1 ns)
    let (tsc_khz, pt_delta) = calibrate_tsc_against_ptimer(&limb.bus);
    rep.tsc_mhz = (tsc_khz / 1000) as u32;
    rep.ptimer_delta_ns = pt_delta;
    rep.last_stage = "tsc_calibrated";

    let mut msgq = limb.msgq.take().ok_or(LimbError::GspNotBooted)?;
    let bus = &limb.bus;
    let res = {
        let mut rm = RmClient::new(&mut msgq);
        let r = execute_rm_and_gpu(bus, &mut rm, bundle, arena, tsc_khz, rep, rep_c, rep_d);
        if r.is_err() && rep.fault_event.is_none() {
            rm.drain_async_events();
            rep.fault_event = rm.last_rc_fault;
            rep.mmu_fault_queued_count = rm.mmu_fault_queued_count;
        }
        rep.diag_last_async_fn = rm.last_async_fn;
        rep.diag_async_count = rm.async_event_count;
        let (_mc, wp, rp) = rm.msgq.diag_statq_ptrs();
        rep.diag_statq_wptr = wp;
        rep.diag_statq_rptr = rp;
        rep.diag_gsp_cpuctl = bus.read32(NV_PGSP_RISCV_CPUCTL);
        r
    };
    limb.msgq = Some(msgq);
    res
}

#[allow(clippy::too_many_arguments)]
fn execute_rm_and_gpu<M: MmioBus>(
    bus: &M,
    rm: &mut RmClient<'_>,
    bundle: &FwBundleView<'_>,
    arena: &mut DmaArena,
    tsc_khz: u64,
    rep: &mut StageBReport,
    rep_c: Option<&mut crate::stage_c::StageCReport>,
    rep_d: Option<&mut crate::stage_d::StageDReport>,
) -> Result<(), LimbError> {
    // -----------------------------------------------------------------------
    // 1. Cold-Path RM Core Objects (`ROOT_CLIENT`, `DEVICE`, `SUBDEVICE`, `VASPACE`, `USERMODE`)
    // -----------------------------------------------------------------------
    let mut root_p = Nv0000AllocParameters::zeroed();
    root_p.hClient = H_CLIENT;
    root_p.processID = 1;
    root_p.processName[..8].copy_from_slice(b"crucible");
    rm.rm_alloc(bus, H_CLIENT, H_CLIENT, H_CLIENT, NV01_ROOT_CLIENT, Some(&mut root_p))?;

    let mut dev_p = Nv0080AllocParameters::zeroed();
    dev_p.deviceId = 0;
    rm.rm_alloc(bus, H_CLIENT, H_CLIENT, H_DEVICE, NV01_DEVICE_0, Some(&mut dev_p))?;

    let mut subdev_p = Nv2080AllocParameters { subDeviceId: 0 };
    rm.rm_alloc(bus, H_CLIENT, H_DEVICE, H_SUBDEV, NV20_SUBDEVICE_0, Some(&mut subdev_p))?;

    let mut vas_p = NvVaspaceAllocationParameters::zeroed();
    vas_p.index = NV_VASPACE_ALLOCATION_INDEX_GPU_NEW;
    vas_p.flags = NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED;
    vas_p.vaSize = 1u64 << 48;
    vas_p.bigPageSize = 64 * 1024;
    vas_p.vaBase = 0x1000_0000;
    rm.rm_alloc(bus, H_CLIENT, H_DEVICE, H_VASPACE, FERMI_VASPACE_A, Some(&mut vas_p))?;

    rm.rm_alloc::<M, u32>(bus, H_CLIENT, H_SUBDEV, H_USERMODE, BLACKWELL_USERMODE_A, None)?;
    rep.last_stage = "rm_core_ready";

    // -----------------------------------------------------------------------
    // 2. Bind Externally-Owned Blackwell 5-Level GMMU V3 Root Page Directory
    // -----------------------------------------------------------------------
    let mut gmmu = GmmuV3Space::new(arena)?;
    rep.gmmu_root_phys = gmmu.root_phys();
    rm.set_page_directory(
        bus,
        H_CLIENT,
        H_DEVICE,
        H_VASPACE,
        gmmu.root_phys(),
        gmmu.root_num_entries(),
    )?;
    rep.last_stage = "gmmu_pdb_bound";

    // Query exact fault method buffer size from GSP-RM
    let mut mthd_sz_p = Nv2080CtrlCeGetFaultMethodBufferSizeParams { size: 0 };
    rm.rm_control(
        bus,
        H_CLIENT,
        H_SUBDEV,
        NV2080_CTRL_CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
        &mut mthd_sz_p,
    )?;
    rep.mthdbuf_size = mthd_sz_p.size;

    // -----------------------------------------------------------------------
    // 3. Allocate Real VRAM Buffer (`NV01_MEMORY_LOCAL_USER = 0x40`, 512 KiB)
    // -----------------------------------------------------------------------
    let mut vram_p = NvMemoryAllocationParams::zeroed();
    vram_p.owner = H_CLIENT;
    vram_p.r#type = NVOS32_TYPE_IMAGE;
    vram_p.flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE
        | NVOS32_ALLOC_FLAGS_NO_SCANOUT
        | NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM;
    vram_p.attr = (NVOS32_ATTR_PAGE_SIZE_4KB << 23)
        | (NVOS32_ATTR_LOCATION_VIDMEM << 25)
        | (NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27);
    vram_p.size = VRAM_ALLOC_BYTES;
    vram_p.alignment = 2 * 1024 * 1024; // 2 MiB-aligned for Blackwell GMMU V3 2 MiB large pages
    rm.rm_alloc(
        bus,
        H_CLIENT,
        H_DEVICE,
        H_VRAM_MEM,
        NV01_MEMORY_LOCAL_USER,
        Some(&mut vram_p),
    )?;
    rep.vram_alloc_phys = vram_p.offset;
    rep.last_stage = "vram_allocated";

    // -----------------------------------------------------------------------
    // 4. Copy Engine Channel (`0xCA6F` + `0xCAB5`) & 256 KiB DMA Round-Trip
    // -----------------------------------------------------------------------
    let mut ce_chan = alloc_gpfifo_channel(
        bus,
        rm,
        &mut gmmu,
        arena,
        H_TSG_CE,
        H_CHAN_CE,
        0,
        NV2080_ENGINE_TYPE_COPY0,
        rep.mthdbuf_size,
        rep.vram_alloc_phys + 0x4_0000,
        VA_CE_GPFIFO,
        VA_CE_PB,
        VA_CE_SEM,
    )?;
    rep.ce_chid = ce_chan.chid;
    rep.ce_doorbell_token = ce_chan.work_submit_token;

    let mut ce_obj_p = NvB0B5AllocationParameters {
        version: 1,
        engineType: NV2080_ENGINE_TYPE_COPY0,
    };
    rm.rm_alloc(
        bus,
        H_CLIENT,
        H_CHAN_CE,
        H_OBJ_CE,
        BLACKWELL_DMA_COPY_B,
        Some(&mut ce_obj_p),
    )?;
    schedule_tsg(bus, rm, H_TSG_CE)?;
    rep.last_stage = "ce_channel_ready";

    // Allocate & map 256 KiB sysmem src, 256 KiB sysmem dst, and 256 KiB VRAM test slice
    let (src_ptr, src_phys) = arena.alloc_pages(DMA_TEST_BYTES)?;
    let (dst_ptr, dst_phys) = arena.alloc_pages(DMA_TEST_BYTES)?;
    gmmu.map_range_4k(arena, VA_DMA_SRC, src_phys, DMA_TEST_BYTES as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_DMA_DST, dst_phys, DMA_TEST_BYTES as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_VRAM_BUF, rep.vram_alloc_phys, DMA_TEST_BYTES as u64, GmmuAperture::VidMem, true)?;

    // Fill 256 KiB source buffer with deterministic xorshift64 pseudo-random pattern
    let src_slice = unsafe { core::slice::from_raw_parts_mut(src_ptr, DMA_TEST_BYTES) };
    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, DMA_TEST_BYTES) };
    let mut rng: u64 = 0x5090_BEEF_CAFE_BABEu64;
    for chunk in src_slice.chunks_exact_mut(8) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        chunk.copy_from_slice(&rng.to_le_bytes());
    }
    dst_slice.fill(0xA5);
    fence(Ordering::SeqCst);
    rep.dma_src_fnv1a64 = fnv1a64(src_slice);

    // HOT PATH DMA (ZERO GSP RPC!)
    ce_chan.bind_copy_engine(bus)?;
    rep.dma_h2d_us = ce_chan.copy_dma_1d(bus, VA_DMA_SRC, VA_VRAM_BUF, DMA_TEST_BYTES as u32, "dma_h2d")?;
    rep.dma_d2h_us = ce_chan.copy_dma_1d(bus, VA_VRAM_BUF, VA_DMA_DST, DMA_TEST_BYTES as u32, "dma_d2h")?;
    fence(Ordering::Acquire);
    rep.dma_dst_fnv1a64 = fnv1a64(dst_slice);
    rep.dma_bit_exact = src_slice == dst_slice && rep.dma_src_fnv1a64 == rep.dma_dst_fnv1a64;
    if !rep.dma_bit_exact {
        return Err(LimbError::VerificationMismatch {
            stage: "dma_roundtrip",
            expected: rep.dma_src_fnv1a64,
            observed: rep.dma_dst_fnv1a64,
        });
    }
    rep.last_stage = "dma_roundtrip_ok";
    // Reuse `dst_slice` (`VA_DMA_DST`) as a 256 KiB zeroed source buffer for VRAM context zeroing.
    dst_slice.fill(0);
    fence(Ordering::SeqCst);
    // Map VRAM instance-block region (`+0x4_0000..+0x4_4000`) and zero GR/RECOV instance blocks
    // before channel creation (matching `kernel_channel_gm107.c:270`).
    gmmu.map_range_4k(arena, VA_VRAM_INST, rep.vram_alloc_phys + 0x4_0000, 16 * 1024, GmmuAperture::VidMem, true)?;
    invalidate_tlb(bus, rm)?;
    ce_chan.copy_dma_1d(bus, VA_DMA_DST, VA_VRAM_INST + 0x1000, 8192, "zero_gr_inst")?;

    // -----------------------------------------------------------------------
    // 5. Compute Channel (`0xCEC0`) + GR Context Promotion
    // -----------------------------------------------------------------------
    let mut gr_ctx_info_params = Nv2080CtrlInternalStaticGrGetContextBuffersInfoParams::zeroed();
    rm.rm_control(
        bus,
        H_CLIENT,
        H_SUBDEV,
        NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO,
        &mut gr_ctx_info_params,
    )?;
    let gr_ctx_info = gr_ctx_info_params.engineContextBuffersInfo[0];
    rep.diag_gr_main_sz = gr_ctx_info.engine[NV0080_CTRL_FIFO_ENG_CTX_ID_GRAPHICS].size;
    rep.diag_gr_main_align = gr_ctx_info.engine[NV0080_CTRL_FIFO_ENG_CTX_ID_GRAPHICS].alignment;

    let mut gr_chan = alloc_gpfifo_channel(
        bus,
        rm,
        &mut gmmu,
        arena,
        H_TSG_GR,
        H_CHAN_GR,
        1,
        NV2080_ENGINE_TYPE_GRAPHICS,
        rep.mthdbuf_size,
        rep.vram_alloc_phys + 0x4_1000,
        VA_GR_GPFIFO,
        VA_GR_PB,
        VA_GR_SEM,
    )?;
    rep.gr_chid = gr_chan.chid;
    rep.gr_doorbell_token = gr_chan.work_submit_token;

    let mut gr_obj_p = NvGrAllocationParameters {
        version: 2,
        flags: 0,
        size: core::mem::size_of::<NvGrAllocationParameters>() as u32,
        caps: 0,
    };
    rm.rm_alloc(
        bus,
        H_CLIENT,
        H_CHAN_GR,
        H_OBJ_GR,
        BLACKWELL_COMPUTE_B,
        Some(&mut gr_obj_p),
    )?;
    // Query GSP-RM's allocated GR context buffers, map them into our GMMU V3 VASpace,
    // and bind them via `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (`nvGpuOpsBindChannelResources`).
    rep.gr_promoted_buffers = bind_gsp_gr_context_buffers(
        bus,
        rm,
        &mut gmmu,
        arena,
        H_TSG_GR,
        H_CHAN_GR,
        VA_GR_CTX_BASE,
        &mut rep.diag_gr_main_sz,
        &mut rep.diag_gr_main_align,
    )?;
    schedule_tsg(bus, rm, H_TSG_GR)?;

    // Allocate & map span overflow area + local memory backing page
    const SPAN_BYTES: usize = 64 * 1024;
    let (_span_ptr, span_phys) = arena.alloc_pages(SPAN_BYTES)?;
    let (_lmem_ptr, lmem_phys) = arena.alloc_pages(4096)?;
    gmmu.map_range_4k(arena, VA_GR_SPAN, span_phys, SPAN_BYTES as u64, GmmuAperture::SysMemCoh, true)?;
    gmmu.map_range_4k(arena, VA_GR_LOCAL_MEM, lmem_phys, 4096, GmmuAperture::SysMemCoh, true)?;
    invalidate_tlb(bus, rm)?;

    // Query exact `classEngineID` for `H_OBJ_GR` via `NV906F_CTRL_GET_CLASS_ENGINEID`
    let mut ceid = Nv906fCtrlGetClassEngineidParams {
        hObject: H_OBJ_GR,
        classEngineID: 0,
        classID: 0,
        engineID: 0,
    };
    rm.rm_control(bus, H_CLIENT, H_CHAN_GR, NV906F_CTRL_GET_CLASS_ENGINEID, &mut ceid)?;

    gr_chan.init_compute_engine(
        bus,
        ceid.classEngineID,
        VA_SHARED_WINDOW,
        VA_LOCAL_WINDOW,
        VA_GR_LOCAL_MEM,
        VA_GR_SPAN,
        SPAN_BYTES as u32,
    )?;
    rep.last_stage = "gr_channel_ready";

    // Map all three real `sm_120` SASS kernels directly from the 4 KiB-aligned initrd bundle
    let (axpy_desc, _, axpy_code_phys) = bundle.kernel_axpy();
    let (gemm_desc, _, gemm_code_phys) = bundle.kernel_gemm();
    let (fault_desc, _, fault_code_phys) = bundle.kernel_fault();
    gmmu.map_range_4k(arena, VA_CODE_AXPY, axpy_code_phys, axpy_desc.code_len, GmmuAperture::SysMemCoh, true)?;
    gmmu.map_range_4k(arena, VA_CODE_GEMM, gemm_code_phys, gemm_desc.code_len, GmmuAperture::SysMemCoh, true)?;
    gmmu.map_range_4k(arena, VA_CODE_FAULT, fault_code_phys, fault_desc.code_len, GmmuAperture::SysMemCoh, true)?;

    // -----------------------------------------------------------------------
    // 6. Real `sm_120` Compute Kernel #1: Vector-AXPY (N = 4096)
    // -----------------------------------------------------------------------
    let axpy_bytes = AXPY_N * 4;
    let (axpy_x_ptr, axpy_x_phys) = arena.alloc_pages(axpy_bytes)?;
    let (axpy_y_ptr, axpy_y_phys) = arena.alloc_pages(axpy_bytes)?;
    let (qmd_axpy_ptr, qmd_axpy_phys) = arena.alloc_pages(4096)?;
    let (cb_axpy_ptr, cb_axpy_phys) = arena.alloc_pages(4096)?;

    gmmu.map_range_4k(arena, VA_AXPY_X, axpy_x_phys, axpy_bytes as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_AXPY_Y, axpy_y_phys, axpy_bytes as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_QMD_AXPY, qmd_axpy_phys, 4096, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_CB_AXPY, cb_axpy_phys, 4096, GmmuAperture::SysMemCoh, false)?;
    invalidate_tlb(bus, rm)?;

    let axpy_x = unsafe { core::slice::from_raw_parts_mut(axpy_x_ptr as *mut f32, AXPY_N) };
    let axpy_y = unsafe { core::slice::from_raw_parts_mut(axpy_y_ptr as *mut f32, AXPY_N) };
    let mut axpy_cpu_ref = [0u8; AXPY_N * 4];
    for i in 0..AXPY_N {
        let xv = ((i % 97) as i32 - 48) as f32 * 0.25;
        let yv = ((i % 53) as i32 - 26) as f32 * 0.5;
        axpy_x[i] = xv;
        axpy_y[i] = yv;
        let ref_val = (AXPY_ALPHA * xv) + yv;
        axpy_cpu_ref[i * 4..i * 4 + 4].copy_from_slice(&ref_val.to_le_bytes());
    }
    rep.axpy_cpu_fnv1a64 = fnv1a64(&axpy_cpu_ref);

    let mut axpy_params = [0u8; 24];
    axpy_params[0..8].copy_from_slice(&VA_AXPY_X.to_le_bytes());
    axpy_params[8..16].copy_from_slice(&VA_AXPY_Y.to_le_bytes());
    axpy_params[16..20].copy_from_slice(&AXPY_ALPHA.to_le_bytes());
    axpy_params[20..24].copy_from_slice(&(AXPY_N as u32).to_le_bytes());
    unsafe {
        write_cb0(cb_axpy_ptr, ((AXPY_N / 256) as u32, 1, 1), (256, 1, 1), axpy_desc.param_cb_offset, &axpy_params);
    }
    let axpy_seq = gr_chan.next_sem_value();
    let qmd_axpy = build_qmd_v05(
        VA_CODE_AXPY,
        &axpy_desc,
        ((AXPY_N / 256) as u32, 1, 1),
        (256, 1, 1),
        VA_CB_AXPY,
        0x400,
        Some(gr_chan.sem_va()),
        axpy_seq,
    );
    unsafe { write_volatile(qmd_axpy_ptr as *mut QmdV05_00, qmd_axpy); }
    fence(Ordering::SeqCst);

    gr_chan.dispatch_qmd_async(bus, VA_QMD_AXPY);
    rep.axpy_us = gr_chan.wait_sem(bus, "sm120_axpy", axpy_seq, 2_000_000)?;
    fence(Ordering::Acquire);
    let axpy_y_bytes = unsafe { core::slice::from_raw_parts(axpy_y_ptr, axpy_bytes) };
    rep.axpy_gpu_fnv1a64 = fnv1a64(axpy_y_bytes);
    rep.axpy_bit_exact = rep.axpy_gpu_fnv1a64 == rep.axpy_cpu_fnv1a64;
    if !rep.axpy_bit_exact {
        return Err(LimbError::VerificationMismatch {
            stage: "sm120_axpy",
            expected: rep.axpy_cpu_fnv1a64,
            observed: rep.axpy_gpu_fnv1a64,
        });
    }
    rep.last_stage = "axpy_parity_ok";

    // -----------------------------------------------------------------------
    // 7. Real `sm_120` Compute Kernel #2: Tiled 32x32 Shared-Memory FP32 GEMM
    // -----------------------------------------------------------------------
    let gemm_bytes = GEMM_N * GEMM_N * 4;
    let (gemm_a_ptr, gemm_a_phys) = arena.alloc_pages(gemm_bytes)?;
    let (gemm_b_ptr, gemm_b_phys) = arena.alloc_pages(gemm_bytes)?;
    let (gemm_c_ptr, gemm_c_phys) = arena.alloc_pages(gemm_bytes)?;
    let (qmd_gemm_ptr, qmd_gemm_phys) = arena.alloc_pages(4096)?;
    let (cb_gemm_ptr, cb_gemm_phys) = arena.alloc_pages(4096)?;

    gmmu.map_range_4k(arena, VA_GEMM_A, gemm_a_phys, gemm_bytes as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_GEMM_B, gemm_b_phys, gemm_bytes as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_GEMM_C, gemm_c_phys, gemm_bytes as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_QMD_GEMM, qmd_gemm_phys, 4096, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_CB_GEMM, cb_gemm_phys, 4096, GmmuAperture::SysMemCoh, false)?;
    invalidate_tlb(bus, rm)?;

    let ga = unsafe { core::slice::from_raw_parts_mut(gemm_a_ptr as *mut f32, GEMM_N * GEMM_N) };
    let gb = unsafe { core::slice::from_raw_parts_mut(gemm_b_ptr as *mut f32, GEMM_N * GEMM_N) };
    let gc = unsafe { core::slice::from_raw_parts_mut(gemm_c_ptr as *mut f32, GEMM_N * GEMM_N) };
    for r in 0..GEMM_N {
        for c in 0..GEMM_N {
            ga[r * GEMM_N + c] = (((r * 7 + c * 13) % 31) as i32 - 15) as f32 * 0.25;
            gb[r * GEMM_N + c] = (((r * 11 + c * 5) % 29) as i32 - 14) as f32 * 0.25;
            gc[r * GEMM_N + c] = 0.0;
        }
    }
    let mut gemm_cpu_ref = [0u8; GEMM_N * GEMM_N * 4];
    for r in 0..GEMM_N {
        for c in 0..GEMM_N {
            let mut acc = 0.0f32;
            for k in 0..GEMM_N {
                acc += ga[r * GEMM_N + k] * gb[k * GEMM_N + c];
            }
            let idx = (r * GEMM_N + c) * 4;
            gemm_cpu_ref[idx..idx + 4].copy_from_slice(&acc.to_le_bytes());
        }
    }
    rep.gemm_cpu_fnv1a64 = fnv1a64(&gemm_cpu_ref);

    let mut gemm_params = [0u8; 28];
    gemm_params[0..8].copy_from_slice(&VA_GEMM_A.to_le_bytes());
    gemm_params[8..16].copy_from_slice(&VA_GEMM_B.to_le_bytes());
    gemm_params[16..24].copy_from_slice(&VA_GEMM_C.to_le_bytes());
    gemm_params[24..28].copy_from_slice(&(GEMM_N as u32).to_le_bytes());
    unsafe {
        write_cb0(
            cb_gemm_ptr,
            ((GEMM_N / 16) as u32, (GEMM_N / 16) as u32, 1),
            (16, 16, 1),
            gemm_desc.param_cb_offset,
            &gemm_params,
        );
    }
    let gemm_seq = gr_chan.next_sem_value();
    let qmd_gemm = build_qmd_v05(
        VA_CODE_GEMM,
        &gemm_desc,
        ((GEMM_N / 16) as u32, (GEMM_N / 16) as u32, 1),
        (16, 16, 1),
        VA_CB_GEMM,
        0x400,
        Some(gr_chan.sem_va()),
        gemm_seq,
    );
    unsafe { write_volatile(qmd_gemm_ptr as *mut QmdV05_00, qmd_gemm); }
    fence(Ordering::SeqCst);

    gr_chan.dispatch_qmd_async(bus, VA_QMD_GEMM);
    rep.gemm_us = gr_chan.wait_sem(bus, "sm120_gemm", gemm_seq, 2_000_000)?;
    fence(Ordering::Acquire);
    let gemm_c_bytes = unsafe { core::slice::from_raw_parts(gemm_c_ptr, gemm_bytes) };
    rep.gemm_gpu_fnv1a64 = fnv1a64(gemm_c_bytes);
    rep.gemm_bit_exact = rep.gemm_gpu_fnv1a64 == rep.gemm_cpu_fnv1a64;
    if !rep.gemm_bit_exact {
        return Err(LimbError::VerificationMismatch {
            stage: "sm120_gemm",
            expected: rep.gemm_cpu_fnv1a64,
            observed: rep.gemm_gpu_fnv1a64,
        });
    }
    rep.last_stage = "gemm_parity_ok";

    // -----------------------------------------------------------------------
    // 8. 128 Back-to-Back User-Mode Doorbell Dispatch Latency Sweep (< 1.0 µs)
    //    Allocate 128 distinct 512-byte-aligned QMD slots (`64 KiB`) so Blackwell
    //    SKED never sees a duplicate in-flight QMD VA across the back-to-back burst.
    // -----------------------------------------------------------------------
    const QMD_STRIDE: usize = 512;
    const QMD_BURST_BYTES: usize = LATENCY_SAMPLES * QMD_STRIDE; // 64 KiB
    let (qmd_lat_ptr, qmd_lat_phys) = arena.alloc_pages(QMD_BURST_BYTES)?;
    let (cb_lat_ptr, cb_lat_phys) = arena.alloc_pages(4096)?;
    gmmu.map_range_4k(arena, VA_QMD_LAT, qmd_lat_phys, QMD_BURST_BYTES as u64, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_CB_LAT, cb_lat_phys, 4096, GmmuAperture::SysMemCoh, false)?;
    invalidate_tlb(bus, rm)?;

    // Stage 128 real sm_120 AXPY QMDs (alpha = 0.0 so y is unmodified, N = 256, 1 CTA each)
    let mut lat_params = [0u8; 24];
    lat_params[0..8].copy_from_slice(&VA_AXPY_X.to_le_bytes());
    lat_params[8..16].copy_from_slice(&VA_AXPY_Y.to_le_bytes());
    lat_params[16..20].copy_from_slice(&0.0f32.to_le_bytes());
    lat_params[20..24].copy_from_slice(&256u32.to_le_bytes());
    unsafe {
        write_cb0(cb_lat_ptr, (1, 1, 1), (256, 1, 1), axpy_desc.param_cb_offset, &lat_params);
    }
    let qmd_lat = build_qmd_v05(
        VA_CODE_AXPY,
        &axpy_desc,
        (1, 1, 1),
        (256, 1, 1),
        VA_CB_LAT,
        0x400,
        None,
        0,
    );
    let mut lat_pbs = [(0u64, 0u32); LATENCY_SAMPLES];
    for i in 0..LATENCY_SAMPLES {
        let qmd_va = VA_QMD_LAT + (i * QMD_STRIDE) as u64;
        unsafe {
            write_volatile(qmd_lat_ptr.add(i * QMD_STRIDE) as *mut QmdV05_00, qmd_lat);
        }
        lat_pbs[i] = gr_chan.stage_qmd_dispatch_pb(qmd_va);
    }
    fence(Ordering::SeqCst);

    let mut samples_ns = [0u64; LATENCY_SAMPLES];
    let t_sweep_start = bus.now_us();
    for i in 0..LATENCY_SAMPLES {
        let (pb_va, pb_len) = lat_pbs[i];
        let c0 = bus.rdtsc();
        gr_chan.kick_gpfifo(bus, pb_va, pb_len);
        let c1 = bus.rdtsc();
        samples_ns[i] = tsc_cycles_to_ns(c1.saturating_sub(c0), tsc_khz);
    }
    // Wait for GPU completion of all 128 back-to-back dispatches via host WFI semaphore release
    let drain_seq = gr_chan.next_sem_value();
    let drain_pb = [
        crate::channel::method_incr(0, NVCA6F_SEM_ADDR_LO, 5),
        gr_chan.sem_va() as u32,
        (gr_chan.sem_va() >> 32) as u32,
        drain_seq,
        0,
        NVCA6F_SEM_EXECUTE_OPERATION_RELEASE | (1u32 << 20),
    ];
    gr_chan.submit(bus, &drain_pb);
    gr_chan.wait_sem(bus, "doorbell_sweep_drain", drain_seq, 2_000_000)?;
    // Verify zero async RC faults occurred during the 128-dispatch burst
    rm.drain_async_events();
    if let Some(ev) = rm.last_rc_fault {
        return Err(LimbError::VerificationMismatch {
            stage: "doorbell_sweep_clean",
            expected: 0,
            observed: ev.except_type as u64,
        });
    }
    rep.dispatch_total_gpu_us = bus.now_us().saturating_sub(t_sweep_start);

    // Insertion-sort samples_ns to compute exact min / median / p95 / max
    for i in 1..LATENCY_SAMPLES {
        let key = samples_ns[i];
        let mut j = i;
        while j > 0 && samples_ns[j - 1] > key {
            samples_ns[j] = samples_ns[j - 1];
            j -= 1;
        }
        samples_ns[j] = key;
    }
    rep.dispatch_samples = LATENCY_SAMPLES;
    rep.dispatch_min_ns = samples_ns[0];
    rep.dispatch_median_ns = (samples_ns[LATENCY_SAMPLES / 2 - 1] + samples_ns[LATENCY_SAMPLES / 2]) / 2;
    rep.dispatch_p95_ns = samples_ns[(LATENCY_SAMPLES * 95) / 100];
    rep.dispatch_max_ns = samples_ns[LATENCY_SAMPLES - 1];
    rep.last_stage = "doorbell_latency_ok";

    // -----------------------------------------------------------------------
    // 9. Deliberate GMMU Fault Injection (`0x0000_00DE_ADBE_EF00`) + Recovery
    // -----------------------------------------------------------------------
    let (qmd_fault_ptr, qmd_fault_phys) = arena.alloc_pages(4096)?;
    let (cb_fault_ptr, cb_fault_phys) = arena.alloc_pages(4096)?;
    gmmu.map_range_4k(arena, VA_QMD_FAULT, qmd_fault_phys, 4096, GmmuAperture::SysMemCoh, false)?;
    gmmu.map_range_4k(arena, VA_CB_FAULT, cb_fault_phys, 4096, GmmuAperture::SysMemCoh, false)?;
    invalidate_tlb(bus, rm)?;

    let mut fault_params = [0u8; 16];
    // Real sm_120 kernel (`crucible_fault_trigger`) executes `STG.E` to unmapped
    // `DELIBERATE_FAULT_VA = 0x0000_00DE_ADBE_EF00`, triggering a real Blackwell
    // GMMU / SM illegal-address fault reported via `RC_TRIGGERED` + `OS_ERROR_LOG`.
    fault_params[0..8].copy_from_slice(&DELIBERATE_FAULT_VA.to_le_bytes());
    fault_params[8..12].copy_from_slice(&0xCAFE_F00Du32.to_le_bytes());
    unsafe {
        write_cb0(cb_fault_ptr, (1, 1, 1), (32, 1, 1), fault_desc.param_cb_offset, &fault_params);
    }
    let fault_seq = gr_chan.next_sem_value();
    let qmd_fault = build_qmd_v05(
        VA_CODE_FAULT,
        &fault_desc,
        (1, 1, 1),
        (32, 1, 1),
        VA_CB_FAULT,
        0x400,
        Some(gr_chan.sem_va()),
        fault_seq,
    );
    unsafe { write_volatile(qmd_fault_ptr as *mut QmdV05_00, qmd_fault); }
    fence(Ordering::SeqCst);

    rm.drain_async_events();
    rm.last_rc_fault = None;
    rm.last_xid_len = 0;
    gr_chan.dispatch_qmd_async(bus, VA_QMD_FAULT);

    let rc_ev = rm.wait_rc_fault(bus, 3_000_000)?;
    rep.fault_event = Some(rc_ev);
    rep.fault_xid_msg = rm.last_xid_msg;
    rep.fault_xid_len = rm.last_xid_len;
    rep.mmu_fault_queued_count = rm.mmu_fault_queued_count;
    rep.last_stage = "gmmu_fault_captured";

    // -----------------------------------------------------------------------
    // 10. Clean Recovery (< 1.0 s): Free Faulted Channel/TSG, Spawn Fresh Compute
    //     Channel, Re-run Clean sm_120 AXPY, Verify Bit-Exact Parity!
    // -----------------------------------------------------------------------
    let t_recov = bus.now_us();
    let _ = rm.rm_free(bus, H_CLIENT, H_CHAN_GR, H_OBJ_GR);
    let _ = rm.rm_free(bus, H_CLIENT, H_TSG_GR, H_CHAN_GR);
    let _ = rm.rm_free(bus, H_CLIENT, H_DEVICE, H_TSG_GR);

    let mut recov_chan = alloc_gpfifo_channel(
        bus,
        rm,
        &mut gmmu,
        arena,
        H_TSG_RECOV,
        H_CHAN_RECOV,
        2,
        NV2080_ENGINE_TYPE_GRAPHICS,
        rep.mthdbuf_size,
        rep.vram_alloc_phys + 0x4_2000,
        VA_RECOV_GPFIFO,
        VA_RECOV_PB,
        VA_RECOV_SEM,
    )?;
    rep.recovery_chid = recov_chan.chid;
    let mut gr_recov_p = NvGrAllocationParameters {
        version: 2,
        flags: 0,
        size: core::mem::size_of::<NvGrAllocationParameters>() as u32,
        caps: 0,
    };
    rm.rm_alloc(
        bus,
        H_CLIENT,
        H_CHAN_RECOV,
        H_OBJ_RECOV,
        BLACKWELL_COMPUTE_B,
        Some(&mut gr_recov_p),
    )?;
    let mut _recov_mask = 0u32;
    let mut _recov_meta = 0u32;
    bind_gsp_gr_context_buffers(
        bus,
        rm,
        &mut gmmu,
        arena,
        H_TSG_RECOV,
        H_CHAN_RECOV,
        VA_RECOV_CTX_BASE,
        &mut _recov_mask,
        &mut _recov_meta,
    )?;
    schedule_tsg(bus, rm, H_TSG_RECOV)?;
    let mut recov_ceid = Nv906fCtrlGetClassEngineidParams {
        hObject: H_OBJ_RECOV,
        classEngineID: 0,
        classID: 0,
        engineID: 0,
    };
    rm.rm_control(bus, H_CLIENT, H_CHAN_RECOV, NV906F_CTRL_GET_CLASS_ENGINEID, &mut recov_ceid)?;
    recov_chan.init_compute_engine(
        bus,
        recov_ceid.classEngineID,
        VA_SHARED_WINDOW,
        VA_LOCAL_WINDOW,
        VA_GR_LOCAL_MEM,
        VA_GR_SPAN,
        SPAN_BYTES as u32,
    )?;

    // Reset AXPY y input back to initial values and re-run clean sm_120 AXPY!
    for i in 0..AXPY_N {
        axpy_y[i] = ((i % 53) as i32 - 26) as f32 * 0.5;
    }
    let recov_seq = recov_chan.next_sem_value();
    let qmd_recov = build_qmd_v05(
        VA_CODE_AXPY,
        &axpy_desc,
        ((AXPY_N / 256) as u32, 1, 1),
        (256, 1, 1),
        VA_CB_AXPY,
        0x400,
        Some(recov_chan.sem_va()),
        recov_seq,
    );
    unsafe { write_volatile(qmd_axpy_ptr as *mut QmdV05_00, qmd_recov); }
    fence(Ordering::SeqCst);

    recov_chan.dispatch_qmd_async(bus, VA_QMD_AXPY);
    recov_chan.wait_sem(bus, "recovery_axpy", recov_seq, 2_000_000)?;
    rep.recovery_us = bus.now_us().saturating_sub(t_recov);
    fence(Ordering::Acquire);
    let recov_bytes = unsafe { core::slice::from_raw_parts(axpy_y_ptr, axpy_bytes) };
    rep.recovery_axpy_fnv1a64 = fnv1a64(recov_bytes);
    rep.recovery_bit_exact = rep.recovery_axpy_fnv1a64 == rep.axpy_cpu_fnv1a64;
    if !rep.recovery_bit_exact {
        return Err(LimbError::VerificationMismatch {
            stage: "recovery_axpy",
            expected: rep.axpy_cpu_fnv1a64,
            observed: rep.recovery_axpy_fnv1a64,
        });
    }

    rep.gmmu_mapped_pages = gmmu.mapped_pages();
    rep.gmmu_table_pages = gmmu.table_pages_alloc();
    rep.last_stage = "recovery_dispatch_ok";

    if let Some(sc) = rep_c {
        if bundle.has_stage_c_kernels() {
            rm.drain_async_events();
            rm.last_rc_fault = None;
            let sc_res = crate::stage_c::run_stage_c(
                bus,
                rm,
                &mut gmmu,
                arena,
                &mut ce_chan,
                &mut recov_chan,
                bundle,
                rep.vram_alloc_phys,
                sc,
            );
            rm.drain_async_events();
            if let Some(ev) = rm.last_rc_fault {
                sc.diag_rc_except = ev.except_type;
                sc.diag_rc_addr = ev.mmu_fault_addr;
            }
            sc_res?;
        }
    }

    if let Some(sd) = rep_d {
        if bundle.has_qwen4_cubin() {
            rm.drain_async_events();
            rm.last_rc_fault = None;
            let sd_res = crate::stage_d::run_stage_d(
                bus,
                rm,
                &mut gmmu,
                arena,
                &mut ce_chan,
                &mut recov_chan,
                bundle,
                rep.vram_alloc_phys,
                sd,
            );
            rm.drain_async_events();
            if let Some(ev) = rm.last_rc_fault {
                sd.diag_rc_except = ev.except_type;
                sd.diag_rc_addr = ev.mmu_fault_addr;
            }
            sd_res?;
        }
    }
    Ok(())
}
