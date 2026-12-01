//! Bare-metal Blackwell `GB202` (`10de:2b85`) backend implementing `ComputeLimb`
//! and the pinned `595.99.02` FSP Chain-of-Trust -> GSP-FMC -> GSP-RM cold-boot pipeline.

use core::ptr::write_volatile;
use core::sync::atomic::{fence, Ordering};

use crate::bindings_595_99_02::*;
use crate::bundle::FwBundleView;
use crate::fsp::{self, FspCommandResponse};
use crate::limb::{ComputeLimb, HardwareIdentity, LimbBootStage, LimbError, LimbHealth, MmioBus};
use crate::msgq::{self, GspMsgQueue};

/// PCI topology & BAR metadata supplied by the kernel after enumerating the PCIe device.
#[derive(Debug, Clone, Copy)]
pub struct PciDeviceInfo {
    pub vendor_id: u16,
    pub device_id: u16,
    pub subsystem_vendor_id: u16,
    pub subsystem_device_id: u16,
    pub revision_id: u8,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub bar0_phys: u64,
    pub bar1_phys: u64,
    pub bar1_size_bytes: u64,
    pub bar3_phys: u64,
}

/// Simple 4 KiB-aligned bump allocator over contiguous, identity-mapped guest DMA RAM.
pub struct DmaArena {
    base_ptr: *mut u8,
    base_phys: u64,
    capacity: usize,
    offset: usize,
}

impl DmaArena {
    /// # Safety
    /// `base_ptr` must be valid, writable, 4 KiB-aligned DMA-capable RAM of `capacity` bytes
    /// mapped contiguously at physical address `base_phys`.
    pub unsafe fn new(base_ptr: *mut u8, base_phys: u64, capacity: usize) -> Self {
        Self {
            base_ptr,
            base_phys,
            capacity,
            offset: 0,
        }
    }

    pub fn alloc_pages(&mut self, bytes: usize) -> Result<(*mut u8, u64), LimbError> {
        self.alloc_aligned(bytes, 4096)
    }

    pub fn alloc_aligned(&mut self, bytes: usize, align: usize) -> Result<(*mut u8, u64), LimbError> {
        let a = align.max(4096).next_power_of_two();
        let cur_phys = (self.base_phys as usize) + self.offset;
        let aligned_phys = (cur_phys + a - 1) & !(a - 1);
        let pad = aligned_phys - cur_phys;
        let start = self.offset.checked_add(pad).ok_or(LimbError::InsufficientDmaMemory {
            needed: bytes,
            available: self.capacity.saturating_sub(self.offset),
        })?;
        let aligned = (bytes + 4095) & !4095;
        let next = start.checked_add(aligned).ok_or(LimbError::InsufficientDmaMemory {
            needed: aligned,
            available: self.capacity.saturating_sub(start),
        })?;
        if next > self.capacity {
            return Err(LimbError::InsufficientDmaMemory {
                needed: aligned,
                available: self.capacity.saturating_sub(self.offset),
            });
        }
        let ptr = unsafe { self.base_ptr.add(start) };
        let phys = self.base_phys + start as u64;
        unsafe {
            core::ptr::write_bytes(ptr, 0, aligned);
        }
        self.offset = next;
        Ok((ptr, phys))
    }

    pub fn bytes_used(&self) -> usize {
        self.offset
    }
}

/// Convert an ASCII identifier (`<= 8` bytes, e.g. `"RMARGS"`, `"LOGINIT"`) into
/// the big-endian-packed `LibosAddress` (`_kgspGenerateInitArgId`).
pub const fn libos_id8(name: &[u8]) -> u64 {
    let mut id = 0u64;
    let mut i = 0;
    while i < name.len() && i < 8 {
        id = (id << 8) | (name[i] as u64);
        i += 1;
    }
    id
}

/// Compute VRAM capacity in bytes from `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`.
/// `LOWER_SCALE = bits 3:0`, `LOWER_MAG = bits 27:4`, unit = `1 MiB << scale`.
pub const fn decode_local_memory_range(reg: u32) -> u64 {
    let scale = (reg & 0xF) as u32;
    let mag = ((reg >> 4) & 0x00FF_FFFF) as u64;
    mag << (scale + 20)
}

/// Compute `WPR2` address in bytes from `NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO/HI`.
/// `VAL = bits 31:4`, alignment shift = `12` (`<< 12`).
pub const fn decode_wpr2_addr(reg: u32) -> u64 {
    ((reg >> 4) as u64) << NV_HUBMMU_PRI_MMU_WPR2_ADDR_ALIGNMENT
}

/// Compute `GB202` bare-metal `gspFwHeapSize` (`_kgspCalculateFwHeapSize`, `595.99.02`).
pub const fn calculate_gb202_fw_heap_size(vram_bytes: u64) -> u64 {
    let mem_gb = vram_bytes.div_ceil(1 << 30);
    let per_gb_raw = GSP_FW_HEAP_PARAM_SIZE_PER_GB * mem_gb;
    let per_gb = (per_gb_raw + ((1 << 20) - 1)) & !((1 << 20) - 1);
    let client_alloc = (GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE + ((1 << 20) - 1)) & !((1 << 20) - 1);
    GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS3_BAREMETAL
        + GSP_FW_HEAP_PARAM_BASE_RM_SIZE_GH100
        + per_gb
        + client_alloc
}

/// Build a 3-level Radix3 page table (`L0 -> L1 -> L2 -> data pages`) over a
/// contiguous physical buffer (`data_phys`, `data_len`), returning `L0` physical address.
pub fn build_radix3_table(
    arena: &mut DmaArena,
    data_phys: u64,
    data_len: u64,
) -> Result<u64, LimbError> {
    const ENTRIES_PER_PAGE: usize = 4096 / 8; // 512 u64 entries per 4 KiB page
    let num_data_pages = data_len.div_ceil(4096) as usize;
    let num_l2_pages = num_data_pages.div_ceil(ENTRIES_PER_PAGE);
    let num_l1_pages = num_l2_pages.div_ceil(ENTRIES_PER_PAGE);
    if num_l1_pages > ENTRIES_PER_PAGE {
        return Err(LimbError::InvalidFirmwareBundle("elf exceeds radix3 capacity"));
    }

    let (l2_ptr, l2_phys) = arena.alloc_pages(num_l2_pages * 4096)?;
    let (l1_ptr, l1_phys) = arena.alloc_pages(num_l1_pages * 4096)?;
    let (l0_ptr, l0_phys) = arena.alloc_pages(4096)?;

    unsafe {
        let l2 = l2_ptr as *mut u64;
        for i in 0..num_data_pages {
            write_volatile(l2.add(i), data_phys + (i as u64) * 4096);
        }
        let l1 = l1_ptr as *mut u64;
        for i in 0..num_l2_pages {
            write_volatile(l1.add(i), l2_phys + (i as u64) * 4096);
        }
        let l0 = l0_ptr as *mut u64;
        for i in 0..num_l1_pages {
            write_volatile(l0.add(i), l1_phys + (i as u64) * 4096);
        }
    }
    fence(Ordering::SeqCst);
    Ok(l0_phys)
}

/// Parsed subset of `GspStaticConfigInfo` returned by `GET_GSP_STATIC_INFO` (`65`).
#[derive(Debug, Clone, Copy)]
pub struct StaticGpuInfo {
    pub fb_length: u64,
    pub bar1_pde_base: u64,
    pub bar2_pde_base: u64,
    pub non_wpr_heap_offset: u64,
    pub frts_offset: u64,
    pub gpu_name: [u8; 64],
    pub gpu_name_len: usize,
}

impl StaticGpuInfo {
    pub fn name_str(&self) -> &str {
        core::str::from_utf8(&self.gpu_name[..self.gpu_name_len]).unwrap_or("")
    }
}

/// Complete structured telemetry report from a bare-metal `GB202` GSP cold-boot attempt.
#[derive(Debug, Clone, Copy)]
pub struct GspBootReport {
    pub last_stage: LimbBootStage,
    pub error: Option<LimbError>,
    pub local_mem_range_raw: u32,
    pub vram_bytes: u64,
    pub bar1_probe_ok: bool,
    pub bar1_probe_word: u64,
    pub pre_boot_health: LimbHealth,
    pub post_boot_health: LimbHealth,
    pub fsp_response: Option<FspCommandResponse>,
    pub cot_send_us: u64,
    pub target_mask_release_us: u64,
    pub lockdown_release_us: u64,
    pub gsp_init_done_us: u64,
    pub total_boot_us: u64,
    pub init_done_rpc_result: u32,
    pub init_done_d3hot: u32,
    pub rx_events_count: u32,
    pub rx_events_log: [u32; 16],
    pub static_info: Option<StaticGpuInfo>,
    pub dma_arena_bytes_used: usize,
    pub diag_statq_msg_count: u32,
    pub diag_statq_write_ptr: u32,
    pub diag_statq_rx_read_ptr: u32,
    pub diag_log_init_put: u64,
    pub diag_log_rm_put: u64,
    pub diag_log_krnl_put: u64,
    pub diag_crashcat_q0: u64,
    pub diag_pgsp_mb0: u32,
    pub diag_pgsp_mb1: u32,
    pub diag_pgsp_mb2: u32,
    pub diag_pgsp_mb3: u32,
}

/// Concrete Blackwell `GB202` compute limb driver.
pub struct Gb202Limb<M: MmioBus> {
    pub bus: M,
    pub pci: PciDeviceInfo,
    pub identity: Option<HardwareIdentity>,
    pub msgq: Option<GspMsgQueue>,
}

impl<M: MmioBus> Gb202Limb<M> {
    pub const fn new(bus: M, pci: PciDeviceInfo) -> Self {
        Self {
            bus,
            pci,
            identity: None,
            msgq: None,
        }
    }

    pub fn read_local_memory_range(&self) -> (u32, u64) {
        let raw = self.bus.read32(NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE);
        (raw, decode_local_memory_range(raw))
    }

    /// Execute the pinned `595.99.02` Blackwell `GB202` FSP COT -> GSP-FMC -> GSP-RM
    /// cold-boot sequence using `bundle` and `arena`.
    pub fn cold_boot_gsp(&mut self, bundle: &FwBundleView<'_>, arena: &mut DmaArena) -> GspBootReport {
        let t0 = self.bus.now_us();
        let (local_mem_range_raw, vram_bytes) = self.read_local_memory_range();
        let (bar1_probe_ok, bar1_probe_word) = match self.bus.bar1_read64(0) {
            Some(w) => (true, w),
            None => (false, 0),
        };
        let pre_boot_health = self.health_snapshot();

        let mut report = GspBootReport {
            last_stage: LimbBootStage::BarMapped,
            error: None,
            local_mem_range_raw,
            vram_bytes,
            bar1_probe_ok,
            bar1_probe_word,
            pre_boot_health,
            post_boot_health: pre_boot_health,
            fsp_response: None,
            cot_send_us: 0,
            target_mask_release_us: 0,
            lockdown_release_us: 0,
            gsp_init_done_us: 0,
            total_boot_us: 0,
            init_done_rpc_result: 0xFFFF_FFFF,
            init_done_d3hot: 0,
            rx_events_count: 0,
            rx_events_log: [0; 16],
            static_info: None,
            dma_arena_bytes_used: 0,
            diag_statq_msg_count: 0,
            diag_statq_write_ptr: 0,
            diag_statq_rx_read_ptr: 0,
            diag_log_init_put: 0,
            diag_log_rm_put: 0,
            diag_log_krnl_put: 0,
            diag_crashcat_q0: 0,
            diag_pgsp_mb0: 0,
            diag_pgsp_mb1: 0,
            diag_pgsp_mb2: 0,
            diag_pgsp_mb3: 0,
        };

        if let Err(err) = self.cold_boot_inner(bundle, arena, t0, &mut report) {
            report.error = Some(err);
        }
        report.post_boot_health = self.health_snapshot();
        report.diag_pgsp_mb0 = self.bus.read32(0x11_0804);
        report.diag_pgsp_mb1 = self.bus.read32(0x11_0808);
        report.diag_pgsp_mb2 = self.bus.read32(0x11_080C);
        report.diag_pgsp_mb3 = self.bus.read32(0x11_0810);
        report.total_boot_us = self.bus.now_us().saturating_sub(t0);
        report.dma_arena_bytes_used = arena.bytes_used();
        report
    }

    fn cold_boot_inner(
        &mut self,
        bundle: &FwBundleView<'_>,
        arena: &mut DmaArena,
        t0: u64,
        report: &mut GspBootReport,
    ) -> Result<(), LimbError> {
        // 1. Wait for FSP secure boot complete (`NV_THERM_I2CS_SCRATCH == 0xFF`).
        //    After a VFIO FLR reset, FSP takes ~0.5-2.0 s to finish GFW/memory init;
        //    LOCAL_MEMORY_RANGE and HUBMMU WPR2 registers only become valid after 0xFF.
        fsp::wait_fsp_boot_complete(&self.bus, 8_000_000)?;
        report.last_stage = LimbBootStage::FspBootComplete;

        // Re-read VRAM size and health now that FSP/GFW boot is complete!
        let (local_raw, vram_bytes) = self.read_local_memory_range();
        report.local_mem_range_raw = local_raw;
        report.vram_bytes = vram_bytes;
        report.pre_boot_health = self.health_snapshot();

        // 2. Verify WPR2 is down before starting cold boot (`kgspIsWpr2Up_GB100`).
        let health = report.pre_boot_health;
        if health.wpr2_up {
            return Err(LimbError::Wpr2AlreadyUp {
                lo: health.wpr2_lo_bytes,
                hi: health.wpr2_hi_bytes,
            });
        }
        report.last_stage = LimbBootStage::Wpr2VerifiedDown;

        // 2b. Program Blackwell GB202 sysmem flush buffer (`kmemsysProgramSysmemFlushBuffer_GB10B`)
        //     and wall-clock PTIMER (`tmrSetCurrentTime_HAL`) before booting GSP-RM!
        let (_flush_ptr, flush_phys) = arena.alloc_pages(4096)?;
        self.bus.write32(
            NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI,
            ((flush_phys >> 32) as u32) & 0x000F_FFFF,
        );
        self.bus.write32(
            NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO,
            (flush_phys as u32) & 0xFFFF_FF00,
        );

        // 3. Parse `RM_RISCV_UCODE_DESC` for the GB202 GSP-RM bootloader.
        let desc_bytes = bundle.gsp_boot_desc_bytes();
        if desc_bytes.len() < core::mem::size_of::<RmRiscvUcodeDesc>() {
            return Err(LimbError::InvalidFirmwareBundle("boot desc too small"));
        }
        let riscv_desc =
            unsafe { core::ptr::read_unaligned(desc_bytes.as_ptr() as *const RmRiscvUcodeDesc) };

        // 4. Build 3-level Radix3 page table over `.fwimage` (~72.8 MiB) in DMA RAM.
        let radix3_l0_phys = build_radix3_table(
            arena,
            bundle.gsp_fw_elf_phys(),
            bundle.header.gsp_fw_elf_len,
        )?;

        // 5. Allocate & initialize bidirectional command/status message queues (516 KiB).
        let (msgq_ptr, msgq_phys) = arena.alloc_pages(msgq::SHARED_MEM_SIZE)?;
        let mut msgq = unsafe { GspMsgQueue::init(msgq_ptr, msgq_phys) };

        // 6. Allocate RM state monitor buffer + `GspArgumentsCached` (RMARGS).
        let (_rm_mon_ptr, rm_mon_phys) = arena.alloc_pages(4096)?;
        let (gsp_args_ptr, gsp_args_phys) = arena.alloc_pages(4096)?;
        let mut gsp_args = GspArgumentsCached::zeroed();
        gsp_args.messageQueueInitArguments = msgq.init_arguments();
        gsp_args.srInitArguments.bInPMTransition = 0;
        gsp_args.gpuInstance = 0;
        gsp_args.bDmemStack = 1; // NV_REG_STR_RM_GSP_STACK_PLACEMENT_DEFAULT == DMEM
        gsp_args.rmStateMonitorBufferArgs.pa = rm_mon_phys;
        gsp_args.rmStateMonitorBufferArgs.size = 4096;
        unsafe {
            write_volatile(gsp_args_ptr as *mut GspArgumentsCached, gsp_args);
        }

        // 7. Allocate all LIBOS3 task log buffers + `LibosMemoryRegionInitArgument` table.
        //    Order matches `_kgspInitLibosLoggingStructures` (`LOGINIT` MUST be index 0).
        let log_specs: [(&[u8], usize); 8] = [
            (b"LOGINIT", 64 * 1024),
            (b"LOGINTR", 64 * 1024),
            (b"LOGRM", 64 * 1024),
            (b"LOGMNOC", 16 * 1024),
            (b"LOGDBG", 64 * 1024),
            (b"LOGROOT", 4 * 1024),
            (b"LOGRMON", 4 * 1024),
            (b"LOGKRNL", 64 * 1024),
        ];
        let mut log_ptrs = [core::ptr::null_mut::<u8>(); 8];
        let mut log_phys = [0u64; 8];
        for (i, &(_, sz)) in log_specs.iter().enumerate() {
            let (p, pa) = arena.alloc_pages(sz)?;
            // Per `kernel_gsp.c:3483`: store each log buffer's GPA in slot [1] (offset 8).
            unsafe {
                write_volatile((p as *mut u64).add(1), pa);
            }
            log_ptrs[i] = p;
            log_phys[i] = pa;
        }

        let (libos_args_ptr, libos_args_phys) =
            arena.alloc_pages(LIBOS_MEMORY_REGION_INIT_ARGUMENTS_MAX)?;
        unsafe {
            let dst = libos_args_ptr as *mut LibosMemoryRegionInitArgument;
            for (idx, &(name, sz)) in log_specs.iter().enumerate() {
                write_volatile(
                    dst.add(idx),
                    LibosMemoryRegionInitArgument {
                        id8: libos_id8(name),
                        pa: log_phys[idx],
                        size: sz as u64,
                        kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
                        loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
                        _pad: [0; 6],
                    },
                );
            }
            write_volatile(
                dst.add(log_specs.len()),
                LibosMemoryRegionInitArgument {
                    id8: libos_id8(b"RMARGS"),
                    pa: gsp_args_phys,
                    size: 4096,
                    kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
                    loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
                    _pad: [0; 6],
                },
            );
        }

        // 8. Allocate CrashCat report queue (4 KiB) + `GspFwWprMeta` (`kgspPopulateWprMeta_GH100`).
        let (crashcat_ptr, crashcat_phys) = arena.alloc_pages(4096)?;
        let (wpr_meta_ptr, wpr_meta_phys) = arena.alloc_pages(4096)?;
        let mut wpr_meta = GspFwWprMeta::zeroed();
        wpr_meta.magic = GSP_FW_WPR_META_MAGIC;
        wpr_meta.revision = GSP_FW_WPR_META_REVISION;
        wpr_meta.sysmemAddrOfRadix3Elf = radix3_l0_phys;
        wpr_meta.sizeOfRadix3Elf = bundle.header.gsp_fw_elf_len;
        wpr_meta.sysmemAddrOfBootloader = bundle.gsp_boot_img_phys();
        wpr_meta.sizeOfBootloader = bundle.header.gsp_boot_img_len;
        wpr_meta.bootloaderCodeOffset = riscv_desc.monitorCodeOffset as u64;
        wpr_meta.bootloaderDataOffset = riscv_desc.monitorDataOffset as u64;
        wpr_meta.bootloaderManifestOffset = riscv_desc.manifestOffset as u64;
        wpr_meta.sysmemAddrOfSignature = bundle.gsp_fw_sig_phys();
        wpr_meta.sizeOfSignature = bundle.header.gsp_fw_sig_len;
        wpr_meta.nonWprHeapSize = GB202_NON_WPR_HEAP_SIZE;
        wpr_meta.gspFwHeapSize = calculate_gb202_fw_heap_size(report.vram_bytes);
        wpr_meta.frtsSize = GB202_FRTS_SIZE;
        wpr_meta.vgaWorkspaceSize = GB202_VGA_WORKSPACE_SIZE;
        wpr_meta.sysmemAddrOfCrashReportQueue = crashcat_phys;
        wpr_meta.sizeOfCrashReportQueue = 4096;
        wpr_meta.pmuReservedSize = GB202_PMU_RESERVED_SIZE as u32;
        unsafe {
            write_volatile(wpr_meta_ptr as *mut GspFwWprMeta, wpr_meta);
        }

        // 9. Allocate & populate `GspFmcBootParams` (`kgspSetupGspFmcArgs_GH100`).
        let (fmc_args_ptr, fmc_args_phys) = arena.alloc_pages(4096)?;
        let mut fmc_args = GspFmcBootParams::zeroed();
        fmc_args.bootGspRmParams.target = GSP_DMA_TARGET_COHERENT_SYSTEM;
        fmc_args.bootGspRmParams.gspRmDescSize = core::mem::size_of::<GspFwWprMeta>() as u32;
        fmc_args.bootGspRmParams.gspRmDescOffset = wpr_meta_phys;
        fmc_args.bootGspRmParams.bIsGspRmBoot = 1;
        fmc_args.gspRmParams.target = GSP_DMA_TARGET_COHERENT_SYSTEM;
        fmc_args.gspRmParams.bootArgsOffset = libos_args_phys;
        unsafe {
            write_volatile(fmc_args_ptr as *mut GspFmcBootParams, fmc_args);
        }

        // 10. Build `NVDM_PAYLOAD_COT` (`GB202`: version=2, ECDSA P-384 96 B sig / 97 B pkey).
        let mut cot = NvdmPayloadCot::zeroed();
        cot.version = GB202_COT_PAYLOAD_VERSION;
        cot.size = core::mem::size_of::<NvdmPayloadCot>() as u16;
        cot.gspFmcSysmemOffset = bundle.gsp_fmc_img_phys();
        cot.frtsSysmemOffset = 0;
        cot.frtsSysmemSize = 0;
        cot.frtsVidmemOffset = GB202_FRTS_VIDMEM_OFFSET_FROM_END;
        cot.frtsVidmemSize = GB202_FRTS_SIZE as u32;
        cot.gspBootArgsSysmemOffset = fmc_args_phys;
        unsafe {
            let hash_dst = core::ptr::addr_of_mut!(cot.hash384) as *mut u8;
            core::ptr::copy_nonoverlapping(bundle.gsp_fmc_hash().as_ptr(), hash_dst, 48);
            let pkey_dst = core::ptr::addr_of_mut!(cot.publicKey) as *mut u8;
            core::ptr::copy_nonoverlapping(
                bundle.gsp_fmc_pkey().as_ptr(),
                pkey_dst,
                GB202_COT_PUBLIC_KEY_SIZE,
            );
            let sig_dst = core::ptr::addr_of_mut!(cot.signature) as *mut u8;
            core::ptr::copy_nonoverlapping(
                bundle.gsp_fmc_sig().as_ptr(),
                sig_dst,
                GB202_COT_SIGNATURE_SIZE,
            );
        }

        fence(Ordering::SeqCst);

        // 11. Send COT over FSP EMEM channel 0 and read FSP's command response.
        report.last_stage = LimbBootStage::CotPayloadSent;
        let fsp_resp = fsp::send_cot_and_read_ack(&self.bus, &cot, 5_000_000)?;
        report.fsp_response = Some(fsp_resp);
        report.cot_send_us = self.bus.now_us().saturating_sub(t0);
        report.last_stage = LimbBootStage::FspAckReceived;

        // 12. Wait for GSP PRIV target mask release (`_kfspIsGspTargetMaskReleased`).
        let tm_start = self.bus.now_us();
        loop {
            let hwcfg2 = self.bus.read32(NV_PGSP_FALCON_HWCFG2);
            if hwcfg2 != 0 && (hwcfg2 & 0xFFFF_FF00) != 0xBADF_4100 {
                break;
            }
            if self.bus.now_us().saturating_sub(tm_start) >= 5_000_000 {
                return Err(LimbError::GspTargetMaskTimeout {
                    last_hwcfg2: hwcfg2,
                    fmc_err: self.bus.read32(NV_PBUS_SW_SCRATCH_GSP_FMC_ERROR),
                });
            }
            self.bus.spin_hint();
        }
        report.target_mask_release_us = self.bus.now_us().saturating_sub(t0);
        report.last_stage = LimbBootStage::GspTargetMaskReleased;

        // 13. Queue init RPCs (`GSP_SET_SYSTEM_INFO` = 72, `SET_REGISTRY` = 73) and ring doorbell.
        let sys_info_payload = self.build_system_info_payload();
        msgq.send_rpc(
            &self.bus,
            NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO,
            &sys_info_payload,
        )?;
        // Send `SET_REGISTRY` with `RMSetClientRMAllocatedCtxBuffer = 0` so GSP-RM
        // manages & binds internal GR context buffers directly in VRAM while our
        // externally-owned `GMMU` V3 page tables translate all compute/DMA buffers.
        const REG_KEY: &[u8] = b"RMSetClientRMAllocatedCtxBuffer\0";
        let reg_total = 8 + 16 + REG_KEY.len(); // PackedRegistryTable (8) + PackedRegistryEntry (16) + key (32) = 56
        let mut reg_buf = [0u8; 64];
        reg_buf[0..4].copy_from_slice(&(reg_total as u32).to_le_bytes()); // size
        reg_buf[4..8].copy_from_slice(&1u32.to_le_bytes()); // numEntries = 1
        reg_buf[8..12].copy_from_slice(&24u32.to_le_bytes()); // entry[0].nameOffset = 24
        reg_buf[12] = 1; // REGISTRY_TABLE_ENTRY_TYPE_DWORD
        reg_buf[16..20].copy_from_slice(&0u32.to_le_bytes()); // data = 0 (DISABLED)
        reg_buf[20..24].copy_from_slice(&4u32.to_le_bytes()); // length = 4
        reg_buf[24..24 + REG_KEY.len()].copy_from_slice(REG_KEY);
        msgq.send_rpc(
            &self.bus,
            NV_VGPU_MSG_FUNCTION_SET_REGISTRY,
            &reg_buf[..reg_total],
        )?;
        report.last_stage = LimbBootStage::InitRpcsQueued;

        // 14. Wait for PRIV lockdown release (`_kgspLockdownReleasedOrFmcError`).
        let ld_start = self.bus.now_us();
        loop {
            let mailbox0 = self.bus.read32(NV_PGSP_FALCON_MAILBOX0);
            let mailbox1 = self.bus.read32(NV_PGSP_FALCON_MAILBOX1);
            let is_boot_args_pa = mailbox0 == (fmc_args_phys as u32)
                && mailbox1 == ((fmc_args_phys >> 32) as u32);
            if mailbox0 != 0 && !is_boot_args_pa {
                let fmc_err = self.bus.read32(NV_PBUS_SW_SCRATCH_GSP_FMC_ERROR);
                return Err(LimbError::GspFmcError { mailbox0, fmc_err });
            }
            let hwcfg2 = self.bus.read32(NV_PGSP_FALCON_HWCFG2);
            if (hwcfg2 & NV_PFALCON_FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN_MASK) == 0 {
                break;
            }
            if self.bus.now_us().saturating_sub(ld_start) >= 5_000_000 {
                return Err(LimbError::GspLockdownTimeout {
                    last_hwcfg2: hwcfg2,
                    mailbox0,
                    fmc_err: self.bus.read32(NV_PBUS_SW_SCRATCH_GSP_FMC_ERROR),
                });
            }
            self.bus.spin_hint();
        }
        let fmc_err = self.bus.read32(NV_PBUS_SW_SCRATCH_GSP_FMC_ERROR);
        let mailbox0 = self.bus.read32(NV_PGSP_FALCON_MAILBOX0);
        if fmc_err != 0 || mailbox0 != 0 {
            return Err(LimbError::GspFmcError { mailbox0, fmc_err });
        }
        report.lockdown_release_us = self.bus.now_us().saturating_sub(t0);
        report.last_stage = LimbBootStage::GspLockdownReleased;

        // 15. Program `NV_PGSP_FALCON_OS` and verify RISC-V `CPUCTL.ACTIVE_STAT`.
        self.bus.write32(NV_PGSP_FALCON_OS, riscv_desc.appVersion);
        let cpuctl = self.bus.read32(NV_PGSP_RISCV_CPUCTL);
        if (cpuctl & NV_PRISCV_RISCV_CPUCTL_ACTIVE_STAT_MASK) == 0 {
            return Err(LimbError::GspRiscvNotActive { cpuctl });
        }
        report.last_stage = LimbBootStage::GspRiscvActive;

        // 16. Link status queue (`GspStatusQueueInit`) and poll for `NV_VGPU_MSG_EVENT_GSP_INIT_DONE`.
        let link_res = msgq.link_status_queue(&self.bus, 8_000_000);
        // Capture post-link DMA diagnostics regardless of whether linking succeeded.
        let snap_diag = |rep: &mut GspBootReport| unsafe {
            let stx = core::ptr::read_volatile(msgq_ptr.add(msgq::STAT_QUEUE_OFFSET) as *const MsgqTxHeader);
            let srx = core::ptr::read_volatile(
                msgq_ptr.add(msgq::STAT_QUEUE_OFFSET + msgq::CMD_RX_HDR_OFF as usize) as *const MsgqRxHeader,
            );
            rep.diag_statq_msg_count = stx.msgCount;
            rep.diag_statq_write_ptr = stx.writePtr;
            rep.diag_statq_rx_read_ptr = srx.readPtr;
            rep.diag_log_init_put = core::ptr::read_volatile(log_ptrs[0] as *const u64);
            rep.diag_log_rm_put = core::ptr::read_volatile(log_ptrs[2] as *const u64);
            rep.diag_log_krnl_put = core::ptr::read_volatile(log_ptrs[7] as *const u64);
            rep.diag_crashcat_q0 = core::ptr::read_volatile(crashcat_ptr as *const u64);
        };
        if let Err(e) = link_res {
            snap_diag(report);
            return Err(e);
        }

        let mut rx_buf = [0u8; 2048];
        let wait_start = self.bus.now_us();
        let mut last_event = 0u32;
        loop {
            if let Some((rpc_hdr, payload_len)) = msgq.try_recv_rpc(&mut rx_buf) {
                last_event = rpc_hdr.function;
                let idx = report.rx_events_count as usize;
                if idx < report.rx_events_log.len() {
                    report.rx_events_log[idx] = rpc_hdr.function;
                }
                report.rx_events_count = report.rx_events_count.saturating_add(1);

                if rpc_hdr.function == NV_VGPU_MSG_EVENT_GSP_INIT_DONE {
                    report.init_done_rpc_result = rpc_hdr.rpc_result;
                    if payload_len >= 4 {
                        report.init_done_d3hot =
                            u32::from_le_bytes([rx_buf[0], rx_buf[1], rx_buf[2], rx_buf[3]]);
                    }
                    if rpc_hdr.rpc_result != 0 {
                        snap_diag(report);
                        return Err(LimbError::GspInitDoneFailed {
                            rpc_result: rpc_hdr.rpc_result,
                        });
                    }
                    report.gsp_init_done_us = self.bus.now_us().saturating_sub(t0);
                    report.last_stage = LimbBootStage::GspInitDone;
                    break;
                }
            }
            if self.bus.now_us().saturating_sub(wait_start) >= 10_000_000 {
                snap_diag(report);
                return Err(LimbError::GspInitDoneTimeout {
                    last_event,
                    rx_count: report.rx_events_count,
                });
            }
            self.bus.spin_hint();
        }
        snap_diag(report);

        // 17. Query `GET_GSP_STATIC_INFO` (function 65) to verify live bidirectional RPC!
        let empty_static = [0u8; GSP_STATIC_CONFIG_INFO_SIZE];
        if msgq
            .send_rpc(
                &self.bus,
                NV_VGPU_MSG_FUNCTION_GET_GSP_STATIC_INFO,
                &empty_static,
            )
            .is_ok()
        {
            let q_start = self.bus.now_us();
            while self.bus.now_us().saturating_sub(q_start) < 2_000_000 {
                if let Some((hdr, plen)) = msgq.try_recv_rpc(&mut rx_buf) {
                    if hdr.function == NV_VGPU_MSG_FUNCTION_GET_GSP_STATIC_INFO
                        && hdr.rpc_result == 0
                        && plen >= GSP_STATIC_CONFIG_INFO_SIZE
                    {
                        report.static_info = Some(parse_static_config_info(&rx_buf[..plen]));
                        report.last_stage = LimbBootStage::StaticInfoReceived;
                        break;
                    }
                }
                self.bus.spin_hint();
            }
        }

        // Retain the active bidirectional GSP-RM message queue for Stage B RM/Channel RPCs.
        self.msgq = Some(msgq);
        Ok(())
    }

    fn build_system_info_payload(&self) -> [u8; GSP_SYSTEM_INFO_SIZE] {
        let mut buf = [0u8; GSP_SYSTEM_INFO_SIZE];
        let write_u64 = |b: &mut [u8], off: usize, v: u64| {
            b[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let write_u32 = |b: &mut [u8], off: usize, v: u32| {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };

        let pci_dev_id = ((self.pci.device_id as u32) << 16) | (self.pci.vendor_id as u32);
        let pci_sub_id =
            ((self.pci.subsystem_device_id as u32) << 16) | (self.pci.subsystem_vendor_id as u32);
        let domain_bdf =
            ((self.pci.bus as u64) << 8) | ((self.pci.dev as u64) << 3) | (self.pci.func as u64);

        write_u64(&mut buf, GSP_SYSTEM_INFO_OFF_GPU_PHYS_ADDR, self.pci.bar0_phys);
        write_u64(&mut buf, GSP_SYSTEM_INFO_OFF_GPU_PHYS_FB_ADDR, self.pci.bar1_phys);
        write_u64(&mut buf, GSP_SYSTEM_INFO_OFF_GPU_PHYS_INST_ADDR, self.pci.bar3_phys);
        write_u64(&mut buf, GSP_SYSTEM_INFO_OFF_NV_DOMAIN_BDF, domain_bdf);
        write_u64(&mut buf, GSP_SYSTEM_INFO_OFF_MAX_USER_VA, 0x0000_7FFF_FFFF_F000);
        write_u32(&mut buf, GSP_SYSTEM_INFO_OFF_PCI_DEVICE_ID, pci_dev_id);
        write_u32(&mut buf, GSP_SYSTEM_INFO_OFF_PCI_SUB_DEVICE_ID, pci_sub_id);
        write_u32(&mut buf, GSP_SYSTEM_INFO_OFF_PCI_REVISION_ID, self.pci.revision_id as u32);
        buf[GSP_SYSTEM_INFO_OFF_FLR_SUPPORTED] = 1;
        buf[GSP_SYSTEM_INFO_OFF_64B_BAR0_SUPPORTED] = 0;
        buf[GSP_SYSTEM_INFO_OFF_IS_PASSTHRU] = 1;
        write_u64(&mut buf, GSP_SYSTEM_INFO_OFF_HOST_PAGE_SIZE, 4096);
        buf
    }
}

fn parse_static_config_info(buf: &[u8]) -> StaticGpuInfo {
    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ])
    };
    let mut gpu_name = [0u8; 64];
    let raw_name = &buf[GSP_STATIC_CONFIG_OFF_GPU_NAME_STRING..GSP_STATIC_CONFIG_OFF_GPU_NAME_STRING + 64];
    gpu_name.copy_from_slice(raw_name);
    let gpu_name_len = gpu_name.iter().position(|&c| c == 0).unwrap_or(64);

    StaticGpuInfo {
        fb_length: read_u64(GSP_STATIC_CONFIG_OFF_FB_LENGTH),
        bar1_pde_base: read_u64(GSP_STATIC_CONFIG_OFF_BAR1_PDE_BASE),
        bar2_pde_base: read_u64(GSP_STATIC_CONFIG_OFF_BAR2_PDE_BASE),
        non_wpr_heap_offset: read_u64(GSP_STATIC_CONFIG_OFF_FW_WPR_LAYOUT_OFFSET),
        frts_offset: read_u64(GSP_STATIC_CONFIG_OFF_FW_WPR_LAYOUT_OFFSET + 8),
        gpu_name,
        gpu_name_len,
    }
}

impl<M: MmioBus> ComputeLimb for Gb202Limb<M> {
    fn backend_kind(&self) -> &'static str {
        "nvidia-gb202"
    }

    fn probe(&mut self) -> Result<HardwareIdentity, LimbError> {
        let boot0 = self.bus.read32(NV_PMC_BOOT_0);
        let boot42 = self.bus.read32(NV_PMC_BOOT_42);
        if boot0 == 0 || boot0 == 0xFFFF_FFFF {
            return Err(LimbError::InvalidHardwareId { got: boot0 });
        }
        let (_, vram_bytes) = self.read_local_memory_range();
        let id = HardwareIdentity {
            vendor_id: self.pci.vendor_id,
            device_id: self.pci.device_id,
            subsystem_vendor_id: self.pci.subsystem_vendor_id,
            subsystem_device_id: self.pci.subsystem_device_id,
            revision_id: self.pci.revision_id,
            pci_bus: self.pci.bus,
            pci_dev: self.pci.dev,
            pci_func: self.pci.func,
            boot_id_0: boot0,
            boot_id_42: boot42,
            arch_code: ((boot42 >> 20) & 0x1FF) as u16,
            impl_code: ((boot42 >> 16) & 0xF) as u8,
            rev_major: ((boot42 >> 12) & 0xF) as u8,
            rev_minor: ((boot42 >> 8) & 0xF) as u8,
            bar0_phys: self.pci.bar0_phys,
            bar1_phys: self.pci.bar1_phys,
            bar1_size_bytes: self.pci.bar1_size_bytes,
            vram_bytes,
        };
        self.identity = Some(id);
        Ok(id)
    }

    fn health_snapshot(&self) -> LimbHealth {
        let fsp_boot_scratch = self.bus.read32(NV_THERM_I2CS_SCRATCH);
        let wpr2_lo_raw = self.bus.read32(NV_HUBMMU_PRI_MMU_WPR2_ADDR_LO);
        let wpr2_hi_raw = self.bus.read32(NV_HUBMMU_PRI_MMU_WPR2_ADDR_HI);
        let wpr2_lo_bytes = decode_wpr2_addr(wpr2_lo_raw);
        let wpr2_hi_bytes = decode_wpr2_addr(wpr2_hi_raw);
        // Per `kgspIsWpr2Up_GB100`: WPR2 is up when HI != 0 (and not 0xBADF... / 0xFFFF...).
        let wpr2_hi_val = wpr2_hi_raw >> 4;
        let wpr2_up = wpr2_hi_val != 0 && wpr2_hi_raw != 0xFFFF_FFFF && (wpr2_hi_raw & 0xFFFF_0000) != 0xBADF_0000;
        let gsp_hwcfg2 = self.bus.read32(NV_PGSP_FALCON_HWCFG2);
        let gsp_mailbox0 = self.bus.read32(NV_PGSP_FALCON_MAILBOX0);
        let gsp_mailbox1 = self.bus.read32(NV_PGSP_FALCON_MAILBOX1);
        let gsp_riscv_cpuctl = self.bus.read32(NV_PGSP_RISCV_CPUCTL);
        let gsp_riscv_active = (gsp_riscv_cpuctl & NV_PRISCV_RISCV_CPUCTL_ACTIVE_STAT_MASK) != 0
            && gsp_riscv_cpuctl != 0xFFFF_FFFF;
        let sec2_hwcfg2 = self.bus.read32(NV_PSEC_FALCON_HWCFG2);
        let sec2_riscv_cpuctl = self.bus.read32(NV_PSEC_RISCV_CPUCTL);
        let fmc_scratch_err = self.bus.read32(NV_PBUS_SW_SCRATCH_GSP_FMC_ERROR);

        LimbHealth {
            fsp_boot_scratch,
            fsp_boot_complete: fsp_boot_scratch == NV_THERM_I2CS_SCRATCH_FSP_BOOT_COMPLETE_STATUS_SUCCESS,
            wpr2_lo_bytes,
            wpr2_hi_bytes,
            wpr2_up,
            gsp_hwcfg2,
            gsp_mailbox0,
            gsp_mailbox1,
            gsp_riscv_cpuctl,
            gsp_riscv_active,
            sec2_hwcfg2,
            sec2_riscv_cpuctl,
            fmc_scratch_err,
        }
    }

    fn vram_bytes(&self) -> u64 {
        self.read_local_memory_range().1
    }
}
