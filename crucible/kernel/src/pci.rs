use core::arch::asm;
use core::ptr;

use crucible_gb202::bundle::FwBundleView;
use crucible_gb202::gb202::{DmaArena, Gb202Limb, GspBootReport, PciDeviceInfo};
use crucible_gb202::limb::{ComputeLimb, LimbBootStage, LimbError, MmioBus};
use crucible_gb202::stage_b::{run_stage_b_c_d, StageBReport};
use crucible_gb202::stage_c::StageCReport;
use crucible_gb202::stage_d::StageDReport;

use crate::boot::{map_bar1_window, map_mmio_2m};
use crate::serial::{inl, outl};
use crate::serial_println;

const PCI_CONFIG_ADDRESS: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

const NVIDIA_VENDOR_ID: u16 = 0x10DE;
const GB202_DEVICE_ID: u16 = 0x2B85;

// Clean 64 MiB-aligned guest physical MMIO base inside Q35's 32-bit PCI hole
// (above guest RAM and well below 0xE000_0000 MMCONFIG / 0xDEAD_0000 guard page).
const DEFAULT_BAR0_GUEST_PHYS: u32 = 0xC000_0000;
// Clean 32 MiB-aligned guest physical base for BAR3 (above 16 MiB BAR0).
const DEFAULT_BAR3_GUEST_PHYS: u64 = 0xC400_0000;
// Clean 32 GiB-aligned guest physical base for 32 GiB BAR1 inside Q35's 64 GiB 64-bit hole.
const DEFAULT_BAR1_GUEST_PHYS: u64 = 0x0000_0008_0000_0000;

const BAR1_WORKING_WINDOW_BYTES: u64 = 16 * 1024 * 1024;
const DMA_ARENA_CAPACITY: usize = 64 * 1024 * 1024; // 64 MiB contiguous DMA workspace (covers 16 MiB H2D/D2H bulk DMA + Stage B/C)

#[inline]
fn pci_cfg_addr(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    0x8000_0000u32
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((offset as u32) & 0xFC)
}

pub fn pci_read32(bus: u8, dev: u8, func: u8, offset: u8) -> u32 {
    unsafe {
        outl(PCI_CONFIG_ADDRESS, pci_cfg_addr(bus, dev, func, offset));
        inl(PCI_CONFIG_DATA)
    }
}

pub fn pci_write32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) {
    unsafe {
        outl(PCI_CONFIG_ADDRESS, pci_cfg_addr(bus, dev, func, offset));
        outl(PCI_CONFIG_DATA, val);
    }
}

#[inline]
fn rdtsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "lfence",
            "rdtsc",
            "lfence",
            out("eax") lo,
            out("edx") hi,
            options(nostack, preserves_flags)
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

/// Bare-metal `MmioBus` backed by direct volatile MMIO reads/writes to mapped `BAR0` and `BAR1`.
pub struct KernelMmioBus {
    bar0_va: u64,
    bar1_va: Option<u64>,
    bar1_window_bytes: u64,
}

impl MmioBus for KernelMmioBus {
    #[inline]
    fn read32(&self, offset: u32) -> u32 {
        unsafe { ptr::read_volatile((self.bar0_va + offset as u64) as *const u32) }
    }

    #[inline]
    fn write32(&self, offset: u32, val: u32) {
        unsafe { ptr::write_volatile((self.bar0_va + offset as u64) as *mut u32, val) }
    }

    #[inline]
    fn bar1_read64(&self, offset: u64) -> Option<u64> {
        let base = self.bar1_va?;
        if offset.checked_add(8)? > self.bar1_window_bytes {
            return None;
        }
        Some(unsafe { ptr::read_volatile((base + offset) as *const u64) })
    }

    #[inline]
    fn bar1_write64(&self, offset: u64, val: u64) -> bool {
        let Some(base) = self.bar1_va else {
            return false;
        };
        if offset.checked_add(8).map(|e| e > self.bar1_window_bytes).unwrap_or(true) {
            return false;
        }
        unsafe { ptr::write_volatile((base + offset) as *mut u64, val) };
        true
    }

    #[inline]
    fn now_us(&self) -> u64 {
        // Approximate microseconds on ~4.0-4.3 GHz host TSC without touching GPU PTIMER.
        rdtsc() / 4000
    }

    #[inline]
    fn rdtsc(&self) -> u64 {
        rdtsc()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Gb202ProbeResult {
    pub nv_pmc_boot_42: u32,
    pub gsp_stage: Option<LimbBootStage>,
    pub gsp_init_done: bool,
}

/// Size and optionally assign a 64-bit PCI BAR pair at `(lo_off, lo_off + 4)`.
fn setup_bar64(bus: u8, dev: u8, func: u8, lo_off: u8, fallback_addr: u64) -> (u64, u64, &'static str) {
    let orig_lo = pci_read32(bus, dev, func, lo_off);
    let orig_hi = pci_read32(bus, dev, func, lo_off + 4);
    let is_64bit = ((orig_lo >> 1) & 0x3) == 0x2;
    let orig_addr = if is_64bit {
        ((orig_hi as u64) << 32) | ((orig_lo & !0xFu32) as u64)
    } else {
        (orig_lo & !0xFu32) as u64
    };

    pci_write32(bus, dev, func, lo_off, 0xFFFF_FFFF);
    if is_64bit {
        pci_write32(bus, dev, func, lo_off + 4, 0xFFFF_FFFF);
    }
    let mask_lo = pci_read32(bus, dev, func, lo_off) & !0xFu32;
    let mask_hi = if is_64bit {
        pci_read32(bus, dev, func, lo_off + 4)
    } else {
        0xFFFF_FFFF
    };
    let mask = ((mask_hi as u64) << 32) | (mask_lo as u64);
    let size = if mask == 0 {
        0u64
    } else {
        (!mask).wrapping_add(1)
    };

    let (assigned_addr, assigned_by) = if orig_addr != 0 {
        pci_write32(bus, dev, func, lo_off, orig_lo);
        if is_64bit {
            pci_write32(bus, dev, func, lo_off + 4, orig_hi);
        }
        (orig_addr, "firmware")
    } else if size != 0 {
        let flags = orig_lo & 0xFu32;
        pci_write32(bus, dev, func, lo_off, (fallback_addr as u32 & !0xFu32) | flags);
        if is_64bit {
            pci_write32(bus, dev, func, lo_off + 4, (fallback_addr >> 32) as u32);
        }
        (fallback_addr, "kernel")
    } else {
        (0, "none")
    };

    let rb_lo = pci_read32(bus, dev, func, lo_off);
    let rb_hi = if is_64bit {
        pci_read32(bus, dev, func, lo_off + 4)
    } else {
        0
    };
    let readback = ((rb_hi as u64) << 32) | ((rb_lo & !0xFu32) as u64);
    let _ = assigned_addr;
    (readback, size, assigned_by)
}

/// Enumerate PCI buses 0..=4 via legacy config space (`0xCF8`/`0xCFC`).
/// If an NVIDIA `10de:2b85` (`GB202`) is present:
/// 1. Assign & map `BAR0` (UC) and a `16 MiB` working window of 64-bit `BAR1`.
/// 2. Probe via `Gb202Limb` (`ComputeLimb`), emitting `gb202_bar0` + `gb202_regs`.
/// 3. If `initrd` firmware bundle is present, execute the `595.99.02` FSP COT + GSP-RM
///    cold-boot sequence and emit `gb202_gsp_boot`.
pub fn scan_and_probe_gb202(initrd: Option<(u64, u64)>) -> Option<Gb202ProbeResult> {
    let mut found: Option<Gb202ProbeResult> = None;

    for bus in 0u8..=4u8 {
        for dev in 0u8..32u8 {
            for func in 0u8..8u8 {
                let id = pci_read32(bus, dev, func, 0x00);
                let vendor = (id & 0xFFFF) as u16;
                if vendor == 0xFFFF {
                    if func == 0 {
                        break;
                    }
                    continue;
                }
                let device = ((id >> 16) & 0xFFFF) as u16;
                let class_reg = pci_read32(bus, dev, func, 0x08);
                let revision_id = (class_reg & 0xFF) as u8;
                let class_code = class_reg >> 8;

                if vendor == NVIDIA_VENDOR_ID && device == GB202_DEVICE_ID {
                    let probe = probe_and_boot_gb202(bus, dev, func, revision_id, class_code, initrd);
                    if found.is_none() {
                        found = probe;
                    }
                }

                if func == 0 {
                    let hdr = (pci_read32(bus, dev, 0, 0x0C) >> 16) & 0xFF;
                    if (hdr & 0x80) == 0 {
                        break;
                    }
                }
            }
        }
    }

    found
}

fn probe_and_boot_gb202(
    bus: u8,
    dev: u8,
    func: u8,
    revision_id: u8,
    class_code: u32,
    initrd: Option<(u64, u64)>,
) -> Option<Gb202ProbeResult> {
    let cmd_status = pci_read32(bus, dev, func, 0x04);
    let orig_cmd = (cmd_status & 0xFFFF) as u16;
    let subsys = pci_read32(bus, dev, func, 0x2C);
    let subsys_vendor = (subsys & 0xFFFF) as u16;
    let subsys_device = ((subsys >> 16) & 0xFFFF) as u16;

    // Disable memory & IO decode while sizing BAR0, BAR1, BAR3.
    pci_write32(bus, dev, func, 0x04, (orig_cmd & !0x0003) as u32);

    // BAR0 (32-bit MMIO)
    let orig_bar0 = pci_read32(bus, dev, func, 0x10);
    let orig_bar0_addr = orig_bar0 & !0xFu32;
    pci_write32(bus, dev, func, 0x10, 0xFFFF_FFFF);
    let mask0 = pci_read32(bus, dev, func, 0x10) & !0xFu32;
    let bar0_size = if mask0 == 0 {
        0u64
    } else {
        ((!mask0).wrapping_add(1)) as u64
    };
    let assigned_by = if orig_bar0_addr != 0 {
        pci_write32(bus, dev, func, 0x10, orig_bar0);
        "firmware"
    } else {
        pci_write32(bus, dev, func, 0x10, DEFAULT_BAR0_GUEST_PHYS);
        "kernel"
    };

    // BAR1 (64-bit 32 GiB framebuffer aperture) & BAR3 (64-bit 32 MiB instmem)
    let (bar1_phys, bar1_size, bar1_by) = setup_bar64(bus, dev, func, 0x14, DEFAULT_BAR1_GUEST_PHYS);
    let (bar3_phys, bar3_size, _bar3_by) = setup_bar64(bus, dev, func, 0x1C, DEFAULT_BAR3_GUEST_PHYS);

    // Enable Memory Space (bit 1) + Bus Master (bit 2).
    let new_cmd = (orig_cmd | 0x0006) as u32;
    pci_write32(bus, dev, func, 0x04, new_cmd);
    let readback_bar0 = (pci_read32(bus, dev, func, 0x10) & !0xFu32) as u64;

    serial_println!(
        "{{\"event\":\"pci_device\",\"bdf\":\"{:02x}:{:02x}.{:x}\",\"vendor\":\"0x10de\",\"device\":\"0x2b85\",\"class\":\"0x{:06x}\",\"bar0_phys\":\"0x{:x}\",\"bar0_size\":\"0x{:x}\",\"bar0_assigned_by\":\"{}\",\"bar1_phys\":\"0x{:x}\",\"bar1_size\":\"0x{:x}\",\"bar1_assigned_by\":\"{}\",\"bar3_phys\":\"0x{:x}\",\"bar3_size\":\"0x{:x}\"}}",
        bus,
        dev,
        func,
        class_code,
        readback_bar0,
        bar0_size,
        assigned_by,
        bar1_phys,
        bar1_size,
        bar1_by,
        bar3_phys,
        bar3_size
    );

    if readback_bar0 == 0 || bar0_size == 0 {
        serial_println!("{{\"event\":\"gb202_error\",\"reason\":\"invalid BAR0 after assignment\"}}");
        return None;
    }

    if let Err(msg) = map_mmio_2m(readback_bar0, bar0_size) {
        serial_println!(
            "{{\"event\":\"gb202_error\",\"reason\":\"{}\",\"bar0_phys\":\"0x{:x}\"}}",
            msg,
            readback_bar0
        );
        return None;
    }

    let bar1_va = if bar1_phys != 0 && bar1_size != 0 {
        map_bar1_window(bar1_phys, BAR1_WORKING_WINDOW_BYTES).ok()
    } else {
        None
    };

    let mmio_bus = KernelMmioBus {
        bar0_va: readback_bar0,
        bar1_va,
        bar1_window_bytes: BAR1_WORKING_WINDOW_BYTES,
    };
    let pci_info = PciDeviceInfo {
        vendor_id: NVIDIA_VENDOR_ID,
        device_id: GB202_DEVICE_ID,
        subsystem_vendor_id: subsys_vendor,
        subsystem_device_id: subsys_device,
        revision_id,
        bus,
        dev,
        func,
        bar0_phys: readback_bar0,
        bar1_phys,
        bar1_size_bytes: bar1_size,
        bar3_phys,
    };

    let mut limb = Gb202Limb::new(mmio_bus, pci_info);
    let id = match limb.probe() {
        Ok(id) => id,
        Err(e) => {
            serial_println!("{{\"event\":\"gb202_error\",\"reason\":\"{}\"}}", e.tag());
            return None;
        }
    };

    // Preserve exact Horizon 1 `gb202_bar0` event schema for backward compatibility.
    let nv_pmc_boot_0 = id.boot_id_0;
    let nv_pmc_boot_42 = id.boot_id_42;
    let arch = (nv_pmc_boot_42 >> 24) & 0x1F;
    let imp = (nv_pmc_boot_42 >> 20) & 0x0F;
    let chip_id = (nv_pmc_boot_42 >> 20) & 0x1FF;
    let major_rev = (nv_pmc_boot_42 >> 16) & 0x0F;
    let minor_rev = (nv_pmc_boot_42 >> 12) & 0x0F;

    serial_println!(
        "{{\"event\":\"gb202_bar0\",\"bdf\":\"{:02x}:{:02x}.{:x}\",\"bar0_phys\":\"0x{:x}\",\"nv_pmc_boot_0\":\"0x{:08x}\",\"nv_pmc_boot_42\":\"0x{:08x}\",\"chip_id\":\"0x{:x}\",\"arch\":\"0x{:x}\",\"impl\":\"0x{:x}\",\"major_rev\":\"0x{:x}\",\"minor_rev\":\"0x{:x}\"}}",
        bus,
        dev,
        func,
        readback_bar0,
        nv_pmc_boot_0,
        nv_pmc_boot_42,
        chip_id,
        arch,
        imp,
        major_rev,
        minor_rev
    );

    // Emit Blackwell GB202 Horizon 2 register snapshot via `ComputeLimb`.
    let (local_mem_raw, vram_bytes) = limb.read_local_memory_range();
    let health = limb.health_snapshot();
    let (bar1_probe_ok, bar1_probe_word) = match limb.bus.bar1_read64(0) {
        Some(w) => (true, w),
        None => (false, 0),
    };
    serial_println!(
        "{{\"event\":\"gb202_regs\",\"backend\":\"{}\",\"local_mem_range\":\"0x{:08x}\",\"vram_bytes\":{},\"bar1_mapped\":{},\"bar1_probe_word\":\"0x{:016x}\",\"fsp_boot_scratch\":\"0x{:08x}\",\"fsp_boot_complete\":{},\"wpr2_lo\":\"0x{:x}\",\"wpr2_hi\":\"0x{:x}\",\"wpr2_up\":{},\"gsp_hwcfg2\":\"0x{:08x}\",\"gsp_mailbox0\":\"0x{:08x}\",\"gsp_mailbox1\":\"0x{:08x}\",\"gsp_riscv_cpuctl\":\"0x{:08x}\",\"gsp_riscv_active\":{},\"sec2_hwcfg2\":\"0x{:08x}\",\"sec2_riscv_cpuctl\":\"0x{:08x}\",\"fmc_scratch_err\":\"0x{:08x}\"}}",
        limb.backend_kind(),
        local_mem_raw,
        vram_bytes,
        bar1_probe_ok,
        bar1_probe_word,
        health.fsp_boot_scratch,
        health.fsp_boot_complete,
        health.wpr2_lo_bytes,
        health.wpr2_hi_bytes,
        health.wpr2_up,
        health.gsp_hwcfg2,
        health.gsp_mailbox0,
        health.gsp_mailbox1,
        health.gsp_riscv_cpuctl,
        health.gsp_riscv_active,
        health.sec2_hwcfg2,
        health.sec2_riscv_cpuctl,
        health.fmc_scratch_err
    );

    // If QEMU supplied a `-initrd` firmware bundle, execute the pinned 595.99.02 GSP cold boot!
    if let Some((initrd_paddr, initrd_size)) = initrd {
        serial_println!(
            "{{\"event\":\"fw_bundle\",\"paddr\":\"0x{:x}\",\"size\":{}}}",
            initrd_paddr,
            initrd_size
        );
        let initrd_slice =
            unsafe { core::slice::from_raw_parts(initrd_paddr as *const u8, initrd_size as usize) };
        match FwBundleView::parse(initrd_paddr, initrd_slice) {
            Ok(bundle) => {
                // Choose a 4 MiB DMA arena in identity-mapped RAM that cannot overlap kernel (< 2 MiB)
                // or initrd `[initrd_paddr, initrd_paddr + initrd_size)`.
                let arena_phys = pick_dma_arena_phys(initrd_paddr, initrd_size);
                let mut arena = unsafe {
                    DmaArena::new(arena_phys as *mut u8, arena_phys, DMA_ARENA_CAPACITY)
                };
                let report = limb.cold_boot_gsp(&bundle, &mut arena);
                emit_gsp_boot_json(&report, arena_phys);
                let init_done = matches!(
                    report.last_stage,
                    LimbBootStage::GspInitDone | LimbBootStage::StaticInfoReceived
                );
                if init_done {
                    let (sb, sc, sd) = run_stage_b_c_d(&mut limb, &bundle, &mut arena);
                    emit_stage_b_json(&sb);
                    if bundle.has_stage_c_kernels() {
                        emit_stage_c_json(&sc);
                    }
                    if bundle.has_qwen4_cubin() {
                        emit_stage_d_json(&sd);
                    }
                }
                return Some(Gb202ProbeResult {
                    nv_pmc_boot_42,
                    gsp_stage: Some(report.last_stage),
                    gsp_init_done: init_done,
                });
            }
            Err(reason) => {
                serial_println!(
                    "{{\"event\":\"gb202_gsp_boot\",\"last_stage\":\"bar_mapped\",\"error\":\"bundle:{}\"}}",
                    reason
                );
            }
        }
    }

    Some(Gb202ProbeResult {
        nv_pmc_boot_42,
        gsp_stage: None,
        gsp_init_done: false,
    })
}

fn pick_dma_arena_phys(initrd_paddr: u64, initrd_size: u64) -> u64 {
    const DEFAULT_ARENA: u64 = 0x0100_0000; // 16 MiB
    let initrd_end = initrd_paddr.saturating_add(initrd_size);
    let default_end = DEFAULT_ARENA + DMA_ARENA_CAPACITY as u64;
    if default_end <= initrd_paddr || DEFAULT_ARENA >= initrd_end {
        DEFAULT_ARENA
    } else {
        // Place right after initrd, aligned to 2 MiB.
        (initrd_end + 0x1F_FFFF) & !0x1F_FFFF
    }
}

fn emit_gsp_boot_json(r: &GspBootReport, arena_phys: u64) {
    let err_tag = r.error.map(|e| e.tag()).unwrap_or("none");
    let fsp_err = r.fsp_response.map(|f| f.error_code).unwrap_or(0xFFFF_FFFF);
    let fsp_bytes = r.fsp_response.map(|f| f.bytes_read).unwrap_or(0);
    let fsp_task = r.fsp_response.map(|f| f.task_id).unwrap_or(0);
    let fsp_cmd = r.fsp_response.map(|f| f.command_nvdm_type).unwrap_or(0);

    let (gpu_name, static_fb, bar1_pde, non_wpr_off, frts_off) = match &r.static_info {
        Some(s) => (
            s.name_str(),
            s.fb_length,
            s.bar1_pde_base,
            s.non_wpr_heap_offset,
            s.frts_offset,
        ),
        None => ("", 0, 0, 0, 0),
    };

    serial_println!(
        "{{\"event\":\"gb202_gsp_boot\",\"last_stage\":\"{}\",\"error\":\"{}\",\"local_mem_range\":\"0x{:08x}\",\"vram_bytes\":{},\"pre_fsp_scratch\":\"0x{:08x}\",\"pre_wpr2_lo\":\"0x{:x}\",\"pre_wpr2_hi\":\"0x{:x}\",\"dma_arena_phys\":\"0x{:x}\",\"dma_arena_bytes\":{},\"fsp_resp_bytes\":{},\"fsp_task_id\":\"0x{:x}\",\"fsp_cmd_type\":\"0x{:x}\",\"fsp_resp_err\":\"0x{:x}\",\"cot_send_us\":{},\"target_mask_release_us\":{},\"lockdown_release_us\":{},\"gsp_init_done_us\":{},\"total_boot_us\":{},\"init_done_rpc_result\":\"0x{:x}\",\"init_done_d3hot\":{},\"rx_events_count\":{},\"rx_events\":\"0x{:x},0x{:x},0x{:x},0x{:x},0x{:x},0x{:x},0x{:x},0x{:x}\",\"post_wpr2_lo\":\"0x{:x}\",\"post_wpr2_hi\":\"0x{:x}\",\"post_wpr2_up\":{},\"post_gsp_hwcfg2\":\"0x{:08x}\",\"post_gsp_mailbox0\":\"0x{:08x}\",\"post_gsp_mailbox1\":\"0x{:08x}\",\"post_gsp_riscv_cpuctl\":\"0x{:08x}\",\"post_gsp_riscv_active\":{},\"post_fmc_scratch_err\":\"0x{:08x}\",\"diag_statq_msg_count\":{},\"diag_statq_write_ptr\":{},\"diag_statq_rx_read_ptr\":{},\"diag_log_init_put\":{},\"diag_log_rm_put\":{},\"diag_log_krnl_put\":{},\"diag_crashcat_q0\":\"0x{:016x}\",\"diag_pgsp_mb\":\"0x{:08x}/0x{:08x}/0x{:08x}/0x{:08x}\",\"static_gpu_name\":\"{}\",\"static_fb_length\":{},\"static_bar1_pde_base\":\"0x{:x}\",\"static_non_wpr_heap_off\":\"0x{:x}\",\"static_frts_off\":\"0x{:x}\"}}",
        r.last_stage.as_str(),
        err_tag,
        r.local_mem_range_raw,
        r.vram_bytes,
        r.pre_boot_health.fsp_boot_scratch,
        r.pre_boot_health.wpr2_lo_bytes,
        r.pre_boot_health.wpr2_hi_bytes,
        arena_phys,
        r.dma_arena_bytes_used,
        fsp_bytes,
        fsp_task,
        fsp_cmd,
        fsp_err,
        r.cot_send_us,
        r.target_mask_release_us,
        r.lockdown_release_us,
        r.gsp_init_done_us,
        r.total_boot_us,
        r.init_done_rpc_result,
        r.init_done_d3hot,
        r.rx_events_count,
        r.rx_events_log[0],
        r.rx_events_log[1],
        r.rx_events_log[2],
        r.rx_events_log[3],
        r.rx_events_log[4],
        r.rx_events_log[5],
        r.rx_events_log[6],
        r.rx_events_log[7],
        r.post_boot_health.wpr2_lo_bytes,
        r.post_boot_health.wpr2_hi_bytes,
        r.post_boot_health.wpr2_up,
        r.post_boot_health.gsp_hwcfg2,
        r.post_boot_health.gsp_mailbox0,
        r.post_boot_health.gsp_mailbox1,
        r.post_boot_health.gsp_riscv_cpuctl,
        r.post_boot_health.gsp_riscv_active,
        r.post_boot_health.fmc_scratch_err,
        r.diag_statq_msg_count,
        r.diag_statq_write_ptr,
        r.diag_statq_rx_read_ptr,
        r.diag_log_init_put,
        r.diag_log_rm_put,
        r.diag_log_krnl_put,
        r.diag_crashcat_q0,
        r.diag_pgsp_mb0,
        r.diag_pgsp_mb1,
        r.diag_pgsp_mb2,
        r.diag_pgsp_mb3,
        gpu_name,
        static_fb,
        bar1_pde,
        non_wpr_off,
        frts_off
    );
}

fn emit_stage_b_json(r: &StageBReport) {
    let err_tag = r.error.map(|e| e.tag()).unwrap_or("none");
    let (err_code_a, err_code_b, err_stage) = match r.error {
        Some(LimbError::RmRpcTimeout { function }) => (function as u64, 0u64, ""),
        Some(LimbError::RmRpcFailed { function, status }) => (function as u64, status as u64, ""),
        Some(LimbError::RmAllocFailed { hclass, status }) => (hclass as u64, status as u64, ""),
        Some(LimbError::RmControlFailed { cmd, status }) => (cmd as u64, status as u64, ""),
        Some(LimbError::ChannelTimeout { stage, expected, observed }) => {
            (expected as u64, observed as u64, stage)
        }
        Some(LimbError::VerificationMismatch { stage, expected, observed }) => {
            (expected, observed, stage)
        }
        Some(LimbError::InsufficientDmaMemory { needed, available }) => {
            (needed as u64, available as u64, "dma_arena")
        }
        _ => (0, 0, ""),
    };

    let (fault_ok, fault_engine, fault_chid, fault_except, fault_addr, fault_type) =
        match r.fault_event {
            Some(ev) => (
                true,
                ev.engine_type,
                ev.chid,
                ev.except_type,
                ev.mmu_fault_addr,
                ev.mmu_fault_type,
            ),
            None => (false, 0, 0, 0, 0, 0),
        };

    serial_println!(
        "{{\"event\":\"gb202_stage_b\",\"all_passed\":{},\"last_stage\":\"{}\",\"error\":\"{}\",\"err_a\":\"0x{:x}\",\"err_b\":\"0x{:x}\",\"err_stage\":\"{}\",\"tsc_mhz\":{},\"ptimer_delta_ns\":{},\"mthdbuf_size\":{},\"vram_alloc_phys\":\"0x{:x}\",\"gmmu_root_phys\":\"0x{:x}\",\"gmmu_mapped_pages\":{},\"gmmu_table_pages\":{},\"ce_chid\":{},\"ce_doorbell_token\":\"0x{:x}\",\"dma_bytes\":{},\"dma_src_fnv1a64\":\"0x{:016x}\",\"dma_dst_fnv1a64\":\"0x{:016x}\",\"dma_bit_exact\":{},\"dma_h2d_us\":{},\"dma_d2h_us\":{},\"gr_chid\":{},\"gr_doorbell_token\":\"0x{:x}\",\"gr_promoted_buffers\":{},\"axpy_cpu_fnv1a64\":\"0x{:016x}\",\"axpy_gpu_fnv1a64\":\"0x{:016x}\",\"axpy_bit_exact\":{},\"axpy_us\":{},\"gemm_cpu_fnv1a64\":\"0x{:016x}\",\"gemm_gpu_fnv1a64\":\"0x{:016x}\",\"gemm_bit_exact\":{},\"gemm_us\":{},\"dispatch_samples\":{},\"dispatch_min_ns\":{},\"dispatch_median_ns\":{},\"dispatch_p95_ns\":{},\"dispatch_max_ns\":{},\"dispatch_total_gpu_us\":{},\"fault_target_va\":\"0x{:x}\",\"fault_captured\":{},\"fault_engine\":{},\"fault_chid\":{},\"fault_except_type\":{},\"fault_mmu_addr\":\"0x{:x}\",\"fault_mmu_type\":{},\"fault_xid_msg\":\"{}\",\"mmu_fault_queued_count\":{},\"recovery_us\":{},\"recovery_chid\":{},\"recovery_axpy_fnv1a64\":\"0x{:016x}\",\"recovery_bit_exact\":{},\"arena_bytes_used\":{},\"diag_last_async_fn\":\"0x{:x}\",\"diag_async_count\":{},\"diag_statq_wptr\":{},\"diag_statq_rptr\":{},\"diag_gsp_cpuctl\":\"0x{:08x}\",\"diag_gr_main_sz\":{},\"diag_gr_main_align\":{}}}",
        r.all_passed(),
        r.last_stage,
        err_tag,
        err_code_a,
        err_code_b,
        err_stage,
        r.tsc_mhz,
        r.ptimer_delta_ns,
        r.mthdbuf_size,
        r.vram_alloc_phys,
        r.gmmu_root_phys,
        r.gmmu_mapped_pages,
        r.gmmu_table_pages,
        r.ce_chid,
        r.ce_doorbell_token,
        r.dma_bytes,
        r.dma_src_fnv1a64,
        r.dma_dst_fnv1a64,
        r.dma_bit_exact,
        r.dma_h2d_us,
        r.dma_d2h_us,
        r.gr_chid,
        r.gr_doorbell_token,
        r.gr_promoted_buffers,
        r.axpy_cpu_fnv1a64,
        r.axpy_gpu_fnv1a64,
        r.axpy_bit_exact,
        r.axpy_us,
        r.gemm_cpu_fnv1a64,
        r.gemm_gpu_fnv1a64,
        r.gemm_bit_exact,
        r.gemm_us,
        r.dispatch_samples,
        r.dispatch_min_ns,
        r.dispatch_median_ns,
        r.dispatch_p95_ns,
        r.dispatch_max_ns,
        r.dispatch_total_gpu_us,
        r.fault_target_va,
        fault_ok,
        fault_engine,
        fault_chid,
        fault_except,
        fault_addr,
        fault_type,
        r.fault_xid_str(),
        r.mmu_fault_queued_count,
        r.recovery_us,
        r.recovery_chid,
        r.recovery_axpy_fnv1a64,
        r.recovery_bit_exact,
        r.arena_bytes_used,
        r.diag_last_async_fn,
        r.diag_async_count,
        r.diag_statq_wptr,
        r.diag_statq_rptr,
        r.diag_gsp_cpuctl,
        r.diag_gr_main_sz,
        r.diag_gr_main_align
    );
}

struct SciF64(f64);

impl core::fmt::Display for SciF64 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut v = self.0;
        if v == 0.0 || v.is_nan() || v.is_infinite() {
            return f.write_str("0.0");
        }
        if v < 0.0 {
            f.write_str("-")?;
            v = -v;
        }
        let mut exp: i32 = 0;
        while v >= 10.0 && exp < 308 {
            v *= 0.1;
            exp += 1;
        }
        while v < 1.0 && exp > -308 {
            v *= 10.0;
            exp -= 1;
        }
        let scaled = (v * 10_000.0 + 0.5) as u64;
        let whole = scaled / 10_000;
        let frac = scaled % 10_000;
        write!(f, "{}.{:04}e{}", whole, frac, exp)
    }
}

fn emit_stage_c_json(r: &StageCReport) {
    let err_tag = r.error.map(|e| e.tag()).unwrap_or("none");
    let (err_code_a, err_code_b, err_stage) = match r.error {
        Some(LimbError::RmRpcTimeout { function }) => (function as u64, 0u64, ""),
        Some(LimbError::RmRpcFailed { function, status }) => (function as u64, status as u64, ""),
        Some(LimbError::RmAllocFailed { hclass, status }) => (hclass as u64, status as u64, ""),
        Some(LimbError::RmControlFailed { cmd, status }) => (cmd as u64, status as u64, ""),
        Some(LimbError::ChannelTimeout { stage, expected, observed }) => {
            (expected as u64, observed as u64, stage)
        }
        Some(LimbError::VerificationMismatch { stage, expected, observed }) => {
            (expected, observed, stage)
        }
        Some(LimbError::InsufficientDmaMemory { needed, available }) => {
            (needed as u64, available as u64, "dma_arena")
        }
        _ => (0, 0, ""),
    };
    let eids = &r.router_expert_ids;
    let hs = &r.hybrid_state;
    serial_println!(
        "{{\"event\":\"gb202_stage_c\",\"all_passed\":{},\"last_stage\":\"{}\",\"error\":\"{}\",\"err_a\":\"0x{:x}\",\"err_b\":\"0x{:x}\",\"err_stage\":\"{}\",\"bulk_dma_bytes\":{},\"gmmu_2m_pages\":{},\"bulk_src_fnv1a64\":\"0x{:016x}\",\"bulk_dst_fnv1a64\":\"0x{:016x}\",\"bulk_bit_exact\":{},\"bulk_h2d_ns\":{},\"bulk_d2h_ns\":{},\"bulk_h2d_mb_s\":{},\"bulk_d2h_mb_s\":{},\"rmsnorm_rope_fnv1a64\":\"0x{:016x}\",\"rmsnorm_rope_max_abs_err\":{},\"rmsnorm_rope_rel_l2_err\":{},\"rmsnorm_rope_us\":{},\"bf16_mma_lora_fnv1a64\":\"0x{:016x}\",\"bf16_mma_lora_max_abs_err\":{},\"bf16_mma_lora_rel_l2_err\":{},\"bf16_mma_lora_us\":{},\"fp8_e4m3_fnv1a64\":\"0x{:016x}\",\"fp8_e4m3_max_abs_err\":{},\"fp8_e4m3_rel_l2_err\":{},\"fp8_e4m3_us\":{},\"q4_0_lora_fnv1a64\":\"0x{:016x}\",\"q4_0_lora_max_abs_err\":{},\"q4_0_lora_rel_l2_err\":{},\"q4_0_lora_us\":{},\"prefill_tokens\":{},\"decode_tokens\":{},\"hybrid_total_us\":{},\"final_hidden_fnv1a64\":\"0x{:016x}\",\"final_hidden_max_abs_err\":{},\"final_hidden_rel_l2_err\":{},\"ssm_state_fnv1a64\":\"0x{:016x}\",\"ssm_state_max_abs_err\":{},\"ssm_state_rel_l2_err\":{},\"kv_pages_fnv1a64\":\"0x{:016x}\",\"kv_page0_fnv1a64\":\"0x{:016x}\",\"kv_page1_fnv1a64\":\"0x{:016x}\",\"kv_pages_max_abs_err\":{},\"kv_pages_rel_l2_err\":{},\"router_exact_match\":{},\"router_expert_ids\":[[{},{},{},{}],[{},{},{},{}],[{},{},{},{}],[{},{},{},{}],[{},{},{},{}],[{},{},{},{}],[{},{},{},{}],[{},{},{},{}]],\"hybrid_state\":{{\"tokens_committed\":{},\"kv_page_table_va\":\"0x{:x}\",\"kv_num_pages\":{},\"kv_page0_vram_phys\":\"0x{:x}\",\"kv_page1_vram_phys\":\"0x{:x}\",\"ssm_vram_phys\":\"0x{:x}\",\"ssm_gpu_va\":\"0x{:x}\"}},\"arena_bytes_used\":{}}}",
        r.all_passed(),
        r.last_stage,
        err_tag,
        err_code_a,
        err_code_b,
        err_stage,
        r.bulk_dma_bytes,
        r.gmmu_2m_pages,
        r.bulk_src_fnv1a64,
        r.bulk_dst_fnv1a64,
        r.bulk_bit_exact,
        r.bulk_h2d_ns,
        r.bulk_d2h_ns,
        r.bulk_h2d_mb_s,
        r.bulk_d2h_mb_s,
        r.rmsnorm_rope.gpu_fnv1a64,
        SciF64(r.rmsnorm_rope.max_abs_err),
        SciF64(r.rmsnorm_rope.rel_l2_err),
        r.rmsnorm_rope.elapsed_us,
        r.bf16_mma_lora.gpu_fnv1a64,
        SciF64(r.bf16_mma_lora.max_abs_err),
        SciF64(r.bf16_mma_lora.rel_l2_err),
        r.bf16_mma_lora.elapsed_us,
        r.fp8_e4m3.gpu_fnv1a64,
        SciF64(r.fp8_e4m3.max_abs_err),
        SciF64(r.fp8_e4m3.rel_l2_err),
        r.fp8_e4m3.elapsed_us,
        r.q4_0_lora.gpu_fnv1a64,
        SciF64(r.q4_0_lora.max_abs_err),
        SciF64(r.q4_0_lora.rel_l2_err),
        r.q4_0_lora.elapsed_us,
        r.prefill_tokens,
        r.decode_tokens,
        r.hybrid_total_us,
        r.final_hidden_fnv1a64,
        SciF64(r.final_hidden_max_abs_err),
        SciF64(r.final_hidden_rel_l2_err),
        r.ssm_state_fnv1a64,
        SciF64(r.ssm_state_max_abs_err),
        SciF64(r.ssm_state_rel_l2_err),
        r.kv_pages_fnv1a64,
        r.kv_page0_fnv1a64,
        r.kv_page1_fnv1a64,
        SciF64(r.kv_pages_max_abs_err),
        SciF64(r.kv_pages_rel_l2_err),
        r.router_exact_match,
        eids[0][0], eids[0][1], eids[0][2], eids[0][3],
        eids[1][0], eids[1][1], eids[1][2], eids[1][3],
        eids[2][0], eids[2][1], eids[2][2], eids[2][3],
        eids[3][0], eids[3][1], eids[3][2], eids[3][3],
        eids[4][0], eids[4][1], eids[4][2], eids[4][3],
        eids[5][0], eids[5][1], eids[5][2], eids[5][3],
        eids[6][0], eids[6][1], eids[6][2], eids[6][3],
        eids[7][0], eids[7][1], eids[7][2], eids[7][3],
        hs.tokens_committed,
        hs.kv_pages.page_table_va,
        hs.kv_pages.num_pages,
        hs.kv_pages.pages[0].vram_phys,
        hs.kv_pages.pages[1].vram_phys,
        hs.ssm_state.vram_phys,
        hs.ssm_state.gpu_va,
        r.arena_bytes_used
    );
    if r.diag_rc_except != 0 {
        serial_println!(
            "{{\"event\":\"gb202_stage_c_diag\",\"rc_except\":{},\"rc_addr\":\"0x{:x}\"}}",
            r.diag_rc_except,
            r.diag_rc_addr
        );
    }
}

fn emit_stage_d_json(r: &StageDReport) {
    let err_tag = r.error.map(|e| e.tag()).unwrap_or("none");
    let (err_a, err_b, err_stage) = match r.error {
        Some(LimbError::InvalidFirmwareBundle(msg)) => (0u64, 0u64, msg),
        Some(LimbError::ChannelTimeout { stage, expected, observed }) => {
            (expected as u64, observed as u64, stage)
        }
        Some(LimbError::VerificationMismatch { stage, expected, observed }) => {
            (expected, observed, stage)
        }
        Some(LimbError::InsufficientDmaMemory { needed, available }) => {
            (needed as u64, available as u64, "dma_arena")
        }
        _ => (0, 0, ""),
    };
    serial_println!(
        "{{\"event\":\"gb202_stage_d_v31\",\"all_passed\":{},\"last_stage\":\"{}\",\"error\":\"{}\",\"err_a\":\"0x{:x}\",\"err_b\":\"0x{:x}\",\"err_stage\":\"{}\",\"cubin_bytes\":{},\"kernels_parsed\":{},\"rmsnorm_fnv1a64\":\"0x{:016x}\",\"rmsnorm_max_abs_err\":{},\"rmsnorm_rel_l2_err\":{},\"rmsnorm_gpu_ns\":{},\"rmsnorm_regs\":{},\"rmsnorm_bars\":{},\"rmsnorm_smem\":{},\"gemv_q4_k_fnv1a64\":\"0x{:016x}\",\"gemv_q4_k_max_abs_err\":{},\"gemv_q4_k_rel_l2_err\":{},\"gemv_q4_k_gpu_ns\":{},\"gemv_q4_k_regs\":{},\"gemv_q6_k_fnv1a64\":\"0x{:016x}\",\"gemv_q6_k_max_abs_err\":{},\"gemv_q6_k_rel_l2_err\":{},\"gemv_q6_k_gpu_ns\":{},\"gemv_q6_k_regs\":{},\"gemv_q8_0_fnv1a64\":\"0x{:016x}\",\"gemv_q8_0_max_abs_err\":{},\"gemv_q8_0_rel_l2_err\":{},\"gemv_q8_0_gpu_ns\":{},\"gemv_q8_0_regs\":{},\"swiglu_mul_fnv1a64\":\"0x{:016x}\",\"swiglu_mul_max_abs_err\":{},\"swiglu_mul_rel_l2_err\":{},\"swiglu_mul_gpu_ns\":{},\"swiglu_mul_regs\":{},\"gdn_step1_fnv1a64\":\"0x{:016x}\",\"gdn_step1_max_abs_err\":{},\"gdn_step1_rel_l2_err\":{},\"gdn_step1_gpu_ns\":{},\"gdn_step1_regs\":{},\"gdn_step1_bars\":{},\"gdn_step1_smem\":{},\"gdn_step2_fnv1a64\":\"0x{:016x}\",\"gdn_step2_max_abs_err\":{},\"gdn_step2_rel_l2_err\":{},\"gdn_step2_gpu_ns\":{},\"cow_ssm_bytes\":{},\"cow_fork_v2v_ns\":{},\"cow_rollback_v2v_ns\":{},\"cow_parent_fnv_before\":\"0x{:016x}\",\"cow_parent_fnv_after\":\"0x{:016x}\",\"cow_branch_fnv_after\":\"0x{:016x}\",\"cow_branch_fnv_restored\":\"0x{:016x}\",\"cow_parent_max_abs_err\":{},\"cow_rollback_max_abs_err\":{},\"cow_parent_bit_exact\":{},\"cow_branch_diverged\":{},\"cow_rollback_bit_exact\":{},\"total_us\":{},\"diag_rc_except\":{},\"diag_rc_addr\":\"0x{:x}\"}}",
        r.all_passed(),
        r.last_stage,
        err_tag,
        err_a,
        err_b,
        err_stage,
        r.cubin_bytes,
        r.kernels_parsed,
        r.rmsnorm.gpu_fnv1a64,
        SciF64(r.rmsnorm.max_abs_err),
        SciF64(r.rmsnorm.rel_l2_err),
        r.rmsnorm.gpu_ns,
        r.rmsnorm.reg_count,
        r.rmsnorm.barrier_count,
        r.rmsnorm.shared_mem_bytes,
        r.gemv_q4_k.gpu_fnv1a64,
        SciF64(r.gemv_q4_k.max_abs_err),
        SciF64(r.gemv_q4_k.rel_l2_err),
        r.gemv_q4_k.gpu_ns,
        r.gemv_q4_k.reg_count,
        r.gemv_q6_k.gpu_fnv1a64,
        SciF64(r.gemv_q6_k.max_abs_err),
        SciF64(r.gemv_q6_k.rel_l2_err),
        r.gemv_q6_k.gpu_ns,
        r.gemv_q6_k.reg_count,
        r.gemv_q8_0.gpu_fnv1a64,
        SciF64(r.gemv_q8_0.max_abs_err),
        SciF64(r.gemv_q8_0.rel_l2_err),
        r.gemv_q8_0.gpu_ns,
        r.gemv_q8_0.reg_count,
        r.swiglu_mul.gpu_fnv1a64,
        SciF64(r.swiglu_mul.max_abs_err),
        SciF64(r.swiglu_mul.rel_l2_err),
        r.swiglu_mul.gpu_ns,
        r.swiglu_mul.reg_count,
        r.gdn_step1.gpu_fnv1a64,
        SciF64(r.gdn_step1.max_abs_err),
        SciF64(r.gdn_step1.rel_l2_err),
        r.gdn_step1.gpu_ns,
        r.gdn_step1.reg_count,
        r.gdn_step1.barrier_count,
        r.gdn_step1.shared_mem_bytes,
        r.gdn_step2.gpu_fnv1a64,
        SciF64(r.gdn_step2.max_abs_err),
        SciF64(r.gdn_step2.rel_l2_err),
        r.gdn_step2.gpu_ns,
        r.cow_ssm_bytes,
        r.cow_fork_v2v_ns,
        r.cow_rollback_v2v_ns,
        r.cow_parent_fnv_before,
        r.cow_parent_fnv_after,
        r.cow_branch_fnv_after,
        r.cow_branch_fnv_restored,
        SciF64(r.cow_parent_max_abs_err),
        SciF64(r.cow_rollback_max_abs_err),
        r.cow_parent_bit_exact,
        r.cow_branch_diverged,
        r.cow_rollback_bit_exact,
        r.total_us,
        r.diag_rc_except,
        r.diag_rc_addr
    );
}
