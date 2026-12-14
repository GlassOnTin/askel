// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! `\EFI\askel\boot.cfg` parser and post-`ExitBootServices()` Blackwell `GB202` (`10de:2b85`)
//! `MCFG` ECAM + `FSP -> GSP-RM 595.99.02` + `V6`/`V7`/`V31` (`QMDV05_00` + `0xCAB5` CoW) runner.

use core::ptr;

use askel_gb202::bundle::FwBundleView;
use askel_gb202::gb202::{DmaArena, Gb202Limb, PciDeviceInfo};
use askel_gb202::limb::{ComputeLimb, LimbBootStage, MmioBus};
use askel_gb202::stage_b::run_stage_b_c_d;

use crate::acpi_mcfg::{read_pcie_ext_caps, DiscoveredPciDevice, McfgSegment, PciBdf};
use crate::serial::rdtsc;
use crate::serial_println;
use crate::uefi::{EFI_RESET_COLD, EFI_RESET_SHUTDOWN, EFI_RESET_WARM};

pub const BAR1_WORKING_WINDOW_BYTES: u64 = 32 * 1024 * 1024;
pub const DMA_ARENA_CAPACITY_BYTES: usize = 64 * 1024 * 1024;

/// V70 fault-injection mode for the bounded-reset gate (`fault=` key in
/// `boot.cfg`). Production configs carry no `fault` key, so `None`
/// keeps normal boots bit-identical.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FaultMode {
    None,
    Panic,
    Trap,
}

#[derive(Clone, Copy)]
pub struct BootConfig {
    pub target_bdf: Option<PciBdf>,
    pub protect_bdf: Option<PciBdf>,
    pub reset_type: u32,
    pub require_gpu: bool,
    pub require_v31: bool,
    pub fault: FaultMode,
}

impl BootConfig {
    pub const fn default_safe() -> Self {
        Self {
            target_bdf: None,
            protect_bdf: None,
            reset_type: EFI_RESET_SHUTDOWN,
            require_gpu: false,
            require_v31: false,
            fault: FaultMode::None,
        }
    }

    pub fn parse_bytes(bytes: &[u8]) -> Self {
        let mut cfg = Self::default_safe();
        let Ok(txt) = core::str::from_utf8(bytes) else {
            return cfg;
        };
        for raw_line in txt.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            match key {
                "target_bdf" => cfg.target_bdf = PciBdf::parse(val),
                "protect_bdf" => cfg.protect_bdf = PciBdf::parse(val),
                "reset_mode" => {
                    cfg.reset_type = match val {
                        "cold" => EFI_RESET_COLD,
                        "warm" => EFI_RESET_WARM,
                        _ => EFI_RESET_SHUTDOWN,
                    };
                }
                "require_gpu" => cfg.require_gpu = matches!(val, "1" | "true" | "yes"),
                "require_v31" => cfg.require_v31 = matches!(val, "1" | "true" | "yes"),
                "fault" => cfg.fault = match val {
                    "panic" => FaultMode::Panic,
                    "trap" => FaultMode::Trap,
                    _ => FaultMode::None,
                },
                _ => {}
            }
        }
        cfg
    }
}

pub struct EfiMmioBus {
    pub bar0_va: u64,
    pub bar1_va: Option<u64>,
    pub bar1_window_bytes: u64,
    pub tsc_per_us: u64,
}

impl MmioBus for EfiMmioBus {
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
        if offset
            .checked_add(8)
            .map(|e| e > self.bar1_window_bytes)
            .unwrap_or(true)
        {
            return false;
        }
        unsafe { ptr::write_volatile((base + offset) as *mut u64, val) };
        true
    }

    #[inline]
    fn now_us(&self) -> u64 {
        rdtsc() / self.tsc_per_us.max(100)
    }

    #[inline]
    fn rdtsc(&self) -> u64 {
        rdtsc()
    }
}

#[derive(Clone, Copy)]
pub struct SizedTargetBars {
    pub bar0_phys: u64,
    pub bar0_size: u64,
    pub bar1_phys: u64,
    pub bar1_size: u64,
    pub bar3_phys: u64,
    pub bar3_size: u64,
}

fn size_bar32_ecam(seg: &McfgSegment, bus: u8, dev: u8, func: u8, off: u16, fallback: u32) -> (u64, u64) {
    let orig = seg.read32(bus, dev, func, off);
    let orig_addr = orig & !0xFu32;
    seg.write32(bus, dev, func, off, 0xFFFF_FFFF);
    let mask = seg.read32(bus, dev, func, off) & !0xFu32;
    let size = if mask == 0 {
        0u64
    } else {
        ((!mask).wrapping_add(1)) as u64
    };
    if orig_addr != 0 {
        seg.write32(bus, dev, func, off, orig);
    } else if size != 0 {
        seg.write32(bus, dev, func, off, (fallback & !0xFu32) | (orig & 0xFu32));
    }
    let rb = (seg.read32(bus, dev, func, off) & !0xFu32) as u64;
    (rb, size)
}

fn size_bar64_ecam(seg: &McfgSegment, bus: u8, dev: u8, func: u8, off: u16, fallback: u64) -> (u64, u64) {
    let orig_lo = seg.read32(bus, dev, func, off);
    let orig_hi = seg.read32(bus, dev, func, off + 4);
    let is_64 = ((orig_lo >> 1) & 0x3) == 0x2;
    let orig_addr = if is_64 {
        ((orig_hi as u64) << 32) | ((orig_lo & !0xFu32) as u64)
    } else {
        (orig_lo & !0xFu32) as u64
    };
    seg.write32(bus, dev, func, off, 0xFFFF_FFFF);
    if is_64 {
        seg.write32(bus, dev, func, off + 4, 0xFFFF_FFFF);
    }
    let mask_lo = seg.read32(bus, dev, func, off) & !0xFu32;
    let mask_hi = if is_64 {
        seg.read32(bus, dev, func, off + 4)
    } else {
        0xFFFF_FFFF
    };
    let mask = ((mask_hi as u64) << 32) | (mask_lo as u64);
    let size = if mask == 0 {
        0u64
    } else {
        (!mask).wrapping_add(1)
    };
    if orig_addr != 0 {
        seg.write32(bus, dev, func, off, orig_lo);
        if is_64 {
            seg.write32(bus, dev, func, off + 4, orig_hi);
        }
    } else if size != 0 {
        let flags = orig_lo & 0xFu32;
        seg.write32(bus, dev, func, off, ((fallback as u32) & !0xFu32) | flags);
        if is_64 {
            seg.write32(bus, dev, func, off + 4, (fallback >> 32) as u32);
        }
    }
    let rb_lo = seg.read32(bus, dev, func, off);
    let rb_hi = if is_64 {
        seg.read32(bus, dev, func, off + 4)
    } else {
        0
    };
    (((rb_hi as u64) << 32) | ((rb_lo & !0xFu32) as u64), size)
}

/// Size and enable MSE+BME exclusively on the isolated, non-display target `GB202` via `MCFG` ECAM.
pub fn prepare_target_gb202_bars(seg: &McfgSegment, dev: &DiscoveredPciDevice) -> Option<SizedTargetBars> {
    if dev.protected_display {
        return None;
    }
    let (bus, d, f) = (dev.bdf.bus, dev.bdf.dev, dev.bdf.func);
    let cmd_status = seg.read32(bus, d, f, 0x04);
    let orig_cmd = (cmd_status & 0xFFFF) as u16;
    seg.write32(bus, d, f, 0x04, (orig_cmd & !0x0003) as u32);

    let (bar0_phys, bar0_size) = size_bar32_ecam(seg, bus, d, f, 0x10, 0xC000_0000);
    let (bar1_phys, bar1_size) = size_bar64_ecam(seg, bus, d, f, 0x14, 0x0000_0008_0000_0000);
    let (bar3_phys, bar3_size) = size_bar64_ecam(seg, bus, d, f, 0x1C, 0xC400_0000);

    seg.write32(bus, d, f, 0x04, (orig_cmd | 0x0006) as u32);
    if bar0_phys == 0 || bar0_size == 0 {
        return None;
    }
    Some(SizedTargetBars {
        bar0_phys,
        bar0_size,
        bar1_phys,
        bar1_size,
        bar3_phys,
        bar3_size,
    })
}

#[derive(Clone, Copy)]
pub struct Gb202EfiOutcome {
    pub attempted: bool,
    pub nv_pmc_boot_42: u32,
    pub vram_bytes: u64,
    pub gsp_init_done: bool,
    pub stage_b_passed: bool,
    pub stage_c_passed: bool,
    pub stage_d_v31_passed: bool,
    pub cow_fork_ns: u64,
    pub cow_rollback_ns: u64,
    pub aer_uncorr_delta: u32,
    pub aer_corr_delta: u32,
    pub status_tag: &'static str,
}

impl Gb202EfiOutcome {
    pub const fn skipped(tag: &'static str) -> Self {
        Self {
            attempted: false,
            nv_pmc_boot_42: 0,
            vram_bytes: 0,
            gsp_init_done: false,
            stage_b_passed: false,
            stage_c_passed: false,
            stage_d_v31_passed: false,
            cow_fork_ns: 0,
            cow_rollback_ns: 0,
            aer_uncorr_delta: 0,
            aer_corr_delta: 0,
            status_tag: tag,
        }
    }
}

pub fn run_gb202_on_efi(
    seg: &McfgSegment,
    dev: &DiscoveredPciDevice,
    bars: &SizedTargetBars,
    tsc_per_us: u64,
    fw_bundle: Option<(u64, usize)>,
    dma_arena_phys: Option<u64>,
) -> Gb202EfiOutcome {
    let pre_aer = dev.aer;
    let bus = EfiMmioBus {
        bar0_va: bars.bar0_phys,
        bar1_va: if bars.bar1_phys != 0 && bars.bar1_size != 0 {
            Some(bars.bar1_phys)
        } else {
            None
        },
        bar1_window_bytes: BAR1_WORKING_WINDOW_BYTES.min(bars.bar1_size),
        tsc_per_us,
    };
    let pci_info = PciDeviceInfo {
        vendor_id: dev.vendor_id,
        device_id: dev.device_id,
        subsystem_vendor_id: dev.subsys_vendor,
        subsystem_device_id: dev.subsys_device,
        revision_id: dev.revision_id,
        bus: dev.bdf.bus,
        dev: dev.bdf.dev,
        func: dev.bdf.func,
        bar0_phys: bars.bar0_phys,
        bar1_phys: bars.bar1_phys,
        bar1_size_bytes: bars.bar1_size,
        bar3_phys: bars.bar3_phys,
    };

    let mut limb = Gb202Limb::new(bus, pci_info);
    let id = match limb.probe() {
        Ok(id) => id,
        Err(e) => {
            serial_println!(
                "{{\"event\":\"gb202_efi_error\",\"bdf\":\"{}\",\"reason\":\"{}\"}}",
                dev.bdf,
                e.tag()
            );
            return Gb202EfiOutcome::skipped("probe_failed");
        }
    };
    let (_, vram_bytes) = limb.read_local_memory_range();

    let mut out = Gb202EfiOutcome {
        attempted: true,
        nv_pmc_boot_42: id.boot_id_42,
        vram_bytes,
        gsp_init_done: false,
        stage_b_passed: false,
        stage_c_passed: false,
        stage_d_v31_passed: false,
        cow_fork_ns: 0,
        cow_rollback_ns: 0,
        aer_uncorr_delta: 0,
        aer_corr_delta: 0,
        status_tag: "bar0_probed",
    };

    if let (Some((fw_phys, fw_len)), Some(arena_phys)) = (fw_bundle, dma_arena_phys) {
        let fw_slice = unsafe { core::slice::from_raw_parts(fw_phys as *const u8, fw_len) };
        match FwBundleView::parse(fw_phys, fw_slice) {
            Ok(bundle) => {
                let mut arena = unsafe {
                    DmaArena::new(arena_phys as *mut u8, arena_phys, DMA_ARENA_CAPACITY_BYTES)
                };
                let report = limb.cold_boot_gsp(&bundle, &mut arena);
                let init_done = matches!(
                    report.last_stage,
                    LimbBootStage::GspInitDone | LimbBootStage::StaticInfoReceived
                );
                out.gsp_init_done = init_done;
                out.status_tag = report.last_stage.as_str();
                if init_done {
                    let (sb, sc, sd) = run_stage_b_c_d(&mut limb, &bundle, &mut arena);
                    out.stage_b_passed = sb.all_passed();
                    out.stage_c_passed = !bundle.has_stage_c_kernels() || sc.all_passed();
                    out.stage_d_v31_passed = bundle.has_qwen4_cubin() && sd.all_passed();
                    out.cow_fork_ns = sd.cow_fork_v2v_ns;
                    out.cow_rollback_ns = sd.cow_rollback_v2v_ns;
                    out.status_tag = if out.stage_d_v31_passed {
                        "v31_all_passed"
                    } else if out.stage_b_passed {
                        "stage_b_passed"
                    } else {
                        "gsp_init_done"
                    };
                }
            }
            Err(_) => {
                out.status_tag = "synthetic_or_non_v4_bundle";
            }
        }
    }

    let (post_aer, _) = read_pcie_ext_caps(seg, dev.bdf.bus, dev.bdf.dev, dev.bdf.func);
    if let (Some(a0), Some(a1)) = (pre_aer, post_aer) {
        out.aer_uncorr_delta = a1.uncorr_status & !a0.uncorr_status;
        out.aer_corr_delta = a1.corr_status & !a0.corr_status;
    }
    out
}
