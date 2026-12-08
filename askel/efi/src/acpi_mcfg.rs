// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! `#![no_std]` ACPI `RSDP -> XSDT/RSDT -> MCFG` parser and multi-segment (`0..=255`) PCIe ECAM
//! scanner with 4 KiB PCIe Extended Config (`AER` + `Resizable BAR`) inspection and read-only
//! active display GPU isolation (`Gate B2.1`).

use core::fmt;
use core::ptr;

pub const NVIDIA_VENDOR_ID: u16 = 0x10DE;
pub const GB202_DEVICE_ID: u16 = 0x2B85;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PciBdf {
    pub seg: u16,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
}

impl PciBdf {
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        let (seg_s, rest) = match s.split_once(':') {
            Some((a, b)) if b.contains(':') => (a, b),
            _ => ("0000", s),
        };
        let (bus_s, df_s) = rest.split_once(':')?;
        let (dev_s, fn_s) = df_s.split_once('.')?;
        let seg = u16::from_str_radix(seg_s, 16).ok()?;
        let bus = u8::from_str_radix(bus_s, 16).ok()?;
        let dev = u8::from_str_radix(dev_s, 16).ok()?;
        let func = u8::from_str_radix(fn_s, 16).ok()?;
        if dev >= 32 || func >= 8 {
            return None;
        }
        Some(Self {
            seg,
            bus,
            dev,
            func,
        })
    }
}

impl fmt::Display for PciBdf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.seg, self.bus, self.dev, self.func
        )
    }
}

#[derive(Clone, Copy)]
pub struct McfgSegment {
    pub ecam_base: u64,
    pub segment: u16,
    pub start_bus: u8,
    pub end_bus: u8,
}

impl McfgSegment {
    #[inline]
    pub fn ecam_span_bytes(&self) -> u64 {
        ((self.end_bus as u64) + 1) << 20
    }

    #[inline]
    pub fn cfg_addr(&self, bus: u8, dev: u8, func: u8, offset: u16) -> u64 {
        // Per PCI Firmware Spec 3.2 Sec 4.1.2: ecam_base corresponds to bus 0 of the segment.
        self.ecam_base
            + ((bus as u64) << 20)
            + ((dev as u64) << 15)
            + ((func as u64) << 12)
            + ((offset as u64) & 0xFFC)
    }

    #[inline]
    pub fn read32(&self, bus: u8, dev: u8, func: u8, offset: u16) -> u32 {
        let addr = self.cfg_addr(bus, dev, func, offset);
        unsafe { ptr::read_volatile(addr as *const u32) }
    }

    #[inline]
    pub fn write32(&self, bus: u8, dev: u8, func: u8, offset: u16, val: u32) {
        let addr = self.cfg_addr(bus, dev, func, offset);
        unsafe { ptr::write_volatile(addr as *mut u32, val) }
    }
}

#[derive(Clone, Copy)]
pub struct AerSnapshot {
    pub uncorr_status: u32,
    pub corr_status: u32,
}

#[derive(Clone, Copy)]
pub struct DiscoveredPciDevice {
    pub bdf: PciBdf,
    pub seg_idx: usize,
    pub vendor_id: u16,
    pub device_id: u16,
    pub subsys_vendor: u16,
    pub subsys_device: u16,
    pub revision_id: u8,
    pub bar0_readonly: u64,
    pub rebar_bar1_bytes: u64,
    pub aer: Option<AerSnapshot>,
    pub protected_display: bool,
}

pub struct McfgScanReport {
    pub segments: [McfgSegment; 4],
    pub segment_count: usize,
    pub total_functions: usize,
    pub display_devices: [Option<DiscoveredPciDevice>; 4],
    pub display_count: usize,
    pub gb202_devices: [Option<DiscoveredPciDevice>; 8],
    pub gb202_count: usize,
    pub target_gb202: Option<DiscoveredPciDevice>,
}

/// Parse ACPI `RSDP -> XSDT (or RSDT) -> MCFG` into up to 4 PCIe ECAM segment descriptors.
pub fn parse_mcfg_segments(rsdp_phys: u64, out: &mut [McfgSegment; 4]) -> usize {
    if rsdp_phys == 0 {
        return 0;
    }
    let sig = unsafe { core::slice::from_raw_parts(rsdp_phys as *const u8, 8) };
    if sig != b"RSD PTR " {
        return 0;
    }
    let rev = unsafe { *((rsdp_phys + 15) as *const u8) };
    let rsdt_phys = unsafe { ptr::read_unaligned((rsdp_phys + 16) as *const u32) } as u64;
    let xsdt_phys = if rev >= 2 {
        unsafe { ptr::read_unaligned((rsdp_phys + 24) as *const u64) }
    } else {
        0
    };

    let mcfg_phys = if xsdt_phys != 0 {
        find_sdt_table(xsdt_phys, true, *b"MCFG").or_else(|| {
            if rsdt_phys != 0 {
                find_sdt_table(rsdt_phys, false, *b"MCFG")
            } else {
                None
            }
        })
    } else if rsdt_phys != 0 {
        find_sdt_table(rsdt_phys, false, *b"MCFG")
    } else {
        None
    };

    let Some(mcfg) = mcfg_phys else {
        return 0;
    };
    let total_len = unsafe { ptr::read_unaligned((mcfg + 4) as *const u32) } as usize;
    if total_len < 44 + 16 || total_len > 4096 {
        return 0;
    }
    let mut off = 44usize;
    let mut n = 0usize;
    while off + 16 <= total_len && n < out.len() {
        let base = unsafe { ptr::read_unaligned((mcfg + off as u64) as *const u64) };
        let seg = unsafe { ptr::read_unaligned((mcfg + off as u64 + 8) as *const u16) };
        let sbus = unsafe { *((mcfg + off as u64 + 10) as *const u8) };
        let ebus = unsafe { *((mcfg + off as u64 + 11) as *const u8) };
        if base != 0 && sbus <= ebus {
            out[n] = McfgSegment {
                ecam_base: base,
                segment: seg,
                start_bus: sbus,
                end_bus: ebus,
            };
            n += 1;
        }
        off += 16;
    }
    n
}

fn find_sdt_table(sdt_phys: u64, is_64bit: bool, target_sig: [u8; 4]) -> Option<u64> {
    let hdr_sig = unsafe { core::slice::from_raw_parts(sdt_phys as *const u8, 4) };
    if is_64bit && hdr_sig != b"XSDT" {
        return None;
    }
    if !is_64bit && hdr_sig != b"RSDT" {
        return None;
    }
    let len = unsafe { ptr::read_unaligned((sdt_phys + 4) as *const u32) } as usize;
    if len < 36 || len > 16384 {
        return None;
    }
    let step = if is_64bit { 8usize } else { 4usize };
    let mut off = 36usize;
    while off + step <= len {
        let entry_phys = if is_64bit {
            unsafe { ptr::read_unaligned((sdt_phys + off as u64) as *const u64) }
        } else {
            unsafe { ptr::read_unaligned((sdt_phys + off as u64) as *const u32) as u64 }
        };
        if entry_phys != 0 {
            let esig = unsafe { core::slice::from_raw_parts(entry_phys as *const u8, 4) };
            if esig == target_sig {
                return Some(entry_phys);
            }
        }
        off += step;
    }
    None
}

/// Read a memory BAR base address without issuing any PCI config writes.
fn read_bar_base_readonly(seg: &McfgSegment, bus: u8, dev: u8, func: u8, off: u16) -> (u64, bool) {
    let lo = seg.read32(bus, dev, func, off);
    if (lo & 1) != 0 {
        // I/O port BAR
        return (0, false);
    }
    let is_64 = ((lo >> 1) & 0x3) == 0x2;
    let addr = if is_64 {
        let hi = seg.read32(bus, dev, func, off + 4);
        ((hi as u64) << 32) | ((lo & !0xFu32) as u64)
    } else {
        (lo & !0xFu32) as u64
    };
    (addr, is_64)
}

/// Walk PCIe Extended Capabilities (`0x100..0xFFF`) read-only to capture AER (`0x0001`)
/// and active Resizable BAR (`0x0015`) aperture size for `BAR1`.
pub fn read_pcie_ext_caps(
    seg: &McfgSegment,
    bus: u8,
    dev: u8,
    func: u8,
) -> (Option<AerSnapshot>, u64) {
    let mut aer: Option<AerSnapshot> = None;
    let mut rebar_bar1_bytes = 0u64;
    let mut pos = 0x100u16;
    let mut hops = 0u8;
    while pos >= 0x100 && pos <= 0xFF0 && hops < 48 {
        let hdr = seg.read32(bus, dev, func, pos);
        if hdr == 0 || hdr == 0xFFFF_FFFF {
            break;
        }
        let cap_id = (hdr & 0xFFFF) as u16;
        let next = ((hdr >> 20) & 0xFFC) as u16;
        if cap_id == 0x0001 && pos + 0x14 <= 0xFFC {
            let uncorr = seg.read32(bus, dev, func, pos + 0x04);
            let corr = seg.read32(bus, dev, func, pos + 0x10);
            aer = Some(AerSnapshot {
                uncorr_status: uncorr,
                corr_status: corr,
            });
        } else if cap_id == 0x0015 && pos + 0x0C <= 0xFFC {
            // PCIe Resizable BAR capability: up to 6 entries of (cap_reg, ctrl_reg) starting at +4.
            let first_ctrl = seg.read32(bus, dev, func, pos + 0x08);
            let num_bars = (((first_ctrl >> 5) & 0x7) as u16).clamp(1, 6);
            for idx in 0..num_bars {
                let off = pos + 0x08 + idx * 8;
                if off > 0xFFC {
                    break;
                }
                let ctrl = seg.read32(bus, dev, func, off);
                let bar_index = ctrl & 0x7;
                let size_shift = (ctrl >> 8) & 0x3F; // size = 1 MiB << size_shift
                if bar_index == 1 && size_shift < 44 {
                    rebar_bar1_bytes = 1u64 << (20 + size_shift);
                }
            }
        }
        if next == 0 || next == pos {
            break;
        }
        pos = next;
        hops += 1;
    }
    (aer, rebar_bar1_bytes)
}

/// Read-only multi-segment ECAM walk (`0..=255`). Never writes PCI config space, ensuring the
/// active UEFI `GOP` display GPU (`gop_fb_base` or `protect_bdf`) is never blanked or disturbed.
pub fn scan_pcie_ecam(
    rsdp_phys: u64,
    gop_fb_base: u64,
    protect_bdf: Option<PciBdf>,
    target_bdf: Option<PciBdf>,
) -> McfgScanReport {
    let mut segments = [McfgSegment {
        ecam_base: 0,
        segment: 0,
        start_bus: 0,
        end_bus: 0,
    }; 4];
    let segment_count = parse_mcfg_segments(rsdp_phys, &mut segments);

    let mut report = McfgScanReport {
        segments,
        segment_count,
        total_functions: 0,
        display_devices: [None; 4],
        display_count: 0,
        gb202_devices: [None; 8],
        gb202_count: 0,
        target_gb202: None,
    };

    for s_idx in 0..segment_count {
        let seg = segments[s_idx];
        for bus in seg.start_bus..=seg.end_bus {
            for dev in 0u8..32u8 {
                for func in 0u8..8u8 {
                    let id = seg.read32(bus, dev, func, 0x00);
                    let vendor = (id & 0xFFFF) as u16;
                    if vendor == 0xFFFF || vendor == 0x0000 {
                        if func == 0 {
                            break;
                        }
                        continue;
                    }
                    report.total_functions += 1;
                    let device = ((id >> 16) & 0xFFFF) as u16;
                    let class_reg = seg.read32(bus, dev, func, 0x08);
                    let revision_id = (class_reg & 0xFF) as u8;
                    let class_code = class_reg >> 8;
                    let base_class = (class_code >> 16) & 0xFF;

                    if base_class == 0x03
                        || (vendor == NVIDIA_VENDOR_ID && device == GB202_DEVICE_ID)
                    {
                        let sub = seg.read32(bus, dev, func, 0x2C);
                        let subsys_vendor = (sub & 0xFFFF) as u16;
                        let subsys_device = ((sub >> 16) & 0xFFFF) as u16;

                        // Read all memory BAR bases read-only so we can match GOP.FrameBufferBase.
                        let mut bar_bases = [0u64; 6];
                        let mut b_idx = 0usize;
                        while b_idx < 6 {
                            let (addr, is_64) = read_bar_base_readonly(
                                &seg,
                                bus,
                                dev,
                                func,
                                0x10 + (b_idx as u16) * 4,
                            );
                            bar_bases[b_idx] = addr;
                            b_idx += if is_64 { 2 } else { 1 };
                        }

                        let bdf = PciBdf {
                            seg: seg.segment,
                            bus,
                            dev,
                            func,
                        };
                        let (aer, rebar_bar1_bytes) = read_pcie_ext_caps(&seg, bus, dev, func);

                        let mut owns_gop = false;
                        if gop_fb_base != 0 && base_class == 0x03 {
                            for &bb in &bar_bases {
                                if bb != 0
                                    && bb <= gop_fb_base
                                    && (gop_fb_base - bb) < (256 * 1024 * 1024)
                                {
                                    owns_gop = true;
                                    break;
                                }
                            }
                        }
                        let protected_display = owns_gop || (Some(bdf) == protect_bdf);

                        let info = DiscoveredPciDevice {
                            bdf,
                            seg_idx: s_idx,
                            vendor_id: vendor,
                            device_id: device,
                            subsys_vendor,
                            subsys_device,
                            revision_id,
                            bar0_readonly: bar_bases[0],
                            rebar_bar1_bytes,
                            aer,
                            protected_display,
                        };

                        if base_class == 0x03 && report.display_count < report.display_devices.len()
                        {
                            report.display_devices[report.display_count] = Some(info);
                            report.display_count += 1;
                        }
                        if vendor == NVIDIA_VENDOR_ID && device == GB202_DEVICE_ID {
                            if report.gb202_count < report.gb202_devices.len() {
                                report.gb202_devices[report.gb202_count] = Some(info);
                                report.gb202_count += 1;
                            }
                            if !protected_display {
                                let matches_target = match target_bdf {
                                    Some(tb) => bdf == tb,
                                    None => report.target_gb202.is_none(),
                                };
                                if matches_target {
                                    report.target_gb202 = Some(info);
                                }
                            }
                        }
                    }

                    if func == 0 {
                        let hdr = (seg.read32(bus, dev, 0, 0x0C) >> 16) & 0xFF;
                        if (hdr & 0x80) == 0 {
                            break;
                        }
                    }
                }
            }
        }
    }

    report
}
