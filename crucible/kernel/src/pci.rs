use core::ptr;

use crate::boot::map_mmio_2m;
use crate::serial::{inl, outl};
use crate::serial_println;

const PCI_CONFIG_ADDRESS: u16 = 0xCF8;
const PCI_CONFIG_DATA: u16 = 0xCFC;

const NVIDIA_VENDOR_ID: u16 = 0x10DE;
const GB202_DEVICE_ID: u16 = 0x2B85;

// Clean 64 MiB-aligned guest physical MMIO base inside Q35's 32-bit PCI hole
// (above 256 MiB guest RAM and well below 0xE000_0000 MMCONFIG / 0xDEAD_0000 guard page).
const DEFAULT_BAR0_GUEST_PHYS: u32 = 0xC000_0000;

const NV_PMC_BOOT_0_OFFSET: u64 = 0x0000_0000;
const NV_PMC_BOOT_42_OFFSET: u64 = 0x0000_0A00;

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

#[derive(Debug, Clone, Copy)]
pub struct Gb202ProbeResult {
    pub nv_pmc_boot_42: u32,
}

/// Enumerate PCI buses 0..=4 via legacy config space (`0xCF8`/`0xCFC`).
/// If an NVIDIA `10de:2b85` (`GB202`) is present, ensure its `BAR0` is assigned and enabled,
/// map `BAR0` as uncacheable MMIO in our `x86_64` page tables, and read `NV_PMC_BOOT_0` + `NV_PMC_BOOT_42`.
pub fn scan_and_probe_gb202() -> Option<Gb202ProbeResult> {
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
                let class_code = class_reg >> 8;

                if vendor == NVIDIA_VENDOR_ID && device == GB202_DEVICE_ID {
                    let probe = probe_gb202_bar0(bus, dev, func, class_code);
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

fn probe_gb202_bar0(bus: u8, dev: u8, func: u8, class_code: u32) -> Option<Gb202ProbeResult> {
    let cmd_status = pci_read32(bus, dev, func, 0x04);
    let orig_cmd = (cmd_status & 0xFFFF) as u16;
    let orig_bar0 = pci_read32(bus, dev, func, 0x10);
    let orig_addr = orig_bar0 & !0xFu32;

    // Disable memory & IO decode while sizing BAR0
    pci_write32(bus, dev, func, 0x04, (orig_cmd & !0x0003) as u32);
    pci_write32(bus, dev, func, 0x10, 0xFFFF_FFFF);
    let mask = pci_read32(bus, dev, func, 0x10) & !0xFu32;
    let bar0_size = if mask == 0 {
        0u64
    } else {
        ((!mask).wrapping_add(1)) as u64
    };

    let assigned_by = if orig_addr != 0 {
        pci_write32(bus, dev, func, 0x10, orig_bar0);
        "firmware"
    } else {
        pci_write32(bus, dev, func, 0x10, DEFAULT_BAR0_GUEST_PHYS);
        "kernel"
    };

    // Enable Memory Space (bit 1) + Bus Master (bit 2)
    let new_cmd = (orig_cmd | 0x0006) as u32;
    pci_write32(bus, dev, func, 0x04, new_cmd);
    let readback_bar0 = (pci_read32(bus, dev, func, 0x10) & !0xFu32) as u64;

    serial_println!(
        "{{\"event\":\"pci_device\",\"bdf\":\"{:02x}:{:02x}.{:x}\",\"vendor\":\"0x10de\",\"device\":\"0x2b85\",\"class\":\"0x{:06x}\",\"bar0_phys\":\"0x{:x}\",\"bar0_size\":\"0x{:x}\",\"bar0_assigned_by\":\"{}\"}}",
        bus,
        dev,
        func,
        class_code,
        readback_bar0,
        bar0_size,
        assigned_by
    );

    if readback_bar0 == 0 || bar0_size == 0 {
        serial_println!(
            "{{\"event\":\"gb202_error\",\"reason\":\"invalid BAR0 after assignment\"}}"
        );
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

    let nv_pmc_boot_0 =
        unsafe { ptr::read_volatile((readback_bar0 + NV_PMC_BOOT_0_OFFSET) as *const u32) };
    let nv_pmc_boot_42 =
        unsafe { ptr::read_volatile((readback_bar0 + NV_PMC_BOOT_42_OFFSET) as *const u32) };

    // NVIDIA NV_PMC_BOOT_42 layout (open-gpu-kernel-modules dev_pmc.h):
    //   [28:24] ARCHITECTURE (0x1b = Blackwell GB20x)
    //   [23:20] IMPLEMENTATION (0x2 = GB202)
    //   [19:16] MAJOR_REVISION (0xa = A)
    //   [15:12] MINOR_REVISION (0x1 = 1)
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

    Some(Gb202ProbeResult { nv_pmc_boot_42 })
}
