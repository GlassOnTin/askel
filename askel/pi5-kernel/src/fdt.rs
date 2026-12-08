// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Minimal `#![no_std]` big-endian Flattened Device Tree (`.dtb`, magic `0xd00dfeed`) parser.
//! Discovers board `model`, root `compatible`, `/memory` RAM size, PCIe bridges, and optional
//! pre-allocated `simple-framebuffer` without hardcoded board-stepping assumptions.

use core::ptr;

const FDT_MAGIC: u32 = 0xd00d_feed;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;

#[derive(Clone, Copy)]
pub struct SimpleFbSpec {
    pub phys_base: u64,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
}

pub struct FdtSummary {
    pub valid: bool,
    pub total_size: u32,
    pub model_buf: [u8; 64],
    pub model_len: usize,
    pub is_bcm2712: bool,
    pub is_bcm2711: bool,
    pub is_kvm_guest: bool,
    pub ram_bytes: u64,
    pub pcie_controllers: u32,
    pub simple_fb: Option<SimpleFbSpec>,
}

impl FdtSummary {
    pub const fn empty() -> Self {
        Self {
            valid: false,
            total_size: 0,
            model_buf: [0u8; 64],
            model_len: 0,
            is_bcm2712: false,
            is_bcm2711: false,
            is_kvm_guest: false,
            ram_bytes: 0,
            pcie_controllers: 0,
            simple_fb: None,
        }
    }

    pub fn model_str(&self) -> &str {
        core::str::from_utf8(&self.model_buf[..self.model_len]).unwrap_or("unknown")
    }
}

#[inline]
fn read_be32(p: *const u8) -> u32 {
    let b0 = unsafe { ptr::read_volatile(p) } as u32;
    let b1 = unsafe { ptr::read_volatile(p.add(1)) } as u32;
    let b2 = unsafe { ptr::read_volatile(p.add(2)) } as u32;
    let b3 = unsafe { ptr::read_volatile(p.add(3)) } as u32;
    (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
}

#[inline]
fn read_be64(p: *const u8) -> u64 {
    ((read_be32(p) as u64) << 32) | (read_be32(unsafe { p.add(4) }) as u64)
}

fn cstr_bytes<'a>(base: *const u8, max_len: usize) -> &'a [u8] {
    let mut n = 0usize;
    while n < max_len {
        if unsafe { ptr::read_volatile(base.add(n)) } == 0 {
            break;
        }
        n += 1;
    }
    unsafe { core::slice::from_raw_parts(base, n) }
}

fn bytes_contains(hay: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || hay.len() < needle.len() {
        return false;
    }
    let mut i = 0usize;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            return true;
        }
        i += 1;
    }
    false
}

pub fn parse_fdt(dtb_paddr: u64) -> FdtSummary {
    let mut out = FdtSummary::empty();
    if dtb_paddr == 0 || (dtb_paddr & 0x3) != 0 || dtb_paddr >= 0x4_0000_0000 {
        return out;
    }
    let base = dtb_paddr as *const u8;
    if read_be32(base) != FDT_MAGIC {
        return out;
    }
    let total_size = read_be32(unsafe { base.add(4) });
    let off_struct = read_be32(unsafe { base.add(8) }) as usize;
    let off_strings = read_be32(unsafe { base.add(12) }) as usize;
    let size_strings = read_be32(unsafe { base.add(32) }) as usize;
    let size_struct = read_be32(unsafe { base.add(36) }) as usize;
    let ts = total_size as usize;
    if !(40..=2 * 1024 * 1024).contains(&ts)
        || off_struct >= ts
        || off_strings >= ts
        || off_struct.saturating_add(size_struct) > ts
    {
        return out;
    }

    out.valid = true;
    out.total_size = total_size;

    let mut depth = 0i32;
    let mut root_addr_cells = 2u32;
    let mut root_size_cells = 1u32;
    let mut in_memory = false;
    let mut in_fb = false;
    let mut fb_base = 0u64;
    let mut fb_w = 0u32;
    let mut fb_h = 0u32;
    let mut fb_stride = 0u32;

    let mut cur = off_struct;
    let end = off_struct + size_struct;
    while cur + 4 <= end {
        let tok = read_be32(unsafe { base.add(cur) });
        cur += 4;
        match tok {
            FDT_BEGIN_NODE => {
                let name = cstr_bytes(unsafe { base.add(cur) }, end - cur);
                cur = (cur + name.len() + 1 + 3) & !3;
                depth += 1;
                if depth == 2 {
                    in_memory = name == b"memory" || name.starts_with(b"memory@");
                    in_fb = name.starts_with(b"framebuffer");
                    if in_fb {
                        fb_base = 0;
                        fb_w = 0;
                        fb_h = 0;
                        fb_stride = 0;
                    }
                }
            }
            FDT_END_NODE => {
                if depth == 2 && in_fb && fb_base != 0 && fb_w != 0 && fb_h != 0 {
                    out.simple_fb = Some(SimpleFbSpec {
                        phys_base: fb_base,
                        width: fb_w,
                        height: fb_h,
                        stride_bytes: if fb_stride != 0 { fb_stride } else { fb_w * 4 },
                    });
                }
                if depth == 2 {
                    in_memory = false;
                    in_fb = false;
                }
                depth -= 1;
            }
            FDT_PROP => {
                if cur + 8 > end {
                    break;
                }
                let len = read_be32(unsafe { base.add(cur) }) as usize;
                let nameoff = read_be32(unsafe { base.add(cur + 4) }) as usize;
                cur += 8;
                if cur + len > end {
                    break;
                }
                let val_ptr = unsafe { base.add(cur) };
                let val = unsafe { core::slice::from_raw_parts(val_ptr, len) };
                cur = (cur + len + 3) & !3;

                if nameoff < size_strings {
                    let pname = cstr_bytes(
                        unsafe { base.add(off_strings + nameoff) },
                        size_strings - nameoff,
                    );
                    if depth == 1 {
                        if pname == b"#address-cells" && len == 4 {
                            root_addr_cells = read_be32(val_ptr);
                        } else if pname == b"#size-cells" && len == 4 {
                            root_size_cells = read_be32(val_ptr);
                        } else if pname == b"model" && len > 0 {
                            let clean = cstr_bytes(val_ptr, len).len().min(out.model_buf.len());
                            for i in 0..clean {
                                let b = val[i];
                                out.model_buf[i] = if b == b'"' || b < 0x20 { b' ' } else { b };
                            }
                            out.model_len = clean;
                        } else if pname == b"compatible" {
                            if bytes_contains(val, b"brcm,bcm2712") {
                                out.is_bcm2712 = true;
                            }
                            if bytes_contains(val, b"brcm,bcm2711") {
                                out.is_bcm2711 = true;
                            }
                            if bytes_contains(val, b"askel,pi5-kvm")
                                || bytes_contains(val, b"linux,dummy-virt")
                            {
                                out.is_kvm_guest = true;
                            }
                        }
                    } else if pname == b"compatible" {
                        if bytes_contains(val, b"brcm,bcm2712-pcie")
                            || bytes_contains(val, b"pci-host-ecam-generic")
                        {
                            out.pcie_controllers += 1;
                        }
                        if bytes_contains(val, b"simple-framebuffer") {
                            in_fb = true;
                        }
                    } else if depth == 2 && in_memory && pname == b"reg" {
                        let stride = ((root_addr_cells + root_size_cells) * 4) as usize;
                        if stride > 0 {
                            let mut off = 0usize;
                            while off + stride <= len {
                                let sz_ptr =
                                    unsafe { val_ptr.add(off + (root_addr_cells as usize) * 4) };
                                let sz = if root_size_cells == 2 {
                                    read_be64(sz_ptr)
                                } else {
                                    read_be32(sz_ptr) as u64
                                };
                                out.ram_bytes = out.ram_bytes.saturating_add(sz);
                                off += stride;
                            }
                        }
                    } else if in_fb {
                        if pname == b"reg" && len >= 8 {
                            fb_base = if root_addr_cells == 2 && len >= 12 {
                                read_be64(val_ptr)
                            } else {
                                read_be32(val_ptr) as u64
                            };
                        } else if pname == b"width" && len == 4 {
                            fb_w = read_be32(val_ptr);
                        } else if pname == b"height" && len == 4 {
                            fb_h = read_be32(val_ptr);
                        } else if pname == b"stride" && len == 4 {
                            fb_stride = read_be32(val_ptr);
                        }
                    }
                }
            }
            FDT_NOP => {}
            FDT_END => break,
            _ => break,
        }
    }
    out
}
