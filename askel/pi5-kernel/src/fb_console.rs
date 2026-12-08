// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Shared `#![no_std]` `8×16` linear framebuffer glyph console (`BGRX`/`RGBX` 32-bit pixels)
//! plus BCM2712 VideoCore Mailbox Property (`0x10_7C01_3880`, channel 8) HDMI allocation.
//! Designed to share the exact pixel/stride contract with `ASKEL.EFI` UEFI GOP.

use core::ptr;

use crate::fdt::SimpleFbSpec;

pub const BCM2711_MBOX_BASE: u64 = 0xFE00_B880;
pub const BCM2712_MBOX_BASE: u64 = 0x10_7C01_3880;
const MBOX_READ: u64 = 0x00;
const MBOX_STATUS: u64 = 0x18;
const MBOX_WRITE: u64 = 0x20;
const MBOX_FULL: u32 = 0x8000_0000;
const MBOX_EMPTY: u32 = 0x4000_0000;
const MBOX_CH_PROP: u32 = 8;

#[repr(C, align(16))]
struct MboxBuf([u32; 36]);

static mut MBOX_FB_REQ: MboxBuf = MboxBuf([0; 36]);

pub struct LinearFbConsole {
    pub base: u64,
    pub width: u32,
    pub height: u32,
    pub stride_pixels: u32,
    pub cursor_col: u32,
    pub cursor_row: u32,
    pub glyphs_drawn: u32,
}

impl LinearFbConsole {
    pub fn from_simple_fb(spec: SimpleFbSpec) -> Option<Self> {
        if spec.phys_base == 0 || spec.width < 64 || spec.height < 32 || spec.stride_bytes < spec.width * 4 {
            return None;
        }
        let mut c = Self {
            base: spec.phys_base,
            width: spec.width,
            height: spec.height,
            stride_pixels: spec.stride_bytes / 4,
            cursor_col: 1,
            cursor_row: 1,
            glyphs_drawn: 0,
        };
        c.clear(0x000D_1117);
        Some(c)
    }

    /// Request a `1280×720` 32-bit `BGRX` linear HDMI framebuffer from BCM2711 (Pi 4) or
    /// BCM2712 (Pi 5) VideoCore firmware (`mbox_base` = `0xFE00_B880` or `0x10_7C01_3880`).
    pub fn allocate_vc_hdmi(mbox_base: u64) -> Option<Self> {
        unsafe {
            let b = &mut (*ptr::addr_of_mut!(MBOX_FB_REQ)).0;
            *b = [0u32; 36];
            b[0] = 35 * 4;
            b[1] = 0; // Request
            b[2] = 0x0004_8003; // Set physical display W x H
            b[3] = 8;
            b[4] = 8;
            b[5] = 1280;
            b[6] = 720;
            b[7] = 0x0004_8004; // Set virtual buffer W x H
            b[8] = 8;
            b[9] = 8;
            b[10] = 1280;
            b[11] = 720;
            b[12] = 0x0004_8009; // Set virtual offset (0, 0)
            b[13] = 8;
            b[14] = 8;
            b[15] = 0;
            b[16] = 0;
            b[17] = 0x0004_8005; // Set depth = 32 bpp
            b[18] = 4;
            b[19] = 4;
            b[20] = 32;
            b[21] = 0x0004_8006; // Set pixel order = BGRX (0)
            b[22] = 4;
            b[23] = 4;
            b[24] = 0;
            b[25] = 0x0004_0001; // Allocate buffer (align 4096)
            b[26] = 8;
            b[27] = 4;
            b[28] = 4096;
            b[29] = 0;
            b[30] = 0x0004_0008; // Get pitch (bytes/line)
            b[31] = 4;
            b[32] = 0;
            b[33] = 0;
            b[34] = 0; // End tag

            let phys = ptr::addr_of!(MBOX_FB_REQ) as u64;
            if phys > 0xFFFF_FFF0 {
                return None;
            }
            let msg = ((phys as u32) & !0xFu32) | MBOX_CH_PROP;
            let status_reg = (mbox_base + MBOX_STATUS) as *const u32;
            let write_reg = (mbox_base + MBOX_WRITE) as *mut u32;
            let read_reg = (mbox_base + MBOX_READ) as *const u32;

            let mut ready = false;
            for _ in 0..65_536u32 {
                if (ptr::read_volatile(status_reg) & MBOX_FULL) == 0 {
                    ready = true;
                    break;
                }
            }
            if !ready {
                return None;
            }
            ptr::write_volatile(write_reg, msg);

            let mut ok_reply = false;
            for _ in 0..262_144u32 {
                if (ptr::read_volatile(status_reg) & MBOX_EMPTY) == 0 {
                    let r = ptr::read_volatile(read_reg);
                    if (r & 0xF) == MBOX_CH_PROP {
                        ok_reply = ptr::read_volatile(&b[1]) == 0x8000_0000;
                        break;
                    }
                }
            }
            if !ok_reply {
                return None;
            }
            let fb_bus_addr = ptr::read_volatile(&b[28]) & 0x3FFF_FFFF;
            let fb_size = ptr::read_volatile(&b[29]);
            let pitch = ptr::read_volatile(&b[33]);
            let w = ptr::read_volatile(&b[5]);
            let h = ptr::read_volatile(&b[6]);
            if fb_bus_addr == 0 || fb_size == 0 || pitch < w * 4 {
                return None;
            }
            Self::from_simple_fb(SimpleFbSpec {
                phys_base: fb_bus_addr as u64,
                width: w,
                height: h,
                stride_bytes: pitch,
            })
        }
    }

    pub fn clear(&mut self, color: u32) {
        let p = self.base as *mut u32;
        let max_rows = self.height.min(720);
        for y in 0..max_rows {
            let row_off = (y * self.stride_pixels) as usize;
            for x in 0..self.width {
                unsafe {
                    ptr::write_volatile(p.add(row_off + x as usize), color);
                }
            }
        }
    }

    pub fn write_line(&mut self, s: &str, fg: u32) {
        let max_cols = (self.width / 8).saturating_sub(2).max(1);
        let max_rows = (self.height / 18).saturating_sub(1).max(1);
        for b in s.bytes() {
            if b == b'\n' || self.cursor_col >= max_cols {
                self.cursor_col = 1;
                self.cursor_row = (self.cursor_row + 1).min(max_rows);
                if b == b'\n' {
                    continue;
                }
            }
            self.draw_glyph_8x16(self.cursor_col * 8, self.cursor_row * 18, b, fg);
            self.cursor_col += 1;
            self.glyphs_drawn += 1;
        }
        self.cursor_col = 1;
        self.cursor_row = (self.cursor_row + 1).min(max_rows);
    }

    fn draw_glyph_8x16(&self, px: u32, py: u32, ch: u8, fg: u32) {
        if px + 8 > self.width || py + 16 > self.height {
            return;
        }
        let rows8 = glyph_8x8(ch);
        let p = self.base as *mut u32;
        for (ry, &bits) in rows8.iter().enumerate() {
            for dup in 0..2u32 {
                let y = py + (ry as u32) * 2 + dup;
                let base_idx = (y * self.stride_pixels + px) as usize;
                for rx in 0..8u32 {
                    if ((bits >> (7 - rx)) & 1) != 0 {
                        unsafe {
                            ptr::write_volatile(p.add(base_idx + rx as usize), fg);
                        }
                    }
                }
            }
        }
    }
}

/// Compact printable ASCII `8×8` bitmap font (doubled vertically to crisp `8×16`).
fn glyph_8x8(ch: u8) -> [u8; 8] {
    match ch {
        b' ' => [0x00; 8],
        b'!' => [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00],
        b'"' => [0x6C, 0x6C, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'+' => [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30],
        b'-' => [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
        b'/' => [0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x00, 0x00],
        b'0' => [0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00],
        b'1' => [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
        b'2' => [0x3C, 0x66, 0x06, 0x1C, 0x30, 0x66, 0x7E, 0x00],
        b'3' => [0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00],
        b'4' => [0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00],
        b'5' => [0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00],
        b'6' => [0x1C, 0x30, 0x60, 0x7C, 0x66, 0x66, 0x3C, 0x00],
        b'7' => [0x7E, 0x66, 0x0C, 0x18, 0x18, 0x18, 0x18, 0x00],
        b'8' => [0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00],
        b'9' => [0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00],
        b':' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00],
        b'=' => [0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00],
        b'[' => [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00],
        b']' => [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00],
        b'{' => [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00],
        b'}' => [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00],
        b'A' | b'a' => [0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x00],
        b'B' | b'b' => [0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00],
        b'C' | b'c' => [0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00],
        b'D' | b'd' => [0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00],
        b'E' | b'e' => [0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x7E, 0x00],
        b'F' | b'f' => [0x7E, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x60, 0x00],
        b'G' | b'g' => [0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00],
        b'H' | b'h' => [0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00],
        b'I' | b'i' => [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'J' | b'j' => [0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00],
        b'K' | b'k' => [0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00],
        b'L' | b'l' => [0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00],
        b'M' | b'm' => [0x63, 0x77, 0x7F, 0x6B, 0x63, 0x63, 0x63, 0x00],
        b'N' | b'n' => [0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00],
        b'O' | b'o' => [0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'P' | b'p' => [0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00],
        b'Q' | b'q' => [0x3C, 0x66, 0x66, 0x66, 0x6E, 0x3C, 0x0E, 0x00],
        b'R' | b'r' => [0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00],
        b'S' | b's' => [0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00],
        b'T' | b't' => [0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        b'U' | b'u' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'V' | b'v' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00],
        b'W' | b'w' => [0x63, 0x63, 0x63, 0x6B, 0x7F, 0x77, 0x63, 0x00],
        b'X' | b'x' => [0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00],
        b'Y' | b'y' => [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00],
        b'Z' | b'z' => [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00],
        _ => [0x7E, 0x42, 0x42, 0x42, 0x42, 0x42, 0x7E, 0x00],
    }
}
