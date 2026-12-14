// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

use core::arch::asm;
use core::fmt;

const COM1: u16 = 0x3F8;
const ISA_DEBUG_EXIT: u16 = 0xF4;

#[inline]
pub unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
pub unsafe fn inb(port: u16) -> u8 {
    let val: u8;
    unsafe {
        asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags));
    }
    val
}

#[inline]
pub unsafe fn outl(port: u16, val: u32) {
    unsafe {
        asm!("out dx, eax", in("dx") port, in("eax") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
pub fn rdtsc() -> u64 {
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

static mut SERIAL_PRESENT: bool = false;

pub fn init() {
    unsafe {
        outb(COM1 + 1, 0x00);
        outb(COM1 + 3, 0x80);
        outb(COM1, 0x01); // 115200 baud
        outb(COM1 + 1, 0x00);
        outb(COM1 + 3, 0x03); // 8N1
        outb(COM1 + 2, 0xC7); // FIFO
        outb(COM1 + 4, 0x0B); // RTS/DSR
        // Scratch register probe (UART 16550A offset +7); if floating 0xFF bus without UART,
        // bound TX wait spins so motherboards without COM1 never stall.
        outb(COM1 + 7, 0x5A);
        SERIAL_PRESENT = inb(COM1 + 7) == 0x5A || inb(COM1 + 5) != 0xFF;
    }
}

pub fn write_byte(b: u8) {
    unsafe {
        if !SERIAL_PRESENT {
            return;
        }
        let mut spins = 0u32;
        while (inb(COM1 + 5) & 0x20) == 0 && spins < 65_536 {
            core::hint::spin_loop();
            spins += 1;
        }
        outb(COM1, b);
    }
}

/// Wait until the UART transmitter is fully drained (LSR `TEMT`: both
/// the transmit FIFO and the shift register are empty), bounded by a
/// TSC deadline. [`write_byte`] waits only for `THRE`, so a byte still
/// shifting out can be lost when the machine resets immediately after
/// the last write, truncating `serial.log` (the harness's source of
/// truth). The bound keeps a dead or absent UART from stalling the
/// caller (used by the V70 bounded-reset ladder).
pub fn drain_tx_bounded(per_us: u64, limit_us: u64) {
    unsafe {
        if !SERIAL_PRESENT {
            return;
        }
        let per_us = if per_us == 0 { 1_000 } else { per_us };
        let deadline = rdtsc().saturating_add(limit_us.saturating_mul(per_us));
        while (inb(COM1 + 5) & 0x40) == 0 {
            if rdtsc() >= deadline {
                break;
            }
            core::hint::spin_loop();
        }
    }
}

pub struct SerialWriter;

impl fmt::Write for SerialWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            write_byte(b);
        }
        Ok(())
    }
}

pub fn print(args: fmt::Arguments<'_>) {
    let _ = fmt::Write::write_fmt(&mut SerialWriter, args);
}

#[macro_export]
macro_rules! serial_println {
    ($($arg:tt)*) => {{
        $crate::serial::print(format_args!($($arg)*));
        $crate::serial::write_byte(b'\n');
    }};
}

/// Optional ISA debug-exit helper for QEMU harnesses when `-device isa-debug-exit` is present.
#[allow(dead_code)]
pub fn qemu_debug_exit(code: u32) {
    unsafe {
        outl(ISA_DEBUG_EXIT, code);
    }
}
