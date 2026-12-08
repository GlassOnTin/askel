// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

use core::arch::asm;
use core::fmt::{self, Write};
use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering};

pub const VIRT_PL011_BASE: u64 = 0x0900_0000;
pub const BCM2711_PL011_UART0_BASE: u64 = 0xFE20_1000;
pub const BCM2712_DEBUG_UART10_BASE: u64 = 0x10_7D00_1000;

static UART_BASE: AtomicU64 = AtomicU64::new(VIRT_PL011_BASE);

pub fn set_uart_base(base: u64) {
    UART_BASE.store(base, Ordering::Relaxed);
}

#[inline]
pub fn write_byte(b: u8) {
    let base = UART_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return;
    }
    if b == b'\n' {
        raw_putc(base, b'\r');
    }
    raw_putc(base, b);
}

#[inline]
fn raw_putc(base: u64, b: u8) {
    let dr = base as *mut u32;
    let fr = (base + 0x18) as *const u32;
    // Bounded TXFF (bit 5) poll so disconnected UART hardware can never wedge boot.
    for _ in 0..16_384u32 {
        let flags = unsafe { ptr::read_volatile(fr) };
        if (flags & (1 << 5)) == 0 {
            break;
        }
    }
    unsafe {
        ptr::write_volatile(dr, b as u32);
    }
}

pub struct UartWriter;

impl Write for UartWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            write_byte(b);
        }
        Ok(())
    }
}

pub fn print_fmt(args: fmt::Arguments<'_>) {
    let _ = UartWriter.write_fmt(args);
}

#[macro_export]
macro_rules! uart_println {
    ($($arg:tt)*) => {{
        $crate::uart::print_fmt(core::format_args!($($arg)*));
        $crate::uart::write_byte(b'\n');
    }};
}

/// Read the ARM Generic Timer frequency (`CNTFRQ_EL0`, Hz; `54_000_000` Hz on BCM2712).
#[inline]
pub fn read_cntfrq_hz() -> u64 {
    let freq: u64;
    unsafe {
        asm!("mrs {}, cntfrq_el0", out(reg) freq, options(nomem, nostack));
    }
    freq
}

/// Read the ARM Generic Timer physical counter (`CNTPCT_EL0`).
#[inline]
pub fn read_cntpct() -> u64 {
    let cnt: u64;
    unsafe {
        asm!("isb", "mrs {}, cntpct_el0", out(reg) cnt, options(nomem, nostack));
    }
    cnt
}

/// Exit cleanly under KVM/QEMU (`HVC` `PSCI_0_2_FN_SYSTEM_OFF = 0x8400_0008`), or trigger
/// a warm reboot back into Raspberry Pi OS (`config.txt`) after a one-shot `tryboot.txt`
/// bare-metal run on physical BCM2712 silicon (`SMC` `PSCI_0_2_FN_SYSTEM_RESET = 0x8400_0009`
/// handled by `armstub8-2712` TF-A BL31, with BCM2712 `PM_WDOG` hardware reset fallback).
pub fn psci_finish(real_pi_pm_base: Option<u64>, ok: bool) -> ! {
    if let Some(pm_base) = real_pi_pm_base {
        unsafe {
            // TF-A BL31 in EL3 services SMC PSCI SYSTEM_RESET on Raspberry Pi 5;
            // BCM2711 (Pi 4) / BCM2712 (Pi 5) PM_WDOG hardware reset covers non-PSCI stubs.
            if pm_base >= 0x1_0000_0000 {
                asm!(
                    "movz x0, #0x0009",
                    "movk x0, #0x8400, lsl #16",
                    "smc #0",
                    options(nomem, nostack)
                );
            }
            const PM_PASSWORD: u32 = 0x5A00_0000;
            const PM_RSTC_WRCFG_FULL_RESET: u32 = 0x0000_0020;
            ptr::write_volatile((pm_base + 0x24) as *mut u32, PM_PASSWORD | 10);
            let cur = ptr::read_volatile((pm_base + 0x1c) as *const u32) & 0xFFFF_FFCF;
            ptr::write_volatile(
                (pm_base + 0x1c) as *mut u32,
                PM_PASSWORD | cur | PM_RSTC_WRCFG_FULL_RESET,
            );
        }
    } else {
        let fn_id: u64 = if ok { 0x8400_0008 } else { 0x8400_0009 };
        unsafe {
            asm!(
                "mov x0, {fn_id}",
                "hvc #0",
                fn_id = in(reg) fn_id,
                options(nomem, nostack)
            );
        }
    }
    loop {
        unsafe {
            asm!("wfi", options(nomem, nostack));
        }
    }
}
