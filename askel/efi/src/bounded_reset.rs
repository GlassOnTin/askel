// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Bounded post-`ExitBootServices()` reset ladder (V70, gate B2.2).
//!
//! The panic, unrecovered-trap, and post-EBS fatal paths used to halt
//! forever (`cli; hlt`), which on an unattended machine can only be
//! cleared by physical power off (see the V69 record). This module
//! replaces those halts with a bounded ladder that always ends in a
//! machine reset:
//!
//! 1. Drain the UART transmit FIFO and shift register (LSR `TEMT`) so
//!    the event lines below survive in `serial.log` even if the machine
//!    resets immediately afterwards.
//! 2. Pulse the 8042 keyboard controller command port with `0xFE`, the
//!    classic PC warm-reset request that QEMU's `pckbd` models. The
//!    input-buffer wait and the post-pulse confirm spin are both
//!    bounded, so an absent or wedged 8042 falls through instead of
//!    stalling.
//! 3. Terminal triple fault: load an IDT with limit 0, then `int3`.
//!    `#BP` -> `#DF` -> `#TF` with no live handlers resets the CPU
//!    under both KVM and TCG.
//!
//! Each rung's serial event is emitted *before* the destructive action
//! it describes, because the mechanism of a completed reset is only
//! knowable by still being alive: if `efi_reset_mechanism` is the last
//! line in the log, the rung after it is what actually fired.
//!
//! `halt_forever` remains only as an unreachable safety net: reaching
//! it would mean the CPU survived a dead-IDT `int3`, i.e. the machine
//! is already in an unusable state.

use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::serial;
use crate::serial_println;

/// Calibrated TSC ticks per microsecond. `efi_main` step 1 stores its
/// calibration here; the fallback (`1_000`, i.e. 1 GHz) applies when a
/// fault fires before calibration. The value only scales bounded
/// waits, where a wrong scale makes the bound imprecise, never
/// unbounded.
pub static TSC_PER_US: AtomicU64 = AtomicU64::new(DEFAULT_TSC_PER_US);

/// Fallback TSC rate before calibration (`1 GHz = 1000` ticks/us).
pub const DEFAULT_TSC_PER_US: u64 = 1_000;

/// Bound for the UART drain before the ladder proceeds regardless
/// (`25 ms`; the event lines are tens of bytes, so this is generous
/// even at 115200 8N1, and it also covers a dead UART).
pub const UART_DRAIN_US: u64 = 25_000;

/// Bound for the 8042 status-register IBF wait before the command-port
/// write is abandoned.
pub const KBD_IBF_WAIT_US: u64 = 1_000;

/// Confirm spin after the 8042 pulse: if the machine has not reset
/// within `200 ms`, escalate to the terminal triple fault.
pub const KBD_RESET_CONFIRM_US: u64 = 200_000;

const I8042_STATUS_CMD: u16 = 0x64;
const I8042_STAT_IBF: u8 = 0x02;
const I8042_CMD_PULSE_RESET: u8 = 0xFE;

fn tsc_per_us() -> u64 {
    TSC_PER_US.load(Ordering::Relaxed).max(1)
}

/// Run the bounded reset ladder for `reason` (logged in the
/// `efi_bounded_reset` event). Diverges: the terminal triple fault
/// resets the CPU; `halt_forever` is the unreachable net.
pub fn bounded_reset(reason: &str) -> ! {
    serial_println!(
        "{{\"event\":\"efi_bounded_reset\",\"reason\":\"{}\"}}",
        reason
    );

    // Rung 0: drain the UART so the lines above reach `serial.log`
    // before anything destructive. Bounded, so a dead UART cannot
    // stall the ladder.
    serial::drain_tx_bounded(tsc_per_us(), UART_DRAIN_US);

    // Rung 1: 8042 keyboard-controller pulse (`0xFE` to the command
    // port).
    serial_println!("{{\"event\":\"efi_reset_mechanism\",\"mechanism\":\"kbd8042\"}}");
    serial::drain_tx_bounded(tsc_per_us(), UART_DRAIN_US);
    pulse_8042_reset();
    // If the pulse reset the machine, we never return. The confirm
    // spin gives it a moment to land before escalating.
    spin_bounded_us(KBD_RESET_CONFIRM_US);

    // Rung 2: terminal triple fault (dead IDT + `int3`).
    // Mapping-independent; works under KVM and TCG.
    serial_println!("{{\"event\":\"efi_reset_mechanism\",\"mechanism\":\"triple_fault\"}}");
    serial::drain_tx_bounded(tsc_per_us(), UART_DRAIN_US);
    triple_fault()
}

fn pulse_8042_reset() {
    unsafe {
        // Bounded IBF wait: never leave the command-port write pending
        // on a busy controller. If IBF stays set (no 8042, or a wedged
        // one) the deadline breaks out and the write is attempted once
        // anyway; a failed pulse simply falls through to the next rung.
        let deadline = serial::rdtsc().saturating_add(KBD_IBF_WAIT_US.saturating_mul(tsc_per_us()));
        while (serial::inb(I8042_STATUS_CMD) & I8042_STAT_IBF) != 0 {
            if serial::rdtsc() >= deadline {
                break;
            }
            core::hint::spin_loop();
        }
        serial::outb(I8042_STATUS_CMD, I8042_CMD_PULSE_RESET);
    }
}

fn spin_bounded_us(micros: u64) {
    let deadline = serial::rdtsc().saturating_add(micros.saturating_mul(tsc_per_us()));
    while serial::rdtsc() < deadline {
        core::hint::spin_loop();
    }
}

fn triple_fault() -> ! {
    // 64-bit-mode IDTR operand: 2-byte limit + 8-byte base, all zero.
    // A limit of 0 makes every vector lookup fault.
    let idt_ptr: [u8; 10] = [0; 10];
    unsafe {
        asm!(
            "lidt [{0}]",
            "int3",
            in(reg) &idt_ptr,
        );
    }
    // Unreachable on real CPUs: `int3` with a dead IDT raises `#BP`,
    // whose delivery faults into `#DF`, whose delivery faults into
    // `#TF`, and the resulting triple fault resets the processor. The
    // halt net exists only for firmware that refuses to die.
    crate::halt_forever()
}