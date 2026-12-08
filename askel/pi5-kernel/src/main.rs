// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

#![no_std]
#![no_main]

mod fb_console;
mod fdt;
#[macro_use]
mod uart;

use core::arch::{asm, global_asm};
use core::panic::PanicInfo;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use fb_console::{LinearFbConsole, BCM2711_MBOX_BASE, BCM2712_MBOX_BASE};
use fdt::parse_fdt;
use uart::{
    psci_finish, read_cntfrq_hz, read_cntpct, set_uart_base, BCM2711_PL011_UART0_BASE,
    BCM2712_DEBUG_UART10_BASE, VIRT_PL011_BASE,
};

#[repr(C, align(4096))]
struct PageTable([u64; 512]);

// 39-bit VA (`T0SZ = 25`, 4 KiB granule): `L1_TABLE` covers `512 × 1 GiB` (`0..512 GiB`),
// and `L2_LOW` splits `0..1 GiB` into `512 × 2 MiB` blocks so `0x0900_0000` (KVM/QEMU PL011)
// and `0x3F00_0000` are mapped `Device-nGnRnE` while guest RAM is cached `Normal WB`.
static mut L1_TABLE: PageTable = PageTable([0; 512]);
static mut L2_LOW: PageTable = PageTable([0; 512]);

static TRAPS_CAUGHT: AtomicU32 = AtomicU32::new(0);
static EXPECT_TRAP: AtomicBool = AtomicBool::new(false);

#[repr(C)]
pub struct TrapFrame {
    pub x: [u64; 31],
    pub elr: u64,
    pub spsr: u64,
    pub esr: u64,
    pub far: u64,
}

global_asm!(
    r#"
    .section .text.head, "ax"
    .global _start
_start:
    /* Standard 64-byte ARM64 Linux / Raspberry Pi 5 `Image` header (`magic = "ARM\x64"` at +0x38) */
    b       1f
    .long   0                       /* res0 */
    .quad   0x00080000              /* text_offset = 512 KiB */
    .quad   __image_size            /* image_size */
    .quad   0x0000000a              /* flags: LE, 4K-compatible, anywhere */
    .quad   0
    .quad   0
    .quad   0
    .long   0x644d5241              /* magic: "ARM\x64" */
    .long   0

1:
    mov     x19, x0                 /* preserve FDT .dtb physical pointer */
    msr     daifset, #0xf           /* mask interrupts */

    /* Read CurrentEL (`bits [3:2]`): if booted in EL2 (`0x8`), drop cleanly to EL1h (`0x5`) */
    mrs     x1, CurrentEL
    and     x1, x1, #0xc
    mov     x20, x1                 /* save boot EL shifted (`0x8` = EL2, `0x4` = EL1) */
    cmp     x1, #0x8
    b.ne    2f

    /* Enable EL1 physical timer access, 64-bit EL1 (`HCR_EL2.RW = 1<<31`), FP/SIMD no-trap */
    mrs     x2, cnthctl_el2
    orr     x2, x2, #0x3
    msr     cnthctl_el2, x2
    msr     cntvoff_el2, xzr
    mov     x2, #(1 << 31)
    msr     hcr_el2, x2
    msr     cptr_el2, xzr
    mov     x2, #0x3c5              /* EL1h, DAIF masked */
    msr     spsr_el2, x2
    adr     x2, 2f
    msr     elr_el2, x2
    eret

2:
    /* In EL1: enable FP / NEON / Armv8.2-A SDOT (`CPACR_EL1.FPEN = 0b11 << 20`) */
    mov     x1, #(3 << 20)
    msr     cpacr_el1, x1
    isb

    /* Set 16-byte aligned EL1 stack before clearing .bss (stack sits after __bss_end) */
    ldr     x1, =__stack_top
    mov     sp, x1

    /* Zero .bss (`__bss_start .. __bss_end`) */
    ldr     x1, =__bss_start
    ldr     x2, =__bss_end
3:
    cmp     x1, x2
    b.hs    4f
    str     xzr, [x1], #8
    b       3b
4:
    /* Install 2 KiB-aligned EL1 exception vector table */
    ldr     x1, =__vectors_el1
    msr     vbar_el1, x1
    isb

    mov     x0, x19                 /* dtb_paddr */
    lsr     x1, x20, #2             /* boot_el (2 or 1) */
    bl      kmain_pi5

5:
    wfi
    b       5b

    .section .text.vectors, "ax"
    .align 11
    .global __vectors_el1
__vectors_el1:
    /* Current EL with SP0 (4 entries * 128 B) */
    .align 7
    b       el1_sync_entry
    .align 7
    b       el1_unhandled
    .align 7
    b       el1_unhandled
    .align 7
    b       el1_unhandled

    /* Current EL with SPx (EL1h: Sync, IRQ, FIQ, SError) */
    .align 7
    b       el1_sync_entry
    .align 7
    b       el1_unhandled
    .align 7
    b       el1_unhandled
    .align 7
    b       el1_unhandled

    /* Lower EL AArch64 & AArch32 placeholders */
    .rept 8
    .align 7
    b       el1_unhandled
    .endr

el1_sync_entry:
    sub     sp, sp, #(36 * 8)
    stp     x0, x1, [sp, #(0 * 16)]
    stp     x2, x3, [sp, #(1 * 16)]
    stp     x4, x5, [sp, #(2 * 16)]
    stp     x6, x7, [sp, #(3 * 16)]
    stp     x8, x9, [sp, #(4 * 16)]
    stp     x10, x11, [sp, #(5 * 16)]
    stp     x12, x13, [sp, #(6 * 16)]
    stp     x14, x15, [sp, #(7 * 16)]
    stp     x16, x17, [sp, #(8 * 16)]
    stp     x18, x19, [sp, #(9 * 16)]
    stp     x20, x21, [sp, #(10 * 16)]
    stp     x22, x23, [sp, #(11 * 16)]
    stp     x24, x25, [sp, #(12 * 16)]
    stp     x26, x27, [sp, #(13 * 16)]
    stp     x28, x29, [sp, #(14 * 16)]
    str     x30, [sp, #(30 * 8)]
    mrs     x1, elr_el1
    mrs     x2, spsr_el1
    mrs     x3, esr_el1
    mrs     x4, far_el1
    stp     x1, x2, [sp, #(31 * 8)]
    stp     x3, x4, [sp, #(33 * 8)]

    mov     x0, sp
    bl      el1_trap_dispatch

    ldp     x1, x2, [sp, #(31 * 8)]
    msr     elr_el1, x1
    msr     spsr_el1, x2
    ldr     x30, [sp, #(30 * 8)]
    ldp     x28, x29, [sp, #(14 * 16)]
    ldp     x26, x27, [sp, #(13 * 16)]
    ldp     x24, x25, [sp, #(12 * 16)]
    ldp     x22, x23, [sp, #(11 * 16)]
    ldp     x20, x21, [sp, #(10 * 16)]
    ldp     x18, x19, [sp, #(9 * 16)]
    ldp     x16, x17, [sp, #(8 * 16)]
    ldp     x14, x15, [sp, #(7 * 16)]
    ldp     x12, x13, [sp, #(6 * 16)]
    ldp     x10, x11, [sp, #(5 * 16)]
    ldp     x8, x9, [sp, #(4 * 16)]
    ldp     x6, x7, [sp, #(3 * 16)]
    ldp     x4, x5, [sp, #(2 * 16)]
    ldp     x2, x3, [sp, #(1 * 16)]
    ldp     x0, x1, [sp, #(0 * 16)]
    add     sp, sp, #(36 * 8)
    eret

el1_unhandled:
    wfi
    b       el1_unhandled
"#
);

fn enable_identity_mmu() {
    // Descriptor flags:
    // Block = 0b01, Table = 0b11, AF = 1<<10, SH_INNER = 0b11<<8,
    // AttrIdx 0 = Normal WB (`MAIR[7:0] = 0xFF`), AttrIdx 1 = Device-nGnRnE (`MAIR[15:8] = 0x00`),
    // UXN|PXN = (1<<54)|(1<<53) on Device MMIO.
    const DESC_BLOCK: u64 = 0b01;
    const DESC_TABLE: u64 = 0b11;
    const AF: u64 = 1 << 10;
    const SH_INNER: u64 = 0b11 << 8;
    const ATTR_NORMAL_WB: u64 = 0 << 2;
    const ATTR_DEVICE: u64 = (1 << 2) | (1u64 << 54) | (1u64 << 53);

    const NORMAL_FLAGS: u64 = DESC_BLOCK | AF | SH_INNER | ATTR_NORMAL_WB;
    const DEVICE_FLAGS: u64 = DESC_BLOCK | AF | ATTR_DEVICE;

    unsafe {
        let l1 = ptr::addr_of_mut!(L1_TABLE);
        let l2 = ptr::addr_of_mut!(L2_LOW);

        // Split 0..1 GiB into 512 x 2 MiB blocks: RAM normal WB, except `0x0900_0000` (idx 72)
        // and `>= 0x3C00_0000` (idx >= 480) as Device-nGnRnE MMIO.
        for i in 0..512usize {
            let phys = (i as u64) << 21;
            let flags = if i == 72 || i >= 480 {
                DEVICE_FLAGS
            } else {
                NORMAL_FLAGS
            };
            ptr::write_volatile(&mut (*l2).0[i], phys | flags);
        }

        ptr::write_volatile(&mut (*l1).0[0], (l2 as u64) | DESC_TABLE);
        // 1 GiB .. 16 GiB: 16 GiB Pi 5 LPDDR4X Normal WB
        for g in 1..16usize {
            ptr::write_volatile(&mut (*l1).0[g], ((g as u64) << 30) | NORMAL_FLAGS);
        }
        // 16 GiB .. 128 GiB (covers BCM2712 peripherals & PCIe windows around `0x10_7C00_0000+`): Device-nGnRnE
        for g in 16..128usize {
            ptr::write_volatile(&mut (*l1).0[g], ((g as u64) << 30) | DEVICE_FLAGS);
        }

        let mair: u64 = 0x00FF; // Attr0 = 0xFF (Normal WB RW-Alloc), Attr1 = 0x00 (Device-nGnRnE)
        // TCR_EL1: T0SZ=25 (39-bit, 512 GiB), IRGN0=01, ORGN0=01, SH0=11, TG0=00 (4 KiB), IPS=010 (40-bit PA)
        let tcr: u64 = 25u64
            | (0b01 << 8)
            | (0b01 << 10)
            | (0b11 << 12)
            | (0b00 << 14)
            | (0b010u64 << 32);
        let ttbr0 = l1 as u64;

        asm!(
            "dsb sy",
            "msr mair_el1, {mair}",
            "msr tcr_el1, {tcr}",
            "msr ttbr0_el1, {ttbr0}",
            "isb",
            "tlbi vmalle1",
            "dsb sy",
            "isb",
            "mrs {tmp}, sctlr_el1",
            "orr {tmp}, {tmp}, {enable}",
            "msr sctlr_el1, {tmp}",
            "isb",
            mair = in(reg) mair,
            tcr = in(reg) tcr,
            ttbr0 = in(reg) ttbr0,
            enable = in(reg) ((1u64 << 0) | (1u64 << 2) | (1u64 << 12)), // M | C | I
            tmp = out(reg) _,
            options(nostack)
        );
    }
}

#[unsafe(no_mangle)]
extern "C" fn el1_trap_dispatch(frame: &mut TrapFrame) {
    let ec = (frame.esr >> 26) & 0x3F;
    let expected = EXPECT_TRAP.swap(false, Ordering::SeqCst);
    let name = match ec {
        0x15 => "SVC64",
        0x00 => "UDF",
        0x24 | 0x25 => "DABT",
        _ => "SYNC",
    };
    if expected {
        TRAPS_CAUGHT.fetch_add(1, Ordering::SeqCst);
        // Note: `SVC` already sets `ELR_EL1` to the instruction after `svc`, while `UDF` points at `udf`.
        if ec == 0x00 {
            frame.elr = frame.elr.wrapping_add(4);
        }
        uart_println!(
            "{{\"event\":\"trap\",\"ec\":\"0x{:02x}\",\"name\":\"{}\",\"esr\":\"0x{:08x}\",\"elr\":\"0x{:x}\",\"recovered\":true}}",
            ec,
            name,
            frame.esr,
            frame.elr
        );
    } else {
        uart_println!(
            "{{\"event\":\"trap\",\"ec\":\"0x{:02x}\",\"name\":\"{}\",\"esr\":\"0x{:08x}\",\"elr\":\"0x{:x}\",\"far\":\"0x{:x}\",\"recovered\":false}}",
            ec,
            name,
            frame.esr,
            frame.elr,
            frame.far
        );
        psci_finish(None, false);
    }
}

fn run_trap_selftests() -> u32 {
    let before = TRAPS_CAUGHT.load(Ordering::SeqCst);
    EXPECT_TRAP.store(true, Ordering::SeqCst);
    unsafe {
        asm!("svc #0xa5", options(nomem, nostack));
    }
    EXPECT_TRAP.store(true, Ordering::SeqCst);
    unsafe {
        asm!(".inst 0x0000dead", options(nomem, nostack));
    }
    TRAPS_CAUGHT.load(Ordering::SeqCst) - before
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn baremetal_cortex_a76_sdot_q8(w: &[i8; 64], x: &[i8; 64]) -> i32 {
    use core::arch::aarch64::*;
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let w0 = unsafe { vld1q_s8(w.as_ptr()) };
    let w1 = unsafe { vld1q_s8(w.as_ptr().add(16)) };
    let w2 = unsafe { vld1q_s8(w.as_ptr().add(32)) };
    let w3 = unsafe { vld1q_s8(w.as_ptr().add(48)) };
    let x0 = unsafe { vld1q_s8(x.as_ptr()) };
    let x1 = unsafe { vld1q_s8(x.as_ptr().add(16)) };
    let x2 = unsafe { vld1q_s8(x.as_ptr().add(32)) };
    let x3 = unsafe { vld1q_s8(x.as_ptr().add(48)) };
    unsafe {
        asm!(
            "sdot {a0:v}.4s, {w0:v}.16b, {x0:v}.16b",
            "sdot {a1:v}.4s, {w1:v}.16b, {x1:v}.16b",
            "sdot {a0:v}.4s, {w2:v}.16b, {x2:v}.16b",
            "sdot {a1:v}.4s, {w3:v}.16b, {x3:v}.16b",
            a0 = inout(vreg) acc0,
            a1 = inout(vreg) acc1,
            w0 = in(vreg) w0,
            w1 = in(vreg) w1,
            w2 = in(vreg) w2,
            w3 = in(vreg) w3,
            x0 = in(vreg) x0,
            x1 = in(vreg) x1,
            x2 = in(vreg) x2,
            x3 = in(vreg) x3,
            options(pure, nomem, nostack)
        );
    }
    vaddvq_s32(vaddq_s32(acc0, acc1))
}

#[inline]
fn cpu_has_dotprod() -> bool {
    let isar0: u64;
    unsafe {
        asm!("mrs {}, id_aa64isar0_el1", out(reg) isar0, options(nomem, nostack));
    }
    ((isar0 >> 44) & 0xF) >= 1
}

#[target_feature(enable = "neon")]
unsafe fn baremetal_cortex_a72_neon_q8(w: &[i8; 64], x: &[i8; 64]) -> i32 {
    use core::arch::aarch64::*;
    let mut acc = vdupq_n_s32(0);
    for chunk in 0..4usize {
        let wv = unsafe { vld1q_s8(w.as_ptr().add(chunk * 16)) };
        let xv = unsafe { vld1q_s8(x.as_ptr().add(chunk * 16)) };
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(wv), vget_low_s8(xv)));
        acc = vpadalq_s16(acc, vmull_high_s8(wv, xv));
    }
    vaddvq_s32(acc)
}

fn run_sdot_selftest() -> (bool, bool, i32, i32, u64) {
    let mut w = [0i8; 64];
    let mut x = [0i8; 64];
    let mut scalar_ref = 0i32;
    for i in 0..64usize {
        let wi = (((i * 17 + 5) % 63) as i32 - 31) as i8;
        let xi = (((i * 29 + 11) % 251) as i32 - 125) as i8;
        w[i] = wi;
        x[i] = xi;
        scalar_ref += (wi as i32) * (xi as i32);
    }
    let has_dp = cpu_has_dotprod();
    let t0 = read_cntpct();
    let hw_sum = if has_dp {
        unsafe { baremetal_cortex_a76_sdot_q8(&w, &x) }
    } else {
        unsafe { baremetal_cortex_a72_neon_q8(&w, &x) }
    };
    let ticks = read_cntpct().saturating_sub(t0);
    (has_dp, hw_sum == scalar_ref, hw_sum, scalar_ref, ticks)
}

#[unsafe(no_mangle)]
pub extern "C" fn kmain_pi5(dtb_paddr: u64, boot_el: u64) -> ! {
    enable_identity_mmu();

    let fdt = parse_fdt(dtb_paddr);
    let real_bcm2712_hw = fdt.is_bcm2712 && !fdt.is_kvm_guest;
    let real_bcm2711_hw = fdt.is_bcm2711 && !fdt.is_kvm_guest;
    let real_pm_base = if real_bcm2712_hw {
        Some(0x10_7D20_0000u64)
    } else if real_bcm2711_hw {
        Some(0xFE10_0000u64)
    } else {
        None
    };
    set_uart_base(if real_bcm2712_hw {
        BCM2712_DEBUG_UART10_BASE
    } else if real_bcm2711_hw {
        BCM2711_PL011_UART0_BASE
    } else {
        VIRT_PL011_BASE
    });

    uart::write_byte(b'\n');
    uart_println!(
        "{{\"event\":\"boot\",\"kernel\":\"askel-pi5-kernel\",\"arch\":\"aarch64\",\"boot_el\":{},\"mmu\":\"el1-wb-39bit\",\"cntfrq_hz\":{}}}",
        boot_el,
        read_cntfrq_hz()
    );
    uart_println!(
        "{{\"event\":\"fdt\",\"valid\":{},\"dtb_paddr\":\"0x{:x}\",\"size\":{},\"model\":\"{}\",\"is_bcm2712\":{},\"is_bcm2711\":{},\"is_kvm_guest\":{},\"ram_bytes\":{},\"pcie_controllers\":{}}}",
        fdt.valid,
        dtb_paddr,
        fdt.total_size,
        fdt.model_str(),
        fdt.is_bcm2712,
        fdt.is_bcm2711,
        fdt.is_kvm_guest,
        fdt.ram_bytes,
        fdt.pcie_controllers
    );

    let traps_caught = run_trap_selftests();
    let (has_dp, sdot_exact, sdot_hw, sdot_ref, sdot_ticks) = run_sdot_selftest();
    uart_println!(
        "{{\"event\":\"sdot_selftest\",\"isa\":\"{}\",\"sdot_bit_exact\":{},\"sdot_sum\":{},\"scalar_ref\":{},\"cntpct_ticks\":{}}}",
        if has_dp { "neon+sdot" } else { "neon-v8.0" },
        sdot_exact,
        sdot_hw,
        sdot_ref,
        sdot_ticks
    );

    let mut fb_opt = match fdt.simple_fb {
        Some(spec) => LinearFbConsole::from_simple_fb(spec),
        None if real_bcm2712_hw => LinearFbConsole::allocate_vc_hdmi(BCM2712_MBOX_BASE),
        None if real_bcm2711_hw => LinearFbConsole::allocate_vc_hdmi(BCM2711_MBOX_BASE),
        None => None,
    };

    let mut fb_glyphs = 0u32;
    let mut fb_w = 0u32;
    let mut fb_h = 0u32;
    if let Some(ref mut fb) = fb_opt {
        fb_w = fb.width;
        fb_h = fb.height;
        fb.write_line("ASKEL PI4/PI5 BARE-METAL KERNEL [AARCH64 EL1]", 0x0038_BDF8);
        fb.write_line(fdt.model_str(), 0x00E2_E8F0);
        fb.write_line(
            if traps_caught == 2 && sdot_exact {
                "TRAPS 2/2 OK  SIMD DOT EXACT  RETURN TO LINUX"
            } else {
                "SELFTEST FAIL"
            },
            0x0022_C55E,
        );
        fb_glyphs = fb.glyphs_drawn;
    }

    let ok = fdt.valid && traps_caught == 2 && sdot_exact;
    uart_println!(
        "{{\"event\":\"done\",\"traps_caught\":{},\"sdot_bit_exact\":{},\"fb_width\":{},\"fb_height\":{},\"fb_glyphs\":{},\"status\":\"{}\"}}",
        traps_caught,
        sdot_exact,
        fb_w,
        fb_h,
        fb_glyphs,
        if ok { "ok" } else { "fail" }
    );

    psci_finish(real_pm_base, ok)
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    uart_println!("{{\"event\":\"panic\",\"status\":\"fatal\"}}");
    psci_finish(None, false)
}
