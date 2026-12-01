use core::arch::{asm, global_asm};
use core::ptr;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::serial::qemu_exit;
use crate::serial_println;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_low: u16,
    selector: u16,
    ist: u8,
    type_attr: u8,
    offset_mid: u16,
    offset_high: u32,
    zero: u32,
}

impl IdtEntry {
    const fn missing() -> Self {
        Self {
            offset_low: 0,
            selector: 0,
            ist: 0,
            type_attr: 0,
            offset_mid: 0,
            offset_high: 0,
            zero: 0,
        }
    }

    fn interrupt_gate(handler: u64) -> Self {
        Self {
            offset_low: (handler & 0xFFFF) as u16,
            selector: 0x08, // 64-bit kernel CS
            ist: 0,
            type_attr: 0x8E, // Present, DPL=0, 64-bit Interrupt Gate
            offset_mid: ((handler >> 16) & 0xFFFF) as u16,
            offset_high: ((handler >> 32) & 0xFFFF_FFFF) as u32,
            zero: 0,
        }
    }
}

#[repr(C, packed)]
struct IdtDescriptor {
    limit: u16,
    base: u64,
}

#[repr(C)]
pub struct TrapFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub vector: u64,
    pub error_code: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

static mut IDT: [IdtEntry; 256] = [IdtEntry::missing(); 256];

#[unsafe(no_mangle)]
pub static FAULT_RESUME_RIP: AtomicU64 = AtomicU64::new(0);
pub static TRAPS_CAUGHT: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" {
    fn isr_de();
    fn isr_ud();
    fn isr_gp();
    fn isr_pf();
    fn isr_unknown();
}

global_asm!(
    r#"
    .section .text

    .global isr_de
isr_de:
    push 0
    push 0
    jmp isr_common

    .global isr_ud
isr_ud:
    push 0
    push 6
    jmp isr_common

    .global isr_gp
isr_gp:
    push 13
    jmp isr_common

    .global isr_pf
isr_pf:
    push 14
    jmp isr_common

    .global isr_unknown
isr_unknown:
    push 0
    push 255
    jmp isr_common

isr_common:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push rbp
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15

    mov rdi, rsp
    call trap_dispatch

    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rbp
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax

    add rsp, 16
    iretq
"#
);

fn vector_name(vec: u64) -> &'static str {
    match vec {
        0 => "#DE",
        6 => "#UD",
        13 => "#GP",
        14 => "#PF",
        _ => "#EXC",
    }
}

#[unsafe(no_mangle)]
extern "C" fn trap_dispatch(frame: &mut TrapFrame) {
    let cr2: u64;
    unsafe {
        asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack));
    }

    let resume = FAULT_RESUME_RIP.swap(0, Ordering::SeqCst);
    let recovered = resume != 0;
    TRAPS_CAUGHT.fetch_add(1, Ordering::SeqCst);

    serial_println!(
        "{{\"event\":\"trap\",\"vector\":{},\"name\":\"{}\",\"error_code\":\"0x{:x}\",\"cr2\":\"0x{:x}\",\"rip\":\"0x{:x}\",\"rsp\":\"0x{:x}\",\"recovered\":{}}}",
        frame.vector,
        vector_name(frame.vector),
        frame.error_code,
        if frame.vector == 14 { cr2 } else { 0 },
        frame.rip,
        frame.rsp,
        recovered
    );

    if recovered {
        frame.rip = resume;
    } else {
        qemu_exit(2);
    }
}

pub fn init() {
    unsafe {
        let table = ptr::addr_of_mut!(IDT);
        let default_gate = IdtEntry::interrupt_gate(isr_unknown as *const () as u64);
        for entry in (*table).iter_mut() {
            *entry = default_gate;
        }
        (*table)[0] = IdtEntry::interrupt_gate(isr_de as *const () as u64);
        (*table)[6] = IdtEntry::interrupt_gate(isr_ud as *const () as u64);
        (*table)[13] = IdtEntry::interrupt_gate(isr_gp as *const () as u64);
        (*table)[14] = IdtEntry::interrupt_gate(isr_pf as *const () as u64);

        let desc = IdtDescriptor {
            limit: (core::mem::size_of::<[IdtEntry; 256]>() - 1) as u16,
            base: table as u64,
        };
        asm!("lidt [{}]", in(reg) &desc, options(readonly, nostack, preserves_flags));
    }
    serial_println!("{{\"event\":\"idt\",\"status\":\"loaded\",\"entries\":256}}");
}

pub fn run_fault_injection_selftests() -> u32 {
    let before = TRAPS_CAUGHT.load(Ordering::SeqCst);

    // 1. Trigger #DE (vector 0): integer divide by zero
    unsafe {
        asm!(
            "lea r10, [rip + 2f]",
            "mov [rip + FAULT_RESUME_RIP], r10",
            "xor edx, edx",
            "mov eax, 1",
            "xor ecx, ecx",
            "div ecx",
            "2:",
            out("rax") _,
            out("rcx") _,
            out("rdx") _,
            out("r10") _,
            options(nostack)
        );
    }

    // 2. Trigger #UD (vector 6): ud2
    unsafe {
        asm!(
            "lea r10, [rip + 2f]",
            "mov [rip + FAULT_RESUME_RIP], r10",
            "ud2",
            "2:",
            out("r10") _,
            options(nostack)
        );
    }

    // 3. Trigger #PF (vector 14): read from unmapped guard address 0x0000_0000_DEAD_0000
    unsafe {
        asm!(
            "lea r10, [rip + 2f]",
            "mov [rip + FAULT_RESUME_RIP], r10",
            "mov rax, 0xdead0000",
            "mov rax, [rax]",
            "2:",
            out("rax") _,
            out("r10") _,
            options(nostack)
        );
    }

    TRAPS_CAUGHT.load(Ordering::SeqCst) - before
}
