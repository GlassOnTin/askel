// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Post-`ExitBootServices()` 48-bit 4-level identity page-table builder (`CR3`), GDT (`0x08`/`0x10`
//! + EDK2-compat `0x30`/`0x38`), 256-entry IDT (`#DE`, `#UD`, `#GP`, `#PF`), `3/3` trap recovery
//! self-tests, and `> 4 GiB` 64-bit physical RAM canary verification.

use core::arch::{asm, global_asm};
use core::ptr;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::serial_println;

const PAGE_4K: u64 = 4096;
const PAGE_2M: u64 = 2 * 1024 * 1024;

const PTE_PRESENT: u64 = 1 << 0;
const PTE_WRITABLE: u64 = 1 << 1;
const PTE_PWT: u64 = 1 << 3;
const PTE_PCD: u64 = 1 << 4;
const PTE_HUGE: u64 = 1 << 7;
const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

const FLAGS_TABLE: u64 = PTE_PRESENT | PTE_WRITABLE;
const FLAGS_WB_2M: u64 = PTE_PRESENT | PTE_WRITABLE | PTE_HUGE;
const FLAGS_UC_2M: u64 = PTE_PRESENT | PTE_WRITABLE | PTE_PWT | PTE_PCD | PTE_HUGE;
const FLAGS_WB_4K: u64 = PTE_PRESENT | PTE_WRITABLE;
const FLAGS_UC_4K: u64 = PTE_PRESENT | PTE_WRITABLE | PTE_PWT | PTE_PCD;

#[repr(C, align(4096))]
pub struct PageTable {
    pub entries: [u64; 512],
}

pub struct PageTablePool {
    base_phys: u64,
    capacity_pages: usize,
    used_pages: usize,
}

impl PageTablePool {
    pub fn new(base_phys: u64, capacity_pages: usize) -> Self {
        Self {
            base_phys,
            capacity_pages,
            used_pages: 0,
        }
    }

    pub fn used_pages(&self) -> usize {
        self.used_pages
    }

    fn alloc_table(&mut self) -> Option<*mut PageTable> {
        if self.used_pages >= self.capacity_pages {
            return None;
        }
        let phys = self.base_phys + (self.used_pages as u64) * PAGE_4K;
        self.used_pages += 1;
        unsafe {
            ptr::write_bytes(phys as *mut u8, 0, PAGE_4K as usize);
        }
        Some(phys as *mut PageTable)
    }

    fn ensure_next_table(&mut self, parent: *mut PageTable, idx: usize) -> Option<*mut PageTable> {
        let cur = unsafe { (*parent).entries[idx] };
        if (cur & PTE_PRESENT) != 0 && (cur & PTE_HUGE) == 0 {
            return Some((cur & ADDR_MASK) as *mut PageTable);
        }
        let child = self.alloc_table()?;
        unsafe {
            (*parent).entries[idx] = (child as u64) | FLAGS_TABLE;
        }
        Some(child)
    }

    pub fn map_2m(&mut self, pml4: *mut PageTable, phys_2m: u64, flags_2m: u64) -> bool {
        let p4 = ((phys_2m >> 39) & 0x1FF) as usize;
        let p3 = ((phys_2m >> 30) & 0x1FF) as usize;
        let p2 = ((phys_2m >> 21) & 0x1FF) as usize;
        let Some(pdpt) = self.ensure_next_table(pml4, p4) else {
            return false;
        };
        let Some(pd) = self.ensure_next_table(pdpt, p3) else {
            return false;
        };
        unsafe {
            (*pd).entries[p2] = (phys_2m & !(PAGE_2M - 1)) | flags_2m;
        }
        true
    }

    pub fn map_range_2m(
        &mut self,
        pml4: *mut PageTable,
        phys_start: u64,
        size_bytes: u64,
        flags_2m: u64,
    ) -> bool {
        if size_bytes == 0 {
            return true;
        }
        let start = phys_start & !(PAGE_2M - 1);
        let end = (phys_start.saturating_add(size_bytes) + (PAGE_2M - 1)) & !(PAGE_2M - 1);
        let mut cur = start;
        while cur < end {
            if !self.map_2m(pml4, cur, flags_2m) {
                return false;
            }
            cur += PAGE_2M;
        }
        true
    }

    /// Split the `2 MiB` block containing `guard_4k_addr` into `512 × 4 KiB` PTEs using
    /// `base_flags_4k` and unmap (`0`) the exact `4 KiB` guard page.
    pub fn split_2m_and_unmap_4k(
        &mut self,
        pml4: *mut PageTable,
        guard_4k_addr: u64,
        base_flags_4k: u64,
    ) -> bool {
        let block_base = guard_4k_addr & !(PAGE_2M - 1);
        let p4 = ((block_base >> 39) & 0x1FF) as usize;
        let p3 = ((block_base >> 30) & 0x1FF) as usize;
        let p2 = ((block_base >> 21) & 0x1FF) as usize;
        let p1_guard = ((guard_4k_addr >> 12) & 0x1FF) as usize;

        let Some(pdpt) = self.ensure_next_table(pml4, p4) else {
            return false;
        };
        let Some(pd) = self.ensure_next_table(pdpt, p3) else {
            return false;
        };
        let Some(pt) = self.alloc_table() else {
            return false;
        };
        unsafe {
            for i in 0..512usize {
                if i == p1_guard {
                    (*pt).entries[i] = 0;
                } else {
                    (*pt).entries[i] = (block_base + (i as u64) * PAGE_4K) | base_flags_4k;
                }
            }
            (*pd).entries[p2] = (pt as u64) | FLAGS_TABLE;
        }
        true
    }
}

#[derive(Clone, Copy)]
pub struct ExtraMmioRange {
    pub phys_base: u64,
    pub size_bytes: u64,
    pub write_back: bool,
}

#[derive(Clone, Copy)]
pub struct PagingIdtReport {
    pub cr3_phys: u64,
    pub pt_pages_used: usize,
    pub de_recovered: bool,
    pub ud_recovered: bool,
    pub pf_recovered: bool,
    pub high_ram_canary_ok: bool,
}

impl PagingIdtReport {
    pub fn traps_caught(&self) -> u32 {
        (self.de_recovered as u32) + (self.ud_recovered as u32) + (self.pf_recovered as u32)
    }
}

// ============================================================================
// 64-bit GDT (`0x08` CS / `0x10` DS, plus `0x30` DS / `0x38` CS EDK2 compat) + 256-entry IDT
// ============================================================================

#[repr(C, align(16))]
struct GdtTable([u64; 8]);

static GDT64: GdtTable = GdtTable([
    0x0000_0000_0000_0000, // 0x00: null
    0x00AF_9A00_0000_FFFF, // 0x08: 64-bit kernel code (L=1, P=1, DPL=0, RX)
    0x00CF_9200_0000_FFFF, // 0x10: 64-bit kernel data (P=1, DPL=0, RW)
    0x0000_0000_0000_0000, // 0x18: reserved
    0x0000_0000_0000_0000, // 0x20: reserved
    0x0000_0000_0000_0000, // 0x28: reserved
    0x00CF_9200_0000_FFFF, // 0x30: EDK2-compat data
    0x00AF_9A00_0000_FFFF, // 0x38: EDK2-compat 64-bit code
]);

#[repr(C, packed)]
struct DescriptorPtr {
    limit: u16,
    base: u64,
}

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
            selector: 0x08,
            ist: 0,
            type_attr: 0x8E, // Present, DPL=0, 64-bit Interrupt Gate
            offset_mid: ((handler >> 16) & 0xFFFF) as u16,
            offset_high: ((handler >> 32) & 0xFFFF_FFFF) as u32,
            zero: 0,
        }
    }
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
pub static EFI_FAULT_RESUME_RIP: AtomicU64 = AtomicU64::new(0);
pub static EFI_TRAPS_CAUGHT: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" {
    fn efi_isr_de();
    fn efi_isr_ud();
    fn efi_isr_gp();
    fn efi_isr_pf();
    fn efi_isr_unknown();
}

global_asm!(
    r#"
    .section .text

    .global efi_isr_de
efi_isr_de:
    push 0
    push 0
    jmp efi_isr_common

    .global efi_isr_ud
efi_isr_ud:
    push 0
    push 6
    jmp efi_isr_common

    .global efi_isr_gp
efi_isr_gp:
    push 13
    jmp efi_isr_common

    .global efi_isr_pf
efi_isr_pf:
    push 14
    jmp efi_isr_common

    .global efi_isr_unknown
efi_isr_unknown:
    push 0
    push 255
    jmp efi_isr_common

efi_isr_common:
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

    # System V / Win64 neutral: pass TrapFrame* in rcx (Win64 arg0 on x86_64-unknown-uefi!)
    # AND allocate 32-byte Win64 home space with 16-byte stack alignment prior to call.
    mov rcx, rsp
    mov rbp, rsp
    and rsp, -16
    sub rsp, 32
    call efi_trap_dispatch
    mov rsp, rbp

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
extern "efiapi" fn efi_trap_dispatch(frame: &mut TrapFrame) {
    let cr2: u64;
    unsafe {
        asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack));
    }
    let resume = EFI_FAULT_RESUME_RIP.swap(0, Ordering::SeqCst);
    let recovered = resume != 0;
    EFI_TRAPS_CAUGHT.fetch_add(1, Ordering::SeqCst);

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
        // V70: an unrecovered trap escalates to the bounded-reset ladder
        // instead of halting forever (gate B2.2). The ladder drains the
        // UART, pulses the 8042, and ends in a terminal triple fault, so
        // the machine always resets.
        crate::bounded_reset::bounded_reset("unrecovered_trap")
    }
}

fn load_gdt_and_idt() {
    unsafe {
        let gdt_desc = DescriptorPtr {
            limit: (core::mem::size_of::<GdtTable>() - 1) as u16,
            base: ptr::addr_of!(GDT64) as u64,
        };
        asm!(
            "lgdt [{desc}]",
            "push 0x08",
            "lea {tmp}, [rip + 2f]",
            "push {tmp}",
            "retfq",
            "2:",
            "mov ax, 0x10",
            "mov ds, ax",
            "mov es, ax",
            "mov ss, ax",
            desc = in(reg) &gdt_desc,
            tmp = lateout(reg) _,
            out("ax") _,
        );

        let table = ptr::addr_of_mut!(IDT);
        let default_gate = IdtEntry::interrupt_gate(efi_isr_unknown as *const () as u64);
        for entry in (*table).iter_mut() {
            *entry = default_gate;
        }
        (*table)[0] = IdtEntry::interrupt_gate(efi_isr_de as *const () as u64);
        (*table)[6] = IdtEntry::interrupt_gate(efi_isr_ud as *const () as u64);
        (*table)[13] = IdtEntry::interrupt_gate(efi_isr_gp as *const () as u64);
        (*table)[14] = IdtEntry::interrupt_gate(efi_isr_pf as *const () as u64);

        let idt_desc = DescriptorPtr {
            limit: (core::mem::size_of::<[IdtEntry; 256]>() - 1) as u16,
            base: table as u64,
        };
        asm!("lidt [{}]", in(reg) &idt_desc, options(readonly, nostack, preserves_flags));
    }
}

/// Build and install Askel's 4-level 64-bit identity page table (`CR3`), GDT, and 256-entry IDT,
/// then execute the `3/3` `#DE`/`#UD`/`#PF` (`0xDEAD_0000`) trap recovery self-tests and `> 4 GiB`
/// RAM canary probe.
pub fn install_paging_idt_and_selftest(
    pool_phys: u64,
    pool_pages: usize,
    max_ram_end: u64,
    high_ram_probe_addr: u64,
    extra_ranges: &[ExtraMmioRange],
) -> Result<PagingIdtReport, &'static str> {
    unsafe {
        asm!("cli", options(nomem, nostack));
    }

    let mut pool = PageTablePool::new(pool_phys, pool_pages);
    let pml4 = pool.alloc_table().ok_or("pt_pool_exhausted_pml4")?;

    // 1. Map 0 .. 2 GiB as WB RAM, 2 GiB .. 4 GiB as UC MMIO/pflash/PCI-hole (overriding RAM chunks
    //    only where extra_ranges / RAM require), and 4 GiB .. max_ram_end as WB RAM.
    if !pool.map_range_2m(pml4, 0, 0x8000_0000, FLAGS_WB_2M) {
        return Err("pt_pool_exhausted_low2g");
    }
    // Map 2 GiB .. 4 GiB as WB first if max_ram_end > 2 GiB? Wait: in Q35/x86, low RAM tops out at
    // 2 GiB or 2.75 GiB (0x8000_0000 or 0xB000_0000) while 0xC000_0000..0x1_0000_0000 is PCI MMIO +
    // IOAPIC + LAPIC + pflash! Mapping 0..0xC000_0000 as WB and 0xC000_0000..0x1_0000_0000 as UC
    // covers up to 3 GiB low RAM (Q35 places 2..2.8 GiB UEFI code/stack right below 0xC000_0000!)
    // while keeping 0xC000_0000..0x1_0000_0000 MMIO & OVMF pflash uncacheable.
    if !pool.map_range_2m(pml4, 0x8000_0000, 0x4000_0000, FLAGS_WB_2M) {
        return Err("pt_pool_exhausted_mid1g");
    }
    if !pool.map_range_2m(pml4, 0xC000_0000, 0x4000_0000, FLAGS_UC_2M) {
        return Err("pt_pool_exhausted_mmio1g");
    }
    if max_ram_end > 0x1_0000_0000 {
        let high_bytes = max_ram_end - 0x1_0000_0000;
        if !pool.map_range_2m(pml4, 0x1_0000_0000, high_bytes, FLAGS_WB_2M) {
            return Err("pt_pool_exhausted_high_ram");
        }
    }

    // 2. Apply explicit MMIO/GOP/ECAM/GB202-BAR ranges (both < 4 GiB such as GOP @ 0x8000_0000 and > 4 GiB 64-bit BAR1).
    for r in extra_ranges {
        if r.phys_base == 0 || r.size_bytes == 0 {
            continue;
        }
        let flags = if r.write_back {
            FLAGS_WB_2M
        } else {
            FLAGS_UC_2M
        };
        if !pool.map_range_2m(pml4, r.phys_base, r.size_bytes, flags) {
            return Err("pt_pool_exhausted_extra_mmio");
        }
    }

    // 3. Unmap exact 4 KiB guard pages at 0x0000_0000 and 0xDEAD_0000 for null & #PF trap proof.
    if !pool.split_2m_and_unmap_4k(pml4, 0x0000_0000, FLAGS_WB_4K) {
        return Err("pt_pool_exhausted_guard0");
    }
    if !pool.split_2m_and_unmap_4k(pml4, 0xDEAD_0000, FLAGS_UC_4K) {
        return Err("pt_pool_exhausted_guard_dead");
    }

    // 4. Switch CR3 to our newly built 4-level PML4, then install GDT (`0x08`/`0x10`) and 256-entry IDT.
    let cr3_phys = pml4 as u64;
    unsafe {
        // Clear CR0.WP temporarily NOT needed because all mapped pages carry PTE_WRITABLE,
        // and OVMF leaves EFER.LMA=1. Write CR3 directly to switch address space + flush TLB.
        asm!("mov cr3, {}", in(reg) cr3_phys, options(nostack));
    }
    load_gdt_and_idt();

    // 5. Run 3/3 fault-injection recovery self-tests (#DE, #UD, #PF on 0xDEAD_0000).
    let c0 = EFI_TRAPS_CAUGHT.load(Ordering::SeqCst);
    unsafe {
        asm!(
            "lea r10, [rip + 2f]",
            "mov [rip + EFI_FAULT_RESUME_RIP], r10",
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
    let c1 = EFI_TRAPS_CAUGHT.load(Ordering::SeqCst);

    unsafe {
        asm!(
            "lea r10, [rip + 2f]",
            "mov [rip + EFI_FAULT_RESUME_RIP], r10",
            "ud2",
            "2:",
            out("r10") _,
            options(nostack)
        );
    }
    let c2 = EFI_TRAPS_CAUGHT.load(Ordering::SeqCst);

    unsafe {
        asm!(
            "lea r10, [rip + 2f]",
            "mov [rip + EFI_FAULT_RESUME_RIP], r10",
            "mov rax, 0xdead0000",
            "mov rax, [rax]",
            "2:",
            out("rax") _,
            out("r10") _,
            options(nostack)
        );
    }
    let c3 = EFI_TRAPS_CAUGHT.load(Ordering::SeqCst);

    // 6. Verify > 4 GiB physical RAM read/write canary if guest RAM crosses 4 GiB.
    let high_ram_canary_ok = if high_ram_probe_addr >= 0x1_0000_0000 {
        let p = high_ram_probe_addr as *mut u64;
        const CANARY: u64 = 0xA5CE_1EF1_64B1_7000;
        unsafe {
            let orig = ptr::read_volatile(p);
            ptr::write_volatile(p, CANARY);
            let rb = ptr::read_volatile(p);
            ptr::write_volatile(p, orig);
            rb == CANARY
        }
    } else {
        false
    };

    Ok(PagingIdtReport {
        cr3_phys,
        pt_pages_used: pool.used_pages(),
        de_recovered: c1 == c0 + 1,
        ud_recovered: c2 == c1 + 1,
        pf_recovered: c3 == c2 + 1,
        high_ram_canary_ok,
    })
}
