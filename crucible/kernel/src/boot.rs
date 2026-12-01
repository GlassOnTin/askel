use core::arch::{asm, global_asm};
use core::ptr;

#[repr(C, align(4096))]
pub struct PageTable {
    pub entries: [u64; 512],
}

// Placed in `.data` so `.bss` zeroing in `_start32` never clobbers them.
// `_start32` initializes PML4, PDPT, PD0 (1 GiB RAM), PD_BAR1 (zeroed, VA 0x8000_0000),
// and PD_MMIO (zeroed, VA 0xC000_0000).
#[unsafe(no_mangle)]
#[unsafe(link_section = ".data")]
pub static mut PML4: PageTable = PageTable { entries: [0; 512] };

#[unsafe(no_mangle)]
#[unsafe(link_section = ".data")]
pub static mut PDPT: PageTable = PageTable { entries: [0; 512] };

#[unsafe(no_mangle)]
#[unsafe(link_section = ".data")]
pub static mut PD0: PageTable = PageTable { entries: [0; 512] };

#[unsafe(no_mangle)]
#[unsafe(link_section = ".data")]
pub static mut PD_BAR1: PageTable = PageTable { entries: [0; 512] };

#[unsafe(no_mangle)]
#[unsafe(link_section = ".data")]
pub static mut PD_MMIO: PageTable = PageTable { entries: [0; 512] };

/// Virtual address window (`PDPT[2]`, 2 GiB .. 3 GiB) reserved for mapping a
/// working aperture of 64-bit `BAR1` (which lives above 4 GiB in Q35's 64-bit PCI hole).
pub const BAR1_WINDOW_VA: u64 = 0x8000_0000;

#[repr(C)]
pub struct HvmStartInfo {
    pub magic: u32,
    pub version: u32,
    pub flags: u32,
    pub nr_modules: u32,
    pub modlist_paddr: u64,
    pub cmdline_paddr: u64,
    pub rsdp_paddr: u64,
    pub memmap_paddr: u64,
    pub memmap_entries: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct HvmModlistEntry {
    pub paddr: u64,
    pub size: u64,
    pub cmdline_paddr: u64,
    pub reserved: u64,
}

pub const XEN_HVM_START_MAGIC_VALUE: u32 = 0x336e_c578;

/// Read the null-terminated kernel command line from PVH `hvm_start_info` (if present).
pub fn read_cmdline<'a>(start_info_ptr: u64, buf: &'a mut [u8; 128]) -> &'a str {
    if start_info_ptr == 0 || start_info_ptr >= 0x4000_0000 {
        return "";
    }
    let info = unsafe { &*(start_info_ptr as *const HvmStartInfo) };
    if info.magic != XEN_HVM_START_MAGIC_VALUE || info.cmdline_paddr == 0 {
        return "";
    }
    if info.cmdline_paddr >= 0x4000_0000 {
        return "";
    }
    let mut len = 0usize;
    let src = info.cmdline_paddr as *const u8;
    while len < buf.len() {
        let b = unsafe { ptr::read_volatile(src.add(len)) };
        if b == 0 {
            break;
        }
        buf[len] = b;
        len += 1;
    }
    core::str::from_utf8(&buf[..len]).unwrap_or("")
}

/// Read the first PVH initrd module `(paddr, size)` passed via QEMU `-initrd`.
pub fn read_initrd_module(start_info_ptr: u64) -> Option<(u64, u64)> {
    if start_info_ptr == 0 || start_info_ptr >= 0x4000_0000 {
        return None;
    }
    let info = unsafe { &*(start_info_ptr as *const HvmStartInfo) };
    if info.magic != XEN_HVM_START_MAGIC_VALUE
        || info.nr_modules == 0
        || info.modlist_paddr == 0
        || info.modlist_paddr >= 0x4000_0000
    {
        return None;
    }
    let entry = unsafe { ptr::read_volatile(info.modlist_paddr as *const HvmModlistEntry) };
    if entry.paddr == 0 || entry.size == 0 || entry.paddr.saturating_add(entry.size) > 0x4000_0000 {
        return None;
    }
    Some((entry.paddr, entry.size))
}

#[inline]
fn flush_tlb() {
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }
}

/// Map a 2 MiB-aligned MMIO range inside `[0xC000_0000, 0xFFFF_FFFF]` as uncacheable
/// (`PRESENT | WRITABLE | PWT | PCD | HUGE_PAGE`), leaving `0xDEAD_0000` unmapped.
pub fn map_mmio_2m(phys_base: u64, size: u64) -> Result<(), &'static str> {
    const MMIO_WINDOW_BASE: u64 = 0xC000_0000;
    const MMIO_WINDOW_END: u64 = 0x1_0000_0000;
    const TWO_MIB: u64 = 2 * 1024 * 1024;
    const FLAGS_MMIO_2M: u64 = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 7);

    if phys_base < MMIO_WINDOW_BASE || phys_base.saturating_add(size) > MMIO_WINDOW_END {
        return Err("mmio range outside 0xC0000000..0xFFFFFFFF window");
    }
    if (phys_base & (TWO_MIB - 1)) != 0 {
        return Err("mmio base not 2 MiB aligned");
    }

    let pages = size.div_ceil(TWO_MIB);
    let start_idx = ((phys_base - MMIO_WINDOW_BASE) / TWO_MIB) as usize;
    unsafe {
        let table = ptr::addr_of_mut!(PD_MMIO);
        for i in 0..(pages as usize) {
            let idx = start_idx + i;
            let addr = phys_base + (i as u64) * TWO_MIB;
            ptr::write_volatile(&mut (*table).entries[idx], addr | FLAGS_MMIO_2M);
        }
    }
    flush_tlb();
    Ok(())
}

/// Map a 2 MiB-aligned working aperture (up to `512 MiB`) of a 64-bit `BAR1` physical
/// range into virtual window `BAR1_WINDOW_VA` (`0x8000_0000`) as uncacheable MMIO.
pub fn map_bar1_window(bar1_phys: u64, window_bytes: u64) -> Result<u64, &'static str> {
    const TWO_MIB: u64 = 2 * 1024 * 1024;
    const MAX_WINDOW: u64 = 512 * 1024 * 1024;
    const FLAGS_MMIO_2M: u64 = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 7);

    if bar1_phys == 0 || (bar1_phys & (TWO_MIB - 1)) != 0 {
        return Err("bar1_phys not 2 MiB aligned");
    }
    let clamped = window_bytes.min(MAX_WINDOW);
    let pages = clamped.div_ceil(TWO_MIB) as usize;
    unsafe {
        let table = ptr::addr_of_mut!(PD_BAR1);
        for i in 0..pages {
            let phys = bar1_phys + (i as u64) * TWO_MIB;
            ptr::write_volatile(&mut (*table).entries[i], phys | FLAGS_MMIO_2M);
        }
    }
    flush_tlb();
    Ok(BAR1_WINDOW_VA)
}

global_asm!(
    r#"
    .section .note.Xen, "a", @note
    .align 4
    .long 4                     # namesz ("Xen\0")
    .long 4                     # descsz (u32 phys entry)
    .long 18                    # XEN_ELFNOTE_PHYS32_ENTRY
    .asciz "Xen"
    .align 4
    .long _start32

    .section .rodata
    .align 8
gdt64:
    .quad 0x0000000000000000    # 0x00: null
    .quad 0x00AF9A000000FFFF    # 0x08: 64-bit kernel code (L=1, P=1, DPL=0, RX)
    .quad 0x00AF92000000FFFF    # 0x10: 64-bit kernel data (P=1, DPL=0, RW)
gdt64_end:

gdt64_desc:
    .word gdt64_end - gdt64 - 1
    .quad gdt64

    .section .text.boot, "ax"
    .code32
    .global _start32
_start32:
    cli
    cld
    mov esi, ebx                # preserve PVH hvm_start_info pointer

    # Zero .bss (__bss_start .. __bss_end)
    mov edi, offset __bss_start
    mov ecx, offset __bss_end
    sub ecx, edi
    shr ecx, 2
    xor eax, eax
    rep stosd

    # Clear PML4, PDPT, PD0, PD_BAR1, PD_MMIO (5 * 4096 bytes)
    mov edi, offset PML4
    mov ecx, 1024
    xor eax, eax
    rep stosd
    mov edi, offset PDPT
    mov ecx, 1024
    rep stosd
    mov edi, offset PD0
    mov ecx, 1024
    rep stosd
    mov edi, offset PD_BAR1
    mov ecx, 1024
    rep stosd
    mov edi, offset PD_MMIO
    mov ecx, 1024
    rep stosd

    # PML4[0] -> PDPT (PRESENT | WRITABLE)
    mov eax, offset PDPT
    or eax, 0x03
    mov dword ptr [PML4], eax

    # PDPT[0] -> PD0 (0x0000_0000 .. 0x3FFF_FFFF, 1 GiB RAM)
    mov eax, offset PD0
    or eax, 0x03
    mov dword ptr [PDPT], eax

    # PDPT[2] -> PD_BAR1 (0x8000_0000 .. 0xBFFF_FFFF, initially unmapped)
    mov eax, offset PD_BAR1
    or eax, 0x03
    mov dword ptr [PDPT + 16], eax

    # PDPT[3] -> PD_MMIO (0xC000_0000 .. 0xFFFF_FFFF, initially unmapped)
    mov eax, offset PD_MMIO
    or eax, 0x03
    mov dword ptr [PDPT + 24], eax

    # Identity-map 0x0000_0000 .. 0x4000_0000 (1 GiB RAM) using 512 x 2 MiB huge pages
    xor ecx, ecx
.Lmap_ram:
    mov eax, ecx
    shl eax, 21                 # ecx * 2 MiB
    or eax, 0x83                # PRESENT | WRITABLE | HUGE
    mov dword ptr [PD0 + ecx * 8], eax
    mov dword ptr [PD0 + ecx * 8 + 4], 0
    inc ecx
    cmp ecx, 512
    jl .Lmap_ram

    # Enable CR4.PAE (bit 5) | OSFXSR (bit 9) | OSXMMEXCPT (bit 10)
    mov eax, cr4
    or eax, (1 << 5) | (1 << 9) | (1 << 10)
    mov cr4, eax

    # Load CR3 with PML4
    mov eax, offset PML4
    mov cr3, eax

    # Enable IA32_EFER.LME (bit 8)
    mov ecx, 0xC0000080
    rdmsr
    or eax, (1 << 8)
    wrmsr

    # Enable CR0.PG (bit 31) | WP (bit 16) | MP (bit 1) | PE (bit 0), clear EM (bit 2)
    mov eax, cr0
    and eax, ~(1 << 2)
    or eax, (1 << 31) | (1 << 16) | (1 << 1) | (1 << 0)
    mov cr0, eax

    # Load 64-bit GDT and far jump to 64-bit code segment 0x08
    lgdt [gdt64_desc]
    ljmp 0x08, offset _start64

    .code64
    .global _start64
_start64:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov fs, ax
    mov gs, ax
    mov ss, ax

    lea rsp, [rip + __stack_top]
    and rsp, -16                # 16-byte stack alignment prior to call

    mov edi, esi                # pass hvm_start_info_ptr in rdi (zero-extended)
    call kmain

.Lhalt:
    cli
    hlt
    jmp .Lhalt
"#
);
