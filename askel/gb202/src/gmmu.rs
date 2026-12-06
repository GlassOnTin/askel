//! Bare-metal Blackwell `GB202` 57-bit 5-level `GMMU` V3 page tables (`595.99.02`).
//!
//! Address hierarchy (`gh100/dev_mmu.h` / `kern_gmmu_fmt_gb10x.c`):
//! - `PD4`: bit  `[56]`    (2 entries × 8 B)
//! - `PD3`: bits `[55:47]` (512 entries × 8 B)
//! - `PD2`: bits `[46:38]` (512 entries × 8 B)
//! - `PD1`: bits `[37:29]` (512 entries × 8 B)
//! - `PD0`: bits `[28:21]` (256 entries × 16 B dual PDE; high qword = 4 KiB small PT)
//! - `PT`:  bits `[20:12]` (512 entries × 8 B -> 4 KiB pages)
//!
//! All page-table pages live in identity-mapped guest DMA RAM (`SYSMEM_COH`),
//! so any physical address stored in a PDE is directly dereferenceable as a
//! virtual pointer inside the Crucible kernel.

use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{fence, Ordering};

use crate::bindings_595_99_02::*;
use crate::gb202::DmaArena;
use crate::limb::LimbError;

/// Physical target aperture for a 4 KiB GMMU V3 leaf PTE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GmmuAperture {
    VidMem,
    SysMemCoh,
}

#[inline]
pub const fn encode_ver3_pde_sysmem(child_pa: u64) -> u64 {
    (child_pa & 0x000F_FFFF_FFFF_F000)
        | (NV_MMU_VER3_PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED << 3)
        | (NV_MMU_VER3_PDE_APERTURE_SYSTEM_COHERENT_MEMORY << 1)
}

#[inline]
pub const fn encode_ver3_dual_pde_small_sysmem(pt_pa: u64) -> [u64; 2] {
    let hi = (pt_pa & 0x000F_FFFF_FFFF_F000)
        | (NV_MMU_VER3_DUAL_PDE_PCF_SMALL_VALID_UNCACHED_ATS_NOT_ALLOWED << 3)
        | (NV_MMU_VER3_DUAL_PDE_APERTURE_SMALL_SYSTEM_COHERENT_MEMORY << 1);
    [0u64, hi]
}

#[inline]
pub const fn encode_ver3_pte(pa: u64, aperture: GmmuAperture, cached: bool) -> u64 {
    encode_ver3_pte_full(pa, aperture, cached, false)
}

#[inline]
pub const fn encode_ver3_pte_full(
    pa: u64,
    aperture: GmmuAperture,
    cached: bool,
    privileged: bool,
) -> u64 {
    let aper = match aperture {
        GmmuAperture::VidMem => NV_MMU_VER3_PTE_APERTURE_VIDEO_MEMORY,
        GmmuAperture::SysMemCoh => NV_MMU_VER3_PTE_APERTURE_SYSTEM_COHERENT_MEMORY,
    };
    let pcf = match (privileged, cached) {
        (false, true) => NV_MMU_VER3_PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD,
        (false, false) => NV_MMU_VER3_PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD,
        (true, true) => NV_MMU_VER3_PTE_PCF_PRIVILEGE_RW_ATOMIC_CACHED_ACD,
        (true, false) => NV_MMU_VER3_PTE_PCF_PRIVILEGE_RW_ATOMIC_UNCACHED_ACD,
    };
    (pa & 0x000F_FFFF_FFFF_F000)
        | (NV_MMU_PTE_KIND_PITCH << 8)
        | (pcf << 3)
        | (aper << 1)
        | NV_MMU_VER3_PTE_VALID_TRUE
}

#[inline]
pub const fn va_indices_57(va: u64) -> (usize, usize, usize, usize, usize, usize) {
    let pd4 = ((va >> 56) & 0x1) as usize;
    let pd3 = ((va >> 47) & 0x1FF) as usize;
    let pd2 = ((va >> 38) & 0x1FF) as usize;
    let pd1 = ((va >> 29) & 0x1FF) as usize;
    let pd0 = ((va >> 21) & 0xFF) as usize;
    let pt = ((va >> 12) & 0x1FF) as usize;
    (pd4, pd3, pd2, pd1, pd0, pt)
}

/// Externally owned Blackwell `GMMU` V3 page-directory root + 4 KiB mapper.
pub struct GmmuV3Space {
    pd4_ptr: *mut u64,
    pd4_phys: u64,
    /// Offset applied to convert physical page-table addresses back to host/guest
    /// pointers (`0` in the identity-mapped bare-metal kernel; `base_ptr - base_phys`
    /// in host unit tests).
    pa_to_va_delta: isize,
    mapped_pages: usize,
    mapped_pages_2m: usize,
    table_pages_alloc: usize,
}

impl GmmuV3Space {
    pub fn new(arena: &mut DmaArena) -> Result<Self, LimbError> {
        let (ptr, phys) = arena.alloc_pages(4096)?;
        let delta = (ptr as isize).wrapping_sub(phys as isize);
        Ok(Self {
            pd4_ptr: ptr as *mut u64,
            pd4_phys: phys,
            pa_to_va_delta: delta,
            mapped_pages: 0,
            mapped_pages_2m: 0,
            table_pages_alloc: 1,
        })
    }

    pub const fn root_phys(&self) -> u64 {
        self.pd4_phys
    }

    /// Number of top-level PD4 entries (`2` for 57-bit Blackwell GMMU V3).
    pub const fn root_num_entries(&self) -> u32 {
        2
    }

    pub const fn mapped_pages(&self) -> usize {
        self.mapped_pages
    }

    pub const fn mapped_pages_2m(&self) -> usize {
        self.mapped_pages_2m
    }

    pub const fn table_pages_alloc(&self) -> usize {
        self.table_pages_alloc
    }

    #[inline]
    fn pa_to_ptr(&self, pa: u64) -> *mut u64 {
        (pa as isize).wrapping_add(self.pa_to_va_delta) as *mut u64
    }

    fn ensure_pde_child(
        &mut self,
        arena: &mut DmaArena,
        table: *mut u64,
        idx: usize,
    ) -> Result<*mut u64, LimbError> {
        let entry = unsafe { read_volatile(table.add(idx)) };
        let aper = (entry >> 1) & 0x3;
        if aper != 0 {
            let child_pa = entry & 0x000F_FFFF_FFFF_F000;
            return Ok(self.pa_to_ptr(child_pa));
        }
        let (child_ptr, child_pa) = arena.alloc_pages(4096)?;
        self.table_pages_alloc += 1;
        unsafe {
            write_volatile(table.add(idx), encode_ver3_pde_sysmem(child_pa));
        }
        Ok(child_ptr as *mut u64)
    }

    fn ensure_dual_pde_small_pt(
        &mut self,
        arena: &mut DmaArena,
        pd0_table: *mut u64,
        idx: usize,
    ) -> Result<*mut u64, LimbError> {
        let hi_ptr = unsafe { pd0_table.add(idx * 2 + 1) };
        let hi = unsafe { read_volatile(hi_ptr) };
        let aper = (hi >> 1) & 0x3;
        if aper != 0 {
            let pt_pa = hi & 0x000F_FFFF_FFFF_F000;
            return Ok(self.pa_to_ptr(pt_pa));
        }
        let (pt_ptr, pt_pa) = arena.alloc_pages(4096)?;
        self.table_pages_alloc += 1;
        let [lo, new_hi] = encode_ver3_dual_pde_small_sysmem(pt_pa);
        unsafe {
            write_volatile(pd0_table.add(idx * 2), lo);
            write_volatile(hi_ptr, new_hi);
        }
        Ok(pt_ptr as *mut u64)
    }

    /// Map a single 4 KiB page `va -> pa`.
    pub fn map_page_4k(
        &mut self,
        arena: &mut DmaArena,
        va: u64,
        pa: u64,
        aperture: GmmuAperture,
        cached: bool,
    ) -> Result<(), LimbError> {
        self.map_page_4k_opts(arena, va, pa, aperture, cached, false)
    }

    pub fn map_page_4k_opts(
        &mut self,
        arena: &mut DmaArena,
        va: u64,
        pa: u64,
        aperture: GmmuAperture,
        cached: bool,
        privileged: bool,
    ) -> Result<(), LimbError> {
        let (i4, i3, i2, i1, i0, ipt) = va_indices_57(va);
        let pd3 = self.ensure_pde_child(arena, self.pd4_ptr, i4)?;
        let pd2 = self.ensure_pde_child(arena, pd3, i3)?;
        let pd1 = self.ensure_pde_child(arena, pd2, i2)?;
        let pd0 = self.ensure_pde_child(arena, pd1, i1)?;
        let pt = self.ensure_dual_pde_small_pt(arena, pd0, i0)?;
        unsafe {
            write_volatile(pt.add(ipt), encode_ver3_pte_full(pa, aperture, cached, privileged));
        }
        self.mapped_pages += 1;
        Ok(())
    }

    /// Map a contiguous range `[va, va + align_up_4k(len)) -> [pa, ...)`.
    pub fn map_range_4k(
        &mut self,
        arena: &mut DmaArena,
        va_start: u64,
        pa_start: u64,
        len_bytes: u64,
        aperture: GmmuAperture,
        cached: bool,
    ) -> Result<(), LimbError> {
        self.map_range_4k_opts(arena, va_start, pa_start, len_bytes, aperture, cached, false)
    }

    pub fn map_range_4k_opts(
        &mut self,
        arena: &mut DmaArena,
        va_start: u64,
        pa_start: u64,
        len_bytes: u64,
        aperture: GmmuAperture,
        cached: bool,
        privileged: bool,
    ) -> Result<(), LimbError> {
        let pages = len_bytes.div_ceil(4096);
        for p in 0..pages {
            let off = p * 4096;
            self.map_page_4k_opts(
                arena,
                va_start + off,
                pa_start + off,
                aperture,
                cached,
                privileged,
            )?;
        }
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Map a single `2 MiB`-aligned large leaf page directly in `PD0`
    /// (`NV_MMU_VER3_DUAL_PDE_IS_PTE_TRUE = 1`, `lo = Ver3PTE`, `hi = 0`).
    pub fn map_page_2m(
        &mut self,
        arena: &mut DmaArena,
        va: u64,
        pa: u64,
        aperture: GmmuAperture,
        cached: bool,
    ) -> Result<(), LimbError> {
        debug_assert!(va & 0x1F_FFFF == 0, "2 MiB VA must be 2 MiB aligned");
        debug_assert!(pa & 0x1F_FFFF == 0, "2 MiB PA must be 2 MiB aligned");
        let (i4, i3, i2, i1, i0, _ipt) = va_indices_57(va);
        let pd3 = self.ensure_pde_child(arena, self.pd4_ptr, i4)?;
        let pd2 = self.ensure_pde_child(arena, pd3, i3)?;
        let pd1 = self.ensure_pde_child(arena, pd2, i2)?;
        let pd0 = self.ensure_pde_child(arena, pd1, i1)?;
        let pte = (encode_ver3_pte(pa & !0x1F_FFFFu64, aperture, cached) & !1u64)
            | NV_MMU_VER3_DUAL_PDE_IS_PTE_TRUE;
        unsafe {
            write_volatile(pd0.add(i0 * 2), pte);
            write_volatile(pd0.add(i0 * 2 + 1), 0u64);
        }
        self.mapped_pages_2m += 1;
        Ok(())
    }

    /// Map a `2 MiB`-aligned contiguous range using Blackwell `GMMU` V3 `2 MiB` large leaf PTEs.
    pub fn map_range_2m(
        &mut self,
        arena: &mut DmaArena,
        va_start: u64,
        pa_start: u64,
        len_bytes: u64,
        aperture: GmmuAperture,
        cached: bool,
    ) -> Result<(), LimbError> {
        const PAGE_2M: u64 = 2 * 1024 * 1024;
        let pages = len_bytes.div_ceil(PAGE_2M);
        for p in 0..pages {
            let off = p * PAGE_2M;
            self.map_page_2m(arena, va_start + off, pa_start + off, aperture, cached)?;
        }
        fence(Ordering::SeqCst);
        Ok(())
    }
}
