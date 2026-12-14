// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

#![no_std]
#![no_main]

mod acpi_mcfg;
mod bounded_reset;
mod gb202_boot;
mod gop_console;
mod paging_idt;
mod serial;
mod uefi;

use core::arch::asm;
use core::fmt::Write;
use core::panic::PanicInfo;
use core::ptr;
use core::sync::atomic::Ordering;

use acpi_mcfg::scan_pcie_ecam;
use gb202_boot::{
    prepare_target_gb202_bars, run_gb202_on_efi, BootConfig, FaultMode, Gb202EfiOutcome,
    BAR1_WORKING_WINDOW_BYTES, DMA_ARENA_CAPACITY_BYTES,
};
use gop_console::{gop_log_fmt, GopConsole};
use paging_idt::{install_paging_idt_and_selftest, ExtraMmioRange};
use serial::rdtsc;
use uefi::{
    capture_map_and_exit_boot_services, find_acpi_rsdp, query_gop, read_esp_file_pages,
    write_nvram_receipt, EfiHandle, EfiStatus, EfiSystemTable, ALLOCATE_ANY_PAGES, EFI_LOADER_DATA,
    EFI_SUCCESS,
};

const PT_POOL_PAGES: usize = 256; // 1 MiB page-table pool (covers > 256 GiB RAM + 64-bit BAR apertures)

struct FixedJsonBuf {
    buf: [u8; 2048],
    len: usize,
}

impl FixedJsonBuf {
    const fn new() -> Self {
        Self {
            buf: [0; 2048],
            len: 0,
        }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(self.as_bytes()).unwrap_or("{}")
    }
}

impl Write for FixedJsonBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for &b in s.as_bytes() {
            if self.len < self.buf.len() {
                self.buf[self.len] = b;
                self.len += 1;
            }
        }
        Ok(())
    }
}

#[unsafe(export_name = "efi_main")]
pub extern "efiapi" fn efi_main(
    image_handle: EfiHandle,
    system_table_ptr: *mut EfiSystemTable,
) -> EfiStatus {
    serial::init();
    serial::write_byte(b'\n');
    serial_println!("{{\"event\":\"efi_entry\"}}");

    if system_table_ptr.is_null() {
        serial_println!("{{\"event\":\"efi_fatal\",\"reason\":\"null_system_table\"}}");
        return 1;
    }
    let st = unsafe { &*system_table_ptr };
    if st.boot_services.is_null() {
        serial_println!("{{\"event\":\"efi_fatal\",\"reason\":\"null_boot_services\"}}");
        return 1;
    }
    if st.runtime_services.is_null() {
        serial_println!("{{\"event\":\"efi_fatal\",\"reason\":\"null_runtime_services\"}}");
        return 1;
    }
    let bs = unsafe { &*st.boot_services };
    let rt_ptr = st.runtime_services;

    // Set a bounded 120 s UEFI hardware watchdog during pre-ExitBootServices setup so a pre-boot
    // stall on real hardware always resets back to default OS rather than hanging forever.
    let _ = (bs.set_watchdog_timer)(120, 0xA5CE1, 0, ptr::null());

    // 1. Calibrate host TSC frequency against UEFI BootServices->Stall(10_000 us = 10 ms).
    let t0 = rdtsc();
    let _ = (bs.stall)(10_000);
    let dt = rdtsc().saturating_sub(t0);
    let tsc_per_us = (dt / 10_000).clamp(500, 10_000);
    let tsc_mhz = tsc_per_us;
    // Publish the calibration to the V70 bounded-reset ladder so its
    // bounded waits stay accurate no matter which fault path fires.
    bounded_reset::TSC_PER_US.store(tsc_per_us, Ordering::Relaxed);

    // 2. Initialize UEFI GOP linear framebuffer console (zero serial cable required on real monitors).
    let gop_info = query_gop(bs);
    let mut gop = gop_info.map(GopConsole::init);

    if let Some(gi) = gop_info {
        gop_log_fmt(
            &mut gop,
            0x7E,
            0xE7,
            0x87,
            format_args!(
                "[GOP ] {}x{} stride={} fmt={} fb=0x{:x} ({} KiB)",
                gi.width,
                gi.height,
                gi.stride_pixels,
                gi.pixel_format,
                gi.phys_base,
                gi.size_bytes / 1024
            ),
        );
    }

    // 3. Load optional `\EFI\askel\boot.cfg` and `\EFI\askel\gb202-fw-bundle.bin` via SimpleFileSystem.
    let boot_cfg_file = read_esp_file_pages(image_handle, bs, "\\EFI\\askel\\boot.cfg");
    let cfg = match boot_cfg_file {
        Some((p, n)) => {
            let s = unsafe { core::slice::from_raw_parts(p as *const u8, n) };
            BootConfig::parse_bytes(s)
        }
        None => BootConfig::default_safe(),
    };

    let fw_bundle = read_esp_file_pages(image_handle, bs, "\\EFI\\askel\\gb202-fw-bundle.bin")
        .or_else(|| read_esp_file_pages(image_handle, bs, "\\gb202-fw-bundle.bin"));
    let bundle_bytes = fw_bundle.map(|(_, n)| n).unwrap_or(0);

    gop_log_fmt(
        &mut gop,
        0xA5,
        0xD6,
        0xFF,
        format_args!(
            "[ESP ] boot.cfg={} B | gb202-fw-bundle.bin={} B | tsc={} MHz",
            boot_cfg_file.map(|(_, n)| n).unwrap_or(0),
            bundle_bytes,
            tsc_mhz
        ),
    );

    // 4. Discover ACPI RSDP -> XSDT/RSDT -> MCFG and enumerate PCIe 0..=255 via ECAM read-only.
    let rsdp_phys = find_acpi_rsdp(st).unwrap_or(0);
    let gop_fb_base = gop_info.map(|g| g.phys_base).unwrap_or(0);
    let pcie = scan_pcie_ecam(rsdp_phys, gop_fb_base, cfg.protect_bdf, cfg.target_bdf);
    let ecam0 = if pcie.segment_count > 0 {
        pcie.segments[0].ecam_base
    } else {
        0
    };

    let protected_displays = pcie
        .display_devices
        .iter()
        .flatten()
        .filter(|d| d.protected_display)
        .count();

    gop_log_fmt(
        &mut gop,
        0xA5,
        0xD6,
        0xFF,
        format_args!(
            "[MCFG] segs={} ecam0=0x{:x} funcs={} displays={} (protected={}) gb202={}",
            pcie.segment_count,
            ecam0,
            pcie.total_functions,
            pcie.display_count,
            protected_displays,
            pcie.gb202_count
        ),
    );
    for d in pcie.display_devices.iter().flatten() {
        gop_log_fmt(
            &mut gop,
            0xD2,
            0xA8,
            0xFF,
            format_args!(
                "       VGA {} [{:04x}:{:04x}] bar0=0x{:x} protected={}",
                d.bdf, d.vendor_id, d.device_id, d.bar0_readonly, d.protected_display
            ),
        );
    }

    // 5. Pre-allocate page-table pool (`PT_POOL_PAGES`), memory-map scratch buffer (`16` pages = `64 KiB`),
    //    and optional `64 MiB` contiguous `DmaArena` (when a non-display target GB202 + fw bundle exist)
    //    prior to calling `ExitBootServices()`.
    let mut pt_pool_phys: u64 = 0;
    if (bs.allocate_pages)(
        ALLOCATE_ANY_PAGES,
        EFI_LOADER_DATA,
        PT_POOL_PAGES,
        &mut pt_pool_phys,
    ) != EFI_SUCCESS
        || pt_pool_phys == 0
    {
        serial_println!("{{\"event\":\"efi_fatal\",\"reason\":\"alloc_pt_pool\"}}");
        return 1;
    }

    let mut mmap_buf_phys: u64 = 0;
    const MMAP_BUF_PAGES: usize = 16;
    if (bs.allocate_pages)(
        ALLOCATE_ANY_PAGES,
        EFI_LOADER_DATA,
        MMAP_BUF_PAGES,
        &mut mmap_buf_phys,
    ) != EFI_SUCCESS
        || mmap_buf_phys == 0
    {
        serial_println!("{{\"event\":\"efi_fatal\",\"reason\":\"alloc_mmap_buf\"}}");
        return 1;
    }

    let mut dma_arena_phys: Option<u64> = None;
    if pcie.target_gb202.is_some() && fw_bundle.is_some() {
        let mut a_phys: u64 = 0;
        let pages = DMA_ARENA_CAPACITY_BYTES / 4096;
        if (bs.allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut a_phys)
            == EFI_SUCCESS
            && a_phys != 0
        {
            dma_arena_phys = Some(a_phys);
        }
    }

    // Size target GB202 BARs (if an unprotected target compute GB202 was found) right before CR3 build
    // so its 64-bit BAR0/BAR1/BAR3 physical apertures are mapped in our new page table.
    let target_sized = pcie.target_gb202.and_then(|dev| {
        let seg = &pcie.segments[dev.seg_idx];
        prepare_target_gb202_bars(seg, &dev).map(|bars| (dev, *seg, bars))
    });

    // 6. Capture final UEFI memory map and call `ExitBootServices()`.
    let mmap_slice =
        unsafe { core::slice::from_raw_parts_mut(mmap_buf_phys as *mut u8, MMAP_BUF_PAGES * 4096) };
    let mem_summary = match capture_map_and_exit_boot_services(image_handle, bs, mmap_slice) {
        Ok(s) => s,
        Err(code) => {
            serial_println!(
                "{{\"event\":\"efi_fatal\",\"reason\":\"exit_boot_services\",\"status\":\"0x{:x}\"}}",
                code
            );
            return code;
        }
    };

    // ==== ZERO UEFI BOOT SERVICES BEYOND THIS POINT ====

    let mut extra_ranges = [ExtraMmioRange {
        phys_base: 0,
        size_bytes: 0,
        write_back: false,
    }; 12];
    let mut n_extra = 0usize;
    if let Some(gi) = gop_info {
        extra_ranges[n_extra] = ExtraMmioRange {
            phys_base: gi.phys_base,
            size_bytes: gi.size_bytes as u64,
            write_back: false,
        };
        n_extra += 1;
    }
    for i in 0..pcie.segment_count {
        if n_extra < extra_ranges.len() {
            extra_ranges[n_extra] = ExtraMmioRange {
                phys_base: pcie.segments[i].ecam_base,
                size_bytes: pcie.segments[i].ecam_span_bytes(),
                write_back: false,
            };
            n_extra += 1;
        }
    }
    if let Some((_, _, bars)) = target_sized {
        for (base, sz) in [
            (bars.bar0_phys, bars.bar0_size),
            (
                bars.bar1_phys,
                bars.bar1_size.min(BAR1_WORKING_WINDOW_BYTES),
            ),
            (bars.bar3_phys, bars.bar3_size),
        ] {
            if base != 0 && sz != 0 && n_extra < extra_ranges.len() {
                extra_ranges[n_extra] = ExtraMmioRange {
                    phys_base: base,
                    size_bytes: sz,
                    write_back: false,
                };
                n_extra += 1;
            }
        }
    }

    // 7. Install Askel 64-bit 4-level CR3 page tables, GDT, 256-entry IDT, and run 3/3 trap self-tests!
    let pt_idt = match install_paging_idt_and_selftest(
        pt_pool_phys,
        PT_POOL_PAGES,
        mem_summary.max_ram_end,
        mem_summary.high_ram_probe_addr,
        &extra_ranges[..n_extra],
    ) {
        Ok(r) => r,
        Err(reason) => {
            serial_println!("{{\"event\":\"efi_fatal\",\"reason\":\"{}\"}}", reason);
            // V70: post-EBS fatals escalate to the bounded-reset ladder
            // instead of halting forever (gate B2.2).
            bounded_reset::bounded_reset("post_ebs_fatal");
        }
    };

    gop_log_fmt(
        &mut gop,
        0x7E,
        0xE7,
        0x87,
        format_args!(
            "[EBS ] ExitBootServices OK | descs={} | max_ram=0x{:x} ({} MiB)",
            mem_summary.descriptor_count,
            mem_summary.max_ram_end,
            mem_summary.total_ram_bytes / (1024 * 1024)
        ),
    );
    gop_log_fmt(
        &mut gop,
        0x7E,
        0xE7,
        0x87,
        format_args!(
            "[IDT ] CR3=0x{:x} ({} pt_pages) | traps={}/3 (#DE={} #UD={} #PF={}) | >4G_ram={}",
            pt_idt.cr3_phys,
            pt_idt.pt_pages_used,
            pt_idt.traps_caught(),
            pt_idt.de_recovered,
            pt_idt.ud_recovered,
            pt_idt.pf_recovered,
            pt_idt.high_ram_canary_ok
        ),
    );

    // 7b. V70 fault injection for the bounded-reset gate: `fault=panic|trap`
    // in `boot.cfg`. Runs after the IDT self-test and before the receipt
    // write, so an injected run never persists an `AskelReceipt` and the
    // receipt schema stays untouched. Production configs carry no `fault`
    // key (and unknown keys are ignored), so normal boots are unaffected.
    match cfg.fault {
        FaultMode::Panic => {
            panic!("injected fault=panic (V70 bounded-reset gate)");
        }
        FaultMode::Trap => {
            // `EFI_FAULT_RESUME_RIP` is 0 after the self-test, so this
            // `#UD` takes the unrecovered branch in `efi_trap_dispatch`
            // and escalates to the bounded-reset ladder.
            unsafe { asm!("ud2", options(nostack)) };
            // Unreachable: `#UD` does not return. The halt is a net in
            // case firmware emulates the instruction instead of trapping.
            halt_forever();
        }
        FaultMode::None => {}
    }

    // 8. If an isolated target Blackwell GB202 compute GPU is present, run bare-metal bring-up!
    let gb202_out = match target_sized {
        Some((dev, seg, bars)) => {
            gop_log_fmt(
                &mut gop,
                0xFF,
                0xDF,
                0x5D,
                format_args!(
                    "[GPU ] Target GB202 {} bar0=0x{:x} bar1=0x{:x} ({} MiB, rebar={} MiB)",
                    dev.bdf,
                    bars.bar0_phys,
                    bars.bar1_phys,
                    bars.bar1_size / (1024 * 1024),
                    dev.rebar_bar1_bytes / (1024 * 1024)
                ),
            );
            let res =
                run_gb202_on_efi(&seg, &dev, &bars, tsc_per_us, fw_bundle, dma_arena_phys);
            gop_log_fmt(
                &mut gop,
                0x7E,
                0xE7,
                0x87,
                format_args!(
                    "[GSP ] boot42=0x{:08x} gsp={} v6={} v31={} aer={}/{} ({})",
                    res.nv_pmc_boot_42,
                    res.gsp_init_done,
                    res.stage_b_passed,
                    res.stage_d_v31_passed,
                    res.aer_uncorr_delta,
                    res.aer_corr_delta,
                    res.status_tag
                ),
            );
            res
        }
        None => Gb202EfiOutcome::skipped(if pcie.gb202_count > 0 {
            "all_gb202_display_protected"
        } else {
            "no_gb202_present"
        }),
    };

    let gate_ok = pt_idt.traps_caught() == 3
        && pcie.segment_count >= 1
        && (!cfg.require_gpu || gb202_out.attempted)
        && (!cfg.require_v31 || gb202_out.stage_d_v31_passed);

    let gop_glyphs_before_nvram = gop.as_ref().map(|c| c.glyphs_drawn).unwrap_or(0);
    let (gop_w, gop_h) = gop_info.map(|g| (g.width, g.height)).unwrap_or((0, 0));

    // 9. Format compact JSON receipt (`<= 1.5 KiB`) and persist into UEFI NVRAM `AskelReceipt`!
    let rt = unsafe { &*rt_ptr };
    let mut jbuf = FixedJsonBuf::new();
    let _ = write!(
        &mut jbuf,
        "{{\"schema\":\"askel.efi.receipt.v1\",\"status\":\"{}\",\"tsc_mhz\":{},\"gop_width\":{},\"gop_height\":{},\"gop_fb_base\":\"0x{:x}\",\"gop_glyphs\":{},\"bundle_bytes\":{},\"mcfg_segments\":{},\"mcfg_ecam0\":\"0x{:x}\",\"pcie_functions\":{},\"display_gpus\":{},\"protected_displays\":{},\"gb202_count\":{},\"exit_boot_services\":true,\"mem_descriptors\":{},\"max_phys_end\":\"0x{:x}\",\"max_ram_end\":\"0x{:x}\",\"total_ram_mib\":{},\"high_ram_canary_ok\":{},\"cr3_phys\":\"0x{:x}\",\"pt_pages_used\":{},\"traps_caught\":{},\"idt_de\":{},\"idt_ud\":{},\"idt_pf\":{},\"gb202_attempted\":{},\"gb202_boot42\":\"0x{:08x}\",\"gb202_vram_mib\":{},\"gb202_gsp_init_done\":{},\"gb202_stage_b\":{},\"gb202_stage_c\":{},\"gb202_stage_d_v31\":{},\"gb202_cow_fork_ns\":{},\"gb202_cow_rollback_ns\":{},\"gb202_aer_uncorr\":{},\"gb202_aer_corr\":{},\"gb202_status\":\"{}\"}}",
        if gate_ok { "PASS" } else { "FAIL" },
        tsc_mhz,
        gop_w,
        gop_h,
        gop_fb_base,
        gop_glyphs_before_nvram,
        bundle_bytes,
        pcie.segment_count,
        ecam0,
        pcie.total_functions,
        pcie.display_count,
        protected_displays,
        pcie.gb202_count,
        mem_summary.descriptor_count,
        mem_summary.max_phys_end,
        mem_summary.max_ram_end,
        mem_summary.total_ram_bytes / (1024 * 1024),
        pt_idt.high_ram_canary_ok,
        pt_idt.cr3_phys,
        pt_idt.pt_pages_used,
        pt_idt.traps_caught(),
        pt_idt.de_recovered,
        pt_idt.ud_recovered,
        pt_idt.pf_recovered,
        gb202_out.attempted,
        gb202_out.nv_pmc_boot_42,
        gb202_out.vram_bytes / (1024 * 1024),
        gb202_out.gsp_init_done,
        gb202_out.stage_b_passed,
        gb202_out.stage_c_passed,
        gb202_out.stage_d_v31_passed,
        gb202_out.cow_fork_ns,
        gb202_out.cow_rollback_ns,
        gb202_out.aer_uncorr_delta,
        gb202_out.aer_corr_delta,
        gb202_out.status_tag
    );

    let nvram_ok = match write_nvram_receipt(rt, jbuf.as_bytes()) {
        Ok(()) => true,
        Err(status) => {
            serial_println!(
                "{{\"event\":\"efi_nvram_error\",\"status\":\"0x{:x}\"}}",
                status
            );
            false
        }
    };

    gop_log_fmt(
        &mut gop,
        if gate_ok && nvram_ok { 0x2E } else { 0xFF },
        if gate_ok && nvram_ok { 0xCC } else { 0x6B },
        if gate_ok && nvram_ok { 0x71 } else { 0x6B },
        format_args!(
            "[DONE] status={} | nvram_receipt={} ({} B) -> ResetSystem({})",
            if gate_ok { "PASS" } else { "FAIL" },
            nvram_ok,
            jbuf.as_bytes().len(),
            cfg.reset_type
        ),
    );

    serial_println!(
        "ASKEL_EFI_RECEIPT nvram_ok={} {}",
        nvram_ok,
        jbuf.as_str()
    );

    // 10. Clean UEFI RuntimeServices ResetSystem (`EfiResetShutdown` by default, `EfiResetCold` via boot.cfg).
    // Per the UEFI spec `ResetSystem` *returns* `EFI_STATUS`; if firmware
    // returns to us instead of resetting, log the status and escalate to
    // the bounded-reset ladder (V70) rather than falling off the end of
    // `efi_main`.
    let reset_status = (rt.reset_system)(cfg.reset_type, EFI_SUCCESS, 0, ptr::null());
    serial_println!(
        "{{\"event\":\"efi_reset_system_returned\",\"status\":\"0x{:x}\"}}",
        reset_status
    );
    bounded_reset::bounded_reset("reset_system_returned")
}

pub(crate) fn halt_forever() -> ! {
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    serial_println!("{{\"event\":\"efi_panic\",\"status\":\"fatal\"}}");
    serial_println!("panic: {}", info);
    // V70: a panic ends in the bounded-reset ladder, not an unbounded
    // halt, so an unattended machine always recovers by reset (B2.2).
    bounded_reset::bounded_reset("panic")
}
