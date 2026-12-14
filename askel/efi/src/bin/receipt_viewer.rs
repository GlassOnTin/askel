// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! `ASKEL` receipt viewer: a minimal `no_std` UEFI diagnostic that reads the
//! persistent `AskelReceipt` NVRAM variable written by `ASKEL.EFI` (step 9 of the
//! bare-metal run) and paints it onto the GOP linear framebuffer, then holds the
//! screen with no reset so the verdict can be photographed on hardware that has no
//! reachable serial console.
//!
//! It reuses the *exact* `uefi.rs` / `gop_console.rs` / `serial.rs` modules from
//! `ASKEL.EFI` via `#[path]`, so the GOP glyph path and the NVRAM variable name /
//! vendor GUID are guaranteed identical to the writer. `ASKEL.EFI` itself is not
//! touched; this is a separate `[[bin]]` in the same excluded-from-workspace crate.

#![no_std]
#![no_main]
// The viewer reuses the full ASKEL.EFI `uefi`/`serial` modules via `#[path]` but only
// calls a subset (GOP query + GetVariable); the unused remainder is intentional.
#![allow(dead_code)]

#[path = "../uefi.rs"]
mod uefi;
#[path = "../gop_console.rs"]
mod gop_console;
#[path = "../serial.rs"]
mod serial;

use core::arch::asm;
use core::panic::PanicInfo;
use core::ptr;

use gop_console::{gop_log_fmt, GopConsole};
use uefi::{
    query_gop, EfiHandle, EfiStatus, EfiSystemTable, ALLOCATE_ANY_PAGES, EFI_LOADER_DATA,
    EFI_SUCCESS, ASKEL_RECEIPT_VAR_NAME, ASKEL_RECEIPT_VENDOR_GUID,
};

/// UEFI `EFI_NOT_FOUND` in error form (bit 63 set | code 14), matching the
/// `EFI_BUFFER_TOO_SMALL` convention in `uefi.rs`. This is what OVMF and AMI
/// firmware return for a missing variable; a bare `14` would never match the
/// returned `0x800000000000000e`.
const EFI_NOT_FOUND: EfiStatus = (1usize << 63) | 14;
/// Receipt read buffer: 16 pages = 64 KiB (the receipt JSON is well under 1 KiB).
const RECEIPT_BUF_PAGES: usize = 16;

#[unsafe(export_name = "efi_main")]
pub extern "efiapi" fn efi_main(
    _image_handle: EfiHandle,
    system_table_ptr: *mut EfiSystemTable,
) -> EfiStatus {
    serial::init();

    if system_table_ptr.is_null() {
        return 1;
    }
    let st = unsafe { &*system_table_ptr };
    if st.boot_services.is_null() || st.runtime_services.is_null() {
        return 1;
    }
    let bs = unsafe { &*st.boot_services };
    let rt = unsafe { &*st.runtime_services };

    // Defensive: clear any lingering UEFI watchdog so the held screen is never reset
    // out from under the camera. Result is ignored (timeout=0 disables per UEFI spec).
    let _ = (bs.set_watchdog_timer)(0, 0, 0, ptr::null());

    let gop_info = query_gop(bs);
    let mut gop = gop_info.map(GopConsole::init);

    gop_log_fmt(
        &mut gop,
        0x2e,
        0xcc,
        0x71,
        format_args!("ASKEL RECEIPT VIEWER // NVRAM AskelReceipt"),
    );

    match gop_info {
        Some(gi) => gop_log_fmt(
            &mut gop,
            0x9a,
            0xa7,
            0xb3,
            format_args!(
                "[GOP ] {}x{} stride={} fmt={} fb=0x{:x} ({} KiB)",
                gi.width,
                gi.height,
                gi.stride_pixels,
                gi.pixel_format,
                gi.phys_base,
                gi.size_bytes / 1024
            ),
        ),
        None => gop_log_fmt(
            &mut gop,
            0xe7,
            0x4c,
            0x3c,
            format_args!("[GOP ] NO LINEAR FRAMEBUFFER (BltOnly or absent)"),
        ),
    }

    // Allocate the receipt buffer, then read the variable in a single GetVariable call.
    let mut buf_phys: u64 = 0;
    let alloc_ok = (bs.allocate_pages)(
        ALLOCATE_ANY_PAGES,
        EFI_LOADER_DATA,
        RECEIPT_BUF_PAGES,
        &mut buf_phys,
    ) == EFI_SUCCESS
        && buf_phys != 0;

    if !alloc_ok {
        gop_log_fmt(
            &mut gop,
            0xe7,
            0x4c,
            0x3c,
            format_args!("[FATAL] allocate_pages failed"),
        );
    } else {
        // Pre-ExitBootServices UEFI runs identity-mapped, so the physical address is
        // directly usable (same assumption as ASKEL.EFI's mmap buffer, main.rs:250).
        let buf = unsafe {
            core::slice::from_raw_parts_mut(buf_phys as *mut u8, RECEIPT_BUF_PAGES * 4096)
        };
        let mut data_size: usize = buf.len();
        let mut attrs: u32 = 0;
        let status = (rt.get_variable)(
            ASKEL_RECEIPT_VAR_NAME.as_ptr(),
            &ASKEL_RECEIPT_VENDOR_GUID,
            &mut attrs,
            &mut data_size,
            buf.as_mut_ptr(),
        );

        gop_log_fmt(
            &mut gop,
            0x9a,
            0xa7,
            0xb3,
            format_args!(
                "[NVRAM] GetVariable(AskelReceipt) status=0x{:x} ({} bytes)",
                status, data_size
            ),
        );

        if status == EFI_SUCCESS {
            let json = core::str::from_utf8(&buf[..data_size]).unwrap_or("<invalid utf-8>");
            match extract_status(json.as_bytes()) {
                Some(s) => {
                    let (r, g, b) = if s == "PASS" {
                        (0x2e, 0xcc, 0x71)
                    } else {
                        (0xe7, 0x4c, 0x3c)
                    };
                    gop_log_fmt(&mut gop, r, g, b, format_args!("[VERDICT] status={}", s));
                }
                None => gop_log_fmt(
                    &mut gop,
                    0xe6,
                    0xed,
                    0xf3,
                    format_args!("[VERDICT] (no status field in receipt)"),
                ),
            }
            // The receipt is one long line; wrap it into fixed-width chunks so the
            // whole JSON is readable on the panel instead of truncating at the edge.
            const CHUNK: usize = 100;
            let bytes = json.as_bytes();
            let mut off = 0;
            let mut first = true;
            while off < bytes.len() {
                let end = (off + CHUNK).min(bytes.len());
                let piece = core::str::from_utf8(&bytes[off..end]).unwrap_or("<invalid utf-8>");
                let prefix = if first { "[RECEIPT] " } else { "           " };
                first = false;
                gop_log_fmt(&mut gop, 0xe6, 0xed, 0xf3, format_args!("{}{}", prefix, piece));
                off = end;
            }
        } else if status == EFI_NOT_FOUND {
            gop_log_fmt(
                &mut gop,
                0xe7,
                0x4c,
                0x3c,
                format_args!("[RESULT] NO AskelReceipt NVRAM variable"),
            );
            gop_log_fmt(
                &mut gop,
                0xe6,
                0xed,
                0xf3,
                format_args!("ASKEL.EFI never completed a run, or the NVRAM write failed."),
            );
        } else if status == uefi::EFI_BUFFER_TOO_SMALL {
            gop_log_fmt(
                &mut gop,
                0xe7,
                0x4c,
                0x3c,
                format_args!(
                    "[RESULT] receipt larger than {} bytes (needs {})",
                    buf.len(),
                    data_size
                ),
            );
        } else {
            gop_log_fmt(
                &mut gop,
                0xe7,
                0x4c,
                0x3c,
                format_args!("[RESULT] GetVariable failed status=0x{:x}", status),
            );
        }
    }

    gop_log_fmt(
        &mut gop,
        0x2e,
        0xcc,
        0x71,
        format_args!("SCREEN HELD - POWER OFF TO EXIT"),
    );

    hold_forever()
}

/// Disable-maskable-interrupt + halt loop: holds the framebuffer on screen forever
/// (the GPU keeps scanning it out) until power is removed. The viewer holds a rendered
/// verdict on purpose (V69 design), so unlike the main `ASKEL.EFI` application, which
/// escalates panics to the V70 bounded-reset ladder, a held panel never self-resets.
fn hold_forever() -> ! {
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

/// Linear-scan extract of the `"status":"..."` value from the receipt JSON. The
/// receipt is written by ASKEL.EFI with `"status"` as the second field, so this is
/// enough for a prominent verdict without pulling in a JSON parser.
fn extract_status(json: &[u8]) -> Option<&str> {
    let needle = b"\"status\":\"";
    if json.len() < needle.len() {
        return None;
    }
    let mut i = 0;
    while i + needle.len() <= json.len() {
        if &json[i..i + needle.len()] == needle {
            let start = i + needle.len();
            let mut end = start;
            while end < json.len() && json[end] != b'"' {
                end += 1;
            }
            return core::str::from_utf8(&json[start..end]).ok();
        }
        i += 1;
    }
    None
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    crate::serial::print(format_args!("efi_panic: {}\n", info));
    hold_forever()
}