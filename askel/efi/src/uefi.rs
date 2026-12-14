// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Minimal zero-dependency `#![no_std]` UEFI 2.x ABI bindings for `ASKEL.EFI` (`x86_64-unknown-uefi`).

use core::ffi::c_void;
use core::ptr;

pub type EfiStatus = usize;
pub type EfiHandle = *mut c_void;

pub const EFI_SUCCESS: EfiStatus = 0;
pub const EFI_BUFFER_TOO_SMALL: EfiStatus = (1usize << 63) | 5;

pub const ALLOCATE_ANY_PAGES: u32 = 0;

pub const EFI_LOADER_CODE: u32 = 1;
pub const EFI_LOADER_DATA: u32 = 2;
pub const EFI_BOOT_SERVICES_CODE: u32 = 3;
pub const EFI_BOOT_SERVICES_DATA: u32 = 4;
pub const EFI_RUNTIME_SERVICES_CODE: u32 = 5;
pub const EFI_RUNTIME_SERVICES_DATA: u32 = 6;
pub const EFI_CONVENTIONAL_MEMORY: u32 = 7;
pub const EFI_ACPI_RECLAIM_MEMORY: u32 = 9;
pub const EFI_ACPI_MEMORY_NVS: u32 = 10;

pub const EFI_VARIABLE_NON_VOLATILE: u32 = 0x0000_0001;
pub const EFI_VARIABLE_BOOTSERVICE_ACCESS: u32 = 0x0000_0002;
pub const EFI_VARIABLE_RUNTIME_ACCESS: u32 = 0x0000_0004;

pub const EFI_RESET_COLD: u32 = 0;
pub const EFI_RESET_WARM: u32 = 1;
pub const EFI_RESET_SHUTDOWN: u32 = 2;

pub const EFI_FILE_MODE_READ: u64 = 0x0000_0000_0000_0001;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct EfiGuid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const EFI_GRAPHICS_OUTPUT_PROTOCOL_GUID: EfiGuid = EfiGuid {
    data1: 0x9042_a9de,
    data2: 0x23dc,
    data3: 0x4a38,
    data4: [0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a],
};

pub const EFI_LOADED_IMAGE_PROTOCOL_GUID: EfiGuid = EfiGuid {
    data1: 0x5b1b_31a1,
    data2: 0x9562,
    data3: 0x11d2,
    data4: [0x8e, 0x3f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};

pub const EFI_SIMPLE_FILE_SYSTEM_PROTOCOL_GUID: EfiGuid = EfiGuid {
    data1: 0x964e_5b22,
    data2: 0x6459,
    data3: 0x11d2,
    data4: [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
};

pub const EFI_ACPI_20_TABLE_GUID: EfiGuid = EfiGuid {
    data1: 0x8868_e871,
    data2: 0xe4f1,
    data3: 0x11d3,
    data4: [0xbc, 0x22, 0x00, 0x80, 0xc7, 0x3c, 0x88, 0x81],
};

pub const EFI_ACPI_10_TABLE_GUID: EfiGuid = EfiGuid {
    data1: 0xeb9d_2d30,
    data2: 0x2d88,
    data3: 0x11d3,
    data4: [0x9a, 0x16, 0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d],
};

/// Persistent Askel bare-metal receipt GUID (`a5ce1ef1-2026-4b00-9a5c-e1ef10000001`).
pub const ASKEL_RECEIPT_VENDOR_GUID: EfiGuid = EfiGuid {
    data1: 0xa5ce_1ef1,
    data2: 0x2026,
    data3: 0x4b00,
    data4: [0x9a, 0x5c, 0xe1, 0xef, 0x10, 0x00, 0x00, 0x01],
};

/// UTF-16LE `L"AskelReceipt\0"` variable name.
pub const ASKEL_RECEIPT_VAR_NAME: [u16; 13] = [
    b'A' as u16,
    b's' as u16,
    b'k' as u16,
    b'e' as u16,
    b'l' as u16,
    b'R' as u16,
    b'e' as u16,
    b'c' as u16,
    b'e' as u16,
    b'i' as u16,
    b'p' as u16,
    b't' as u16,
    0,
];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EfiTableHeader {
    pub signature: u64,
    pub revision: u32,
    pub header_size: u32,
    pub crc32: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EfiConfigurationTable {
    pub vendor_guid: EfiGuid,
    pub vendor_table: *const c_void,
}

#[repr(C)]
pub struct EfiSimpleTextOutputProtocol {
    pub reset: usize,
    pub output_string: extern "efiapi" fn(this: *mut Self, string: *const u16) -> EfiStatus,
    pub test_string: usize,
    pub query_mode: usize,
    pub set_mode: usize,
    pub set_attribute: usize,
    pub clear_screen: extern "efiapi" fn(this: *mut Self) -> EfiStatus,
}

#[repr(C)]
pub struct EfiSystemTable {
    pub hdr: EfiTableHeader,
    pub firmware_vendor: *const u16,
    pub firmware_revision: u32,
    pub console_in_handle: EfiHandle,
    pub con_in: *mut c_void,
    pub console_out_handle: EfiHandle,
    pub con_out: *mut EfiSimpleTextOutputProtocol,
    pub standard_error_handle: EfiHandle,
    pub std_err: *mut EfiSimpleTextOutputProtocol,
    pub runtime_services: *mut EfiRuntimeServices,
    pub boot_services: *mut EfiBootServices,
    pub number_of_table_entries: usize,
    pub configuration_table: *const EfiConfigurationTable,
}

#[repr(C)]
pub struct EfiBootServices {
    pub hdr: EfiTableHeader,
    // Task Priority Services (2)
    pub raise_tpl: usize,
    pub restore_tpl: usize,
    // Memory Services (5)
    pub allocate_pages: extern "efiapi" fn(
        alloc_type: u32,
        mem_type: u32,
        pages: usize,
        memory: *mut u64,
    ) -> EfiStatus,
    pub free_pages: extern "efiapi" fn(memory: u64, pages: usize) -> EfiStatus,
    pub get_memory_map: extern "efiapi" fn(
        memory_map_size: *mut usize,
        memory_map: *mut u8,
        map_key: *mut usize,
        descriptor_size: *mut usize,
        descriptor_version: *mut u32,
    ) -> EfiStatus,
    pub allocate_pool:
        extern "efiapi" fn(pool_type: u32, size: usize, buffer: *mut *mut u8) -> EfiStatus,
    pub free_pool: extern "efiapi" fn(buffer: *mut u8) -> EfiStatus,
    // Event & Timer Services (6)
    pub create_event: usize,
    pub set_timer: usize,
    pub wait_for_event: usize,
    pub signal_event: usize,
    pub close_event: usize,
    pub check_event: usize,
    // Protocol Handler Services (9)
    pub install_protocol_interface: usize,
    pub reinstall_protocol_interface: usize,
    pub uninstall_protocol_interface: usize,
    pub handle_protocol: extern "efiapi" fn(
        handle: EfiHandle,
        protocol: *const EfiGuid,
        interface: *mut *mut c_void,
    ) -> EfiStatus,
    pub reserved: usize,
    pub register_protocol_notify: usize,
    pub locate_handle: usize,
    pub locate_device_path: usize,
    pub install_configuration_table: usize,
    // Image Services (5)
    pub load_image: usize,
    pub start_image: usize,
    pub exit: usize,
    pub unload_image: usize,
    pub exit_boot_services:
        extern "efiapi" fn(image_handle: EfiHandle, map_key: usize) -> EfiStatus,
    // Miscellaneous Services (3)
    pub get_next_monotonic_count: usize,
    pub stall: extern "efiapi" fn(microseconds: usize) -> EfiStatus,
    pub set_watchdog_timer: extern "efiapi" fn(
        timeout: usize,
        watchdog_code: u64,
        data_size: usize,
        watchdog_data: *const u16,
    ) -> EfiStatus,
    // DriverSupport Services (2)
    pub connect_controller: usize,
    pub disconnect_controller: usize,
    // Open and Close Protocol Services (3)
    pub open_protocol: usize,
    pub close_protocol: usize,
    pub open_protocol_information: usize,
    // Library Services (3)
    pub protocols_per_handle: usize,
    pub locate_handle_buffer: usize,
    pub locate_protocol: extern "efiapi" fn(
        protocol: *const EfiGuid,
        registration: *mut c_void,
        interface: *mut *mut c_void,
    ) -> EfiStatus,
}

#[repr(C)]
pub struct EfiRuntimeServices {
    pub hdr: EfiTableHeader,
    // Time Services (4)
    pub get_time: usize,
    pub set_time: usize,
    pub get_wakeup_time: usize,
    pub set_wakeup_time: usize,
    // Virtual Memory Services (2)
    pub set_virtual_address_map: usize,
    pub convert_pointer: usize,
    // Variable Services (3)
    pub get_variable: extern "efiapi" fn(
        variable_name: *const u16,
        vendor_guid: *const EfiGuid,
        attributes: *mut u32,
        data_size: *mut usize,
        data: *mut u8,
    ) -> EfiStatus,
    pub get_next_variable_name: usize,
    pub set_variable: extern "efiapi" fn(
        variable_name: *const u16,
        vendor_guid: *const EfiGuid,
        attributes: u32,
        data_size: usize,
        data: *const u8,
    ) -> EfiStatus,
    // Misc Runtime Services (2)
    pub get_next_high_mono_count: usize,
    pub reset_system: extern "efiapi" fn(
        reset_type: u32,
        reset_status: EfiStatus,
        data_size: usize,
        reset_data: *const c_void,
    ) -> EfiStatus,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EfiMemoryDescriptor {
    pub typ: u32,
    pub pad: u32,
    pub physical_start: u64,
    pub virtual_start: u64,
    pub number_of_pages: u64,
    pub attribute: u64,
}

#[repr(C)]
pub struct EfiLoadedImageProtocol {
    pub revision: u32,
    pub parent_handle: EfiHandle,
    pub system_table: *mut EfiSystemTable,
    pub device_handle: EfiHandle,
}

#[repr(C)]
pub struct EfiSimpleFileSystemProtocol {
    pub revision: u64,
    pub open_volume:
        extern "efiapi" fn(this: *mut Self, root: *mut *mut EfiFileProtocol) -> EfiStatus,
}

#[repr(C)]
pub struct EfiFileProtocol {
    pub revision: u64,
    pub open: extern "efiapi" fn(
        this: *mut Self,
        new_handle: *mut *mut EfiFileProtocol,
        file_name: *const u16,
        open_mode: u64,
        attributes: u64,
    ) -> EfiStatus,
    pub close: extern "efiapi" fn(this: *mut Self) -> EfiStatus,
    pub delete: usize,
    pub read:
        extern "efiapi" fn(this: *mut Self, buffer_size: *mut usize, buffer: *mut u8) -> EfiStatus,
    pub write: usize,
    pub get_position: extern "efiapi" fn(this: *mut Self, position: *mut u64) -> EfiStatus,
    pub set_position: extern "efiapi" fn(this: *mut Self, position: u64) -> EfiStatus,
}

#[repr(C)]
pub struct EfiGraphicsOutputModeInformation {
    pub version: u32,
    pub horizontal_resolution: u32,
    pub vertical_resolution: u32,
    pub pixel_format: u32, // 0 = RGBR, 1 = BGRR, 2 = BitMask, 3 = BltOnly
    pub pixel_information: [u32; 4],
    pub pixels_per_scan_line: u32,
}

#[repr(C)]
pub struct EfiGraphicsOutputProtocolMode {
    pub max_mode: u32,
    pub mode: u32,
    pub info: *const EfiGraphicsOutputModeInformation,
    pub size_of_info: usize,
    pub frame_buffer_base: u64,
    pub frame_buffer_size: usize,
}

#[repr(C)]
pub struct EfiGraphicsOutputProtocol {
    pub query_mode: usize,
    pub set_mode: usize,
    pub blt: usize,
    pub mode: *const EfiGraphicsOutputProtocolMode,
}

#[derive(Clone, Copy)]
pub struct GopFbInfo {
    pub phys_base: u64,
    pub size_bytes: usize,
    pub width: u32,
    pub height: u32,
    pub stride_pixels: u32,
    pub pixel_format: u32,
}

pub fn query_gop(bs: &EfiBootServices) -> Option<GopFbInfo> {
    let mut gop_ptr: *mut c_void = ptr::null_mut();
    let st = (bs.locate_protocol)(
        &EFI_GRAPHICS_OUTPUT_PROTOCOL_GUID,
        ptr::null_mut(),
        &mut gop_ptr,
    );
    if st != EFI_SUCCESS || gop_ptr.is_null() {
        return None;
    }
    unsafe {
        let gop = &*(gop_ptr as *const EfiGraphicsOutputProtocol);
        if gop.mode.is_null() {
            return None;
        }
        let mode = &*gop.mode;
        if mode.info.is_null() || mode.frame_buffer_base == 0 || mode.frame_buffer_size == 0 {
            return None;
        }
        let info = &*mode.info;
        // pixel_format == 3 is PixelBltOnly (no direct linear framebuffer).
        if info.pixel_format == 3
            || info.horizontal_resolution < 64
            || info.vertical_resolution < 32
        {
            return None;
        }
        let stride = info.pixels_per_scan_line.max(info.horizontal_resolution);
        Some(GopFbInfo {
            phys_base: mode.frame_buffer_base,
            size_bytes: mode.frame_buffer_size,
            width: info.horizontal_resolution,
            height: info.vertical_resolution,
            stride_pixels: stride,
            pixel_format: info.pixel_format,
        })
    }
}

pub fn find_acpi_rsdp(st: &EfiSystemTable) -> Option<u64> {
    if st.configuration_table.is_null() || st.number_of_table_entries == 0 {
        return None;
    }
    let entries =
        unsafe { core::slice::from_raw_parts(st.configuration_table, st.number_of_table_entries) };
    // Prefer ACPI 2.0+ (XSDT), fall back to ACPI 1.0 (RSDT).
    for e in entries {
        if e.vendor_guid == EFI_ACPI_20_TABLE_GUID && !e.vendor_table.is_null() {
            return Some(e.vendor_table as u64);
        }
    }
    for e in entries {
        if e.vendor_guid == EFI_ACPI_10_TABLE_GUID && !e.vendor_table.is_null() {
            return Some(e.vendor_table as u64);
        }
    }
    None
}

fn open_esp_root(image_handle: EfiHandle, bs: &EfiBootServices) -> Option<*mut EfiFileProtocol> {
    let mut sfs_ptr: *mut c_void = ptr::null_mut();
    let mut li_ptr: *mut c_void = ptr::null_mut();
    if (bs.handle_protocol)(image_handle, &EFI_LOADED_IMAGE_PROTOCOL_GUID, &mut li_ptr)
        == EFI_SUCCESS
        && !li_ptr.is_null()
    {
        let dev_handle = unsafe { (*(li_ptr as *const EfiLoadedImageProtocol)).device_handle };
        if !dev_handle.is_null() {
            let _ = (bs.handle_protocol)(
                dev_handle,
                &EFI_SIMPLE_FILE_SYSTEM_PROTOCOL_GUID,
                &mut sfs_ptr,
            );
        }
    }
    if sfs_ptr.is_null() {
        let st = (bs.locate_protocol)(
            &EFI_SIMPLE_FILE_SYSTEM_PROTOCOL_GUID,
            ptr::null_mut(),
            &mut sfs_ptr,
        );
        if st != EFI_SUCCESS || sfs_ptr.is_null() {
            return None;
        }
    }
    let sfs = sfs_ptr as *mut EfiSimpleFileSystemProtocol;
    let mut root: *mut EfiFileProtocol = ptr::null_mut();
    if unsafe { ((*sfs).open_volume)(sfs, &mut root) } != EFI_SUCCESS || root.is_null() {
        return None;
    }
    Some(root)
}

fn ascii_to_ucs2<'a>(ascii_path: &str, out: &'a mut [u16; 96]) -> Option<&'a [u16]> {
    if ascii_path.len() + 1 > out.len() {
        return None;
    }
    for (i, b) in ascii_path.bytes().enumerate() {
        out[i] = b as u16;
    }
    out[ascii_path.len()] = 0;
    Some(&out[..=ascii_path.len()])
}

/// Read an entire file from the booted ESP into newly allocated `EFI_LOADER_DATA` pages.
/// Returns `(phys_addr, byte_len)`.
pub fn read_esp_file_pages(
    image_handle: EfiHandle,
    bs: &EfiBootServices,
    ascii_path: &str,
) -> Option<(u64, usize)> {
    let root = open_esp_root(image_handle, bs)?;
    let mut ucs2 = [0u16; 96];
    let ucs2_path = ascii_to_ucs2(ascii_path, &mut ucs2)?;

    let mut file: *mut EfiFileProtocol = ptr::null_mut();
    let open_st = unsafe {
        ((*root).open)(
            root,
            &mut file,
            ucs2_path.as_ptr(),
            EFI_FILE_MODE_READ,
            0,
        )
    };
    if open_st != EFI_SUCCESS || file.is_null() {
        unsafe {
            let _ = ((*root).close)(root);
        }
        return None;
    }

    // Determine exact file size via SetPosition(EOF) + GetPosition + SetPosition(0).
    let mut file_size: u64 = 0;
    let size_ok = unsafe {
        ((*file).set_position)(file, u64::MAX) == EFI_SUCCESS
            && ((*file).get_position)(file, &mut file_size) == EFI_SUCCESS
            && ((*file).set_position)(file, 0) == EFI_SUCCESS
    };
    if !size_ok || file_size == 0 || file_size > 256 * 1024 * 1024 {
        unsafe {
            let _ = ((*file).close)(file);
            let _ = ((*root).close)(root);
        }
        return None;
    }

    let len = file_size as usize;
    let pages = len.div_ceil(4096);
    let mut buf_phys: u64 = 0;
    if (bs.allocate_pages)(ALLOCATE_ANY_PAGES, EFI_LOADER_DATA, pages, &mut buf_phys)
        != EFI_SUCCESS
        || buf_phys == 0
    {
        unsafe {
            let _ = ((*file).close)(file);
            let _ = ((*root).close)(root);
        }
        return None;
    }

    let mut read_len = len;
    let rd_st = unsafe { ((*file).read)(file, &mut read_len, buf_phys as *mut u8) };
    unsafe {
        let _ = ((*file).close)(file);
        let _ = ((*root).close)(root);
    }
    if rd_st != EFI_SUCCESS || read_len == 0 {
        return None;
    }
    Some((buf_phys, read_len))
}

#[derive(Clone, Copy)]
pub struct MemoryMapSummary {
    pub descriptor_count: usize,
    pub max_phys_end: u64,
    pub max_ram_end: u64,
    pub total_ram_bytes: u64,
    pub high_ram_probe_addr: u64,
}

/// Capture the final UEFI memory map into `map_buf` and invoke `ExitBootServices()`,
/// retrying automatically if firmware mutates `map_key` on first call.
pub fn capture_map_and_exit_boot_services(
    image_handle: EfiHandle,
    bs: &EfiBootServices,
    map_buf: &mut [u8],
) -> Result<MemoryMapSummary, EfiStatus> {
    let mut last_err = EFI_BUFFER_TOO_SMALL;
    for _attempt in 0..4 {
        let mut map_size = map_buf.len();
        let mut map_key: usize = 0;
        let mut desc_size: usize = 0;
        let mut desc_ver: u32 = 0;
        let st = (bs.get_memory_map)(
            &mut map_size,
            map_buf.as_mut_ptr(),
            &mut map_key,
            &mut desc_size,
            &mut desc_ver,
        );
        if st != EFI_SUCCESS || desc_size < core::mem::size_of::<EfiMemoryDescriptor>() {
            last_err = st;
            continue;
        }
        let ebs = (bs.exit_boot_services)(image_handle, map_key);
        if ebs == EFI_SUCCESS {
            let count = map_size / desc_size;
            let mut max_phys_end = 0u64;
            let mut max_ram_end = 0u64;
            let mut total_ram_bytes = 0u64;
            let mut high_ram_probe_addr = 0u64;
            for i in 0..count {
                let ptr = unsafe { map_buf.as_ptr().add(i * desc_size) as *const EfiMemoryDescriptor };
                let d = unsafe { ptr::read_unaligned(ptr) };
                let bytes = d.number_of_pages.saturating_mul(4096);
                let end = d.physical_start.saturating_add(bytes);
                if end > max_phys_end {
                    max_phys_end = end;
                }
                let is_ram = matches!(
                    d.typ,
                    EFI_LOADER_CODE
                        | EFI_LOADER_DATA
                        | EFI_BOOT_SERVICES_CODE
                        | EFI_BOOT_SERVICES_DATA
                        | EFI_RUNTIME_SERVICES_CODE
                        | EFI_RUNTIME_SERVICES_DATA
                        | EFI_CONVENTIONAL_MEMORY
                        | EFI_ACPI_RECLAIM_MEMORY
                        | EFI_ACPI_MEMORY_NVS
                );
                if is_ram {
                    total_ram_bytes = total_ram_bytes.saturating_add(bytes);
                    if end > max_ram_end {
                        max_ram_end = end;
                    }
                    if d.typ == EFI_CONVENTIONAL_MEMORY
                        && d.physical_start >= 0x1_0000_0000
                        && d.number_of_pages >= 1
                        && d.physical_start > high_ram_probe_addr
                    {
                        high_ram_probe_addr = d.physical_start;
                    }
                }
            }
            return Ok(MemoryMapSummary {
                descriptor_count: count,
                max_phys_end,
                max_ram_end,
                total_ram_bytes,
                high_ram_probe_addr,
            });
        }
        last_err = ebs;
    }
    Err(last_err)
}

pub fn write_nvram_receipt(rt: &EfiRuntimeServices, json_bytes: &[u8]) -> Result<(), EfiStatus> {
    let attrs = EFI_VARIABLE_NON_VOLATILE
        | EFI_VARIABLE_BOOTSERVICE_ACCESS
        | EFI_VARIABLE_RUNTIME_ACCESS;
    let st = (rt.set_variable)(
        ASKEL_RECEIPT_VAR_NAME.as_ptr(),
        &ASKEL_RECEIPT_VENDOR_GUID,
        attrs,
        json_bytes.len(),
        json_bytes.as_ptr(),
    );
    if st == EFI_SUCCESS {
        Ok(())
    } else {
        Err(st)
    }
}
