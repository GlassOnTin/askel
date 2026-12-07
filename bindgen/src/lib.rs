// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

pub mod extract;
pub mod layout_check;
pub mod pack;
pub mod sha256;

use std::fs;
use std::path::Path;

/// Single locked driver & signed GSP firmware pin for Horizon 2.
/// Never hand-maintain drifting GSP RPC structs across driver versions.
pub const PINNED_DRIVER_VERSION: &str = "595.99.02";
pub const PINNED_CHIP_FAMILY: &str = "GB202 (NV_FIRMWARE_CHIP_FAMILY_GB20X)";
pub const PINNED_PCI_DEVICE_ID: &str = "0x10de:0x2b85";

/// Per `/usr/src/nvidia-595.99.02/common/inc/nv-firmware.h`, `GB20X` loads `gsp_ga10x.bin`.
pub const PINNED_GSP_FIRMWARE_PATH: &str = "/lib/firmware/nvidia/595.99.02/gsp_ga10x.bin";
pub const PINNED_GSP_FIRMWARE_BYTES: u64 = 72_873_968;
pub const PINNED_GSP_FIRMWARE_SHA256: &str =
    "f2848c5da315a636a4b03945b9edebb762eda2140df750ce2cf140b9d4b19fc3";

/// Local Ubuntu DKMS glue source tree (contains nv-firmware.h / nv-ioctl.h / dev_fault.h,
/// but links precompiled `nvidia/nv-kernel.o_binary` rather than full open-gpu-kernel-modules RPC headers).
pub const LOCAL_DKMS_SOURCE_DIR: &str = "/usr/src/nvidia-595.99.02";

/// Upstream header directories inside `NVIDIA/open-gpu-kernel-modules` tag `595.99.02`
/// required when running Horizon 2 RPC/QMD struct extraction.
pub const HORIZON2_REQUIRED_HEADER_DIRS: &[&str] = &[
    "src/nvidia/inc/kernel/gpu/gsp",
    "src/nvidia/arch/nvalloc/common/inc/gsp",
    "src/common/sdk/nvidia/inc/ctrl",
    "src/common/sdk/nvidia/inc/class",
    "src/nvidia/generated",
];

#[derive(Debug, Clone)]
pub struct PinVerification {
    pub running_driver_version: Option<String>,
    pub driver_version_matches: bool,
    pub firmware_exists: bool,
    pub firmware_bytes: Option<u64>,
    pub firmware_sha256: Option<String>,
    pub firmware_digest_matches: bool,
    pub local_dkms_present: bool,
    pub local_nv_firmware_h_present: bool,
    pub local_blackwell_fault_h_present: bool,
    pub open_gpu_rpc_headers_present: bool,
}

impl PinVerification {
    pub fn pin_ok(&self) -> bool {
        self.driver_version_matches && self.firmware_exists && self.firmware_digest_matches
    }
}

pub fn verify_local_pin(open_gpu_src_dir: Option<&Path>) -> PinVerification {
    let running_driver_version = fs::read_to_string("/sys/module/nvidia/version")
        .ok()
        .map(|s| s.trim().to_string());
    let driver_version_matches = running_driver_version.as_deref() == Some(PINNED_DRIVER_VERSION);

    let fw_path = Path::new(PINNED_GSP_FIRMWARE_PATH);
    let firmware_exists = fw_path.is_file();
    let (firmware_bytes, firmware_sha256) = if firmware_exists {
        match sha256::sha256_file(fw_path) {
            Ok((len, digest)) => (Some(len), Some(digest)),
            Err(_) => (None, None),
        }
    } else {
        (None, None)
    };
    let firmware_digest_matches = firmware_bytes == Some(PINNED_GSP_FIRMWARE_BYTES)
        && firmware_sha256.as_deref() == Some(PINNED_GSP_FIRMWARE_SHA256);

    let dkms = Path::new(LOCAL_DKMS_SOURCE_DIR);
    let local_dkms_present = dkms.is_dir();
    let local_nv_firmware_h_present = dkms.join("common/inc/nv-firmware.h").is_file();
    let local_blackwell_fault_h_present = dkms
        .join("nvidia-uvm/hwref/blackwell/gb100/dev_fault.h")
        .is_file();

    let open_gpu_rpc_headers_present = open_gpu_src_dir
        .map(|root| {
            HORIZON2_REQUIRED_HEADER_DIRS
                .iter()
                .all(|rel| root.join(rel).is_dir())
        })
        .unwrap_or(false);

    PinVerification {
        running_driver_version,
        driver_version_matches,
        firmware_exists,
        firmware_bytes,
        firmware_sha256,
        firmware_digest_matches,
        local_dkms_present,
        local_nv_firmware_h_present,
        local_blackwell_fault_h_present,
        open_gpu_rpc_headers_present,
    }
}

/// Extract pinned `595.99.02` register constants and `#[repr(C)]` FSP/GSP/RPC
/// bindings into `out_file`.
pub fn extract_rpc_bindings(open_gpu_src_dir: &Path, out_file: &Path) -> Result<usize, String> {
    extract::generate_bindings(open_gpu_src_dir, out_file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pin_constants_are_well_formed() {
        assert_eq!(PINNED_DRIVER_VERSION, "595.99.02");
        assert_eq!(PINNED_GSP_FIRMWARE_SHA256.len(), 64);
        assert!(PINNED_GSP_FIRMWARE_SHA256
            .chars()
            .all(|c| c.is_ascii_hexdigit()));
        assert!(!HORIZON2_REQUIRED_HEADER_DIRS.is_empty());
    }

    #[test]
    fn clang_c_vs_rust_abi_layout_matches_595_99_02() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let open_gpu_src = manifest_dir
            .parent()
            .unwrap()
            .join(".cache/open-gpu-kernel-modules");
        if !open_gpu_src.is_dir() {
            // Skip only if optional upstream cache isn't cloned in a clean checkout.
            return;
        }
        let report = layout_check::verify_c_vs_rust_layout(&open_gpu_src)
            .expect("C(clang) vs Rust ABI layout check must pass");
        assert!(
            report.checks_passed >= 80,
            "expected >= 80 layout checks, got {}",
            report.checks_passed
        );
    }
}
