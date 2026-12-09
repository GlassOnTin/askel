// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel V67 compatibility frontend for the shared QEMU/OVMF runner.
//!
//! Without `--require-ovmf`, hosts without writable KVM retain the historical optional
//! OVMF skip. With `--require-ovmf`, missing runtime tools or a skipped boot is a failure.
//! Live V67 boots always use TCG for portable behavior across host filesystems; V68
//! retains separate KVM coverage where available.

fn main() {
    #[cfg(not(target_os = "linux"))]
    {
        println!("askel-v67-verify: skipped on non-Linux host");
    }

    #[cfg(target_os = "linux")]
    {
        let require_ovmf = std::env::args().any(|arg| arg == "--require-ovmf");
        if let Err(error) = askel_verify::efi_ovmf::run_v67(require_ovmf) {
            eprintln!("askel-v67-verify FAILED: {error}");
            std::process::exit(1);
        }
    }
}
