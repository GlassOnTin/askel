// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

use std::env;
use std::path::PathBuf;
use std::process;

use askel_bindgen::{
    extract_rpc_bindings, layout_check, pack, verify_local_pin, HORIZON2_REQUIRED_HEADER_DIRS,
    LOCAL_DKMS_SOURCE_DIR, PINNED_CHIP_FAMILY, PINNED_DRIVER_VERSION, PINNED_GSP_FIRMWARE_BYTES,
    PINNED_GSP_FIRMWARE_PATH, PINNED_GSP_FIRMWARE_SHA256, PINNED_PCI_DEVICE_ID,
};

fn usage() {
    eprintln!(
        "askel-bindgen: Version-pinned GB202 595.99.02 firmware & binding toolchain

USAGE:
  askel-bindgen verify-pin [--open-gpu-src <DIR>]
  askel-bindgen extract --open-gpu-src <DIR> --out <FILE>
  askel-bindgen pack-fw --open-gpu-src <DIR> [--gsp-bin <FILE>] [--qwen4-cubin <CUBIN>] --out <BUNDLE>
  askel-bindgen verify-layout --open-gpu-src <DIR>"
    );
}

fn parse_flag(args: &[String], flag: &str) -> Option<PathBuf> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).map(PathBuf::from);
        }
        i += 1;
    }
    None
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "verify-pin" => {
            let open_gpu_src = parse_flag(&args[2..], "--open-gpu-src");
            let v = verify_local_pin(open_gpu_src.as_deref());
            println!("=== Askel Bindgen Pin Verification ===");
            println!("Target driver:   {PINNED_DRIVER_VERSION}");
            println!("Target GPU:      {PINNED_CHIP_FAMILY} [{PINNED_PCI_DEVICE_ID}]");
            println!(
                "Running module:  {} (match={})",
                v.running_driver_version.as_deref().unwrap_or("not loaded"),
                v.driver_version_matches
            );
            println!("GSP firmware:    {PINNED_GSP_FIRMWARE_PATH}");
            println!(
                "  Expected:      {PINNED_GSP_FIRMWARE_BYTES} bytes, sha256={PINNED_GSP_FIRMWARE_SHA256}"
            );
            println!(
                "  Measured:      {} bytes, sha256={} (match={})",
                v.firmware_bytes
                    .map(|b| b.to_string())
                    .unwrap_or_else(|| "missing".into()),
                v.firmware_sha256.as_deref().unwrap_or("missing"),
                v.firmware_digest_matches
            );
            println!(
                "DKMS glue tree:  {LOCAL_DKMS_SOURCE_DIR} (present={}, nv-firmware.h={}, blackwell/gb100/dev_fault.h={})",
                v.local_dkms_present,
                v.local_nv_firmware_h_present,
                v.local_blackwell_fault_h_present
            );
            println!(
                "Open-GPU RPC hdrs: present={} (required for Horizon 2: {:?})",
                v.open_gpu_rpc_headers_present, HORIZON2_REQUIRED_HEADER_DIRS
            );

            if v.pin_ok() {
                println!("STATUS: PASS (driver + signed GB202 GSP firmware pin verified on disk)");
                process::exit(0);
            } else {
                println!("STATUS: FAIL (driver version or GSP firmware digest mismatch)");
                process::exit(2);
            }
        }
        "extract" => {
            let Some(src) = parse_flag(&args[2..], "--open-gpu-src") else {
                eprintln!("error: --open-gpu-src <DIR> is required");
                process::exit(1);
            };
            let Some(out) = parse_flag(&args[2..], "--out") else {
                eprintln!("error: --out <FILE> is required");
                process::exit(1);
            };
            match extract_rpc_bindings(&src, &out) {
                Ok(n) => {
                    println!(
                        "PASS: extracted {n} pinned {PINNED_DRIVER_VERSION} constants + #[repr(C)] bindings -> {}",
                        out.display()
                    );
                }
                Err(e) => {
                    eprintln!("FAIL: {e}");
                    process::exit(2);
                }
            }
        }
        "pack-fw" => {
            let Some(src) = parse_flag(&args[2..], "--open-gpu-src") else {
                eprintln!("error: --open-gpu-src <DIR> is required");
                process::exit(1);
            };
            let gsp_bin = parse_flag(&args[2..], "--gsp-bin")
                .unwrap_or_else(|| PathBuf::from(PINNED_GSP_FIRMWARE_PATH));
            let qwen4_cubin = parse_flag(&args[2..], "--qwen4-cubin");
            let Some(out) = parse_flag(&args[2..], "--out") else {
                eprintln!("error: --out <BUNDLE> is required");
                process::exit(1);
            };
            match pack::pack_gb202_firmware_bundle(&src, &gsp_bin, &out, qwen4_cubin.as_deref()) {
                Ok(s) => {
                    println!("PASS: packed GB202 {PINNED_DRIVER_VERSION} firmware bundle (V4) -> {}", s.out_path);
                    println!("  total:        {} bytes", s.total_bytes);
                    println!("  .fwimage:     {} bytes", s.gsp_fw_elf_len);
                    println!("  .fwsig_gb20x: {} bytes", s.gsp_fw_sig_len);
                    println!("  fmc_img:      {} bytes (hash={} sig={} pkey={})", s.gsp_fmc_img_len, s.gsp_fmc_hash_len, s.gsp_fmc_sig_len, s.gsp_fmc_pkey_len);
                    println!("  boot_img:     {} bytes (desc={})", s.gsp_boot_img_len, s.gsp_boot_desc_len);
                    println!(
                        "  sm_120 axpy:  {} bytes (regs={}, bars={}, smem={} B, cb0_param=0x{:x})",
                        s.kernel_axpy.code_len, s.kernel_axpy.reg_count, s.kernel_axpy.barrier_count, s.kernel_axpy.shared_mem_bytes, s.kernel_axpy.param_cb_offset
                    );
                    println!(
                        "  sm_120 gemm:  {} bytes (regs={}, bars={}, smem={} B, cb0_param=0x{:x})",
                        s.kernel_gemm.code_len, s.kernel_gemm.reg_count, s.kernel_gemm.barrier_count, s.kernel_gemm.shared_mem_bytes, s.kernel_gemm.param_cb_offset
                    );
                    println!(
                        "  sm_120 fault: {} bytes (regs={}, bars={}, smem={} B, cb0_param=0x{:x})",
                        s.kernel_fault.code_len, s.kernel_fault.reg_count, s.kernel_fault.barrier_count, s.kernel_fault.shared_mem_bytes, s.kernel_fault.param_cb_offset
                    );
                    if let Some(sha) = &s.qwen4_cubin_sha256 {
                        println!(
                            "  qwen4_cubin:  {} bytes (sha256={sha})",
                            s.qwen4_cubin_len
                        );
                    }
                }
                Err(e) => {
                    eprintln!("FAIL: {e}");
                    process::exit(2);
                }
            }
        }
        "verify-layout" => {
            let Some(src) = parse_flag(&args[2..], "--open-gpu-src") else {
                eprintln!("error: --open-gpu-src <DIR> is required");
                process::exit(1);
            };
            match layout_check::verify_c_vs_rust_layout(&src) {
                Ok(r) => {
                    println!(
                        "PASS: {}/{} C(clang) vs Rust ABI layout checks matched ({})",
                        r.checks_passed, r.checks_passed, r.clang_version
                    );
                }
                Err(e) => {
                    eprintln!("FAIL: {e}");
                    process::exit(2);
                }
            }
        }
        "-h" | "--help" | "help" => {
            usage();
            process::exit(0);
        }
        other => {
            eprintln!("error: unknown subcommand '{other}'");
            usage();
            process::exit(1);
        }
    }
}
