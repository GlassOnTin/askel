use std::env;
use std::path::PathBuf;
use std::process;

use crucible_bindgen::{
    extract_rpc_bindings, verify_local_pin, HORIZON2_REQUIRED_HEADER_DIRS, LOCAL_DKMS_SOURCE_DIR,
    PINNED_CHIP_FAMILY, PINNED_DRIVER_VERSION, PINNED_GSP_FIRMWARE_BYTES, PINNED_GSP_FIRMWARE_PATH,
    PINNED_GSP_FIRMWARE_SHA256, PINNED_PCI_DEVICE_ID,
};

fn usage() {
    eprintln!(
        "crucible-bindgen — Version-pinned GB202 GSP firmware & Horizon 2 RPC header verifier

USAGE:
  crucible-bindgen verify-pin [--open-gpu-src <DIR>]
  crucible-bindgen extract --open-gpu-src <DIR> --out <DIR>   (Horizon 2; unimplemented in Horizon 0)"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "verify-pin" => {
            let mut open_gpu_src: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--open-gpu-src" {
                    i += 1;
                    if let Some(p) = args.get(i) {
                        open_gpu_src = Some(PathBuf::from(p));
                    } else {
                        eprintln!("error: missing path after --open-gpu-src");
                        process::exit(1);
                    }
                }
                i += 1;
            }

            let v = verify_local_pin(open_gpu_src.as_deref());
            println!("=== Crucible Bindgen Pin Verification ===");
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
            extract_rpc_bindings(PathBuf::new().as_path(), PathBuf::new().as_path());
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
