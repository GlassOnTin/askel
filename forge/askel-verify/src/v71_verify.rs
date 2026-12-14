// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel V71 B1.2 safe-test frontend: GB202 V6/V7/V31 under QEMU OVMF with a
//! VFIO-attached RTX 5090 (gate B1.2).
//!
//! Preflight refuses cleanly - no QEMU spawn, no evidence directory - unless
//! the target BDF is bound to vfio-pci, the display GPU is on amdgpu,
//! /dev/kvm is usable, the memlock soft limit covers the guest RAM vfio
//! pins, AER counters are readable, and every nvidia-enumerated GPU is idle.
//! Binding and unbinding the GPU is the operator's job (askel-host
//! askel-bind / askel-release); this harness never touches sysfs. After the
//! boots it re-audits: AER delta must be 0/0/0, driver bindings unchanged,
//! VRAM back to 0 MiB. The operator runbook is docs/b12-safe-test-strategy.md.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process;

use askel_runtime::sha256::{digest_to_hex, Sha256};
use askel_verify::efi_ovmf::{run_v71, V71Options};

/// The AMD Granite Ridge iGPU that owns the host console; it must stay on
/// amdgpu so a VFIO run can never take the display with it.
const DISPLAY_BDF: &str = "0000:79:00.0";
const EXPECTED_VFIO_DRIVER: &str = "vfio-pci";
const EXPECTED_DISPLAY_DRIVER: &str = "amdgpu";
/// The OVMF gate boots the guest with `-m 4608M`; vfio pins that much guest
/// RAM for DMA, so the memlock soft limit must cover it.
const GUEST_RAM_MIB: u64 = 4608;
/// The synthetic probe bundle V67/V68/V70 stage is exactly 8192 bytes. The
/// real GSP-RM bundle is tens of MiB (V4 reference: 75,214,848 bytes); a
/// bundle under 1 MiB is the probe, not the real thing.
const MIN_REAL_BUNDLE_BYTES: u64 = 1024 * 1024;

const USAGE: &str = "Usage: askel-v71-verify --fw-bundle PATH [--vfio-bdf BDF] [--artifact-dir DIR] [--efi-bin PATH] [--timeout SECONDS] [--runs N]\n\
\n\
Runs gate B1.2: N consecutive (default 3) cold QEMU OVMF boots with the\n\
GB202 passed through via vfio-pci, staging the real firmware bundle and\n\
asserting the B1.2 receipt contract - MCFG ECAM discovery (not 0xCF8 alone),\n\
FSP to GSP-RM init, the V6/V7/V31 stages including hardware CoW fork and\n\
rollback, and exactly one GB202 visible to the guest. --fw-bundle is the real\n\
GSP-RM bundle, not the 8192-byte synthetic probe the V67/V68/V70 gates stage.\n\
\n\
Preflight refuses cleanly - no QEMU spawn, no evidence directory - unless the\n\
target BDF (default 0000:49:00.0) is bound to vfio-pci, the display GPU\n\
(0000:79:00.0) is on amdgpu, /dev/kvm is usable, the memlock soft limit\n\
covers the 4608 MiB guest, AER counters are readable, and every\n\
nvidia-enumerated GPU is at 0 MiB. Binding and unbinding the GPU is the\n\
operator's job (askel-host askel-bind / askel-release); this harness never\n\
touches sysfs. vfio passthrough requires KVM - there is no TCG fallback.\n\
After the boots the harness re-audits: AER delta must be 0/0/0, driver\n\
bindings unchanged, VRAM back to 0 MiB. --timeout overrides the per-boot\n\
bound (1..=3600 seconds; default 300). --runs accepts 1..=100. See\n\
docs/b12-safe-test-strategy.md for the full operator runbook. Live Linux\n\
QEMU/OVMF execution is mandatory; physical-hardware sign-off remains human-\n\
gated under B3.1.";

fn main() {
    if std::env::args_os().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return;
    }
    let options = match parse_args(std::env::args_os().skip(1).collect()) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("askel-v71-verify: {error}\nTry `askel-v71-verify --help`.");
            process::exit(2);
        }
    };
    if let Err(error) = run_gate(options) {
        eprintln!("askel-v71-verify FAILED: {error}");
        process::exit(1);
    }
}

fn run_gate(options: V71Options) -> Result<(), String> {
    println!("=== Askel V71 B1.2 Preflight (QEMU OVMF + VFIO RTX 5090) ===");
    let vfio_bdf = options.vfio_bdf.clone();
    let aer_before = preflight(&options)?;
    run_v71(options)?;
    postflight(aer_before, &vfio_bdf)?;
    println!(
        "=== V71 POST-RUN AUDIT PASS (AER delta 0/0/0, drivers unchanged, VRAM 0 MiB) ==="
    );
    Ok(())
}

fn parse_args(args: Vec<OsString>) -> Result<V71Options, String> {
    let mut options = V71Options::default();
    let mut fw_bundle_seen = false;
    let mut vfio_bdf_seen = false;
    let mut artifact_dir_seen = false;
    let mut efi_bin_seen = false;
    let mut timeout_seen = false;
    let mut runs_seen = false;
    let mut index = 0usize;
    while index < args.len() {
        let flag = &args[index];
        index += 1;
        if flag == "--fw-bundle" {
            if fw_bundle_seen {
                return Err("--fw-bundle supplied more than once".into());
            }
            fw_bundle_seen = true;
            options.fw_bundle = PathBuf::from(next_value(&args, &mut index, flag)?);
        } else if flag == "--vfio-bdf" {
            if vfio_bdf_seen {
                return Err("--vfio-bdf supplied more than once".into());
            }
            vfio_bdf_seen = true;
            options.vfio_bdf = unicode_value(next_value(&args, &mut index, flag)?, flag)?;
        } else if flag == "--artifact-dir" {
            if artifact_dir_seen {
                return Err("--artifact-dir supplied more than once".into());
            }
            artifact_dir_seen = true;
            options.artifact_dir = Some(PathBuf::from(next_value(&args, &mut index, flag)?));
        } else if flag == "--efi-bin" {
            if efi_bin_seen {
                return Err("--efi-bin supplied more than once".into());
            }
            efi_bin_seen = true;
            options.efi_bin = Some(PathBuf::from(next_value(&args, &mut index, flag)?));
        } else if flag == "--timeout" {
            if timeout_seen {
                return Err("--timeout supplied more than once".into());
            }
            timeout_seen = true;
            let value = unicode_value(next_value(&args, &mut index, flag)?, flag)?;
            let seconds = value
                .parse::<u64>()
                .map_err(|_| format!("invalid --timeout value `{value}` (expected 1..=3600)"))?;
            if !(1..=3600).contains(&seconds) {
                return Err("--timeout must be between 1 and 3600 seconds".into());
            }
            options.timeout_seconds = Some(seconds);
        } else if flag == "--runs" {
            if runs_seen {
                return Err("--runs supplied more than once".into());
            }
            runs_seen = true;
            options.runs = parse_runs(next_value(&args, &mut index, flag)?, flag)?;
        } else {
            return Err(format!(
                "unrecognized argument `{}`",
                flag.to_string_lossy()
            ));
        }
    }
    if !fw_bundle_seen {
        return Err(
            "--fw-bundle is required: B1.2 needs the real GSP-RM firmware bundle, not the synthetic probe".into(),
        );
    }
    Ok(options)
}

fn parse_runs(value: OsString, flag: &OsStr) -> Result<u32, String> {
    let flag_name = flag.to_string_lossy();
    let value = unicode_value(value, flag)?;
    let count = value
        .parse::<u32>()
        .map_err(|_| format!("invalid {flag_name} value `{value}` (expected 1..=100)"))?;
    if count < 1 || count > 100 {
        return Err(format!("{flag_name} must be between 1 and 100"));
    }
    Ok(count)
}

fn next_value(args: &[OsString], index: &mut usize, flag: &OsStr) -> Result<OsString, String> {
    if *index >= args.len() {
        return Err(format!("{} requires a value", flag.to_string_lossy()));
    }
    let value = args[*index].clone();
    *index += 1;
    Ok(value)
}

fn unicode_value(value: OsString, flag: &OsStr) -> Result<String, String> {
    value.into_string().map_err(|_| {
        format!(
            "{} value must be valid UTF-8",
            flag.to_string_lossy()
        )
    })
}

// The helpers below are duplicated from v31_verify.rs on purpose: the
// harnesses stay independent so a change to one cannot silently alter the
// other's audit (same zero-risk rule that kept v70's arg parsing separate
// from v68's).

fn read_sysfs_driver(bdf: &str) -> String {
    let link = format!("/sys/bus/pci/devices/{bdf}/driver");
    fs::read_link(&link)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "none".to_string())
}

fn read_aer_total(bdf: &str, file: &str) -> Result<u64, String> {
    let path = format!("/sys/bus/pci/devices/{bdf}/{file}");
    let text = fs::read_to_string(&path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let mut sum = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(k) = parts.next() else { continue };
        let Some(v) = parts.next() else { continue };
        if k.starts_with("TOTAL_") {
            return v
                .parse::<u64>()
                .map_err(|e| format!("bad AER total in {path}: {e}"));
        }
        if let Ok(n) = v.parse::<u64>() {
            sum = sum.saturating_add(n);
        }
    }
    Ok(sum)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AerSnapshot {
    correctable: u64,
    nonfatal: u64,
    fatal: u64,
}

fn snapshot_aer(bdf: &str) -> Result<AerSnapshot, String> {
    Ok(AerSnapshot {
        correctable: read_aer_total(bdf, "aer_dev_correctable")?,
        nonfatal: read_aer_total(bdf, "aer_dev_nonfatal")?,
        fatal: read_aer_total(bdf, "aer_dev_fatal")?,
    })
}

fn query_nvidia_vram_mib() -> Result<BTreeMap<String, u64>, String> {
    let out = process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("failed to run nvidia-smi: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "nvidia-smi failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut map = BTreeMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let mut parts = line.split(',');
        let Some(bdf) = parts.next() else { continue };
        let Some(mib) = parts.next() else { continue };
        let norm_bdf = bdf.trim().trim_start_matches("0000").to_ascii_lowercase();
        let val = mib.trim().parse::<u64>().unwrap_or(u64::MAX);
        map.insert(norm_bdf, val);
    }
    Ok(map)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(digest_to_hex(&hash.finalize()))
}

/// The `Max locked memory` soft limit in bytes, or `None` when unlimited.
fn memlock_soft_bytes() -> Result<Option<u64>, String> {
    let text = fs::read_to_string("/proc/self/limits")
        .map_err(|e| format!("failed to read /proc/self/limits: {e}"))?;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("Max locked memory") else {
            continue;
        };
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        let Some(soft) = tokens.first().copied() else {
            return Err("unparseable `Max locked memory` line in /proc/self/limits".into());
        };
        if soft == "unlimited" {
            return Ok(None);
        }
        let soft_value: u64 = soft
            .parse()
            .map_err(|_| format!("unparseable `Max locked memory` soft limit `{soft}`"))?;
        let units = tokens.get(2).copied().unwrap_or("bytes");
        let bytes = match units {
            "bytes" => soft_value,
            "kbytes" => soft_value.saturating_mul(1024),
            other => return Err(format!("unknown memlock units `{other}` in /proc/self/limits")),
        };
        return Ok(Some(bytes));
    }
    Err("no `Max locked memory` line in /proc/self/limits".into())
}

fn preflight(options: &V71Options) -> Result<AerSnapshot, String> {
    // 1. The real firmware bundle must be present; hash it for the record.
    let bundle = &options.fw_bundle;
    if !bundle.is_file() {
        return Err(format!(
            "--fw-bundle path is not a regular file: {}",
            bundle.display()
        ));
    }
    let bundle_bytes = fs::metadata(bundle)
        .map_err(|e| format!("stat {}: {e}", bundle.display()))?
        .len();
    if bundle_bytes < MIN_REAL_BUNDLE_BYTES {
        return Err(format!(
            "firmware bundle {} is {bundle_bytes} bytes; the real GSP-RM bundle is tens of MiB (V4 reference: 75,214,848 bytes). A bundle this small is the synthetic 8192-byte probe the V67/V68/V70 gates stage, not the real bundle",
            bundle.display()
        ));
    }
    let bundle_sha = sha256_file(bundle)?;
    println!(
        "  fw bundle:    {} ({bundle_bytes} bytes, sha256={bundle_sha})",
        bundle.display()
    );

    // 2. vfio passthrough requires KVM; there is no TCG fallback.
    OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .map_err(|e| {
            format!(
                "/dev/kvm is not usable (vfio-pci passthrough requires KVM; TCG is not a fallback): {e}"
            )
        })?;
    println!("  kvm:          /dev/kvm usable");

    // 3. The target must already be bound to vfio-pci and the display GPU
    //    must still own the console. Binding is the operator's step.
    let target_driver = read_sysfs_driver(&options.vfio_bdf);
    if target_driver != EXPECTED_VFIO_DRIVER {
        return Err(format!(
            "expected {} on {}, got {target_driver}; bind it first (askel-host askel-bind --bdf {}) - this harness never binds or unbinds",
            EXPECTED_VFIO_DRIVER, options.vfio_bdf, options.vfio_bdf
        ));
    }
    let display_driver = read_sysfs_driver(DISPLAY_BDF);
    if display_driver != EXPECTED_DISPLAY_DRIVER {
        return Err(format!(
            "expected {DISPLAY_BDF} on {EXPECTED_DISPLAY_DRIVER} (the host console), got {display_driver}"
        ));
    }
    println!(
        "  drivers:      {}={target_driver}  {DISPLAY_BDF}={display_driver}",
        options.vfio_bdf
    );

    // 4. vfio pins the guest RAM for DMA; a low memlock limit would fail
    //    mid-run instead of refusing here.
    let required = GUEST_RAM_MIB.saturating_mul(1024).saturating_mul(1024);
    match memlock_soft_bytes()? {
        None => println!("  memlock:      unlimited"),
        Some(bytes) if bytes >= required => {
            println!("  memlock:      {bytes} bytes (>= {required})")
        }
        Some(bytes) => {
            return Err(format!(
                "memlock soft limit is {bytes} bytes, below the {required} bytes vfio needs to pin the {GUEST_RAM_MIB} MiB guest; raise it (`ulimit -l unlimited`) or run under `systemd-run --user --scope -p LimitMEMLOCK=infinity`"
            ));
        }
    }

    // 5. AER baseline for the post-run delta gate.
    let aer_before = snapshot_aer(&options.vfio_bdf).map_err(|e| {
        format!("AER pre-snapshot failed for {}: {e}", options.vfio_bdf)
    })?;
    println!(
        "  AER before:   {}/{}/{} (correctable/nonfatal/fatal)",
        aer_before.correctable, aer_before.nonfatal, aer_before.fatal
    );

    // 6. Every nvidia-enumerated GPU must be idle. The vfio-bound target is
    //    not enumerated by nvidia-smi, so this covers the other cards.
    let vram = query_nvidia_vram_mib()?;
    for (bdf, mib) in &vram {
        if *mib != 0 {
            return Err(format!(
                "pre-flight VRAM not 0 MiB on {bdf}: {mib} MiB; drain the workload first (systemctl --user stop llama-qwen.service)"
            ));
        }
    }
    println!(
        "  vram:         {} enumerated GPU(s), all 0 MiB",
        vram.len()
    );
    Ok(aer_before)
}

fn postflight(aer_before: AerSnapshot, vfio_bdf: &str) -> Result<(), String> {
    let aer_after = snapshot_aer(vfio_bdf)
        .map_err(|e| format!("AER post-snapshot failed for {vfio_bdf}: {e}"))?;
    let correctable = aer_after.correctable.saturating_sub(aer_before.correctable);
    let nonfatal = aer_after.nonfatal.saturating_sub(aer_before.nonfatal);
    let fatal = aer_after.fatal.saturating_sub(aer_before.fatal);
    if correctable != 0 || nonfatal != 0 || fatal != 0 {
        return Err(format!(
            "AER delta after the run is {correctable}/{nonfatal}/{fatal} (correctable/nonfatal/fatal); expected 0/0/0"
        ));
    }
    let target_driver = read_sysfs_driver(vfio_bdf);
    if target_driver != EXPECTED_VFIO_DRIVER {
        return Err(format!(
            "expected {vfio_bdf} to still be on {EXPECTED_VFIO_DRIVER}, got {target_driver}"
        ));
    }
    let display_driver = read_sysfs_driver(DISPLAY_BDF);
    if display_driver != EXPECTED_DISPLAY_DRIVER {
        return Err(format!(
            "expected {DISPLAY_BDF} to still be on {EXPECTED_DISPLAY_DRIVER}, got {display_driver}"
        ));
    }
    let vram = query_nvidia_vram_mib()?;
    for (bdf, mib) in &vram {
        if *mib != 0 {
            return Err(format!(
                "post-run VRAM not 0 MiB on {bdf}: {mib} MiB"
            ));
        }
    }
    println!(
        "  post-run:     AER delta 0/0/0  {vfio_bdf}={target_driver}  {DISPLAY_BDF}={display_driver}  {} enumerated GPU(s) at 0 MiB",
        vram.len()
    );
    Ok(())
}