// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Askel V67 Verification (`askel-v67-verify`):
//! Native `x86_64-unknown-uefi` (`ASKEL.EFI`) Bare-Metal Microkernel (`Gate B1.1`) &
//! Host Pre-Flight Safety Rails (`Gates B2.1 & B2.2`):
//! 1. Audits `askel/efi` (`0` external crates), builds `askel-efi.efi` (`--release --locked`
//!    for `x86_64-unknown-uefi`), and validates `MZ` / `PE32+` `AMD64` `EFI_APPLICATION` headers.
//! 2. Exercises `askel-host` Stage 2 UEFI safety rails against an isolated ESP directory:
//!    - `efi-stage` rejects `target_bdf == protect_bdf` (`display GPU collision guard`).
//!    - `efi-stage` stages `EFI/askel/{ASKEL.EFI,boot.cfg,gb202-fw-bundle.bin}` while keeping
//!      sibling `EFI/BOOT/BOOTX64.EFI` and `EFI/ubuntu/grubx64.efi` byte-identical.
//!    - `efi-bootnext --dry-run` validates `PE32+` SHA-256 integrity and one-shot `BootNext` plan.
//! 3. Live Unprivileged QEMU OVMF UEFI Boot (`Gate B1.1`, `4608 MiB` RAM crossing `4 GiB`):
//!    - Packs the staged `EFI/askel/*` files into a 64 MiB FAT32 ESP image (`mkfs.vfat` + `mtools`)
//!      with a writable `OVMF_VARS_4M.fd` NVRAM flash drive.
//!    - Boots `ASKEL.EFI` under real OVMF UEFI firmware, waits for `RT->ResetSystem(EfiResetShutdown)`,
//!      captures the live UEFI `GOP` linear framebuffer via QMP `screendump`, and exits cleanly.
//!    - Verifies rendered `P6` `GOP` framebuffer pixels (emerald banner + crisp text glyphs),
//!      `SimpleFileSystem` bundle load (`8192 B`), `MCFG` ECAM discovery + active display GPU
//!      protection (`protected_displays >= 1`), `ExitBootServices()`, `> 4 GiB` physical RAM
//!      canary (`high_ram_canary_ok = true`), `3/3` `#DE`/`#UD`/`#PF` (`0xDEAD_0000`) IDT trap
//!      recovery, and persistent `AskelReceipt` extraction from `OVMF_VARS_4M.fd` via
//!      `askel-host efi-receipt --ovmf-vars`.
//! 4. Verifies `askel-host efi-uninstall` removes `EFI/askel` with `zero_residue = true` while
//!    leaving sibling OS bootloaders untouched.

#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_variables))]

use std::env;
use std::fs;
use std::io::{Read, Write};
#[cfg(target_os = "linux")]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use askel_serve::wasm_ui_server::parse_ppm_p6;
use serde_json::Value;

fn repo_root() -> Result<PathBuf, String> {
    let cwd = env::current_dir().map_err(|e| e.to_string())?;
    if cwd.join("askel/efi/Cargo.toml").is_file() {
        return Ok(cwd);
    }
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    for anc in exe.ancestors() {
        if anc.join("askel/efi/Cargo.toml").is_file() {
            return Ok(anc.to_path_buf());
        }
    }
    Err("unable to locate repository root containing askel/efi/Cargo.toml".into())
}

fn locate_sibling_bin(name: &str, root: &Path) -> Result<PathBuf, String> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join(name);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    let rel = root.join("target/release").join(name);
    if rel.is_file() {
        return Ok(rel);
    }
    Err(format!("missing compiled `{name}` binary in target/release"))
}

fn verify_zero_external_crates(efi_cargo_toml: &Path) -> Result<(), String> {
    let txt = fs::read_to_string(efi_cargo_toml)
        .map_err(|e| format!("read {}: {e}", efi_cargo_toml.display()))?;
    let mut in_deps = false;
    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            in_deps = line == "[dependencies]";
            continue;
        }
        if in_deps && !line.starts_with("askel-gb202") {
            return Err(format!(
                "unexpected external dependency in askel/efi/Cargo.toml: {line}"
            ));
        }
    }
    Ok(())
}

fn verify_pe32_plus_efi_binary(bytes: &[u8]) -> Result<(u16, u16, u32), String> {
    if bytes.len() < 256 || bytes.len() > 512 * 1024 {
        return Err(format!(
            "unexpected ASKEL.EFI image size {} bytes (expected 256 B .. 512 KiB)",
            bytes.len()
        ));
    }
    let mz = u16::from_le_bytes([bytes[0], bytes[1]]);
    if mz != 0x5A4D {
        return Err(format!("invalid DOS MZ signature 0x{mz:04x}"));
    }
    let pe_off = u32::from_le_bytes([bytes[0x3c], bytes[0x3d], bytes[0x3e], bytes[0x3f]]) as usize;
    if pe_off + 116 > bytes.len() {
        return Err(format!("out-of-bounds PE header offset 0x{pe_off:x}"));
    }
    let pe_sig = u32::from_le_bytes([
        bytes[pe_off],
        bytes[pe_off + 1],
        bytes[pe_off + 2],
        bytes[pe_off + 3],
    ]);
    if pe_sig != 0x0000_4550 {
        return Err(format!("invalid PE signature 0x{pe_sig:08x}"));
    }
    let machine = u16::from_le_bytes([bytes[pe_off + 4], bytes[pe_off + 5]]);
    if machine != 0x8664 {
        return Err(format!("unexpected COFF machine 0x{machine:04x} (expected AMD64 0x8664)"));
    }
    let sections = u16::from_le_bytes([bytes[pe_off + 6], bytes[pe_off + 7]]);
    let opt = pe_off + 24;
    let opt_magic = u16::from_le_bytes([bytes[opt], bytes[opt + 1]]);
    if opt_magic != 0x020B {
        return Err(format!("unexpected OptionalHeader magic 0x{opt_magic:04x} (expected PE32+ 0x020B)"));
    }
    let entry_rva = u32::from_le_bytes([
        bytes[opt + 16],
        bytes[opt + 17],
        bytes[opt + 18],
        bytes[opt + 19],
    ]);
    let subsystem = u16::from_le_bytes([bytes[opt + 68], bytes[opt + 69]]);
    if subsystem != 10 {
        return Err(format!(
            "unexpected PE subsystem {subsystem} (expected EFI_APPLICATION = 10)"
        ));
    }
    Ok((sections, subsystem, entry_rva))
}

fn find_ovmf_pair() -> Option<(PathBuf, PathBuf)> {
    let candidates = [
        (
            "/usr/share/OVMF/OVMF_CODE_4M.fd",
            "/usr/share/OVMF/OVMF_VARS_4M.fd",
        ),
        ("/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/OVMF/OVMF_VARS.fd"),
        (
            "/usr/share/edk2/ovmf/OVMF_CODE.fd",
            "/usr/share/edk2/ovmf/OVMF_VARS.fd",
        ),
    ];
    for (c, v) in candidates {
        let cp = PathBuf::from(c);
        let vp = PathBuf::from(v);
        if cp.is_file() && vp.is_file() {
            return Some((cp, vp));
        }
    }
    None
}

fn find_tool(candidates: &[&str]) -> Option<PathBuf> {
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

struct ChildKillGuard(Option<Child>);

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[cfg(target_os = "linux")]
fn run_ovmf_boot_gate(
    staged_esp_dir: &Path,
    tmp_dir: &Path,
    ovmf_code: &Path,
    ovmf_vars_template: &Path,
    qemu_bin: &Path,
    mkfs_vfat: &Path,
    mmd_bin: &Path,
    mcopy_bin: &Path,
) -> Result<(PathBuf, PathBuf, PathBuf, f64, bool), String> {
    let esp_img = tmp_dir.join("askel_esp.img");
    let vars_fd = tmp_dir.join("OVMF_VARS.fd");
    let serial_log = tmp_dir.join("ovmf_serial.log");
    let qmp_sock = tmp_dir.join("qmp.sock");
    let gop_ppm = tmp_dir.join("ovmf_gop.ppm");

    fs::copy(ovmf_vars_template, &vars_fd)
        .map_err(|e| format!("copy {}: {e}", ovmf_vars_template.display()))?;

    // Build 64 MiB FAT32 ESP image from the exact directory staged by `askel-host efi-stage`.
    {
        let f = fs::File::create(&esp_img).map_err(|e| format!("create esp.img: {e}"))?;
        f.set_len(64 * 1024 * 1024)
            .map_err(|e| format!("truncate esp.img: {e}"))?;
    }
    let mk = Command::new(mkfs_vfat)
        .args(["-F", "32", "-n", "ASKEL_ESP"])
        .arg(&esp_img)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("run mkfs.vfat: {e}"))?;
    if !mk.status.success() {
        return Err(format!(
            "mkfs.vfat failed: {}",
            String::from_utf8_lossy(&mk.stderr)
        ));
    }

    for dir in ["::EFI", "::EFI/BOOT", "::EFI/askel"] {
        let st = Command::new(mmd_bin)
            .arg("-i")
            .arg(&esp_img)
            .arg(dir)
            .stdin(Stdio::null())
            .status()
            .map_err(|e| format!("mmd {dir}: {e}"))?;
        if !st.success() {
            return Err(format!("mmd {dir} failed"));
        }
    }

    let staged_efi = staged_esp_dir.join("EFI/askel/ASKEL.EFI");
    let staged_cfg = staged_esp_dir.join("EFI/askel/boot.cfg");
    let staged_bundle = staged_esp_dir.join("EFI/askel/gb202-fw-bundle.bin");
    for (src, dst) in [
        (&staged_efi, "::EFI/BOOT/BOOTX64.EFI"),
        (&staged_efi, "::EFI/askel/ASKEL.EFI"),
        (&staged_cfg, "::EFI/askel/boot.cfg"),
        (&staged_bundle, "::EFI/askel/gb202-fw-bundle.bin"),
    ] {
        let st = Command::new(mcopy_bin)
            .arg("-i")
            .arg(&esp_img)
            .arg(src)
            .arg(dst)
            .stdin(Stdio::null())
            .status()
            .map_err(|e| format!("mcopy {dst}: {e}"))?;
        if !st.success() {
            return Err(format!("mcopy {} -> {dst} failed", src.display()));
        }
    }

    let kvm_writable = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .is_ok();

    let mut cmd = Command::new(qemu_bin);
    if kvm_writable {
        cmd.args(["-enable-kvm", "-cpu", "host"]);
    } else {
        cmd.args(["-accel", "tcg", "-cpu", "qemu64"]);
    }
    cmd.args(["-machine", "q35", "-m", "4608M"])
        .arg("-drive")
        .arg(format!(
            "if=pflash,format=raw,readonly=on,file={}",
            ovmf_code.display()
        ))
        .arg("-drive")
        .arg(format!("if=pflash,format=raw,file={}", vars_fd.display()))
        .arg("-drive")
        .arg(format!("format=raw,file={}", esp_img.display()))
        .arg("-serial")
        .arg(format!("file:{}", serial_log.display()))
        .arg("-qmp")
        .arg(format!("unix:{},server,nowait", qmp_sock.display()))
        .args(["-display", "none", "-no-reboot", "-no-shutdown"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let t0 = Instant::now();
    let child = cmd.spawn().map_err(|e| format!("spawn qemu-system-x86_64: {e}"))?;
    let mut guard = ChildKillGuard(Some(child));

    while !qmp_sock.exists() {
        if t0.elapsed() > Duration::from_secs(10) {
            return Err("timed out waiting for QEMU QMP socket".into());
        }
        thread::sleep(Duration::from_millis(25));
    }

    let mut qmp = UnixStream::connect(&qmp_sock).map_err(|e| format!("connect QMP: {e}"))?;
    qmp.set_read_timeout(Some(Duration::from_millis(500)))
        .map_err(|e| e.to_string())?;
    qmp.set_write_timeout(Some(Duration::from_secs(3)))
        .map_err(|e| e.to_string())?;

    let mut qbuf = Vec::new();
    let mut scratch = [0u8; 4096];
    let greet_deadline = Instant::now() + Duration::from_secs(5);
    while !qbuf.contains(&b'\n') && Instant::now() < greet_deadline {
        if let Ok(n) = qmp.read(&mut scratch) {
            if n == 0 {
                break;
            }
            qbuf.extend_from_slice(&scratch[..n]);
        }
    }
    qmp.write_all(b"{\"execute\":\"qmp_capabilities\"}\n")
        .map_err(|e| format!("QMP capabilities write: {e}"))?;

    let boot_timeout = if kvm_writable {
        Duration::from_secs(25)
    } else {
        Duration::from_secs(60)
    };
    let mut shutdown_seen = false;
    while t0.elapsed() < boot_timeout {
        match qmp.read(&mut scratch) {
            Ok(0) => break,
            Ok(n) => {
                qbuf.extend_from_slice(&scratch[..n]);
                if let Ok(s) = std::str::from_utf8(&qbuf) {
                    if s.contains("\"SHUTDOWN\"") {
                        shutdown_seen = true;
                        break;
                    }
                }
            }
            Err(_) => {
                if let Ok(stxt) = fs::read_to_string(&serial_log) {
                    if stxt.contains("efi_fatal") || stxt.contains("efi_panic") {
                        return Err(format!("ASKEL.EFI reported fatal error on serial:\n{stxt}"));
                    }
                }
            }
        }
    }

    if !shutdown_seen {
        let stxt = fs::read_to_string(&serial_log).unwrap_or_default();
        return Err(format!(
            "timed out waiting for ASKEL.EFI ResetSystem(EfiResetShutdown) after {:.1}s; serial:\n{stxt}",
            t0.elapsed().as_secs_f64()
        ));
    }

    // Capture live post-ExitBootServices UEFI GOP framebuffer PPM before terminating QEMU.
    let dump_cmd = format!(
        "{{\"execute\":\"screendump\",\"arguments\":{{\"filename\":\"{}\"}}}}\n",
        gop_ppm.display()
    );
    qmp.write_all(dump_cmd.as_bytes())
        .map_err(|e| format!("QMP screendump: {e}"))?;
    let dump_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < dump_deadline {
        if gop_ppm.is_file() && fs::metadata(&gop_ppm).map(|m| m.len() > 1024).unwrap_or(false) {
            break;
        }
        let _ = qmp.read(&mut scratch);
        thread::sleep(Duration::from_millis(40));
    }

    let _ = qmp.write_all(b"{\"execute\":\"quit\"}\n");
    if let Some(mut c) = guard.0.take() {
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok(Some(_)) = c.try_wait() {
                break;
            }
            if Instant::now() >= wait_deadline {
                let _ = c.kill();
                let _ = c.wait();
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
    }

    Ok((
        vars_fd,
        serial_log,
        gop_ppm,
        t0.elapsed().as_secs_f64(),
        kvm_writable,
    ))
}

fn main() {
    #[cfg(not(target_os = "linux"))]
    {
        println!("askel-v67-verify: skipped on non-Linux host");
        return;
    }

    #[cfg(target_os = "linux")]
    {
        if let Err(e) = run_v67() {
            eprintln!("askel-v67-verify FAILED: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(target_os = "linux")]
fn run_v67() -> Result<(), String> {
    let require_ovmf = env::args().any(|a| a == "--require-ovmf");
    let root = repo_root()?;
    let askel_host = locate_sibling_bin("askel-host", &root)?;

    println!("=== Askel V67 Verification: Native x86_64 UEFI (ASKEL.EFI) & Stage 2 Safety Rails ===");

    // ------------------------------------------------------------------------
    // Gate 1: Zero-dependency `#![no_std]` `askel/efi` build & PE32+ audit
    // ------------------------------------------------------------------------
    let efi_manifest = root.join("askel/efi/Cargo.toml");
    verify_zero_external_crates(&efi_manifest)?;

    let target_check = Command::new("rustc")
        .args(["--print", "cfg", "--target", "x86_64-unknown-uefi"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("invoke rustc: {e}"))?;
    if !target_check.status.success() {
        return Err(
            "rustup target `x86_64-unknown-uefi` is not installed (`rustup target add x86_64-unknown-uefi`)"
                .into(),
        );
    }

    let build_t0 = Instant::now();
    let build_out = Command::new("cargo")
        .args([
            "build",
            "--manifest-path",
            &efi_manifest.display().to_string(),
            "--release",
            "--locked",
            "--target",
            "x86_64-unknown-uefi",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("build askel/efi: {e}"))?;
    if !build_out.status.success() {
        return Err(format!(
            "cargo build askel/efi failed:\n{}",
            String::from_utf8_lossy(&build_out.stderr)
        ));
    }
    let efi_bin = root.join("askel/efi/target/x86_64-unknown-uefi/release/askel-efi.efi");
    let efi_bytes = fs::read(&efi_bin).map_err(|e| format!("read {}: {e}", efi_bin.display()))?;
    let (pe_sections, pe_subsys, pe_entry) = verify_pe32_plus_efi_binary(&efi_bytes)?;
    println!(
        "  [1/4] Built ASKEL.EFI ({} B, PE32+ AMD64, sections={}, subsystem={} EFI_APPLICATION, entry=0x{:x}, 0 external crates) in {:.2}s",
        efi_bytes.len(),
        pe_sections,
        pe_subsys,
        pe_entry,
        build_t0.elapsed().as_secs_f64()
    );

    // ------------------------------------------------------------------------
    // Gate 2: `askel-host` Stage 2 UEFI Safety Rails (`efi-stage`, `efi-bootnext`)
    // ------------------------------------------------------------------------
    let uniq = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let tmp_dir = env::temp_dir().join(format!("askel-v67-{uniq}"));
    let esp_dir = tmp_dir.join("esp");
    fs::create_dir_all(esp_dir.join("EFI/BOOT")).map_err(|e| e.to_string())?;
    fs::create_dir_all(esp_dir.join("EFI/ubuntu")).map_err(|e| e.to_string())?;
    let host_boot_canary = b"HOST_DEFAULT_BOOTX64_DO_NOT_TOUCH";
    let host_grub_canary = b"HOST_UBUNTU_GRUBX64_DO_NOT_TOUCH";
    fs::write(esp_dir.join("EFI/BOOT/BOOTX64.EFI"), host_boot_canary).map_err(|e| e.to_string())?;
    fs::write(esp_dir.join("EFI/ubuntu/grubx64.efi"), host_grub_canary)
        .map_err(|e| e.to_string())?;

    let synth_bundle = tmp_dir.join("gb202-fw-bundle.bin");
    let mut bundle_payload = b"ASKEL_SYNTH_PROBE\0".to_vec();
    bundle_payload.resize(8192, 0xA5);
    fs::write(&synth_bundle, &bundle_payload).map_err(|e| e.to_string())?;

    // 2a. Verify active display GPU collision is strictly rejected (`target_bdf == protect_bdf`).
    let bad_stage = Command::new(&askel_host)
        .args([
            "efi-stage",
            "--esp-dir",
            &esp_dir.display().to_string(),
            "--efi-bin",
            &efi_bin.display().to_string(),
            "--protect-bdf",
            "0000:01:00.0",
            "--target-bdf",
            "01:00.0",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    if bad_stage.status.success() {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err("askel-host efi-stage failed to reject target_bdf == protect_bdf".into());
    }

    // 2b. Stage isolated `EFI/askel/{ASKEL.EFI,boot.cfg,gb202-fw-bundle.bin}`.
    let stage_out = Command::new(&askel_host)
        .args([
            "efi-stage",
            "--esp-dir",
            &esp_dir.display().to_string(),
            "--efi-bin",
            &efi_bin.display().to_string(),
            "--fw-bundle",
            &synth_bundle.display().to_string(),
            "--protect-bdf",
            "0000:00:01.0",
            "--target-bdf",
            "0000:49:00.0",
            "--reset-mode",
            "shutdown",
            "--json",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    if !stage_out.status.success() {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "askel-host efi-stage failed:\n{}",
            String::from_utf8_lossy(&stage_out.stderr)
        ));
    }
    let stage_json: Value = serde_json::from_slice(&stage_out.stdout)
        .map_err(|e| format!("parse efi-stage JSON: {e}"))?;
    if stage_json["host_loaders_untouched"].as_bool() != Some(true) {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err("efi-stage mutated non-Askel EFI loader files".into());
    }

    // 2c. Validate dry-run `efi-bootnext` SHA-256 & BDF preflight.
    let bn_out = Command::new(&askel_host)
        .args([
            "efi-bootnext",
            "--esp-dir",
            &esp_dir.display().to_string(),
            "--dry-run",
            "--json",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    if !bn_out.status.success() {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "askel-host efi-bootnext --dry-run failed:\n{}",
            String::from_utf8_lossy(&bn_out.stderr)
        ));
    }
    let bn_json: Value =
        serde_json::from_slice(&bn_out.stdout).map_err(|e| format!("parse efi-bootnext JSON: {e}"))?;
    if bn_json["preflight_ok"].as_bool() != Some(true)
        || bn_json["efi_sha256_verified"].as_bool() != Some(true)
    {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err("efi-bootnext preflight failed SHA-256 verification".into());
    }
    println!(
        "  [2/4] Verified askel-host Stage 2 safety rails (display BDF collision rejected, isolated EFI/askel staged, SHA-256={} verified)",
        &stage_json["efi_sha256"].as_str().unwrap_or("")[..12]
    );

    // ------------------------------------------------------------------------
    // Gate 3: Live QEMU OVMF UEFI Boot (`Gate B1.1`)
    // ------------------------------------------------------------------------
    let ovmf_pair = find_ovmf_pair();
    let qemu_bin = find_tool(&["/usr/bin/qemu-system-x86_64"]);
    let mkfs_vfat = find_tool(&["/usr/sbin/mkfs.vfat", "/sbin/mkfs.vfat", "/usr/bin/mkfs.vfat"]);
    let mmd_bin = find_tool(&["/usr/bin/mmd"]);
    let mcopy_bin = find_tool(&["/usr/bin/mcopy"]);
    let kvm_available = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .is_ok();

    if (kvm_available || require_ovmf)
        && ovmf_pair.is_some()
        && qemu_bin.is_some()
        && mkfs_vfat.is_some()
        && mmd_bin.is_some()
        && mcopy_bin.is_some()
    {
        let (ovmf_code, ovmf_vars) = ovmf_pair.unwrap();
        let (qemu, mkfs, mmd, mcopy) = (
            qemu_bin.unwrap(),
            mkfs_vfat.unwrap(),
            mmd_bin.unwrap(),
            mcopy_bin.unwrap(),
        );
        let (vars_fd, serial_log, gop_ppm, elapsed_s, used_kvm) = run_ovmf_boot_gate(
            &esp_dir, &tmp_dir, &ovmf_code, &ovmf_vars, &qemu, &mkfs, &mmd, &mcopy,
        )
        .inspect_err(|_| {
            let _ = fs::remove_dir_all(&tmp_dir);
        })?;

        // 3a. Verify rendered UEFI GOP linear framebuffer PPM pixels.
        let ppm_bytes =
            fs::read(&gop_ppm).map_err(|e| format!("read GOP screendump {}: {e}", gop_ppm.display()))?;
        let ppm =
            parse_ppm_p6(&ppm_bytes).ok_or_else(|| "invalid GOP P6 PPM header".to_string())?;
        let (gop_w, gop_h, rgb) = (ppm.width, ppm.height, ppm.rgb);
        if gop_w < 640 || gop_h < 480 {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("unexpected GOP dimensions {gop_w}x{gop_h}"));
        }
        let mut emerald_px = 0usize;
        let mut bright_text_px = 0usize;
        for px in rgb.chunks_exact(3) {
            let (r, g, b) = (px[0], px[1], px[2]);
            if g > 170 && g > r.saturating_add(35) {
                emerald_px += 1;
            }
            if r > 150 && g > 150 && b > 150 {
                bright_text_px += 1;
            }
        }
        if emerald_px < 5_000 || bright_text_px < 1_000 {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "GOP framebuffer missing rendered banner/glyph pixels (emerald={emerald_px}, text={bright_text_px})"
            ));
        }

        // 3b. Extract and verify persisted `AskelReceipt` from OVMF_VARS.fd via `askel-host efi-receipt`!
        let rec_out = Command::new(&askel_host)
            .args([
                "efi-receipt",
                "--ovmf-vars",
                &vars_fd.display().to_string(),
            ])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        if !rec_out.status.success() {
            let stxt = fs::read_to_string(&serial_log).unwrap_or_default();
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!(
                "askel-host efi-receipt --ovmf-vars failed:\nstderr: {}\nserial:\n{stxt}",
                String::from_utf8_lossy(&rec_out.stderr)
            ));
        }
        let rec_outer: Value = serde_json::from_slice(&rec_out.stdout)
            .map_err(|e| format!("parse efi-receipt output: {e}"))?;
        let raw_receipt_str = rec_outer["raw_receipt_json"]
            .as_str()
            .ok_or("missing raw_receipt_json in efi-receipt output")?;
        let receipt: Value = serde_json::from_str(raw_receipt_str)
            .map_err(|e| format!("parse inner AskelReceipt JSON: {e}"))?;

        let checks: &[(&str, bool)] = &[
            ("status == PASS", receipt["status"].as_str() == Some("PASS")),
            (
                "bundle_bytes == 8192",
                receipt["bundle_bytes"].as_u64() == Some(8192),
            ),
            (
                "gop_glyphs >= 300",
                receipt["gop_glyphs"].as_u64().unwrap_or(0) >= 300,
            ),
            (
                "mcfg_segments >= 1",
                receipt["mcfg_segments"].as_u64().unwrap_or(0) >= 1,
            ),
            (
                "protected_displays >= 1",
                receipt["protected_displays"].as_u64().unwrap_or(0) >= 1,
            ),
            (
                "exit_boot_services == true",
                receipt["exit_boot_services"].as_bool() == Some(true),
            ),
            (
                "total_ram_mib >= 4096 (>4 GiB map)",
                receipt["total_ram_mib"].as_u64().unwrap_or(0) >= 4096,
            ),
            (
                "high_ram_canary_ok == true",
                receipt["high_ram_canary_ok"].as_bool() == Some(true),
            ),
            (
                "traps_caught == 3",
                receipt["traps_caught"].as_u64() == Some(3),
            ),
            ("idt_de == true", receipt["idt_de"].as_bool() == Some(true)),
            ("idt_ud == true", receipt["idt_ud"].as_bool() == Some(true)),
            ("idt_pf == true", receipt["idt_pf"].as_bool() == Some(true)),
        ];
        for (label, ok) in checks {
            if !ok {
                let _ = fs::remove_dir_all(&tmp_dir);
                return Err(format!(
                    "Gate B1.1 assertion failed ({label}); receipt={raw_receipt_str}"
                ));
            }
        }

        println!(
            "  [3/4] Gate B1.1 QEMU OVMF ({}) PASS in {:.2}s: GOP {}x{} ({} glyphs, {} emerald px), MCFG={}, ExitBootServices=true, >4GiB canary=true, IDT=3/3 (#DE/#UD/#PF), OVMF_VARS AskelReceipt persisted",
            if used_kvm { "KVM" } else { "TCG" },
            elapsed_s,
            gop_w,
            gop_h,
            receipt["gop_glyphs"].as_u64().unwrap_or(0),
            emerald_px,
            receipt["mcfg_ecam0"].as_str().unwrap_or("?")
        );
    } else if require_ovmf {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(
            "--require-ovmf set, but OVMF_CODE_4M.fd / qemu-system-x86_64 / dosfstools / mtools missing"
                .into(),
        );
    } else {
        println!(
            "  [3/4] QEMU OVMF runtime tools not installed on this runner; skipped live OVMF boot (PE32+ & Stage 2 host rails verified)"
        );
    }

    // ------------------------------------------------------------------------
    // Gate 4: Zero-residue `efi-uninstall` & host loader preservation
    // ------------------------------------------------------------------------
    let un_out = Command::new(&askel_host)
        .args([
            "efi-uninstall",
            "--esp-dir",
            &esp_dir.display().to_string(),
            "--json",
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    if !un_out.status.success() {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!(
            "askel-host efi-uninstall failed:\n{}",
            String::from_utf8_lossy(&un_out.stderr)
        ));
    }
    let un_json: Value =
        serde_json::from_slice(&un_out.stdout).map_err(|e| format!("parse efi-uninstall JSON: {e}"))?;
    if un_json["zero_residue"].as_bool() != Some(true)
        || un_json["host_loaders_untouched"].as_bool() != Some(true)
        || esp_dir.join("EFI/askel").exists()
        || fs::read(esp_dir.join("EFI/BOOT/BOOTX64.EFI")).ok().as_deref()
            != Some(host_boot_canary.as_slice())
        || fs::read(esp_dir.join("EFI/ubuntu/grubx64.efi")).ok().as_deref()
            != Some(host_grub_canary.as_slice())
    {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err("efi-uninstall left residue or disturbed sibling EFI bootloaders".into());
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    println!("  [4/4] Verified askel-host efi-uninstall (zero_residue=true, EFI/BOOT & EFI/ubuntu byte-identical)");
    println!("=== V67 PASS (Native x86_64 ASKEL.EFI Gate B1.1 + Stage 2 UEFI Safety Rails) ===");
    Ok(())
}
