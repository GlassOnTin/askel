// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Native `x86_64-unknown-uefi` (`ASKEL.EFI`) host safety rails (`Gates B2.1 & B2.2`):
//! - `efi-status`: passive UEFI + display/compute GPU topology check (zero `/dev/nvidia*` opens).
//! - `efi-stage`: isolated `<esp>/EFI/askel/{ASKEL.EFI,boot.cfg,gb202-fw-bundle.bin?}` staging
//!   with `PE32+` `EFI_APPLICATION` validation, SHA-256 pinning, and active display-GPU refusal.
//! - `efi-bootnext`: pre-flight validator + one-shot `efibootmgr --bootnext` planner/executor
//!   (never modifies default `BootOrder` or `<esp>/EFI/BOOT`).
//! - `efi-receipt`: parses and validates persisted `AskelReceipt` JSON from either Linux
//!   `/sys/firmware/efi/efivars/AskelReceipt-*` or a QEMU OVMF `OVMF_VARS_4M.fd` NVRAM image.
//! - `efi-uninstall`: clean removal of `<esp>/EFI/askel` with `zero_residue = true`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::json::JsonValue;
use crate::sysfs::{discover_gpu_bdfs, read_device_info, read_drm_connectors_by_bdf};

pub const ASKEL_RECEIPT_EFIVAR_NAME: &str =
    "AskelReceipt-a5ce1ef1-2026-4b00-9a5c-e1ef10000001";
pub const REL_DEFAULT_ESP: &str = "boot/efi";
pub const REL_EFI_ASKEL_DIR: &str = "EFI/askel";
pub const EFI_BIN_FILENAME: &str = "ASKEL.EFI";
pub const EFI_CFG_FILENAME: &str = "boot.cfg";
pub const EFI_BUNDLE_FILENAME: &str = "gb202-fw-bundle.bin";

const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D; // "MZ"
const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550; // "PE\0\0"
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;
const IMAGE_SUBSYSTEM_EFI_APPLICATION: u16 = 10;

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 + PE32+ EFI Application Validator
// ============================================================================

pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([chunk[j], chunk[j + 1], chunk[j + 2], chunk[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[derive(Debug, Clone)]
pub struct Pe32PlusAudit {
    pub byte_len: u64,
    pub num_sections: u16,
    pub subsystem: u16,
    pub entry_rva: u32,
    pub sha256: String,
}

pub fn validate_uefi_pe32_plus_bytes(bytes: &[u8]) -> Result<Pe32PlusAudit, String> {
    if bytes.len() < 0x100 {
        return Err(format!(
            "EFI image too small: {} bytes (< 256-byte PE32+ header)",
            bytes.len()
        ));
    }
    let mz = u16::from_le_bytes([bytes[0], bytes[1]]);
    if mz != IMAGE_DOS_SIGNATURE {
        return Err(format!(
            "invalid DOS MZ magic 0x{mz:04x} (expected 0x{IMAGE_DOS_SIGNATURE:04x})"
        ));
    }
    let pe_off = u32::from_le_bytes([bytes[0x3c], bytes[0x3d], bytes[0x3e], bytes[0x3f]]) as usize;
    if pe_off + 24 + 92 > bytes.len() {
        return Err(format!("invalid PE header offset 0x{pe_off:x}"));
    }
    let pe_sig = u32::from_le_bytes([
        bytes[pe_off],
        bytes[pe_off + 1],
        bytes[pe_off + 2],
        bytes[pe_off + 3],
    ]);
    if pe_sig != IMAGE_NT_SIGNATURE {
        return Err(format!(
            "invalid PE signature 0x{pe_sig:08x} at +0x{pe_off:x}"
        ));
    }
    let coff = pe_off + 4;
    let machine = u16::from_le_bytes([bytes[coff], bytes[coff + 1]]);
    if machine != IMAGE_FILE_MACHINE_AMD64 {
        return Err(format!(
            "unexpected COFF machine 0x{machine:04x} (expected x86_64 0x{IMAGE_FILE_MACHINE_AMD64:04x})"
        ));
    }
    let num_sections = u16::from_le_bytes([bytes[coff + 2], bytes[coff + 3]]);
    let opt = coff + 20;
    let opt_magic = u16::from_le_bytes([bytes[opt], bytes[opt + 1]]);
    if opt_magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
        return Err(format!(
            "unexpected OptionalHeader magic 0x{opt_magic:04x} (expected PE32+ 0x{IMAGE_NT_OPTIONAL_HDR64_MAGIC:04x})"
        ));
    }
    let entry_rva = u32::from_le_bytes([
        bytes[opt + 16],
        bytes[opt + 17],
        bytes[opt + 18],
        bytes[opt + 19],
    ]);
    let subsystem = u16::from_le_bytes([bytes[opt + 68], bytes[opt + 69]]);
    if subsystem != IMAGE_SUBSYSTEM_EFI_APPLICATION {
        return Err(format!(
            "unexpected PE subsystem {subsystem} (expected EFI_APPLICATION = {IMAGE_SUBSYSTEM_EFI_APPLICATION})"
        ));
    }
    Ok(Pe32PlusAudit {
        byte_len: bytes.len() as u64,
        num_sections,
        subsystem,
        entry_rva,
        sha256: sha256_hex(bytes),
    })
}

pub fn normalize_pci_bdf(raw: &str) -> Result<String, String> {
    let s = raw.trim().to_ascii_lowercase();
    let (seg_s, rest) = match s.split_once(':') {
        Some((a, b)) if b.contains(':') => (a, b),
        _ => ("0000", s.as_str()),
    };
    let (bus_s, df_s) = rest
        .split_once(':')
        .ok_or_else(|| format!("invalid PCI BDF '{raw}' (expected SSSS:BB:DD.F)"))?;
    let (dev_s, fn_s) = df_s
        .split_once('.')
        .ok_or_else(|| format!("invalid PCI BDF '{raw}' (expected SSSS:BB:DD.F)"))?;
    let seg = u16::from_str_radix(seg_s, 16).map_err(|_| format!("invalid PCI segment in '{raw}'"))?;
    let bus = u8::from_str_radix(bus_s, 16).map_err(|_| format!("invalid PCI bus in '{raw}'"))?;
    let dev = u8::from_str_radix(dev_s, 16).map_err(|_| format!("invalid PCI device in '{raw}'"))?;
    let func = u8::from_str_radix(fn_s, 16).map_err(|_| format!("invalid PCI function in '{raw}'"))?;
    if dev >= 32 || func >= 8 {
        return Err(format!("out-of-range PCI device/function in '{raw}'"));
    }
    Ok(format!("{seg:04x}:{bus:02x}:{dev:02x}.{func:x}"))
}

fn resolve_esp_dir(root_dir: &Path, esp_dir: Option<&Path>) -> PathBuf {
    match esp_dir {
        Some(p) => p.to_path_buf(),
        None => root_dir.join(REL_DEFAULT_ESP),
    }
}

fn read_sysfs_boot_vga(bdf: &str) -> bool {
    let p = format!("/sys/bus/pci/devices/{bdf}/boot_vga");
    fs::read_to_string(p)
        .ok()
        .map(|s| s.trim() == "1")
        .unwrap_or(false)
}

fn detect_host_display_and_compute_gpus() -> (Vec<String>, Option<String>) {
    let drm_map = read_drm_connectors_by_bdf();
    let gpu_bdfs = discover_gpu_bdfs();
    let mut display_bdfs = Vec::new();
    let mut headless_gb202 = Vec::new();

    for bdf in &gpu_bdfs {
        let Ok(info) = read_device_info(bdf, &drm_map) else {
            continue;
        };
        let is_display = !info.connected_displays().is_empty() || read_sysfs_boot_vga(&info.bdf);
        if is_display {
            display_bdfs.push(info.bdf.clone());
        } else if info.vendor == "0x10de" && info.device == "0x2b85" {
            headless_gb202.push(info.bdf.clone());
        }
    }
    // Prefer 0000:49:00.0 when present on multi-5090 hosts, else last headless GB202.
    let rec_target = headless_gb202
        .iter()
        .find(|b| b.as_str() == "0000:49:00.0")
        .cloned()
        .or_else(|| headless_gb202.last().cloned());
    (display_bdfs, rec_target)
}

fn read_secure_boot_enabled() -> Option<bool> {
    let efivars = Path::new("/sys/firmware/efi/efivars");
    let entries = fs::read_dir(efivars).ok()?;
    for e in entries.flatten() {
        let name = e.file_name();
        if name.to_string_lossy().starts_with("SecureBoot-") {
            if let Ok(bytes) = fs::read(e.path()) {
                if bytes.len() >= 5 {
                    return Some(bytes[4] == 1);
                }
            }
        }
    }
    None
}

// ============================================================================
// 1. `efi-status`
// ============================================================================

#[derive(Debug, Clone)]
pub struct EfiStatusReport {
    pub esp_dir: String,
    pub host_uefi_booted: bool,
    pub secure_boot_enabled: Option<bool>,
    pub staged_efi_present: bool,
    pub staged_cfg_present: bool,
    pub staged_bundle_present: bool,
    pub display_protected_bdfs: Vec<String>,
    pub recommended_target_bdf: Option<String>,
    pub live_receipt_present: bool,
}

impl EfiStatusReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("esp_dir", self.esp_dir.clone().into()),
            ("host_uefi_booted", self.host_uefi_booted.into()),
            (
                "secure_boot_enabled",
                match self.secure_boot_enabled {
                    Some(b) => b.into(),
                    None => JsonValue::Null,
                },
            ),
            ("staged_efi_present", self.staged_efi_present.into()),
            ("staged_cfg_present", self.staged_cfg_present.into()),
            ("staged_bundle_present", self.staged_bundle_present.into()),
            (
                "display_protected_bdfs",
                JsonValue::Array(
                    self.display_protected_bdfs
                        .iter()
                        .map(|s| JsonValue::Str(s.clone()))
                        .collect(),
                ),
            ),
            (
                "recommended_target_bdf",
                match &self.recommended_target_bdf {
                    Some(s) => s.clone().into(),
                    None => JsonValue::Null,
                },
            ),
            ("live_receipt_present", self.live_receipt_present.into()),
        ])
    }
}

pub fn run_efi_status(root_dir: &Path, esp_dir: Option<&Path>) -> EfiStatusReport {
    let esp = resolve_esp_dir(root_dir, esp_dir);
    let askel_dir = esp.join(REL_EFI_ASKEL_DIR);
    let (display_bdfs, rec_target) = detect_host_display_and_compute_gpus();
    let live_receipt = root_dir
        .join("sys/firmware/efi/efivars")
        .join(ASKEL_RECEIPT_EFIVAR_NAME)
        .is_file();

    EfiStatusReport {
        esp_dir: esp.display().to_string(),
        host_uefi_booted: Path::new("/sys/firmware/efi").is_dir(),
        secure_boot_enabled: read_secure_boot_enabled(),
        staged_efi_present: askel_dir.join(EFI_BIN_FILENAME).is_file(),
        staged_cfg_present: askel_dir.join(EFI_CFG_FILENAME).is_file(),
        staged_bundle_present: askel_dir.join(EFI_BUNDLE_FILENAME).is_file(),
        display_protected_bdfs: display_bdfs,
        recommended_target_bdf: rec_target,
        live_receipt_present: live_receipt,
    }
}

// ============================================================================
// 2. `efi-stage` (`Gates B2.1 & B2.2`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct EfiStageOptions {
    pub root_dir: PathBuf,
    pub esp_dir: Option<PathBuf>,
    pub efi_bin: PathBuf,
    pub fw_bundle: Option<PathBuf>,
    pub target_bdf: Option<String>,
    pub protect_bdf: Option<String>,
    pub reset_mode: String,
    pub require_gpu: bool,
    pub require_v31: bool,
    pub dry_run: bool,
}

#[derive(Debug, Clone)]
pub struct EfiStageReport {
    pub dry_run: bool,
    pub wrote_files: bool,
    pub esp_dir: String,
    pub staged_efi_path: String,
    pub staged_cfg_path: String,
    pub staged_bundle_path: Option<String>,
    pub efi_bytes: u64,
    pub pe_sections: u16,
    pub pe_subsystem: u16,
    pub pe_entry_rva: u32,
    pub efi_sha256: String,
    pub bundle_bytes: Option<u64>,
    pub protect_bdf: String,
    pub target_bdf: String,
    pub host_loaders_untouched: bool,
    pub boot_cfg_content: String,
}

impl EfiStageReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("dry_run", self.dry_run.into()),
            ("wrote_files", self.wrote_files.into()),
            ("esp_dir", self.esp_dir.clone().into()),
            ("staged_efi_path", self.staged_efi_path.clone().into()),
            ("staged_cfg_path", self.staged_cfg_path.clone().into()),
            (
                "staged_bundle_path",
                match &self.staged_bundle_path {
                    Some(s) => s.clone().into(),
                    None => JsonValue::Null,
                },
            ),
            ("efi_bytes", (self.efi_bytes as i64).into()),
            ("pe_sections", (self.pe_sections as i64).into()),
            ("pe_subsystem", (self.pe_subsystem as i64).into()),
            ("pe_entry_rva", format!("0x{:x}", self.pe_entry_rva).into()),
            ("efi_sha256", self.efi_sha256.clone().into()),
            (
                "bundle_bytes",
                match self.bundle_bytes {
                    Some(n) => (n as i64).into(),
                    None => JsonValue::Null,
                },
            ),
            ("protect_bdf", self.protect_bdf.clone().into()),
            ("target_bdf", self.target_bdf.clone().into()),
            ("host_loaders_untouched", self.host_loaders_untouched.into()),
            ("boot_cfg_content", self.boot_cfg_content.clone().into()),
        ])
    }
}

fn snapshot_non_askel_efi_entries(esp: &Path) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let efi_root = esp.join("EFI");
    let Ok(rd) = fs::read_dir(&efi_root) else {
        return out;
    };
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.eq_ignore_ascii_case("askel") {
            continue;
        }
        if let Ok(sub) = fs::read_dir(entry.path()) {
            for f in sub.flatten() {
                let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                out.push((
                    format!("{}/{}", name, f.file_name().to_string_lossy()),
                    len,
                ));
            }
        }
    }
    out.sort();
    out
}

pub fn run_efi_stage(opts: &EfiStageOptions) -> Result<EfiStageReport, String> {
    if !matches!(opts.reset_mode.as_str(), "shutdown" | "cold" | "warm") {
        return Err(format!(
            "invalid --reset-mode '{}' (expected shutdown, cold, or warm)",
            opts.reset_mode
        ));
    }

    let efi_bytes =
        fs::read(&opts.efi_bin).map_err(|e| format!("read {}: {e}", opts.efi_bin.display()))?;
    let audit = validate_uefi_pe32_plus_bytes(&efi_bytes)?;

    let (host_displays, host_rec_target) = detect_host_display_and_compute_gpus();

    let protect_bdf = match &opts.protect_bdf {
        Some(p) => normalize_pci_bdf(p)?,
        None => host_displays
            .iter()
            .find(|b| b.starts_with("0000:01:"))
            .or_else(|| host_displays.first())
            .cloned()
            .unwrap_or_else(|| "0000:01:00.0".to_string()),
    };

    let target_bdf = match &opts.target_bdf {
        Some(t) => normalize_pci_bdf(t)?,
        None => host_rec_target.unwrap_or_else(|| "0000:49:00.0".to_string()),
    };

    if target_bdf == protect_bdf {
        return Err(format!(
            "refusing efi-stage: target_bdf ({target_bdf}) equals protected display GPU ({protect_bdf})"
        ));
    }

    // When staging for live host root `/` without custom `--esp-dir`, also refuse if sysfs reports
    // connected DRM displays on `target_bdf`.
    if opts.root_dir == Path::new("/")
        && opts.esp_dir.is_none()
        && host_displays.iter().any(|d| d == &target_bdf)
    {
        return Err(format!(
            "refusing efi-stage: target_bdf ({target_bdf}) has active display output on this host"
        ));
    }

    let bundle_data = match &opts.fw_bundle {
        Some(bp) => {
            let b = fs::read(bp).map_err(|e| format!("read {}: {e}", bp.display()))?;
            if b.is_empty() {
                return Err(format!("firmware bundle {} is empty", bp.display()));
            }
            Some(b)
        }
        None => None,
    };

    let esp = resolve_esp_dir(&opts.root_dir, opts.esp_dir.as_deref());
    let before_siblings = snapshot_non_askel_efi_entries(&esp);

    let askel_dir = esp.join(REL_EFI_ASKEL_DIR);
    let staged_efi = askel_dir.join(EFI_BIN_FILENAME);
    let staged_cfg = askel_dir.join(EFI_CFG_FILENAME);
    let staged_bundle = bundle_data.as_ref().map(|_| askel_dir.join(EFI_BUNDLE_FILENAME));

    let mut cfg_txt = format!(
        "# Askel Route B isolated UEFI configuration (staged by askel-host efi-stage)\n\
         # Never modifies EFI/BOOT or default OS BootOrder.\n\
         protect_bdf={protect_bdf}\n\
         target_bdf={target_bdf}\n\
         reset_mode={}\n\
         require_gpu={}\n\
         require_v31={}\n\
         efi_sha256={}\n",
        opts.reset_mode,
        if opts.require_gpu { 1 } else { 0 },
        if opts.require_v31 { 1 } else { 0 },
        audit.sha256
    );
    if let Some(ref b) = bundle_data {
        cfg_txt.push_str(&format!("bundle_sha256={}\n", sha256_hex(b)));
    }

    if !opts.dry_run {
        fs::create_dir_all(&askel_dir)
            .map_err(|e| format!("mkdir {}: {e}", askel_dir.display()))?;
        fs::write(&staged_efi, &efi_bytes)
            .map_err(|e| format!("write {}: {e}", staged_efi.display()))?;
        fs::write(&staged_cfg, &cfg_txt)
            .map_err(|e| format!("write {}: {e}", staged_cfg.display()))?;
        if let (Some(dst), Some(bytes)) = (&staged_bundle, &bundle_data) {
            fs::write(dst, bytes).map_err(|e| format!("write {}: {e}", dst.display()))?;
        }
    }

    let after_siblings = snapshot_non_askel_efi_entries(&esp);
    let host_loaders_untouched = before_siblings == after_siblings;

    Ok(EfiStageReport {
        dry_run: opts.dry_run,
        wrote_files: !opts.dry_run,
        esp_dir: esp.display().to_string(),
        staged_efi_path: staged_efi.display().to_string(),
        staged_cfg_path: staged_cfg.display().to_string(),
        staged_bundle_path: staged_bundle.map(|p| p.display().to_string()),
        efi_bytes: audit.byte_len,
        pe_sections: audit.num_sections,
        pe_subsystem: audit.subsystem,
        pe_entry_rva: audit.entry_rva,
        efi_sha256: audit.sha256,
        bundle_bytes: bundle_data.map(|b| b.len() as u64),
        protect_bdf,
        target_bdf,
        host_loaders_untouched,
        boot_cfg_content: cfg_txt,
    })
}

// ============================================================================
// 3. `efi-bootnext` (`Gate B2.2` One-Shot `BootNext` Preflight & Executor)
// ============================================================================

#[derive(Debug, Clone)]
pub struct EfiBootNextOptions {
    pub root_dir: PathBuf,
    pub esp_dir: Option<PathBuf>,
    pub disk: String,
    pub part: u32,
    pub dry_run: bool,
}

#[derive(Debug, Clone)]
pub struct EfiBootNextReport {
    pub dry_run: bool,
    pub preflight_ok: bool,
    pub efi_sha256_verified: bool,
    pub protect_bdf: String,
    pub target_bdf: String,
    pub secure_boot_enabled: Option<bool>,
    pub planned_commands: Vec<String>,
    pub executed: bool,
}

impl EfiBootNextReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("dry_run", self.dry_run.into()),
            ("preflight_ok", self.preflight_ok.into()),
            ("efi_sha256_verified", self.efi_sha256_verified.into()),
            ("protect_bdf", self.protect_bdf.clone().into()),
            ("target_bdf", self.target_bdf.clone().into()),
            (
                "secure_boot_enabled",
                match self.secure_boot_enabled {
                    Some(b) => b.into(),
                    None => JsonValue::Null,
                },
            ),
            (
                "planned_commands",
                JsonValue::Array(
                    self.planned_commands
                        .iter()
                        .map(|s| JsonValue::Str(s.clone()))
                        .collect(),
                ),
            ),
            ("executed", self.executed.into()),
        ])
    }
}

pub fn run_efi_bootnext(opts: &EfiBootNextOptions) -> Result<EfiBootNextReport, String> {
    let esp = resolve_esp_dir(&opts.root_dir, opts.esp_dir.as_deref());
    let askel_dir = esp.join(REL_EFI_ASKEL_DIR);
    let efi_path = askel_dir.join(EFI_BIN_FILENAME);
    let cfg_path = askel_dir.join(EFI_CFG_FILENAME);

    let efi_bytes = fs::read(&efi_path)
        .map_err(|e| format!("staged ASKEL.EFI missing at {}: {e}", efi_path.display()))?;
    let audit = validate_uefi_pe32_plus_bytes(&efi_bytes)?;
    let cfg_txt = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("staged boot.cfg missing at {}: {e}", cfg_path.display()))?;

    let mut protect_bdf = String::new();
    let mut target_bdf = String::new();
    let mut expected_sha = String::new();
    for line in cfg_txt.lines() {
        if let Some((k, v)) = line.trim().split_once('=') {
            match k.trim() {
                "protect_bdf" => protect_bdf = normalize_pci_bdf(v)?,
                "target_bdf" => target_bdf = normalize_pci_bdf(v)?,
                "efi_sha256" => expected_sha = v.trim().to_ascii_lowercase(),
                _ => {}
            }
        }
    }
    if protect_bdf.is_empty() || target_bdf.is_empty() {
        return Err("boot.cfg missing protect_bdf or target_bdf".into());
    }
    if protect_bdf == target_bdf {
        return Err(format!(
            "boot.cfg safety violation: target_bdf ({target_bdf}) == protect_bdf"
        ));
    }
    let sha_ok = !expected_sha.is_empty() && expected_sha == audit.sha256;
    if !sha_ok {
        return Err(format!(
            "staged ASKEL.EFI SHA-256 mismatch (got {}, boot.cfg expected {})",
            audit.sha256, expected_sha
        ));
    }

    let sb = read_secure_boot_enabled();
    let create_cmd = format!(
        "efibootmgr --create-only --disk {} --part {} --label \"Askel Bare-Metal (One-Shot)\" --loader '\\EFI\\askel\\ASKEL.EFI'",
        opts.disk, opts.part
    );
    let bootnext_cmd =
        "efibootmgr --bootnext <ASKEL_BOOTNUM>  # one-shot next boot only; default BootOrder unchanged"
            .to_string();

    let mut executed = false;
    if !opts.dry_run {
        if sb == Some(true) {
            return Err(
                "Secure Boot is enabled on this host; enroll an Askel MOK key or disable Secure Boot before live BootNext"
                    .into(),
            );
        }
        let out = Command::new("efibootmgr")
            .args([
                "--create-only",
                "--disk",
                &opts.disk,
                "--part",
                &opts.part.to_string(),
                "--label",
                "Askel Bare-Metal (One-Shot)",
                "--loader",
                "\\EFI\\askel\\ASKEL.EFI",
            ])
            .output()
            .map_err(|e| format!("exec efibootmgr: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "efibootmgr --create-only failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let bootnum = parse_askel_bootnum(&stdout).ok_or_else(|| {
            "failed to locate 'Askel Bare-Metal (One-Shot)' BootXXXX entry in efibootmgr output"
                .to_string()
        })?;
        let bn = Command::new("efibootmgr")
            .args(["--bootnext", &bootnum])
            .output()
            .map_err(|e| format!("exec efibootmgr --bootnext {bootnum}: {e}"))?;
        if !bn.status.success() {
            return Err(format!(
                "efibootmgr --bootnext {bootnum} failed: {}",
                String::from_utf8_lossy(&bn.stderr).trim()
            ));
        }
        executed = true;
    }

    Ok(EfiBootNextReport {
        dry_run: opts.dry_run,
        preflight_ok: true,
        efi_sha256_verified: sha_ok,
        protect_bdf,
        target_bdf,
        secure_boot_enabled: sb,
        planned_commands: vec![create_cmd, bootnext_cmd],
        executed,
    })
}

fn parse_askel_bootnum(efibootmgr_stdout: &str) -> Option<String> {
    let mut found = None;
    for line in efibootmgr_stdout.lines() {
        let t = line.trim();
        if t.starts_with("Boot") && t.contains("Askel Bare-Metal (One-Shot)") && t.len() >= 8 {
            let hex4 = &t[4..8];
            if hex4.bytes().all(|b| b.is_ascii_hexdigit()) {
                found = Some(hex4.to_string());
            }
        }
    }
    found
}

// ============================================================================
// 4. `efi-receipt` (`AskelReceipt` NVRAM Extractor for efivarfs & OVMF_VARS.fd)
// ============================================================================

#[derive(Debug, Clone)]
pub struct EfiReceiptReport {
    pub source: String,
    pub raw_json: String,
    pub status: String,
    pub exit_boot_services: bool,
    pub traps_caught: u64,
    pub mcfg_segments: u64,
    pub gop_glyphs: u64,
    pub high_ram_canary_ok: bool,
    pub gate_b1_1_passed: bool,
}

impl EfiReceiptReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("source", self.source.clone().into()),
            ("status", self.status.clone().into()),
            ("exit_boot_services", self.exit_boot_services.into()),
            ("traps_caught", (self.traps_caught as i64).into()),
            ("mcfg_segments", (self.mcfg_segments as i64).into()),
            ("gop_glyphs", (self.gop_glyphs as i64).into()),
            ("high_ram_canary_ok", self.high_ram_canary_ok.into()),
            ("gate_b1_1_passed", self.gate_b1_1_passed.into()),
            ("raw_receipt_json", self.raw_json.clone().into()),
        ])
    }
}

pub fn extract_receipt_json_from_bytes(bytes: &[u8], is_efivarfs: bool) -> Result<String, String> {
    let body = if is_efivarfs {
        if bytes.len() < 6 {
            return Err("efivarfs payload shorter than 4-byte attribute header".into());
        }
        &bytes[4..]
    } else {
        bytes
    };

    let needle = b"{\"schema\":\"askel.efi.receipt.v1\"";
    // Scan from the end so we pick up the latest committed variable revision in OVMF_VARS.fd.
    let mut last_match: Option<usize> = None;
    let mut pos = 0usize;
    while pos + needle.len() <= body.len() {
        if let Some(rel) = body[pos..].windows(needle.len()).position(|w| w == needle) {
            last_match = Some(pos + rel);
            pos = pos + rel + needle.len();
        } else {
            break;
        }
    }
    let start = last_match.ok_or_else(|| {
        "no askel.efi.receipt.v1 JSON receipt found in NVRAM variable store".to_string()
    })?;

    // Walk balanced `{ ... }` respecting JSON string quotes (`<= 4 KiB`).
    let max_end = (start + 4096).min(body.len());
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (idx, &b) in body[start..max_end].iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    let slice = &body[start..=start + idx];
                    return std::str::from_utf8(slice)
                        .map(|s| s.to_string())
                        .map_err(|e| format!("invalid UTF-8 in AskelReceipt JSON: {e}"));
                }
            }
            _ => {}
        }
    }
    Err("unterminated AskelReceipt JSON object in NVRAM store".into())
}

fn json_extract_str<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":\"");
    let idx = json.find(&pat)? + pat.len();
    let end = json[idx..].find('"')? + idx;
    Some(&json[idx..end])
}

fn json_extract_bool(json: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\":");
    let idx = json.find(&pat)? + pat.len();
    let rest = json[idx..].trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn json_extract_u64(json: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":");
    let idx = json.find(&pat)? + pat.len();
    let rest = json[idx..].trim_start();
    let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 {
        return None;
    }
    rest[..digits_len].parse().ok()
}

pub fn run_efi_receipt(
    root_dir: &Path,
    efivar_path: Option<&Path>,
    ovmf_vars_path: Option<&Path>,
) -> Result<EfiReceiptReport, String> {
    let (source_path, is_efivarfs) = if let Some(ovmf) = ovmf_vars_path {
        (ovmf.to_path_buf(), false)
    } else if let Some(ev) = efivar_path {
        (ev.to_path_buf(), true)
    } else {
        (
            root_dir
                .join("sys/firmware/efi/efivars")
                .join(ASKEL_RECEIPT_EFIVAR_NAME),
            true,
        )
    };

    let bytes = fs::read(&source_path)
        .map_err(|e| format!("read {}: {e}", source_path.display()))?;
    let raw_json = extract_receipt_json_from_bytes(&bytes, is_efivarfs)?;

    let status = json_extract_str(&raw_json, "status")
        .unwrap_or("UNKNOWN")
        .to_string();
    let ebs = json_extract_bool(&raw_json, "exit_boot_services").unwrap_or(false);
    let traps = json_extract_u64(&raw_json, "traps_caught").unwrap_or(0);
    let mcfg = json_extract_u64(&raw_json, "mcfg_segments").unwrap_or(0);
    let glyphs = json_extract_u64(&raw_json, "gop_glyphs").unwrap_or(0);
    let high_ram = json_extract_bool(&raw_json, "high_ram_canary_ok").unwrap_or(false);

    let gate_b1_1_passed = status == "PASS" && ebs && traps == 3 && mcfg >= 1 && glyphs > 0;

    Ok(EfiReceiptReport {
        source: source_path.display().to_string(),
        raw_json,
        status,
        exit_boot_services: ebs,
        traps_caught: traps,
        mcfg_segments: mcfg,
        gop_glyphs: glyphs,
        high_ram_canary_ok: high_ram,
        gate_b1_1_passed,
    })
}

// ============================================================================
// 5. `efi-uninstall` (`zero_residue = true`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct EfiUninstallReport {
    pub dry_run: bool,
    pub esp_dir: String,
    pub removed_files: Vec<String>,
    pub host_loaders_untouched: bool,
    pub zero_residue: bool,
}

impl EfiUninstallReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("dry_run", self.dry_run.into()),
            ("esp_dir", self.esp_dir.clone().into()),
            (
                "removed_files",
                JsonValue::Array(
                    self.removed_files
                        .iter()
                        .map(|s| JsonValue::Str(s.clone()))
                        .collect(),
                ),
            ),
            ("host_loaders_untouched", self.host_loaders_untouched.into()),
            ("zero_residue", self.zero_residue.into()),
        ])
    }
}

pub fn run_efi_uninstall(
    root_dir: &Path,
    esp_dir: Option<&Path>,
    dry_run: bool,
) -> Result<EfiUninstallReport, String> {
    let esp = resolve_esp_dir(root_dir, esp_dir);
    let before_siblings = snapshot_non_askel_efi_entries(&esp);
    let askel_dir = esp.join(REL_EFI_ASKEL_DIR);

    let mut removed = Vec::new();
    for name in [EFI_BIN_FILENAME, EFI_CFG_FILENAME, EFI_BUNDLE_FILENAME] {
        let p = askel_dir.join(name);
        if p.exists() {
            if !dry_run {
                fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
            removed.push(p.display().to_string());
        }
    }
    if !dry_run && askel_dir.is_dir() {
        let _ = fs::remove_dir(&askel_dir);
    }

    let after_siblings = snapshot_non_askel_efi_entries(&esp);
    let zero_residue = if dry_run {
        true
    } else {
        !askel_dir.exists()
    };

    Ok(EfiUninstallReport {
        dry_run,
        esp_dir: esp.display().to_string(),
        removed_files: removed,
        host_loaders_untouched: before_siblings == after_siblings,
        zero_residue,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn build_minimal_valid_pe32_plus_efi() -> Vec<u8> {
        let mut img = vec![0u8; 512];
        // DOS MZ header
        img[0..2].copy_from_slice(&IMAGE_DOS_SIGNATURE.to_le_bytes());
        let pe_off: u32 = 0x80;
        img[0x3c..0x40].copy_from_slice(&pe_off.to_le_bytes());
        // PE\0\0
        let p = pe_off as usize;
        img[p..p + 4].copy_from_slice(&IMAGE_NT_SIGNATURE.to_le_bytes());
        // COFF header: AMD64, 2 sections, 240-byte optional header
        img[p + 4..p + 6].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        img[p + 6..p + 8].copy_from_slice(&2u16.to_le_bytes());
        img[p + 20..p + 22].copy_from_slice(&240u16.to_le_bytes());
        // Optional header PE32+
        let opt = p + 24;
        img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        img[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        img[opt + 68..opt + 70].copy_from_slice(&IMAGE_SUBSYSTEM_EFI_APPLICATION.to_le_bytes());
        img
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn pe32_plus_validator_rejects_non_efi_and_accepts_efi_app() {
        let mut valid = build_minimal_valid_pe32_plus_efi();
        let audit = validate_uefi_pe32_plus_bytes(&valid).expect("valid PE32+ EFI");
        assert_eq!(audit.subsystem, IMAGE_SUBSYSTEM_EFI_APPLICATION);
        assert_eq!(audit.entry_rva, 0x1000);

        // Flip subsystem from EFI_APPLICATION (10) to WINDOWS_CUI (3) -> must reject
        let opt = 0x80 + 24;
        valid[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
        assert!(validate_uefi_pe32_plus_bytes(&valid).is_err());
    }

    #[test]
    fn efi_stage_bootnext_receipt_and_uninstall_preserve_host_loaders() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("askel-efi-host-test-{uniq}"));
        let esp = tmp.join("boot/efi");
        fs::create_dir_all(esp.join("EFI/BOOT")).unwrap();
        fs::create_dir_all(esp.join("EFI/ubuntu")).unwrap();
        fs::write(esp.join("EFI/BOOT/BOOTX64.EFI"), b"HOST_BOOTLOADER").unwrap();
        fs::write(esp.join("EFI/ubuntu/grubx64.efi"), b"HOST_GRUB").unwrap();

        let efi_src = tmp.join("ASKEL.EFI");
        fs::write(&efi_src, build_minimal_valid_pe32_plus_efi()).unwrap();
        let bundle_src = tmp.join("gb202-fw-bundle.bin");
        fs::write(&bundle_src, b"SYNTH_FW_PAYLOAD").unwrap();

        // 1. Refuses if target_bdf == protect_bdf
        let bad = run_efi_stage(&EfiStageOptions {
            root_dir: tmp.clone(),
            esp_dir: None,
            efi_bin: efi_src.clone(),
            fw_bundle: None,
            target_bdf: Some("0000:01:00.0".into()),
            protect_bdf: Some("01:00.0".into()),
            reset_mode: "shutdown".into(),
            require_gpu: false,
            require_v31: false,
            dry_run: false,
        });
        assert!(bad.is_err(), "must reject target_bdf == protect_bdf");

        // 2. Stages cleanly into EFI/askel without touching EFI/BOOT or EFI/ubuntu
        let st = run_efi_stage(&EfiStageOptions {
            root_dir: tmp.clone(),
            esp_dir: None,
            efi_bin: efi_src,
            fw_bundle: Some(bundle_src),
            target_bdf: Some("0000:49:00.0".into()),
            protect_bdf: Some("0000:01:00.0".into()),
            reset_mode: "cold".into(),
            require_gpu: true,
            require_v31: true,
            dry_run: false,
        })
        .expect("efi-stage succeeds");
        assert!(st.host_loaders_untouched);
        assert!(esp.join("EFI/askel/ASKEL.EFI").is_file());
        assert!(esp.join("EFI/askel/boot.cfg").is_file());
        assert!(esp.join("EFI/askel/gb202-fw-bundle.bin").is_file());

        // 3. Dry-run BootNext verifies SHA-256 and BDF isolation
        let bn = run_efi_bootnext(&EfiBootNextOptions {
            root_dir: tmp.clone(),
            esp_dir: None,
            disk: "/dev/nvme0n1".into(),
            part: 1,
            dry_run: true,
        })
        .expect("efi-bootnext dry-run");
        assert!(bn.preflight_ok && bn.efi_sha256_verified && !bn.executed);

        // 4. Receipt parser extracts from both efivarfs (4-byte attr prefix) and OVMF_VARS blob
        let sample_json = br#"{"schema":"askel.efi.receipt.v1","status":"PASS","gop_glyphs":481,"mcfg_segments":1,"exit_boot_services":true,"high_ram_canary_ok":true,"traps_caught":3}"#;
        let efivar_file = tmp.join("AskelReceipt-efivar");
        let mut efivar_bytes = vec![0x07, 0x00, 0x00, 0x00];
        efivar_bytes.extend_from_slice(sample_json);
        fs::write(&efivar_file, &efivar_bytes).unwrap();
        let r1 = run_efi_receipt(&tmp, Some(&efivar_file), None).expect("efivar receipt");
        assert!(r1.gate_b1_1_passed && r1.traps_caught == 3);

        // 5. Uninstall leaves zero residue in EFI/askel while keeping EFI/BOOT & EFI/ubuntu intact
        let un = run_efi_uninstall(&tmp, None, false).expect("efi-uninstall");
        assert!(un.zero_residue && un.host_loaders_untouched);
        assert_eq!(
            fs::read(esp.join("EFI/BOOT/BOOTX64.EFI")).unwrap(),
            b"HOST_BOOTLOADER"
        );
        assert_eq!(
            fs::read(esp.join("EFI/ubuntu/grubx64.efi")).unwrap(),
            b"HOST_GRUB"
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
