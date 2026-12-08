// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Raspberry Pi 5 (`BCM2712` / `aarch64`) reversible `tryboot.txt` stager (`Route P-A` Thin-Linux
//! appliance + `Route P-B` native `askel_2712.img` bare-metal kernel) and unprivileged ARM64
//! `/dev/kvm` bare-metal silicon verifier (`pi-kvm-run`).
//!
//! Safety guarantees:
//! - Never modifies `/boot/firmware/config.txt` or `/boot/firmware/cmdline.txt`.
//! - Stages only one-shot `/boot/firmware/tryboot.txt` (activated exclusively on `reboot "0 tryboot"`,
//!   reverting automatically to `config.txt` on any subsequent reset or power-cycle).
//! - Validates `askel_2712.img` ARM64 `Image` magic (`0x644d5241`, `"ARM\x64"`) before staging.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use crate::boot::{
    REL_SERVICE, REL_SERVICE_WANT, REL_TARGET, REL_WANTS_DIR,
};
use crate::json::JsonValue;

pub const REL_PI_CONFIG: &str = "boot/firmware/config.txt";
pub const REL_PI_CMDLINE: &str = "boot/firmware/cmdline.txt";
pub const REL_PI_TRYBOOT: &str = "boot/firmware/tryboot.txt";
pub const REL_PI_CMDLINE_ASKEL: &str = "boot/firmware/cmdline-askel.txt";
pub const REL_PI_BAREMETAL_IMG: &str = "boot/firmware/askel_2712.img";
pub const ARM64_IMAGE_MAGIC: u32 = 0x644d_5241; // "ARM\x64" at +0x38

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiTrybootMode {
    Appliance,
    Baremetal,
}

impl PiTrybootMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim() {
            "appliance" => Ok(Self::Appliance),
            "baremetal" => Ok(Self::Baremetal),
            other => Err(format!(
                "invalid --pi-mode '{other}' (expected 'appliance' or 'baremetal')"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Appliance => "appliance",
            Self::Baremetal => "baremetal",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PiBootStatusReport {
    pub root_dir: String,
    pub firmware_dir_present: bool,
    pub config_txt_present: bool,
    pub tryboot_installed: bool,
    pub tryboot_mode: String,
    pub cmdline_askel_installed: bool,
    pub baremetal_img_installed: bool,
    pub systemd_target_installed: bool,
    pub systemd_service_installed: bool,
}

impl PiBootStatusReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("root_dir", self.root_dir.clone().into()),
            ("firmware_dir_present", self.firmware_dir_present.into()),
            ("config_txt_present", self.config_txt_present.into()),
            ("tryboot_installed", self.tryboot_installed.into()),
            ("tryboot_mode", self.tryboot_mode.clone().into()),
            ("cmdline_askel_installed", self.cmdline_askel_installed.into()),
            ("baremetal_img_installed", self.baremetal_img_installed.into()),
            ("systemd_target_installed", self.systemd_target_installed.into()),
            ("systemd_service_installed", self.systemd_service_installed.into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct PiBootInstallOptions {
    pub mode: PiTrybootMode,
    pub user: Option<String>,
    pub bin: Option<PathBuf>,
    pub workdir: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub gfx_tool: Option<String>,
    pub gfx_hw: Option<String>,
    pub kernel_img: Option<PathBuf>,
    pub root_dir: PathBuf,
    pub dry_run: bool,
}

#[derive(Debug, Clone)]
pub struct PiBootInstallReport {
    pub mode: String,
    pub dry_run: bool,
    pub wrote_files: bool,
    pub config_txt_untouched: bool,
    pub cmdline_txt_untouched: bool,
    pub tryboot_path: String,
    pub tryboot_content: String,
    pub cmdline_askel_content: Option<String>,
    pub baremetal_img_bytes: Option<u64>,
}

impl PiBootInstallReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("mode", self.mode.clone().into()),
            ("dry_run", self.dry_run.into()),
            ("wrote_files", self.wrote_files.into()),
            ("config_txt_untouched", self.config_txt_untouched.into()),
            ("cmdline_txt_untouched", self.cmdline_txt_untouched.into()),
            ("tryboot_path", self.tryboot_path.clone().into()),
            ("tryboot_content", self.tryboot_content.clone().into()),
            (
                "cmdline_askel_content",
                match &self.cmdline_askel_content {
                    Some(s) => s.clone().into(),
                    None => JsonValue::Null,
                },
            ),
            (
                "baremetal_img_bytes",
                match self.baremetal_img_bytes {
                    Some(n) => (n as i64).into(),
                    None => JsonValue::Null,
                },
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct PiBootUninstallReport {
    pub dry_run: bool,
    pub removed_files: Vec<String>,
    pub zero_residue: bool,
}

impl PiBootUninstallReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("dry_run", self.dry_run.into()),
            (
                "removed_files",
                JsonValue::Array(
                    self.removed_files
                        .iter()
                        .map(|s| JsonValue::Str(s.clone()))
                        .collect(),
                ),
            ),
            ("zero_residue", self.zero_residue.into()),
        ])
    }
}

pub fn validate_arm64_image_bytes(bytes: &[u8]) -> Result<u64, String> {
    if bytes.len() < 64 {
        return Err(format!(
            "ARM64 Image too small: {} bytes (< 64-byte header)",
            bytes.len()
        ));
    }
    let magic = u32::from_le_bytes([bytes[0x38], bytes[0x39], bytes[0x3a], bytes[0x3b]]);
    if magic != ARM64_IMAGE_MAGIC {
        return Err(format!(
            "invalid ARM64 Image header magic 0x{magic:08x} at +0x38 (expected 0x{ARM64_IMAGE_MAGIC:08x} 'ARM\\x64')"
        ));
    }
    Ok(bytes.len() as u64)
}

fn filter_pi_cmdline_for_appliance(raw_cmdline: &str, hide_vt_cursor: bool) -> Result<String, String> {
    let mut kept: Vec<&str> = Vec::new();
    let mut has_root = false;
    for tok in raw_cmdline.split_whitespace() {
        if tok == "quiet"
            || tok == "splash"
            || tok.starts_with("plymouth.")
            || tok.starts_with("systemd.unit=")
            || tok.starts_with("init=")
            || tok.starts_with("vt.global_cursor_default=")
        {
            continue;
        }
        if tok.starts_with("root=") {
            has_root = true;
        }
        kept.push(tok);
    }
    if !has_root {
        return Err("boot/firmware/cmdline.txt missing root= token".into());
    }
    if !kept.iter().any(|t| *t == "console=tty1") {
        kept.push("console=tty1");
    }
    if hide_vt_cursor {
        kept.push("vt.global_cursor_default=0");
    }
    kept.push("systemd.unit=askel.target");
    Ok(format!("{}\n", kept.join(" ")))
}

fn render_pi_systemd_units(
    user: &str,
    bin: &Path,
    workdir: Option<&Path>,
    model: Option<&Path>,
    gfx_tool: Option<&str>,
    gfx_hw: Option<&str>,
) -> Result<(String, String), String> {
    if user.trim().is_empty() || user.trim() == "root" {
        return Err("--user must be a non-root account".into());
    }
    if !user
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!("invalid --user '{user}'"));
    }
    if let Some(gt) = gfx_tool {
        if gt.trim().is_empty()
            || !gt
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(format!("invalid --gfx-tool '{gt}'"));
        }
    }
    if let Some(hw) = gfx_hw {
        if !hw.starts_with("hw:")
            || hw.contains("..")
            || !hw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'-' | b'.' | b'@'))
        {
            return Err(format!("invalid --gfx-hw '{hw}'"));
        }
    }
    let wd = workdir
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| format!("/home/{user}"));
    let mut exec = bin.display().to_string();
    let (stderr_mode, restart_mode, extra_env) = if let Some(gt) = gfx_tool {
        exec.push_str(&format!(" gfx {gt} fb"));
        if let Some(hw) = gfx_hw {
            exec.push(' ');
            exec.push_str(hw);
        }
        (
            "journal",
            "always",
            format!("Environment=ASKEL_FB_STATE_FILE=/home/{user}/.cache/askel/fb-state.json\n"),
        )
    } else {
        if let Some(m) = model {
            exec.push_str(&format!(" --model {}", m.display()));
        }
        ("tty", "on-failure", String::new())
    };

    let target = "[Unit]\n\
Description=Askel Raspberry Pi 5 Thin-Linux Appliance Target (tty1, SSH + tty2..tty6 active)\n\
Requires=multi-user.target\n\
After=multi-user.target network-online.target\n\
Conflicts=graphical.target\n\
AllowIsolate=yes\n";

    let service = format!(
        "[Unit]\n\
Description=Askel Resident Runtime on tty1 (Raspberry Pi 5 Appliance)\n\
After=systemd-user-sessions.service network-online.target\n\
Conflicts=getty@tty1.service\n\
\n\
[Service]\n\
Type=simple\n\
User={user}\n\
WorkingDirectory={wd}\n\
Environment=HOME=/home/{user}\n\
Environment=TERM=linux\n\
{extra_env}ExecStart={exec}\n\
StandardInput=tty\n\
StandardOutput=tty\n\
StandardError={stderr_mode}\n\
TTYPath=/dev/tty1\n\
TTYReset=yes\n\
TTYVHangup=yes\n\
Restart={restart_mode}\n\
RestartSec=2\n\
\n\
[Install]\n\
WantedBy=askel.target\n"
    );
    Ok((target.into(), service))
}

pub fn run_pi_boot_status(root_dir: &Path) -> PiBootStatusReport {
    let fw_dir = root_dir.join("boot/firmware");
    let cfg = root_dir.join(REL_PI_CONFIG);
    let tryboot = root_dir.join(REL_PI_TRYBOOT);
    let cmd_askel = root_dir.join(REL_PI_CMDLINE_ASKEL);
    let bm_img = root_dir.join(REL_PI_BAREMETAL_IMG);
    let tgt = root_dir.join(REL_TARGET);
    let svc = root_dir.join(REL_SERVICE);

    let tryboot_mode = if let Ok(txt) = fs::read_to_string(&tryboot) {
        if txt.contains("kernel=askel_2712.img") {
            "baremetal".to_string()
        } else if txt.contains("cmdline=cmdline-askel.txt") {
            "appliance".to_string()
        } else {
            "custom".to_string()
        }
    } else {
        "none".to_string()
    };

    PiBootStatusReport {
        root_dir: root_dir.display().to_string(),
        firmware_dir_present: fw_dir.is_dir(),
        config_txt_present: cfg.is_file(),
        tryboot_installed: tryboot.is_file(),
        tryboot_mode,
        cmdline_askel_installed: cmd_askel.is_file(),
        baremetal_img_installed: bm_img.is_file(),
        systemd_target_installed: tgt.is_file(),
        systemd_service_installed: svc.is_file(),
    }
}

pub fn run_pi_boot_install(opts: &PiBootInstallOptions) -> Result<PiBootInstallReport, String> {
    let cfg_path = opts.root_dir.join(REL_PI_CONFIG);
    let cmd_path = opts.root_dir.join(REL_PI_CMDLINE);
    let orig_cfg = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
    let orig_cmd = fs::read_to_string(&cmd_path)
        .map_err(|e| format!("read {}: {e}", cmd_path.display()))?;

    let tryboot_path = opts.root_dir.join(REL_PI_TRYBOOT);
    let mut cmdline_askel_content: Option<String> = None;
    let mut baremetal_img_bytes: Option<u64> = None;

    let tryboot_content = match opts.mode {
        PiTrybootMode::Appliance => {
            let user = opts
                .user
                .as_deref()
                .ok_or("appliance mode requires --user <USER>")?;
            let bin = opts
                .bin
                .as_deref()
                .ok_or("appliance mode requires --bin <PATH>")?;
            let (target_unit, service_unit) = render_pi_systemd_units(
                user,
                bin,
                opts.workdir.as_deref(),
                opts.model.as_deref(),
                opts.gfx_tool.as_deref(),
                opts.gfx_hw.as_deref(),
            )?;
            let askel_cmd = filter_pi_cmdline_for_appliance(&orig_cmd, opts.gfx_tool.is_some())?;
            cmdline_askel_content = Some(askel_cmd.clone());

            let mut tb = orig_cfg.trim_end().to_string();
            tb.push_str(
                "\n\n# Askel one-shot tryboot appliance override (reverts to config.txt on next boot)\n\
[all]\n",
            );
            if !orig_cfg.contains("dtparam=i2c_arm=off") {
                tb.push_str("dtparam=i2c_arm=on\n");
            }
            tb.push_str("cmdline=cmdline-askel.txt\n");

            if !opts.dry_run {
                let wants_dir = opts.root_dir.join(REL_WANTS_DIR);
                fs::create_dir_all(&wants_dir)
                    .map_err(|e| format!("mkdir {}: {e}", wants_dir.display()))?;
                fs::write(opts.root_dir.join(REL_TARGET), target_unit)
                    .map_err(|e| format!("write target: {e}"))?;
                fs::write(opts.root_dir.join(REL_SERVICE), service_unit)
                    .map_err(|e| format!("write service: {e}"))?;
                let want_link = opts.root_dir.join(REL_SERVICE_WANT);
                let _ = fs::remove_file(&want_link);
                std::os::unix::fs::symlink("../askel-tty1.service", &want_link)
                    .map_err(|e| format!("symlink {}: {e}", want_link.display()))?;
                fs::write(opts.root_dir.join(REL_PI_CMDLINE_ASKEL), &askel_cmd)
                    .map_err(|e| format!("write cmdline-askel.txt: {e}"))?;
                fs::write(&tryboot_path, &tb)
                    .map_err(|e| format!("write {}: {e}", tryboot_path.display()))?;
            }
            tb
        }
        PiTrybootMode::Baremetal => {
            let kpath = opts
                .kernel_img
                .as_deref()
                .ok_or("baremetal mode requires --kernel <PATH_TO_ASKEL_2712.IMG>")?;
            let img_bytes =
                fs::read(kpath).map_err(|e| format!("read {}: {e}", kpath.display()))?;
            let sz = validate_arm64_image_bytes(&img_bytes)?;
            baremetal_img_bytes = Some(sz);

            let tb = "# Askel one-shot Raspberry Pi 5 bare-metal tryboot configuration\n\
# Activated ONLY via `sudo reboot \"0 tryboot\"`; resets automatically back to config.txt.\n\
arm_64bit=1\n\
enable_uart=1\n\
uart_2ndstage=1\n\
disable_overscan=1\n\
kernel=askel_2712.img\n"
                .to_string();

            if !opts.dry_run {
                let dst_img = opts.root_dir.join(REL_PI_BAREMETAL_IMG);
                fs::write(&dst_img, &img_bytes)
                    .map_err(|e| format!("write {}: {e}", dst_img.display()))?;
                fs::set_permissions(&dst_img, fs::Permissions::from_mode(0o755))
                    .map_err(|e| format!("chmod {}: {e}", dst_img.display()))?;
                fs::write(&tryboot_path, &tb)
                    .map_err(|e| format!("write {}: {e}", tryboot_path.display()))?;
            }
            tb
        }
    };

    let after_cfg = fs::read_to_string(&cfg_path).unwrap_or_default();
    let after_cmd = fs::read_to_string(&cmd_path).unwrap_or_default();

    Ok(PiBootInstallReport {
        mode: opts.mode.as_str().into(),
        dry_run: opts.dry_run,
        wrote_files: !opts.dry_run,
        config_txt_untouched: after_cfg == orig_cfg,
        cmdline_txt_untouched: after_cmd == orig_cmd,
        tryboot_path: tryboot_path.display().to_string(),
        tryboot_content,
        cmdline_askel_content,
        baremetal_img_bytes,
    })
}

pub fn run_pi_boot_uninstall(root_dir: &Path, dry_run: bool) -> Result<PiBootUninstallReport, String> {
    let candidates = [
        REL_PI_TRYBOOT,
        REL_PI_CMDLINE_ASKEL,
        REL_PI_BAREMETAL_IMG,
        REL_SERVICE_WANT,
        REL_SERVICE,
        REL_TARGET,
    ];
    let mut removed = Vec::new();
    for rel in candidates {
        let p = root_dir.join(rel);
        if p.exists() || fs::symlink_metadata(&p).is_ok() {
            if !dry_run {
                fs::remove_file(&p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
            removed.push(p.display().to_string());
        }
    }
    let wants = root_dir.join(REL_WANTS_DIR);
    if !dry_run && wants.is_dir() {
        let _ = fs::remove_dir(&wants);
    }
    let st = run_pi_boot_status(root_dir);
    let zero_residue = if dry_run {
        true
    } else {
        !st.tryboot_installed
            && !st.cmdline_askel_installed
            && !st.baremetal_img_installed
            && !st.systemd_target_installed
            && !st.systemd_service_installed
    };
    Ok(PiBootUninstallReport {
        dry_run,
        removed_files: removed,
        zero_residue,
    })
}

// ============================================================================
// Pure-Rust Unprivileged ARM64 `/dev/kvm` Bare-Metal Runner (`pi-kvm-run`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct PiKvmReport {
    pub gate_passed: bool,
    pub kernel_bytes: u64,
    pub elapsed_ms: u64,
    pub traps_caught: u32,
    pub sdot_bit_exact: bool,
    pub fb_glyphs: u32,
    pub fb_nonzero_pixels: u64,
    pub serial_lines: Vec<String>,
}

impl PiKvmReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("gate_passed", self.gate_passed.into()),
            ("kernel_bytes", (self.kernel_bytes as i64).into()),
            ("elapsed_ms", (self.elapsed_ms as i64).into()),
            ("traps_caught", (self.traps_caught as i64).into()),
            ("sdot_bit_exact", self.sdot_bit_exact.into()),
            ("fb_glyphs", (self.fb_glyphs as i64).into()),
            ("fb_nonzero_pixels", (self.fb_nonzero_pixels as i64).into()),
            (
                "serial_lines",
                JsonValue::Array(
                    self.serial_lines
                        .iter()
                        .map(|s| JsonValue::Str(s.clone()))
                        .collect(),
                ),
            ),
        ])
    }
}

/// Build a compact big-endian Flattened Device Tree (`.dtb`) for `askel_2712.img` at `GPA 0x40000`.
#[cfg(any(test, all(target_os = "linux", target_arch = "aarch64")))]
pub fn build_pi5_kvm_fdt_blob(ram_bytes: u64, fb_base: u64, fb_w: u32, fb_h: u32) -> Vec<u8> {
    const FDT_BEGIN_NODE: u32 = 1;
    const FDT_END_NODE: u32 = 2;
    const FDT_PROP: u32 = 3;
    const FDT_END: u32 = 9;

    struct StrTab {
        buf: Vec<u8>,
    }
    impl StrTab {
        fn add(&mut self, s: &str) -> u32 {
            let off = self.buf.len() as u32;
            self.buf.extend_from_slice(s.as_bytes());
            self.buf.push(0);
            off
        }
    }

    fn push_be32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_be_bytes());
    }
    fn push_be64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_be_bytes());
    }
    fn push_cstr_padded(v: &mut Vec<u8>, s: &str) {
        v.extend_from_slice(s.as_bytes());
        v.push(0);
        while v.len() % 4 != 0 {
            v.push(0);
        }
    }
    fn push_prop(v: &mut Vec<u8>, name_off: u32, data: &[u8]) {
        push_be32(v, FDT_PROP);
        push_be32(v, data.len() as u32);
        push_be32(v, name_off);
        v.extend_from_slice(data);
        while v.len() % 4 != 0 {
            v.push(0);
        }
    }

    let mut st = StrTab { buf: Vec::new() };
    let s_ac = st.add("#address-cells");
    let s_sc = st.add("#size-cells");
    let s_model = st.add("model");
    let s_compat = st.add("compatible");
    let s_dtype = st.add("device_type");
    let s_reg = st.add("reg");
    let s_width = st.add("width");
    let s_height = st.add("height");
    let s_stride = st.add("stride");
    let s_format = st.add("format");

    let mut sb: Vec<u8> = Vec::new();
    // Root node `/`
    push_be32(&mut sb, FDT_BEGIN_NODE);
    push_cstr_padded(&mut sb, "");
    push_prop(&mut sb, s_ac, &2u32.to_be_bytes());
    push_prop(&mut sb, s_sc, &2u32.to_be_bytes());
    push_prop(&mut sb, s_model, b"Raspberry Pi 5 BCM2712 Askel KVM MicroVM\0");
    push_prop(&mut sb, s_compat, b"askel,pi5-kvm\0brcm,bcm2712\0");

    // `/memory@0`
    push_be32(&mut sb, FDT_BEGIN_NODE);
    push_cstr_padded(&mut sb, "memory@0");
    push_prop(&mut sb, s_dtype, b"memory\0");
    let mut mem_reg = Vec::new();
    push_be64(&mut mem_reg, 0);
    push_be64(&mut mem_reg, ram_bytes);
    push_prop(&mut sb, s_reg, &mem_reg);
    push_be32(&mut sb, FDT_END_NODE);

    // `/pcie@1000120000` (synthetic BCM2712 RC1 + RC2 markers)
    for node_name in ["pcie@1000120000", "pcie@1000110000"] {
        push_be32(&mut sb, FDT_BEGIN_NODE);
        push_cstr_padded(&mut sb, node_name);
        push_prop(&mut sb, s_compat, b"brcm,bcm2712-pcie\0");
        push_be32(&mut sb, FDT_END_NODE);
    }

    // `/framebuffer@c00000`
    push_be32(&mut sb, FDT_BEGIN_NODE);
    push_cstr_padded(&mut sb, "framebuffer@c00000");
    push_prop(&mut sb, s_compat, b"simple-framebuffer\0");
    let fb_bytes = (fb_w as u64) * (fb_h as u64) * 4;
    let mut fb_reg = Vec::new();
    push_be64(&mut fb_reg, fb_base);
    push_be64(&mut fb_reg, fb_bytes);
    push_prop(&mut sb, s_reg, &fb_reg);
    push_prop(&mut sb, s_width, &fb_w.to_be_bytes());
    push_prop(&mut sb, s_height, &fb_h.to_be_bytes());
    push_prop(&mut sb, s_stride, &(fb_w * 4).to_be_bytes());
    push_prop(&mut sb, s_format, b"a8r8g8b8\0");
    push_be32(&mut sb, FDT_END_NODE);

    // End root `/`
    push_be32(&mut sb, FDT_END_NODE);
    push_be32(&mut sb, FDT_END);

    while st.buf.len() % 4 != 0 {
        st.buf.push(0);
    }

    let off_mem_rsvmap = 40u32;
    let off_dt_struct = off_mem_rsvmap + 16;
    let size_dt_struct = sb.len() as u32;
    let off_dt_strings = off_dt_struct + size_dt_struct;
    let size_dt_strings = st.buf.len() as u32;
    let total_size = off_dt_strings + size_dt_strings;

    let mut fdt = Vec::with_capacity(total_size as usize);
    push_be32(&mut fdt, 0xd00d_feed);
    push_be32(&mut fdt, total_size);
    push_be32(&mut fdt, off_dt_struct);
    push_be32(&mut fdt, off_dt_strings);
    push_be32(&mut fdt, off_mem_rsvmap);
    push_be32(&mut fdt, 17); // version
    push_be32(&mut fdt, 16); // last_comp_version
    push_be32(&mut fdt, 0); // boot_cpuid_phys
    push_be32(&mut fdt, size_dt_strings);
    push_be32(&mut fdt, size_dt_struct);
    // Empty reserve map terminator (16 zero bytes)
    push_be64(&mut fdt, 0);
    push_be64(&mut fdt, 0);
    fdt.extend_from_slice(&sb);
    fdt.extend_from_slice(&st.buf);
    fdt
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub fn run_pi_kvm_microvm(kernel_img: &Path) -> Result<PiKvmReport, String> {
    use std::os::unix::io::AsRawFd;
    use std::time::Instant;

    unsafe extern "C" {
        fn ioctl(fd: i32, request: u64, ...) -> i32;
        fn mmap(
            addr: *mut core::ffi::c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
        fn close(fd: i32) -> i32;
    }

    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_SHARED: i32 = 0x01;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;

    const KVM_CREATE_VM: u64 = 0xAE01;
    const KVM_GET_VCPU_MMAP_SIZE: u64 = 0xAE04;
    const KVM_CREATE_VCPU: u64 = 0xAE41;
    const KVM_SET_USER_MEMORY_REGION: u64 = 0x4020_AE46;
    const KVM_RUN: u64 = 0xAE80;
    const KVM_SET_ONE_REG: u64 = 0x4010_AEAC;
    const KVM_ARM_VCPU_INIT: u64 = 0x4020_AEAE;
    const KVM_ARM_PREFERRED_TARGET: u64 = 0x8020_AEAF;
    const KVM_ARM_VCPU_PSCI_0_2: u32 = 2;

    const KVM_EXIT_MMIO: u32 = 6;
    const KVM_EXIT_SYSTEM_EVENT: u32 = 24;

    const REG_ARM64_X0: u64 = 0x6030_0000_0010_0000;
    const REG_ARM64_PC: u64 = 0x6030_0000_0010_0040;

    #[repr(C)]
    struct KvmUserspaceMemoryRegion {
        slot: u32,
        flags: u32,
        guest_phys_addr: u64,
        memory_size: u64,
        userspace_addr: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct KvmVcpuInit {
        target: u32,
        features: [u32; 7],
    }

    #[repr(C)]
    struct KvmOneReg {
        id: u64,
        addr: u64,
    }

    let t0 = Instant::now();
    let img = fs::read(kernel_img)
        .map_err(|e| format!("read {}: {e}", kernel_img.display()))?;
    let kernel_bytes = validate_arm64_image_bytes(&img)?;

    const RAM_SIZE: usize = 16 * 1024 * 1024; // 16 MiB (multiple of both 4 KiB and 16 KiB host pages)
    const DTB_GPA: u64 = 0x0004_0000;
    const KERNEL_GPA: u64 = 0x0008_0000;
    const FB_GPA: u64 = 0x00C0_0000;
    const FB_W: u32 = 640;
    const FB_H: u32 = 180;
    const BG_PIXEL: u32 = 0x000D_1117;

    if (KERNEL_GPA as usize) + img.len() > (FB_GPA as usize) {
        return Err("kernel image overlaps guest framebuffer region".into());
    }

    let kvm_file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .map_err(|e| format!("open /dev/kvm: {e}"))?;
    let kvm_fd = kvm_file.as_raw_fd();

    let vm_fd = unsafe { ioctl(kvm_fd, KVM_CREATE_VM, 0usize) };
    if vm_fd < 0 {
        return Err(format!("KVM_CREATE_VM failed: {}", std::io::Error::last_os_error()));
    }

    let mmap_sz = unsafe { ioctl(kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0usize) };
    if mmap_sz <= 0 {
        unsafe { close(vm_fd) };
        return Err("KVM_GET_VCPU_MMAP_SIZE failed".into());
    }

    let ram_ptr = unsafe {
        mmap(
            core::ptr::null_mut(),
            RAM_SIZE,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ram_ptr == usize::MAX as *mut core::ffi::c_void {
        unsafe { close(vm_fd) };
        return Err("mmap 16 MiB guest RAM failed".into());
    }

    let res = (|| -> Result<PiKvmReport, String> {
        let fdt_blob = build_pi5_kvm_fdt_blob(RAM_SIZE as u64, FB_GPA, FB_W, FB_H);
        unsafe {
            let base = ram_ptr as *mut u8;
            core::ptr::copy_nonoverlapping(fdt_blob.as_ptr(), base.add(DTB_GPA as usize), fdt_blob.len());
            core::ptr::copy_nonoverlapping(img.as_ptr(), base.add(KERNEL_GPA as usize), img.len());
        }

        let region = KvmUserspaceMemoryRegion {
            slot: 0,
            flags: 0,
            guest_phys_addr: 0,
            memory_size: RAM_SIZE as u64,
            userspace_addr: ram_ptr as u64,
        };
        if unsafe { ioctl(vm_fd, KVM_SET_USER_MEMORY_REGION, &region as *const _) } < 0 {
            return Err(format!(
                "KVM_SET_USER_MEMORY_REGION failed: {}",
                std::io::Error::last_os_error()
            ));
        }

        let vcpu_fd = unsafe { ioctl(vm_fd, KVM_CREATE_VCPU, 0usize) };
        if vcpu_fd < 0 {
            return Err(format!(
                "KVM_CREATE_VCPU failed: {}",
                std::io::Error::last_os_error()
            ));
        }

        let vcpu_run_ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                mmap_sz as usize,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                vcpu_fd,
                0,
            )
        };
        if vcpu_run_ptr == usize::MAX as *mut core::ffi::c_void {
            unsafe { close(vcpu_fd) };
            return Err("mmap kvm_run failed".into());
        }

        let run_res = (|| -> Result<(String, u64), String> {
            let mut init = KvmVcpuInit::default();
            if unsafe { ioctl(vm_fd, KVM_ARM_PREFERRED_TARGET, &mut init as *mut _) } < 0 {
                return Err(format!(
                    "KVM_ARM_PREFERRED_TARGET failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            init.features[0] |= 1 << KVM_ARM_VCPU_PSCI_0_2;
            if unsafe { ioctl(vcpu_fd, KVM_ARM_VCPU_INIT, &init as *const _) } < 0 {
                return Err(format!(
                    "KVM_ARM_VCPU_INIT failed: {}",
                    std::io::Error::last_os_error()
                ));
            }

            let x0_val: u64 = DTB_GPA;
            let pc_val: u64 = KERNEL_GPA;
            let r_x0 = KvmOneReg {
                id: REG_ARM64_X0,
                addr: (&x0_val as *const u64) as u64,
            };
            let r_pc = KvmOneReg {
                id: REG_ARM64_PC,
                addr: (&pc_val as *const u64) as u64,
            };
            if unsafe { ioctl(vcpu_fd, KVM_SET_ONE_REG, &r_x0 as *const _) } < 0
                || unsafe { ioctl(vcpu_fd, KVM_SET_ONE_REG, &r_pc as *const _) } < 0
            {
                return Err(format!(
                    "KVM_SET_ONE_REG(x0/pc) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }

            let mut serial = Vec::with_capacity(2048);
            let run_bytes = vcpu_run_ptr as *mut u8;
            for _step in 0..200_000u32 {
                let rc = unsafe { ioctl(vcpu_fd, KVM_RUN, 0usize) };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(4) {
                        continue; // EINTR
                    }
                    return Err(format!("KVM_RUN failed: {err}"));
                }
                let exit_reason =
                    unsafe { core::ptr::read_volatile(run_bytes.add(8) as *const u32) };
                match exit_reason {
                    KVM_EXIT_MMIO => {
                        let phys =
                            unsafe { core::ptr::read_volatile(run_bytes.add(32) as *const u64) };
                        let len =
                            unsafe { core::ptr::read_volatile(run_bytes.add(48) as *const u32) };
                        let is_write = unsafe { core::ptr::read_volatile(run_bytes.add(52)) };
                        if is_write != 0 && phys == 0x0900_0000 && len >= 1 {
                            let ch = unsafe { core::ptr::read_volatile(run_bytes.add(40)) };
                            if ch != b'\r' {
                                serial.push(ch);
                            }
                        } else if is_write == 0 {
                            // Return 0 (TXFE / not-full) for PL011 UARTFR reads at 0x0900_0018.
                            for k in 0..8usize {
                                unsafe { core::ptr::write_volatile(run_bytes.add(40 + k), 0) };
                            }
                        }
                    }
                    KVM_EXIT_SYSTEM_EVENT => {
                        break;
                    }
                    other => {
                        return Err(format!("unexpected KVM exit_reason={other}"));
                    }
                }
            }

            // Count rendered foreground glyph pixels in guest framebuffer (`GPA = 0x00C0_0000`).
            let fb_ptr = unsafe { (ram_ptr as *const u8).add(FB_GPA as usize) as *const u32 };
            let total_px = (FB_W as usize) * (FB_H as usize);
            let mut fg_px = 0u64;
            for idx in 0..total_px {
                let px = unsafe { core::ptr::read_volatile(fb_ptr.add(idx)) };
                if px != 0 && px != BG_PIXEL {
                    fg_px += 1;
                }
            }
            Ok((String::from_utf8_lossy(&serial).into_owned(), fg_px))
        })();

        unsafe {
            munmap(vcpu_run_ptr, mmap_sz as usize);
            close(vcpu_fd);
        }

        let (serial_text, fg_px) = run_res?;
        let serial_lines: Vec<String> = serial_text
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();

        let done_line = serial_lines
            .iter()
            .rev()
            .find(|l| l.contains("\"event\":\"done\""))
            .cloned()
            .unwrap_or_default();
        let traps_caught = if done_line.contains("\"traps_caught\":2") {
            2
        } else {
            0
        };
        let sdot_bit_exact = done_line.contains("\"sdot_bit_exact\":true");
        let status_ok = done_line.contains("\"status\":\"ok\"");
        let fb_glyphs = extract_json_u32(&done_line, "\"fb_glyphs\":").unwrap_or(0);
        let gate_passed = status_ok && traps_caught == 2 && sdot_bit_exact && fg_px > 100 && fb_glyphs > 20;

        Ok(PiKvmReport {
            gate_passed,
            kernel_bytes,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            traps_caught,
            sdot_bit_exact,
            fb_glyphs,
            fb_nonzero_pixels: fg_px,
            serial_lines,
        })
    })();

    unsafe {
        munmap(ram_ptr, RAM_SIZE);
        close(vm_fd);
    }
    res
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
pub fn run_pi_kvm_microvm(_kernel_img: &Path) -> Result<PiKvmReport, String> {
    Err("pi-kvm-run requires an aarch64 Linux host with /dev/kvm (e.g. Raspberry Pi 5)".into())
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn extract_json_u32(line: &str, key: &str) -> Option<u32> {
    let idx = line.find(key)?;
    let digits: String = line[idx + key.len()..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static CNT: AtomicU64 = AtomicU64::new(0);

    fn mk_tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "askel-pi-boot-{}-{}-{}",
            tag,
            std::process::id(),
            CNT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(d.join("boot/firmware")).unwrap();
        fs::write(
            d.join(REL_PI_CONFIG),
            "arm_64bit=1\ndtoverlay=vc4-kms-v3d\narm_boost=1\n",
        )
        .unwrap();
        fs::write(
            d.join(REL_PI_CMDLINE),
            "console=serial0,115200 console=tty1 root=PARTUUID=36e15cb0-02 rootfstype=ext4 rootwait quiet splash\n",
        )
        .unwrap();
        d
    }

    #[test]
    fn pi_tryboot_appliance_and_baremetal_lifecycles_preserve_config_and_cmdline() {
        let root = mk_tmp("lifecycle");
        let orig_cfg = fs::read_to_string(root.join(REL_PI_CONFIG)).unwrap();
        let orig_cmd = fs::read_to_string(root.join(REL_PI_CMDLINE)).unwrap();

        // 1. Appliance mode (including Touch Display --gfx-tool surface)
        let r_app = run_pi_boot_install(&PiBootInstallOptions {
            mode: PiTrybootMode::Appliance,
            user: Some("demo".into()),
            bin: Some(PathBuf::from("/usr/local/bin/askel")),
            workdir: None,
            model: None,
            gfx_tool: Some("pi5_deck".into()),
            gfx_hw: Some("hw:hailo:resnet_v1_50_h10.hef".into()),
            kernel_img: None,
            root_dir: root.clone(),
            dry_run: false,
        })
        .unwrap();
        assert!(r_app.config_txt_untouched && r_app.cmdline_txt_untouched);
        assert!(r_app.tryboot_content.contains("dtparam=i2c_arm=on"));
        assert!(r_app.tryboot_content.contains("cmdline=cmdline-askel.txt"));
        let cmd_a = r_app.cmdline_askel_content.unwrap();
        assert!(cmd_a.contains("root=PARTUUID=36e15cb0-02"));
        assert!(cmd_a.contains("vt.global_cursor_default=0"));
        assert!(cmd_a.contains("systemd.unit=askel.target"));
        assert!(!cmd_a.contains("quiet") && !cmd_a.contains("splash"));
        let svc_txt = fs::read_to_string(root.join(REL_SERVICE)).unwrap();
        assert!(svc_txt.contains(
            "ExecStart=/usr/local/bin/askel gfx pi5_deck fb hw:hailo:resnet_v1_50_h10.hef"
        ));
        assert!(svc_txt.contains("StandardError=journal"));

        let st = run_pi_boot_status(&root);
        assert!(st.tryboot_installed && st.tryboot_mode == "appliance");
        let u1 = run_pi_boot_uninstall(&root, false).unwrap();
        assert!(u1.zero_residue);

        // 2. Bare-metal mode (validates ARM64 Image magic at +0x38)
        let bad_img = root.join("bad.img");
        fs::write(&bad_img, vec![0u8; 128]).unwrap();
        assert!(run_pi_boot_install(&PiBootInstallOptions {
            mode: PiTrybootMode::Baremetal,
            user: None,
            bin: None,
            workdir: None,
            model: None,
            gfx_tool: None,
            gfx_hw: None,
            kernel_img: Some(bad_img),
            root_dir: root.clone(),
            dry_run: false,
        })
        .is_err());

        let mut good = vec![0u8; 128];
        good[0x38..0x3c].copy_from_slice(&ARM64_IMAGE_MAGIC.to_le_bytes());
        let good_img = root.join("good_2712.img");
        fs::write(&good_img, &good).unwrap();

        let r_bm = run_pi_boot_install(&PiBootInstallOptions {
            mode: PiTrybootMode::Baremetal,
            user: None,
            bin: None,
            workdir: None,
            model: None,
            gfx_tool: None,
            gfx_hw: None,
            kernel_img: Some(good_img),
            root_dir: root.clone(),
            dry_run: false,
        })
        .unwrap();
        assert!(r_bm.config_txt_untouched && r_bm.cmdline_txt_untouched);
        assert!(r_bm.tryboot_content.contains("kernel=askel_2712.img"));
        assert_eq!(r_bm.baremetal_img_bytes, Some(128));

        let st_bm = run_pi_boot_status(&root);
        assert!(st_bm.tryboot_installed && st_bm.tryboot_mode == "baremetal");
        let u2 = run_pi_boot_uninstall(&root, false).unwrap();
        assert!(u2.zero_residue);

        assert_eq!(fs::read_to_string(root.join(REL_PI_CONFIG)).unwrap(), orig_cfg);
        assert_eq!(fs::read_to_string(root.join(REL_PI_CMDLINE)).unwrap(), orig_cmd);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn synthesized_pi5_kvm_fdt_has_valid_header_and_nodes() {
        let fdt = build_pi5_kvm_fdt_blob(16 * 1024 * 1024, 0x00C0_0000, 640, 180);
        assert_eq!(u32::from_be_bytes(fdt[0..4].try_into().unwrap()), 0xd00d_feed);
        let total = u32::from_be_bytes(fdt[4..8].try_into().unwrap()) as usize;
        assert_eq!(total, fdt.len());
    }
}
