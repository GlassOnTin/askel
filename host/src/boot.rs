//! Route A (`V33`, `BAREMETAL_GATES.md` Stage 0): Reversible Thin-Linux GRUB + systemd
//! `crucible.target` appliance installer, validator, status inspector, and clean uninstaller.
//!
//! Pure Rust `std` (zero external crates). Never touches `/etc/grub.d/40_custom`, never alters
//! the default OS GRUB entry, leaves `getty@tty2..tty6` and `ssh.service` untouched as escape
//! hatches, and supports `--root-dir <DIR>` + `--dry-run` for 100% unprivileged verification.

use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::json::JsonValue;

pub const REL_TARGET: &str = "etc/systemd/system/crucible.target";
pub const REL_SERVICE: &str = "etc/systemd/system/crucible-tty1.service";
pub const REL_SERVICE_WANT: &str = "etc/systemd/system/crucible.target.wants/crucible-tty1.service";
pub const REL_WANTS_DIR: &str = "etc/systemd/system/crucible.target.wants";
pub const REL_GRUB_SCRIPT: &str = "etc/grub.d/42_crucible";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct BootInstallOptions {
    pub user: String,
    pub bin: PathBuf,
    pub workdir: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub gpu: bool,
    pub extra_kargs: Option<String>,
    pub root_dir: PathBuf,
    pub dry_run: bool,
}

#[derive(Debug, Clone)]
pub struct BootUninstallOptions {
    pub root_dir: PathBuf,
    pub dry_run: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostBootInfo {
    pub kernel_release: String,
    pub separate_boot: bool,
    pub boot_fs_module: String,
    pub root_uuid: String,
    pub boot_uuid: String,
    pub grub_linux_path: String,
    pub grub_initrd_path: String,
    pub preserved_kargs: String,
}

impl HostBootInfo {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("kernel_release", self.kernel_release.clone().into()),
            ("separate_boot", self.separate_boot.into()),
            ("boot_fs_module", self.boot_fs_module.clone().into()),
            ("root_uuid", self.root_uuid.clone().into()),
            ("boot_uuid", self.boot_uuid.clone().into()),
            ("grub_linux_path", self.grub_linux_path.clone().into()),
            ("grub_initrd_path", self.grub_initrd_path.clone().into()),
            ("preserved_kargs", self.preserved_kargs.clone().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct BootValidationResult {
    pub systemd_analyze_available: bool,
    pub systemd_analyze_ok: bool,
    pub systemd_analyze_detail: String,
    pub grub_script_check_available: bool,
    pub grub_script_check_ok: bool,
    pub grub_script_check_detail: String,
}

impl BootValidationResult {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            (
                "systemd_analyze_available",
                self.systemd_analyze_available.into(),
            ),
            ("systemd_analyze_ok", self.systemd_analyze_ok.into()),
            (
                "systemd_analyze_detail",
                self.systemd_analyze_detail.clone().into(),
            ),
            (
                "grub_script_check_available",
                self.grub_script_check_available.into(),
            ),
            ("grub_script_check_ok", self.grub_script_check_ok.into()),
            (
                "grub_script_check_detail",
                self.grub_script_check_detail.clone().into(),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct RenderedBootArtifacts {
    pub target_path: PathBuf,
    pub service_path: PathBuf,
    pub grub_path: PathBuf,
    pub target_content: String,
    pub service_content: String,
    pub grub_script_content: String,
    pub grub_stanza_content: String,
}

#[derive(Debug, Clone)]
pub struct BootStatusReport {
    pub root_dir: String,
    pub target_installed: bool,
    pub service_installed: bool,
    pub grub_installed: bool,
    pub wants_symlink_present: bool,
    pub fully_installed: bool,
    pub systemd_analyze_available: bool,
    pub grub_script_check_available: bool,
    pub update_grub_available: bool,
    pub host_boot: Option<HostBootInfo>,
    pub host_boot_error: Option<String>,
}

impl BootStatusReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("root_dir", self.root_dir.clone().into()),
            ("target_installed", self.target_installed.into()),
            ("service_installed", self.service_installed.into()),
            ("grub_installed", self.grub_installed.into()),
            ("wants_symlink_present", self.wants_symlink_present.into()),
            ("fully_installed", self.fully_installed.into()),
            (
                "systemd_analyze_available",
                self.systemd_analyze_available.into(),
            ),
            (
                "grub_script_check_available",
                self.grub_script_check_available.into(),
            ),
            ("update_grub_available", self.update_grub_available.into()),
            (
                "host_boot",
                self.host_boot
                    .as_ref()
                    .map(HostBootInfo::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            ("host_boot_error", self.host_boot_error.clone().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct BootInstallReport {
    pub dry_run: bool,
    pub root_dir: String,
    pub user: String,
    pub bin: String,
    pub workdir: String,
    pub model: Option<String>,
    pub gpu: bool,
    pub host_boot: HostBootInfo,
    pub validation: BootValidationResult,
    pub artifacts: RenderedBootArtifacts,
    pub wrote_files: bool,
    pub ran_daemon_reload: bool,
    pub ran_update_grub: bool,
}

impl BootInstallReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("dry_run", self.dry_run.into()),
            ("root_dir", self.root_dir.clone().into()),
            ("user", self.user.clone().into()),
            ("bin", self.bin.clone().into()),
            ("workdir", self.workdir.clone().into()),
            ("model", self.model.clone().into()),
            ("gpu", self.gpu.into()),
            ("host_boot", self.host_boot.to_json()),
            ("validation", self.validation.to_json()),
            (
                "target_path",
                self.artifacts.target_path.display().to_string().into(),
            ),
            (
                "service_path",
                self.artifacts.service_path.display().to_string().into(),
            ),
            (
                "grub_path",
                self.artifacts.grub_path.display().to_string().into(),
            ),
            ("wrote_files", self.wrote_files.into()),
            ("ran_daemon_reload", self.ran_daemon_reload.into()),
            ("ran_update_grub", self.ran_update_grub.into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct BootUninstallReport {
    pub dry_run: bool,
    pub root_dir: String,
    pub removed_files: Vec<String>,
    pub remaining_files: Vec<String>,
    pub ran_daemon_reload: bool,
    pub ran_update_grub: bool,
    pub zero_residue: bool,
}

impl BootUninstallReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("dry_run", self.dry_run.into()),
            ("root_dir", self.root_dir.clone().into()),
            (
                "removed_files",
                JsonValue::Array(self.removed_files.iter().cloned().map(Into::into).collect()),
            ),
            (
                "remaining_files",
                JsonValue::Array(
                    self.remaining_files
                        .iter()
                        .cloned()
                        .map(Into::into)
                        .collect(),
                ),
            ),
            ("ran_daemon_reload", self.ran_daemon_reload.into()),
            ("ran_update_grub", self.ran_update_grub.into()),
            ("zero_residue", self.zero_residue.into()),
        ])
    }
}

// ---------------------------------------------------------------------------
// Validation & Safe-Input Helpers
// ---------------------------------------------------------------------------

/// Read effective UID from `/proc/self/status` without external crates or `unsafe`.
pub fn current_euid() -> Option<u32> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            let mut cols = rest.split_whitespace();
            let _real = cols.next()?;
            let eff = cols.next()?;
            return eff.parse::<u32>().ok();
        }
    }
    None
}

fn is_real_host_root(root_dir: &Path) -> bool {
    let norm = fs::canonicalize(root_dir).unwrap_or_else(|_| root_dir.to_path_buf());
    norm == Path::new("/")
}

/// Reject `root` and any non-POSIX or injection-bearing username.
pub fn validate_username(user: &str) -> Result<(), String> {
    if user.is_empty() || user.len() > 32 {
        return Err(format!(
            "invalid --user '{user}': must be 1..32 POSIX username characters"
        ));
    }
    if user.eq_ignore_ascii_case("root") {
        return Err(
            "refusing --user root: crucible on tty1 must run as an unprivileged user".into(),
        );
    }
    let mut chars = user.chars();
    let first = chars.next().unwrap();
    if !(first.is_ascii_lowercase() || first == '_') {
        return Err(format!(
            "invalid --user '{user}': must start with [a-z_] and contain only [a-z0-9_-]"
        ));
    }
    if !chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-') {
        return Err(format!(
            "invalid --user '{user}': contains disallowed characters (expected [a-z0-9_-])"
        ));
    }
    Ok(())
}

/// Reject shell/systemd/GRUB metacharacters, whitespace, or control chars in paths.
pub fn validate_safe_path(label: &str, p: &Path) -> Result<String, String> {
    let s = p
        .to_str()
        .ok_or_else(|| format!("invalid {label}: path is not valid UTF-8"))?;
    if s.is_empty() {
        return Err(format!("invalid {label}: empty path"));
    }
    for ch in s.chars() {
        if ch.is_control()
            || ch.is_whitespace()
            || matches!(
                ch,
                ';' | '&'
                    | '|'
                    | '$'
                    | '`'
                    | '\''
                    | '"'
                    | '\\'
                    | '<'
                    | '>'
                    | '('
                    | ')'
                    | '{'
                    | '}'
                    | '*'
                    | '?'
                    | '%'
            )
        {
            return Err(format!(
                "invalid {label} '{}': contains disallowed character {:?}",
                s, ch
            ));
        }
    }
    Ok(s.to_string())
}

/// Reject shell/GRUB injection characters or unit overrides in `--extra-kargs`.
pub fn validate_extra_kargs(extra: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for ch in extra.chars() {
        if ch == '\n'
            || ch == '\r'
            || ch == '\0'
            || matches!(
                ch,
                ';' | '&'
                    | '|'
                    | '$'
                    | '`'
                    | '\''
                    | '"'
                    | '\\'
                    | '<'
                    | '>'
                    | '('
                    | ')'
                    | '{'
                    | '}'
                    | '*'
                    | '?'
            )
        {
            return Err(format!(
                "invalid --extra-kargs: contains disallowed character {:?}",
                ch
            ));
        }
    }
    for tok in extra.split_whitespace() {
        if !tok.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ',' | '=' | ':' | '/' | '+' | '-')
        }) {
            return Err(format!(
                "invalid --extra-kargs token '{tok}': only [A-Za-z0-9_.,=:/+-] allowed"
            ));
        }
        if tok.starts_with("systemd.unit=") || tok.starts_with("init=") {
            return Err(format!(
                "invalid --extra-kargs token '{tok}': cannot override systemd.unit or init"
            ));
        }
        out.push(tok.to_string());
    }
    Ok(out)
}

fn find_tool(candidates: &[&str]) -> Option<PathBuf> {
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        let name = Path::new(candidates[0])
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(candidates[0]);
        for dir in path_var.split(':') {
            let p = PathBuf::from(dir).join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Kernel / Mount / UUID Detection (Pure + Testable)
// ---------------------------------------------------------------------------

fn grub_fs_module_for(fstype: &str) -> &'static str {
    match fstype {
        "ext2" | "ext3" | "ext4" => "ext2",
        "xfs" => "xfs",
        "btrfs" => "btrfs",
        "vfat" | "fat" => "fat",
        "zfs" => "zfs",
        _ => "ext2",
    }
}

fn parse_fstab_uuid_for_mount(fstab: &str, target_mount: &str) -> Option<String> {
    for line in fstab.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut cols = line.split_whitespace();
        let spec = cols.next()?;
        let mp = cols.next()?;
        if mp == target_mount {
            if let Some(uuid) = spec.strip_prefix("UUID=") {
                let cleaned = uuid.trim_matches('"').trim_matches('\'');
                if !cleaned.is_empty() {
                    return Some(cleaned.to_string());
                }
            }
        }
    }
    None
}

/// Filter `/proc/cmdline` tokens: drop `BOOT_IMAGE=`, `quiet`, `splash`, and any prior
/// `systemd.unit=`, while preserving `root=`, `ro`/`rw`, IOMMU/preempt/PCIe tuning flags.
pub fn filter_kernel_cmdline(raw_cmdline: &str) -> String {
    let mut kept = Vec::new();
    for tok in raw_cmdline.split_whitespace() {
        if tok.starts_with("BOOT_IMAGE=")
            || tok == "quiet"
            || tok == "splash"
            || tok.starts_with("systemd.unit=")
        {
            continue;
        }
        kept.push(tok);
    }
    kept.join(" ")
}

/// Pure, testable host boot layout parser supporting both unified `/` and separate `/boot` layouts.
pub fn parse_host_boot_info(
    cmdline: &str,
    mounts: &str,
    fstab: &str,
    uname_release: &str,
    boot_files: &[String],
) -> Result<HostBootInfo, String> {
    let mut root_fstype = "ext4".to_string();
    let mut separate_boot = false;
    let mut boot_fstype = "ext4".to_string();

    for line in mounts.lines() {
        let mut cols = line.split_whitespace();
        let Some(_dev) = cols.next() else { continue };
        let Some(mp) = cols.next() else { continue };
        let Some(fs_t) = cols.next() else { continue };
        if mp == "/" {
            root_fstype = fs_t.to_string();
        } else if mp == "/boot" {
            separate_boot = true;
            boot_fstype = fs_t.to_string();
        }
    }

    let cmd_root_uuid = cmdline
        .split_whitespace()
        .find_map(|t| t.strip_prefix("root=UUID="))
        .map(|s| s.to_string());
    let root_uuid = cmd_root_uuid
        .or_else(|| parse_fstab_uuid_for_mount(fstab, "/"))
        .ok_or_else(|| {
            "cannot detect root filesystem UUID from /proc/cmdline (root=UUID=...) or /etc/fstab"
                .to_string()
        })?;

    let boot_uuid = if separate_boot {
        parse_fstab_uuid_for_mount(fstab, "/boot").unwrap_or_else(|| root_uuid.clone())
    } else {
        root_uuid.clone()
    };

    let boot_fs_module = if separate_boot {
        grub_fs_module_for(&boot_fstype).to_string()
    } else {
        grub_fs_module_for(&root_fstype).to_string()
    };

    // Determine kernel filename (`vmlinuz-<ver>`) from BOOT_IMAGE or uname release
    let boot_image_file = cmdline
        .split_whitespace()
        .find_map(|t| t.strip_prefix("BOOT_IMAGE="))
        .and_then(|p| Path::new(p).file_name())
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    let kernel_file = boot_image_file.unwrap_or_else(|| format!("vmlinuz-{uname_release}"));
    let kernel_ver = kernel_file
        .strip_prefix("vmlinuz-")
        .unwrap_or(uname_release)
        .to_string();

    // Locate matching initrd filename in boot_files (Debian/Ubuntu `initrd.img-<ver>`, Fedora/Arch `initramfs-<ver>.img`)
    let initrd_candidates = [
        format!("initrd.img-{kernel_ver}"),
        format!("initramfs-{kernel_ver}.img"),
        format!("initrd-{kernel_ver}"),
    ];
    let initrd_file = initrd_candidates
        .iter()
        .find(|cand| boot_files.iter().any(|f| f == *cand))
        .cloned()
        .unwrap_or_else(|| format!("initrd.img-{kernel_ver}"));

    let prefix = if separate_boot { "" } else { "/boot" };
    let grub_linux_path = format!("{prefix}/{kernel_file}");
    let grub_initrd_path = format!("{prefix}/{initrd_file}");
    let preserved_kargs = filter_kernel_cmdline(cmdline);

    Ok(HostBootInfo {
        kernel_release: kernel_ver,
        separate_boot,
        boot_fs_module,
        root_uuid,
        boot_uuid,
        grub_linux_path,
        grub_initrd_path,
        preserved_kargs,
    })
}

pub fn detect_live_host_boot_info() -> Result<HostBootInfo, String> {
    let cmdline = fs::read_to_string("/proc/cmdline")
        .map_err(|e| format!("read /proc/cmdline: {e}"))?;
    let mounts = fs::read_to_string("/proc/mounts")
        .map_err(|e| format!("read /proc/mounts: {e}"))?;
    let fstab = fs::read_to_string("/etc/fstab").unwrap_or_default();
    let uname_release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| s.trim().to_string())
        .map_err(|e| format!("read /proc/sys/kernel/osrelease: {e}"))?;
    let mut boot_files = Vec::new();
    if let Ok(rd) = fs::read_dir("/boot") {
        for ent in rd.flatten() {
            if let Ok(name) = ent.file_name().into_string() {
                boot_files.push(name);
            }
        }
    }
    boot_files.sort();
    parse_host_boot_info(&cmdline, &mounts, &fstab, &uname_release, &boot_files)
}

// ---------------------------------------------------------------------------
// Artifact Rendering
// ---------------------------------------------------------------------------

pub fn render_boot_artifacts(
    opts: &BootInstallOptions,
    boot_info: &HostBootInfo,
    resolved_bin: &str,
    resolved_workdir: &str,
    resolved_model: Option<&str>,
    extra_kargs: &[String],
) -> RenderedBootArtifacts {
    let target_content = "\
[Unit]
Description=Crucible Appliance Target (Thin Linux, No Desktop)
Requires=multi-user.target
After=multi-user.target
Conflicts=graphical.target display-manager.service
Wants=crucible-tty1.service
AllowIsolate=yes
"
    .to_string();

    let mut exec_parts = vec![resolved_bin.to_string()];
    if opts.gpu {
        exec_parts.push("--gpu".to_string());
    }
    if let Some(m) = resolved_model {
        exec_parts.push("--model".to_string());
        exec_parts.push(m.to_string());
    }
    exec_parts.push(resolved_workdir.to_string());
    let exec_start = exec_parts.join(" ");

    // Note: intentionally omits `multi-user.target` from `After=` while keeping `Before=getty.target`
    // so systemd never hits a `multi-user.target -> crucible-tty1.service -> getty.target` ordering
    // cycle (which would delete `getty.target` and drop `tty2..tty6` escape hatches).
    let service_content = format!(
        "\
[Unit]
Description=Crucible Interactive Terminal on tty1
After=systemd-user-sessions.service plymouth-quit-wait.service
Conflicts=getty@tty1.service
Before=getty.target

[Service]
Type=simple
User={user}
WorkingDirectory={workdir}
Environment=TERM=linux
ExecStart={exec_start}
StandardInput=tty
StandardOutput=tty
StandardError=tty
TTYPath=/dev/tty1
TTYReset=yes
TTYVHangup=yes
TTYVTDisallocate=yes
Restart=on-failure
RestartSec=2

[Install]
WantedBy=crucible.target
",
        user = opts.user,
        workdir = resolved_workdir,
        exec_start = exec_start
    );

    let mut kargs_parts: Vec<String> = Vec::new();
    if !boot_info.preserved_kargs.is_empty() {
        kargs_parts.push(boot_info.preserved_kargs.clone());
    }
    for tok in extra_kargs {
        kargs_parts.push(tok.clone());
    }
    kargs_parts.push("systemd.unit=crucible.target".to_string());
    let full_kargs = kargs_parts.join(" ");

    let grub_stanza_content = format!(
        "\
menuentry 'Crucible Appliance (Thin Linux)' --class crucible --class gnu-linux --class os {{
    insmod gzio
    insmod part_gpt
    insmod {fs_mod}
    search --no-floppy --fs-uuid --set=root {uuid}
    echo 'Loading Crucible Appliance (Thin Linux)...'
    linux {linux} {kargs}
    echo 'Loading initial ramdisk...'
    initrd {initrd}
}}
",
        fs_mod = boot_info.boot_fs_module,
        uuid = boot_info.boot_uuid,
        linux = boot_info.grub_linux_path,
        kargs = full_kargs,
        initrd = boot_info.grub_initrd_path,
    );

    let grub_script_content = format!(
        "#!/bin/sh\nexec tail -n +3 $0\n# Generated by crucible-host boot-install (Route A, reversible)\n{grub_stanza_content}"
    );

    RenderedBootArtifacts {
        target_path: opts.root_dir.join(REL_TARGET),
        service_path: opts.root_dir.join(REL_SERVICE),
        grub_path: opts.root_dir.join(REL_GRUB_SCRIPT),
        target_content,
        service_content,
        grub_script_content,
        grub_stanza_content,
    }
}

// ---------------------------------------------------------------------------
// Pre-Write Fail-Closed Validators (`systemd-analyze verify` + `grub-script-check`)
// ---------------------------------------------------------------------------

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn validate_rendered_artifacts(
    artifacts: &RenderedBootArtifacts,
) -> Result<BootValidationResult, String> {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = env::temp_dir().join(format!(
        "crucible-boot-validate-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("create temp validation dir {}: {e}", tmp_dir.display()))?;
    let _guard = TempDirGuard(tmp_dir.clone());

    let t_file = tmp_dir.join("crucible.target");
    let s_file = tmp_dir.join("crucible-tty1.service");
    let g_script = tmp_dir.join("42_crucible");
    let g_stanza = tmp_dir.join("42_crucible.cfg");

    fs::write(&t_file, &artifacts.target_content)
        .map_err(|e| format!("write temp target: {e}"))?;
    fs::write(&s_file, &artifacts.service_content)
        .map_err(|e| format!("write temp service: {e}"))?;
    fs::write(&g_script, &artifacts.grub_script_content)
        .map_err(|e| format!("write temp grub script: {e}"))?;
    fs::write(&g_stanza, &artifacts.grub_stanza_content)
        .map_err(|e| format!("write temp grub stanza: {e}"))?;

    // 1. Validate systemd units
    let sa_bin = find_tool(&["/usr/bin/systemd-analyze", "systemd-analyze"]);
    let (systemd_analyze_available, systemd_analyze_ok, systemd_analyze_detail) =
        if let Some(sa) = sa_bin {
            let out_norec = Command::new(&sa)
                .args(["verify", "--recursive-errors=no"])
                .arg(&t_file)
                .arg(&s_file)
                .output()
                .map_err(|e| format!("run systemd-analyze verify: {e}"))?;
            let err_norec = String::from_utf8_lossy(&out_norec.stderr).trim().to_string();
            if !out_norec.status.success() || !err_norec.is_empty() {
                return Err(format!(
                    "systemd-analyze verify failed (exit {:?}): {err_norec}",
                    out_norec.status.code()
                ));
            }
            // Also run full graph verify and fail on any Crucible-related error or ordering cycle
            let out_full = Command::new(&sa)
                .arg("verify")
                .arg(&t_file)
                .arg(&s_file)
                .output()
                .map_err(|e| format!("run full systemd-analyze verify: {e}"))?;
            let err_full = String::from_utf8_lossy(&out_full.stderr);
            let bad_lines: Vec<&str> = err_full
                .lines()
                .filter(|l| l.contains("crucible") || l.contains("Found ordering cycle"))
                .collect();
            if !out_full.status.success() || !bad_lines.is_empty() {
                return Err(format!(
                    "systemd-analyze full verify detected unit/ordering error: {}",
                    bad_lines.join(" | ")
                ));
            }
            (true, true, "0 errors, 0 ordering cycles".to_string())
        } else {
            (false, true, "systemd-analyze not found (skipped)".to_string())
        };

    // 2. Execute `42_crucible` with `/bin/sh` (just like `update-grub` runs `/etc/grub.d/42_crucible`
    //    via `exec tail -n +3 $0`) and feed its exact stdout into `grub-script-check`!
    fs::set_permissions(&g_script, fs::Permissions::from_mode(0o755))
        .map_err(|e| format!("chmod temp grub script: {e}"))?;
    let sh_out = Command::new("/bin/sh")
        .arg(&g_script)
        .output()
        .map_err(|e| format!("run /bin/sh on 42_crucible: {e}"))?;
    if !sh_out.status.success() {
        return Err(format!(
            "/bin/sh execution of 42_crucible failed: {}",
            String::from_utf8_lossy(&sh_out.stderr).trim()
        ));
    }
    let emitted = String::from_utf8_lossy(&sh_out.stdout);
    if !emitted.contains("menuentry 'Crucible Appliance (Thin Linux)'") {
        return Err("42_crucible did not emit expected GRUB menuentry stanza".into());
    }
    fs::write(&g_stanza, emitted.as_bytes())
        .map_err(|e| format!("write emitted grub stanza: {e}"))?;

    let gsc_bin = find_tool(&["/usr/bin/grub-script-check", "grub-script-check"]);
    let (grub_script_check_available, grub_script_check_ok, grub_script_check_detail) =
        if let Some(gsc) = gsc_bin {
            let out = Command::new(&gsc)
                .arg(&g_stanza)
                .output()
                .map_err(|e| format!("run grub-script-check: {e}"))?;
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if !out.status.success() || !err.is_empty() {
                return Err(format!(
                    "grub-script-check failed (exit {:?}): {err}",
                    out.status.code()
                ));
            }
            (
                true,
                true,
                "0 syntax errors (exec tail + grub-script-check)".to_string(),
            )
        } else {
            (false, true, "grub-script-check not found (exec tail ok)".to_string())
        };

    Ok(BootValidationResult {
        systemd_analyze_available,
        systemd_analyze_ok,
        systemd_analyze_detail,
        grub_script_check_available,
        grub_script_check_ok,
        grub_script_check_detail,
    })
}

fn write_atomic(path: &Path, content: &str, mode: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("crucible-tmp-{}", std::process::id()));
    fs::write(&tmp, content).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::set_permissions(&tmp, fs::Permissions::from_mode(mode))
        .map_err(|e| format!("chmod {:o} {}: {e}", mode, tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Public Entrypoints: `boot-status`, `boot-install`, `boot-uninstall`
// ---------------------------------------------------------------------------

pub fn run_boot_status(root_dir: &Path) -> BootStatusReport {
    let target_installed = root_dir.join(REL_TARGET).is_file();
    let service_installed = root_dir.join(REL_SERVICE).is_file();
    let grub_installed = root_dir.join(REL_GRUB_SCRIPT).is_file();
    let wants_symlink_present = root_dir.join(REL_SERVICE_WANT).symlink_metadata().is_ok();
    let (host_boot, host_boot_error) = match detect_live_host_boot_info() {
        Ok(info) => (Some(info), None),
        Err(e) => (None, Some(e)),
    };

    BootStatusReport {
        root_dir: root_dir.display().to_string(),
        target_installed,
        service_installed,
        grub_installed,
        wants_symlink_present,
        fully_installed: target_installed && service_installed && grub_installed,
        systemd_analyze_available: find_tool(&["/usr/bin/systemd-analyze", "systemd-analyze"])
            .is_some(),
        grub_script_check_available: find_tool(&[
            "/usr/bin/grub-script-check",
            "grub-script-check",
        ])
        .is_some(),
        update_grub_available: find_tool(&["/usr/sbin/update-grub", "update-grub"]).is_some(),
        host_boot,
        host_boot_error,
    }
}

fn default_workdir_for(user: &str, bin_canon: &Path) -> PathBuf {
    // Prefer the binary's ancestor repo root if it looks like a workspace, else `/home/<user>`
    let mut cur = bin_canon.parent();
    for _ in 0..4 {
        if let Some(d) = cur {
            if d.join("Cargo.toml").is_file() {
                return d.to_path_buf();
            }
            cur = d.parent();
        }
    }
    PathBuf::from(format!("/home/{user}"))
}

pub fn run_boot_install(opts: &BootInstallOptions) -> Result<BootInstallReport, String> {
    validate_username(&opts.user)?;

    if !opts.bin.is_file() {
        return Err(format!(
            "--bin '{}' does not exist or is not a regular file",
            opts.bin.display()
        ));
    }
    let bin_canon = fs::canonicalize(&opts.bin)
        .map_err(|e| format!("canonicalize --bin {}: {e}", opts.bin.display()))?;
    let bin_str = validate_safe_path("--bin", &bin_canon)?;

    let workdir_pb = match &opts.workdir {
        Some(w) => {
            // Validate raw user input before canonicalizing so injection attempts fail closed immediately
            validate_safe_path("--workdir", w)?;
            if w.exists() {
                fs::canonicalize(w).unwrap_or_else(|_| w.clone())
            } else {
                w.clone()
            }
        }
        None => default_workdir_for(&opts.user, &bin_canon),
    };
    let workdir_str = validate_safe_path("--workdir", &workdir_pb)?;

    let model_str = match &opts.model {
        Some(m) => {
            validate_safe_path("--model", m)?;
            let canon = if m.exists() {
                fs::canonicalize(m).unwrap_or_else(|_| m.clone())
            } else {
                m.clone()
            };
            Some(validate_safe_path("--model", &canon)?)
        }
        None => None,
    };

    let extra_kargs = match &opts.extra_kargs {
        Some(raw) => validate_extra_kargs(raw)?,
        None => Vec::new(),
    };

    let host_boot = detect_live_host_boot_info()?;
    let artifacts = render_boot_artifacts(
        opts,
        &host_boot,
        &bin_str,
        &workdir_str,
        model_str.as_deref(),
        &extra_kargs,
    );

    // Pre-write fail-closed validation (runs in both --dry-run and real install!)
    let validation = validate_rendered_artifacts(&artifacts)?;

    let mut wrote_files = false;
    let mut ran_daemon_reload = false;
    let mut ran_update_grub = false;

    if !opts.dry_run {
        let targeting_real_root = is_real_host_root(&opts.root_dir);
        if targeting_real_root && current_euid() != Some(0) {
            return Err(
                "installing to '/' requires root privileges; re-run with `sudo crucible-host boot-install ...` or pass `--root-dir <staging_dir>` / `--dry-run`"
                    .into(),
            );
        }

        write_atomic(&artifacts.target_path, &artifacts.target_content, 0o644)?;
        write_atomic(&artifacts.service_path, &artifacts.service_content, 0o644)?;
        write_atomic(&artifacts.grub_path, &artifacts.grub_script_content, 0o755)?;
        wrote_files = true;

        if targeting_real_root {
            let st_reload = Command::new("systemctl")
                .arg("daemon-reload")
                .status()
                .map_err(|e| format!("failed to run systemctl daemon-reload: {e}"))?;
            if !st_reload.success() {
                return Err(format!(
                    "systemctl daemon-reload failed with exit {:?}",
                    st_reload.code()
                ));
            }
            ran_daemon_reload = true;

            let ug = find_tool(&["/usr/sbin/update-grub", "update-grub"])
                .ok_or_else(|| "update-grub not found in /usr/sbin or PATH".to_string())?;
            let st_grub = Command::new(&ug)
                .status()
                .map_err(|e| format!("failed to run {}: {e}", ug.display()))?;
            if !st_grub.success() {
                return Err(format!(
                    "{} failed with exit {:?}",
                    ug.display(),
                    st_grub.code()
                ));
            }
            ran_update_grub = true;
        }
    }

    Ok(BootInstallReport {
        dry_run: opts.dry_run,
        root_dir: opts.root_dir.display().to_string(),
        user: opts.user.clone(),
        bin: bin_str,
        workdir: workdir_str,
        model: model_str,
        gpu: opts.gpu,
        host_boot,
        validation,
        artifacts,
        wrote_files,
        ran_daemon_reload,
        ran_update_grub,
    })
}

pub fn run_boot_uninstall(opts: &BootUninstallOptions) -> Result<BootUninstallReport, String> {
    let owned_files = [
        opts.root_dir.join(REL_SERVICE_WANT),
        opts.root_dir.join(REL_TARGET),
        opts.root_dir.join(REL_SERVICE),
        opts.root_dir.join(REL_GRUB_SCRIPT),
    ];

    let targeting_real_root = is_real_host_root(&opts.root_dir);
    if !opts.dry_run && targeting_real_root && current_euid() != Some(0) {
        return Err(
            "uninstalling from '/' requires root privileges; re-run with `sudo crucible-host boot-uninstall` or pass `--root-dir <staging_dir>` / `--dry-run`"
                .into(),
        );
    }

    let mut removed_files = Vec::new();
    for p in &owned_files {
        if p.symlink_metadata().is_ok() {
            if !opts.dry_run {
                fs::remove_file(p)
                    .map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
            removed_files.push(p.display().to_string());
        }
    }

    // Remove empty crucible.target.wants directory if present
    let wants_dir = opts.root_dir.join(REL_WANTS_DIR);
    if !opts.dry_run && wants_dir.is_dir() {
        let _ = fs::remove_dir(&wants_dir);
    }

    let mut ran_daemon_reload = false;
    let mut ran_update_grub = false;
    if !opts.dry_run && targeting_real_root {
        if let Ok(st) = Command::new("systemctl").arg("daemon-reload").status() {
            ran_daemon_reload = st.success();
        }
        if let Some(ug) = find_tool(&["/usr/sbin/update-grub", "update-grub"]) {
            if let Ok(st) = Command::new(&ug).status() {
                ran_update_grub = st.success();
            }
        }
    }

    let remaining_files: Vec<String> = owned_files
        .iter()
        .filter(|p| p.symlink_metadata().is_ok())
        .map(|p| p.display().to_string())
        .collect();
    let zero_residue = opts.dry_run || remaining_files.is_empty();

    Ok(BootUninstallReport {
        dry_run: opts.dry_run,
        root_dir: opts.root_dir.display().to_string(),
        removed_files,
        remaining_files,
        ran_daemon_reload,
        ran_update_grub,
        zero_residue,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_tmp_dir(tag: &str) -> PathBuf {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let d = env::temp_dir().join(format!(
            "crucible-v33-boot-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn rejects_root_and_invalid_usernames_and_missing_bin() {
        assert!(validate_username("root").is_err());
        assert!(validate_username("ROOT").is_err());
        assert!(validate_username("").is_err());
        assert!(validate_username("bad;user").is_err());
        assert!(validate_username("../x").is_err());
        assert!(validate_username("User1").is_err());
        assert!(validate_username("demo").is_ok());
        assert!(validate_username("dev_user-1").is_ok());

        let err = run_boot_install(&BootInstallOptions {
            user: "demo".into(),
            bin: PathBuf::from("/nonexistent/crucible-missing-bin"),
            workdir: None,
            model: None,
            gpu: false,
            extra_kargs: None,
            root_dir: PathBuf::from("/tmp"),
            dry_run: true,
        })
        .unwrap_err();
        assert!(err.contains("does not exist"));
    }

    #[test]
    fn rejects_shell_injection_in_workdir_model_and_extra_kargs() {
        assert!(validate_safe_path("--workdir", Path::new("/tmp/ok-dir")).is_ok());
        assert!(validate_safe_path("--workdir", Path::new("/tmp/a;rm -rf /")).is_err());
        assert!(validate_safe_path("--workdir", Path::new("/tmp/$(id)")).is_err());
        assert!(validate_safe_path("--model", Path::new("/tmp/m`id`.gguf")).is_err());
        assert!(validate_safe_path("--model", Path::new("/tmp/a\nb")).is_err());

        assert!(validate_extra_kargs("amd_pstate=active mitigations=off").is_ok());
        assert!(validate_extra_kargs("iommu=pt; reboot").is_err());
        assert!(validate_extra_kargs("$(touch /tmp/pwn)").is_err());
        assert!(validate_extra_kargs("systemd.unit=rescue.target").is_err());
        assert!(validate_extra_kargs("init=/bin/sh").is_err());
    }

    #[test]
    fn parses_unified_root_and_separate_boot_layouts_and_filters_cmdline() {
        let cmdline = "BOOT_IMAGE=/boot/vmlinuz-7.0.0-38-generic root=UUID=1111-2222 ro quiet splash systemd.unit=graphical.target preempt=full rcu_nocbs=all iommu=pt";
        let boot_files = vec![
            "vmlinuz-7.0.0-38-generic".to_string(),
            "initrd.img-7.0.0-38-generic".to_string(),
        ];

        // Case 1: Unified `/` layout (no separate /boot mount)
        let mounts_unified = "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n/dev/nvme0n1p1 /boot/efi vfat rw 0 0\n";
        let info_u =
            parse_host_boot_info(cmdline, mounts_unified, "", "7.0.0-38-generic", &boot_files)
                .unwrap();
        assert!(!info_u.separate_boot);
        assert_eq!(info_u.root_uuid, "1111-2222");
        assert_eq!(info_u.boot_uuid, "1111-2222");
        assert_eq!(info_u.grub_linux_path, "/boot/vmlinuz-7.0.0-38-generic");
        assert_eq!(info_u.grub_initrd_path, "/boot/initrd.img-7.0.0-38-generic");
        assert_eq!(
            info_u.preserved_kargs,
            "root=UUID=1111-2222 ro preempt=full rcu_nocbs=all iommu=pt"
        );
        assert!(!info_u.preserved_kargs.contains("quiet"));
        assert!(!info_u.preserved_kargs.contains("splash"));
        assert!(!info_u.preserved_kargs.contains("BOOT_IMAGE"));
        assert!(!info_u.preserved_kargs.contains("systemd.unit="));

        // Case 2: Separate `/boot` partition
        let mounts_sep = "/dev/nvme0n1p3 / btrfs rw 0 0\n/dev/nvme0n1p2 /boot ext4 rw 0 0\n";
        let fstab_sep = "UUID=3333-4444 / btrfs defaults 0 0\nUUID=5555-6666 /boot ext4 defaults 0 2\n";
        let info_s = parse_host_boot_info(
            "BOOT_IMAGE=/vmlinuz-7.0.0-38-generic root=UUID=3333-4444 ro quiet iommu=pt",
            mounts_sep,
            fstab_sep,
            "7.0.0-38-generic",
            &boot_files,
        )
        .unwrap();
        assert!(info_s.separate_boot);
        assert_eq!(info_s.boot_fs_module, "ext2");
        assert_eq!(info_s.root_uuid, "3333-4444");
        assert_eq!(info_s.boot_uuid, "5555-6666");
        assert_eq!(info_s.grub_linux_path, "/vmlinuz-7.0.0-38-generic");
        assert_eq!(info_s.grub_initrd_path, "/initrd.img-7.0.0-38-generic");
    }

    #[test]
    fn staged_install_status_uninstall_lifecycle_leaves_zero_residue() {
        let root = mk_tmp_dir("lifecycle");
        let workdir = mk_tmp_dir("workdir");
        let fake_bin = workdir.join("crucible");
        fs::write(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let st0 = run_boot_status(&root);
        assert!(!st0.fully_installed);
        assert!(!st0.target_installed);
        assert!(!st0.service_installed);
        assert!(!st0.grub_installed);

        let inst = run_boot_install(&BootInstallOptions {
            user: "demo".into(),
            bin: fake_bin.clone(),
            workdir: Some(workdir.clone()),
            model: None,
            gpu: false,
            extra_kargs: Some("pcie_aspm.policy=performance".into()),
            root_dir: root.clone(),
            dry_run: false,
        })
        .unwrap();
        assert!(inst.wrote_files);
        assert!(!inst.ran_daemon_reload);
        assert!(!inst.ran_update_grub);
        assert!(inst.validation.systemd_analyze_ok);
        assert!(inst.validation.grub_script_check_ok);
        assert!(inst
            .artifacts
            .grub_stanza_content
            .contains("systemd.unit=crucible.target"));
        assert!(inst
            .artifacts
            .service_content
            .contains("User=demo"));
        assert!(!root.join("etc/grub.d/40_custom").exists());

        let grub_mode = fs::metadata(&inst.artifacts.grub_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(grub_mode, 0o755);

        let st1 = run_boot_status(&root);
        assert!(st1.fully_installed);
        assert!(st1.target_installed && st1.service_installed && st1.grub_installed);

        let uninst = run_boot_uninstall(&BootUninstallOptions {
            root_dir: root.clone(),
            dry_run: false,
        })
        .unwrap();
        assert!(uninst.zero_residue);
        assert_eq!(uninst.removed_files.len(), 3);

        let st2 = run_boot_status(&root);
        assert!(!st2.fully_installed);
        assert!(!st2.target_installed && !st2.service_installed && !st2.grub_installed);

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&workdir);
    }
}
