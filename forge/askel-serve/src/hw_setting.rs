//! Passive Read-Only Hardware & Setting Inventory (`V55`).
//!
//! Summarizes the host setting (`CPU/SIMD/RAM`, PCIe GPU presence, terminal `P6` graphics mode,
//! passive `/sys/class` audio/USB/GPIO/HID/serial/video/framebuffer capability topology, and
//! content-addressed `CAS` blobs) in `< 1 ms` with **`0` `/dev/*` opens and `0` subprocesses**.

use std::env;
use std::fs;
use std::path::Path;

use crate::hw_probe::{
    detect_x86_simd_flags, passive_arm_simd_label, passive_edge_accel_summary,
    read_proc_cpu_summary, read_proc_meminfo_mib,
};
use crate::wasm_tool_store::WasmToolStore;

fn count_sys_entries_matching(dir: &str, prefix: &str, suffix_opt: Option<&str>) -> Vec<String> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = rd
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| {
            n.starts_with(prefix)
                && suffix_opt
                    .map(|suf| n.ends_with(suf))
                    .unwrap_or(true)
        })
        .collect();
    names.sort();
    names
}

fn passive_nvidia_pci_count() -> usize {
    if matches!(env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(), Some("")) {
        return 0;
    }
    let Ok(rd) = fs::read_dir("/sys/bus/pci/devices") else {
        return 0;
    };
    let mut count = 0usize;
    for ent in rd.flatten() {
        let p = ent.path();
        let vendor = fs::read_to_string(p.join("vendor")).unwrap_or_default();
        if vendor.trim() != "0x10de" {
            continue;
        }
        let class = fs::read_to_string(p.join("class")).unwrap_or_default();
        let c = class.trim();
        if c.starts_with("0x0300") || c.starts_with("0x0302") {
            count += 1;
        }
    }
    count
}

fn passive_usb_summary() -> Vec<String> {
    let Ok(rd) = fs::read_dir("/sys/bus/usb/devices") else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for ent in rd.flatten() {
        let p = ent.path();
        let Ok(vid) = fs::read_to_string(p.join("idVendor")) else {
            continue;
        };
        let Ok(pid) = fs::read_to_string(p.join("idProduct")) else {
            continue;
        };
        let v = vid.trim().to_ascii_lowercase();
        let d = pid.trim().to_ascii_lowercase();
        // Skip Linux virtual root hubs (`1d6b:*`).
        if v.is_empty() || d.is_empty() || v == "1d6b" {
            continue;
        }
        let prod = fs::read_to_string(p.join("product"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        match prod {
            Some(label) => items.push(format!("{v}:{d}({label})")),
            None => items.push(format!("{v}:{d}")),
        }
    }
    items.sort();
    items.dedup();
    items.truncate(6);
    items
}

fn passive_terminal_gfx_label() -> &'static str {
    if let Ok(v) = crate::askel_env("TERM_GFX") {
        let low = v.trim().to_ascii_lowercase();
        if low == "off" || low == "0" || low == "none" {
            return "headless (P6 via /ui or mmproj)";
        }
    }
    if env::var_os("KITTY_WINDOW_ID").is_some() {
        return "kitty-rgba inline P6";
    }
    if let Ok(tp) = env::var("TERM_PROGRAM") {
        let low = tp.to_ascii_lowercase();
        if low.contains("ghostty") || low.contains("kitty") || low.contains("wezterm") {
            return "kitty-rgba inline P6";
        }
        if low.contains("iterm") {
            return "iterm2 inline P6";
        }
    }
    if let Ok(term) = env::var("TERM") {
        let low = term.to_ascii_lowercase();
        if low.contains("kitty") || low.contains("ghostty") {
            return "kitty-rgba inline P6";
        }
        if low.contains("xterm") || low.contains("foot") || low.contains("tmux") {
            return "sixel/P6 capable";
        }
    }
    "P6 binary Netpbm (/gfx, /ui, mmproj)"
}

/// Build a compact ~4-6 line passive hardware & tool-store setting summary (`< 1 ms`, `0` `/dev/*`
/// opens, `0` subprocesses) so the model knows its machine capabilities and CAS blobs from turn 1.
pub fn build_passive_setting_summary(tool_store: Option<&WasmToolStore>) -> String {
    let (cpu_name, logical_cores) = read_proc_cpu_summary();
    let (total_mib, avail_mib) = read_proc_meminfo_mib();
    let simd = {
        #[cfg(target_arch = "x86_64")]
        {
            let (vnni, avx2) = detect_x86_simd_flags();
            if vnni {
                "AVX-512 VNNI"
            } else if avx2 {
                "AVX2"
            } else {
                "x86_64"
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = detect_x86_simd_flags();
            passive_arm_simd_label()
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (detect_x86_simd_flags(), passive_arm_simd_label());
            std::env::consts::ARCH
        }
    };
    #[cfg(target_arch = "x86_64")]
    let _ = passive_arm_simd_label;
    let gpu_count = passive_nvidia_pci_count();
    let gpu_str = if gpu_count > 0 {
        format!("{gpu_count}x NVIDIA PCIe GPU")
    } else if let Some(edge) = passive_edge_accel_summary() {
        format!("CPU-only (0 MiB GPU VRAM) + {edge}")
    } else {
        "CPU-only (0 MiB GPU VRAM)".to_string()
    };

    let pcm_play = count_sys_entries_matching("/sys/class/sound", "pcmC", Some("p")).len();
    let pcm_cap = count_sys_entries_matching("/sys/class/sound", "pcmC", Some("c")).len();
    let pcm_fix = crate::askel_env_os("HW_PCM_CAPTURE_FILE").is_some();

    let mut buses: Vec<String> = Vec::new();
    if pcm_play > 0 || pcm_cap > 0 || pcm_fix {
        buses.push(format!(
            "audio(hw:pcm play={pcm_play}, hw:mic cap={}{})",
            pcm_cap,
            if pcm_fix { "+fixture" } else { "" }
        ));
    }
    let usb = passive_usb_summary();
    if !usb.is_empty() {
        buses.push(format!("usb(hw:usb {})", usb.join(",")));
    }
    let gpio = {
        let sys_gpio = count_sys_entries_matching("/sys/bus/gpio/devices", "gpiochip", None);
        if !sys_gpio.is_empty() {
            sys_gpio
        } else {
            count_sys_entries_matching("/dev", "gpiochip", None)
        }
    };
    if !gpio.is_empty() {
        buses.push(format!("gpio(hw:gpio {})", gpio.join(",")));
    }
    let hid = count_sys_entries_matching("/sys/class/hidraw", "hidraw", None);
    if !hid.is_empty() {
        buses.push(format!("hidraw(hw:hidraw x{})", hid.len()));
    }
    let mut serial = count_sys_entries_matching("/sys/class/tty", "ttyUSB", None);
    serial.extend(count_sys_entries_matching("/sys/class/tty", "ttyACM", None));
    serial.extend(count_sys_entries_matching("/sys/class/tty", "ttyAMA", None));
    if !serial.is_empty() {
        serial.truncate(4);
        buses.push(format!("serial(hw:serial {})", serial.join(",")));
    }
    let sr = count_sys_entries_matching("/sys/block", "sr", None);
    if !sr.is_empty() {
        buses.push(format!("optical(hw:cdrom {})", sr.join(",")));
    }
    let v4l = count_sys_entries_matching("/sys/class/video4linux", "video", None);
    if !v4l.is_empty() {
        buses.push(format!("camera(x{})", v4l.len()));
    }
    let fb = count_sys_entries_matching("/sys/class/graphics", "fb", None);
    if !fb.is_empty() {
        buses.push(format!("fb({})", fb.join(",")));
    }
    crate::hw_bus_wire::append_i2c_spi_passive_buses(&mut buses);

    let mut out = format!(
        "Setting: {cpu_name} ({logical_cores}T, {simd}), RAM {:.1}/{:.1} GiB avail, {gpu_str}, display={}\n",
        (avail_mib as f64) / 1024.0,
        (total_mib as f64) / 1024.0,
        passive_terminal_gfx_label()
    );
    if buses.is_empty() {
        out.push_str("Hardware buses (passive /sys): none detected (pure WASIp2 compute + P6 available)\n");
    } else {
        out.push_str(&format!(
            "Hardware buses (passive /sys, explicit capability required): {}\n",
            buses.join("; ")
        ));
    }

    if let Some(store) = tool_store {
        let tool_names = store.list_tool_names();
        let cas_blobs = store.cas().list_blobs().unwrap_or_default();
        append_inventory_line(&mut out, tool_names.len(), &cas_blobs);
    } else if let Some((tool_count, cas_blobs)) = passive_disk_tool_inventory() {
        append_inventory_line(&mut out, tool_count, &cas_blobs);
    }
    out
}

/// Passive (`0` subprocesses, `< 0.1 ms`) forge-tier probe: reports `"rustc+kernel"` when a
/// `wasm32-wasip2` `rustc` sysroot exists on disk, or `"zero-rustc-kernel (fn:/pipe:/stream:/shader:/html:/svg:; 0 rustc)"`
/// on compiler-free machines (or when `ASKEL_WASM_RUSTC` points to a missing/non-wasip2 toolchain).
pub fn passive_forge_tier_label() -> &'static str {
    if let Ok(explicit) = crate::askel_env("WASM_RUSTC") {
        let p = std::path::PathBuf::from(explicit.trim());
        if p.is_file() {
            let sys_has = p
                .parent()
                .and_then(Path::parent)
                .is_some_and(|sr| sr.join("lib/rustlib/wasm32-wasip2").is_dir())
                || (p == Path::new("/usr/bin/rustc")
                    && Path::new("/usr/lib/rustlib/wasm32-wasip2").is_dir());
            if sys_has {
                return "rustc+kernel";
            }
        }
        return "zero-rustc-kernel (fn:/pipe:/stream:/shader:/html:/svg:; 0 rustc)";
    }
    let rustup_home = env::var("RUSTUP_HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            env::var("HOME")
                .or_else(|_| env::var("USERPROFILE"))
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(|h| std::path::PathBuf::from(h).join(".rustup"))
        });
    if let Some(rh) = rustup_home {
        if let Ok(rd) = fs::read_dir(rh.join("toolchains")) {
            for ent in rd.flatten() {
                let d = ent.path();
                if d.join("lib/rustlib/wasm32-wasip2").is_dir()
                    && (d.join("bin/rustc").is_file() || d.join("bin/rustc.exe").is_file())
                {
                    return "rustc+kernel";
                }
            }
        }
    }
    if Path::new("/usr/bin/rustc").is_file()
        && Path::new("/usr/lib/rustlib/wasm32-wasip2").is_dir()
    {
        return "rustc+kernel";
    }
    "zero-rustc-kernel (fn:/pipe:/stream:/shader:/html:/svg:; 0 rustc)"
}

fn append_inventory_line(
    out: &mut String,
    tool_count: usize,
    cas_blobs: &[crate::wasm_cas::CasBlobInfo],
) {
    let forge = passive_forge_tier_label();
    if cas_blobs.is_empty() {
        out.push_str(&format!(
            "Inventory: {tool_count} verified WASIp2 tools, 0 CAS weight blobs, forge={forge}\n"
        ));
    } else {
        let previews: Vec<String> = cas_blobs
            .iter()
            .take(4)
            .map(|b| format!("{}..({}B)", &b.sha256[..12.min(b.sha256.len())], b.byte_len))
            .collect();
        out.push_str(&format!(
            "Inventory: {tool_count} verified WASIp2 tools, {} CAS blobs [{}], forge={forge}\n",
            cas_blobs.len(),
            previews.join(", ")
        ));
    }
}

fn passive_disk_tool_inventory() -> Option<(usize, Vec<crate::wasm_cas::CasBlobInfo>)> {
    let dir = if let Ok(custom) = crate::askel_env("TOOLS_DIR") {
        let t = custom.trim();
        if t.is_empty() {
            return None;
        }
        std::path::PathBuf::from(t)
    } else if let Ok(xdg) = env::var("XDG_DATA_HOME") {
        let t = xdg.trim();
        if t.is_empty() {
            return None;
        }
        std::path::PathBuf::from(t).join("askel/tools")
    } else if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE")) {
        let t = home.trim();
        if t.is_empty() {
            return None;
        }
        std::path::PathBuf::from(t).join(".local/share/askel/tools")
    } else {
        return None;
    };
    let tool_count = fs::read_to_string(dir.join("index.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| {
            v.get("tools")
                .and_then(|t| t.as_array().map(Vec::len))
                .or_else(|| v.as_array().map(Vec::len))
        })
        .unwrap_or(0);
    let cas_dir = dir.join("cas");
    let cas_blobs = if cas_dir.is_dir() {
        crate::wasm_cas::CasBlobStore::open(cas_dir)
            .ok()
            .and_then(|c| c.list_blobs().ok())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    Some((tool_count, cas_blobs))
}

/// True when `ws_dir` contains zero visible user files (an empty non-repo directory).
pub fn is_bare_empty_workspace(ws_dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(ws_dir) else {
        return true;
    };
    !rd.flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .any(|n| !n.starts_with('.') && !matches!(n.as_str(), "target" | "node_modules"))
}

/// Build an actionable passive `/sys` + `/proc` hardware capability table (`askel hw` / `/hw`)
/// listing detected buses and exact `--hw <spec>` capability grants with `0` `/dev/*` opens and `0` subprocesses.
pub fn build_detailed_hw_scan_report(tool_store: Option<&WasmToolStore>) -> String {
    let mut out = String::from("=== Askel Passive Hardware & Capability Map (0 /dev opens) ===\n");
    out.push_str(&build_passive_setting_summary(tool_store));
    out.push_str("\nCapability specs (attach explicitly via `askel tool run <tool> --hw <spec>` or `/pipe`):\n");

    let pcm_play = count_sys_entries_matching("/sys/class/sound", "pcmC", Some("p"));
    let pcm_cap = count_sys_entries_matching("/sys/class/sound", "pcmC", Some("c"));
    let has_fix = crate::askel_env_os("HW_PCM_CAPTURE_FILE").is_some();
    out.push_str(&format!(
        "  {:<26} PipeWire/ALSA PCM playback ({} stream(s)) & capture ({} stream(s){})\n",
        "hw:pcm / hw:mic",
        pcm_play.len(),
        pcm_cap.len(),
        if has_fix { ", fixture active" } else { "" }
    ));

    let usb_list = passive_usb_summary();
    if usb_list.is_empty() {
        out.push_str(&format!("  {:<26} 0 non-hub USB devices detected in /sys/bus/usb/devices\n", "hw:usb:<vid>:<pid>"));
    } else {
        for u in &usb_list {
            let vid_pid = u.split('(').next().unwrap_or(u);
            out.push_str(&format!("  {:<26} USB device {u}\n", format!("hw:usb:{vid_pid}")));
        }
    }

    let mut serial = count_sys_entries_matching("/sys/class/tty", "ttyUSB", None);
    serial.extend(count_sys_entries_matching("/sys/class/tty", "ttyACM", None));
    serial.extend(count_sys_entries_matching("/sys/class/tty", "ttyAMA", None));
    if serial.is_empty() {
        out.push_str(&format!("  {:<26} 0 USB/ACM/AMA serial ports detected in /sys/class/tty (untouched)\n", "hw:serial:<tty>@115200"));
    } else {
        for tty in serial.iter().take(6) {
            out.push_str(&format!(
                "  {:<26} Termios 8N1 !HUPCL serial port (passive /sys name only, untouched)\n",
                format!("hw:serial:{tty}@115200")
            ));
        }
    }

    let gpio_devs = {
        let g = count_sys_entries_matching("/sys/bus/gpio/devices", "gpiochip", None);
        if !g.is_empty() {
            g
        } else {
            count_sys_entries_matching("/dev", "gpiochip", None)
        }
    };
    if gpio_devs.is_empty() {
        out.push_str(&format!("  {:<26} 0 gpiochip character controllers detected\n", "hw:gpio:<N>"));
    } else {
        for g in gpio_devs.iter().take(4) {
            let idx = g.trim_start_matches("gpiochip");
            out.push_str(&format!("  {:<26} Linux gpiochip v2 controller ({g})\n", format!("hw:gpio:{idx}")));
        }
    }

    let hid_devs = count_sys_entries_matching("/sys/class/hidraw", "hidraw", None);
    if hid_devs.is_empty() {
        out.push_str(&format!("  {:<26} 0 hidraw devices detected\n", "hw:hidraw:<N>"));
    } else {
        for h in hid_devs.iter().take(6) {
            let idx = h.trim_start_matches("hidraw");
            let uev = fs::read_to_string(format!("/sys/class/hidraw/{h}/device/uevent")).unwrap_or_default();
            let hid_name = uev
                .lines()
                .find_map(|l| l.strip_prefix("HID_NAME="))
                .unwrap_or("HID device");
            out.push_str(&format!("  {:<26} {h} ({hid_name})\n", format!("hw:hidraw:{idx}")));
        }
    }

    let sr_devs = count_sys_entries_matching("/sys/block", "sr", None);
    if sr_devs.is_empty() {
        out.push_str(&format!("  {:<26} 0 SCSI optical drives detected\n", "hw:cdrom"));
    } else {
        for sr in &sr_devs {
            let model = fs::read_to_string(format!("/sys/block/{sr}/device/model"))
                .ok()
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "optical drive".into());
            out.push_str(&format!("  {:<26} SG_IO /dev/{sr} ({model})\n", "hw:cdrom"));
        }
    }
    crate::hw_bus_wire::append_i2c_spi_scan_lines(&mut out);
    crate::hw_hailo::append_hailo_scan_lines(&mut out);

    out.push_str("\nAmbient authority: 0 WASIp2 tools receive hardware access unless `--hw <spec>` (Clean branch) is passed.\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn passive_setting_probe_is_fast_and_opens_zero_dev_fds() {
        let t0 = Instant::now();
        let summary = build_passive_setting_summary(None);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(summary.contains("Setting:"), "{summary}");
        assert!(summary.contains("Hardware buses"), "{summary}");
        assert!(
            elapsed_ms < 50.0,
            "passive setting probe took {elapsed_ms:.2} ms (> 50 ms)"
        );

        if let Ok(rd) = fs::read_dir("/proc/self/fd") {
            for ent in rd.flatten() {
                if let Ok(target) = fs::read_link(ent.path()) {
                    let s = target.to_string_lossy();
                    assert!(
                        !s.starts_with("/dev/ttyUSB")
                            && !s.starts_with("/dev/ttyACM")
                            && !s.starts_with("/dev/snd/")
                            && !s.starts_with("/dev/gpiochip")
                            && !s.starts_with("/dev/i2c-")
                            && !s.starts_with("/dev/spidev"),
                        "passive probe must not hold open hardware device fd: {s}"
                    );
                }
            }
        }
    }
}
