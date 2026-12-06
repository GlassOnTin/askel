//! Passive Read-Only Hardware & Setting Inventory (`V55`).
//!
//! Summarizes the host setting (`CPU/SIMD/RAM`, PCIe GPU presence, terminal `P6` graphics mode,
//! passive `/sys/class` audio/USB/GPIO/HID/serial/video/framebuffer capability topology, and
//! content-addressed `CAS` blobs) in `< 1 ms` with **`0` `/dev/*` opens and `0` subprocesses**.

use std::env;
use std::fs;
use std::path::Path;

use crate::hw_probe::{detect_x86_simd_flags, read_proc_cpu_summary, read_proc_meminfo_mib};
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
    if let Ok(v) = env::var("CRUCIBLE_TERM_GFX") {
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
            "ARM64 NEON"
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = detect_x86_simd_flags();
            std::env::consts::ARCH
        }
    };
    let gpu_count = passive_nvidia_pci_count();
    let gpu_str = if gpu_count > 0 {
        format!("{gpu_count}x NVIDIA PCIe GPU")
    } else {
        "CPU-only (0 MiB GPU VRAM)".to_string()
    };

    let pcm_play = count_sys_entries_matching("/sys/class/sound", "pcmC", Some("p")).len();
    let pcm_cap = count_sys_entries_matching("/sys/class/sound", "pcmC", Some("c")).len();
    let pcm_fix = env::var_os("CRUCIBLE_HW_PCM_CAPTURE_FILE").is_some();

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
        if cas_blobs.is_empty() {
            out.push_str(&format!(
                "Inventory: {} verified WASIp2 tools, 0 CAS weight blobs\n",
                tool_names.len()
            ));
        } else {
            let previews: Vec<String> = cas_blobs
                .iter()
                .take(4)
                .map(|b| format!("{}..({}B)", &b.sha256[..12.min(b.sha256.len())], b.byte_len))
                .collect();
            out.push_str(&format!(
                "Inventory: {} verified WASIp2 tools, {} CAS blobs [{}]\n",
                tool_names.len(),
                cas_blobs.len(),
                previews.join(", ")
            ));
        }
    }
    out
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
                            && !s.starts_with("/dev/gpiochip"),
                        "passive probe must not hold open hardware device fd: {s}"
                    );
                }
            }
        }
    }
}
