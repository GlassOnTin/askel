//! Low-level `/proc` and `/sys` hardware probes (`0` subprocesses, `< 1 ms`) and NVIDIA
//! compute-capability / VRAM heuristics for [`crate::model_catalog::HardwareProfile`].

use std::fs;
use std::path::{Path, PathBuf};

use crate::cli_ux::infer_quant_hint;

const MIB: u64 = 1024 * 1024;

pub(crate) fn read_proc_cpu_summary() -> (String, usize) {
    let Ok(text) = fs::read_to_string("/proc/cpuinfo") else {
        return ("CPU".into(), 1);
    };
    let mut model = None;
    let mut count = 0usize;
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if key == "processor" {
                count += 1;
            } else if model.is_none()
                && (key == "model name" || key == "Model" || key == "Processor")
            {
                let val = v.trim();
                if !val.is_empty() {
                    model = Some(val.to_string());
                }
            }
        }
    }
    if count == 0 {
        count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
    }
    if model.is_none() {
        model = fs::read_to_string("/proc/device-tree/model")
            .ok()
            .map(|s| s.trim_matches('\0').trim().to_string())
            .filter(|s| !s.is_empty());
    }
    (model.unwrap_or_else(|| "CPU".into()), count.max(1))
}

pub(crate) fn detect_x86_simd_flags() -> (bool, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        let vnni = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vnni");
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        (vnni, avx2)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (false, false)
    }
}

pub(crate) fn read_proc_meminfo_mib() -> (u64, u64) {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return (8_192, 4_096);
    };
    let mut total_kib = 0u64;
    let mut avail_kib = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = parse_kib_field(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = parse_kib_field(rest);
        }
    }
    if avail_kib == 0 {
        avail_kib = total_kib / 2;
    }
    (total_kib / 1024, avail_kib / 1024)
}

fn parse_kib_field(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(0)
}

pub(crate) fn read_cgroup_memory_max_mib() -> Option<u64> {
    let cg_text = fs::read_to_string("/proc/self/cgroup").ok()?;
    for line in cg_text.lines() {
        if let Some(rel) = line.strip_prefix("0::") {
            let trimmed = rel.trim().trim_start_matches('/');
            let max_path = if trimmed.is_empty() {
                PathBuf::from("/sys/fs/cgroup/memory.max")
            } else {
                PathBuf::from("/sys/fs/cgroup")
                    .join(trimmed)
                    .join("memory.max")
            };
            if let Ok(val) = fs::read_to_string(max_path) {
                let v = val.trim();
                if v != "max" {
                    if let Ok(bytes) = v.parse::<u64>() {
                        if bytes > 0 && bytes < (1u64 << 50) {
                            return Some(bytes / MIB);
                        }
                    }
                }
            }
        }
    }
    None
}

fn normalize_sysfs_pci_bdf(raw_bdf: &str) -> String {
    let low = raw_bdf.trim().to_ascii_lowercase();
    if let Some(stripped) = low.strip_prefix("0000") {
        if stripped.starts_with("0000:") {
            return stripped.to_string();
        }
    }
    low
}

pub(crate) fn read_sysfs_bar1_vram_mib(raw_bdf: &str) -> Option<u64> {
    let bdf = normalize_sysfs_pci_bdf(raw_bdf);
    let res_path = PathBuf::from("/sys/bus/pci/devices")
        .join(&bdf)
        .join("resource");
    let text = fs::read_to_string(res_path).ok()?;
    let bar1 = text.lines().nth(1)?;
    let mut cols = bar1.split_whitespace();
    let start = u64::from_str_radix(cols.next()?.trim_start_matches("0x"), 16).ok()?;
    let end = u64::from_str_radix(cols.next()?.trim_start_matches("0x"), 16).ok()?;
    if end <= start {
        return None;
    }
    let bar_mib = (end - start + 1) / MIB;
    if bar_mib >= 4_096 {
        Some(bar_mib)
    } else {
        None
    }
}

pub(crate) fn read_sysfs_pcie_link_width(raw_bdf: &str) -> Option<u8> {
    let bdf = normalize_sysfs_pci_bdf(raw_bdf);
    let base = PathBuf::from("/sys/bus/pci/devices").join(&bdf);
    for file in ["current_link_width", "max_link_width"] {
        if let Ok(s) = fs::read_to_string(base.join(file)) {
            if let Ok(w) = s.trim().parse::<u8>() {
                if w > 0 {
                    return Some(w);
                }
            }
        }
    }
    None
}

/// Infer usable VRAM MiB from an NVIDIA GPU marketing name when unattached/idle and ReBAR is off.
pub fn infer_nvidia_vram_mib_from_name(name: &str) -> Option<u64> {
    let low = name.to_ascii_lowercase();
    if low.contains("rtx pro 6000") {
        Some(97_887)
    } else if low.contains("rtx pro 5000") {
        Some(49_140)
    } else if low.contains("rtx pro 4500") || low.contains("rtx 5090") {
        Some(32_607)
    } else if low.contains("rtx pro 4000") || low.contains("rtx 4090") || low.contains("rtx 3090") {
        Some(24_564)
    } else if low.contains("rtx 5080")
        || low.contains("rtx 5070 ti")
        || low.contains("rtx 4080")
        || low.contains("4070 ti super")
        || low.contains("16gb")
    {
        Some(16_303)
    } else if low.contains("rtx 5070") || low.contains("rtx 4070") || low.contains("12gb") {
        Some(12_227)
    } else if low.contains("rtx 5060") || low.contains("rtx 4060") || low.contains("8gb") {
        Some(8_151)
    } else if low.contains("h200") {
        Some(143_771)
    } else if low.contains("h100") || low.contains("a100-sxm4-80") || low.contains("80gb") {
        Some(81_559)
    } else if low.contains("l40") || low.contains("6000 ada") || low.contains("a6000") {
        Some(49_140)
    } else {
        let _ = infer_quant_hint(Path::new(""));
        None
    }
}

/// True for NVIDIA Blackwell `sm_120` workstation / consumer GPUs.
pub fn is_blackwell_sm120_gpu_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("rtx 50")
        || (low.contains("rtx pro") && low.contains("blackwell"))
        || low.contains("rtx pro 6000")
        || low.contains("rtx pro 5000")
        || low.contains("rtx pro 4500")
        || low.contains("rtx pro 4000")
        || low.contains("gb20")
        || low.contains("gb10")
}

/// True for NVIDIA `sm_80+` GPUs (Ampere `sm_80`/`sm_86`, Ada `sm_89`, Hopper `sm_90`,
/// and Blackwell `sm_120`) supported by `qwen4_cuda.fatbin` (`__dp4a` + `mma.m16n8k32`).
pub fn is_cuda_sm80_plus_gpu_name(name: &str) -> bool {
    if is_blackwell_sm120_gpu_name(name) {
        return true;
    }
    let low = name.to_ascii_lowercase();
    if low.contains("gtx 10")
        || low.contains("gtx 16")
        || low.contains("rtx 20")
        || low.contains("tesla t4")
        || low.contains("quadro rtx")
        || low.contains("v100")
        || low.contains("p100")
        || low.contains("p40")
    {
        return false;
    }
    low.contains("rtx 30")
        || low.contains("rtx 40")
        || low.contains("rtx a")
        || low.contains("ada")
        || low.contains("a100")
        || low.contains("a800")
        || low.contains("a40")
        || low.contains("a30")
        || low.contains("a10")
        || low.contains("a16")
        || low.contains("l40")
        || low.contains("nvidia l4")
        || low.ends_with(" l4")
        || low.contains("h100")
        || low.contains("h200")
        || low.contains("h800")
        || low.contains("gh200")
        || low.contains("b100")
        || low.contains("b200")
        || low.contains("gb200")
}

/// Passive ARM64 SIMD tier label (`"ARM64 NEON+SDOT"` on Cortex-A76 / Apple Silicon / Neoverse).
pub(crate) fn passive_arm_simd_label() -> &'static str {
    if askel_runtime::quant_k::has_aarch64_dotprod() {
        "ARM64 NEON+SDOT"
    } else {
        "ARM64 NEON"
    }
}

/// Passive (`0` `/dev/*` opens, `0` subprocesses) scan for non-NVIDIA edge accelerators:
/// - Hailo PCIe AI processors (`0x1e60`: `0x45c4` `Hailo-10H AI HAT+ 2`, `0x2864` `Hailo-8/8L AI HAT+`)
/// - Broadcom VideoCore VII `V3D` Vulkan compute render node (`brcm,2712-v3d`)
pub(crate) fn passive_edge_accel_summary() -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Ok(rd) = fs::read_dir("/sys/bus/pci/devices") {
        for ent in rd.flatten() {
            let p = ent.path();
            let vid = fs::read_to_string(p.join("vendor")).unwrap_or_default();
            if vid.trim().eq_ignore_ascii_case("0x1e60") {
                let did = fs::read_to_string(p.join("device"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                let bdf = ent.file_name().to_string_lossy().into_owned();
                let name = match did.as_str() {
                    "0x45c4" => "Hailo-10H AI HAT+ 2 [1e60:45c4]",
                    "0x2864" => "Hailo-8/8L AI HAT+ [1e60:2864]",
                    _ => "Hailo PCIe NPU [1e60]",
                };
                if Path::new("/dev/hailo0").exists() {
                    parts.push(format!("{name}@{bdf} [/dev/hailo0]"));
                } else {
                    parts.push(format!("{name}@{bdf}"));
                }
            }
        }
    }
    if let Ok(rd) = fs::read_dir("/sys/class/drm") {
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if !name.starts_with("renderD") {
                continue;
            }
            let uev = fs::read_to_string(ent.path().join("device/uevent")).unwrap_or_default();
            if uev.contains("brcm,2712-v3d") {
                parts.push("VideoCore VII V3D [Vulkan]".into());
                break;
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        parts.sort();
        parts.dedup();
        Some(parts.join(" + "))
    }
}
