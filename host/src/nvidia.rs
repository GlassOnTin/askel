use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::json::JsonValue;
use crate::sysfs::normalize_bdf;

#[derive(Debug, Clone)]
pub struct NvidiaGpuStatus {
    pub index: u32,
    pub bdf: String,
    pub name: String,
    pub driver_version: String,
    pub power_limit_w: f64,
    pub power_max_limit_w: f64,
    pub power_default_limit_w: f64,
    pub memory_used_mib: u64,
    pub memory_total_mib: u64,
    pub display_active: bool,
    pub device_minor: Option<u32>,
    pub uuid: Option<String>,
    pub vbios: Option<String>,
}

impl NvidiaGpuStatus {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("index", self.index.into()),
            ("bdf", self.bdf.clone().into()),
            ("name", self.name.clone().into()),
            ("driver_version", self.driver_version.clone().into()),
            ("power_limit_w", self.power_limit_w.into()),
            ("power_max_limit_w", self.power_max_limit_w.into()),
            ("power_default_limit_w", self.power_default_limit_w.into()),
            ("memory_used_mib", self.memory_used_mib.into()),
            ("memory_total_mib", self.memory_total_mib.into()),
            ("display_active", self.display_active.into()),
            ("device_minor", self.device_minor.into()),
            ("uuid", self.uuid.clone().into()),
            ("vbios", self.vbios.clone().into()),
        ])
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuTenant {
    pub bdf: String,
    pub pid: u32,
    pub process_name: String,
    pub used_memory_mib: Option<u64>,
    pub source: String,
}

impl GpuTenant {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("bdf", self.bdf.clone().into()),
            ("pid", self.pid.into()),
            ("process_name", self.process_name.clone().into()),
            ("used_memory_mib", self.used_memory_mib.into()),
            ("source", self.source.clone().into()),
        ])
    }
}

#[derive(Debug, Clone, Default)]
pub struct ProcNvidiaGpuInfo {
    pub device_minor: Option<u32>,
    pub uuid: Option<String>,
    pub vbios: Option<String>,
}

pub fn read_proc_nvidia_info(bdf: &str) -> Option<ProcNvidiaGpuInfo> {
    let norm = normalize_bdf(bdf).ok()?;
    let path = Path::new("/proc/driver/nvidia/gpus")
        .join(&norm)
        .join("information");
    let text = fs::read_to_string(path).ok()?;
    let mut info = ProcNvidiaGpuInfo::default();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "Device Minor" => info.device_minor = val.parse().ok(),
                "GPU UUID" => info.uuid = Some(val.to_string()),
                "Video BIOS" => info.vbios = Some(val.to_string()),
                _ => {}
            }
        }
    }
    Some(info)
}

pub fn query_nvidia_gpus() -> Result<Vec<NvidiaGpuStatus>, String> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,pci.bus_id,name,driver_version,power.limit,power.max_limit,power.default_limit,memory.used,memory.total,display_active",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("failed to execute nvidia-smi: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "nvidia-smi --query-gpu failed (exit {:?}): {}",
            output.status.code(),
            stderr.trim()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut gpus = parse_nvidia_gpu_csv(&stdout)?;
    for gpu in &mut gpus {
        if let Some(proc_info) = read_proc_nvidia_info(&gpu.bdf) {
            gpu.device_minor = proc_info.device_minor;
            gpu.uuid = proc_info.uuid;
            gpu.vbios = proc_info.vbios;
        }
    }
    Ok(gpus)
}

pub fn parse_nvidia_gpu_csv(csv: &str) -> Result<Vec<NvidiaGpuStatus>, String> {
    let mut out = Vec::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 10 {
            return Err(format!("unexpected nvidia-smi GPU row: '{trimmed}'"));
        }
        let index: u32 = cols[0]
            .parse()
            .map_err(|_| format!("invalid GPU index '{}'", cols[0]))?;
        let bdf = normalize_bdf(cols[1])?;
        let parse_f = |s: &str| -> f64 { s.parse::<f64>().unwrap_or(0.0) };
        let parse_u = |s: &str| -> u64 { s.parse::<u64>().unwrap_or(0) };
        let display_active = cols[9].eq_ignore_ascii_case("enabled");

        out.push(NvidiaGpuStatus {
            index,
            bdf,
            name: cols[2].to_string(),
            driver_version: cols[3].to_string(),
            power_limit_w: parse_f(cols[4]),
            power_max_limit_w: parse_f(cols[5]),
            power_default_limit_w: parse_f(cols[6]),
            memory_used_mib: parse_u(cols[7]),
            memory_total_mib: parse_u(cols[8]),
            display_active,
            device_minor: None,
            uuid: None,
            vbios: None,
        });
    }
    Ok(out)
}

pub fn query_compute_apps() -> Result<Vec<GpuTenant>, String> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("failed to execute nvidia-smi compute-apps query: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "nvidia-smi --query-compute-apps failed (exit {:?}): {}",
            output.status.code(),
            stderr.trim()
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_compute_apps_csv(&stdout)
}

pub fn parse_compute_apps_csv(csv: &str) -> Result<Vec<GpuTenant>, String> {
    let mut out = Vec::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 4 {
            return Err(format!(
                "unexpected nvidia-smi compute-apps row: '{trimmed}'"
            ));
        }
        let bdf = normalize_bdf(cols[0])?;
        let pid: u32 = cols[1]
            .parse()
            .map_err(|_| format!("invalid PID '{}'", cols[1]))?;
        let used_memory_mib = cols[3].parse::<u64>().ok();
        out.push(GpuTenant {
            bdf,
            pid,
            process_name: cols[2].to_string(),
            used_memory_mib,
            source: "nvidia-smi:compute-apps".to_string(),
        });
    }
    Ok(out)
}

/// Defense-in-depth scan of readable `/proc/<pid>/fd` entries referencing `/dev/nvidia<minor>`.
/// Captures processes holding an open character device node even if they have 0 MiB compute allocations.
pub fn scan_dev_nvidia_holders(bdf: &str, device_minor: u32) -> Vec<GpuTenant> {
    let target_dev = format!("/dev/nvidia{device_minor}");
    let my_pid = std::process::id();
    let mut holders = Vec::new();

    let entries = match fs::read_dir("/proc") {
        Ok(e) => e,
        Err(_) => return holders,
    };

    for entry in entries.flatten() {
        let fname = entry.file_name().to_string_lossy().to_string();
        let pid: u32 = match fname.parse() {
            Ok(p) if p != my_pid => p,
            _ => continue,
        };
        let fd_dir = entry.path().join("fd");
        let fds = match fs::read_dir(&fd_dir) {
            Ok(f) => f,
            Err(_) => continue,
        };
        let mut matched = false;
        for fd in fds.flatten() {
            if let Ok(link) = fs::read_link(fd.path()) {
                if link.to_string_lossy() == target_dev {
                    matched = true;
                    break;
                }
            }
        }
        if matched {
            let proc_name = read_proc_cmdline_or_comm(pid);
            holders.push(GpuTenant {
                bdf: bdf.to_string(),
                pid,
                process_name: proc_name,
                used_memory_mib: None,
                source: format!("procfs:{target_dev}"),
            });
        }
    }
    holders
}

fn read_proc_cmdline_or_comm(pid: u32) -> String {
    let cmd_path = Path::new("/proc").join(pid.to_string()).join("cmdline");
    if let Ok(bytes) = fs::read(cmd_path) {
        if !bytes.is_empty() {
            let parts: Vec<String> = bytes
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).to_string())
                .collect();
            if !parts.is_empty() {
                return parts[0].clone();
            }
        }
    }
    let comm_path = Path::new("/proc").join(pid.to_string()).join("comm");
    fs::read_to_string(comm_path)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| format!("pid:{pid}"))
}

/// Merge `nvidia-smi` compute tenants and `/dev/nvidia<minor>` FD holders per PID,
/// preserving VRAM readings from `nvidia-smi` and avoiding duplicate rows for the same PID.
pub fn merge_tenants(compute: Vec<GpuTenant>, fd_holders: Vec<GpuTenant>) -> Vec<GpuTenant> {
    let mut by_pid: BTreeMap<u32, GpuTenant> = BTreeMap::new();
    for t in compute {
        by_pid.insert(t.pid, t);
    }
    for h in fd_holders {
        by_pid
            .entry(h.pid)
            .and_modify(|existing| {
                if !existing.source.contains(&h.source) {
                    existing.source = format!("{}+{}", existing.source, h.source);
                }
            })
            .or_insert(h);
    }
    by_pid.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_gpu_csv_rows() {
        let sample = "\
0, 00000000:01:00.0, NVIDIA GeForce RTX 5090, 595.99.02, 575.00, 600.00, 575.00, 19832, 32607, Disabled
1, 00000000:19:00.0, NVIDIA GeForce RTX 5090, 595.99.02, 575.00, 575.00, 575.00, 26309, 32607, Enabled
2, 00000000:49:00.0, NVIDIA GeForce RTX 5090, 595.99.02, 575.00, 575.00, 575.00, 30413, 32607, Disabled
";
        let gpus = parse_nvidia_gpu_csv(sample).unwrap();
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[0].bdf, "0000:01:00.0");
        assert!(!gpus[0].display_active);
        assert!(gpus[1].display_active);
        assert_eq!(gpus[2].bdf, "0000:49:00.0");
        assert_eq!(gpus[2].power_limit_w, 575.0);
        assert_eq!(gpus[2].memory_used_mib, 30413);
    }

    #[test]
    fn parses_compute_apps_and_merges_fd_holders() {
        let sample = "\
00000000:49:00.0, 3945178, /home/ian/Code/radio-translator/.venv/bin/python, 4270
00000000:49:00.0, 1817107, /home/ian/Code/fieldsmith/target/release/fieldsmith-mcp, 500
00000000:49:00.0, 1221079, /home/ian/models/llama.cpp/build-cuda-master/bin/llama-server, 25598
";
        let apps = parse_compute_apps_csv(sample).unwrap();
        assert_eq!(apps.len(), 3);
        let fd_holders = vec![
            GpuTenant {
                bdf: "0000:49:00.0".into(),
                pid: 1221079,
                process_name: "llama-server".into(),
                used_memory_mib: None,
                source: "procfs:/dev/nvidia2".into(),
            },
            GpuTenant {
                bdf: "0000:49:00.0".into(),
                pid: 999999,
                process_name: "stray-vulkan".into(),
                used_memory_mib: None,
                source: "procfs:/dev/nvidia2".into(),
            },
        ];
        let merged = merge_tenants(apps, fd_holders);
        assert_eq!(merged.len(), 4);
        let llama = merged.iter().find(|t| t.pid == 1221079).unwrap();
        assert_eq!(llama.used_memory_mib, Some(25598));
        assert!(llama.source.contains("procfs:/dev/nvidia2"));
        assert!(merged.iter().any(|t| t.pid == 999999));
    }
}
