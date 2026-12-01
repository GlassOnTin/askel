use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::json::JsonValue;

pub const SYS_PCI_DEVICES: &str = "/sys/bus/pci/devices";
pub const SYS_IOMMU_GROUPS: &str = "/sys/kernel/iommu_groups";
pub const SYS_DRM: &str = "/sys/class/drm";

// PCI resource flags from Linux <linux/ioport.h>
pub const IORESOURCE_MEM: u64 = 0x0000_0200;
pub const IORESOURCE_PREFETCH: u64 = 0x0000_2000;
pub const IORESOURCE_MEM_64: u64 = 0x0010_0000;

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PciResource {
    pub index: usize,
    pub start: u64,
    pub end: u64,
    pub flags: u64,
}

impl PciResource {
    pub fn size(&self) -> u64 {
        if self.end >= self.start && (self.start != 0 || self.end != 0) {
            self.end - self.start + 1
        } else {
            0
        }
    }

    pub fn is_valid(&self) -> bool {
        self.size() > 0 && self.flags != 0
    }

    pub fn is_mem(&self) -> bool {
        (self.flags & IORESOURCE_MEM) != 0
    }

    pub fn is_prefetchable(&self) -> bool {
        (self.flags & IORESOURCE_PREFETCH) != 0
    }

    pub fn is_mem64(&self) -> bool {
        (self.flags & IORESOURCE_MEM_64) != 0
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("index", self.index.into()),
            ("start_hex", format!("0x{:016x}", self.start).into()),
            ("end_hex", format!("0x{:016x}", self.end).into()),
            ("size_bytes", self.size().into()),
            ("size_human", format_bytes(self.size()).into()),
            ("flags_hex", format!("0x{:016x}", self.flags).into()),
            ("prefetchable", self.is_prefetchable().into()),
            ("mem64", self.is_mem64().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct PciBridgeInfo {
    pub bdf: String,
    pub vendor: String,
    pub device: String,
    pub driver: Option<String>,
    pub current_link_speed: Option<String>,
    pub current_link_width: Option<u32>,
    pub mem32_window: Option<PciResource>,
    pub pref64_window: Option<PciResource>,
}

impl PciBridgeInfo {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("bdf", self.bdf.clone().into()),
            ("vendor", self.vendor.clone().into()),
            ("device", self.device.clone().into()),
            ("driver", self.driver.clone().into()),
            ("current_link_speed", self.current_link_speed.clone().into()),
            ("current_link_width", self.current_link_width.into()),
            (
                "mem32_window",
                self.mem32_window
                    .as_ref()
                    .map(PciResource::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "pref64_window",
                self.pref64_window
                    .as_ref()
                    .map(PciResource::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct IommuMember {
    pub bdf: String,
    pub class: String,
    pub driver: Option<String>,
    pub is_bridge: bool,
}

impl IommuMember {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("bdf", self.bdf.clone().into()),
            ("class", self.class.clone().into()),
            ("driver", self.driver.clone().into()),
            ("is_bridge", self.is_bridge.into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct DrmConnector {
    pub card: String,
    pub name: String,
    pub status: String,
}

impl DrmConnector {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("card", self.card.clone().into()),
            ("name", self.name.clone().into()),
            ("status", self.status.clone().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct PciDeviceInfo {
    pub bdf: String,
    pub vendor: String,
    pub device: String,
    pub class: String,
    pub driver: Option<String>,
    pub iommu_group: Option<u32>,
    pub iommu_members: Vec<IommuMember>,
    pub current_link_speed: Option<String>,
    pub current_link_width: Option<u32>,
    pub max_link_speed: Option<String>,
    pub max_link_width: Option<u32>,
    pub reset_methods: Vec<String>,
    pub bar0: Option<PciResource>,
    pub bar1: Option<PciResource>,
    pub bar3: Option<PciResource>,
    pub resource1_resize_mask: Option<u64>,
    pub upstream_bridges: Vec<PciBridgeInfo>,
    pub companion_functions: Vec<String>,
    pub drm_connectors: Vec<DrmConnector>,
}

impl PciDeviceInfo {
    pub fn supported_rebar_sizes_bytes(&self) -> Vec<u64> {
        self.resource1_resize_mask
            .map(rebar_mask_to_sizes)
            .unwrap_or_default()
    }

    pub fn connected_displays(&self) -> Vec<&DrmConnector> {
        self.drm_connectors
            .iter()
            .filter(|c| c.status == "connected")
            .collect()
    }

    pub fn to_json(&self) -> JsonValue {
        let rebar_sizes: Vec<JsonValue> = self
            .supported_rebar_sizes_bytes()
            .into_iter()
            .map(|b| format_bytes(b).into())
            .collect();
        JsonValue::obj(vec![
            ("bdf", self.bdf.clone().into()),
            ("vendor", self.vendor.clone().into()),
            ("device", self.device.clone().into()),
            ("class", self.class.clone().into()),
            ("driver", self.driver.clone().into()),
            ("iommu_group", self.iommu_group.into()),
            (
                "iommu_members",
                JsonValue::Array(self.iommu_members.iter().map(IommuMember::to_json).collect()),
            ),
            ("current_link_speed", self.current_link_speed.clone().into()),
            ("current_link_width", self.current_link_width.into()),
            ("max_link_speed", self.max_link_speed.clone().into()),
            ("max_link_width", self.max_link_width.into()),
            ("reset_methods", self.reset_methods.clone().into()),
            (
                "bar0",
                self.bar0
                    .as_ref()
                    .map(PciResource::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "bar1",
                self.bar1
                    .as_ref()
                    .map(PciResource::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "bar3",
                self.bar3
                    .as_ref()
                    .map(PciResource::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "resource1_resize_mask_hex",
                self.resource1_resize_mask
                    .map(|m| format!("0x{m:016x}"))
                    .into(),
            ),
            ("resource1_resize_sizes", JsonValue::Array(rebar_sizes)),
            (
                "upstream_bridges",
                JsonValue::Array(
                    self.upstream_bridges
                        .iter()
                        .map(PciBridgeInfo::to_json)
                        .collect(),
                ),
            ),
            (
                "companion_functions",
                self.companion_functions.clone().into(),
            ),
            (
                "drm_connectors",
                JsonValue::Array(
                    self.drm_connectors
                        .iter()
                        .map(DrmConnector::to_json)
                        .collect(),
                ),
            ),
            (
                "headless",
                self.connected_displays().is_empty().into(),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct HostKernelStatus {
    pub uname_release: String,
    pub cmdline: String,
    pub iommu_pt: bool,
    pub preempt_full: bool,
    pub rcu_nocbs_all: bool,
    pub vfio_pci_loaded: bool,
    pub vfio_pci_available: bool,
}

impl HostKernelStatus {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("uname_release", self.uname_release.clone().into()),
            ("cmdline", self.cmdline.clone().into()),
            ("iommu_pt", self.iommu_pt.into()),
            ("preempt_full", self.preempt_full.into()),
            ("rcu_nocbs_all", self.rcu_nocbs_all.into()),
            ("vfio_pci_loaded", self.vfio_pci_loaded.into()),
            ("vfio_pci_available", self.vfio_pci_available.into()),
        ])
    }
}

/// Normalize BDF forms such as `49:00.0`, `0000:49:00.0`, or `00000000:49:00.0`
/// into canonical lowercase 4-hex-digit domain form `0000:49:00.0`.
pub fn normalize_bdf(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let parts: Vec<&str> = trimmed.split(':').collect();
    let (domain, bus, devfn) = match parts.len() {
        2 => ("0000", parts[0], parts[1]),
        3 => (parts[0], parts[1], parts[2]),
        _ => return Err(format!("invalid PCI BDF '{raw}'")),
    };
    let domain_val =
        u32::from_str_radix(domain, 16).map_err(|_| format!("invalid PCI domain in '{raw}'"))?;
    let bus_val =
        u8::from_str_radix(bus, 16).map_err(|_| format!("invalid PCI bus in '{raw}'"))?;
    let df_parts: Vec<&str> = devfn.split('.').collect();
    if df_parts.len() != 2 {
        return Err(format!("invalid PCI dev.fn in '{raw}'"));
    }
    let dev_val = u8::from_str_radix(df_parts[0], 16)
        .map_err(|_| format!("invalid PCI device in '{raw}'"))?;
    let fn_val = u8::from_str_radix(df_parts[1], 16)
        .map_err(|_| format!("invalid PCI function in '{raw}'"))?;
    if dev_val >= 32 || fn_val >= 8 {
        return Err(format!("out-of-range PCI dev.fn in '{raw}'"));
    }
    Ok(format!(
        "{:04x}:{:02x}:{:02x}.{:x}",
        domain_val & 0xffff,
        bus_val,
        dev_val,
        fn_val
    ))
}

pub fn parse_resource_file(contents: &str) -> Vec<PciResource> {
    contents
        .lines()
        .enumerate()
        .filter_map(|(idx, line)| {
            let mut cols = line.split_whitespace();
            let start = parse_hex_u64(cols.next()?)?;
            let end = parse_hex_u64(cols.next()?)?;
            let flags = parse_hex_u64(cols.next()?)?;
            Some(PciResource {
                index: idx,
                start,
                end,
                flags,
            })
        })
        .collect()
}

pub fn parse_hex_u64(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u64::from_str_radix(hex, 16).ok()
}

/// Linux `resourceN_resize` exposes a bitmask where bit `k` means `1 MiB << k`.
pub fn rebar_mask_to_sizes(mask: u64) -> Vec<u64> {
    let mut out = Vec::new();
    for bit in 0..44u32 {
        if (mask & (1u64 << bit)) != 0 {
            out.push(MIB << bit);
        }
    }
    out
}

pub fn rebar_gib_to_shift(gib: u64) -> Result<u32, String> {
    if gib == 0 || !gib.is_power_of_two() {
        return Err(format!(
            "target ReBAR size {gib} GiB must be a power of two"
        ));
    }
    let bytes = gib
        .checked_mul(GIB)
        .ok_or_else(|| format!("target ReBAR size {gib} GiB overflows u64"))?;
    let mib_count = bytes / MIB;
    Ok(mib_count.trailing_zeros())
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "0 B".to_string();
    }
    if bytes >= GIB && bytes % GIB == 0 {
        format!("{} GiB", bytes / GIB)
    } else if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB && bytes % MIB == 0 {
        format!("{} MiB", bytes / MIB)
    } else if bytes >= 1024 && bytes % 1024 == 0 {
        format!("{} KiB", bytes / 1024)
    } else {
        format!("{bytes} B")
    }
}

pub fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

pub fn read_driver_name(dev_dir: &Path) -> Option<String> {
    fs::read_link(dev_dir.join("driver"))
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
}

pub fn read_iommu_group(dev_dir: &Path) -> Option<u32> {
    fs::read_link(dev_dir.join("iommu_group"))
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
        .and_then(|s| s.parse::<u32>().ok())
}

pub fn read_iommu_members(group: u32) -> Vec<IommuMember> {
    let dir = Path::new(SYS_IOMMU_GROUPS).join(group.to_string()).join("devices");
    let mut bdfs: Vec<String> = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    bdfs.sort();
    bdfs.into_iter()
        .map(|bdf| {
            let p = Path::new(SYS_PCI_DEVICES).join(&bdf);
            let class = read_trimmed(&p.join("class")).unwrap_or_default();
            let is_bridge = class.starts_with("0x0604");
            let driver = read_driver_name(&p);
            IommuMember {
                bdf,
                class,
                driver,
                is_bridge,
            }
        })
        .collect()
}

pub fn read_drm_connectors_by_bdf() -> BTreeMap<String, Vec<DrmConnector>> {
    let mut map: BTreeMap<String, Vec<DrmConnector>> = BTreeMap::new();
    let entries = match fs::read_dir(SYS_DRM) {
        Ok(e) => e,
        Err(_) => return map,
    };
    let mut card_to_bdf: BTreeMap<String, String> = BTreeMap::new();
    let mut connector_entries: Vec<(String, String, PathBuf)> = Vec::new();

    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let path = entry.path();
        if let Some(rest) = name.strip_prefix("card") {
            if rest.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(target) = fs::canonicalize(path.join("device")) {
                    if let Some(bdf) = target.file_name().map(|n| n.to_string_lossy().to_string()) {
                        if let Ok(norm) = normalize_bdf(&bdf) {
                            card_to_bdf.insert(name, norm);
                        }
                    }
                }
            } else if let Some((card_part, _conn)) = name.split_once('-') {
                connector_entries.push((card_part.to_string(), name, path));
            }
        }
    }

    connector_entries.sort_by(|a, b| a.1.cmp(&b.1));
    for (card, name, path) in connector_entries {
        if let Some(bdf) = card_to_bdf.get(&card) {
            if let Some(status) = read_trimmed(&path.join("status")) {
                map.entry(bdf.clone()).or_default().push(DrmConnector {
                    card,
                    name,
                    status,
                });
            }
        }
    }
    map
}

pub fn read_bridge_info(bdf: &str) -> Result<PciBridgeInfo, String> {
    let norm = normalize_bdf(bdf)?;
    let dev_dir = Path::new(SYS_PCI_DEVICES).join(&norm);
    if !dev_dir.exists() {
        return Err(format!("PCI bridge {norm} not found in sysfs"));
    }
    let resources = fs::read_to_string(dev_dir.join("resource"))
        .map(|s| parse_resource_file(&s))
        .unwrap_or_default();

    // Standard Type-1 bridge windows in Linux sysfs:
    // index 13 = IO, index 14 = non-prefetchable MEM32, index 15 = prefetchable MEM (64-bit)
    let mem32_window = resources
        .get(14)
        .filter(|r| r.is_valid() && r.is_mem() && !r.is_prefetchable())
        .cloned();
    let pref64_window = resources
        .get(15)
        .filter(|r| r.is_valid() && r.is_mem() && r.is_prefetchable())
        .cloned();

    Ok(PciBridgeInfo {
        bdf: norm,
        vendor: read_trimmed(&dev_dir.join("vendor")).unwrap_or_default(),
        device: read_trimmed(&dev_dir.join("device")).unwrap_or_default(),
        driver: read_driver_name(&dev_dir),
        current_link_speed: read_trimmed(&dev_dir.join("current_link_speed")),
        current_link_width: read_trimmed(&dev_dir.join("current_link_width"))
            .and_then(|s| s.parse().ok()),
        mem32_window,
        pref64_window,
    })
}

/// Returns the ordered list of upstream PCI bridges from immediate parent up to root port.
pub fn read_upstream_bridges(bdf: &str) -> Result<Vec<PciBridgeInfo>, String> {
    let norm = normalize_bdf(bdf)?;
    let dev_dir = Path::new(SYS_PCI_DEVICES).join(&norm);
    let canon = fs::canonicalize(&dev_dir)
        .map_err(|e| format!("failed to resolve sysfs path for {norm}: {e}"))?;

    let mut bridges = Vec::new();
    let mut cur = canon.parent();
    while let Some(dir) = cur {
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if let Ok(br_bdf) = normalize_bdf(&name) {
            if let Ok(info) = read_bridge_info(&br_bdf) {
                bridges.push(info);
            }
        } else if name.starts_with("pci") {
            break;
        }
        cur = dir.parent();
    }
    Ok(bridges)
}

/// Returns true if `bdf` exists in sysfs, is a PCI-to-PCI bridge (`0x0604xx`),
/// and has zero child PCI devices beneath it.
pub fn is_empty_pci_bridge(bdf: &str) -> bool {
    let norm = match normalize_bdf(bdf) {
        Ok(b) => b,
        Err(_) => return false,
    };
    let dev_dir = Path::new(SYS_PCI_DEVICES).join(&norm);
    let class = read_trimmed(&dev_dir.join("class")).unwrap_or_default();
    if !class.starts_with("0x0604") {
        return false;
    }
    let canon = match fs::canonicalize(&dev_dir) {
        Ok(p) => p,
        Err(_) => return false,
    };
    let entries = match fs::read_dir(&canon) {
        Ok(e) => e,
        Err(_) => return false,
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if normalize_bdf(&name).is_ok() {
            return false;
        }
    }
    true
}

/// Returns direct child PCI bridge BDFs under a parent bridge BDF (excluding `exclude_bdf`).
pub fn read_sibling_bridges(
    parent_bridge_bdf: &str,
    exclude_bdf: &str,
) -> Result<Vec<PciBridgeInfo>, String> {
    let parent_norm = normalize_bdf(parent_bridge_bdf)?;
    let excl_norm = normalize_bdf(exclude_bdf)?;
    let parent_canon = fs::canonicalize(Path::new(SYS_PCI_DEVICES).join(&parent_norm))
        .map_err(|e| format!("failed to resolve parent bridge {parent_norm}: {e}"))?;

    let mut siblings = Vec::new();
    let entries = fs::read_dir(&parent_canon)
        .map_err(|e| format!("failed to read {}: {e}", parent_canon.display()))?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if let Ok(child_bdf) = normalize_bdf(&name) {
            if child_bdf == excl_norm {
                continue;
            }
            let cls = read_trimmed(&entry.path().join("class")).unwrap_or_default();
            if cls.starts_with("0x0604") {
                if let Ok(info) = read_bridge_info(&child_bdf) {
                    siblings.push(info);
                }
            }
        }
    }
    siblings.sort_by(|a, b| a.bdf.cmp(&b.bdf));
    Ok(siblings)
}

pub fn read_device_info(
    bdf: &str,
    drm_map: &BTreeMap<String, Vec<DrmConnector>>,
) -> Result<PciDeviceInfo, String> {
    let norm = normalize_bdf(bdf)?;
    let dev_dir = Path::new(SYS_PCI_DEVICES).join(&norm);
    if !dev_dir.exists() {
        return Err(format!("PCI device {norm} not found in sysfs"));
    }

    let resources = fs::read_to_string(dev_dir.join("resource"))
        .map(|s| parse_resource_file(&s))
        .unwrap_or_default();

    let bar0 = resources.first().filter(|r| r.is_valid()).cloned();
    let bar1 = resources.get(1).filter(|r| r.is_valid()).cloned();
    let bar3 = resources.get(3).filter(|r| r.is_valid()).cloned();

    let resource1_resize_mask =
        read_trimmed(&dev_dir.join("resource1_resize")).and_then(|s| parse_hex_u64(&s));

    let reset_methods = read_trimmed(&dev_dir.join("reset_method"))
        .map(|s| s.split_whitespace().map(ToString::to_string).collect())
        .unwrap_or_default();

    let iommu_group = read_iommu_group(&dev_dir);
    let iommu_members = iommu_group.map(read_iommu_members).unwrap_or_default();
    let upstream_bridges = read_upstream_bridges(&norm)?;

    // Companion multifunction siblings on same domain:bus:dev (e.g. 49:00.1 audio for 49:00.0)
    let prefix = norm
        .rsplit_once('.')
        .map(|(p, _)| format!("{p}."))
        .unwrap_or_default();
    let mut companion_functions = Vec::new();
    for m in &iommu_members {
        if m.bdf != norm && m.bdf.starts_with(&prefix) {
            companion_functions.push(m.bdf.clone());
        }
    }

    Ok(PciDeviceInfo {
        bdf: norm.clone(),
        vendor: read_trimmed(&dev_dir.join("vendor")).unwrap_or_default(),
        device: read_trimmed(&dev_dir.join("device")).unwrap_or_default(),
        class: read_trimmed(&dev_dir.join("class")).unwrap_or_default(),
        driver: read_driver_name(&dev_dir),
        iommu_group,
        iommu_members,
        current_link_speed: read_trimmed(&dev_dir.join("current_link_speed")),
        current_link_width: read_trimmed(&dev_dir.join("current_link_width"))
            .and_then(|s| s.parse().ok()),
        max_link_speed: read_trimmed(&dev_dir.join("max_link_speed")),
        max_link_width: read_trimmed(&dev_dir.join("max_link_width")).and_then(|s| s.parse().ok()),
        reset_methods,
        bar0,
        bar1,
        bar3,
        resource1_resize_mask,
        upstream_bridges,
        companion_functions,
        drm_connectors: drm_map.get(&norm).cloned().unwrap_or_default(),
    })
}

pub fn discover_gpu_bdfs() -> Vec<String> {
    let mut out = Vec::new();
    let entries = match fs::read_dir(SYS_PCI_DEVICES) {
        Ok(e) => e,
        Err(_) => return out,
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let class = read_trimmed(&entry.path().join("class")).unwrap_or_default();
        // VGA (0x0300xx) or 3D controller (0x0302xx)
        if class.starts_with("0x0300") || class.starts_with("0x0302") {
            if let Ok(norm) = normalize_bdf(&name) {
                out.push(norm);
            }
        }
    }
    out.sort();
    out
}

pub fn read_host_kernel_status() -> HostKernelStatus {
    let uname_release = read_trimmed(Path::new("/proc/sys/kernel/osrelease"))
        .unwrap_or_else(|| "unknown".to_string());
    let cmdline = read_trimmed(Path::new("/proc/cmdline")).unwrap_or_default();
    let tokens: Vec<&str> = cmdline.split_whitespace().collect();
    let iommu_pt = tokens.contains(&"iommu=pt");
    let preempt_full = tokens.contains(&"preempt=full");
    let rcu_nocbs_all = tokens.contains(&"rcu_nocbs=all");
    let vfio_pci_loaded = Path::new("/sys/bus/pci/drivers/vfio-pci").exists();
    let vfio_pci_available = vfio_pci_loaded
        || Command::new("modinfo")
            .arg("vfio-pci")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);

    HostKernelStatus {
        uname_release,
        cmdline,
        iommu_pt,
        preempt_full,
        rcu_nocbs_all,
        vfio_pci_loaded,
        vfio_pci_available,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_all_bdf_forms() {
        assert_eq!(normalize_bdf("49:00.0").unwrap(), "0000:49:00.0");
        assert_eq!(normalize_bdf("0000:19:00.0").unwrap(), "0000:19:00.0");
        assert_eq!(normalize_bdf("00000000:01:00.0").unwrap(), "0000:01:00.0");
        assert_eq!(normalize_bdf("0000:49:00.1").unwrap(), "0000:49:00.1");
        assert!(normalize_bdf("not-a-bdf").is_err());
        assert!(normalize_bdf("0000:49:20.0").is_err());
        assert!(normalize_bdf("0000:49:00.8").is_err());
    }

    #[test]
    fn parses_sysfs_resource_table() {
        let sample = "\
0x00000000bc000000 0x00000000bfffffff 0x0000000000040200
0x000000d000000000 0x000000d00fffffff 0x000000000014220c
0x0000000000000000 0x0000000000000000 0x0000000000000000
0x000000d020000000 0x000000d021ffffff 0x000000000014220c
";
        let res = parse_resource_file(sample);
        assert_eq!(res.len(), 4);
        assert_eq!(res[0].size(), 64 * MIB);
        assert_eq!(res[1].size(), 256 * MIB);
        assert!(res[1].is_prefetchable());
        assert!(res[1].is_mem64());
        assert!(!res[2].is_valid());
        assert_eq!(res[3].size(), 32 * MIB);
    }

    #[test]
    fn decodes_rebar_bitmask_0xffc0() {
        let sizes = rebar_mask_to_sizes(0xffc0);
        assert_eq!(sizes.first(), Some(&(64 * MIB)));
        assert_eq!(sizes.last(), Some(&(32 * GIB)));
        assert_eq!(sizes.len(), 10);
        assert_eq!(rebar_gib_to_shift(32).unwrap(), 15);
        assert_eq!(rebar_gib_to_shift(1).unwrap(), 10);
        assert!(rebar_gib_to_shift(24).is_err());
    }
}
