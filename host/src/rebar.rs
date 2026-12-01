use std::collections::BTreeMap;

use crate::json::JsonValue;
use crate::sysfs::{
    format_bytes, normalize_bdf, read_device_info, read_sibling_bridges, rebar_gib_to_shift, GIB,
    MIB,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowSpec {
    pub label: String,
    pub start: u64,
    pub end: u64,
}

impl WindowSpec {
    pub fn size(&self) -> u64 {
        if self.end >= self.start {
            self.end - self.start + 1
        } else {
            0
        }
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("label", self.label.clone().into()),
            ("start_hex", format!("0x{:016x}", self.start).into()),
            ("end_hex", format!("0x{:016x}", self.end).into()),
            ("size_bytes", self.size().into()),
            ("size_human", format_bytes(self.size()).into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct RebarPlanInput {
    pub gpu_bdf: String,
    pub current_bar1_size: u64,
    pub bar3_size: u64,
    pub rebar_mask: u64,
    pub target_gib: u64,
    pub downstream_bridge_bdf: String,
    pub downstream_current_pref64: Option<(u64, u64)>,
    pub upstream_switch_bdf: Option<String>,
    pub upstream_switch_current_pref64: Option<(u64, u64)>,
    pub host_aperture_bdf: String,
    pub host_aperture_start: u64,
    pub host_aperture_end: u64,
    pub sibling_hotplug_ports: Vec<(String, u64)>,
}

#[derive(Debug, Clone)]
pub struct RebarPlan {
    pub gpu_bdf: String,
    pub target_gib: u64,
    pub target_bar1_bytes: u64,
    pub target_resize_shift: u32,
    pub current_bar1_bytes: u64,
    pub already_at_target: bool,
    pub rebar_bit_supported: bool,
    pub host_aperture: WindowSpec,
    pub current_downstream_bridge: Option<WindowSpec>,
    pub current_upstream_switch: Option<WindowSpec>,
    pub planned_bar1: WindowSpec,
    pub planned_bar3: WindowSpec,
    pub planned_downstream_bridge: WindowSpec,
    pub planned_sibling_ports: Vec<WindowSpec>,
    pub planned_upstream_switch: Option<WindowSpec>,
    pub bar1_naturally_aligned: bool,
    pub bar3_naturally_aligned: bool,
    pub non_overlapping: bool,
    pub fits_host_aperture: bool,
    pub required_total_bytes: u64,
    pub headroom_bytes: u64,
    pub utilization_pct: f64,
    pub feasible: bool,
    pub reasons: Vec<String>,
    pub sysfs_steps: Vec<String>,
}

impl RebarPlan {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("gpu_bdf", self.gpu_bdf.clone().into()),
            ("target_gib", self.target_gib.into()),
            ("target_bar1_bytes", self.target_bar1_bytes.into()),
            ("target_resize_shift", self.target_resize_shift.into()),
            ("current_bar1_bytes", self.current_bar1_bytes.into()),
            ("already_at_target", self.already_at_target.into()),
            ("rebar_bit_supported", self.rebar_bit_supported.into()),
            ("host_aperture", self.host_aperture.to_json()),
            (
                "current_downstream_bridge",
                self.current_downstream_bridge
                    .as_ref()
                    .map(WindowSpec::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "current_upstream_switch",
                self.current_upstream_switch
                    .as_ref()
                    .map(WindowSpec::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            ("planned_bar1", self.planned_bar1.to_json()),
            ("planned_bar3", self.planned_bar3.to_json()),
            (
                "planned_downstream_bridge",
                self.planned_downstream_bridge.to_json(),
            ),
            (
                "planned_sibling_ports",
                JsonValue::Array(
                    self.planned_sibling_ports
                        .iter()
                        .map(WindowSpec::to_json)
                        .collect(),
                ),
            ),
            (
                "planned_upstream_switch",
                self.planned_upstream_switch
                    .as_ref()
                    .map(WindowSpec::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            ("bar1_naturally_aligned", self.bar1_naturally_aligned.into()),
            ("bar3_naturally_aligned", self.bar3_naturally_aligned.into()),
            ("non_overlapping", self.non_overlapping.into()),
            ("fits_host_aperture", self.fits_host_aperture.into()),
            ("required_total_bytes", self.required_total_bytes.into()),
            ("required_total_human", format_bytes(self.required_total_bytes).into()),
            ("headroom_bytes", self.headroom_bytes.into()),
            ("headroom_human", format_bytes(self.headroom_bytes).into()),
            ("utilization_pct", self.utilization_pct.into()),
            ("feasible", self.feasible.into()),
            ("reasons", self.reasons.clone().into()),
            ("sysfs_steps", self.sysfs_steps.clone().into()),
        ])
    }
}

fn align_up(val: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return Some(val);
    }
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

pub fn compute_rebar_plan(input: &RebarPlanInput) -> Result<RebarPlan, String> {
    let shift = rebar_gib_to_shift(input.target_gib)?;
    let target_bar1_bytes = input.target_gib * GIB;
    let rebar_bit_supported = (input.rebar_mask & (1u64 << shift)) != 0;
    let already_at_target = input.current_bar1_size == target_bar1_bytes;

    let host_aperture = WindowSpec {
        label: input.host_aperture_bdf.clone(),
        start: input.host_aperture_start,
        end: input.host_aperture_end,
    };

    // Place BAR1 naturally aligned to target_bar1_bytes inside host_aperture.
    let bar1_start = align_up(host_aperture.start, target_bar1_bytes)
        .ok_or_else(|| "BAR1 alignment overflow".to_string())?;
    let bar1_end = bar1_start
        .checked_add(target_bar1_bytes - 1)
        .ok_or_else(|| "BAR1 end overflow".to_string())?;
    let planned_bar1 = WindowSpec {
        label: format!("{}:BAR1", input.gpu_bdf),
        start: bar1_start,
        end: bar1_end,
    };

    // Place BAR3 (typically 32 MiB) naturally aligned immediately after BAR1.
    let bar3_align = input.bar3_size.max(MIB);
    let bar3_start = align_up(bar1_end + 1, bar3_align)
        .ok_or_else(|| "BAR3 alignment overflow".to_string())?;
    let bar3_end = if input.bar3_size > 0 {
        bar3_start
            .checked_add(input.bar3_size - 1)
            .ok_or_else(|| "BAR3 end overflow".to_string())?
    } else {
        bar1_end
    };
    let planned_bar3 = WindowSpec {
        label: format!("{}:BAR3", input.gpu_bdf),
        start: bar3_start,
        end: bar3_end,
    };

    // Downstream bridge (e.g. 48:00.0 or 18:00.0) window granularity is 1 MiB.
    let ds_end_exclusive = align_up(bar3_end + 1, MIB)
        .ok_or_else(|| "downstream bridge alignment overflow".to_string())?;
    let planned_downstream_bridge = WindowSpec {
        label: input.downstream_bridge_bdf.clone(),
        start: bar1_start,
        end: ds_end_exclusive - 1,
    };

    // Relocate sibling empty hotplug ports (e.g. 48:01.0..48:03.0, 2 MiB each) after downstream bridge.
    let mut cursor = ds_end_exclusive;
    let mut planned_sibling_ports = Vec::new();
    for (sib_bdf, sib_size) in &input.sibling_hotplug_ports {
        let size = (*sib_size).max(MIB);
        let s_start = align_up(cursor, MIB).ok_or_else(|| "sibling alignment overflow".to_string())?;
        let s_end = s_start
            .checked_add(size - 1)
            .ok_or_else(|| "sibling end overflow".to_string())?;
        planned_sibling_ports.push(WindowSpec {
            label: sib_bdf.clone(),
            start: s_start,
            end: s_end,
        });
        cursor = s_end + 1;
    }

    let planned_upstream_switch = input.upstream_switch_bdf.as_ref().map(|bdf| {
        let end = cursor.saturating_sub(1).max(planned_downstream_bridge.end);
        WindowSpec {
            label: bdf.clone(),
            start: bar1_start,
            end,
        }
    });

    let top_end = planned_upstream_switch
        .as_ref()
        .map(|w| w.end)
        .unwrap_or(planned_downstream_bridge.end);

    let bar1_naturally_aligned = bar1_start % target_bar1_bytes == 0;
    let bar3_naturally_aligned = input.bar3_size == 0 || (bar3_start % input.bar3_size == 0);

    // Check strict non-overlap across BAR1, BAR3, and sibling hotplug port windows.
    let mut non_overlapping = planned_bar1.end < planned_bar3.start || input.bar3_size == 0;
    let mut prev_end = planned_downstream_bridge.end;
    for sib in &planned_sibling_ports {
        if sib.start <= prev_end {
            non_overlapping = false;
        }
        prev_end = sib.end;
    }

    let fits_host_aperture =
        bar1_start >= host_aperture.start && top_end <= host_aperture.end;
    let required_total_bytes = top_end.saturating_sub(bar1_start) + 1;
    let host_size = host_aperture.size();
    let headroom_bytes = if fits_host_aperture {
        host_size.saturating_sub(required_total_bytes)
    } else {
        0
    };
    let utilization_pct = if host_size > 0 {
        (required_total_bytes as f64 / host_size as f64) * 100.0
    } else {
        100.0
    };

    let mut reasons = Vec::new();
    if !rebar_bit_supported {
        reasons.push(format!(
            "resource1_resize bitmask 0x{:x} does not support shift {shift} ({} GiB)",
            input.rebar_mask, input.target_gib
        ));
    }
    if !bar1_naturally_aligned {
        reasons.push(format!(
            "BAR1 start 0x{:x} is not naturally aligned to {} GiB",
            bar1_start, input.target_gib
        ));
    }
    if !bar3_naturally_aligned {
        reasons.push(format!(
            "BAR3 start 0x{:x} is not naturally aligned to {}",
            bar3_start,
            format_bytes(input.bar3_size)
        ));
    }
    if !non_overlapping {
        reasons.push("planned BAR/bridge intervals overlap".to_string());
    }
    if !fits_host_aperture {
        reasons.push(format!(
            "required span 0x{:x}..0x{:x} ({}) exceeds host aperture {} (0x{:x}..0x{:x}, {})",
            bar1_start,
            top_end,
            format_bytes(required_total_bytes),
            host_aperture.label,
            host_aperture.start,
            host_aperture.end,
            format_bytes(host_size)
        ));
    }

    let feasible = reasons.is_empty();

    let mut sysfs_steps = Vec::new();
    if already_at_target {
        sysfs_steps.push(format!(
            "{} BAR1 is already {} — no resize required",
            input.gpu_bdf,
            format_bytes(target_bar1_bytes)
        ));
    } else {
        sysfs_steps.push(format!(
            "1. Pre-flight: confirm 0 compute apps and 0 /dev/nvidia* holders on {}",
            input.gpu_bdf
        ));
        sysfs_steps.push(format!(
            "2. Unbind {} (and companion audio function) from any bound driver (including vfio-pci) so NO driver is bound",
            input.gpu_bdf
        ));
        if let Some(ref sw) = planned_upstream_switch {
            sysfs_steps.push(format!(
                "3. Verify upstream aperture {} (0x{:x}-0x{:x}, {}) covers {} -> {} ({})",
                host_aperture.label,
                host_aperture.start,
                host_aperture.end,
                format_bytes(host_size),
                sw.label,
                planned_downstream_bridge.label,
                format_bytes(required_total_bytes),
            ));
        }
        sysfs_steps.push(format!(
            "4. While unbound, write '{shift}' to /sys/bus/pci/devices/{}/resource1_resize (Linux 7.0 pci_resize_resource attempts to expand {} & {} windows inside {})",
            input.gpu_bdf,
            planned_downstream_bridge.label,
            input
                .upstream_switch_bdf
                .as_deref()
                .unwrap_or(&host_aperture.label),
            host_aperture.label,
        ));
        sysfs_steps.push(format!(
            "5. Verify /sys/bus/pci/devices/{}/resource line 1 reports size {} (0x{:x}) aligned to 0x{:x} (or inspect nested bridge ENOSPC diagnostic), then bind {} and companion function to vfio-pci",
            input.gpu_bdf,
            format_bytes(target_bar1_bytes),
            target_bar1_bytes,
            target_bar1_bytes,
            input.gpu_bdf
        ));
    }

    let current_downstream_bridge = input.downstream_current_pref64.map(|(s, e)| WindowSpec {
        label: input.downstream_bridge_bdf.clone(),
        start: s,
        end: e,
    });
    let current_upstream_switch = input
        .upstream_switch_bdf
        .as_ref()
        .zip(input.upstream_switch_current_pref64)
        .map(|(bdf, (s, e))| WindowSpec {
            label: bdf.clone(),
            start: s,
            end: e,
        });

    Ok(RebarPlan {
        gpu_bdf: input.gpu_bdf.clone(),
        target_gib: input.target_gib,
        target_bar1_bytes,
        target_resize_shift: shift,
        current_bar1_bytes: input.current_bar1_size,
        already_at_target,
        rebar_bit_supported,
        host_aperture,
        current_downstream_bridge,
        current_upstream_switch,
        planned_bar1,
        planned_bar3,
        planned_downstream_bridge,
        planned_sibling_ports,
        planned_upstream_switch,
        bar1_naturally_aligned,
        bar3_naturally_aligned,
        non_overlapping,
        fits_host_aperture,
        required_total_bytes,
        headroom_bytes,
        utilization_pct,
        feasible,
        reasons,
        sysfs_steps,
    })
}

pub fn build_live_rebar_plan(bdf: &str, target_gib: u64) -> Result<RebarPlan, String> {
    let norm = normalize_bdf(bdf)?;
    let dev = read_device_info(&norm, &BTreeMap::new())?;

    let bar1 = dev
        .bar1
        .as_ref()
        .ok_or_else(|| format!("{norm} has no valid BAR1 in sysfs resource"))?;
    let bar3_size = dev.bar3.as_ref().map(|r| r.size()).unwrap_or(0);
    let rebar_mask = dev
        .resource1_resize_mask
        .ok_or_else(|| format!("{norm} has no resource1_resize sysfs attribute"))?;

    if dev.upstream_bridges.is_empty() {
        return Err(format!("{norm} has no upstream PCI bridges in sysfs"));
    }

    // Immediate parent bridge (e.g. 48:00.0 for 49:00.0, 18:00.0 for 19:00.0, or 00:01.1 for 01:00.0).
    let ds = &dev.upstream_bridges[0];
    let target_bytes = target_gib * GIB;

    // For USB4/TB5 topology: [0]=JHL9480 downstream (48:00.0), [1]=JHL9480 upstream (47:00.0),
    // [2]=ASM4242 downstream port (12:01.0) with 128 GiB prefetchable aperture.
    // Pick the nearest ancestor whose prefetchable MMIO64 window >= target_bytes, else the root-most bridge.
    let host_idx = dev
        .upstream_bridges
        .iter()
        .position(|b| {
            b.pref64_window
                .as_ref()
                .map(|w| w.size() >= target_bytes)
                .unwrap_or(false)
        })
        .unwrap_or(dev.upstream_bridges.len() - 1);

    let host_bridge = &dev.upstream_bridges[host_idx];
    let host_pref64 = host_bridge.pref64_window.as_ref().ok_or_else(|| {
        format!(
            "upstream bridge {} has no prefetchable MMIO64 window",
            host_bridge.bdf
        )
    })?;

    let upstream_switch = if host_idx >= 2 {
        Some(&dev.upstream_bridges[1])
    } else {
        None
    };

    let sibling_hotplug_ports = if let Some(sw) = upstream_switch {
        read_sibling_bridges(&sw.bdf, &ds.bdf)?
            .into_iter()
            .filter_map(|sib| {
                let sz = sib.pref64_window.as_ref().map(|w| w.size()).unwrap_or(0);
                if sz > 0 {
                    Some((sib.bdf, sz))
                } else {
                    None
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let input = RebarPlanInput {
        gpu_bdf: norm,
        current_bar1_size: bar1.size(),
        bar3_size,
        rebar_mask,
        target_gib,
        downstream_bridge_bdf: ds.bdf.clone(),
        downstream_current_pref64: ds.pref64_window.as_ref().map(|w| (w.start, w.end)),
        upstream_switch_bdf: upstream_switch.map(|b| b.bdf.clone()),
        upstream_switch_current_pref64: upstream_switch
            .and_then(|b| b.pref64_window.as_ref().map(|w| (w.start, w.end))),
        host_aperture_bdf: host_bridge.bdf.clone(),
        host_aperture_start: host_pref64.start,
        host_aperture_end: host_pref64.end,
        sibling_hotplug_ports,
    };

    compute_rebar_plan(&input)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_egpu_input(gpu: &str, ds: &str, sw: &str, host: &str, start: u64, end: u64) -> RebarPlanInput {
        RebarPlanInput {
            gpu_bdf: gpu.to_string(),
            current_bar1_size: 256 * MIB,
            bar3_size: 32 * MIB,
            rebar_mask: 0xffc0,
            target_gib: 32,
            downstream_bridge_bdf: ds.to_string(),
            downstream_current_pref64: Some((start, start + 577 * MIB - 1)),
            upstream_switch_bdf: Some(sw.to_string()),
            upstream_switch_current_pref64: Some((start, start + 583 * MIB - 1)),
            host_aperture_bdf: host.to_string(),
            host_aperture_start: start,
            host_aperture_end: end,
            sibling_hotplug_ports: vec![
                ("sib1".to_string(), 2 * MIB),
                ("sib2".to_string(), 2 * MIB),
                ("sib3".to_string(), 2 * MIB),
            ],
        }
    }

    #[test]
    fn proves_49_00_0_fits_inside_12_01_0_128gib_aperture() {
        let input = sample_egpu_input(
            "0000:49:00.0",
            "0000:48:00.0",
            "0000:47:00.0",
            "0000:12:01.0",
            0x0000_00d0_0000_0000,
            0x0000_00ef_ffff_ffff,
        );
        let plan = compute_rebar_plan(&input).unwrap();
        assert!(plan.feasible);
        assert!(plan.rebar_bit_supported);
        assert!(plan.bar1_naturally_aligned);
        assert!(plan.bar3_naturally_aligned);
        assert!(plan.non_overlapping);
        assert!(plan.fits_host_aperture);
        assert_eq!(plan.target_resize_shift, 15);
        assert_eq!(plan.planned_bar1.start, 0x0000_00d0_0000_0000);
        assert_eq!(plan.planned_bar1.end, 0x0000_00d7_ffff_ffff);
        assert_eq!(plan.planned_bar3.start, 0x0000_00d8_0000_0000);
        assert_eq!(plan.planned_bar3.end, 0x0000_00d8_01ff_ffff);
        // 32 GiB + 32 MiB = 32800 MiB on 48:00.0
        assert_eq!(plan.planned_downstream_bridge.size(), 32800 * MIB);
        // + 3 * 2 MiB siblings = 32806 MiB on 47:00.0
        assert_eq!(plan.required_total_bytes, 32806 * MIB);
        assert_eq!(plan.headroom_bytes, (128 * 1024 - 32806) * MIB);
    }

    #[test]
    fn proves_19_00_0_fits_inside_12_00_0_128gib_aperture() {
        let input = sample_egpu_input(
            "0000:19:00.0",
            "0000:18:00.0",
            "0000:17:00.0",
            "0000:12:00.0",
            0x0000_00b0_0000_0000,
            0x0000_00cf_ffff_ffff,
        );
        let plan = compute_rebar_plan(&input).unwrap();
        assert!(plan.feasible);
        assert_eq!(plan.planned_bar1.start, 0x0000_00b0_0000_0000);
        assert_eq!(plan.planned_bar1.end, 0x0000_00b7_ffff_ffff);
        assert_eq!(plan.planned_bar3.start, 0x0000_00b8_0000_0000);
        assert_eq!(plan.planned_bar3.end, 0x0000_00b8_01ff_ffff);
        assert_eq!(plan.required_total_bytes, 32806 * MIB);
        assert_eq!(plan.headroom_bytes, 98266 * MIB);
    }

    #[test]
    fn rejects_insufficient_host_aperture() {
        let input = sample_egpu_input(
            "0000:49:00.0",
            "0000:48:00.0",
            "0000:47:00.0",
            "0000:47:00.0",
            0x0000_00d0_0000_0000,
            0x0000_00d0_246f_ffff, // 583 MiB only
        );
        let plan = compute_rebar_plan(&input).unwrap();
        assert!(!plan.feasible);
        assert!(!plan.fits_host_aperture);
        assert!(!plan.reasons.is_empty());
    }

    #[test]
    fn rejects_unsupported_rebar_bit() {
        let mut input = sample_egpu_input(
            "0000:49:00.0",
            "0000:48:00.0",
            "0000:47:00.0",
            "0000:12:01.0",
            0x0000_00d0_0000_0000,
            0x0000_00ef_ffff_ffff,
        );
        input.rebar_mask = 0x01c0; // max 256 MiB only
        let plan = compute_rebar_plan(&input).unwrap();
        assert!(!plan.feasible);
        assert!(!plan.rebar_bit_supported);
    }
}
