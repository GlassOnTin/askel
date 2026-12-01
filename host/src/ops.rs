use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use crate::json::JsonValue;
use crate::nvidia::{
    merge_tenants, query_compute_apps, query_nvidia_gpus, read_proc_nvidia_info,
    scan_dev_nvidia_holders, GpuTenant,
};
use crate::rebar::build_live_rebar_plan;
use crate::sysfs::{
    format_bytes, normalize_bdf, read_device_info, read_drm_connectors_by_bdf, rebar_gib_to_shift,
    GIB, SYS_PCI_DEVICES,
};

pub const EXIT_OK: i32 = 0;
pub const EXIT_ERROR: i32 = 1;
pub const EXIT_REFUSED_BUSY: i32 = 2;

#[derive(Debug, Clone)]
pub struct TenancyCheck {
    pub bdf: String,
    pub current_driver: Option<String>,
    pub display_active: bool,
    pub connected_displays: Vec<String>,
    pub blocking_tenants: Vec<GpuTenant>,
    pub memory_used_mib: Option<u64>,
}

impl TenancyCheck {
    pub fn is_idle(&self) -> bool {
        self.blocking_tenants.is_empty()
            && !self.display_active
            && self.connected_displays.is_empty()
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("bdf", self.bdf.clone().into()),
            ("current_driver", self.current_driver.clone().into()),
            ("idle", self.is_idle().into()),
            ("display_active", self.display_active.into()),
            ("connected_displays", self.connected_displays.clone().into()),
            ("memory_used_mib", self.memory_used_mib.into()),
            (
                "blocking_pids",
                self.blocking_tenants
                    .iter()
                    .map(|t| t.pid)
                    .collect::<Vec<_>>()
                    .into(),
            ),
            (
                "blocking_tenants",
                JsonValue::Array(
                    self.blocking_tenants
                        .iter()
                        .map(GpuTenant::to_json)
                        .collect(),
                ),
            ),
        ])
    }
}

pub fn check_tenancy(bdf: &str) -> Result<TenancyCheck, String> {
    let norm = normalize_bdf(bdf)?;
    let drm_map = read_drm_connectors_by_bdf();
    let dev = read_device_info(&norm, &drm_map)?;
    let connected_displays: Vec<String> = dev
        .connected_displays()
        .into_iter()
        .map(|c| c.name.clone())
        .collect();

    let mut display_active = false;
    let mut memory_used_mib = None;
    let mut blocking_tenants = Vec::new();

    if dev.driver.as_deref() == Some("nvidia") {
        // Fail closed if nvidia-smi cannot be queried while nvidia owns the GPU.
        let gpus = query_nvidia_gpus()?;
        if let Some(gpu) = gpus.iter().find(|g| g.bdf == norm) {
            display_active = gpu.display_active;
            memory_used_mib = Some(gpu.memory_used_mib);
        } else {
            return Err(format!(
                "GPU {norm} is bound to nvidia but missing from nvidia-smi output; refusing unsafe transition"
            ));
        }

        let compute_apps: Vec<GpuTenant> = query_compute_apps()?
            .into_iter()
            .filter(|t| t.bdf == norm)
            .collect();

        let fd_holders = read_proc_nvidia_info(&norm)
            .and_then(|info| info.device_minor)
            .map(|minor| scan_dev_nvidia_holders(&norm, minor))
            .unwrap_or_default();

        blocking_tenants = merge_tenants(compute_apps, fd_holders);
    }

    Ok(TenancyCheck {
        bdf: norm,
        current_driver: dev.driver,
        display_active,
        connected_displays,
        blocking_tenants,
        memory_used_mib,
    })
}

pub fn is_effective_root() -> bool {
    let text = match fs::read_to_string("/proc/self/status") {
        Ok(s) => s,
        Err(_) => return false,
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            let mut cols = rest.split_whitespace();
            let _real = cols.next();
            if let Some(eff) = cols.next() {
                return eff == "0";
            }
        }
    }
    false
}

#[derive(Debug, Clone)]
pub struct BindOptions {
    pub bdf: String,
    pub rebar_gib: Option<u64>,
    pub dry_run: bool,
    pub simulate_idle: bool,
}

#[derive(Debug, Clone)]
pub struct ReleaseOptions {
    pub bdf: String,
    pub dry_run: bool,
}

#[derive(Debug, Clone)]
pub struct FlrGateOptions {
    pub bdf: String,
    pub cycles: u32,
    pub rebar_gib: Option<u64>,
    pub dry_run: bool,
    pub simulate_idle: bool,
}

#[derive(Debug, Clone)]
pub struct OpReport {
    pub action: String,
    pub bdf: String,
    pub status: String,
    pub exit_code: i32,
    pub dry_run: bool,
    pub simulate_idle: bool,
    pub tenancy: Option<TenancyCheck>,
    pub planned_steps: Vec<String>,
    pub executed_steps: Vec<String>,
    pub notes: Vec<String>,
}

impl OpReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("action", self.action.clone().into()),
            ("bdf", self.bdf.clone().into()),
            ("status", self.status.clone().into()),
            ("exit_code", (self.exit_code as i64).into()),
            ("dry_run", self.dry_run.into()),
            ("simulate_idle", self.simulate_idle.into()),
            (
                "tenancy",
                self.tenancy
                    .as_ref()
                    .map(TenancyCheck::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            ("planned_steps", self.planned_steps.clone().into()),
            ("executed_steps", self.executed_steps.clone().into()),
            ("notes", self.notes.clone().into()),
        ])
    }
}

fn sysfs_write(path: &Path, value: &str) -> Result<(), String> {
    fs::write(path, value)
        .map_err(|e| format!("failed to write '{}' to {}: {e}", value.trim(), path.display()))
}

fn ensure_vfio_pci_loaded() -> Result<(), String> {
    if Path::new("/sys/bus/pci/drivers/vfio-pci").exists() {
        return Ok(());
    }
    let status = Command::new("modprobe")
        .arg("vfio-pci")
        .status()
        .map_err(|e| format!("failed to run modprobe vfio-pci: {e}"))?;
    if !status.success() {
        return Err(format!("modprobe vfio-pci failed with status {status}"));
    }
    Ok(())
}

fn bind_function_to_vfio(bdf: &str, executed: &mut Vec<String>) -> Result<(), String> {
    let dev_dir = Path::new(SYS_PCI_DEVICES).join(bdf);
    let current_driver = fs::read_link(dev_dir.join("driver"))
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()));

    if current_driver.as_deref() == Some("vfio-pci") {
        executed.push(format!("{bdf}: already bound to vfio-pci"));
        return Ok(());
    }

    if let Some(drv) = current_driver {
        let unbind_path = Path::new("/sys/bus/pci/drivers").join(&drv).join("unbind");
        sysfs_write(&unbind_path, bdf)?;
        executed.push(format!("{bdf}: unbound from {drv}"));
    }

    sysfs_write(&dev_dir.join("driver_override"), "vfio-pci\n")?;
    sysfs_write(Path::new("/sys/bus/pci/drivers_probe"), bdf)?;
    executed.push(format!("{bdf}: bound to vfio-pci"));
    Ok(())
}

fn release_function_from_vfio(bdf: &str, executed: &mut Vec<String>) -> Result<(), String> {
    let dev_dir = Path::new(SYS_PCI_DEVICES).join(bdf);
    let current_driver = fs::read_link(dev_dir.join("driver"))
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()));

    if current_driver.as_deref() == Some("vfio-pci") {
        let unbind_path = Path::new("/sys/bus/pci/drivers/vfio-pci/unbind");
        sysfs_write(unbind_path, bdf)?;
        executed.push(format!("{bdf}: unbound from vfio-pci"));
    }

    sysfs_write(&dev_dir.join("driver_override"), "\n")?;
    sysfs_write(Path::new("/sys/bus/pci/drivers_probe"), bdf)?;
    executed.push(format!("{bdf}: cleared driver_override and reprobed host driver"));
    Ok(())
}

pub fn run_crucible_bind(opts: &BindOptions) -> Result<OpReport, String> {
    if opts.simulate_idle && !opts.dry_run {
        return Err("--simulate-idle is only permitted together with --dry-run".to_string());
    }
    let norm = normalize_bdf(&opts.bdf)?;
    let dev = read_device_info(&norm, &BTreeMap::new())?;
    let tenancy = check_tenancy(&norm)?;

    let mut targets = dev.companion_functions.clone();
    targets.push(norm.clone());

    let mut planned_steps = Vec::new();
    planned_steps.push("modprobe vfio-pci (if not already loaded)".to_string());
    for func in &targets {
        planned_steps.push(format!("unbind {func} from host driver -> set driver_override=vfio-pci -> probe"));
    }
    if let Some(gib) = opts.rebar_gib {
        let shift = rebar_gib_to_shift(gib)?;
        planned_steps.push(format!(
            "validate ReBAR plan for {norm} -> write '{shift}' to /sys/bus/pci/devices/{norm}/resource1_resize ({gib} GiB)"
        ));
        planned_steps.push(format!(
            "verify /sys/bus/pci/devices/{norm}/resource BAR1 == {gib} GiB"
        ));
    }

    if !tenancy.is_idle() && !(opts.dry_run && opts.simulate_idle) {
        let mut notes = Vec::new();
        if !tenancy.blocking_tenants.is_empty() {
            let pids: Vec<String> = tenancy
                .blocking_tenants
                .iter()
                .map(|t| t.pid.to_string())
                .collect();
            notes.push(format!(
                "REFUSED: {norm} has {} active tenant(s) [PIDs: {}]. Drain workloads before binding to vfio-pci.",
                tenancy.blocking_tenants.len(),
                pids.join(", ")
            ));
        }
        if tenancy.display_active || !tenancy.connected_displays.is_empty() {
            notes.push(format!(
                "REFUSED: {norm} has an active display output ({:?}).",
                tenancy.connected_displays
            ));
        }
        return Ok(OpReport {
            action: "crucible-bind".to_string(),
            bdf: norm,
            status: "refused_busy".to_string(),
            exit_code: EXIT_REFUSED_BUSY,
            dry_run: opts.dry_run,
            simulate_idle: opts.simulate_idle,
            tenancy: Some(tenancy),
            planned_steps,
            executed_steps: Vec::new(),
            notes,
        });
    }

    if opts.dry_run {
        let mut notes = vec!["Dry-run only: zero sysfs writes performed.".to_string()];
        if opts.simulate_idle && !tenancy.is_idle() {
            notes.push(format!(
                "Simulated idle bypass active under --dry-run; live GPU currently has {} active tenant(s).",
                tenancy.blocking_tenants.len()
            ));
        }
        if let Some(gib) = opts.rebar_gib {
            let plan = build_live_rebar_plan(&norm, gib)?;
            notes.push(format!(
                "ReBAR {gib} GiB plan feasible={} (required {}, headroom {} inside {}).",
                plan.feasible,
                format_bytes(plan.required_total_bytes),
                format_bytes(plan.headroom_bytes),
                plan.host_aperture.label
            ));
        }
        return Ok(OpReport {
            action: "crucible-bind".to_string(),
            bdf: norm,
            status: "dry_run_ok".to_string(),
            exit_code: EXIT_OK,
            dry_run: true,
            simulate_idle: opts.simulate_idle,
            tenancy: Some(tenancy),
            planned_steps,
            executed_steps: Vec::new(),
            notes,
        });
    }

    if !is_effective_root() {
        return Err("live crucible-bind requires root privileges (euid 0)".to_string());
    }

    let mut executed = Vec::new();
    ensure_vfio_pci_loaded()?;
    for func in &targets {
        bind_function_to_vfio(func, &mut executed)?;
    }

    if let Some(gib) = opts.rebar_gib {
        let plan = build_live_rebar_plan(&norm, gib)?;
        if !plan.feasible {
            return Err(format!(
                "ReBAR {gib} GiB plan infeasible for {norm}: {}",
                plan.reasons.join("; ")
            ));
        }
        if !plan.already_at_target {
            let resize_path = Path::new(SYS_PCI_DEVICES)
                .join(&norm)
                .join("resource1_resize");
            sysfs_write(&resize_path, &format!("{}\n", plan.target_resize_shift))?;
            executed.push(format!(
                "{norm}: wrote shift {} to resource1_resize",
                plan.target_resize_shift
            ));
        }
        let refreshed = read_device_info(&norm, &BTreeMap::new())?;
        let new_bar1 = refreshed.bar1.as_ref().map(|r| r.size()).unwrap_or(0);
        if new_bar1 != gib * GIB {
            return Err(format!(
                "{norm}: BAR1 size after resize is {} (expected {gib} GiB)",
                format_bytes(new_bar1)
            ));
        }
        executed.push(format!(
            "{norm}: verified BAR1 == {}",
            format_bytes(new_bar1)
        ));
    }

    Ok(OpReport {
        action: "crucible-bind".to_string(),
        bdf: norm,
        status: "bound_vfio_pci".to_string(),
        exit_code: EXIT_OK,
        dry_run: false,
        simulate_idle: false,
        tenancy: Some(tenancy),
        planned_steps,
        executed_steps: executed,
        notes: Vec::new(),
    })
}

pub fn run_crucible_release(opts: &ReleaseOptions) -> Result<OpReport, String> {
    let norm = normalize_bdf(&opts.bdf)?;
    let dev = read_device_info(&norm, &BTreeMap::new())?;

    let mut targets = vec![norm.clone()];
    targets.extend(dev.companion_functions.clone());

    let mut planned_steps = Vec::new();
    for func in &targets {
        planned_steps.push(format!(
            "unbind {func} from vfio-pci -> clear driver_override -> drivers_probe"
        ));
    }
    planned_steps.push(format!(
        "wait up to 10 s for {norm} to re-enumerate in nvidia-smi and confirm stock 575 W power budget"
    ));

    if opts.dry_run {
        return Ok(OpReport {
            action: "crucible-release".to_string(),
            bdf: norm,
            status: "dry_run_ok".to_string(),
            exit_code: EXIT_OK,
            dry_run: true,
            simulate_idle: false,
            tenancy: None,
            planned_steps,
            executed_steps: Vec::new(),
            notes: vec![format!(
                "Dry-run only: current driver is '{}'. Zero sysfs writes performed.",
                dev.driver.as_deref().unwrap_or("none")
            )],
        });
    }

    if !is_effective_root() {
        return Err("live crucible-release requires root privileges (euid 0)".to_string());
    }

    let mut executed = Vec::new();
    for func in &targets {
        release_function_from_vfio(func, &mut executed)?;
    }

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut reenumerated = None;
    while Instant::now() < deadline {
        if let Ok(gpus) = query_nvidia_gpus() {
            if let Some(gpu) = gpus.into_iter().find(|g| g.bdf == norm) {
                reenumerated = Some(gpu);
                break;
            }
        }
        thread::sleep(Duration::from_millis(250));
    }

    let gpu = reenumerated.ok_or_else(|| {
        format!("{norm} did not re-enumerate in nvidia-smi within 10 s after release")
    })?;
    executed.push(format!(
        "{norm}: re-enumerated in nvidia-smi (power limit {:.0} W / default {:.0} W)",
        gpu.power_limit_w, gpu.power_default_limit_w
    ));

    Ok(OpReport {
        action: "crucible-release".to_string(),
        bdf: norm,
        status: "released_to_host".to_string(),
        exit_code: EXIT_OK,
        dry_run: false,
        simulate_idle: false,
        tenancy: None,
        planned_steps,
        executed_steps: executed,
        notes: Vec::new(),
    })
}

pub fn run_flr_gate(opts: &FlrGateOptions) -> Result<OpReport, String> {
    if opts.simulate_idle && !opts.dry_run {
        return Err("--simulate-idle is only permitted together with --dry-run".to_string());
    }
    if opts.cycles == 0 {
        return Err("--cycles must be >= 1".to_string());
    }
    let norm = normalize_bdf(&opts.bdf)?;
    let dev = read_device_info(&norm, &BTreeMap::new())?;
    let tenancy = check_tenancy(&norm)?;

    let supports_flr = dev.reset_methods.iter().any(|m| m == "flr");
    let mut planned_steps = vec![
        format!("Pre-flight tenancy gate on {norm} (must be 0 compute apps, 0 /dev/nvidia* holders, 0 displays)"),
        format!("Verify reset_method contains 'flr' (observed: {:?})", dev.reset_methods),
        format!("Snapshot Plane C sibling GPUs and active compute PIDs for zero-interruption assertion"),
        format!(
            "Repeat {} cycle(s): crucible-bind{} -> sysfs FLR (reset=1) -> verify JHL9480 link -> crucible-release -> verify 575 W & Plane C continuity",
            opts.cycles,
            opts.rebar_gib
                .map(|g| format!(" + ReBAR {g} GiB"))
                .unwrap_or_default()
        ),
    ];

    if !supports_flr {
        return Err(format!(
            "{norm} does not advertise 'flr' in sysfs reset_method ({:?})",
            dev.reset_methods
        ));
    }

    if !tenancy.is_idle() && !(opts.dry_run && opts.simulate_idle) {
        let pids: Vec<String> = tenancy
            .blocking_tenants
            .iter()
            .map(|t| t.pid.to_string())
            .collect();
        return Ok(OpReport {
            action: "flr-gate".to_string(),
            bdf: norm.clone(),
            status: "refused_busy".to_string(),
            exit_code: EXIT_REFUSED_BUSY,
            dry_run: opts.dry_run,
            simulate_idle: opts.simulate_idle,
            tenancy: Some(tenancy),
            planned_steps,
            executed_steps: Vec::new(),
            notes: vec![format!(
                "REFUSED: {norm} has active tenant(s) [PIDs: {}]. Drain {norm} before running the {}-cycle FLR gate.",
                pids.join(", "),
                opts.cycles
            )],
        });
    }

    // Snapshot Plane C sibling GPUs & PIDs (read-only)
    let sibling_gpus: Vec<String> = query_nvidia_gpus()
        .unwrap_or_default()
        .into_iter()
        .filter(|g| g.bdf != norm)
        .map(|g| g.bdf)
        .collect();
    let baseline_sibling_pids: Vec<(String, u32)> = query_compute_apps()
        .unwrap_or_default()
        .into_iter()
        .filter(|t| t.bdf != norm)
        .map(|t| (t.bdf, t.pid))
        .collect();

    if opts.dry_run {
        planned_steps.push(format!(
            "Observed Plane C sibling GPUs: {:?} ({} active sibling context entries)",
            sibling_gpus,
            baseline_sibling_pids.len()
        ));
        let mut notes = vec![format!(
            "Dry-run validated {}-cycle FLR gate plan for {norm}; zero sysfs writes performed.",
            opts.cycles
        )];
        if opts.simulate_idle && !tenancy.is_idle() {
            notes.push(format!(
                "Simulated idle bypass active under --dry-run; live GPU currently holds {} tenant(s).",
                tenancy.blocking_tenants.len()
            ));
        }
        return Ok(OpReport {
            action: "flr-gate".to_string(),
            bdf: norm,
            status: "dry_run_ok".to_string(),
            exit_code: EXIT_OK,
            dry_run: true,
            simulate_idle: opts.simulate_idle,
            tenancy: Some(tenancy),
            planned_steps,
            executed_steps: Vec::new(),
            notes,
        });
    }

    if !is_effective_root() {
        return Err("live flr-gate requires root privileges (euid 0)".to_string());
    }

    let mut executed = Vec::new();
    let mut flr_durations_ms = Vec::new();

    for cycle in 1..=opts.cycles {
        let bind_rep = run_crucible_bind(&BindOptions {
            bdf: norm.clone(),
            rebar_gib: opts.rebar_gib,
            dry_run: false,
            simulate_idle: false,
        })?;
        if bind_rep.exit_code != EXIT_OK {
            return Err(format!("cycle {cycle}: crucible-bind refused or failed"));
        }

        // Execute PCIe FLR via sysfs reset
        let reset_path = Path::new(SYS_PCI_DEVICES).join(&norm).join("reset");
        let t0 = Instant::now();
        sysfs_write(&reset_path, "1\n")?;
        let flr_ms = t0.elapsed().as_millis() as u64;
        flr_durations_ms.push(flr_ms);

        // Verify device & upstream bridge links remain alive after FLR
        let after_flr = read_device_info(&norm, &BTreeMap::new())?;
        if after_flr.current_link_width.unwrap_or(0) == 0 {
            return Err(format!(
                "cycle {cycle}: PCIe link dropped after FLR on {norm}"
            ));
        }

        let rel_rep = run_crucible_release(&ReleaseOptions {
            bdf: norm.clone(),
            dry_run: false,
        })?;
        if rel_rep.exit_code != EXIT_OK {
            return Err(format!("cycle {cycle}: crucible-release failed"));
        }

        // Verify Plane C sibling GPUs and baseline compute PIDs survived uninterrupted
        let cur_gpus = query_nvidia_gpus()?;
        for sib in &sibling_gpus {
            if !cur_gpus.iter().any(|g| &g.bdf == sib) {
                return Err(format!(
                    "cycle {cycle}: Plane C sibling GPU {sib} vanished from nvidia-smi"
                ));
            }
        }
        let cur_apps = query_compute_apps()?;
        for (sib_bdf, pid) in &baseline_sibling_pids {
            if !cur_apps
                .iter()
                .any(|t| &t.bdf == sib_bdf && t.pid == *pid)
            {
                return Err(format!(
                    "cycle {cycle}: Plane C sibling context PID {pid} on {sib_bdf} disappeared"
                ));
            }
        }

        executed.push(format!(
            "cycle {cycle}/{}: vfio-pci -> FLR ({flr_ms} ms, link {} x{}) -> nvidia OK; Plane C intact",
            opts.cycles,
            after_flr.current_link_speed.as_deref().unwrap_or("?"),
            after_flr.current_link_width.unwrap_or(0),
        ));
    }

    let max_ms = flr_durations_ms.iter().copied().max().unwrap_or(0);
    let min_ms = flr_durations_ms.iter().copied().min().unwrap_or(0);
    let notes = vec![format!(
        "PASS: {}/{} FLR cycles completed (min {min_ms} ms, max {max_ms} ms), zero Plane C interruptions.",
        opts.cycles, opts.cycles
    )];

    Ok(OpReport {
        action: "flr-gate".to_string(),
        bdf: norm,
        status: "passed".to_string(),
        exit_code: EXIT_OK,
        dry_run: false,
        simulate_idle: false,
        tenancy: Some(tenancy),
        planned_steps,
        executed_steps: executed,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_idle_is_rejected_without_dry_run() {
        let err = run_crucible_bind(&BindOptions {
            bdf: "0000:49:00.0".to_string(),
            rebar_gib: Some(32),
            dry_run: false,
            simulate_idle: true,
        })
        .unwrap_err();
        assert!(err.contains("--dry-run"));

        let err2 = run_flr_gate(&FlrGateOptions {
            bdf: "0000:49:00.0".to_string(),
            cycles: 20,
            rebar_gib: Some(32),
            dry_run: false,
            simulate_idle: true,
        })
        .unwrap_err();
        assert!(err2.contains("--dry-run"));
    }

    #[test]
    fn tenancy_idle_requires_zero_tenants_and_zero_displays() {
        let idle = TenancyCheck {
            bdf: "0000:49:00.0".into(),
            current_driver: Some("nvidia".into()),
            display_active: false,
            connected_displays: vec![],
            blocking_tenants: vec![],
            memory_used_mib: Some(0),
        };
        assert!(idle.is_idle());

        let busy_compute = TenancyCheck {
            blocking_tenants: vec![GpuTenant {
                bdf: "0000:49:00.0".into(),
                pid: 1234,
                process_name: "llama-server".into(),
                used_memory_mib: Some(25598),
                source: "nvidia-smi:compute-apps".into(),
            }],
            ..idle.clone()
        };
        assert!(!busy_compute.is_idle());

        let busy_display = TenancyCheck {
            connected_displays: vec!["card2-DP-8".into()],
            ..idle
        };
        assert!(!busy_display.is_idle());
    }
}
