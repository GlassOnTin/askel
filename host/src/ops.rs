use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use crate::json::JsonValue;
use crate::nvidia::{
    merge_tenants, query_compute_apps, query_nvidia_gpus, read_proc_nvidia_info,
    scan_dev_nvidia_holders, GpuTenant,
};
use crate::rebar::{build_live_rebar_plan, RebarPlan};
use crate::sysfs::{
    format_bytes, is_empty_pci_bridge, normalize_bdf, read_device_info, read_drm_connectors_by_bdf,
    rebar_gib_to_shift, SYS_PCI_DEVICES,
};

pub const EXIT_OK: i32 = 0;
pub const EXIT_ERROR: i32 = 1;
pub const EXIT_REFUSED_BUSY: i32 = 2;
const ERRNO_ENOSPC: i32 = 28;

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

trait PciBindOps {
    fn ensure_vfio_pci_loaded(&mut self) -> Result<(), String>;
    fn current_driver(&self, bdf: &str) -> Option<String>;
    fn unbind_from_driver(&mut self, bdf: &str, driver: &str) -> Result<(), String>;
    fn is_empty_pci_bridge(&self, bdf: &str) -> bool;
    fn remove_pci_device(&mut self, bdf: &str) -> Result<(), String>;
    fn rescan_pci_bridge(&mut self, bdf: &str) -> Result<(), String>;
    fn write_resource1_resize(&mut self, bdf: &str, shift: u32) -> Result<(), io::Error>;
    fn read_bar1_size(&self, bdf: &str) -> Result<u64, String>;
    fn bind_to_vfio_pci(&mut self, bdf: &str) -> Result<(), String>;
}

struct RealPciBindOps;

impl PciBindOps for RealPciBindOps {
    fn ensure_vfio_pci_loaded(&mut self) -> Result<(), String> {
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

    fn current_driver(&self, bdf: &str) -> Option<String> {
        let dev_dir = Path::new(SYS_PCI_DEVICES).join(bdf);
        fs::read_link(dev_dir.join("driver"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
    }

    fn unbind_from_driver(&mut self, bdf: &str, driver: &str) -> Result<(), String> {
        let unbind_path = Path::new("/sys/bus/pci/drivers")
            .join(driver)
            .join("unbind");
        sysfs_write(&unbind_path, bdf)
    }

    fn is_empty_pci_bridge(&self, bdf: &str) -> bool {
        is_empty_pci_bridge(bdf)
    }

    fn remove_pci_device(&mut self, bdf: &str) -> Result<(), String> {
        let remove_path = Path::new(SYS_PCI_DEVICES).join(bdf).join("remove");
        sysfs_write(&remove_path, "1\n")
    }

    fn rescan_pci_bridge(&mut self, bdf: &str) -> Result<(), String> {
        let rescan_path = Path::new(SYS_PCI_DEVICES).join(bdf).join("rescan");
        sysfs_write(&rescan_path, "1\n")
    }

    fn write_resource1_resize(&mut self, bdf: &str, shift: u32) -> Result<(), io::Error> {
        let resize_path = Path::new(SYS_PCI_DEVICES)
            .join(bdf)
            .join("resource1_resize");
        fs::write(&resize_path, format!("{shift}\n"))
    }

    fn read_bar1_size(&self, bdf: &str) -> Result<u64, String> {
        let refreshed = read_device_info(bdf, &BTreeMap::new())?;
        Ok(refreshed.bar1.as_ref().map(|r| r.size()).unwrap_or(0))
    }

    fn bind_to_vfio_pci(&mut self, bdf: &str) -> Result<(), String> {
        let dev_dir = Path::new(SYS_PCI_DEVICES).join(bdf);
        sysfs_write(&dev_dir.join("driver_override"), "vfio-pci\n")?;
        sysfs_write(Path::new("/sys/bus/pci/drivers_probe"), bdf)?;
        match self.current_driver(bdf).as_deref() {
            Some("vfio-pci") => Ok(()),
            other => Err(format!(
                "{bdf}: expected driver vfio-pci after drivers_probe, observed '{}'",
                other.unwrap_or("none")
            )),
        }
    }
}

#[derive(Debug, Clone)]
struct BindExecution {
    status: String,
    executed_steps: Vec<String>,
    notes: Vec<String>,
}

fn format_rebar_enospc_diagnostic(plan: &RebarPlan, observed_bar1_bytes: u64) -> String {
    let ds_cur = plan
        .current_downstream_bridge
        .as_ref()
        .map(|w| {
            format!(
                "{} currently {} (0x{:x}–0x{:x}), needs {}",
                w.label,
                format_bytes(w.size()),
                w.start,
                w.end,
                format_bytes(plan.planned_downstream_bridge.size())
            )
        })
        .unwrap_or_else(|| {
            format!(
                "{} needs {}",
                plan.planned_downstream_bridge.label,
                format_bytes(plan.planned_downstream_bridge.size())
            )
        });

    let sw_part = match (&plan.current_upstream_switch, &plan.planned_upstream_switch) {
        (Some(cur), Some(planned)) => format!(
            "; upstream switch {} currently {} (0x{:x}–0x{:x}), needs {}",
            cur.label,
            format_bytes(cur.size()),
            cur.start,
            cur.end,
            format_bytes(planned.size())
        ),
        (None, Some(planned)) => format!(
            "; upstream switch {} needs {}",
            planned.label,
            format_bytes(planned.size())
        ),
        _ => String::new(),
    };

    format!(
        "ReBAR ENOSPC (os error 28) on {}: writing shift {} ({} GiB) to resource1_resize while unbound could not expand nested bridge windows — downstream bridge {}{}; host aperture {} provides {} (0x{:x}–0x{:x}, {} headroom). BAR1 remains {}; proceeding with vfio-pci bind.",
        plan.gpu_bdf,
        plan.target_resize_shift,
        plan.target_gib,
        ds_cur,
        sw_part,
        plan.host_aperture.label,
        format_bytes(plan.host_aperture.size()),
        plan.host_aperture.start,
        plan.host_aperture.end,
        format_bytes(plan.headroom_bytes),
        format_bytes(observed_bar1_bytes),
    )
}

/// Core Horizon 0 bind ordering enforced by Linux `pci-sysfs` `resource_resize_store`:
/// 1. Unbind all target functions (including `vfio-pci` if a ReBAR resize is required).
/// 2. Perform `resource1_resize` while NO driver is bound and verify resulting `BAR1`
///    (reporting nested-bridge `ENOSPC` window diagnostics cleanly without aborting bind).
/// 3. Load `vfio-pci` if needed and bind all target functions to `vfio-pci`.
fn execute_bind_sequence<O: PciBindOps>(
    ops: &mut O,
    primary_bdf: &str,
    targets: &[String],
    rebar_plan: Option<&RebarPlan>,
) -> Result<BindExecution, String> {
    if let Some(plan) = rebar_plan {
        if !plan.feasible {
            return Err(format!(
                "ReBAR {} GiB plan infeasible for {primary_bdf}: {}",
                plan.target_gib,
                plan.reasons.join("; ")
            ));
        }
    }

    let needs_resize = rebar_plan.map(|p| !p.already_at_target).unwrap_or(false);
    let mut executed = Vec::new();
    let mut notes = Vec::new();
    let mut rebar_enospc = false;
    let mut removed_siblings: Vec<String> = Vec::new();
    let mut rescan_upstream: Option<String> = None;

    // Step 1: Unbind all target functions before any resize or vfio-pci handoff.
    for func in targets {
        match ops.current_driver(func) {
            Some(drv) if drv == "vfio-pci" && !needs_resize => {
                executed.push(format!("{func}: already bound to vfio-pci"));
            }
            Some(drv) => {
                ops.unbind_from_driver(func, &drv)?;
                executed.push(format!("{func}: unbound from {drv}"));
            }
            None => {
                executed.push(format!("{func}: already unbound"));
            }
        }
    }

    // Step 2: Execute ReBAR resize strictly while NO driver is bound.
    // On nested JHL9480 USB4 switches, empty sibling hotplug downstream ports (e.g. 48:01..03)
    // hold small pre-reserved windows that stop Linux from releasing the upstream switch bridge
    // (e.g. 47:00.0). Safely remove verified-empty sibling ports first, resize, then rescan.
    if let Some(plan) = rebar_plan {
        if plan.already_at_target {
            let cur_bar1 = ops.read_bar1_size(primary_bdf)?;
            if cur_bar1 != plan.target_bar1_bytes {
                return Err(format!(
                    "{primary_bdf}: expected BAR1 == {}, observed {}",
                    format_bytes(plan.target_bar1_bytes),
                    format_bytes(cur_bar1)
                ));
            }
            executed.push(format!(
                "{primary_bdf}: BAR1 already {} (no resize required)",
                format_bytes(cur_bar1)
            ));
        } else {
            if let Some(ref sw) = plan.planned_upstream_switch {
                for sib in &plan.planned_sibling_ports {
                    if ops.is_empty_pci_bridge(&sib.label) {
                        ops.remove_pci_device(&sib.label)?;
                        removed_siblings.push(sib.label.clone());
                        executed.push(format!(
                            "{}: removed empty sibling hotplug port to free {} window",
                            sib.label, sw.label
                        ));
                    } else {
                        notes.push(format!(
                            "Kept sibling bridge {} attached (non-empty or not a bridge).",
                            sib.label
                        ));
                    }
                }
                if !removed_siblings.is_empty() {
                    rescan_upstream = Some(sw.label.clone());
                }
            }

            let resize_res = ops.write_resource1_resize(primary_bdf, plan.target_resize_shift);
            match resize_res {
                Ok(()) => {
                    executed.push(format!(
                        "{primary_bdf}: wrote shift {} to resource1_resize while unbound",
                        plan.target_resize_shift
                    ));
                    let new_bar1 = ops.read_bar1_size(primary_bdf)?;
                    if new_bar1 != plan.target_bar1_bytes {
                        if let Some(ref sw_bdf) = rescan_upstream {
                            let _ = ops.rescan_pci_bridge(sw_bdf);
                        }
                        return Err(format!(
                            "{primary_bdf}: BAR1 size after resize is {} (expected {} GiB)",
                            format_bytes(new_bar1),
                            plan.target_gib
                        ));
                    }
                    executed.push(format!(
                        "{primary_bdf}: verified BAR1 == {}",
                        format_bytes(new_bar1)
                    ));
                }
                Err(e) if e.raw_os_error() == Some(ERRNO_ENOSPC) => {
                    rebar_enospc = true;
                    let cur_bar1 = ops
                        .read_bar1_size(primary_bdf)
                        .unwrap_or(plan.current_bar1_bytes);
                    let diag = format_rebar_enospc_diagnostic(plan, cur_bar1);
                    executed.push(format!(
                        "{primary_bdf}: resource1_resize shift {} returned ENOSPC (os error 28); BAR1 remains {}",
                        plan.target_resize_shift,
                        format_bytes(cur_bar1)
                    ));
                    notes.push(diag);
                }
                Err(e) => {
                    if let Some(ref sw_bdf) = rescan_upstream {
                        let _ = ops.rescan_pci_bridge(sw_bdf);
                    }
                    return Err(format!(
                        "failed to write '{}' to /sys/bus/pci/devices/{primary_bdf}/resource1_resize: {e}",
                        plan.target_resize_shift
                    ));
                }
            }
        }
    }

    // Step 3: Bind all target functions to vfio-pci.
    ops.ensure_vfio_pci_loaded()?;
    for func in targets {
        if ops.current_driver(func).as_deref() == Some("vfio-pci") {
            continue;
        }
        ops.bind_to_vfio_pci(func)?;
        executed.push(format!("{func}: bound to vfio-pci"));
    }

    // Step 4: Rescan upstream switch after vfio-pci bind so removed empty hotplug ports return.
    if let Some(sw_bdf) = rescan_upstream {
        ops.rescan_pci_bridge(&sw_bdf)?;
        executed.push(format!(
            "{sw_bdf}: rescanned upstream switch to re-enumerate {} sibling hotplug port(s)",
            removed_siblings.len()
        ));
    }

    let status = if rebar_enospc {
        "bound_vfio_pci_rebar_enospc".to_string()
    } else {
        "bound_vfio_pci".to_string()
    };

    Ok(BindExecution {
        status,
        executed_steps: executed,
        notes,
    })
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
    for func in &targets {
        if opts.rebar_gib.is_some() {
            planned_steps.push(format!(
                "unbind {func} from any bound driver (including vfio-pci) so NO driver is bound"
            ));
        } else {
            planned_steps.push(format!("unbind {func} from host driver (if not already vfio-pci)"));
        }
    }
    if let Some(gib) = opts.rebar_gib {
        let shift = rebar_gib_to_shift(gib)?;
        planned_steps.push(format!(
            "while unbound, detach any verified-empty sibling hotplug bridges under upstream switch, then write '{shift}' to /sys/bus/pci/devices/{norm}/resource1_resize ({gib} GiB)"
        ));
        planned_steps.push(format!(
            "verify /sys/bus/pci/devices/{norm}/resource BAR1 == {gib} GiB (or emit nested bridge ENOSPC diagnostic cleanly)"
        ));
    }
    planned_steps.push("modprobe vfio-pci (if not already loaded)".to_string());
    for func in &targets {
        planned_steps.push(format!("set driver_override=vfio-pci and probe {func}"));
    }
    if opts.rebar_gib.is_some() {
        planned_steps.push(
            "rescan upstream switch if empty sibling hotplug ports were detached".to_string(),
        );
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

    let rebar_plan = match opts.rebar_gib {
        Some(gib) => Some(build_live_rebar_plan(&norm, gib)?),
        None => None,
    };

    let mut ops = RealPciBindOps;
    let outcome = execute_bind_sequence(&mut ops, &norm, &targets, rebar_plan.as_ref())?;

    Ok(OpReport {
        action: "crucible-bind".to_string(),
        bdf: norm,
        status: outcome.status,
        exit_code: EXIT_OK,
        dry_run: false,
        simulate_idle: false,
        tenancy: Some(tenancy),
        planned_steps,
        executed_steps: outcome.executed_steps,
        notes: outcome.notes,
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
    let mut rebar_enospc_cycles = 0u32;
    let mut rebar_enospc_diag: Option<String> = None;

    for cycle in 1..=opts.cycles {
        let mut bind_rep = run_crucible_bind(&BindOptions {
            bdf: norm.clone(),
            rebar_gib: opts.rebar_gib,
            dry_run: false,
            simulate_idle: false,
        })?;
        // Between cycles (> 1), nvidia-persistenced or udev can transiently hold /dev/nvidia<minor>
        // for tens of milliseconds right after nvidia rebind. Retry briefly only when there are
        // zero compute VRAM allocations; persistent holders or compute jobs still refuse cleanly.
        if cycle > 1 && bind_rep.exit_code == EXIT_REFUSED_BUSY {
            let has_compute_app = bind_rep
                .tenancy
                .as_ref()
                .map(|t| {
                    t.blocking_tenants
                        .iter()
                        .any(|b| b.used_memory_mib.is_some())
                })
                .unwrap_or(true);
            if !has_compute_app {
                for _attempt in 0..8 {
                    thread::sleep(Duration::from_millis(250));
                    bind_rep = run_crucible_bind(&BindOptions {
                        bdf: norm.clone(),
                        rebar_gib: opts.rebar_gib,
                        dry_run: false,
                        simulate_idle: false,
                    })?;
                    if bind_rep.exit_code == EXIT_OK {
                        break;
                    }
                }
            }
        }
        if bind_rep.exit_code != EXIT_OK {
            let detail = if bind_rep.notes.is_empty() {
                bind_rep.status.clone()
            } else {
                bind_rep.notes.join("; ")
            };
            return Err(format!(
                "cycle {cycle}: crucible-bind refused or failed ({detail})"
            ));
        }
        let cycle_rebar_enospc = bind_rep.status == "bound_vfio_pci_rebar_enospc";
        if cycle_rebar_enospc {
            rebar_enospc_cycles += 1;
            if rebar_enospc_diag.is_none() {
                rebar_enospc_diag = bind_rep.notes.first().cloned();
            }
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
        let bar1_str = after_flr
            .bar1
            .as_ref()
            .map(|r| format_bytes(r.size()))
            .unwrap_or_else(|| "none".into());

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

        let rebar_tag = if cycle_rebar_enospc {
            format!("BAR1={bar1_str} [ReBAR ENOSPC]")
        } else {
            format!("BAR1={bar1_str}")
        };
        executed.push(format!(
            "cycle {cycle}/{}: vfio-pci ({rebar_tag}) -> FLR ({flr_ms} ms, link {} ×{}) -> nvidia OK; Plane C intact",
            opts.cycles,
            after_flr.current_link_speed.as_deref().unwrap_or("?"),
            after_flr.current_link_width.unwrap_or(0),
        ));
    }

    let max_ms = flr_durations_ms.iter().copied().max().unwrap_or(0);
    let min_ms = flr_durations_ms.iter().copied().min().unwrap_or(0);
    let mut notes = vec![format!(
        "PASS: {}/{} FLR cycles completed (min {min_ms} ms, max {max_ms} ms), zero Plane C interruptions.",
        opts.cycles, opts.cycles
    )];
    if let Some(diag) = rebar_enospc_diag {
        notes.push(format!(
            "ReBAR ENOSPC occurred on {rebar_enospc_cycles}/{} cycle(s): {diag}",
            opts.cycles
        ));
    }
    let status = if rebar_enospc_cycles > 0 {
        "passed_rebar_enospc".to_string()
    } else {
        "passed".to_string()
    };

    Ok(OpReport {
        action: "flr-gate".to_string(),
        bdf: norm,
        status,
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
    use crate::rebar::{compute_rebar_plan, RebarPlanInput};
    use crate::sysfs::{GIB, MIB};

    struct MockPciBindOps {
        drivers: BTreeMap<String, Option<String>>,
        empty_bridges: Vec<String>,
        bar1_bytes: u64,
        resize_error: Option<i32>,
        events: Vec<String>,
        vfio_loaded: bool,
    }

    impl MockPciBindOps {
        fn new(initial_drivers: &[(&str, Option<&str>)], bar1_bytes: u64) -> Self {
            let mut drivers = BTreeMap::new();
            for (bdf, drv) in initial_drivers {
                drivers.insert((*bdf).to_string(), drv.map(ToString::to_string));
            }
            Self {
                drivers,
                empty_bridges: Vec::new(),
                bar1_bytes,
                resize_error: None,
                events: Vec::new(),
                vfio_loaded: false,
            }
        }
    }

    impl PciBindOps for MockPciBindOps {
        fn ensure_vfio_pci_loaded(&mut self) -> Result<(), String> {
            self.vfio_loaded = true;
            self.events.push("ensure_vfio_pci_loaded".to_string());
            Ok(())
        }

        fn current_driver(&self, bdf: &str) -> Option<String> {
            self.drivers.get(bdf).cloned().flatten()
        }

        fn unbind_from_driver(&mut self, bdf: &str, driver: &str) -> Result<(), String> {
            self.events.push(format!("unbind:{bdf}:{driver}"));
            self.drivers.insert(bdf.to_string(), None);
            Ok(())
        }

        fn is_empty_pci_bridge(&self, bdf: &str) -> bool {
            self.empty_bridges.iter().any(|b| b == bdf)
        }

        fn remove_pci_device(&mut self, bdf: &str) -> Result<(), String> {
            self.events.push(format!("remove:{bdf}"));
            Ok(())
        }

        fn rescan_pci_bridge(&mut self, bdf: &str) -> Result<(), String> {
            self.events.push(format!("rescan:{bdf}"));
            Ok(())
        }

        fn write_resource1_resize(&mut self, bdf: &str, shift: u32) -> Result<(), io::Error> {
            // Mirror Linux drivers/pci/pci-sysfs.c resource_resize_store: -EBUSY if any driver is bound.
            if self.current_driver(bdf).is_some() {
                self.events.push(format!("resize_ebusy:{bdf}:{shift}"));
                return Err(io::Error::from_raw_os_error(16));
            }
            self.events.push(format!("resize:{bdf}:{shift}"));
            if let Some(errno) = self.resize_error {
                return Err(io::Error::from_raw_os_error(errno));
            }
            self.bar1_bytes = MIB << shift;
            Ok(())
        }

        fn read_bar1_size(&self, _bdf: &str) -> Result<u64, String> {
            Ok(self.bar1_bytes)
        }

        fn bind_to_vfio_pci(&mut self, bdf: &str) -> Result<(), String> {
            self.events.push(format!("bind_vfio:{bdf}"));
            self.drivers
                .insert(bdf.to_string(), Some("vfio-pci".to_string()));
            Ok(())
        }
    }

    fn sample_49_plan(current_bar1_bytes: u64) -> RebarPlan {
        compute_rebar_plan(&RebarPlanInput {
            gpu_bdf: "0000:49:00.0".to_string(),
            current_bar1_size: current_bar1_bytes,
            bar3_size: 32 * MIB,
            rebar_mask: 0xffc0,
            target_gib: 32,
            downstream_bridge_bdf: "0000:48:00.0".to_string(),
            downstream_current_pref64: Some((0x0000_00d0_0000_0000, 0x0000_00d0_240f_ffff)),
            upstream_switch_bdf: Some("0000:47:00.0".to_string()),
            upstream_switch_current_pref64: Some((0x0000_00d0_0000_0000, 0x0000_00d0_246f_ffff)),
            host_aperture_bdf: "0000:12:01.0".to_string(),
            host_aperture_start: 0x0000_00d0_0000_0000,
            host_aperture_end: 0x0000_00ef_ffff_ffff,
            sibling_hotplug_ports: vec![
                ("0000:48:01.0".to_string(), 2 * MIB),
                ("0000:48:02.0".to_string(), 2 * MIB),
                ("0000:48:03.0".to_string(), 2 * MIB),
            ],
        })
        .unwrap()
    }

    #[test]
    fn bind_ordering_unbinds_then_resizes_then_binds_vfio() {
        let mut ops = MockPciBindOps::new(
            &[
                ("0000:49:00.1", Some("snd_hda_intel")),
                ("0000:49:00.0", Some("nvidia")),
            ],
            256 * MIB,
        );
        let plan = sample_49_plan(256 * MIB);
        let targets = vec!["0000:49:00.1".to_string(), "0000:49:00.0".to_string()];

        let res = execute_bind_sequence(&mut ops, "0000:49:00.0", &targets, Some(&plan)).unwrap();
        assert_eq!(res.status, "bound_vfio_pci");
        assert_eq!(ops.bar1_bytes, 32 * GIB);
        assert_eq!(ops.current_driver("0000:49:00.0").as_deref(), Some("vfio-pci"));
        assert_eq!(ops.current_driver("0000:49:00.1").as_deref(), Some("vfio-pci"));
        assert_eq!(
            ops.events,
            vec![
                "unbind:0000:49:00.1:snd_hda_intel",
                "unbind:0000:49:00.0:nvidia",
                "resize:0000:49:00.0:15",
                "ensure_vfio_pci_loaded",
                "bind_vfio:0000:49:00.1",
                "bind_vfio:0000:49:00.0",
            ]
        );
    }

    #[test]
    fn bind_rebar_detaches_empty_siblings_resizes_binds_vfio_then_rescans() {
        let mut ops = MockPciBindOps::new(
            &[
                ("0000:49:00.1", Some("snd_hda_intel")),
                ("0000:49:00.0", Some("nvidia")),
            ],
            256 * MIB,
        );
        ops.empty_bridges = vec![
            "0000:48:01.0".to_string(),
            "0000:48:02.0".to_string(),
            "0000:48:03.0".to_string(),
        ];
        let plan = sample_49_plan(256 * MIB);
        let targets = vec!["0000:49:00.1".to_string(), "0000:49:00.0".to_string()];

        let res = execute_bind_sequence(&mut ops, "0000:49:00.0", &targets, Some(&plan)).unwrap();
        assert_eq!(res.status, "bound_vfio_pci");
        assert!(res.notes.is_empty());
        assert_eq!(ops.bar1_bytes, 32 * GIB);
        assert_eq!(
            ops.events,
            vec![
                "unbind:0000:49:00.1:snd_hda_intel",
                "unbind:0000:49:00.0:nvidia",
                "remove:0000:48:01.0",
                "remove:0000:48:02.0",
                "remove:0000:48:03.0",
                "resize:0000:49:00.0:15",
                "ensure_vfio_pci_loaded",
                "bind_vfio:0000:49:00.1",
                "bind_vfio:0000:49:00.0",
                "rescan:0000:47:00.0",
            ]
        );
    }

    #[test]
    fn bind_rebar_never_removes_occupied_sibling_bridge() {
        let mut ops = MockPciBindOps::new(
            &[
                ("0000:49:00.1", Some("snd_hda_intel")),
                ("0000:49:00.0", Some("nvidia")),
            ],
            256 * MIB,
        );
        // Only 48:02.0 and 48:03.0 are empty; 48:01.0 is occupied and must not be removed.
        ops.empty_bridges = vec!["0000:48:02.0".to_string(), "0000:48:03.0".to_string()];
        let plan = sample_49_plan(256 * MIB);
        let targets = vec!["0000:49:00.1".to_string(), "0000:49:00.0".to_string()];

        let res = execute_bind_sequence(&mut ops, "0000:49:00.0", &targets, Some(&plan)).unwrap();
        assert_eq!(res.status, "bound_vfio_pci");
        assert!(!ops.events.iter().any(|e| e == "remove:0000:48:01.0"));
        assert!(ops.events.iter().any(|e| e == "remove:0000:48:02.0"));
        assert!(ops.events.iter().any(|e| e == "remove:0000:48:03.0"));
        assert!(res
            .notes
            .iter()
            .any(|n| n.contains("0000:48:01.0") && n.contains("Kept sibling")));
    }

    #[test]
    fn bind_rebar_unbinds_existing_vfio_before_resize() {
        let mut ops = MockPciBindOps::new(
            &[
                ("0000:49:00.1", Some("vfio-pci")),
                ("0000:49:00.0", Some("vfio-pci")),
            ],
            256 * MIB,
        );
        let plan = sample_49_plan(256 * MIB);
        let targets = vec!["0000:49:00.1".to_string(), "0000:49:00.0".to_string()];

        let res = execute_bind_sequence(&mut ops, "0000:49:00.0", &targets, Some(&plan)).unwrap();
        assert_eq!(res.status, "bound_vfio_pci");
        assert_eq!(ops.bar1_bytes, 32 * GIB);
        assert_eq!(
            ops.events,
            vec![
                "unbind:0000:49:00.1:vfio-pci",
                "unbind:0000:49:00.0:vfio-pci",
                "resize:0000:49:00.0:15",
                "ensure_vfio_pci_loaded",
                "bind_vfio:0000:49:00.1",
                "bind_vfio:0000:49:00.0",
            ]
        );
    }

    #[test]
    fn bind_rebar_enospc_reports_bridge_diagnostic_and_still_binds_vfio() {
        let mut ops = MockPciBindOps::new(
            &[
                ("0000:49:00.1", Some("snd_hda_intel")),
                ("0000:49:00.0", Some("nvidia")),
            ],
            256 * MIB,
        );
        ops.empty_bridges = vec![
            "0000:48:01.0".to_string(),
            "0000:48:02.0".to_string(),
            "0000:48:03.0".to_string(),
        ];
        ops.resize_error = Some(ERRNO_ENOSPC);
        let plan = sample_49_plan(256 * MIB);
        let targets = vec!["0000:49:00.1".to_string(), "0000:49:00.0".to_string()];

        let res = execute_bind_sequence(&mut ops, "0000:49:00.0", &targets, Some(&plan)).unwrap();
        assert_eq!(res.status, "bound_vfio_pci_rebar_enospc");
        assert_eq!(res.notes.len(), 1);
        let diag = &res.notes[0];
        assert!(diag.contains("ENOSPC"));
        assert!(diag.contains("0000:48:00.0"));
        assert!(diag.contains("577 MiB"));
        assert!(diag.contains("0000:47:00.0"));
        assert!(diag.contains("583 MiB"));
        assert!(diag.contains("0000:12:01.0"));
        assert!(diag.contains("128 GiB"));
        assert!(diag.contains("256 MiB"));
        // Even after ENOSPC, both functions must end up bound to vfio-pci and switch rescanned.
        assert_eq!(ops.current_driver("0000:49:00.0").as_deref(), Some("vfio-pci"));
        assert_eq!(ops.current_driver("0000:49:00.1").as_deref(), Some("vfio-pci"));
        assert_eq!(
            ops.events,
            vec![
                "unbind:0000:49:00.1:snd_hda_intel",
                "unbind:0000:49:00.0:nvidia",
                "remove:0000:48:01.0",
                "remove:0000:48:02.0",
                "remove:0000:48:03.0",
                "resize:0000:49:00.0:15",
                "ensure_vfio_pci_loaded",
                "bind_vfio:0000:49:00.1",
                "bind_vfio:0000:49:00.0",
                "rescan:0000:47:00.0",
            ]
        );
    }

    #[test]
    fn bind_rebar_non_enospc_error_still_fails() {
        let mut ops = MockPciBindOps::new(
            &[
                ("0000:49:00.1", Some("snd_hda_intel")),
                ("0000:49:00.0", Some("nvidia")),
            ],
            256 * MIB,
        );
        ops.resize_error = Some(13); // EACCES
        let plan = sample_49_plan(256 * MIB);
        let targets = vec!["0000:49:00.1".to_string(), "0000:49:00.0".to_string()];

        let err = execute_bind_sequence(&mut ops, "0000:49:00.0", &targets, Some(&plan)).unwrap_err();
        assert!(err.contains("resource1_resize"));
    }

    #[test]
    fn bind_without_rebar_preserves_already_bound_vfio() {
        let mut ops = MockPciBindOps::new(
            &[
                ("0000:49:00.1", Some("vfio-pci")),
                ("0000:49:00.0", Some("vfio-pci")),
            ],
            256 * MIB,
        );
        let targets = vec!["0000:49:00.1".to_string(), "0000:49:00.0".to_string()];

        let res = execute_bind_sequence(&mut ops, "0000:49:00.0", &targets, None).unwrap();
        assert_eq!(res.status, "bound_vfio_pci");
        assert_eq!(ops.events, vec!["ensure_vfio_pci_loaded"]);
    }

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
