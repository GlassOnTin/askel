// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

mod boot;
mod efi_boot;
mod json;
mod kvm;
mod nvidia;
mod ops;
mod pi_boot;
mod rebar;
mod sysfs;

use std::env;
use std::path::PathBuf;
use std::process;

use boot::{
    run_boot_install, run_boot_status, run_boot_uninstall, BootInstallOptions, BootInstallReport,
    BootStatusReport, BootUninstallOptions, BootUninstallReport,
};
use efi_boot::{
    run_efi_bootnext, run_efi_receipt, run_efi_stage, run_efi_status, run_efi_uninstall,
    EfiBootNextOptions, EfiStageOptions,
};
use pi_boot::{
    run_pi_boot_install, run_pi_boot_status, run_pi_boot_uninstall, run_pi_kvm_microvm,
    PiBootInstallOptions, PiTrybootMode,
};
use json::JsonValue;
use kvm::{run_kvm_askel, KvmRunOptions, KvmRunReport, DEFAULT_KERNEL_ELF};
use nvidia::{
    merge_tenants, query_compute_apps, query_nvidia_gpus, scan_dev_nvidia_holders, GpuTenant,
    NvidiaGpuStatus,
};
use ops::{
    run_askel_bind, run_askel_release, run_flr_gate, BindOptions, FlrGateOptions, OpReport,
    ReleaseOptions, EXIT_ERROR, EXIT_OK,
};
use rebar::{build_live_rebar_plan, RebarPlan};
use sysfs::{
    discover_gpu_bdfs, format_bytes, read_device_info, read_drm_connectors_by_bdf,
    read_host_kernel_status, PciDeviceInfo,
};

fn usage() {
    eprintln!(
        "askel-host: Horizon 0/1 supervisor CLI (audit, ReBAR planner, vfio-pci/FLR gate, KVM Askel runner)

USAGE:
  askel-host audit [--json]
  askel-host rebar-plan [--bdf <BDF>] [--target-gib <32>] [--json]
  askel-host askel-bind [--bdf <0000:49:00.0>] [--rebar-gib <32>] [--dry-run] [--simulate-idle] [--json]
  askel-host askel-release [--bdf <0000:49:00.0>] [--dry-run] [--json]
  askel-host flr-gate [--bdf <0000:49:00.0>] [--cycles <20>] [--rebar-gib <32>] [--dry-run] [--simulate-idle] [--json]
  askel-host kvm-run [--kernel <ELF>] [--initrd <BUNDLE>] [--mem-mb <MB>] [--machine <q35|microvm>] [--vfio-bdf <0000:49:00.0>] [--require-gpu] [--require-gsp] [--require-v6] [--require-v7] [--require-v31] [--json]
  askel-host boot-status [--root-dir <DIR>] [--json]
  askel-host boot-install --user <USER> --bin <PATH> [--workdir <DIR>] [--model <PATH>] [--gpu] [--extra-kargs <STR>] [--root-dir <DIR>] [--dry-run] [--json]
  askel-host boot-uninstall [--root-dir <DIR>] [--dry-run] [--json]
  askel-host pi-kvm-run --kernel <ASKEL_2712.IMG> [--json]
  askel-host pi-boot-status [--root-dir <DIR>] [--json]
  askel-host pi-boot-install [--pi-mode <appliance|baremetal>] [--user <USER>] [--bin <PATH>] [--gfx-tool <TOOL>] [--gfx-hw <HW_SPEC>] [--kernel <ASKEL_2712.IMG>] [--root-dir <DIR>] [--dry-run] [--json]
  askel-host pi-boot-uninstall [--root-dir <DIR>] [--dry-run] [--json]
  askel-host efi-status [--root-dir <DIR>] [--esp-dir <DIR>] [--json]
  askel-host efi-stage --efi-bin <ASKEL.EFI> [--fw-bundle <BUNDLE>] [--target-bdf <0000:49:00.0>] [--protect-bdf <0000:01:00.0>] [--reset-mode <shutdown|cold|warm>] [--require-gpu] [--require-v31] [--root-dir <DIR>] [--esp-dir <DIR>] [--dry-run] [--json]
  askel-host efi-bootnext [--disk </dev/nvme0n1>] [--part <1>] [--root-dir <DIR>] [--esp-dir <DIR>] [--dry-run] [--json]
  askel-host efi-receipt [--efivar <PATH> | --ovmf-vars <OVMF_VARS.fd>] [--root-dir <DIR>] [--json]
  askel-host efi-uninstall [--root-dir <DIR>] [--esp-dir <DIR>] [--dry-run] [--json]

SAFETY:
  askel-bind and flr-gate enforce a strict pre-flight tenancy check and refuse (exit 2)
  whenever active compute apps, /dev/nvidia* holders, or connected displays occupy the target GPU.
  --simulate-idle is only valid together with --dry-run."
    );
}

fn cmd_audit(as_json: bool) -> Result<i32, String> {
    let kernel = read_host_kernel_status();
    let drm_map = read_drm_connectors_by_bdf();
    let gpu_bdfs = discover_gpu_bdfs();

    let mut devices: Vec<PciDeviceInfo> = Vec::new();
    for bdf in &gpu_bdfs {
        if let Ok(info) = read_device_info(bdf, &drm_map) {
            devices.push(info);
        }
    }

    let nvidia_gpus: Vec<NvidiaGpuStatus> = query_nvidia_gpus().unwrap_or_default();
    let compute_apps: Vec<GpuTenant> = query_compute_apps().unwrap_or_default();
    let mut all_tenants: Vec<GpuTenant> = Vec::new();
    for g in &nvidia_gpus {
        let gpu_compute: Vec<GpuTenant> = compute_apps
            .iter()
            .filter(|t| t.bdf == g.bdf)
            .cloned()
            .collect();
        let gpu_fds = g
            .device_minor
            .map(|m| scan_dev_nvidia_holders(&g.bdf, m))
            .unwrap_or_default();
        all_tenants.extend(merge_tenants(gpu_compute, gpu_fds));
    }

    // Build readiness checks
    let mut findings: Vec<(String, bool, String)> = Vec::new();
    findings.push((
        "kernel_iommu_pt".into(),
        kernel.iommu_pt,
        format!("iommu=pt in /proc/cmdline (kernel {})", kernel.uname_release),
    ));
    findings.push((
        "vfio_pci_available".into(),
        kernel.vfio_pci_available,
        format!(
            "vfio-pci loaded={}, module available={}",
            kernel.vfio_pci_loaded, kernel.vfio_pci_available
        ),
    ));

    for dev in &devices {
        if dev.vendor == "0x10de" {
            let has_flr = dev.reset_methods.iter().any(|m| m == "flr");
            let rebar_32g = dev
                .resource1_resize_mask
                .map(|m| (m & (1u64 << 15)) != 0)
                .unwrap_or(false);
            let bar1_sz = dev.bar1.as_ref().map(|r| r.size()).unwrap_or(0);
            let nv = nvidia_gpus.iter().find(|g| g.bdf == dev.bdf);
            let power_ok = nv.map(|g| g.power_limit_w >= 575.0).unwrap_or(false);
            findings.push((
                format!("gpu_{}_envelope", dev.bdf),
                has_flr && rebar_32g && power_ok,
                format!(
                    "BAR1={}, rebar_32GiB={}, flr={}, power={} W, headless={}",
                    format_bytes(bar1_sz),
                    rebar_32g,
                    has_flr,
                    nv.map(|g| format!("{:.0}", g.power_limit_w))
                        .unwrap_or_else(|| "N/A".into()),
                    dev.connected_displays().is_empty()
                ),
            ));
        }
    }

    // Check Granite Ridge iGPU display isolation empirically
    let igpu = devices.iter().find(|d| d.vendor == "0x1002");
    let display_owners: Vec<String> = devices
        .iter()
        .filter(|d| !d.connected_displays().is_empty())
        .map(|d| {
            let names: Vec<&str> = d
                .connected_displays()
                .into_iter()
                .map(|c| c.name.as_str())
                .collect();
            format!("{} ({})", d.bdf, names.join(", "))
        })
        .collect();
    let igpu_drives_display = igpu
        .map(|d| !d.connected_displays().is_empty())
        .unwrap_or(false);
    findings.push((
        "display_isolation_79_00_0".into(),
        igpu_drives_display,
        if let Some(d) = igpu {
            format!(
                "iGPU {} (driver={}, IOMMU group {}) connected={}; active display owners: [{}]",
                d.bdf,
                d.driver.as_deref().unwrap_or("none"),
                d.iommu_group
                    .map(|g| g.to_string())
                    .unwrap_or_else(|| "none".into()),
                d.connected_displays().len(),
                display_owners.join("; ")
            )
        } else {
            "AMD iGPU not found in sysfs".to_string()
        },
    ));

    if as_json {
        let report = JsonValue::obj(vec![
            ("kernel", kernel.to_json()),
            (
                "pci_gpus",
                JsonValue::Array(devices.iter().map(PciDeviceInfo::to_json).collect()),
            ),
            (
                "nvidia_gpus",
                JsonValue::Array(nvidia_gpus.iter().map(NvidiaGpuStatus::to_json).collect()),
            ),
            (
                "compute_tenants",
                JsonValue::Array(compute_apps.iter().map(GpuTenant::to_json).collect()),
            ),
            (
                "device_tenants",
                JsonValue::Array(all_tenants.iter().map(GpuTenant::to_json).collect()),
            ),
            (
                "readiness_checks",
                JsonValue::Array(
                    findings
                        .iter()
                        .map(|(name, ok, detail)| {
                            JsonValue::obj(vec![
                                ("check", name.clone().into()),
                                ("ok", (*ok).into()),
                                ("detail", detail.clone().into()),
                            ])
                        })
                        .collect(),
                ),
            ),
        ]);
        println!("{}", report.to_pretty_string());
    } else {
        println!("=== Askel Horizon 0 Host Audit ===");
        println!(
            "Kernel: {} | iommu=pt: {} | preempt=full: {} | rcu_nocbs=all: {} | vfio-pci: loaded={} avail={}",
            kernel.uname_release,
            kernel.iommu_pt,
            kernel.preempt_full,
            kernel.rcu_nocbs_all,
            kernel.vfio_pci_loaded,
            kernel.vfio_pci_available
        );
        println!();
        for dev in &devices {
            let nv = nvidia_gpus.iter().find(|g| g.bdf == dev.bdf);
            let tenants: Vec<&GpuTenant> =
                all_tenants.iter().filter(|t| t.bdf == dev.bdf).collect();
            let bar1_str = dev
                .bar1
                .as_ref()
                .map(|r| {
                    format!(
                        "{} (0x{:x}–0x{:x})",
                        format_bytes(r.size()),
                        r.start,
                        r.end
                    )
                })
                .unwrap_or_else(|| "none".into());
            let bar3_str = dev
                .bar3
                .as_ref()
                .map(|r| format_bytes(r.size()))
                .unwrap_or_else(|| "none".into());
            let rebar_str = dev
                .resource1_resize_mask
                .map(|m| format!("0x{m:04x}"))
                .unwrap_or_else(|| "N/A".into());

            println!(
                "PCI {} [{}:{}] driver={} IOMMU={} link={} ×{} (max {} ×{})",
                dev.bdf,
                dev.vendor,
                dev.device,
                dev.driver.as_deref().unwrap_or("none"),
                dev.iommu_group
                    .map(|g| g.to_string())
                    .unwrap_or_else(|| "none".into()),
                dev.current_link_speed.as_deref().unwrap_or("?"),
                dev.current_link_width.unwrap_or(0),
                dev.max_link_speed.as_deref().unwrap_or("?"),
                dev.max_link_width.unwrap_or(0),
            );
            println!(
                "  BAR1: {bar1_str} | BAR3: {bar3_str} | rebar={rebar_str} | reset={:?}",
                dev.reset_methods
            );
            if let Some(g) = nv {
                println!(
                    "  NVIDIA GPU {} ({}, drv {}): power {:.0}/{:.0} W (max {:.0} W) | VRAM {} / {} MiB | display_active={}",
                    g.index,
                    g.name,
                    g.driver_version,
                    g.power_limit_w,
                    g.power_default_limit_w,
                    g.power_max_limit_w,
                    g.memory_used_mib,
                    g.memory_total_mib,
                    g.display_active
                );
            }
            let connected: Vec<&str> = dev
                .connected_displays()
                .into_iter()
                .map(|c| c.name.as_str())
                .collect();
            println!(
                "  Displays: {}",
                if connected.is_empty() {
                    "headless (0 connected)".to_string()
                } else {
                    format!("CONNECTED [{}]", connected.join(", "))
                }
            );
            if !dev.upstream_bridges.is_empty() {
                let chain: Vec<String> = dev
                    .upstream_bridges
                    .iter()
                    .map(|b| {
                        let win = b
                            .pref64_window
                            .as_ref()
                            .map(|w| {
                                format!(
                                    "{} (0x{:x}–0x{:x})",
                                    format_bytes(w.size()),
                                    w.start,
                                    w.end
                                )
                            })
                            .unwrap_or_else(|| "no pref64".into());
                        format!("{}[{}]", b.bdf, win)
                    })
                    .collect();
                println!("  Upstream: {}", chain.join(" -> "));
            }
            if !tenants.is_empty() {
                println!("  Active tenants ({}):", tenants.len());
                for t in tenants {
                    println!(
                        "    PID {:<8} {:>6} MiB  [{}]  {}",
                        t.pid,
                        t.used_memory_mib
                            .map(|m| m.to_string())
                            .unwrap_or_else(|| "?".into()),
                        t.source,
                        t.process_name
                    );
                }
            }
            println!();
        }

        println!("=== Readiness Checks ===");
        for (name, ok, detail) in &findings {
            let tag = if *ok { "PASS" } else { "WARN" };
            println!("  [{tag}] {name}: {detail}");
        }
    }

    Ok(EXIT_OK)
}

fn print_rebar_plan_human(plan: &RebarPlan) {
    println!(
        "=== ReBAR Plan: {} -> {} GiB (shift {}) ===",
        plan.gpu_bdf, plan.target_gib, plan.target_resize_shift
    );
    println!(
        "  Feasible: {} | Current BAR1: {} | Already at target: {} | ReBAR bit supported: {}",
        plan.feasible,
        format_bytes(plan.current_bar1_bytes),
        plan.already_at_target,
        plan.rebar_bit_supported
    );
    println!(
        "  Host aperture ({}): 0x{:016x}–0x{:016x} ({})",
        plan.host_aperture.label,
        plan.host_aperture.start,
        plan.host_aperture.end,
        format_bytes(plan.host_aperture.size())
    );
    if let Some(ref cur_sw) = plan.current_upstream_switch {
        println!(
            "  Current upstream ({}): 0x{:016x}–0x{:016x} ({})",
            cur_sw.label,
            cur_sw.start,
            cur_sw.end,
            format_bytes(cur_sw.size())
        );
    }
    if let Some(ref cur_ds) = plan.current_downstream_bridge {
        println!(
            "  Current downstream ({}): 0x{:016x}–0x{:016x} ({})",
            cur_ds.label,
            cur_ds.start,
            cur_ds.end,
            format_bytes(cur_ds.size())
        );
    }
    println!(
        "  Planned BAR1:      0x{:016x}–0x{:016x} ({}, aligned={})",
        plan.planned_bar1.start,
        plan.planned_bar1.end,
        format_bytes(plan.planned_bar1.size()),
        plan.bar1_naturally_aligned
    );
    println!(
        "  Planned BAR3:      0x{:016x}–0x{:016x} ({}, aligned={})",
        plan.planned_bar3.start,
        plan.planned_bar3.end,
        format_bytes(plan.planned_bar3.size()),
        plan.bar3_naturally_aligned
    );
    println!(
        "  Downstream bridge ({}): 0x{:016x}–0x{:016x} ({})",
        plan.planned_downstream_bridge.label,
        plan.planned_downstream_bridge.start,
        plan.planned_downstream_bridge.end,
        format_bytes(plan.planned_downstream_bridge.size())
    );
    for sib in &plan.planned_sibling_ports {
        println!(
            "  Sibling port ({}):      0x{:016x}–0x{:016x} ({})",
            sib.label,
            sib.start,
            sib.end,
            format_bytes(sib.size())
        );
    }
    if let Some(ref sw) = plan.planned_upstream_switch {
        println!(
            "  Upstream switch ({}):   0x{:016x}–0x{:016x} ({})",
            sw.label,
            sw.start,
            sw.end,
            format_bytes(sw.size())
        );
    }
    println!(
        "  Total required: {} ({:.2}% of host aperture) | Headroom: {} | Non-overlapping: {} | Fits: {}",
        format_bytes(plan.required_total_bytes),
        plan.utilization_pct,
        format_bytes(plan.headroom_bytes),
        plan.non_overlapping,
        plan.fits_host_aperture
    );
    if !plan.reasons.is_empty() {
        println!("  Blockers:");
        for r in &plan.reasons {
            println!("    - {r}");
        }
    }
    println!("  Sysfs sequence:");
    for s in &plan.sysfs_steps {
        println!("    {s}");
    }
    println!();
}

fn cmd_rebar_plan(bdf: Option<String>, target_gib: u64, as_json: bool) -> Result<i32, String> {
    let bdfs = match bdf {
        Some(b) => vec![b],
        None => vec!["0000:49:00.0".to_string(), "0000:19:00.0".to_string()],
    };
    let mut plans = Vec::new();
    for b in bdfs {
        plans.push(build_live_rebar_plan(&b, target_gib)?);
    }
    let all_feasible = plans.iter().all(|p| p.feasible);

    if as_json {
        let doc = JsonValue::obj(vec![
            ("target_gib", target_gib.into()),
            ("all_feasible", all_feasible.into()),
            (
                "plans",
                JsonValue::Array(plans.iter().map(RebarPlan::to_json).collect()),
            ),
        ]);
        println!("{}", doc.to_pretty_string());
    } else {
        for p in &plans {
            print_rebar_plan_human(p);
        }
    }
    Ok(if all_feasible { EXIT_OK } else { EXIT_ERROR })
}

fn print_op_report(report: &OpReport, as_json: bool) {
    if as_json {
        println!("{}", report.to_json().to_pretty_string());
        return;
    }
    println!(
        "=== {} [{}] -> status={} (exit {}) ===",
        report.action, report.bdf, report.status, report.exit_code
    );
    if let Some(ref t) = report.tenancy {
        println!(
            "  Tenancy: driver={} idle={} display_active={} blocking_tenants={}",
            t.current_driver.as_deref().unwrap_or("none"),
            t.is_idle(),
            t.display_active,
            t.blocking_tenants.len()
        );
        for bt in &t.blocking_tenants {
            println!(
                "    BLOCKER PID {:<8} {:>6} MiB  [{}]  {}",
                bt.pid,
                bt.used_memory_mib
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| "?".into()),
                bt.source,
                bt.process_name
            );
        }
    }
    for note in &report.notes {
        println!("  Note: {note}");
    }
    if !report.executed_steps.is_empty() {
        println!("  Executed:");
        for s in &report.executed_steps {
            println!("    - {s}");
        }
    } else if !report.planned_steps.is_empty() {
        println!("  Planned sequence:");
        for s in &report.planned_steps {
            println!("    - {s}");
        }
    }
}

fn print_kvm_report(report: &KvmRunReport, as_json: bool) {
    if as_json {
        println!("{}", report.to_json().to_pretty_string());
        return;
    }
    println!(
        "=== Askel KVM Run [machine={} vfio={}] -> gate_passed={} ===",
        report.machine,
        report.vfio_bdf.as_deref().unwrap_or("none"),
        report.gate_passed
    );
    println!(
        "  Boot-to-banner: {} | Total: {:.2} ms | QEMU exit: {} | Kernel status: {}",
        report
            .boot_to_banner_ms
            .map(|m| format!("{m:.2} ms"))
            .unwrap_or_else(|| "missing".into()),
        report.total_ms,
        report.qemu_exit_code,
        report.kernel_status.as_deref().unwrap_or("unknown")
    );
    if !report.traps.is_empty() {
        println!("  Traps captured ({}):", report.traps.len());
        for t in &report.traps {
            println!(
                "    vec={:<2} {:<3} err={} cr2={} rip={} rsp={} recovered={}",
                t.vector, t.name, t.error_code, t.cr2, t.rip, t.rsp, t.recovered
            );
        }
    }
    if let Some(ref g) = report.gb202 {
        println!(
            "  GB202 BAR0 MMIO: bdf={} bar0={} NV_PMC_BOOT_0={} NV_PMC_BOOT_42={} (chip_id={} arch={} impl={} rev={}.{})",
            g.bdf,
            g.bar0_phys,
            g.nv_pmc_boot_0,
            g.nv_pmc_boot_42,
            g.chip_id,
            g.arch,
            g.imp,
            g.major_rev,
            g.minor_rev
        );
    }
    println!("  Raw JSON events ({}):", report.raw_json_events.len());
    for ev in &report.raw_json_events {
        println!("    {ev}");
    }
    println!("  Gate checks:");
    for (name, ok, detail) in &report.gate_checks {
        let tag = if *ok { "PASS" } else { "FAIL" };
        println!("    [{tag}] {name}: {detail}");
    }
    for raw in &report.raw_json_events {
        if raw.contains("\"event\":\"gb202_regs\"")
            || raw.contains("\"event\":\"gb202_gsp_boot\"")
            || raw.contains("\"event\":\"gb202_stage_d_v31\"")
            || raw.contains("\"event\":\"fw_bundle\"")
        {
            println!("  Telemetry: {raw}");
        }
    }
}

fn print_boot_status(r: &BootStatusReport, as_json: bool) {
    if as_json {
        println!("{}", r.to_json().to_pretty_string());
        return;
    }
    println!(
        "=== Askel Route A Boot Status (root={}) ===",
        r.root_dir
    );
    println!(
        "  installed:    {} (target={}, service={}, grub={}, wants_link={})",
        r.fully_installed,
        r.target_installed,
        r.service_installed,
        r.grub_installed,
        r.wants_symlink_present
    );
    println!(
        "  validators:   systemd-analyze={}, grub-script-check={}, update-grub={}",
        r.systemd_analyze_available, r.grub_script_check_available, r.update_grub_available
    );
    if let Some(ref hb) = r.host_boot {
        println!(
            "  host kernel:  {} (separate_boot={}, fs_mod={}, boot_uuid={})",
            hb.kernel_release, hb.separate_boot, hb.boot_fs_module, hb.boot_uuid
        );
        println!(
            "  grub paths:   linux={} | initrd={}",
            hb.grub_linux_path, hb.grub_initrd_path
        );
    } else if let Some(ref err) = r.host_boot_error {
        println!("  host kernel:  unavailable ({err})");
    }
}

fn print_boot_install(r: &BootInstallReport, as_json: bool) {
    if as_json {
        println!("{}", r.to_json().to_pretty_string());
        return;
    }
    let mode = if r.dry_run { "DRY-RUN" } else { "INSTALLED" };
    println!(
        "=== Askel Route A Boot Install [{mode}] (root={}, user={}) ===",
        r.root_dir, r.user
    );
    println!(
        "  validation:   systemd-analyze={} ({}) | grub-script-check={} ({})",
        r.validation.systemd_analyze_ok,
        r.validation.systemd_analyze_detail,
        r.validation.grub_script_check_ok,
        r.validation.grub_script_check_detail
    );
    println!("  target:       {}", r.artifacts.target_path.display());
    println!("  service:      {}", r.artifacts.service_path.display());
    println!("  grub:         {}", r.artifacts.grub_path.display());
    println!(
        "  actions:      wrote_files={}, daemon_reload={}, update_grub={}",
        r.wrote_files, r.ran_daemon_reload, r.ran_update_grub
    );
    if r.dry_run {
        println!("\n--- {} ---\n{}", r.artifacts.target_path.display(), r.artifacts.target_content);
        println!("--- {} ---\n{}", r.artifacts.service_path.display(), r.artifacts.service_content);
        println!("--- {} ---\n{}", r.artifacts.grub_path.display(), r.artifacts.grub_script_content);
    }
}

fn print_boot_uninstall(r: &BootUninstallReport, as_json: bool) {
    if as_json {
        println!("{}", r.to_json().to_pretty_string());
        return;
    }
    let mode = if r.dry_run { "DRY-RUN" } else { "UNINSTALLED" };
    println!(
        "=== Askel Route A Boot Uninstall [{mode}] (root={}) ===",
        r.root_dir
    );
    println!(
        "  removed ({}):  {:?}",
        r.removed_files.len(),
        r.removed_files
    );
    println!(
        "  actions:      daemon_reload={}, update_grub={}, zero_residue={}",
        r.ran_daemon_reload, r.ran_update_grub, r.zero_residue
    );
}

fn parse_flag_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn run() -> Result<i32, String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        return Ok(EXIT_ERROR);
    }

    let subcmd = args[1].as_str();
    let rest = &args[2..];

    let mut as_json = false;
    let mut bdf: Option<String> = None;
    let mut target_gib: u64 = 32;
    let mut rebar_gib: Option<u64> = None;
    let mut cycles: u32 = 20;
    let mut dry_run = false;
    let mut simulate_idle = false;
    let mut kernel_path: Option<PathBuf> = None;
    let mut initrd_path: Option<PathBuf> = None;
    let mut mem_mb: Option<u32> = None;
    let mut machine = "q35".to_string();
    let mut vfio_bdf: Option<String> = None;
    let mut require_gpu = false;
    let mut require_gsp = false;
    let mut require_v6 = false;
    let mut require_v7 = false;
    let mut require_v31 = false;
    let mut boot_user: Option<String> = None;
    let mut boot_bin: Option<PathBuf> = None;
    let mut boot_workdir: Option<PathBuf> = None;
    let mut boot_model: Option<PathBuf> = None;
    let mut boot_gpu = false;
    let mut boot_extra_kargs: Option<String> = None;
    let mut pi_mode = PiTrybootMode::Appliance;
    let mut pi_gfx_tool: Option<String> = None;
    let mut pi_gfx_hw: Option<String> = None;
    let mut root_dir = PathBuf::from("/");
    let mut esp_dir: Option<PathBuf> = None;
    let mut efi_bin: Option<PathBuf> = None;
    let mut fw_bundle: Option<PathBuf> = None;
    let mut target_bdf: Option<String> = None;
    let mut protect_bdf: Option<String> = None;
    let mut reset_mode = "shutdown".to_string();
    let mut efi_disk = "/dev/nvme0n1".to_string();
    let mut efi_part: u32 = 1;
    let mut efivar_path: Option<PathBuf> = None;
    let mut ovmf_vars_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--json" => as_json = true,
            "--dry-run" => dry_run = true,
            "--simulate-idle" => simulate_idle = true,
            "--gpu" => boot_gpu = true,
            "--require-gpu" => require_gpu = true,
            "--require-gsp" => require_gsp = true,
            "--require-v6" => {
                require_v6 = true;
                require_gsp = true;
            }
            "--require-v7" => {
                require_v7 = true;
                require_v6 = true;
                require_gsp = true;
            }
            "--require-v31" => {
                require_v31 = true;
                require_v7 = true;
                require_v6 = true;
                require_gsp = true;
            }
            "--bdf" => bdf = Some(parse_flag_value(rest, &mut i, "--bdf")?),
            "--kernel" => kernel_path = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--kernel")?)),
            "--initrd" => initrd_path = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--initrd")?)),
            "--mem-mb" => {
                let v = parse_flag_value(rest, &mut i, "--mem-mb")?;
                mem_mb = Some(v.parse().map_err(|_| format!("invalid --mem-mb '{v}'"))?);
            }
            "--machine" => machine = parse_flag_value(rest, &mut i, "--machine")?,
            "--vfio-bdf" => vfio_bdf = Some(parse_flag_value(rest, &mut i, "--vfio-bdf")?),
            "--target-gib" => {
                let v = parse_flag_value(rest, &mut i, "--target-gib")?;
                target_gib = v
                    .parse()
                    .map_err(|_| format!("invalid --target-gib '{v}'"))?;
            }
            "--rebar-gib" => {
                let v = parse_flag_value(rest, &mut i, "--rebar-gib")?;
                rebar_gib = Some(
                    v.parse()
                        .map_err(|_| format!("invalid --rebar-gib '{v}'"))?,
                );
            }
            "--cycles" => {
                let v = parse_flag_value(rest, &mut i, "--cycles")?;
                cycles = v
                    .parse()
                    .map_err(|_| format!("invalid --cycles '{v}'"))?;
            }
            "--user" => boot_user = Some(parse_flag_value(rest, &mut i, "--user")?),
            "--bin" => boot_bin = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--bin")?)),
            "--workdir" => {
                boot_workdir = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--workdir")?))
            }
            "--model" => {
                boot_model = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--model")?))
            }
            "--extra-kargs" => {
                boot_extra_kargs = Some(parse_flag_value(rest, &mut i, "--extra-kargs")?)
            }
            "--pi-mode" => {
                pi_mode = PiTrybootMode::parse(&parse_flag_value(rest, &mut i, "--pi-mode")?)?
            }
            "--gfx-tool" => {
                pi_gfx_tool = Some(parse_flag_value(rest, &mut i, "--gfx-tool")?)
            }
            "--gfx-hw" => {
                pi_gfx_hw = Some(parse_flag_value(rest, &mut i, "--gfx-hw")?)
            }
            "--root-dir" => {
                root_dir = PathBuf::from(parse_flag_value(rest, &mut i, "--root-dir")?)
            }
            "--esp-dir" => {
                esp_dir = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--esp-dir")?))
            }
            "--efi-bin" => {
                efi_bin = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--efi-bin")?))
            }
            "--fw-bundle" => {
                fw_bundle = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--fw-bundle")?))
            }
            "--target-bdf" => {
                target_bdf = Some(parse_flag_value(rest, &mut i, "--target-bdf")?)
            }
            "--protect-bdf" => {
                protect_bdf = Some(parse_flag_value(rest, &mut i, "--protect-bdf")?)
            }
            "--reset-mode" => {
                reset_mode = parse_flag_value(rest, &mut i, "--reset-mode")?
            }
            "--disk" => {
                efi_disk = parse_flag_value(rest, &mut i, "--disk")?
            }
            "--part" => {
                let v = parse_flag_value(rest, &mut i, "--part")?;
                efi_part = v.parse().map_err(|_| format!("invalid --part '{v}'"))?;
            }
            "--efivar" => {
                efivar_path = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--efivar")?))
            }
            "--ovmf-vars" => {
                ovmf_vars_path = Some(PathBuf::from(parse_flag_value(rest, &mut i, "--ovmf-vars")?))
            }
            "-h" | "--help" => {
                usage();
                return Ok(EXIT_OK);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    match subcmd {
        "audit" => cmd_audit(as_json),
        "rebar-plan" => cmd_rebar_plan(bdf, target_gib, as_json),
        "askel-bind" => {
            let report = run_askel_bind(&BindOptions {
                bdf: bdf.unwrap_or_else(|| "0000:49:00.0".to_string()),
                rebar_gib,
                dry_run,
                simulate_idle,
            })?;
            print_op_report(&report, as_json);
            Ok(report.exit_code)
        }
        "askel-release" => {
            let report = run_askel_release(&ReleaseOptions {
                bdf: bdf.unwrap_or_else(|| "0000:49:00.0".to_string()),
                dry_run,
            })?;
            print_op_report(&report, as_json);
            Ok(report.exit_code)
        }
        "flr-gate" => {
            let report = run_flr_gate(&FlrGateOptions {
                bdf: bdf.unwrap_or_else(|| "0000:49:00.0".to_string()),
                cycles,
                rebar_gib,
                dry_run,
                simulate_idle,
            })?;
            print_op_report(&report, as_json);
            Ok(report.exit_code)
        }
        "kvm-run" => {
            let default_mem = if initrd_path.is_some() { 512 } else { 256 };
            let report = run_kvm_askel(&KvmRunOptions {
                kernel: kernel_path.unwrap_or_else(|| PathBuf::from(DEFAULT_KERNEL_ELF)),
                initrd: initrd_path,
                machine,
                vfio_bdf,
                require_gpu,
                require_gsp,
                require_v6,
                require_v7,
                require_v31,
                mem_mb: mem_mb.unwrap_or(default_mem),
            })?;
            print_kvm_report(&report, as_json);
            Ok(if report.gate_passed { EXIT_OK } else { EXIT_ERROR })
        }
        "boot-status" => {
            let report = run_boot_status(&root_dir);
            print_boot_status(&report, as_json);
            Ok(EXIT_OK)
        }
        "boot-install" => {
            let user = boot_user.ok_or_else(|| {
                "missing required --user <USER> (must be a non-root username)".to_string()
            })?;
            let bin = boot_bin.ok_or_else(|| {
                "missing required --bin <PATH> (path to compiled askel binary)".to_string()
            })?;
            let report = run_boot_install(&BootInstallOptions {
                user,
                bin,
                workdir: boot_workdir,
                model: boot_model,
                gpu: boot_gpu,
                extra_kargs: boot_extra_kargs,
                root_dir,
                dry_run,
            })?;
            print_boot_install(&report, as_json);
            Ok(EXIT_OK)
        }
        "boot-uninstall" => {
            let report = run_boot_uninstall(&BootUninstallOptions { root_dir, dry_run })?;
            print_boot_uninstall(&report, as_json);
            Ok(if report.zero_residue { EXIT_OK } else { EXIT_ERROR })
        }
        "pi-kvm-run" => {
            let kimg = kernel_path
                .ok_or_else(|| "missing required --kernel <PATH_TO_ASKEL_2712.IMG>".to_string())?;
            let report = run_pi_kvm_microvm(&kimg)?;
            if as_json {
                println!("{}", report.to_json().to_pretty_string());
            } else {
                for line in &report.serial_lines {
                    println!("  {line}");
                }
                println!(
                    "pi-kvm-run: gate_passed={} traps_caught={}/2 sdot_bit_exact={} fb_glyphs={} fb_pixels={} elapsed={}ms",
                    report.gate_passed,
                    report.traps_caught,
                    report.sdot_bit_exact,
                    report.fb_glyphs,
                    report.fb_nonzero_pixels,
                    report.elapsed_ms
                );
            }
            Ok(if report.gate_passed { EXIT_OK } else { EXIT_ERROR })
        }
        "pi-boot-status" => {
            let report = run_pi_boot_status(&root_dir);
            println!("{}", report.to_json().to_pretty_string());
            Ok(EXIT_OK)
        }
        "pi-boot-install" => {
            let report = run_pi_boot_install(&PiBootInstallOptions {
                mode: pi_mode,
                user: boot_user,
                bin: boot_bin,
                workdir: boot_workdir,
                model: boot_model,
                gfx_tool: pi_gfx_tool,
                gfx_hw: pi_gfx_hw,
                kernel_img: kernel_path,
                root_dir,
                dry_run,
            })?;
            println!("{}", report.to_json().to_pretty_string());
            Ok(EXIT_OK)
        }
        "pi-boot-uninstall" => {
            let report = run_pi_boot_uninstall(&root_dir, dry_run)?;
            println!("{}", report.to_json().to_pretty_string());
            Ok(if report.zero_residue { EXIT_OK } else { EXIT_ERROR })
        }
        "efi-status" => {
            let report = run_efi_status(&root_dir, esp_dir.as_deref());
            println!("{}", report.to_json().to_pretty_string());
            Ok(EXIT_OK)
        }
        "efi-stage" => {
            let bin = efi_bin
                .ok_or_else(|| "missing required --efi-bin <PATH_TO_ASKEL.EFI>".to_string())?;
            let report = run_efi_stage(&EfiStageOptions {
                root_dir,
                esp_dir,
                efi_bin: bin,
                fw_bundle,
                target_bdf,
                protect_bdf,
                reset_mode,
                require_gpu,
                require_v31,
                dry_run,
            })?;
            println!("{}", report.to_json().to_pretty_string());
            Ok(if report.host_loaders_untouched {
                EXIT_OK
            } else {
                EXIT_ERROR
            })
        }
        "efi-bootnext" => {
            let report = run_efi_bootnext(&EfiBootNextOptions {
                root_dir,
                esp_dir,
                disk: efi_disk,
                part: efi_part,
                dry_run,
            })?;
            println!("{}", report.to_json().to_pretty_string());
            Ok(if report.preflight_ok {
                EXIT_OK
            } else {
                EXIT_ERROR
            })
        }
        "efi-receipt" => {
            let report = run_efi_receipt(&root_dir, efivar_path.as_deref(), ovmf_vars_path.as_deref())?;
            println!("{}", report.to_json().to_pretty_string());
            Ok(if report.gate_b1_1_passed {
                EXIT_OK
            } else {
                EXIT_ERROR
            })
        }
        "efi-uninstall" => {
            let report = run_efi_uninstall(&root_dir, esp_dir.as_deref(), dry_run)?;
            println!("{}", report.to_json().to_pretty_string());
            Ok(if report.zero_residue && report.host_loaders_untouched {
                EXIT_OK
            } else {
                EXIT_ERROR
            })
        }
        "-h" | "--help" | "help" => {
            usage();
            Ok(EXIT_OK)
        }
        other => Err(format!("unknown subcommand '{other}'")),
    }
}

fn main() {
    match run() {
        Ok(code) => process::exit(code),
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(EXIT_ERROR);
        }
    }
}
