// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin

//! Shared QEMU/OVMF verification for the V67 regression gate, the V68 evidence
//! runs, the V70 bounded post-ExitBootServices reset gate, and the V71 B1.2
//! GB202 runs (QEMU OVMF + vfio-attached RTX 5090).
//!
//! The serial log and persisted receipt are authoritative. Screenshots are supporting
//! observations, not a claim of deterministic VM photography or record/replay.

use std::path::PathBuf;

#[derive(Debug, Default)]
pub struct V68Options {
    pub artifact_dir: Option<PathBuf>,
    pub efi_bin: Option<PathBuf>,
    pub force_tcg: bool,
    pub gdb_port: Option<u16>,
    pub timeout_seconds: Option<u64>,
}

/// Fault injected into the staged `boot.cfg` by a V70 fault-reboot scenario
/// (`fault=panic` / `fault=trap`, parsed by ASKEL.EFI's `BootConfig`; the
/// host-written cfg carries no `fault` key, so completion behavior is
/// unchanged).
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum V70Fault {
    Panic,
    Trap,
}

impl V70Fault {
    /// Value written to the `fault=` key of the staged `boot.cfg`.
    pub fn boot_cfg_value(self) -> &'static str {
        match self {
            V70Fault::Panic => "panic",
            V70Fault::Trap => "trap",
        }
    }

    /// Serial marker proving the injected fault fired before the
    /// bounded-reset ladder took over. The panic handler emits
    /// `{"event":"efi_panic","status":"fatal"}`; an unrecovered trap
    /// dispatch logs `"recovered":false` (recovered self-test traps log
    /// `"recovered":true` and never reach the ladder).
    pub fn fault_marker(self) -> &'static str {
        match self {
            V70Fault::Panic => "{\"event\":\"efi_panic\"",
            V70Fault::Trap => "\"recovered\":false",
        }
    }
}

/// V70 scenario-loop options. `completion_runs` normal-completion scenarios
/// plus `fault_runs` panic and `fault_runs` trap fault-reboot scenarios
/// (default 1 + 3 + 3 = 7 QEMU boots); both counts cannot be 0.
#[derive(Debug)]
pub struct V70Options {
    pub artifact_dir: Option<PathBuf>,
    pub efi_bin: Option<PathBuf>,
    pub force_tcg: bool,
    pub timeout_seconds: Option<u64>,
    pub completion_runs: u32,
    pub fault_runs: u32,
}

impl Default for V70Options {
    fn default() -> Self {
        Self {
            artifact_dir: None,
            efi_bin: None,
            force_tcg: false,
            timeout_seconds: None,
            completion_runs: 1,
            fault_runs: 3,
        }
    }
}

/// V71 B1.2 scenario-loop options: `runs` consecutive cold boots of
/// ASKEL.EFI under QEMU OVMF with the vfio-bound RTX 5090 attached. vfio
/// passthrough requires KVM; there is no TCG fallback (the gate refuses
/// `--tcg`-style acceleration for vfio). The harness never binds or
/// unbinds host devices: binding is the operator's explicit
/// `askel-host askel-bind` step (same division of labor as `kvm-run`/V31).
#[derive(Debug)]
pub struct V71Options {
    pub artifact_dir: Option<PathBuf>,
    pub efi_bin: Option<PathBuf>,
    /// The real firmware bundle (GSP-RM + qwen4 cubin). Staged byte-exactly
    /// in place of the synthetic 8192-byte probe bundle; its SHA-256 is
    /// recorded in the run evidence.
    pub fw_bundle: PathBuf,
    /// Host BDF attached via `-device vfio-pci,host=<bdf>,rombar=0`.
    /// Default `0000:49:00.0`, the established V31/VFIO target.
    pub vfio_bdf: String,
    pub timeout_seconds: Option<u64>,
    pub runs: u32,
}

impl Default for V71Options {
    fn default() -> Self {
        Self {
            artifact_dir: None,
            efi_bin: None,
            // Empty sentinel: `run_v71` rejects it; `--fw-bundle` is required.
            fw_bundle: PathBuf::new(),
            vfio_bdf: "0000:49:00.0".to_string(),
            timeout_seconds: None,
            runs: 3,
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs;
    use std::fs::File;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::os::unix::net::UnixStream;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Output, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use askel_runtime::sha256::{digest_to_hex, sha256_bytes, Sha256};
    use askel_serve::wasm_ui_server::parse_ppm_p6;
    use serde_json::{json, Map, Value};

    use super::{V68Options, V70Fault, V70Options, V71Options};

    const HOST_BOOT_CANARY: &[u8] = b"HOST_DEFAULT_BOOTX64_DO_NOT_TOUCH";
    const HOST_GRUB_CANARY: &[u8] = b"HOST_UBUNTU_GRUBX64_DO_NOT_TOUCH";
    const MANIFEST_SCHEMA: &str = "askel.efi.run.v1";
    const SCOPE: &str = "QEMU/OVMF emulator only";

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum Frontend {
        V67,
        V68,
        V70,
        V71,
    }

    fn frontend_label(frontend: Frontend) -> &'static str {
        match frontend {
            Frontend::V67 => "V67",
            Frontend::V68 => "V68",
            Frontend::V70 => "V70",
            Frontend::V71 => "V71",
        }
    }

    struct Config {
        frontend: Frontend,
        require_ovmf: bool,
        artifact_dir: Option<PathBuf>,
        efi_bin: Option<PathBuf>,
        force_tcg: bool,
        gdb_port: Option<u16>,
        timeout_override: Option<u64>,
        /// V70 only: `Some` for a fault-reboot scenario, `None` for the
        /// normal-completion scenario (and for V67/V68).
        fault: Option<V70Fault>,
        /// V70 only: pre-created per-scenario evidence directory. `run_v70`
        /// owns the scenario loop and directory allocation; V67/V68 always
        /// pass `None` and use `prepare_run_dir`.
        scenario_dir: Option<PathBuf>,
        /// V71 only: host BDF attached via vfio-pci. `None` for V67/V68/V70
        /// keeps their QEMU argv byte-identical to the pre-V71 builder.
        vfio_bdf: Option<String>,
        /// V71 only: the real firmware bundle staged byte-exactly in place
        /// of the synthetic 8192-byte probe bundle.
        fw_bundle: Option<PathBuf>,
    }

    struct Evidence {
        run_id: String,
        started: SystemTime,
        started_instant: Instant,
        argv: Vec<String>,
        cwd: PathBuf,
        checks: Vec<Value>,
        inputs: Map<String, Value>,
        versions: Value,
        git_commit: String,
        git_dirty: bool,
        acceleration: Value,
        timeout_seconds: Option<u64>,
        gdb: Value,
        finalized: bool,
    }

    struct RunContext {
        frontend: Frontend,
        root: PathBuf,
        work_dir: PathBuf,
        retain: bool,
        require_ovmf: bool,
        external_efi: Option<PathBuf>,
        force_tcg: bool,
        gdb_port: Option<u16>,
        timeout_override: Option<u64>,
        fault: Option<V70Fault>,
        vfio_bdf: Option<String>,
        fw_bundle: Option<PathBuf>,
        gate: String,
        evidence: Option<Evidence>,
    }

    struct Tools {
        ovmf_pair: Option<(PathBuf, PathBuf)>,
        qemu: Option<PathBuf>,
        mkfs_vfat: Option<PathBuf>,
        mmd: Option<PathBuf>,
        mcopy: Option<PathBuf>,
        kvm_available: bool,
    }

    impl Tools {
        fn ovmf_ready(&self) -> bool {
            self.ovmf_pair.is_some()
                && self.qemu.is_some()
                && self.mkfs_vfat.is_some()
                && self.mmd.is_some()
                && self.mcopy.is_some()
        }
    }

    struct PreparedEfi {
        path: PathBuf,
        bytes: usize,
        sha256: String,
        sections: u16,
        subsystem: u16,
        entry_rva: u32,
        build_seconds: f64,
    }

    struct BootSuccess {
        vars_fd: PathBuf,
        serial_log: PathBuf,
        final_ppm: PathBuf,
        elapsed_seconds: f64,
        used_kvm: bool,
    }

    struct ValidatedBoot {
        elapsed_seconds: f64,
        used_kvm: bool,
        gop_width: u32,
        gop_height: u32,
        emerald_pixels: usize,
        receipt: Value,
    }

    static TERMINATION_REQUESTED: AtomicBool = AtomicBool::new(false);

    extern "C" fn record_termination_signal(_signal: i32) {
        TERMINATION_REQUESTED.store(true, Ordering::SeqCst);
    }

    unsafe extern "C" {
        fn signal(signal: i32, handler: extern "C" fn(i32)) -> usize;
    }

    fn install_termination_handlers() {
        unsafe {
            signal(2, record_termination_signal);
            signal(15, record_termination_signal);
        }
    }

    fn termination_requested() -> bool {
        TERMINATION_REQUESTED.load(Ordering::SeqCst)
    }

    fn termination_checkpoint() -> Result<(), String> {
        if termination_requested() {
            Err("termination signal received; cleaning up the run".into())
        } else {
            Ok(())
        }
    }

    struct RunSummary;

    pub fn run_v67(require_ovmf: bool) -> Result<(), String> {
        run(Config {
            frontend: Frontend::V67,
            require_ovmf,
            artifact_dir: None,
            efi_bin: None,
            force_tcg: true,
            gdb_port: None,
            timeout_override: None,
            fault: None,
            scenario_dir: None,
            vfio_bdf: None,
            fw_bundle: None,
        })
        .map(|_| ())
    }

    pub fn run_v68(options: V68Options) -> Result<(), String> {
        if let Some(seconds) = options.timeout_seconds {
            if !(1..=3600).contains(&seconds) {
                return Err("--timeout must be between 1 and 3600 seconds".into());
            }
        }
        run(Config {
            frontend: Frontend::V68,
            require_ovmf: true,
            artifact_dir: options.artifact_dir,
            efi_bin: options.efi_bin,
            force_tcg: options.force_tcg,
            gdb_port: options.gdb_port,
            timeout_override: options.timeout_seconds,
            fault: None,
            scenario_dir: None,
            vfio_bdf: None,
            fw_bundle: None,
        })
        .map(|_| ())
    }

    /// V70 gate entry: runs the scenario loop (completion + panic + trap
    /// fault-reboot scenarios), one `run` per scenario, fail-fast. Each
    /// scenario retains its own evidence directory; the first scenario
    /// error aborts the loop and is returned as-is.
    pub fn run_v70(options: V70Options) -> Result<(), String> {
        if let Some(seconds) = options.timeout_seconds {
            if !(1..=3600).contains(&seconds) {
                return Err("--timeout must be between 1 and 3600 seconds".into());
            }
        }
        if options.completion_runs == 0 && options.fault_runs == 0 {
            return Err(
                "--completion-runs and --fault-runs cannot both be 0; the gate needs at least one scenario"
                    .into(),
            );
        }
        let root = repo_root()?;
        let parent = match options.artifact_dir.as_ref() {
            Some(requested) => {
                let absolute = if requested.is_absolute() {
                    requested.clone()
                } else {
                    env::current_dir().map_err(|e| e.to_string())?.join(requested)
                };
                ensure_new_or_empty_dir(&absolute)?;
                absolute
            }
            None => {
                let parent = root.join("target/efi-runs");
                fs::create_dir_all(&parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
                parent
            }
        };
        let nanos = unique_nanos()?;
        let pid = std::process::id();
        let mut scenario_dirs: Vec<PathBuf> = Vec::new();
        let mut completed = 0usize;
        let mut panicked = 0usize;
        let mut trapped = 0usize;
        for index in 0..options.completion_runs {
            let dir =
                allocate_scenario_dir(&parent, "v70", &format!("completion-{index}"), nanos, pid)?;
            run(Config {
                frontend: Frontend::V70,
                require_ovmf: true,
                artifact_dir: None,
                efi_bin: options.efi_bin.clone(),
                force_tcg: options.force_tcg,
                gdb_port: None,
                timeout_override: options.timeout_seconds,
                fault: None,
                scenario_dir: Some(dir.clone()),
                vfio_bdf: None,
                fw_bundle: None,
            })?;
            scenario_dirs.push(dir);
            completed += 1;
        }
        for (label, fault) in [("panic", V70Fault::Panic), ("trap", V70Fault::Trap)] {
            for index in 0..options.fault_runs {
                let dir =
                    allocate_scenario_dir(&parent, "v70", &format!("{label}-{index}"), nanos, pid)?;
                run(Config {
                    frontend: Frontend::V70,
                    require_ovmf: true,
                    artifact_dir: None,
                    efi_bin: options.efi_bin.clone(),
                    force_tcg: options.force_tcg,
                    gdb_port: None,
                    timeout_override: options.timeout_seconds,
                    fault: Some(fault),
                    scenario_dir: Some(dir.clone()),
                    vfio_bdf: None,
                    fw_bundle: None,
                })?;
                scenario_dirs.push(dir);
                if fault == V70Fault::Panic {
                    panicked += 1;
                } else {
                    trapped += 1;
                }
            }
        }
        println!(
            "=== V70 PASS ({} completion + {} panic + {} trap bounded-reset scenarios; evidence under {}) ===",
            completed,
            panicked,
            trapped,
            parent.display()
        );
        for dir in &scenario_dirs {
            println!("  scenario evidence: {}", dir.display());
        }
        Ok(())
    }

    fn allocate_scenario_dir(
        parent: &Path,
        prefix: &str,
        label: &str,
        nanos: u128,
        pid: u32,
    ) -> Result<PathBuf, String> {
        for attempt in 0..100u32 {
            let run_id = if attempt == 0 {
                format!("{prefix}-{label}-{nanos}-{pid}")
            } else {
                format!("{prefix}-{label}-{nanos}-{pid}-{attempt}")
            };
            let candidate = parent.join(&run_id);
            match fs::create_dir(&candidate) {
                Ok(()) => return Ok(candidate),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => {
                    return Err(format!("create {}: {error}", candidate.display()))
                }
            }
        }
        Err(format!(
            "could not allocate a unique {prefix} scenario directory for {label}"
        ))
    }

    /// V71 gate entry: the B1.2 consecutive-boot loop, one `run` per boot,
    /// fail-fast. Each boot retains its own evidence directory. The hardware
    /// preflight (sysfs driver state, memlock limit, AER baseline, VRAM)
    /// lives in the `askel-v71-verify` frontend, which refuses cleanly
    /// before ever calling this; `run_v71` re-validates its own options.
    pub fn run_v71(options: V71Options) -> Result<(), String> {
        if let Some(seconds) = options.timeout_seconds {
            if !(1..=3600).contains(&seconds) {
                return Err("--timeout must be between 1 and 3600 seconds".into());
            }
        }
        if options.runs == 0 || options.runs > 100 {
            return Err("--runs must be between 1 and 100".into());
        }
        if options.fw_bundle.as_os_str().is_empty() {
            return Err(
                "--fw-bundle is required: B1.2 needs the real firmware bundle, not the synthetic probe"
                    .into(),
            );
        }
        if !options.fw_bundle.is_file() {
            return Err(format!(
                "firmware bundle {} is not a file",
                options.fw_bundle.display()
            ));
        }
        let root = repo_root()?;
        let parent = match options.artifact_dir.as_ref() {
            Some(requested) => {
                let absolute = if requested.is_absolute() {
                    requested.clone()
                } else {
                    env::current_dir().map_err(|e| e.to_string())?.join(requested)
                };
                ensure_new_or_empty_dir(&absolute)?;
                absolute
            }
            None => {
                let parent = root.join("target/efi-runs");
                fs::create_dir_all(&parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
                parent
            }
        };
        let nanos = unique_nanos()?;
        let pid = std::process::id();
        // A real GSP-RM cold boot plus V6/V7/V31 kernel validation under
        // emulation is far slower than the synthetic-probe path; 300 s is a
        // generous bound, not a measurement. The live window records actuals
        // and the default can be tightened in V71.md.
        let timeout_override = options.timeout_seconds.or(Some(300));
        let mut scenario_dirs: Vec<PathBuf> = Vec::new();
        for index in 0..options.runs {
            let dir =
                allocate_scenario_dir(&parent, "v71", &format!("run-{index}"), nanos, pid)?;
            run(Config {
                frontend: Frontend::V71,
                require_ovmf: true,
                artifact_dir: None,
                efi_bin: options.efi_bin.clone(),
                force_tcg: false,
                gdb_port: None,
                timeout_override,
                fault: None,
                scenario_dir: Some(dir.clone()),
                vfio_bdf: Some(options.vfio_bdf.clone()),
                fw_bundle: Some(options.fw_bundle.clone()),
            })?;
            scenario_dirs.push(dir);
        }
        println!(
            "=== V71 PASS ({} consecutive OVMF+vfio GB202 boots; evidence under {}) ===",
            scenario_dirs.len(),
            parent.display()
        );
        for dir in &scenario_dirs {
            println!("  scenario evidence: {}", dir.display());
        }
        Ok(())
    }

    fn ensure_new_or_empty_dir(absolute: &Path) -> Result<(), String> {
        match fs::symlink_metadata(absolute) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() || !metadata.is_dir() {
                    return Err(format!(
                        "explicit artifact directory {} is not a real directory",
                        absolute.display()
                    ));
                }
                let mut entries = fs::read_dir(absolute)
                    .map_err(|e| format!("read {}: {e}", absolute.display()))?;
                if entries.next().is_some() {
                    return Err(format!(
                        "explicit artifact directory {} must be new or empty",
                        absolute.display()
                    ));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir_all(absolute)
                    .map_err(|e| format!("create {}: {e}", absolute.display()))?;
            }
            Err(error) => return Err(format!("inspect {}: {error}", absolute.display())),
        }
        Ok(())
    }

    fn run(config: Config) -> Result<RunSummary, String> {
        TERMINATION_REQUESTED.store(false, Ordering::SeqCst);
        install_termination_handlers();
        let started = SystemTime::now();
        let started_instant = Instant::now();
        let root = repo_root()?;
        let (work_dir, run_id) = prepare_run_dir(&root, &config)?;
        let retain = matches!(
            config.frontend,
            Frontend::V68 | Frontend::V70 | Frontend::V71
        );
        let evidence = if retain {
            Some(Evidence {
                run_id,
                started,
                started_instant,
                argv: env::args_os()
                    .map(|arg| arg.to_string_lossy().into_owned())
                    .collect(),
                cwd: env::current_dir().map_err(|e| format!("read current directory: {e}"))?,
                checks: Vec::new(),
                inputs: Map::new(),
                versions: Value::Null,
                git_commit: String::new(),
                git_dirty: false,
                acceleration: Value::Null,
                timeout_seconds: None,
                gdb: gdb_metadata(config.gdb_port),
                finalized: false,
            })
        } else {
            None
        };
        let mut ctx = RunContext {
            frontend: config.frontend,
            root,
            work_dir,
            retain,
            require_ovmf: config.require_ovmf,
            external_efi: config.efi_bin,
            force_tcg: config.force_tcg,
            gdb_port: config.gdb_port,
            timeout_override: config.timeout_override,
            fault: config.fault,
            vfio_bdf: config.vfio_bdf,
            fw_bundle: config.fw_bundle,
            gate: "initialization".into(),
            evidence,
        };
        let result = run_pipeline(&mut ctx);
        let artifact_dir = ctx.work_dir.clone();
        let finalized = ctx.finish(result);
        if ctx.retain {
            let label = frontend_label(config.frontend);
            println!("{label} evidence directory: {}", artifact_dir.display());
            if finalized.is_ok() {
                println!("=== {label} PASS (QEMU/OVMF runtime assertions + retained evidence + staged uninstall) ===");
            }
        }
        finalized
    }

    impl RunContext {
        fn set_gate(&mut self, gate: &str) {
            self.gate = gate.to_string();
        }

        fn record_check(
            &mut self,
            name: &str,
            passed: bool,
            evidence_paths: &[&str],
            details: Value,
        ) {
            if let Some(evidence) = self.evidence.as_mut() {
                evidence.checks.push(json!({
                    "name": name,
                    "status": if passed { "PASS" } else { "FAIL" },
                    "evidence": evidence_paths,
                    "details": details,
                }));
            }
        }

        fn finish(&mut self, result: Result<RunSummary, String>) -> Result<RunSummary, String> {
            if !self.retain {
                return result;
            }
            let (status, error) = match &result {
                Ok(_) => ("PASS", None),
                Err(error) => ("FAIL", Some(error.clone())),
            };
            if let Err(finalization_error) = self.finalize_evidence(status, error.clone()) {
                let combined = match error {
                    Some(original) => format!(
                        "{original}; evidence finalization also failed: {finalization_error}"
                    ),
                    None => format!("evidence finalization failed: {finalization_error}"),
                };
                if let Some(evidence) = self.evidence.as_mut() {
                    evidence.finalized = false;
                }
                let _ = self.finalize_evidence("INCOMPLETE", Some(combined.clone()));
                return Err(combined);
            }
            result
        }

        fn finalize_evidence(&mut self, status: &str, error: Option<String>) -> Result<(), String> {
            let failed_gate = if status == "PASS" {
                None
            } else {
                Some(self.gate.clone())
            };
            let work_dir = self.work_dir.clone();
            let evidence = match self.evidence.as_mut() {
                Some(evidence) => evidence,
                None => return Ok(()),
            };
            if evidence.finalized {
                return Ok(());
            }
            evidence.finalized = true;

            if status != "PASS" {
                let gate_already_failed = evidence.checks.last().and_then(|check| {
                    Some(
                        check["status"].as_str() == Some("FAIL")
                            && check["name"].as_str() == failed_gate.as_deref(),
                    )
                }) == Some(true);
                if !gate_already_failed {
                    evidence.checks.push(json!({
                        "name": failed_gate.clone().unwrap_or_else(|| "unknown".into()),
                        "status": "FAIL",
                        "error": error.clone(),
                        "evidence": existing_standard_artifacts(&work_dir),
                    }));
                }
            }

            // Create the checksum file before the manifest snapshot so its availability is
            // represented accurately. Its final contents are written after manifest.json.
            fs::write(work_dir.join("SHA256SUMS.txt"), "")
                .map_err(|e| format!("initialize SHA256SUMS.txt: {e}"))?;
            let artifact_metadata = collect_artifact_metadata(&work_dir, true)?;
            let finished = SystemTime::now();
            let standard = standard_evidence_paths(&work_dir);
            let last_observed_stage = fs::read_to_string(work_dir.join("serial.log"))
                .ok()
                .and_then(|serial| last_observed_stage(&serial).map(str::to_owned));
            let manifest = json!({
                "schema": MANIFEST_SCHEMA,
                "run_id": evidence.run_id,
                "status": status,
                "failed_gate": failed_gate,
                "error": error,
                "started_at_unix_ms": unix_millis(evidence.started),
                "finished_at_unix_ms": unix_millis(finished),
                "duration_seconds": evidence.started_instant.elapsed().as_secs_f64(),
                "git": {
                    "commit": evidence.git_commit,
                    "dirty": evidence.git_dirty,
                    "status_path": "git-status.txt",
                    "source_diff": if evidence.git_dirty { Some("source.diff") } else { None },
                },
                "tools": evidence.versions,
                "acceleration": evidence.acceleration,
                "timeout_seconds": evidence.timeout_seconds,
                "argv": evidence.argv,
                "cwd": evidence.cwd.to_string_lossy(),
                "inputs": Value::Object(evidence.inputs.clone()),
                "checks": evidence.checks,
                "evidence": standard,
                "artifacts": artifact_metadata,
                "gdb": evidence.gdb,
                "physical_hardware_tested": false,
                "scope": SCOPE,
                "serial_authoritative": true,
                "last_observed_stage": last_observed_stage,
                "deterministic_photography_claimed": false,
            });
            write_json(&work_dir.join("manifest.json"), &manifest)?;
            write_sha256_sums(&work_dir)?;
            Ok(())
        }
    }

    impl Drop for RunContext {
        fn drop(&mut self) {
            if self.retain
                && self
                    .evidence
                    .as_ref()
                    .map(|evidence| !evidence.finalized)
                    .unwrap_or(false)
            {
                let _ = self.finalize_evidence(
                    "INCOMPLETE",
                    Some("run ended before the common finalizer completed".into()),
                );
            }
            if !self.retain {
                let _ = fs::remove_dir_all(&self.work_dir);
            }
        }
    }

    fn run_pipeline(ctx: &mut RunContext) -> Result<RunSummary, String> {
        match ctx.frontend {
            Frontend::V67 => println!("=== Askel V67 Verification: Native x86_64 UEFI (ASKEL.EFI) & Stage 2 Safety Rails ==="),
            Frontend::V68 => println!("=== Askel V68 Verification: Retained QEMU/OVMF Development Evidence ==="),
            Frontend::V70 => println!("=== Askel V70 Verification: Bounded Post-ExitBootServices Reset (Gate B2.2) ==="),
            Frontend::V71 => println!("=== Askel V71 Verification: B1.2 GB202 V6/V7/V31 under QEMU OVMF with VFIO RTX 5090 ==="),
        }

        ctx.set_gate("environment");
        let tools = discover_tools();
        let askel_host_path = locate_sibling_bin("askel-host", &ctx.root).ok();
        if ctx.retain {
            initialize_evidence(ctx, &tools, askel_host_path.as_deref())?;
        }
        let askel_host = locate_sibling_bin("askel-host", &ctx.root)?;

        ctx.set_gate("efi-build");
        let efi = prepare_efi(ctx)?;
        termination_checkpoint()?;
        println!(
            "  [1/4] {} ASKEL.EFI ({} B, PE32+ AMD64, sections={}, subsystem={} EFI_APPLICATION, entry=0x{:x}, 0 external crates) in {:.2}s",
            if ctx.external_efi.is_some() { "Audited supplied" } else { "Built" },
            efi.bytes,
            efi.sections,
            efi.subsystem,
            efi.entry_rva,
            efi.build_seconds,
        );

        ctx.set_gate("staging");
        let stage_json = stage_and_verify(ctx, &askel_host, &efi)?;
        termination_checkpoint()?;
        println!(
            "  [2/4] Verified askel-host Stage 2 safety rails (display BDF collision rejected, isolated EFI/askel staged, SHA-256={} verified)",
            stage_json["efi_sha256"]
                .as_str()
                .and_then(|sha| sha.get(..12))
                .unwrap_or("unknown"),
        );
        // V70 fault scenarios: append the injected `fault=` key to the staged
        // boot.cfg before build_esp_image mcpys it into the ESP image, so the
        // retained boot.cfg copy stays authoritative.
        if let Some(fault) = ctx.fault {
            inject_fault_key(ctx, fault)?;
        }
        // V71: efi-stage always writes a `target_bdf=` key (host BDF or its
        // recommended fallback), but the host BDF (e.g. 0000:49:00.0) can
        // never match inside the guest: devfn is 5 bits, and QEMU assigns
        // the vfio device the first free slot (empirically 00:02.0 on a
        // `-nic none` q35 machine with the default VGA at 00:01.0). Omitting
        // the key makes ASKEL.EFI select the sole unprotected GB202 as its
        // compute target (scan_pcie_ecam's `target_bdf: None` branch); with
        // rombar=0 the vfio 5090 exposes no GOP, so it cannot be mistaken
        // for a protected display.
        if ctx.frontend == Frontend::V71 {
            omit_guest_target_bdf(ctx)?;
        }

        ctx.set_gate("ovmf-boot");
        let tools_ready = tools.ovmf_ready();
        let should_boot = match ctx.frontend {
            Frontend::V68 | Frontend::V70 | Frontend::V71 => {
                if !tools_ready {
                    ctx.record_check(
                        "mandatory QEMU/OVMF runtime available",
                        false,
                        &["versions.json"],
                        json!({"qemu": tools.qemu, "ovmf": tools.ovmf_pair}),
                    );
                    return Err(format!(
                        "{} requires OVMF_CODE_4M.fd / qemu-system-x86_64 / dosfstools / mtools; live OVMF cannot be skipped",
                        frontend_label(ctx.frontend)
                    ));
                }
                true
            }
            Frontend::V67 if tools_ready && (tools.kvm_available || ctx.require_ovmf) => true,
            Frontend::V67 if ctx.require_ovmf => {
                return Err(
                    "--require-ovmf set, but OVMF_CODE_4M.fd / qemu-system-x86_64 / dosfstools / mtools missing"
                        .into(),
                );
            }
            Frontend::V67 => false,
        };

        if should_boot {
            match ctx.fault {
                None => {
                    let boot = run_ovmf_boot_gate(ctx, &tools)?;
                    let validated = validate_boot(ctx, &askel_host, &boot)?;
                    if ctx.frontend == Frontend::V71 {
                        println!(
                            "  [3/4] Gate B1.2 QEMU OVMF+vfio ({}) PASS in {:.2}s: GOP {}x{} ({} glyphs), MCFG ECAM={}, gb202_count={}, GSP-RM init=true, V6/V7/V31 stages=true, CoW fork/rollback {} ns / {} ns, OVMF_VARS AskelReceipt persisted",
                            if validated.used_kvm { "KVM" } else { "TCG" },
                            validated.elapsed_seconds,
                            validated.gop_width,
                            validated.gop_height,
                            validated.receipt["gop_glyphs"].as_u64().unwrap_or(0),
                            validated.receipt["mcfg_ecam0"].as_str().unwrap_or("?"),
                            validated.receipt["gb202_count"].as_u64().unwrap_or(0),
                            validated.receipt["gb202_cow_fork_ns"].as_u64().unwrap_or(0),
                            validated.receipt["gb202_cow_rollback_ns"].as_u64().unwrap_or(0),
                        );
                    } else {
                        println!(
                            "  [3/4] Gate B1.1 QEMU OVMF ({}) PASS in {:.2}s: GOP {}x{} ({} glyphs, {} emerald px), MCFG={}, ExitBootServices=true, >4GiB canary=true, IDT=3/3 (#DE/#UD/#PF), OVMF_VARS AskelReceipt persisted",
                            if validated.used_kvm { "KVM" } else { "TCG" },
                            validated.elapsed_seconds,
                            validated.gop_width,
                            validated.gop_height,
                            validated.receipt["gop_glyphs"].as_u64().unwrap_or(0),
                            validated.emerald_pixels,
                            validated.receipt["mcfg_ecam0"].as_str().unwrap_or("?"),
                        );
                    }
                }
                Some(fault) => {
                    let reboot = run_fault_reboot_gate(ctx, &tools, fault)?;
                    validate_fault_reboot(ctx, &askel_host, &reboot)?;
                    println!(
                        "  [3/4] V70 fault={} bounded-reset reboot PASS in {:.2}s ({}) on serial: fault event -> efi_bounded_reset{} -> second efi_entry; no AskelReceipt in serial or OVMF_VARS",
                        fault.boot_cfg_value(),
                        reboot.elapsed_seconds,
                        if reboot.used_kvm { "KVM" } else { "TCG" },
                        reboot.mechanisms.iter().map(|m| format!(" {m}")).collect::<String>(),
                    );
                }
            }
        } else {
            println!(
                "  [3/4] QEMU OVMF runtime tools not installed on this runner; skipped live OVMF boot (PE32+ & Stage 2 host rails verified)"
            );
        }

        ctx.set_gate("uninstall");
        verify_uninstall(ctx, &askel_host)?;
        println!("  [4/4] Verified askel-host efi-uninstall (zero_residue=true, EFI/BOOT & EFI/ubuntu byte-identical)");
        if ctx.frontend == Frontend::V67 {
            println!(
                "=== V67 PASS (Native x86_64 ASKEL.EFI Gate B1.1 + Stage 2 UEFI Safety Rails) ==="
            );
        }
        Ok(RunSummary)
    }

    fn repo_root() -> Result<PathBuf, String> {
        let cwd = env::current_dir().map_err(|e| e.to_string())?;
        if cwd.join("askel/efi/Cargo.toml").is_file() {
            return Ok(cwd);
        }
        let exe = env::current_exe().map_err(|e| e.to_string())?;
        for ancestor in exe.ancestors() {
            if ancestor.join("askel/efi/Cargo.toml").is_file() {
                return Ok(ancestor.to_path_buf());
            }
        }
        Err("unable to locate repository root containing askel/efi/Cargo.toml".into())
    }

    fn locate_sibling_bin(name: &str, root: &Path) -> Result<PathBuf, String> {
        if let Ok(exe) = env::current_exe() {
            if let Some(dir) = exe.parent() {
                let path = dir.join(name);
                if path.is_file() {
                    return Ok(path);
                }
            }
        }
        let release = root.join("target/release").join(name);
        if release.is_file() {
            return Ok(release);
        }
        Err(format!(
            "missing compiled `{name}` binary in target/release"
        ))
    }

    fn unique_nanos() -> Result<u128, String> {
        Ok(SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos())
    }

    fn prepare_run_dir(root: &Path, config: &Config) -> Result<(PathBuf, String), String> {
        // V70 scenarios arrive with a directory `run_v70` already created;
        // no allocation or new-or-empty validation happens here (the parent
        // was validated once, up front).
        if let Some(scenario_dir) = &config.scenario_dir {
            let canonical = fs::canonicalize(scenario_dir).map_err(|e| {
                format!(
                    "canonicalize scenario directory {}: {e}",
                    scenario_dir.display()
                )
            })?;
            let run_id = canonical
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "v70-scenario".into());
            return Ok((canonical, run_id));
        }
        let nanos = unique_nanos()?;
        let pid = std::process::id();
        let path = match (config.frontend, config.artifact_dir.as_ref()) {
            (Frontend::V67, _) => {
                let path = env::temp_dir().join(format!("askel-v67-{nanos}-{pid}"));
                fs::create_dir(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
                path
            }
            (Frontend::V68, Some(requested)) => {
                let absolute = if requested.is_absolute() {
                    requested.clone()
                } else {
                    env::current_dir()
                        .map_err(|e| e.to_string())?
                        .join(requested)
                };
                ensure_new_or_empty_dir(&absolute)?;
                absolute
            }
            (Frontend::V68, None) => {
                let parent = root.join("target/efi-runs");
                fs::create_dir_all(&parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
                let mut selected = None;
                for attempt in 0..100u32 {
                    let run_id = if attempt == 0 {
                        format!("v68-{nanos}-{pid}")
                    } else {
                        format!("v68-{nanos}-{pid}-{attempt}")
                    };
                    let candidate = parent.join(&run_id);
                    match fs::create_dir(&candidate) {
                        Ok(()) => {
                            selected = Some(candidate);
                            break;
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                        Err(error) => {
                            return Err(format!("create {}: {error}", candidate.display()))
                        }
                    }
                }
                selected
                    .ok_or_else(|| "could not allocate a unique V68 run directory".to_string())?
            }
            (Frontend::V70, _) => {
                // Unreachable: `run_v70` always passes a `scenario_dir`, which
                // returned above. Kept as a loud error rather than a silent
                // default directory.
                return Err(
                    "V70 scenarios always carry a prepared scenario directory".into(),
                );
            }
            (Frontend::V71, _) => {
                // Unreachable: `run_v71` always passes a `scenario_dir`, which
                // returned above. Kept as a loud error rather than a silent
                // default directory.
                return Err(
                    "V71 scenarios always carry a prepared scenario directory".into(),
                );
            }
        };
        let canonical = fs::canonicalize(&path)
            .map_err(|e| format!("canonicalize run directory {}: {e}", path.display()))?;
        let run_id = canonical
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "v68-run".into());
        Ok((canonical, run_id))
    }

    fn discover_tools() -> Tools {
        Tools {
            ovmf_pair: find_ovmf_pair(),
            qemu: find_tool(&["/usr/bin/qemu-system-x86_64"]),
            mkfs_vfat: find_tool(&[
                "/usr/sbin/mkfs.vfat",
                "/sbin/mkfs.vfat",
                "/usr/bin/mkfs.vfat",
            ]),
            mmd: find_tool(&["/usr/bin/mmd"]),
            mcopy: find_tool(&["/usr/bin/mcopy"]),
            kvm_available: fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/kvm")
                .is_ok(),
        }
    }

    fn find_ovmf_pair() -> Option<(PathBuf, PathBuf)> {
        let candidates = [
            (
                "/usr/share/OVMF/OVMF_CODE_4M.fd",
                "/usr/share/OVMF/OVMF_VARS_4M.fd",
            ),
            (
                "/usr/share/OVMF/OVMF_CODE.fd",
                "/usr/share/OVMF/OVMF_VARS.fd",
            ),
            (
                "/usr/share/edk2/ovmf/OVMF_CODE.fd",
                "/usr/share/edk2/ovmf/OVMF_VARS.fd",
            ),
        ];
        candidates.into_iter().find_map(|(code, vars)| {
            let code = PathBuf::from(code);
            let vars = PathBuf::from(vars);
            if code.is_file() && vars.is_file() {
                Some((code, vars))
            } else {
                None
            }
        })
    }

    fn find_tool(candidates: &[&str]) -> Option<PathBuf> {
        candidates
            .iter()
            .map(PathBuf::from)
            .find(|path| path.is_file())
    }

    fn gdb_metadata(port: Option<u16>) -> Value {
        match port {
            Some(port) => json!({
                "enabled": true,
                "start_paused": true,
                "endpoint": format!("127.0.0.1:{port}"),
                "qemu_gdb_argument": format!("tcp:127.0.0.1:{port}"),
                "instructions_path": "gdb.txt",
                "register_disassembly_continue_verified": false,
            }),
            None => json!({"enabled": false, "endpoint": null}),
        }
    }

    fn initialize_evidence(
        ctx: &mut RunContext,
        tools: &Tools,
        askel_host: Option<&Path>,
    ) -> Result<(), String> {
        let versions = json!({
            "rustc": tool_version(Some(Path::new("rustc")), &["--version"]),
            "cargo": tool_version(Some(Path::new("cargo")), &["--version"]),
            "git": tool_version(Some(Path::new("git")), &["--version"]),
            "qemu_system_x86_64": tool_version(tools.qemu.as_deref(), &["--version"]),
            "mkfs_vfat": tool_version(tools.mkfs_vfat.as_deref(), &["--version"]),
            "mmd": tool_version(tools.mmd.as_deref(), &["--version"]),
            "mcopy": tool_version(tools.mcopy.as_deref(), &["--version"]),
            "askel_host": tool_version(askel_host, &["--version"]),
            "ovmf_package": ovmf_package_version(),
        });
        write_json(&ctx.work_dir.join("versions.json"), &versions)?;
        let used_kvm = tools.kvm_available && !ctx.force_tcg && ctx.gdb_port.is_none();
        let timeout_seconds = ctx.timeout_override.unwrap_or(if ctx.gdb_port.is_some() {
            3600
        } else if used_kvm {
            25
        } else {
            60
        });
        if let Some(evidence) = ctx.evidence.as_mut() {
            evidence.versions = versions.clone();
            evidence.acceleration = json!({
                "selected": if used_kvm { "KVM" } else { "TCG" },
                "forced_tcg": ctx.force_tcg || ctx.gdb_port.is_some(),
                "kvm_available": tools.kvm_available,
            });
            evidence.timeout_seconds = Some(timeout_seconds);
        }

        let commit_output = Command::new("git")
            .args(["-C"])
            .arg(&ctx.root)
            .args(["rev-parse", "HEAD"])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("run git rev-parse: {e}"))?;
        if !commit_output.status.success() {
            return Err(format!(
                "git rev-parse HEAD failed: {}",
                String::from_utf8_lossy(&commit_output.stderr)
            ));
        }
        let commit = String::from_utf8_lossy(&commit_output.stdout)
            .trim()
            .to_string();
        let status_output = Command::new("git")
            .args(["-C"])
            .arg(&ctx.root)
            .args(["status", "--porcelain", "--untracked-files=normal"])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("run git status: {e}"))?;
        if !status_output.status.success() {
            return Err(format!(
                "git status failed: {}",
                String::from_utf8_lossy(&status_output.stderr)
            ));
        }
        fs::write(ctx.work_dir.join("git-status.txt"), &status_output.stdout)
            .map_err(|e| format!("write git-status.txt: {e}"))?;
        let dirty = !status_output.stdout.is_empty();
        if dirty {
            let diff = Command::new("git")
                .args(["-C"])
                .arg(&ctx.root)
                .args(["diff", "--binary", "--full-index", "HEAD", "--"])
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("run git diff: {e}"))?;
            if !diff.status.success() {
                return Err(format!(
                    "git diff failed: {}",
                    String::from_utf8_lossy(&diff.stderr)
                ));
            }
            fs::write(ctx.work_dir.join("source.diff"), &diff.stdout)
                .map_err(|e| format!("write source.diff: {e}"))?;
        }
        if let Some(evidence) = ctx.evidence.as_mut() {
            evidence.versions = versions;
            evidence.git_commit = commit;
            evidence.git_dirty = dirty;
        }
        ctx.record_check(
            "run environment and source state recorded",
            true,
            &["versions.json", "git-status.txt"],
            json!({"dirty": dirty, "source_diff": dirty.then_some("source.diff")}),
        );
        Ok(())
    }

    fn tool_version(program: Option<&Path>, args: &[&str]) -> Value {
        let Some(program) = program else {
            return json!({"available": false});
        };
        match Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .output()
        {
            Ok(output) => json!({
                "available": true,
                "path": program.to_string_lossy(),
                "exit_code": output.status.code(),
                "stdout": String::from_utf8_lossy(&output.stdout),
                "stderr": String::from_utf8_lossy(&output.stderr),
            }),
            Err(error) => json!({
                "available": false,
                "path": program.to_string_lossy(),
                "error": error.to_string(),
            }),
        }
    }

    fn ovmf_package_version() -> Value {
        let query = Command::new("dpkg-query")
            .args(["-W", "-f=${Version}", "ovmf"])
            .stdin(Stdio::null())
            .output();
        match query {
            Ok(output) if output.status.success() => json!({
                "package": "ovmf",
                "version": String::from_utf8_lossy(&output.stdout),
            }),
            Ok(output) => json!({
                "package": "ovmf",
                "available": false,
                "stderr": String::from_utf8_lossy(&output.stderr),
            }),
            Err(error) => {
                json!({"package": "ovmf", "available": false, "error": error.to_string()})
            }
        }
    }

    fn verify_zero_external_crates(efi_cargo_toml: &Path) -> Result<(), String> {
        let text = fs::read_to_string(efi_cargo_toml)
            .map_err(|e| format!("read {}: {e}", efi_cargo_toml.display()))?;
        let mut in_dependencies = false;
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') {
                in_dependencies = line == "[dependencies]";
                continue;
            }
            if in_dependencies && !line.starts_with("askel-gb202") {
                return Err(format!(
                    "unexpected external dependency in askel/efi/Cargo.toml: {line}"
                ));
            }
        }
        Ok(())
    }

    fn verify_pe32_plus_efi_binary(bytes: &[u8]) -> Result<(u16, u16, u32), String> {
        if bytes.len() < 256 || bytes.len() > 512 * 1024 {
            return Err(format!(
                "unexpected ASKEL.EFI image size {} bytes (expected 256 B .. 512 KiB)",
                bytes.len()
            ));
        }
        let mz = u16::from_le_bytes([bytes[0], bytes[1]]);
        if mz != 0x5A4D {
            return Err(format!("invalid DOS MZ signature 0x{mz:04x}"));
        }
        let pe_offset =
            u32::from_le_bytes([bytes[0x3c], bytes[0x3d], bytes[0x3e], bytes[0x3f]]) as usize;
        if pe_offset + 116 > bytes.len() {
            return Err(format!("out-of-bounds PE header offset 0x{pe_offset:x}"));
        }
        let pe_signature = u32::from_le_bytes([
            bytes[pe_offset],
            bytes[pe_offset + 1],
            bytes[pe_offset + 2],
            bytes[pe_offset + 3],
        ]);
        if pe_signature != 0x0000_4550 {
            return Err(format!("invalid PE signature 0x{pe_signature:08x}"));
        }
        let machine = u16::from_le_bytes([bytes[pe_offset + 4], bytes[pe_offset + 5]]);
        if machine != 0x8664 {
            return Err(format!(
                "unexpected COFF machine 0x{machine:04x} (expected AMD64 0x8664)"
            ));
        }
        let sections = u16::from_le_bytes([bytes[pe_offset + 6], bytes[pe_offset + 7]]);
        let optional = pe_offset + 24;
        let optional_magic = u16::from_le_bytes([bytes[optional], bytes[optional + 1]]);
        if optional_magic != 0x020B {
            return Err(format!(
                "unexpected OptionalHeader magic 0x{optional_magic:04x} (expected PE32+ 0x020B)"
            ));
        }
        let entry_rva = u32::from_le_bytes([
            bytes[optional + 16],
            bytes[optional + 17],
            bytes[optional + 18],
            bytes[optional + 19],
        ]);
        let subsystem = u16::from_le_bytes([bytes[optional + 68], bytes[optional + 69]]);
        if subsystem != 10 {
            return Err(format!(
                "unexpected PE subsystem {subsystem} (expected EFI_APPLICATION = 10)"
            ));
        }
        Ok((sections, subsystem, entry_rva))
    }

    fn prepare_efi(ctx: &mut RunContext) -> Result<PreparedEfi, String> {
        let efi_manifest = ctx.root.join("askel/efi/Cargo.toml");
        verify_zero_external_crates(&efi_manifest)?;
        let build_started = Instant::now();
        let mut build_log = Vec::new();
        let source = if let Some(external) = ctx.external_efi.as_ref() {
            build_log.extend_from_slice(
                format!(
                    "External EFI image requested; no build performed.\nSource: {}\n",
                    external.display()
                )
                .as_bytes(),
            );
            fs::write(ctx.work_dir.join("build.log"), &build_log)
                .map_err(|e| format!("write build.log: {e}"))?;
            external.clone()
        } else {
            let target_check = Command::new("rustc")
                .args(["--print", "cfg", "--target", "x86_64-unknown-uefi"])
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("invoke rustc: {e}"))?;
            append_command_output(&mut build_log, "rustc target check", &target_check);
            if !target_check.status.success() {
                fs::write(ctx.work_dir.join("build.log"), &build_log)
                    .map_err(|e| format!("write build.log: {e}"))?;
                return Err(
                    "rustup target `x86_64-unknown-uefi` is not installed (`rustup target add x86_64-unknown-uefi`)"
                        .into(),
                );
            }
            let build_output = Command::new("cargo")
                .args(["build", "--manifest-path"])
                .arg(&efi_manifest)
                .args(["--release", "--locked", "--target", "x86_64-unknown-uefi"])
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("build askel/efi: {e}"))?;
            append_command_output(
                &mut build_log,
                "cargo build --release --locked",
                &build_output,
            );
            fs::write(ctx.work_dir.join("build.log"), &build_log)
                .map_err(|e| format!("write build.log: {e}"))?;
            if !build_output.status.success() {
                return Err(format!(
                    "cargo build askel/efi failed:\n{}",
                    String::from_utf8_lossy(&build_output.stderr)
                ));
            }
            ctx.root
                .join("askel/efi/target/x86_64-unknown-uefi/release/askel-efi.efi")
        };

        let retained = ctx.work_dir.join("ASKEL.EFI");
        copy_exact(&source, &retained)?;
        let efi_bytes = fs::read(&retained)
            .map_err(|e| format!("read retained EFI {}: {e}", retained.display()))?;
        let (sections, subsystem, entry_rva) = verify_pe32_plus_efi_binary(&efi_bytes)?;
        let sha256 = digest_to_hex(&sha256_bytes(&efi_bytes));
        note_input(ctx, "efi", &source, &retained)?;
        ctx.record_check(
            "PE32+ AMD64 EFI application audit",
            true,
            &["ASKEL.EFI", "build.log"],
            json!({
                "bytes": efi_bytes.len(),
                "sha256": sha256,
                "sections": sections,
                "subsystem": subsystem,
                "entry_rva": entry_rva,
                "external_image": ctx.external_efi.is_some(),
            }),
        );
        Ok(PreparedEfi {
            path: retained,
            bytes: efi_bytes.len(),
            sha256,
            sections,
            subsystem,
            entry_rva,
            build_seconds: build_started.elapsed().as_secs_f64(),
        })
    }

    fn append_command_output(log: &mut Vec<u8>, label: &str, output: &Output) {
        log.extend_from_slice(
            format!("\n$ {label}\nexit={:?}\nstdout:\n", output.status.code()).as_bytes(),
        );
        log.extend_from_slice(&output.stdout);
        log.extend_from_slice(b"\nstderr:\n");
        log.extend_from_slice(&output.stderr);
        log.extend_from_slice(b"\n");
    }

    fn stage_and_verify(
        ctx: &mut RunContext,
        askel_host: &Path,
        efi: &PreparedEfi,
    ) -> Result<Value, String> {
        let esp_dir = ctx.work_dir.join("esp");
        fs::create_dir_all(esp_dir.join("EFI/BOOT")).map_err(|e| e.to_string())?;
        fs::create_dir_all(esp_dir.join("EFI/ubuntu")).map_err(|e| e.to_string())?;
        fs::write(esp_dir.join("EFI/BOOT/BOOTX64.EFI"), HOST_BOOT_CANARY)
            .map_err(|e| e.to_string())?;
        fs::write(esp_dir.join("EFI/ubuntu/grubx64.efi"), HOST_GRUB_CANARY)
            .map_err(|e| e.to_string())?;

        // V67/V68/V70 stage the synthetic 8192-byte probe bundle; V71 stages
        // the real firmware bundle (GSP-RM + qwen4 cubin) byte-exactly.
        // `copy_exact` verifies both hashes, so the staged copy is provably
        // the input the operator supplied via `--fw-bundle`.
        let real_bundle = ctx.fw_bundle.clone();
        let bundle_source = ctx.work_dir.join("gb202-fw-bundle.bin");
        match real_bundle.as_deref() {
            Some(real) => {
                copy_exact(real, &bundle_source)?;
                let sha = sha256_file(&bundle_source)?;
                let bytes = fs::metadata(&bundle_source).map_err(|e| e.to_string())?.len();
                ctx.record_check(
                    "real firmware bundle staged byte-exactly",
                    true,
                    &["gb202-fw-bundle.bin"],
                    json!({"source": real.to_string_lossy(), "sha256": sha, "bytes": bytes}),
                );
            }
            None => {
                let mut bundle_payload = b"ASKEL_SYNTH_PROBE\0".to_vec();
                bundle_payload.resize(8192, 0xA5);
                fs::write(&bundle_source, &bundle_payload).map_err(|e| e.to_string())?;
            }
        }

        let bad_stage = Command::new(askel_host)
            .args(["efi-stage", "--esp-dir"])
            .arg(&esp_dir)
            .args(["--efi-bin"])
            .arg(&efi.path)
            .args(["--protect-bdf", "0000:01:00.0", "--target-bdf", "01:00.0"])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        write_json(
            &ctx.work_dir.join("stage-collision.json"),
            &json!({
                "expected_rejection": true,
                "exit_code": bad_stage.status.code(),
                "stdout": String::from_utf8_lossy(&bad_stage.stdout),
                "stderr": String::from_utf8_lossy(&bad_stage.stderr),
            }),
        )?;
        if bad_stage.status.success() {
            ctx.record_check(
                "display GPU collision rejected",
                false,
                &["stage-collision.json"],
                Value::Null,
            );
            return Err("askel-host efi-stage failed to reject target_bdf == protect_bdf".into());
        }
        ctx.record_check(
            "display GPU collision rejected",
            true,
            &["stage-collision.json"],
            json!({"exit_code": bad_stage.status.code()}),
        );

        let mut stage_command = Command::new(askel_host);
        stage_command
            .args(["efi-stage", "--esp-dir"])
            .arg(&esp_dir)
            .args(["--efi-bin"])
            .arg(&efi.path)
            .args(["--fw-bundle"])
            .arg(&bundle_source);
        if real_bundle.is_some() {
            // Fold the B1.2 contract into the receipt's own `status`: the
            // EFI's gate_ok requires gb202_attempted (--require-gpu) and
            // stage_d_v31_passed (--require-v31), so a boot that fails to
            // bring the GB202 all the way to V31 stages marks the receipt
            // FAIL instead of silently passing the B1.1 field checks.
            stage_command.args(["--require-gpu", "--require-v31"]);
        }
        let stage_output = stage_command
            .args([
                "--protect-bdf",
                "0000:00:01.0",
                "--target-bdf",
                "0000:49:00.0",
                "--reset-mode",
                "shutdown",
                "--json",
            ])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        let stage_json = save_command_json(
            &ctx.work_dir.join("stage.json"),
            &ctx.work_dir.join("stage.stderr.log"),
            &stage_output,
        )?;
        if !stage_output.status.success() {
            return Err(format!(
                "askel-host efi-stage failed:\n{}",
                String::from_utf8_lossy(&stage_output.stderr)
            ));
        }
        if stage_json["host_loaders_untouched"].as_bool() != Some(true) {
            ctx.record_check(
                "staging preserves sibling loaders",
                false,
                &["stage.json"],
                stage_json,
            );
            return Err("efi-stage mutated non-Askel EFI loader files".into());
        }
        let staged_efi = esp_dir.join("EFI/askel/ASKEL.EFI");
        let staged_sha = sha256_file(&staged_efi)?;
        if staged_sha != efi.sha256 {
            return Err(format!(
                "staged EFI hash {staged_sha} differs from exact input {}",
                efi.sha256
            ));
        }
        ctx.record_check(
            "isolated EFI/askel staged byte-exactly",
            true,
            &["stage.json", "ASKEL.EFI"],
            json!({"efi_sha256": staged_sha, "host_loaders_untouched": true}),
        );

        let bootnext_output = Command::new(askel_host)
            .args(["efi-bootnext", "--esp-dir"])
            .arg(&esp_dir)
            .args(["--dry-run", "--json"])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        let bootnext_json = save_command_json(
            &ctx.work_dir.join("bootnext.json"),
            &ctx.work_dir.join("bootnext.stderr.log"),
            &bootnext_output,
        )?;
        if !bootnext_output.status.success() {
            return Err(format!(
                "askel-host efi-bootnext --dry-run failed:\n{}",
                String::from_utf8_lossy(&bootnext_output.stderr)
            ));
        }
        let preflight_ok = bootnext_json["preflight_ok"].as_bool() == Some(true)
            && bootnext_json["efi_sha256_verified"].as_bool() == Some(true);
        ctx.record_check(
            "BootNext dry-run SHA-256 preflight",
            preflight_ok,
            &["bootnext.json"],
            bootnext_json.clone(),
        );
        if !preflight_ok {
            return Err("efi-bootnext preflight failed SHA-256 verification".into());
        }

        let retained_cfg = ctx.work_dir.join("boot.cfg");
        let staged_cfg = esp_dir.join("EFI/askel/boot.cfg");
        copy_exact(&staged_cfg, &retained_cfg)?;
        note_input(ctx, "boot_cfg", &staged_cfg, &retained_cfg)?;
        match real_bundle.as_deref() {
            Some(real) => note_input(ctx, "firmware_bundle", real, &bundle_source)?,
            None => note_input(
                ctx,
                "synthetic_firmware_bundle",
                &bundle_source,
                &bundle_source,
            )?,
        }
        Ok(stage_json)
    }

    /// V70 fault scenario: append `fault=<panic|trap>` to the staged
    /// `boot.cfg` between `stage_and_verify` and `build_esp_image` (which
    /// pins FAT timestamps and mcpys the staged tree into `esp.img`), then
    /// re-copy and re-note the retained `boot.cfg` so the retained copy is
    /// authoritative. The host-written cfg carries no `fault` key; ASKEL.EFI
    /// parses the injected one through its `BootConfig` parser.
    fn inject_fault_key(ctx: &mut RunContext, fault: V70Fault) -> Result<(), String> {
        let staged_cfg = ctx.work_dir.join("esp/EFI/askel/boot.cfg");
        let original = fs::read_to_string(&staged_cfg).map_err(|e| {
            format!("read staged boot.cfg {}: {e}", staged_cfg.display())
        })?;
        let key = fault.boot_cfg_value();
        let mut augmented = original;
        if !augmented.ends_with('\n') {
            augmented.push('\n');
        }
        augmented.push_str(&format!("fault={key}\n"));
        fs::write(&staged_cfg, augmented)
            .map_err(|e| format!("write {}: {e}", staged_cfg.display()))?;
        let retained_cfg = ctx.work_dir.join("boot.cfg");
        copy_exact(&staged_cfg, &retained_cfg)?;
        note_input(ctx, "boot_cfg", &staged_cfg, &retained_cfg)?;
        ctx.record_check(
            &format!("fault={key} appended to staged boot.cfg before ESP image build"),
            true,
            &["boot.cfg"],
            json!({"fault": key}),
        );
        Ok(())
    }

    /// V71 scenario: replace the `target_bdf=` line of the staged
    /// `boot.cfg` with an explanatory comment. `efi-stage` always writes
    /// that key (the host BDF or its recommended fallback), but the host
    /// BDF is unreachable inside the guest (devfn is 5 bits; QEMU assigns
    /// the vfio device the first free slot). With the key absent,
    /// ASKEL.EFI's `scan_pcie_ecam` selects the sole unprotected GB202 as
    /// the compute target. Re-copy and re-note the retained `boot.cfg` so
    /// the retained copy is authoritative, exactly like `inject_fault_key`.
    fn omit_guest_target_bdf(ctx: &mut RunContext) -> Result<(), String> {
        let staged_cfg = ctx.work_dir.join("esp/EFI/askel/boot.cfg");
        let original = fs::read_to_string(&staged_cfg).map_err(|e| {
            format!("read staged boot.cfg {}: {e}", staged_cfg.display())
        })?;
        let mut kept_target = false;
        let mut rewritten = String::new();
        for line in original.lines() {
            if line.trim_start().starts_with("target_bdf=") {
                kept_target = true;
                rewritten.push_str(
                    "# target_bdf omitted for V71: QEMU assigns the vfio GPU a guest BDF\n\
                     # (first free slot; empirically 00:02.0 on a -nic none q35 machine\n\
                     # with the default VGA at 00:01.0). With the key absent, ASKEL.EFI\n\
                     # selects the sole unprotected GB202 as the compute target.\n",
                );
            } else {
                rewritten.push_str(line);
            }
            rewritten.push('\n');
        }
        if !kept_target {
            return Err(format!(
                "staged boot.cfg {} has no target_bdf= line to omit",
                staged_cfg.display()
            ));
        }
        fs::write(&staged_cfg, rewritten)
            .map_err(|e| format!("write {}: {e}", staged_cfg.display()))?;
        let retained_cfg = ctx.work_dir.join("boot.cfg");
        copy_exact(&staged_cfg, &retained_cfg)?;
        note_input(ctx, "boot_cfg", &staged_cfg, &retained_cfg)?;
        ctx.record_check(
            "V71 omitted target_bdf from staged boot.cfg (guest BDF is allocator-assigned)",
            true,
            &["boot.cfg"],
            Value::Null,
        );
        Ok(())
    }

    fn save_command_json(
        json_path: &Path,
        stderr_path: &Path,
        output: &Output,
    ) -> Result<Value, String> {
        fs::write(stderr_path, &output.stderr)
            .map_err(|e| format!("write {}: {e}", stderr_path.display()))?;
        match serde_json::from_slice::<Value>(&output.stdout) {
            Ok(value) => {
                write_json(json_path, &value)?;
                Ok(value)
            }
            Err(parse_error) => {
                let envelope = json!({
                    "parse_error": parse_error.to_string(),
                    "exit_code": output.status.code(),
                    "stdout": String::from_utf8_lossy(&output.stdout),
                    "stderr": String::from_utf8_lossy(&output.stderr),
                });
                write_json(json_path, &envelope)?;
                Err(format!(
                    "parse {} command JSON: {parse_error}",
                    json_path.display()
                ))
            }
        }
    }

    /// OVMF copies + ESP image build shared by the completion and the V70
    /// fault-reboot gates. Extracted from `run_ovmf_boot_gate` without
    /// behavior change (same tool resolution order, same copies, same notes).
    struct OvmfPrep {
        qemu: PathBuf,
        vars_fd: PathBuf,
        used_kvm: bool,
    }

    fn prepare_ovmf_and_esp(ctx: &mut RunContext, tools: &Tools) -> Result<OvmfPrep, String> {
        let (ovmf_code_source, ovmf_vars_source) = tools
            .ovmf_pair
            .as_ref()
            .ok_or_else(|| "OVMF firmware pair is missing".to_string())?;
        let qemu = tools
            .qemu
            .as_ref()
            .ok_or_else(|| "qemu-system-x86_64 is missing".to_string())?
            .clone();
        let mkfs = tools
            .mkfs_vfat
            .as_ref()
            .ok_or_else(|| "mkfs.vfat is missing".to_string())?;
        let mmd = tools
            .mmd
            .as_ref()
            .ok_or_else(|| "mmd is missing".to_string())?;
        let mcopy = tools
            .mcopy
            .as_ref()
            .ok_or_else(|| "mcopy is missing".to_string())?;

        let ovmf_code = ctx.work_dir.join("OVMF_CODE.fd");
        let ovmf_vars_template = ctx.work_dir.join("OVMF_VARS_TEMPLATE.fd");
        let vars_fd = ctx.work_dir.join("OVMF_VARS.fd");
        copy_exact(ovmf_code_source, &ovmf_code)?;
        copy_exact(ovmf_vars_source, &ovmf_vars_template)?;
        copy_exact(&ovmf_vars_template, &vars_fd)?;
        note_input(ctx, "ovmf_code", ovmf_code_source, &ovmf_code)?;
        note_input(
            ctx,
            "ovmf_vars_template",
            ovmf_vars_source,
            &ovmf_vars_template,
        )?;

        let esp_img = ctx.work_dir.join("esp.img");
        build_esp_image(ctx, &esp_img, mkfs, mmd, mcopy)?;
        note_input(ctx, "esp_image", &esp_img, &esp_img)?;

        let used_kvm = tools.kvm_available && !ctx.force_tcg && ctx.gdb_port.is_none();
        if ctx.vfio_bdf.is_some() && !used_kvm {
            // Same posture as host/src/kvm.rs, which hardcodes accel=kvm for
            // vfio: TCG cannot service VFIO region mappings.
            return Err(
                "vfio-pci passthrough requires KVM acceleration; /dev/kvm is unavailable or TCG is forced"
                    .into(),
            );
        }
        Ok(OvmfPrep {
            qemu,
            vars_fd,
            used_kvm,
        })
    }

    /// QEMU argv builder shared by both gates. `no_reboot` inserts
    /// `-no-reboot` (the completion gate: a guest `ResetSystem` shutdown must
    /// not loop). The V70 fault gate drops it: under `-no-reboot`, QEMU 10.2.1
    /// converts a guest reset into the SHUTDOWN path (`system/runstate.c`),
    /// which would mask the very reset being observed. `-no-shutdown` is kept
    /// in both so a stray shutdown cannot silently exit QEMU. With
    /// `no_reboot=true` the argv is byte-identical to the pre-V70 inline
    /// builder (proven by the `qemu-argv.json` regression diff).
    fn build_qemu_command(
        qemu: &Path,
        qemu_dir: &Path,
        used_kvm: bool,
        no_reboot: bool,
        gdb_port: Option<u16>,
        vfio_bdf: Option<&str>,
    ) -> Command {
        let mut command = Command::new(qemu);
        if used_kvm {
            if vfio_bdf.is_some() {
                // vfio contract per host/src/kvm.rs: a passthrough GPU with
                // a 32 GiB BAR1 above 4G needs host-phys-bits.
                command.args(["-enable-kvm", "-cpu", "host,host-phys-bits=on"]);
            } else {
                command.args(["-enable-kvm", "-cpu", "host"]);
            }
        } else {
            command.args(["-accel", "tcg", "-cpu", "qemu64"]);
        }
        command
            .args(["-machine", "q35", "-m", "4608M", "-nic", "none"])
            .arg("-drive")
            .arg(format!(
                "if=pflash,format=raw,readonly=on,file={}",
                qemu_dir.join("OVMF_CODE.fd").display()
            ))
            .arg("-drive")
            .arg(format!(
                "if=pflash,format=raw,file={}",
                qemu_dir.join("OVMF_VARS.fd").display()
            ))
            .arg("-drive")
            .arg(format!(
                "format=raw,file={}",
                qemu_dir.join("esp.img").display()
            ))
            .arg("-serial")
            .arg(format!("file:{}", qemu_dir.join("serial.log").display()))
            .arg("-qmp")
            .arg(format!(
                "unix:{},server,nowait",
                qemu_dir.join("qmp.sock").display()
            ))
            .args(["-display", "none"]);
        if no_reboot {
            command.arg("-no-reboot");
        }
        command.arg("-no-shutdown");
        if let Some(port) = gdb_port {
            command
                .arg("-S")
                .arg("-gdb")
                .arg(format!("tcp:127.0.0.1:{port}"));
        }
        if let Some(bdf) = vfio_bdf {
            // Appended after every shared argument so the V67/V68/V70 argv
            // stays byte-identical. Flags per host/src/kvm.rs; `rombar=0`
            // stops firmware hanging on the UEFI-only RTX 5090 VBIOS
            // (V3.md:39), which also keeps the 5090 out of the guest's
            // display topology so the virtual VGA stays the console.
            command.args([
                "-global",
                "q35-pcihost.pci-hole64-size=64G",
                "-device",
                &format!("vfio-pci,host={bdf},rombar=0"),
            ]);
        }
        command
    }

    fn write_qemu_argv_json(
        ctx: &RunContext,
        command: &Command,
        used_kvm: bool,
        timeout_seconds: u64,
        qemu_dir: &Path,
    ) -> Result<(), String> {
        let qemu_argv = command_argv(command);
        write_json(
            &ctx.work_dir.join("qemu-argv.json"),
            &json!({
                "argv": qemu_argv,
                "cwd": env::current_dir().map_err(|e| e.to_string())?.to_string_lossy(),
                "acceleration": if used_kvm { "KVM" } else { "TCG" },
                "timeout_seconds": timeout_seconds,
                "path_alias": (qemu_dir != ctx.work_dir).then(|| json!({
                    "path": qemu_dir,
                    "target": ctx.work_dir,
                })),
                "network": "disabled with -nic none; QMP uses a local Unix socket; optional gdbstub is loopback only",
            }),
        )
    }

    fn run_ovmf_boot_gate(ctx: &mut RunContext, tools: &Tools) -> Result<BootSuccess, String> {
        let OvmfPrep {
            qemu,
            vars_fd,
            used_kvm,
        } = prepare_ovmf_and_esp(ctx, tools)?;
        let timeout_seconds = if let Some(override_seconds) = ctx.timeout_override {
            override_seconds
        } else if ctx.gdb_port.is_some() {
            3600
        } else if used_kvm {
            25
        } else {
            60
        };
        if let Some(evidence) = ctx.evidence.as_mut() {
            evidence.acceleration = json!({
                "selected": if used_kvm { "KVM" } else { "TCG" },
                "forced_tcg": ctx.force_tcg || ctx.gdb_port.is_some(),
                "kvm_available": tools.kvm_available,
            });
            evidence.timeout_seconds = Some(timeout_seconds);
        }
        ctx.record_check(
            "mandatory QEMU/OVMF runtime available",
            true,
            &["versions.json", "OVMF_CODE.fd", "OVMF_VARS_TEMPLATE.fd"],
            json!({
                "acceleration": if used_kvm { "KVM" } else { "TCG" },
                "timeout_seconds": timeout_seconds,
            }),
        );

        if let Some(port) = ctx.gdb_port {
            let listener = TcpListener::bind(("127.0.0.1", port))
                .map_err(|e| format!("gdb loopback port 127.0.0.1:{port} is unavailable: {e}"))?;
            drop(listener);
            let instructions = gdb_instructions(&ctx.work_dir.join("ASKEL.EFI"), port);
            fs::write(ctx.work_dir.join("gdb.txt"), &instructions)
                .map_err(|e| format!("write gdb.txt: {e}"))?;
            print!("{instructions}");
        }

        let serial_log = ctx.work_dir.join("serial.log");
        let final_ppm = ctx.work_dir.join("screenshot-final.ppm");
        let failure_ppm = ctx.work_dir.join("screenshot-failure.ppm");
        let early_ppm = ctx.work_dir.join("screenshot-early.ppm");
        // The socket file physically lands at `work_dir/qmp.sock` (QEMU
        // resolves alias symlinks at bind time), so cleanup guards that
        // path. Wait/connect must use the same path QEMU was given: when
        // `work_dir` needed an alias (long or comma-bearing path) the
        // original path can exceed the 108-byte `sun_path` limit, and
        // `connect()` rejects it even though the socket exists.
        let _qmp_socket_guard = RemoveFileGuard(ctx.work_dir.join("qmp.sock"));
        let (qemu_dir, _qemu_alias_guard) = prepare_qemu_alias(&ctx.work_dir)?;
        let qmp_sock = qemu_dir.join("qmp.sock");
        let qemu_stderr = ctx.work_dir.join("qemu.stderr.log");
        let qemu_started = Instant::now();

        let mut command =
            build_qemu_command(&qemu, &qemu_dir, used_kvm, true, ctx.gdb_port, ctx.vfio_bdf.as_deref());
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(File::create(&qemu_stderr).map_err(|e| {
                format!("create {}: {e}", qemu_stderr.display())
            })?));
        write_qemu_argv_json(ctx, &command, used_kvm, timeout_seconds, &qemu_dir)?;

        let child = command
            .spawn()
            .map_err(|e| format!("spawn qemu-system-x86_64: {e}"))?;
        let mut child = ChildGuard::new(child);
        let boot_timeout = Duration::from_secs(timeout_seconds);
        let qmp_setup = wait_for_qmp(&mut child, &qmp_sock, qemu_started, boot_timeout)
            .and_then(|()| {
                QmpConnection::connect(
                    &qmp_sock,
                    &ctx.work_dir.join("qmp.jsonl"),
                    qemu_started + boot_timeout,
                )
            });

        let mut qmp = match qmp_setup {
            Ok(qmp) => qmp,
            Err(setup_error) => {
                let cleanup = child.terminate(None);
                ctx.record_check(
                    "QEMU child terminated and reaped",
                    cleanup.is_ok(),
                    &["qemu.stderr.log"],
                    json!({"error": cleanup.as_ref().err()}),
                );
                return Err(combine_boot_errors(setup_error, cleanup));
            }
        };

        let mut wait_result =
            match qmp.execute("qmp_capabilities", Value::Null, Duration::from_secs(5)) {
                Ok(_) => wait_for_shutdown(
                    &mut qmp,
                    child.child_mut()?,
                    &serial_log,
                    &early_ppm,
                    &ctx.work_dir.join("early-screenshot.json"),
                    qemu_started + boot_timeout,
                ),
                Err(error) => Err(BootWaitError::new(error)),
            };

        let serial_snapshot = fs::read_to_string(&serial_log).unwrap_or_default();
        write_json(
            &ctx.work_dir.join("serial-progress.json"),
            &serial_progress(&serial_snapshot),
        )?;

        if wait_result.is_ok() {
            let screenshot = capture_screenshot(&mut qmp, &final_ppm);
            write_json(
                &ctx.work_dir.join("final-screenshot.json"),
                &screenshot_metadata("final", &final_ppm, &screenshot),
            )?;
            if let Err(error) = screenshot {
                wait_result = Err(BootWaitError::new(error));
            }
        } else {
            let screenshot = capture_screenshot(&mut qmp, &failure_ppm);
            write_json(
                &ctx.work_dir.join("failure-screenshot.json"),
                &screenshot_metadata("failure", &failure_ppm, &screenshot),
            )?;
            if wait_result
                .as_ref()
                .err()
                .map(|error| error.timed_out)
                .unwrap_or(false)
            {
                let monitor = capture_monitor_state(&mut qmp, &serial_snapshot);
                write_json(&ctx.work_dir.join("monitor-state.json"), &monitor)?;
            }
        }

        let cleanup = child.terminate(Some(&mut qmp));
        ctx.record_check(
            "QEMU child terminated and reaped",
            cleanup.is_ok(),
            &["qmp.jsonl", "qemu.stderr.log"],
            json!({"error": cleanup.as_ref().err()}),
        );
        match wait_result {
            Ok(()) => {
                cleanup?;
                let elapsed_seconds = qemu_started.elapsed().as_secs_f64();
                ctx.record_check(
                    "QMP SHUTDOWN event received",
                    true,
                    &["qmp.jsonl", "serial.log", "qemu.stderr.log"],
                    json!({"event": "SHUTDOWN", "elapsed_seconds": elapsed_seconds}),
                );
                Ok(BootSuccess {
                    vars_fd,
                    serial_log,
                    final_ppm,
                    elapsed_seconds,
                    used_kvm,
                })
            }
            Err(error) => {
                let serial = fs::read_to_string(&serial_log).unwrap_or_default();
                let message = format!("{}; serial:\n{serial}", error.message);
                Err(combine_boot_errors(message, cleanup))
            }
        }
    }

    /// Result of a V70 fault-reboot scenario. The final serial facts are
    /// recomputed from the retained log by `validate_fault_reboot`; the
    /// observation loop's pass condition is authoritative for the reboot,
    /// this struct carries the evidence pointers and the display facts.
    struct FaultRebootOutcome {
        vars_fd: PathBuf,
        serial_log: PathBuf,
        elapsed_seconds: f64,
        used_kvm: bool,
        mechanisms: Vec<&'static str>,
    }

    fn run_fault_reboot_gate(
        ctx: &mut RunContext,
        tools: &Tools,
        fault: V70Fault,
    ) -> Result<FaultRebootOutcome, String> {
        let OvmfPrep {
            qemu,
            vars_fd,
            used_kvm,
        } = prepare_ovmf_and_esp(ctx, tools)?;
        // Default observation window: the fault fires shortly after the first
        // `efi_entry` (UART drains + 8042 pulse + 200 ms confirm spin, ~0.3 s),
        // then the machine resets, OVMF re-initializes, and a second
        // `efi_entry` must appear in the persistent serial log.
        let timeout_seconds = ctx
            .timeout_override
            .unwrap_or(if used_kvm { 45 } else { 120 });
        if let Some(evidence) = ctx.evidence.as_mut() {
            evidence.acceleration = json!({
                "selected": if used_kvm { "KVM" } else { "TCG" },
                "forced_tcg": ctx.force_tcg,
                "kvm_available": tools.kvm_available,
                "scenario": fault.boot_cfg_value(),
            });
            evidence.timeout_seconds = Some(timeout_seconds);
        }
        ctx.record_check(
            "mandatory QEMU/OVMF runtime available",
            true,
            &["versions.json", "OVMF_CODE.fd", "OVMF_VARS_TEMPLATE.fd"],
            json!({
                "acceleration": if used_kvm { "KVM" } else { "TCG" },
                "timeout_seconds": timeout_seconds,
                "scenario": fault.boot_cfg_value(),
            }),
        );

        let serial_log = ctx.work_dir.join("serial.log");
        let reboot_ppm = ctx.work_dir.join("screenshot-reboot.ppm");
        let failure_ppm = ctx.work_dir.join("screenshot-failure.ppm");
        // The socket file physically lands at `work_dir/qmp.sock` (QEMU
        // resolves alias symlinks at bind time), so cleanup guards that
        // path. Wait/connect must use the same path QEMU was given: when
        // `work_dir` needed an alias (long or comma-bearing path) the
        // original path can exceed the 108-byte `sun_path` limit, and
        // `connect()` rejects it even though the socket exists.
        let _qmp_socket_guard = RemoveFileGuard(ctx.work_dir.join("qmp.sock"));
        let (qemu_dir, _qemu_alias_guard) = prepare_qemu_alias(&ctx.work_dir)?;
        let qmp_sock = qemu_dir.join("qmp.sock");
        let qemu_stderr = ctx.work_dir.join("qemu.stderr.log");
        let qemu_started = Instant::now();

        // The fault scenario drops `-no-reboot` so a guest reset (8042 pulse,
        // or the terminal triple fault when the pulse does not land) is
        // observed as a reboot instead of being converted into the SHUTDOWN
        // path by QEMU. `-no-shutdown` stays so a stray shutdown cannot exit
        // QEMU silently; a QMP SHUTDOWN event inside the loop fails the
        // scenario instead.
        let mut command =
            build_qemu_command(&qemu, &qemu_dir, used_kvm, false, None, ctx.vfio_bdf.as_deref());
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(File::create(&qemu_stderr).map_err(|e| {
                format!("create {}: {e}", qemu_stderr.display())
            })?));
        write_qemu_argv_json(ctx, &command, used_kvm, timeout_seconds, &qemu_dir)?;

        let child = command
            .spawn()
            .map_err(|e| format!("spawn qemu-system-x86_64: {e}"))?;
        let mut child = ChildGuard::new(child);
        let boot_timeout = Duration::from_secs(timeout_seconds);
        let qmp_setup = wait_for_qmp(&mut child, &qmp_sock, qemu_started, boot_timeout)
            .and_then(|()| {
                QmpConnection::connect(
                    &qmp_sock,
                    &ctx.work_dir.join("qmp.jsonl"),
                    qemu_started + boot_timeout,
                )
            });
        let mut qmp = match qmp_setup {
            Ok(qmp) => qmp,
            Err(setup_error) => {
                let cleanup = child.terminate(None);
                ctx.record_check(
                    "QEMU child terminated and reaped",
                    cleanup.is_ok(),
                    &["qemu.stderr.log"],
                    json!({"error": cleanup.as_ref().err()}),
                );
                return Err(combine_boot_errors(setup_error, cleanup));
            }
        };

        let wait_result =
            match qmp.execute("qmp_capabilities", Value::Null, Duration::from_secs(5)) {
                Ok(_) => observe_fault_reboot(
                    &mut qmp,
                    child.child_mut()?,
                    &serial_log,
                    &reboot_ppm,
                    &ctx.work_dir.join("reboot-screenshot.json"),
                    fault,
                    qemu_started + boot_timeout,
                ),
                Err(error) => Err(BootWaitError::new(error)),
            };

        // The `-serial file:` chardev fd persists across machine resets, so
        // `serial.log` accumulates every boot's evidence; snapshot the fault
        // progress after the observation loop ends (or fails).
        let serial_snapshot = fs::read_to_string(&serial_log).unwrap_or_default();
        write_json(
            &ctx.work_dir.join("fault-progress.json"),
            &fault_progress(&serial_snapshot, fault),
        )?;

        if wait_result.is_err() {
            let screenshot = capture_screenshot(&mut qmp, &failure_ppm);
            write_json(
                &ctx.work_dir.join("failure-screenshot.json"),
                &screenshot_metadata("failure", &failure_ppm, &screenshot),
            )?;
        }

        let cleanup = child.terminate(Some(&mut qmp));
        ctx.record_check(
            "QEMU child terminated and reaped",
            cleanup.is_ok(),
            &["qmp.jsonl", "qemu.stderr.log"],
            json!({"error": cleanup.as_ref().err()}),
        );
        match wait_result {
            Ok(()) => {
                cleanup?;
                let elapsed_seconds = qemu_started.elapsed().as_secs_f64();
                let serial = fs::read_to_string(&serial_log).unwrap_or_default();
                let (_, _, _, mechanisms) = fault_serial_facts(&serial, fault);
                ctx.record_check(
                    "bounded-reset reboot observed on serial",
                    true,
                    &[
                        "serial.log",
                        "fault-progress.json",
                        "screenshot-reboot.ppm",
                        "qmp.jsonl",
                    ],
                    fault_progress(&serial, fault),
                );
                Ok(FaultRebootOutcome {
                    vars_fd,
                    serial_log,
                    elapsed_seconds,
                    used_kvm,
                    mechanisms,
                })
            }
            Err(error) => {
                let serial = fs::read_to_string(&serial_log).unwrap_or_default();
                let message = format!("{}; serial:\n{serial}", error.message);
                Err(combine_boot_errors(message, cleanup))
            }
        }
    }

    /// Observation loop for the fault scenario. It cannot reuse
    /// `wait_for_shutdown`: that treats `efi_panic` on serial as failure,
    /// which is correct for the completion gate and wrong here, because the
    /// panic is the injected subject. Pass condition: the injected fault
    /// marker, `efi_bounded_reset`, and at least two `efi_entry` events in the
    /// persistent serial log, followed by a 5 s grace period (the reboot loop
    /// is expected: the second boot re-reads the fault key). A QMP SHUTDOWN
    /// event inside the loop fails fast; so does an early QEMU exit.
    fn observe_fault_reboot(
        qmp: &mut QmpConnection,
        child: &mut Child,
        serial_log: &Path,
        reboot_ppm: &Path,
        reboot_metadata: &Path,
        fault: V70Fault,
        deadline: Instant,
    ) -> Result<(), BootWaitError> {
        let timeout_seconds = deadline.duration_since(Instant::now()).as_secs_f64();
        let mut grace_until: Option<Instant> = None;
        let mut reboot_captured = false;
        while Instant::now() < deadline {
            termination_checkpoint().map_err(BootWaitError::new)?;
            if qmp.shutdown_seen {
                return Err(BootWaitError::new(
                    "QMP SHUTDOWN event observed during the fault scenario; the bounded-reset ladder must end in a machine reset, not the shutdown path".into(),
                ));
            }
            if child
                .try_wait()
                .map_err(|e| BootWaitError::new(format!("query QEMU child: {e}")))?
                .is_some()
                && !qmp.shutdown_seen
            {
                return Err(BootWaitError::new(
                    "QEMU exited before the bounded-reset reboot evidence was observed".into(),
                ));
            }
            let serial = fs::read_to_string(serial_log).unwrap_or_default();
            let (efi_entry_count, fault_marker_seen, bounded_reset_seen, _) =
                fault_serial_facts(&serial, fault);
            if fault_marker_seen && bounded_reset_seen && efi_entry_count >= 2 {
                grace_until.get_or_insert_with(|| Instant::now() + Duration::from_secs(5));
                if !reboot_captured {
                    reboot_captured = true;
                    let screenshot = capture_screenshot(qmp, reboot_ppm);
                    let mut metadata = screenshot_metadata("reboot", reboot_ppm, &screenshot);
                    metadata["efi_entry_count"] = json!(efi_entry_count);
                    metadata["fault"] = json!(fault.boot_cfg_value());
                    write_json(reboot_metadata, &metadata).map_err(|e| {
                        BootWaitError::new(format!("write reboot screenshot metadata: {e}"))
                    })?;
                }
            }
            if let Some(grace) = grace_until {
                if Instant::now() >= grace {
                    qmp.poll().map_err(BootWaitError::new)?;
                    return Ok(());
                }
            }
            qmp.poll().map_err(BootWaitError::new)?;
        }
        let serial = fs::read_to_string(serial_log).unwrap_or_default();
        let (efi_entry_count, fault_marker_seen, bounded_reset_seen, _) =
            fault_serial_facts(&serial, fault);
        Err(BootWaitError::timeout(format!(
            "timed out after {:.1}s observing the fault={} reboot: fault_marker_seen={fault_marker_seen}, efi_bounded_reset_seen={bounded_reset_seen}, efi_entry_count={efi_entry_count} (need >= 2)",
            timeout_seconds,
            fault.boot_cfg_value(),
        )))
    }

    fn fault_serial_facts(serial: &str, fault: V70Fault) -> (usize, bool, bool, Vec<&'static str>) {
        let efi_entry_count = serial.matches("{\"event\":\"efi_entry\"}").count();
        let fault_marker_seen = serial.contains(fault.fault_marker());
        let bounded_reset_seen = serial.contains("{\"event\":\"efi_bounded_reset\"");
        let mechanisms = ["kbd8042", "triple_fault"]
            .into_iter()
            .filter(|mechanism| serial.contains(&format!("\"mechanism\":\"{mechanism}\"")))
            .collect();
        (
            efi_entry_count,
            fault_marker_seen,
            bounded_reset_seen,
            mechanisms,
        )
    }

    fn fault_progress(serial: &str, fault: V70Fault) -> Value {
        let (efi_entry_count, fault_marker_seen, bounded_reset_seen, mechanisms) =
            fault_serial_facts(serial, fault);
        json!({
            "fault": fault.boot_cfg_value(),
            "fault_marker": fault.fault_marker(),
            "efi_entry_count": efi_entry_count,
            "efi_entry_required": 2,
            "fault_marker_seen": fault_marker_seen,
            "efi_bounded_reset_seen": bounded_reset_seen,
            "mechanisms_observed": mechanisms,
            "serial_log_remains_authoritative": true,
        })
    }

    fn validate_fault_reboot(
        ctx: &mut RunContext,
        askel_host: &Path,
        outcome: &FaultRebootOutcome,
    ) -> Result<(), String> {
        ctx.set_gate("fault-reboot-assertions");
        let fault = ctx
            .fault
            .ok_or("validate_fault_reboot without a configured fault")?;
        let serial = fs::read_to_string(&outcome.serial_log)
            .map_err(|e| format!("read serial log {}: {e}", outcome.serial_log.display()))?;
        let (efi_entry_count, fault_marker_seen, bounded_reset_seen, _mechanisms) =
            fault_serial_facts(&serial, fault);

        ctx.record_check(
            &format!(
                "injected fault={} marker present in serial",
                fault.boot_cfg_value()
            ),
            fault_marker_seen,
            &["serial.log", "fault-progress.json"],
            fault_progress(&serial, fault),
        );
        if !fault_marker_seen {
            return Err(format!(
                "V70 fault={} scenario: marker `{}` absent from serial.log; the injected fault never fired",
                fault.boot_cfg_value(),
                fault.fault_marker()
            ));
        }
        ctx.record_check(
            "efi_bounded_reset event present in serial",
            bounded_reset_seen,
            &["serial.log", "fault-progress.json"],
            fault_progress(&serial, fault),
        );
        if !bounded_reset_seen {
            return Err(
                "V70 fault scenario: efi_bounded_reset absent from serial.log".into(),
            );
        }
        ctx.record_check(
            "efi_entry count >= 2 (machine actually rebooted)",
            efi_entry_count >= 2,
            &["serial.log", "fault-progress.json"],
            fault_progress(&serial, fault),
        );
        if efi_entry_count < 2 {
            return Err(format!(
                "V70 fault scenario: efi_entry count {efi_entry_count} < 2; the ladder did not produce an observed reboot"
            ));
        }
        let receipt_free_serial = !serial.contains("ASKEL_EFI_RECEIPT ");
        ctx.record_check(
            "no ASKEL_EFI_RECEIPT in serial (injected runs never reach the step-9 receipt write)",
            receipt_free_serial,
            &["serial.log"],
            json!({"contains_receipt_marker": !receipt_free_serial}),
        );
        if !receipt_free_serial {
            return Err(
                "V70 fault scenario: ASKEL_EFI_RECEIPT present in serial; the fault fired after the receipt write"
                    .into(),
            );
        }

        // Negative NVRAM assertion: the injected run must not have persisted
        // an AskelReceipt. `askel-host efi-receipt` exits non-zero when the
        // variable or its JSON is absent (run_efi_receipt's Err propagates
        // through main's `?` to process::exit(EXIT_ERROR)).
        let receipt_output = Command::new(askel_host)
            .args(["efi-receipt", "--ovmf-vars"])
            .arg(&outcome.vars_fd)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        let fault_receipt = ctx.work_dir.join("fault-receipt.json");
        let fault_receipt_stderr = ctx.work_dir.join("fault-receipt.stderr.log");
        // save_command_json tolerates non-JSON stdout by writing the
        // envelope; a parse error here is expected (the receipt is absent)
        // and is not a gate failure. The exit code is the assertion.
        let _ = save_command_json(&fault_receipt, &fault_receipt_stderr, &receipt_output);
        let receipt_absent = !receipt_output.status.success();
        ctx.record_check(
            "injected run persisted no AskelReceipt NVRAM variable",
            receipt_absent,
            &["fault-receipt.json", "fault-receipt.stderr.log", "OVMF_VARS.fd"],
            json!({
                "efi_receipt_exit_code": receipt_output.status.code(),
                "stderr": String::from_utf8_lossy(&receipt_output.stderr),
            }),
        );
        if !receipt_absent {
            return Err(
                "V70 fault scenario: askel-host efi-receipt found an AskelReceipt in OVMF_VARS despite the fault firing before the receipt write"
                    .into(),
            );
        }
        Ok(())
    }

    fn build_esp_image(
        ctx: &RunContext,
        esp_img: &Path,
        mkfs: &Path,
        mmd: &Path,
        mcopy: &Path,
    ) -> Result<(), String> {
        let file = File::create(esp_img).map_err(|e| format!("create esp.img: {e}"))?;
        file.set_len(64 * 1024 * 1024)
            .map_err(|e| format!("truncate esp.img: {e}"))?;
        let mut log = Vec::new();
        let mkfs_output = Command::new(mkfs)
            .args(["-F", "32", "-n", "ASKEL_ESP", "-i", "41534B45"])
            .arg(esp_img)
            .env("SOURCE_DATE_EPOCH", "0")
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("run mkfs.vfat: {e}"))?;
        append_command_output(&mut log, "mkfs.vfat", &mkfs_output);
        if !mkfs_output.status.success() {
            fs::write(ctx.work_dir.join("esp-build.log"), &log).map_err(|e| e.to_string())?;
            return Err(format!(
                "mkfs.vfat failed: {}",
                String::from_utf8_lossy(&mkfs_output.stderr)
            ));
        }

        for directory in ["::EFI", "::EFI/BOOT", "::EFI/askel"] {
            let output = Command::new(mmd)
                .arg("-i")
                .arg(esp_img)
                .arg(directory)
                .env("SOURCE_DATE_EPOCH", "0")
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("mmd {directory}: {e}"))?;
            append_command_output(&mut log, &format!("mmd {directory}"), &output);
            if !output.status.success() {
                fs::write(ctx.work_dir.join("esp-build.log"), &log).map_err(|e| e.to_string())?;
                return Err(format!("mmd {directory} failed"));
            }
        }

        let staged = ctx.work_dir.join("esp/EFI/askel");
        let staged_efi = staged.join("ASKEL.EFI");
        let staged_cfg = staged.join("boot.cfg");
        let staged_bundle = staged.join("gb202-fw-bundle.bin");
        for source in [&staged_efi, &staged_cfg, &staged_bundle] {
            pin_fat_timestamp(source)?;
        }
        for (source, destination) in [
            (&staged_efi, "::EFI/BOOT/BOOTX64.EFI"),
            (&staged_efi, "::EFI/askel/ASKEL.EFI"),
            (&staged_cfg, "::EFI/askel/boot.cfg"),
            (&staged_bundle, "::EFI/askel/gb202-fw-bundle.bin"),
        ] {
            let output = Command::new(mcopy)
                .arg("-m")
                .arg("-i")
                .arg(esp_img)
                .arg(source)
                .arg(destination)
                .env("SOURCE_DATE_EPOCH", "0")
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("mcopy {destination}: {e}"))?;
            append_command_output(&mut log, &format!("mcopy {destination}"), &output);
            if !output.status.success() {
                fs::write(ctx.work_dir.join("esp-build.log"), &log).map_err(|e| e.to_string())?;
                return Err(format!(
                    "mcopy {} -> {destination} failed: {}",
                    source.display(),
                    String::from_utf8_lossy(&output.stderr)
                ));
            }
        }
        fs::write(ctx.work_dir.join("esp-build.log"), &log)
            .map_err(|e| format!("write esp-build.log: {e}"))?;
        Ok(())
    }

    fn pin_fat_timestamp(path: &Path) -> Result<(), String> {
        let file = fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| format!("open {} for timestamp: {e}", path.display()))?;
        file.set_modified(UNIX_EPOCH + Duration::from_secs(315_532_800))
            .map_err(|e| format!("set {} timestamp: {e}", path.display()))
    }

    fn gdb_instructions(efi: &Path, port: u16) -> String {
        format!(
            "GDB attach instructions (manual mode; no source-level symbol claim):\n  gdb -nx {}\n  (gdb) target remote 127.0.0.1:{}\n  (gdb) info registers\n  (gdb) x/16i $rip\n  (gdb) info files\n  (gdb) break *ENTRY_ADDRESS  # substitute the entry reported by info files\n  (gdb) continue\n  (gdb) delete breakpoints\n  (gdb) detach\n",
            efi.display(),
            port
        )
    }

    fn prepare_qemu_alias(work_dir: &Path) -> Result<(PathBuf, Option<RemoveFileGuard>), String> {
        // QEMU rejects a QMP unix socket path of 108 bytes or more (the
        // `sockaddr_un.sun_path` limit), and commas break QEMU's argument
        // quoting. Deep artifact directories - the per-scenario subdirectories
        // V70 adds, or a long `--artifact-dir` - can push `work_dir/qmp.sock`
        // over the limit, so alias those through a short /tmp symlink too.
        // A path that fits keeps using `work_dir` directly, so existing
        // gates' argv stays byte-identical in the normal case.
        let needs_alias = work_dir.to_string_lossy().contains(',')
            || work_dir.as_os_str().len() + "/qmp.sock".len() > 107;
        if !needs_alias {
            return Ok((work_dir.to_path_buf(), None));
        }
        let alias = env::temp_dir().join(format!(
            "askel-qmp-{}-{}",
            std::process::id(),
            unique_nanos()?
        ));
        if alias.to_string_lossy().contains(',') {
            return Err(format!(
                "QEMU temporary directory contains a comma: {}",
                alias.display()
            ));
        }
        std::os::unix::fs::symlink(work_dir, &alias)
            .map_err(|e| format!("create QEMU path alias {}: {e}", alias.display()))?;
        let cleanup = RemoveFileGuard(alias.clone());
        Ok((alias, Some(cleanup)))
    }

    fn command_argv(command: &Command) -> Vec<String> {
        std::iter::once(command.get_program())
            .chain(command.get_args())
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect()
    }

    struct RemoveFileGuard(PathBuf);

    impl Drop for RemoveFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    struct ChildGuard {
        child: Option<Child>,
    }

    impl ChildGuard {
        fn new(child: Child) -> Self {
            Self { child: Some(child) }
        }

        fn child_mut(&mut self) -> Result<&mut Child, String> {
            self.child
                .as_mut()
                .ok_or_else(|| "QEMU child is no longer tracked".into())
        }

        fn terminate(&mut self, qmp: Option<&mut QmpConnection>) -> Result<(), String> {
            let Some(child) = self.child.as_mut() else {
                return Ok(());
            };
            if child
                .try_wait()
                .map_err(|e| format!("query QEMU child state: {e}"))?
                .is_none()
            {
                if let Some(qmp) = qmp {
                    let _ = qmp.execute("quit", Value::Null, Duration::from_secs(2));
                }
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    if child
                        .try_wait()
                        .map_err(|e| format!("wait for QEMU child: {e}"))?
                        .is_some()
                    {
                        break;
                    }
                    if Instant::now() >= deadline {
                        child.kill().map_err(|e| format!("kill QEMU child: {e}"))?;
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
            }
            child.wait().map_err(|e| format!("reap QEMU child: {e}"))?;
            self.child = None;
            Ok(())
        }
    }

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(child) = self.child.as_mut() {
                let _ = child.kill();
                let _ = child.wait();
            }
            self.child = None;
        }
    }

    fn wait_for_qmp(
        child: &mut ChildGuard,
        socket: &Path,
        started: Instant,
        boot_timeout: Duration,
    ) -> Result<(), String> {
        let deadline = (started + boot_timeout).min(Instant::now() + Duration::from_secs(10));
        while !socket.exists() {
            termination_checkpoint()?;
            if child
                .child_mut()?
                .try_wait()
                .map_err(|e| format!("query QEMU while waiting for QMP: {e}"))?
                .is_some()
            {
                return Err("QEMU exited before creating its QMP socket".into());
            }
            if Instant::now() >= deadline {
                return Err("timed out waiting for QEMU QMP socket".into());
            }
            thread::sleep(Duration::from_millis(25));
        }
        Ok(())
    }

    enum QmpRead {
        Message(Value),
        Timeout,
        Eof,
    }

    struct QmpConnection {
        stream: UnixStream,
        buffer: Vec<u8>,
        log: File,
        next_id: u64,
        shutdown_seen: bool,
    }

    impl QmpConnection {
        fn connect(socket: &Path, log_path: &Path, deadline: Instant) -> Result<Self, String> {
            let stream = loop {
                termination_checkpoint()?;
                match UnixStream::connect(socket) {
                    Ok(stream) => break stream,
                    Err(error)
                        if error.kind() == std::io::ErrorKind::ConnectionRefused
                            && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => return Err(format!("connect QMP: {error}")),
                }
            };
            stream
                .set_read_timeout(Some(Duration::from_millis(100)))
                .map_err(|e| e.to_string())?;
            stream
                .set_write_timeout(Some(Duration::from_secs(3)))
                .map_err(|e| e.to_string())?;
            let log = File::create(log_path)
                .map_err(|e| format!("create QMP log {}: {e}", log_path.display()))?;
            let mut qmp = Self {
                stream,
                buffer: Vec::new(),
                log,
                next_id: 0,
                shutdown_seen: false,
            };
            match qmp.next_message(Instant::now() + Duration::from_secs(5))? {
                QmpRead::Message(greeting) if greeting.get("QMP").is_some() => Ok(qmp),
                QmpRead::Message(other) => Err(format!("invalid QMP greeting: {other}")),
                QmpRead::Timeout => Err("timed out waiting for QMP greeting".into()),
                QmpRead::Eof => Err("QEMU closed QMP before its greeting".into()),
            }
        }

        fn log_message(&mut self, direction: &str, message: &Value) {
            let entry = json!({
                "timestamp_unix_ms": unix_millis(SystemTime::now()),
                "direction": direction,
                "message": message,
            });
            if serde_json::to_writer(&mut self.log, &entry).is_ok() {
                let _ = self.log.write_all(b"\n");
                let _ = self.log.flush();
            }
        }

        fn next_message(&mut self, deadline: Instant) -> Result<QmpRead, String> {
            let mut scratch = [0u8; 4096];
            loop {
                if let Some(newline) = self.buffer.iter().position(|byte| *byte == b'\n') {
                    let line: Vec<u8> = self.buffer.drain(..=newline).collect();
                    let line = &line[..line.len() - 1];
                    let message: Value = serde_json::from_slice(line).map_err(|e| {
                        format!("parse QMP JSON line {}: {e}", String::from_utf8_lossy(line))
                    })?;
                    self.log_message("rx", &message);
                    if message.get("event").and_then(Value::as_str) == Some("SHUTDOWN") {
                        self.shutdown_seen = true;
                    }
                    return Ok(QmpRead::Message(message));
                }
                if Instant::now() >= deadline {
                    return Ok(QmpRead::Timeout);
                }
                match self.stream.read(&mut scratch) {
                    Ok(0) => return Ok(QmpRead::Eof),
                    Ok(read) => {
                        self.buffer.extend_from_slice(&scratch[..read]);
                        if self.buffer.len() > 16 * 1024 * 1024 {
                            return Err(
                                "QMP receive buffer exceeded 16 MiB without a newline".into()
                            );
                        }
                    }
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            || error.kind() == std::io::ErrorKind::TimedOut => {}
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                        if termination_requested() {
                            return Err("termination signal received; cleaning up the run".into());
                        }
                    }
                    Err(error) => return Err(format!("read QMP: {error}")),
                }
            }
        }

        fn execute(
            &mut self,
            command: &str,
            arguments: Value,
            timeout: Duration,
        ) -> Result<Value, String> {
            self.next_id += 1;
            let id = format!("askel-{}", self.next_id);
            let mut request = json!({"execute": command, "id": id});
            if !arguments.is_null() {
                request["arguments"] = arguments;
            }
            self.log_message("tx", &request);
            let mut encoded = serde_json::to_vec(&request).map_err(|e| e.to_string())?;
            encoded.push(b'\n');
            self.stream
                .write_all(&encoded)
                .map_err(|e| format!("QMP {command} write: {e}"))?;
            self.stream
                .flush()
                .map_err(|e| format!("QMP {command} flush: {e}"))?;
            let deadline = Instant::now() + timeout;
            loop {
                match self.next_message(deadline)? {
                    QmpRead::Message(message) if message["id"].as_str() == Some(id.as_str()) => {
                        if let Some(error) = message.get("error") {
                            return Err(format!("QMP {command} returned error: {error}"));
                        }
                        return Ok(message.get("return").cloned().unwrap_or(Value::Null));
                    }
                    QmpRead::Message(_) => {}
                    QmpRead::Timeout => return Err(format!("QMP {command} timed out")),
                    QmpRead::Eof => return Err(format!("QMP {command} reached EOF")),
                }
            }
        }

        fn poll(&mut self) -> Result<(), String> {
            match self.next_message(Instant::now() + Duration::from_millis(100))? {
                QmpRead::Eof => Err("QMP reached EOF before a SHUTDOWN event".into()),
                QmpRead::Message(_) | QmpRead::Timeout => Ok(()),
            }
        }
    }

    struct BootWaitError {
        message: String,
        timed_out: bool,
    }

    impl BootWaitError {
        fn new(message: String) -> Self {
            Self {
                message,
                timed_out: false,
            }
        }

        fn timeout(message: String) -> Self {
            Self {
                message,
                timed_out: true,
            }
        }
    }

    fn wait_for_shutdown(
        qmp: &mut QmpConnection,
        child: &mut Child,
        serial_log: &Path,
        early_ppm: &Path,
        early_metadata: &Path,
        deadline: Instant,
    ) -> Result<(), BootWaitError> {
        let timeout_seconds = deadline.duration_since(Instant::now()).as_secs_f64();
        let mut early_attempted = false;
        while Instant::now() < deadline {
            termination_checkpoint().map_err(BootWaitError::new)?;
            if qmp.shutdown_seen {
                return Ok(());
            }
            if child
                .try_wait()
                .map_err(|e| BootWaitError::new(format!("query QEMU child: {e}")))?
                .is_some()
                && !qmp.shutdown_seen
            {
                return Err(BootWaitError::new(
                    "QEMU exited without a parsed QMP SHUTDOWN event".into(),
                ));
            }
            let serial = fs::read_to_string(serial_log).unwrap_or_default();
            if serial.contains("efi_fatal") || serial.contains("efi_panic") {
                return Err(BootWaitError::new(
                    "ASKEL.EFI reported a fatal error or panic on serial".into(),
                ));
            }
            if !early_attempted {
                if let Some((marker, offset)) = early_serial_marker(&serial) {
                    early_attempted = true;
                    let screenshot = capture_screenshot(qmp, early_ppm);
                    let mut metadata = screenshot_metadata("early", early_ppm, &screenshot);
                    metadata["serial_marker"] = Value::String(marker.into());
                    metadata["serial_byte_offset"] = json!(offset);
                    write_json(early_metadata, &metadata).map_err(|e| {
                        BootWaitError::new(format!("write early screenshot metadata: {e}"))
                    })?;
                }
            }
            qmp.poll().map_err(BootWaitError::new)?;
        }
        if qmp.shutdown_seen {
            Ok(())
        } else {
            let serial = fs::read_to_string(serial_log).unwrap_or_default();
            let last_stage = last_observed_stage(&serial).unwrap_or("none");
            Err(BootWaitError::timeout(format!(
                "timed out waiting for ASKEL.EFI ResetSystem(EfiResetShutdown) after {:.1}s; last_observed_stage={last_stage}",
                timeout_seconds
            )))
        }
    }

    const SERIAL_STAGES: &[(&str, &str)] = &[
        ("efi_entry", "efi_entry"),
        ("GOP", "[GOP ]"),
        ("ESP", "[ESP ]"),
        ("MCFG", "[MCFG]"),
        ("EBS", "[EBS ]"),
        ("IDT", "[IDT ]"),
        ("DONE", "[DONE]"),
        ("RECEIPT", "ASKEL_EFI_RECEIPT "),
    ];

    fn serial_progress(serial: &str) -> Value {
        let markers: Vec<Value> = SERIAL_STAGES
            .iter()
            .map(|(name, marker)| {
                json!({
                    "stage": name,
                    "marker": marker,
                    "byte_offset": serial.find(marker),
                })
            })
            .collect();
        json!({
            "last_observed_stage": last_observed_stage(serial),
            "markers": markers,
            "serial_log_remains_authoritative": true,
        })
    }

    fn last_observed_stage(serial: &str) -> Option<&'static str> {
        SERIAL_STAGES
            .iter()
            .filter(|(_, marker)| serial.contains(marker))
            .map(|(name, _)| *name)
            .last()
    }

    fn early_serial_marker(serial: &str) -> Option<(&'static str, usize)> {
        let gop = serial.find("[GOP ]").map(|offset| ("[GOP ]", offset));
        let esp = serial.find("[ESP ]").map(|offset| ("[ESP ]", offset));
        match (gop, esp) {
            (Some(gop), Some(esp)) => Some(if gop.1 <= esp.1 { gop } else { esp }),
            (Some(gop), None) => Some(gop),
            (None, Some(esp)) => Some(esp),
            (None, None) => None,
        }
    }

    fn capture_screenshot(qmp: &mut QmpConnection, destination: &Path) -> Result<(), String> {
        qmp.execute(
            "screendump",
            json!({"filename": destination.to_string_lossy()}),
            Duration::from_secs(5),
        )
        .map_err(|e| format!("QMP screendump: {e}"))?;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if fs::metadata(destination)
                .map(|metadata| metadata.is_file() && metadata.len() > 0)
                .unwrap_or(false)
            {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(40));
        }
        Err(format!(
            "QMP screendump returned but {} was not created",
            destination.display()
        ))
    }

    fn screenshot_metadata(kind: &str, path: &Path, result: &Result<(), String>) -> Value {
        json!({
            "kind": kind,
            "path": path.file_name().map(|name| name.to_string_lossy()),
            "captured": result.is_ok(),
            "error": result.as_ref().err(),
            "serial_log_remains_authoritative": true,
        })
    }

    fn capture_monitor_state(qmp: &mut QmpConnection, serial: &str) -> Value {
        let status = qmp.execute("query-status", Value::Null, Duration::from_secs(3));
        let registers = qmp.execute(
            "human-monitor-command",
            json!({"command-line": "info registers"}),
            Duration::from_secs(3),
        );
        let monitor_status = qmp.execute(
            "human-monitor-command",
            json!({"command-line": "info status"}),
            Duration::from_secs(3),
        );
        json!({
            "query_status": command_result_json(status),
            "info_registers": command_result_json(registers),
            "info_status": command_result_json(monitor_status),
            "last_observed_stage": last_observed_stage(serial),
            "serial_progress": serial_progress(serial),
        })
    }

    fn command_result_json(result: Result<Value, String>) -> Value {
        match result {
            Ok(value) => json!({"status": "PASS", "return": value}),
            Err(error) => json!({"status": "FAIL", "error": error}),
        }
    }

    fn combine_boot_errors(original: String, cleanup: Result<(), String>) -> String {
        match cleanup {
            Ok(()) => original,
            Err(cleanup) => format!("{original}; QEMU cleanup also failed: {cleanup}"),
        }
    }

    fn parse_serial_receipt(serial: &str) -> Result<(bool, Value), String> {
        let line = serial
            .lines()
            .filter(|line| line.starts_with("ASKEL_EFI_RECEIPT "))
            .last()
            .ok_or_else(|| "missing ASKEL_EFI_RECEIPT line in serial.log".to_string())?;
        let payload = line
            .strip_prefix("ASKEL_EFI_RECEIPT ")
            .ok_or_else(|| "invalid serial receipt prefix".to_string())?;
        let (nvram_ok, json_text) = payload
            .split_once(' ')
            .ok_or_else(|| "serial receipt is missing nvram_ok or JSON payload".to_string())?;
        let nvram_ok = match nvram_ok {
            "nvram_ok=true" => true,
            "nvram_ok=false" => false,
            other => return Err(format!("invalid serial receipt nvram_ok field `{other}`")),
        };
        let receipt = serde_json::from_str(json_text)
            .map_err(|e| format!("parse serial AskelReceipt JSON: {e}"))?;
        Ok((nvram_ok, receipt))
    }

    fn validate_serial_observability(
        ctx: &mut RunContext,
        serial: &str,
        nvram_receipt: &Value,
    ) -> Result<(), String> {
        let mut cursor = 0usize;
        for (stage, marker) in SERIAL_STAGES {
            let offset = serial[cursor..]
                .find(marker)
                .map(|relative| cursor + relative);
            ctx.record_check(
                &format!("serial stage {stage}"),
                offset.is_some(),
                &["serial.log", "serial-progress.json"],
                json!({"marker": marker, "byte_offset": offset, "required_order": true}),
            );
            let offset = offset.ok_or_else(|| {
                format!(
                    "{} serial observability assertion failed: missing {marker} at or after byte {cursor}",
                    frontend_label(ctx.frontend)
                )
            })?;
            cursor = offset + marker.len();
        }

        match parse_serial_receipt(serial) {
            Ok((nvram_ok, serial_receipt)) => {
                let matches = nvram_ok && &serial_receipt == nvram_receipt;
                ctx.record_check(
                    "serial receipt matches persisted NVRAM receipt",
                    matches,
                    &["serial.log", "receipt.json", "receipt-raw.json"],
                    json!({
                        "nvram_ok": nvram_ok,
                        "serial_receipt": serial_receipt,
                        "nvram_receipt": nvram_receipt,
                    }),
                );
                if !matches {
                    return Err(
                        "serial receipt was not nvram_ok=true or differed from the NVRAM receipt"
                            .into(),
                    );
                }
                Ok(())
            }
            Err(error) => {
                ctx.record_check(
                    "serial receipt matches persisted NVRAM receipt",
                    false,
                    &["serial.log", "receipt-raw.json"],
                    json!({"error": error}),
                );
                Err(error)
            }
        }
    }

    fn validate_boot(
        ctx: &mut RunContext,
        askel_host: &Path,
        boot: &BootSuccess,
    ) -> Result<ValidatedBoot, String> {
        ctx.set_gate("gop-receipt-assertions");
        let ppm_bytes = fs::read(&boot.final_ppm)
            .map_err(|e| format!("read GOP screendump {}: {e}", boot.final_ppm.display()))?;
        let ppm =
            parse_ppm_p6(&ppm_bytes).ok_or_else(|| "invalid GOP P6 PPM header".to_string())?;
        let (gop_width, gop_height, rgb) = (ppm.width, ppm.height, ppm.rgb);
        if gop_width < 640 || gop_height < 480 {
            ctx.record_check(
                "GOP framebuffer dimensions",
                false,
                &["screenshot-final.ppm"],
                json!({"width": gop_width, "height": gop_height}),
            );
            return Err(format!(
                "unexpected GOP dimensions {gop_width}x{gop_height}"
            ));
        }
        let mut emerald_pixels = 0usize;
        let mut bright_text_pixels = 0usize;
        for pixel in rgb.chunks_exact(3) {
            let (red, green, blue) = (pixel[0], pixel[1], pixel[2]);
            if green > 170 && green > red.saturating_add(35) {
                emerald_pixels += 1;
            }
            if red > 150 && green > 150 && blue > 150 {
                bright_text_pixels += 1;
            }
        }
        let pixels_ok = emerald_pixels >= 5_000 && bright_text_pixels >= 1_000;
        ctx.record_check(
            "GOP banner and glyph pixels",
            pixels_ok,
            &["screenshot-final.ppm"],
            json!({
                "width": gop_width,
                "height": gop_height,
                "emerald_pixels": emerald_pixels,
                "bright_text_pixels": bright_text_pixels,
            }),
        );
        if !pixels_ok {
            return Err(format!(
                "GOP framebuffer missing rendered banner/glyph pixels (emerald={emerald_pixels}, text={bright_text_pixels})"
            ));
        }

        let receipt_output = Command::new(askel_host)
            .args(["efi-receipt", "--ovmf-vars"])
            .arg(&boot.vars_fd)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        let receipt_outer = save_command_json(
            &ctx.work_dir.join("receipt.json"),
            &ctx.work_dir.join("receipt.stderr.log"),
            &receipt_output,
        )?;
        if !receipt_output.status.success() {
            let serial = fs::read_to_string(&boot.serial_log).unwrap_or_default();
            return Err(format!(
                "askel-host efi-receipt --ovmf-vars failed:\nstderr: {}\nserial:\n{serial}",
                String::from_utf8_lossy(&receipt_output.stderr)
            ));
        }
        let raw_receipt = receipt_outer["raw_receipt_json"]
            .as_str()
            .ok_or("missing raw_receipt_json in efi-receipt output")?;
        let receipt: Value = serde_json::from_str(raw_receipt)
            .map_err(|e| format!("parse inner AskelReceipt JSON: {e}"))?;
        write_json(&ctx.work_dir.join("receipt-raw.json"), &receipt)?;
        if matches!(
            ctx.frontend,
            Frontend::V68 | Frontend::V70 | Frontend::V71
        ) {
            let serial = fs::read_to_string(&boot.serial_log).map_err(|e| {
                format!(
                    "read serial log for {} stage assertions: {e}",
                    frontend_label(ctx.frontend)
                )
            })?;
            validate_serial_observability(ctx, &serial, &receipt)?;
            if ctx.frontend == Frontend::V70 {
                // Completion scenario: the bounded-reset ladder must NOT fire
                // on the normal path. ResetSystem(Shutdown) hands control to
                // OVMF and the QMP SHUTDOWN path ends the run; if ResetSystem
                // ever returned, ASKEL.EFI would log the status and escalate,
                // and this check would catch it.
                let ladder_events = serial.contains("efi_bounded_reset")
                    || serial.contains("efi_reset_system_returned");
                ctx.record_check(
                    "normal completion path emitted no bounded-reset ladder events",
                    !ladder_events,
                    &["serial.log"],
                    json!({
                        "efi_bounded_reset": serial.contains("efi_bounded_reset"),
                        "efi_reset_system_returned": serial.contains("efi_reset_system_returned"),
                    }),
                );
                if ladder_events {
                    return Err(
                        "V70 completion scenario: bounded-reset ladder events observed on the normal path"
                            .into(),
                    );
                }
            }
        }

        let mut checks: Vec<(String, bool)> = Vec::new();
        checks.push((
            "status == PASS".to_string(),
            receipt["status"].as_str() == Some("PASS"),
        ));
        // bundle_bytes: V67/V68/V70 assert the synthetic 8192-byte probe;
        // V71 asserts the real firmware bundle staged byte-exactly.
        let bundle_label;
        let bundle_passed;
        if ctx.frontend == Frontend::V71 {
            let expected = fs::metadata(ctx.work_dir.join("gb202-fw-bundle.bin"))
                .map(|m| m.len())
                .ok();
            bundle_label = format!("bundle_bytes == {}", expected.unwrap_or(0));
            bundle_passed = expected.is_some() && receipt["bundle_bytes"].as_u64() == expected;
        } else {
            bundle_label = "bundle_bytes == 8192".to_string();
            bundle_passed = receipt["bundle_bytes"].as_u64() == Some(8192);
        }
        checks.push((bundle_label, bundle_passed));
        checks.push((
            "gop_glyphs >= 300".to_string(),
            receipt["gop_glyphs"].as_u64().unwrap_or(0) >= 300,
        ));
        checks.push((
            "mcfg_segments >= 1".to_string(),
            receipt["mcfg_segments"].as_u64().unwrap_or(0) >= 1,
        ));
        checks.push((
            "protected_displays >= 1".to_string(),
            receipt["protected_displays"].as_u64().unwrap_or(0) >= 1,
        ));
        checks.push((
            "exit_boot_services == true".to_string(),
            receipt["exit_boot_services"].as_bool() == Some(true),
        ));
        checks.push((
            "total_ram_mib >= 4096 (>4 GiB map)".to_string(),
            receipt["total_ram_mib"].as_u64().unwrap_or(0) >= 4096,
        ));
        checks.push((
            "high_ram_canary_ok == true".to_string(),
            receipt["high_ram_canary_ok"].as_bool() == Some(true),
        ));
        checks.push((
            "traps_caught == 3".to_string(),
            receipt["traps_caught"].as_u64() == Some(3),
        ));
        checks.push((
            "idt_de == true".to_string(),
            receipt["idt_de"].as_bool() == Some(true),
        ));
        checks.push((
            "idt_ud == true".to_string(),
            receipt["idt_ud"].as_bool() == Some(true),
        ));
        checks.push((
            "idt_pf == true".to_string(),
            receipt["idt_pf"].as_bool() == Some(true),
        ));
        if ctx.frontend == Frontend::V71 {
            // B1.2 receipt contract (docs/baremetal-gates.md gate B1.2 and
            // docs/b12-safe-test-strategy.md pass criteria): MCFG ECAM
            // discovery, FSP -> GSP-RM boot, the V6/V7/V31 stages including
            // hardware CoW, and exactly one GB202 visible to the guest (the
            // vfio target). The staged `--require-gpu --require-v31` already
            // folds attempted + stage_d into `status == PASS`; these
            // per-field checks pin down which field failed when it does.
            let ecam0 = receipt["mcfg_ecam0"]
                .as_str()
                .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok());
            checks.push((
                "mcfg_ecam0 != 0 (MCFG ECAM discovery, not 0xCF8 alone)".to_string(),
                ecam0.unwrap_or(0) != 0,
            ));
            checks.push((
                "gb202_count == 1 (exactly one GB202 visible to the guest)".to_string(),
                receipt["gb202_count"].as_u64() == Some(1),
            ));
            checks.push((
                "gb202_attempted == true".to_string(),
                receipt["gb202_attempted"].as_bool() == Some(true),
            ));
            checks.push((
                "gb202_gsp_init_done == true (FSP -> GSP-RM)".to_string(),
                receipt["gb202_gsp_init_done"].as_bool() == Some(true),
            ));
            checks.push((
                "gb202_stage_b == true (V6)".to_string(),
                receipt["gb202_stage_b"].as_bool() == Some(true),
            ));
            checks.push((
                "gb202_stage_c == true (V7)".to_string(),
                receipt["gb202_stage_c"].as_bool() == Some(true),
            ));
            checks.push((
                "gb202_stage_d_v31 == true (V31: 7/7 QMDV05_00 + 0xCAB5 CoW)".to_string(),
                receipt["gb202_stage_d_v31"].as_bool() == Some(true),
            ));
            checks.push((
                "gb202_status == v31_all_passed".to_string(),
                receipt["gb202_status"].as_str() == Some("v31_all_passed"),
            ));
            checks.push((
                "gb202_cow_fork_ns / gb202_cow_rollback_ns recorded".to_string(),
                receipt["gb202_cow_fork_ns"].as_u64().is_some()
                    && receipt["gb202_cow_rollback_ns"].as_u64().is_some(),
            ));
        }
        let gate_label = if ctx.frontend == Frontend::V71 {
            "B1.2"
        } else {
            "B1.1"
        };
        for (label, passed) in &checks {
            ctx.record_check(
                label,
                *passed,
                &["receipt.json", "receipt-raw.json", "serial.log"],
                receipt.clone(),
            );
            if !passed {
                return Err(format!(
                    "Gate {gate_label} assertion failed ({label}); receipt={raw_receipt}"
                ));
            }
        }

        Ok(ValidatedBoot {
            elapsed_seconds: boot.elapsed_seconds,
            used_kvm: boot.used_kvm,
            gop_width,
            gop_height,
            emerald_pixels,
            receipt,
        })
    }

    fn verify_uninstall(ctx: &mut RunContext, askel_host: &Path) -> Result<(), String> {
        let esp_dir = ctx.work_dir.join("esp");
        let output = Command::new(askel_host)
            .args(["efi-uninstall", "--esp-dir"])
            .arg(&esp_dir)
            .args(["--json"])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| e.to_string())?;
        let uninstall_json = save_command_json(
            &ctx.work_dir.join("uninstall.json"),
            &ctx.work_dir.join("uninstall.stderr.log"),
            &output,
        )?;
        if !output.status.success() {
            return Err(format!(
                "askel-host efi-uninstall failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        let ok = uninstall_json["zero_residue"].as_bool() == Some(true)
            && uninstall_json["host_loaders_untouched"].as_bool() == Some(true)
            && !esp_dir.join("EFI/askel").exists()
            && fs::read(esp_dir.join("EFI/BOOT/BOOTX64.EFI"))
                .ok()
                .as_deref()
                == Some(HOST_BOOT_CANARY)
            && fs::read(esp_dir.join("EFI/ubuntu/grubx64.efi"))
                .ok()
                .as_deref()
                == Some(HOST_GRUB_CANARY);
        ctx.record_check(
            "staged uninstall leaves zero Askel residue and preserves siblings",
            ok,
            &[
                "uninstall.json",
                "esp/EFI/BOOT/BOOTX64.EFI",
                "esp/EFI/ubuntu/grubx64.efi",
            ],
            uninstall_json,
        );
        if !ok {
            return Err("efi-uninstall left residue or disturbed sibling EFI bootloaders".into());
        }
        Ok(())
    }

    fn copy_exact(source: &Path, destination: &Path) -> Result<(), String> {
        if source != destination {
            fs::copy(source, destination).map_err(|e| {
                format!(
                    "copy {} -> {}: {e}",
                    source.display(),
                    destination.display()
                )
            })?;
        }
        let source_hash = sha256_file(source)?;
        let destination_hash = sha256_file(destination)?;
        if source_hash != destination_hash {
            return Err(format!(
                "copied bytes differ: {} ({source_hash}) != {} ({destination_hash})",
                source.display(),
                destination.display()
            ));
        }
        Ok(())
    }

    fn note_input(
        ctx: &mut RunContext,
        name: &str,
        source: &Path,
        retained: &Path,
    ) -> Result<(), String> {
        let source_hash = sha256_file(source)?;
        let retained_hash = sha256_file(retained)?;
        if source_hash != retained_hash {
            return Err(format!("input {name} changed while being retained"));
        }
        let metadata = fs::metadata(retained)
            .map_err(|e| format!("stat retained input {}: {e}", retained.display()))?;
        if let Some(evidence) = ctx.evidence.as_mut() {
            evidence.inputs.insert(
                name.into(),
                json!({
                    "source_path": source.to_string_lossy(),
                    "retained_path": retained.strip_prefix(&ctx.work_dir).unwrap_or(retained).to_string_lossy(),
                    "sha256": retained_hash,
                    "bytes": metadata.len(),
                }),
            );
        }
        Ok(())
    }

    fn sha256_file(path: &Path) -> Result<String, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hash = Sha256::new();
        let mut buffer = [0u8; 64 * 1024];
        loop {
            let read = file
                .read(&mut buffer)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            if read == 0 {
                break;
            }
            hash.update(&buffer[..read]);
        }
        Ok(digest_to_hex(&hash.finalize()))
    }

    fn write_json(path: &Path, value: &Value) -> Result<(), String> {
        let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
    }

    fn unix_millis(time: SystemTime) -> u128 {
        time.duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO)
            .as_millis()
    }

    fn existing_standard_artifacts(work_dir: &Path) -> Vec<String> {
        standard_evidence_paths(work_dir)
            .into_iter()
            .filter_map(|(path, available)| if available == true { Some(path) } else { None })
            .collect()
    }

    fn standard_evidence_paths(work_dir: &Path) -> BTreeMap<String, bool> {
        let names = [
            "ASKEL.EFI",
            "boot.cfg",
            "gb202-fw-bundle.bin",
            "esp.img",
            "OVMF_CODE.fd",
            "OVMF_VARS_TEMPLATE.fd",
            "OVMF_VARS.fd",
            "build.log",
            "esp-build.log",
            "serial.log",
            "serial-progress.json",
            "qemu.stderr.log",
            "qmp.jsonl",
            "qemu-argv.json",
            "versions.json",
            "git-status.txt",
            "stage-collision.json",
            "stage.json",
            "bootnext.json",
            "receipt.json",
            "receipt-raw.json",
            "uninstall.json",
            "early-screenshot.json",
            "final-screenshot.json",
            "failure-screenshot.json",
            "screenshot-early.ppm",
            "screenshot-final.ppm",
            "screenshot-failure.ppm",
            "monitor-state.json",
            "gdb.txt",
            "SHA256SUMS.txt",
        ];
        names
            .into_iter()
            .map(|name| (name.to_string(), work_dir.join(name).is_file()))
            .collect()
    }

    fn collect_artifact_metadata(
        work_dir: &Path,
        exclude_manifest: bool,
    ) -> Result<Vec<Value>, String> {
        let mut files = Vec::new();
        collect_files(work_dir, work_dir, &mut files)?;
        files.sort();
        let mut artifacts = Vec::new();
        for relative in files {
            if relative == "SHA256SUMS.txt"
                || (exclude_manifest && relative == "manifest.json")
                || relative == "qmp.sock"
            {
                continue;
            }
            let path = work_dir.join(&relative);
            let metadata = fs::metadata(&path)
                .map_err(|e| format!("stat artifact {}: {e}", path.display()))?;
            artifacts.push(json!({
                "path": relative,
                "bytes": metadata.len(),
                "sha256": sha256_file(&path)?,
            }));
        }
        Ok(artifacts)
    }

    fn collect_files(
        root: &Path,
        directory: &Path,
        output: &mut Vec<String>,
    ) -> Result<(), String> {
        let entries = fs::read_dir(directory)
            .map_err(|e| format!("read artifact directory {}: {e}", directory.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("read artifact entry: {e}"))?;
            let path = entry.path();
            let file_type = entry
                .file_type()
                .map_err(|e| format!("inspect artifact {}: {e}", path.display()))?;
            if file_type.is_dir() {
                collect_files(root, &path, output)?;
            } else if file_type.is_file() {
                output.push(
                    path.strip_prefix(root)
                        .map_err(|e| e.to_string())?
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
        Ok(())
    }

    fn write_sha256_sums(work_dir: &Path) -> Result<(), String> {
        let artifacts = collect_artifact_metadata(work_dir, false)?;
        let mut sums = String::new();
        for artifact in artifacts {
            sums.push_str(
                artifact["sha256"]
                    .as_str()
                    .ok_or("missing artifact SHA-256")?,
            );
            sums.push_str("  ");
            sums.push_str(artifact["path"].as_str().ok_or("missing artifact path")?);
            sums.push('\n');
        }
        fs::write(work_dir.join("SHA256SUMS.txt"), sums)
            .map_err(|e| format!("write SHA256SUMS.txt: {e}"))
    }
}

#[cfg(target_os = "linux")]
pub use linux::{run_v67, run_v68, run_v70, run_v71};

#[cfg(not(target_os = "linux"))]
pub fn run_v67(_require_ovmf: bool) -> Result<(), String> {
    Err("V67 QEMU/OVMF execution is supported only on Linux".into())
}

#[cfg(not(target_os = "linux"))]
pub fn run_v68(_options: V68Options) -> Result<(), String> {
    Err("V68 requires live Linux QEMU/OVMF execution; it cannot be skipped".into())
}

#[cfg(not(target_os = "linux"))]
pub fn run_v70(_options: V70Options) -> Result<(), String> {
    Err("V70 requires live Linux QEMU/OVMF execution; it cannot be skipped".into())
}

#[cfg(not(target_os = "linux"))]
pub fn run_v71(_options: V71Options) -> Result<(), String> {
    Err("V71 requires live Linux QEMU/OVMF + vfio execution; it cannot be skipped".into())
}
