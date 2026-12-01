use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::json::JsonValue;
use crate::sysfs::normalize_bdf;

pub const DEFAULT_KERNEL_ELF: &str =
    "crucible/kernel/target/x86_64-unknown-none/release/crucible-kernel";

#[derive(Debug, Clone)]
pub struct KvmRunOptions {
    pub kernel: PathBuf,
    pub initrd: Option<PathBuf>,
    pub machine: String,
    pub vfio_bdf: Option<String>,
    pub require_gpu: bool,
    pub require_gsp: bool,
    pub mem_mb: u32,
}

#[derive(Debug, Clone)]
pub struct ParsedTrap {
    pub vector: u64,
    pub name: String,
    pub error_code: String,
    pub cr2: String,
    pub rip: String,
    pub rsp: String,
    pub recovered: bool,
}

impl ParsedTrap {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("vector", self.vector.into()),
            ("name", self.name.clone().into()),
            ("error_code", self.error_code.clone().into()),
            ("cr2", self.cr2.clone().into()),
            ("rip", self.rip.clone().into()),
            ("rsp", self.rsp.clone().into()),
            ("recovered", self.recovered.into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ParsedGb202 {
    pub bdf: String,
    pub bar0_phys: String,
    pub nv_pmc_boot_0: String,
    pub nv_pmc_boot_42: String,
    pub chip_id: String,
    pub arch: String,
    pub imp: String,
    pub major_rev: String,
    pub minor_rev: String,
}

impl ParsedGb202 {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("bdf", self.bdf.clone().into()),
            ("bar0_phys", self.bar0_phys.clone().into()),
            ("nv_pmc_boot_0", self.nv_pmc_boot_0.clone().into()),
            ("nv_pmc_boot_42", self.nv_pmc_boot_42.clone().into()),
            ("chip_id", self.chip_id.clone().into()),
            ("arch", self.arch.clone().into()),
            ("impl", self.imp.clone().into()),
            ("major_rev", self.major_rev.clone().into()),
            ("minor_rev", self.minor_rev.clone().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ParsedGspBoot {
    pub last_stage: String,
    pub error: String,
    pub vram_bytes: u64,
    pub fsp_resp_err: String,
    pub gsp_init_done_us: u64,
    pub total_boot_us: u64,
    pub init_done_rpc_result: String,
    pub post_wpr2_lo: String,
    pub post_wpr2_hi: String,
    pub post_wpr2_up: bool,
    pub post_gsp_riscv_active: bool,
    pub static_gpu_name: String,
    pub static_fb_length: u64,
    pub static_bar1_pde_base: String,
}

impl ParsedGspBoot {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("last_stage", self.last_stage.clone().into()),
            ("error", self.error.clone().into()),
            ("vram_bytes", self.vram_bytes.into()),
            ("fsp_resp_err", self.fsp_resp_err.clone().into()),
            ("gsp_init_done_us", self.gsp_init_done_us.into()),
            ("total_boot_us", self.total_boot_us.into()),
            ("init_done_rpc_result", self.init_done_rpc_result.clone().into()),
            ("post_wpr2_lo", self.post_wpr2_lo.clone().into()),
            ("post_wpr2_hi", self.post_wpr2_hi.clone().into()),
            ("post_wpr2_up", self.post_wpr2_up.into()),
            ("post_gsp_riscv_active", self.post_gsp_riscv_active.into()),
            ("static_gpu_name", self.static_gpu_name.clone().into()),
            ("static_fb_length", self.static_fb_length.into()),
            ("static_bar1_pde_base", self.static_bar1_pde_base.clone().into()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct KvmRunReport {
    pub kernel: String,
    pub machine: String,
    pub vfio_bdf: Option<String>,
    pub qemu_exit_code: i32,
    pub boot_to_banner_ms: Option<f64>,
    pub teardown_ms: Option<f64>,
    pub total_ms: f64,
    pub idt_loaded: bool,
    pub traps: Vec<ParsedTrap>,
    pub gb202: Option<ParsedGb202>,
    pub gsp_boot: Option<ParsedGspBoot>,
    pub kernel_status: Option<String>,
    pub raw_json_events: Vec<String>,
    pub gate_passed: bool,
    pub gate_checks: Vec<(String, bool, String)>,
}

impl KvmRunReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("kernel", self.kernel.clone().into()),
            ("machine", self.machine.clone().into()),
            ("vfio_bdf", self.vfio_bdf.clone().into()),
            ("qemu_exit_code", (self.qemu_exit_code as i64).into()),
            ("boot_to_banner_ms", self.boot_to_banner_ms.into()),
            ("teardown_ms", self.teardown_ms.into()),
            ("total_ms", self.total_ms.into()),
            ("idt_loaded", self.idt_loaded.into()),
            (
                "traps",
                JsonValue::Array(self.traps.iter().map(ParsedTrap::to_json).collect()),
            ),
            (
                "gb202",
                self.gb202
                    .as_ref()
                    .map(ParsedGb202::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "gsp_boot",
                self.gsp_boot
                    .as_ref()
                    .map(ParsedGspBoot::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            ("kernel_status", self.kernel_status.clone().into()),
            (
                "raw_json_events",
                JsonValue::Array(
                    self.raw_json_events
                        .iter()
                        .map(|s| s.clone().into())
                        .collect(),
                ),
            ),
            ("gate_passed", self.gate_passed.into()),
            (
                "gate_checks",
                JsonValue::Array(
                    self.gate_checks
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
        ])
    }
}

/// Minimal key extractor for flat JSON objects emitted by `crucible-kernel`.
fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":\"");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn extract_json_bare(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\":");
    let start = line.find(&needle)? + needle.len();
    let rest = line[start..].trim_start();
    if rest.starts_with('"') {
        return extract_json_str(line, key);
    }
    let end = rest
        .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
        .unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

pub fn parse_kernel_events(
    lines: &[String],
) -> (
    bool,
    Vec<ParsedTrap>,
    Option<ParsedGb202>,
    Option<ParsedGspBoot>,
    Option<String>,
) {
    let mut idt_loaded = false;
    let mut traps = Vec::new();
    let mut gb202 = None;
    let mut gsp_boot = None;
    let mut status = None;

    for line in lines {
        let json_start = match line.find('{') {
            Some(pos) => pos,
            None => continue,
        };
        let obj = &line[json_start..];
        let event = match extract_json_str(obj, "event") {
            Some(e) => e,
            None => continue,
        };
        match event.as_str() {
            "idt" => {
                if extract_json_str(obj, "status").as_deref() == Some("loaded") {
                    idt_loaded = true;
                }
            }
            "trap" => {
                let vector = extract_json_bare(obj, "vector")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(255);
                let name = extract_json_str(obj, "name").unwrap_or_default();
                let error_code = extract_json_str(obj, "error_code").unwrap_or_default();
                let cr2 = extract_json_str(obj, "cr2").unwrap_or_default();
                let rip = extract_json_str(obj, "rip").unwrap_or_default();
                let rsp = extract_json_str(obj, "rsp").unwrap_or_default();
                let recovered = extract_json_bare(obj, "recovered").as_deref() == Some("true");
                traps.push(ParsedTrap {
                    vector,
                    name,
                    error_code,
                    cr2,
                    rip,
                    rsp,
                    recovered,
                });
            }
            "gb202_bar0" => {
                gb202 = Some(ParsedGb202 {
                    bdf: extract_json_str(obj, "bdf").unwrap_or_default(),
                    bar0_phys: extract_json_str(obj, "bar0_phys").unwrap_or_default(),
                    nv_pmc_boot_0: extract_json_str(obj, "nv_pmc_boot_0").unwrap_or_default(),
                    nv_pmc_boot_42: extract_json_str(obj, "nv_pmc_boot_42").unwrap_or_default(),
                    chip_id: extract_json_str(obj, "chip_id").unwrap_or_default(),
                    arch: extract_json_str(obj, "arch").unwrap_or_default(),
                    imp: extract_json_str(obj, "impl").unwrap_or_default(),
                    major_rev: extract_json_str(obj, "major_rev").unwrap_or_default(),
                    minor_rev: extract_json_str(obj, "minor_rev").unwrap_or_default(),
                });
            }
            "gb202_gsp_boot" => {
                gsp_boot = Some(ParsedGspBoot {
                    last_stage: extract_json_str(obj, "last_stage").unwrap_or_default(),
                    error: extract_json_str(obj, "error").unwrap_or_default(),
                    vram_bytes: extract_json_bare(obj, "vram_bytes")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    fsp_resp_err: extract_json_str(obj, "fsp_resp_err").unwrap_or_default(),
                    gsp_init_done_us: extract_json_bare(obj, "gsp_init_done_us")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    total_boot_us: extract_json_bare(obj, "total_boot_us")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    init_done_rpc_result: extract_json_str(obj, "init_done_rpc_result")
                        .unwrap_or_default(),
                    post_wpr2_lo: extract_json_str(obj, "post_wpr2_lo").unwrap_or_default(),
                    post_wpr2_hi: extract_json_str(obj, "post_wpr2_hi").unwrap_or_default(),
                    post_wpr2_up: extract_json_bare(obj, "post_wpr2_up").as_deref()
                        == Some("true"),
                    post_gsp_riscv_active: extract_json_bare(obj, "post_gsp_riscv_active")
                        .as_deref()
                        == Some("true"),
                    static_gpu_name: extract_json_str(obj, "static_gpu_name").unwrap_or_default(),
                    static_fb_length: extract_json_bare(obj, "static_fb_length")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0),
                    static_bar1_pde_base: extract_json_str(obj, "static_bar1_pde_base")
                        .unwrap_or_default(),
                });
            }
            "done" => {
                status = extract_json_str(obj, "status");
            }
            _ => {}
        }
    }

    (idt_loaded, traps, gb202, gsp_boot, status)
}

pub fn run_kvm_crucible(opts: &KvmRunOptions) -> Result<KvmRunReport, String> {
    if !Path::new(&opts.kernel).is_file() {
        return Err(format!(
            "kernel ELF not found at '{}'; build with `cargo build --release --manifest-path crucible/kernel/Cargo.toml`",
            opts.kernel.display()
        ));
    }

    let vfio_bdf_norm = match &opts.vfio_bdf {
        Some(b) => Some(normalize_bdf(b)?),
        None => None,
    };

    if vfio_bdf_norm.is_some() && opts.machine == "microvm" {
        return Err("vfio-pci PCIe passthrough requires -M q35 (microvm has no PCIe bus)".into());
    }

    let mut cmd = Command::new("qemu-system-x86_64");
    cmd.args([
        "-M",
        &format!("{},accel=kvm", opts.machine),
        "-cpu",
        if vfio_bdf_norm.is_some() {
            "host,host-phys-bits=on"
        } else {
            "host"
        },
        "-m",
        &format!("{}M", opts.mem_mb),
        "-nographic",
        "-no-reboot",
        "-nodefaults",
        "-chardev",
        "stdio,id=ser0,signal=off",
        "-serial",
        "chardev:ser0",
        "-device",
        "isa-debug-exit,iobase=0xf4,iosize=0x04",
        "-kernel",
    ]);
    cmd.arg(&opts.kernel);

    if let Some(ref initrd) = opts.initrd {
        if !initrd.is_file() {
            return Err(format!(
                "initrd firmware bundle not found at '{}'; build with `crucible-bindgen pack-fw`",
                initrd.display()
            ));
        }
        cmd.arg("-initrd").arg(initrd);
    }

    let append = match (opts.require_gpu || vfio_bdf_norm.is_some(), opts.require_gsp) {
        (true, true) => "require_gpu require_gsp",
        (true, false) => "require_gpu",
        (false, true) => "require_gsp",
        (false, false) => "selftest",
    };
    cmd.args(["-append", append]);

    if let Some(ref bdf) = vfio_bdf_norm {
        cmd.args([
            "-global",
            "q35-pcihost.pci-hole64-size=64G",
            "-device",
            &format!("vfio-pci,host={bdf},rombar=0"),
        ]);
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let t0 = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch qemu-system-x86_64: {e}"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to capture QEMU stdout".to_string())?;
    let reader = BufReader::new(stdout);

    let mut boot_to_banner_ms: Option<f64> = None;
    let mut done_event_ms: Option<f64> = None;
    let mut raw_json_events = Vec::new();
    let mut all_lines = Vec::new();

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("error reading QEMU serial output: {e}"))?;
        if boot_to_banner_ms.is_none() && line.contains("\"event\":\"boot\"") {
            boot_to_banner_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        if done_event_ms.is_none() && line.contains("\"event\":\"done\"") {
            done_event_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        if let Some(pos) = line.find('{') {
            raw_json_events.push(line[pos..].to_string());
        }
        all_lines.push(line);
    }

    let output_status = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for QEMU: {e}"))?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let teardown_ms = done_event_ms.map(|d| (total_ms - d).max(0.0));
    let exit_code = output_status.status.code().unwrap_or(-1);

    let stderr_str = String::from_utf8_lossy(&output_status.stderr);
    if raw_json_events.is_empty() && !stderr_str.trim().is_empty() {
        return Err(format!(
            "QEMU exited with code {exit_code} and no kernel telemetry; stderr: {}",
            stderr_str.trim()
        ));
    }

    let (idt_loaded, traps, gb202, gsp_boot, kernel_status) = parse_kernel_events(&all_lines);

    // Evaluate Horizon 1 exit gate checks
    let mut gate_checks = Vec::new();
    let has_vfio = vfio_bdf_norm.is_some();
    if has_vfio {
        let banner_ok = boot_to_banner_ms.is_some();
        let vm_teardown_ms = teardown_ms.unwrap_or_else(|| {
            boot_to_banner_ms
                .map(|b| (total_ms - b).max(0.0))
                .unwrap_or(total_ms)
        });
        gate_checks.push((
            "vfio_boot_and_init".into(),
            banner_ok,
            format!(
                "boot_to_banner={} (includes QEMU VFIO FLR + 32 GiB BAR1 setup)",
                boot_to_banner_ms
                    .map(|m| format!("{m:.2} ms"))
                    .unwrap_or_else(|| "missing".into())
            ),
        ));
        let reset_ok = vm_teardown_ms < 1000.0 && exit_code == 1;
        gate_checks.push((
            "vfio_teardown_under_1s".into(),
            reset_ok,
            format!(
                "teardown={vm_teardown_ms:.2} ms (total={total_ms:.2} ms), isa-debug-exit={exit_code} (expected 1)"
            ),
        ));
    } else {
        let boot_ok = boot_to_banner_ms.map(|ms| ms < 150.0).unwrap_or(false);
        gate_checks.push((
            "boot_under_150ms".into(),
            boot_ok,
            format!(
                "boot_to_banner={}",
                boot_to_banner_ms
                    .map(|m| format!("{m:.2} ms"))
                    .unwrap_or_else(|| "missing".into())
            ),
        ));

        let reset_ok = total_ms < 1000.0 && exit_code == 1;
        gate_checks.push((
            "clean_exit_under_1s".into(),
            reset_ok,
            format!("total={total_ms:.2} ms, isa-debug-exit={exit_code} (expected 1)"),
        ));
    }

    let de_ok = traps.iter().any(|t| t.vector == 0 && t.recovered);
    let ud_ok = traps.iter().any(|t| t.vector == 6 && t.recovered);
    let pf_ok = traps
        .iter()
        .any(|t| t.vector == 14 && t.cr2 == "0xdead0000" && t.recovered);
    gate_checks.push((
        "idt_fault_traps".into(),
        idt_loaded && de_ok && ud_ok && pf_ok,
        format!(
            "idt={idt_loaded}, #DE={de_ok}, #UD={ud_ok}, #PF(CR2=0xdead0000)={pf_ok} ({} trap(s))",
            traps.len()
        ),
    ));

    if opts.require_gpu || vfio_bdf_norm.is_some() {
        let gpu_ok = gb202
            .as_ref()
            .map(|g| {
                g.nv_pmc_boot_42 != "0x00000000"
                    && g.nv_pmc_boot_42 != "0xffffffff"
                    && !g.nv_pmc_boot_42.is_empty()
            })
            .unwrap_or(false);
        gate_checks.push((
            "gb202_bar0_mmio".into(),
            gpu_ok,
            match &gb202 {
                Some(g) => format!(
                    "bdf={} bar0={} NV_PMC_BOOT_0={} NV_PMC_BOOT_42={} chip_id={}",
                    g.bdf, g.bar0_phys, g.nv_pmc_boot_0, g.nv_pmc_boot_42, g.chip_id
                ),
                None => "no GB202 BAR0 telemetry observed".into(),
            },
        ));
    }

    if opts.require_gsp {
        let gsp_ok = gsp_boot
            .as_ref()
            .map(|g| {
                g.error == "none"
                    && g.init_done_rpc_result == "0x0"
                    && g.post_wpr2_up
                    && g.post_gsp_riscv_active
            })
            .unwrap_or(false);
        gate_checks.push((
            "gb202_gsp_init_done".into(),
            gsp_ok,
            match &gsp_boot {
                Some(g) => format!(
                    "stage={} err={} rpc_result={} wpr2={}..{} gpu='{}' init_done={:.2} ms",
                    g.last_stage,
                    g.error,
                    g.init_done_rpc_result,
                    g.post_wpr2_lo,
                    g.post_wpr2_hi,
                    g.static_gpu_name,
                    (g.gsp_init_done_us as f64) / 1000.0
                ),
                None => "no gb202_gsp_boot telemetry observed".into(),
            },
        ));
    }

    let gate_passed = gate_checks.iter().all(|(_, ok, _)| *ok)
        && kernel_status.as_deref() == Some("ok");

    Ok(KvmRunReport {
        kernel: opts.kernel.display().to_string(),
        machine: opts.machine.clone(),
        vfio_bdf: vfio_bdf_norm,
        qemu_exit_code: exit_code,
        boot_to_banner_ms,
        teardown_ms,
        total_ms,
        idt_loaded,
        traps,
        gb202,
        gsp_boot,
        kernel_status,
        raw_json_events,
        gate_passed,
        gate_checks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_kernel_json_telemetry_including_gb202_and_traps() {
        let lines = vec![
            "Booting from ROM..".to_string(),
            r#"{"event":"boot","kernel":"crucible-kernel","arch":"x86_64","mode":"pvh-long-mode","cmdline":"require_gpu"}"#.to_string(),
            r#"{"event":"idt","status":"loaded","entries":256}"#.to_string(),
            r##"{"event":"trap","vector":0,"name":"#DE","error_code":"0x0","cr2":"0x0","rip":"0x10159b","rsp":"0x11ddd0","recovered":true}"##.to_string(),
            r##"{"event":"trap","vector":6,"name":"#UD","error_code":"0x0","cr2":"0x0","rip":"0x1015ab","rsp":"0x11ddd0","recovered":true}"##.to_string(),
            r##"{"event":"trap","vector":14,"name":"#PF","error_code":"0x0","cr2":"0xdead0000","rip":"0x1015c5","rsp":"0x11ddd0","recovered":true}"##.to_string(),
            r#"{"event":"gb202_bar0","bdf":"00:02.0","bar0_phys":"0xc0000000","nv_pmc_boot_0":"0x00000000","nv_pmc_boot_42":"0x1b2000a1","chip_id":"0x1b2","arch":"0x1b","impl":"0x2","major_rev":"0xa","minor_rev":"0x1"}"#.to_string(),
            r#"{"event":"done","traps_caught":3,"gb202_found":true,"status":"ok"}"#.to_string(),
        ];

        let (idt, traps, gb202, _gsp_boot, status) = parse_kernel_events(&lines);
        assert!(idt);
        assert_eq!(traps.len(), 3);
        assert_eq!(traps[0].vector, 0);
        assert_eq!(traps[1].vector, 6);
        assert_eq!(traps[2].vector, 14);
        assert_eq!(traps[2].cr2, "0xdead0000");
        assert!(traps[2].recovered);
        let g = gb202.unwrap();
        assert_eq!(g.nv_pmc_boot_42, "0x1b2000a1");
        assert_eq!(g.chip_id, "0x1b2");
        assert_eq!(status.as_deref(), Some("ok"));
    }
}
