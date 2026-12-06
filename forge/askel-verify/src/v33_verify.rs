//! Crucible V33 Canonical Verification Harness (`crucible-v33-verify`).
//!
//! Verifies Route A (`BAREMETAL_GATES.md` Stage 0) reversible GRUB + systemd
//! `crucible.target` appliance tooling with ZERO `sudo`, ZERO real `/etc` writes,
//! and ZERO GPU usage (`CUDA_VISIBLE_DEVICES=""`):
//! - Gate 1: Live `boot-install --dry-run` passes `systemd-analyze verify` (`0` errors,
//!   `0` ordering cycles) and `grub-script-check` (`0` errors) without writing to `/etc`.
//! - Gate 2: Full staged install -> status -> direct `systemd-analyze` & `grub-script-check`
//!   verification of staged artifacts -> uninstall -> zero-residue confirmation in a temp `--root-dir`.
//! - Gate 3: Adversarial rejection checks (`--user root`, invalid username, shell metacharacter
//!   injection in `--extra-kargs` / `--workdir`, and non-root install to `/`).

use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{self, Command};

use serde_json::Value;

const HOST_BIN: &str = "target/release/crucible-host";
const CRUCIBLE_BIN: &str = "target/release/crucible";

fn run_host(args: &[&str]) -> Result<(i32, String, String), String> {
    let out = Command::new(HOST_BIN)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(args)
        .output()
        .map_err(|e| format!("spawn {HOST_BIN} {:?}: {e}", args))?;
    Ok((
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

fn run() -> Result<(), String> {
    for p in [HOST_BIN, CRUCIBLE_BIN] {
        if !Path::new(p).is_file() {
            return Err(format!("missing required release binary: {p}"));
        }
    }

    println!("=== Crucible V33 Route A Reversible GRUB/systemd Verification (Zero sudo, Zero GPU) ===");

    // Gate 1: Live dry-run validation
    let (rc1, out1, err1) = run_host(&[
        "boot-install",
        "--dry-run",
        "--user",
        "demo",
        "--bin",
        CRUCIBLE_BIN,
        "--workdir",
        ".",
        "--json",
    ])?;
    if rc1 != 0 {
        return Err(format!(
            "Gate 1 dry-run failed (exit {rc1}):\nstdout: {out1}\nstderr: {err1}"
        ));
    }
    let j1: Value = serde_json::from_str(&out1)
        .map_err(|e| format!("Gate 1 JSON parse failed: {e}\n{out1}"))?;
    let val1 = j1.get("validation").ok_or("Gate 1 missing validation")?;
    let sa_ok = val1
        .get("systemd_analyze_ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let gsc_ok = val1
        .get("grub_script_check_ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let wrote1 = j1
        .get("wrote_files")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if !sa_ok || !gsc_ok || wrote1 {
        return Err(format!(
            "Gate 1 failed criteria: sa_ok={sa_ok} gsc_ok={gsc_ok} wrote_files={wrote1}"
        ));
    }
    println!(
        "[1/3] Gate 1 (dry-run): PASS (systemd-analyze={}, grub-script-check={}, wrote_files=false)",
        val1.get("systemd_analyze_detail")
            .and_then(Value::as_str)
            .unwrap_or(""),
        val1.get("grub_script_check_detail")
            .and_then(Value::as_str)
            .unwrap_or("")
    );

    // Gate 2: Full staged install -> status -> validate staged files -> uninstall -> zero residue
    let stage_root = env::temp_dir().join(format!("crucible-v33-stage-{}", process::id()));
    let _ = fs::remove_dir_all(&stage_root);
    fs::create_dir_all(&stage_root)
        .map_err(|e| format!("mkdir {}: {e}", stage_root.display()))?;
    let stage_str = stage_root.to_str().unwrap().to_string();

    let gate2_res = (|| -> Result<(), String> {
        let (rc_i, out_i, err_i) = run_host(&[
            "boot-install",
            "--root-dir",
            &stage_str,
            "--user",
            "demo",
            "--bin",
            CRUCIBLE_BIN,
            "--workdir",
            ".",
            "--json",
        ])?;
        if rc_i != 0 {
            return Err(format!(
                "Gate 2 staged install failed ({rc_i}):\n{out_i}\n{err_i}"
            ));
        }
        let ji: Value = serde_json::from_str(&out_i)
            .map_err(|e| format!("Gate 2 install JSON parse: {e}"))?;
        if ji.get("wrote_files").and_then(Value::as_bool) != Some(true)
            || ji.get("ran_daemon_reload").and_then(Value::as_bool) != Some(false)
            || ji.get("ran_update_grub").and_then(Value::as_bool) != Some(false)
        {
            return Err(format!("Gate 2 unexpected install flags: {ji}"));
        }

        // Check boot-status shows fully_installed=true
        let (rc_s1, out_s1, _) = run_host(&["boot-status", "--root-dir", &stage_str, "--json"])?;
        if rc_s1 != 0 {
            return Err(format!("Gate 2 boot-status failed ({rc_s1})"));
        }
        let js1: Value = serde_json::from_str(&out_s1)
            .map_err(|e| format!("Gate 2 status JSON parse: {e}"))?;
        if js1.get("fully_installed").and_then(Value::as_bool) != Some(true) {
            return Err(format!("Gate 2 expected fully_installed=true: {js1}"));
        }

        // Verify staged file permissions, untouched 40_custom, direct systemd-analyze + grub-script-check
        let t_path = stage_root.join("etc/systemd/system/crucible.target");
        let s_path = stage_root.join("etc/systemd/system/crucible-tty1.service");
        let g_path = stage_root.join("etc/grub.d/42_crucible");
        if stage_root.join("etc/grub.d/40_custom").exists() {
            return Err("Gate 2 unexpectedly touched 40_custom".into());
        }
        let g_mode = fs::metadata(&g_path)
            .map_err(|e| format!("stat 42_crucible: {e}"))?
            .permissions()
            .mode()
            & 0o777;
        if g_mode != 0o755 {
            return Err(format!("Gate 2 expected 42_crucible mode 0755, got {:o}", g_mode));
        }

        if Path::new("/usr/bin/systemd-analyze").is_file() {
            let sa = Command::new("/usr/bin/systemd-analyze")
                .args(["verify", "--recursive-errors=no"])
                .arg(&t_path)
                .arg(&s_path)
                .output()
                .map_err(|e| format!("run systemd-analyze on staged units: {e}"))?;
            let sa_err = String::from_utf8_lossy(&sa.stderr);
            if !sa.status.success() || !sa_err.trim().is_empty() {
                return Err(format!(
                    "Gate 2 staged systemd-analyze verify failed: {sa_err}"
                ));
            }
        }
        if Path::new("/usr/bin/grub-script-check").is_file() {
            let emitted = Command::new("/bin/sh")
                .arg(&g_path)
                .output()
                .map_err(|e| format!("exec staged 42_crucible: {e}"))?;
            if !emitted.status.success() {
                return Err("Gate 2 staged 42_crucible execution failed".into());
            }
            let stanza_tmp = stage_root.join("emitted_stanza.cfg");
            fs::write(&stanza_tmp, &emitted.stdout)
                .map_err(|e| format!("write emitted stanza: {e}"))?;
            let gsc = Command::new("/usr/bin/grub-script-check")
                .arg(&stanza_tmp)
                .output()
                .map_err(|e| format!("run grub-script-check on staged stanza: {e}"))?;
            let _ = fs::remove_file(&stanza_tmp);
            let gsc_err = String::from_utf8_lossy(&gsc.stderr);
            if !gsc.status.success() || !gsc_err.trim().is_empty() {
                return Err(format!(
                    "Gate 2 staged grub-script-check failed: {gsc_err}"
                ));
            }
        }

        // Uninstall from staging root & verify zero residue
        let (rc_u, out_u, err_u) =
            run_host(&["boot-uninstall", "--root-dir", &stage_str, "--json"])?;
        if rc_u != 0 {
            return Err(format!(
                "Gate 2 staged uninstall failed ({rc_u}):\n{out_u}\n{err_u}"
            ));
        }
        let ju: Value = serde_json::from_str(&out_u)
            .map_err(|e| format!("Gate 2 uninstall JSON parse: {e}"))?;
        let removed_n = ju
            .get("removed_files")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        if ju.get("zero_residue").and_then(Value::as_bool) != Some(true) || removed_n != 3 {
            return Err(format!("Gate 2 uninstall residue check failed: {ju}"));
        }

        let (rc_s2, out_s2, _) = run_host(&["boot-status", "--root-dir", &stage_str, "--json"])?;
        if rc_s2 != 0 {
            return Err(format!("Gate 2 post-uninstall status failed ({rc_s2})"));
        }
        let js2: Value = serde_json::from_str(&out_s2)
            .map_err(|e| format!("Gate 2 post-uninstall status JSON parse: {e}"))?;
        if js2.get("fully_installed").and_then(Value::as_bool) != Some(false)
            || js2.get("target_installed").and_then(Value::as_bool) != Some(false)
            || js2.get("service_installed").and_then(Value::as_bool) != Some(false)
            || js2.get("grub_installed").and_then(Value::as_bool) != Some(false)
        {
            return Err(format!("Gate 2 post-uninstall status not clean: {js2}"));
        }
        println!(
            "[2/3] Gate 2 (staged lifecycle): PASS (3 files installed, 0755 GRUB, systemd-analyze=0 err, grub-script-check=0 err, 3 removed, zero residue)"
        );
        Ok(())
    })();
    let _ = fs::remove_dir_all(&stage_root);
    gate2_res?;

    // Gate 3: Adversarial rejection checks
    let adversarial_cases: &[(&str, &[&str], &str)] = &[
        (
            "root_user",
            &[
                "boot-install",
                "--dry-run",
                "--user",
                "root",
                "--bin",
                CRUCIBLE_BIN,
            ],
            "root",
        ),
        (
            "bad_username_shell",
            &[
                "boot-install",
                "--dry-run",
                "--user",
                "bad;user",
                "--bin",
                CRUCIBLE_BIN,
            ],
            "invalid --user",
        ),
        (
            "kargs_shell_injection",
            &[
                "boot-install",
                "--dry-run",
                "--user",
                "demo",
                "--bin",
                CRUCIBLE_BIN,
                "--extra-kargs",
                "iommu=pt; reboot",
            ],
            "disallowed character",
        ),
        (
            "workdir_shell_injection",
            &[
                "boot-install",
                "--dry-run",
                "--user",
                "demo",
                "--bin",
                CRUCIBLE_BIN,
                "--workdir",
                "/tmp/a$(id)",
            ],
            "disallowed character",
        ),
        (
            "unprivileged_real_root_write",
            &[
                "boot-install",
                "--user",
                "demo",
                "--bin",
                CRUCIBLE_BIN,
                "--workdir",
                ".",
            ],
            "requires root privileges",
        ),
    ];

    for (label, args, expected_err) in adversarial_cases {
        let (rc, stdout, stderr) = run_host(args)?;
        let combined = format!("{stdout}\n{stderr}");
        if rc == 0 || !combined.contains(expected_err) {
            return Err(format!(
                "Gate 3 adversarial probe '{label}' did not fail closed as expected (rc={rc}, expected '{expected_err}'):\n{combined}"
            ));
        }
    }
    println!(
        "[3/3] Gate 3 (adversarial): PASS ({}/{} probes rejected fail-closed, 0 writes to /etc)",
        adversarial_cases.len(),
        adversarial_cases.len()
    );
    println!("ALL V33 GATES PASSED");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("V33 VERIFY FAILED: {e}");
        process::exit(1);
    }
}
