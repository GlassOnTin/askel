//! Crucible V32 End-to-End Verification Harness (`crucible-v32-verify`).
//!
//! Verifies all five top-level `crucible` CLI modes at `0 MiB` VRAM (`CUDA_VISIBLE_DEVICES=""`):
//! 1. `crucible doctor` (including invocation from outside the repo root via `current_exe()` discovery)
//! 2. `crucible test <temp_crate>` (zero model required, contained `bwrap` `cargo test --offline`)
//! 3. `crucible demo --auto` (full 7-step disposable tour, `0.000e0` rollback, `TaintEscalationDenied`, clean temp cleanup)
//! 4. `crucible ask "What does add do?"` + interactive piped session auto-wake (`restored`), `/status`, `/fix` CPU note, `/quit`
//! 5. Hardware isolation audit: `0 MiB` VRAM on NVIDIA GPUs and `0000:49:00.0` untouched on `vfio-pci`.

use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{self, Command, Stdio};
use std::time::Instant;

fn query_nvidia_vram() -> Result<Vec<(String, u64)>, String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("nvidia-smi failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "nvidia-smi exited with {:?}",
            out.status.code()
        ));
    }
    let mut rows = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let mut parts = line.split(',');
        let Some(bdf) = parts.next() else { continue };
        let Some(mib) = parts.next() else { continue };
        rows.push((
            bdf.trim().to_string(),
            mib.trim().parse::<u64>().unwrap_or(u64::MAX),
        ));
    }
    Ok(rows)
}

fn read_driver(bdf: &str) -> String {
    fs::read_link(format!("/sys/bus/pci/devices/{bdf}/driver"))
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "none".into())
}

fn make_temp_crate(dir: &Path) -> Result<(), String> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir.join("src")).map_err(|e| format!("mkdir src: {e}"))?;
    fs::create_dir_all(dir.join("tests")).map_err(|e| format!("mkdir tests: {e}"))?;
    fs::write(dir.join(".gitignore"), "/target\nCargo.lock\n")
        .map_err(|e| format!("write .gitignore: {e}"))?;
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"v32_smoke\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| format!("write Cargo.toml: {e}"))?;
    fs::write(
        dir.join("src/lib.rs"),
        "/// Add two integers.\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n",
    )
    .map_err(|e| format!("write src/lib.rs: {e}"))?;
    fs::write(
        dir.join("tests/add_test.rs"),
        "#[test]\nfn test_add() {\n    assert_eq!(v32_smoke::add(10, 32), 42);\n}\n",
    )
    .map_err(|e| format!("write tests/add_test.rs: {e}"))?;
    Ok(())
}

fn run_cmd_env(bin: &Path, cwd: &Path, args: &[&str]) -> Result<(String, String, f64), String> {
    let t0 = Instant::now();
    let out = Command::new(bin)
        .current_dir(cwd)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(args)
        .output()
        .map_err(|e| format!("spawn {} {:?}: {e}", bin.display(), args))?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        return Err(format!(
            "{} {:?} failed (exit {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            bin.display(),
            args,
            out.status.code()
        ));
    }
    Ok((stdout, stderr, ms))
}

fn run() -> Result<(), String> {
    let bin = fs::canonicalize("target/release/crucible")
        .map_err(|e| format!("target/release/crucible missing (build release first): {e}"))?;
    let tmp_root = env::temp_dir().join(format!("crucible-v32-verify-{}", process::id()));
    let temp_crate = tmp_root.join("v32_smoke");
    let state_dir = tmp_root.join("sessions");

    let res = (|| -> Result<(), String> {
        println!("=== Crucible V32 Minimalist CLI End-to-End Verification (0 MiB VRAM) ===");

        // 1. `crucible doctor` invoked from `/tmp` (outside repo root!) to verify current_exe() artifact discovery
        let (doc_out, _, doc_ms) = run_cmd_env(&bin, Path::new("/tmp"), &["doctor"])?;
        for needle in ["bwrap:", "rustc:", "containment:", "wasm:", "models:", "gpus:"] {
            if !doc_out.contains(needle) {
                return Err(format!("doctor output missing '{needle}':\n{doc_out}"));
            }
        }
        if !doc_out.contains("wasm:         ok") {
            return Err(format!("doctor failed to locate wasm from /tmp:\n{doc_out}"));
        }
        println!("[1/5] crucible doctor (from /tmp): PASS ({doc_ms:.0} ms)");

        // 2. `crucible test <temp_crate>` (zero model required)
        make_temp_crate(&temp_crate)?;
        let (test_out, _, test_ms) = run_cmd_env(
            &bin,
            Path::new("/tmp"),
            &["test", temp_crate.to_str().unwrap()],
        )?;
        if !test_out.contains("1 passed, 0 failed") || !test_out.contains("exit=0") {
            return Err(format!("crucible test unexpected output:\n{test_out}"));
        }
        println!("[2/5] crucible test <temp_crate>: PASS ({test_ms:.0} ms, 1 passed, 0 failed)");

        // 3. `crucible demo --auto`
        let (demo_out, _, demo_ms) = run_cmd_env(&bin, Path::new("/tmp"), &["demo", "--auto"])?;
        for needle in [
            "[1/7] open:",
            "[2/7] switch:",
            "[3/7] ask:",
            "[4/7] fork:",
            "[5/7] test:",
            "1 passed, 0 failed",
            "[6/7] rollback:",
            "rollback 0.000e0",
            "main untouched",
            "[7/7] taint:",
            "TaintEscalationDenied",
        ] {
            if !demo_out.contains(needle) {
                return Err(format!("demo --auto missing '{needle}':\n{demo_out}"));
            }
        }
        println!("[3/5] crucible demo --auto: PASS ({demo_ms:.0} ms, 7/7 tour checks)");

        // 4. `crucible ask "What does add do?"` + auto-save + piped interactive auto-wake session
        let (ask_out, _, ask_ms) = run_cmd_env(
            &bin,
            &temp_crate,
            &[
                "--state-dir",
                state_dir.to_str().unwrap(),
                "ask",
                "In one short sentence, what does `add(a, b)` in src/lib.rs do?",
            ],
        )?;
        if !ask_out.contains("0 MiB VRAM") || ask_out.trim().len() < 20 {
            return Err(format!("crucible ask unexpected output:\n{ask_out}"));
        }

        // Now launch interactive `crucible` against temp_crate and pipe `/status`, `/fix test`, `/quit`
        let t_repl = Instant::now();
        let mut child = Command::new(&bin)
            .current_dir(&temp_crate)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args(["--state-dir", state_dir.to_str().unwrap()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn crucible repl: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(b"/status\n/fix add sub\n/quit\n")
                .map_err(|e| format!("write repl stdin: {e}"))?;
        }
        let repl_out = child
            .wait_with_output()
            .map_err(|e| format!("wait crucible repl: {e}"))?;
        let repl_ms = t_repl.elapsed().as_secs_f64() * 1000.0;
        let repl_stdout = String::from_utf8_lossy(&repl_out.stdout);
        if !repl_out.status.success() {
            return Err(format!(
                "crucible repl failed: {}\nstderr: {}",
                repl_stdout,
                String::from_utf8_lossy(&repl_out.stderr)
            ));
        }
        for needle in ["restored", "active=v32_smoke", "requires `--gpu`", "0 MiB VRAM"] {
            if !repl_stdout.contains(needle) {
                return Err(format!(
                    "crucible repl missing '{needle}':\n{repl_stdout}"
                ));
            }
        }
        println!(
            "[4/5] crucible ask + auto-wake REPL: PASS (ask={ask_ms:.0} ms, wake+repl={repl_ms:.0} ms)"
        );

        // 5. Hardware isolation & 0 MiB VRAM audit
        let vram = query_nvidia_vram()?;
        for (bdf, mib) in &vram {
            if *mib != 0 {
                return Err(format!("non-zero VRAM on {bdf}: {mib} MiB"));
            }
        }
        let drv49 = read_driver("0000:49:00.0");
        if drv49 != "vfio-pci" && Path::new("/sys/bus/pci/devices/0000:49:00.0").exists() {
            return Err(format!("0000:49:00.0 driver changed to {drv49}"));
        }
        println!("[5/5] isolation: PASS (vram={vram:?}, 0000:49:00.0={drv49})");
        println!("VERDICT: PASS (V32 minimalist crucible CLI verified end-to-end at 0 MiB VRAM)");
        Ok(())
    })();

    let _ = fs::remove_dir_all(&tmp_root);
    res
}

fn main() {
    if let Err(e) = run() {
        eprintln!("VERDICT: FAIL - {e}");
        process::exit(1);
    }
}
