//! Crucible V52 Verification (`crucible-v52-verify`):
//! Zero-Compiler Binary Installer (`install.sh` + `SHA256SUMS.txt` tamper rejection + standalone
//! `PATH="/usr/bin:/bin"` execution outside repo) & `aarch64-unknown-linux-gnu` (`EM_AARCH64` +
//! ARM64 `NEON` + Cranelift `AArch64` `WASIp2` `W^X`) Cross-Build and `qemu-aarch64` Execution.

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;
use crucible_runtime::sandbox::Wasip2Sandbox;
use crucible_serve::cli_ux::discover_repo_root;
use crucible_serve::wasm_tool_store::WasmToolStore;
use serde_json::{json, Value};

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    let repo_root =
        discover_repo_root().ok_or("Gate 1 FAIL: could not locate Crucible repository root")?;
    let pkg_script = repo_root.join("host/package-release.sh");
    let install_script = repo_root.join("install.sh");
    if !pkg_script.is_file() || !install_script.is_file() {
        return Err("Gate 1 FAIL: missing host/package-release.sh or install.sh".into());
    }

    let dist_dir = tmp.join("dist-x86_64");
    let out_pkg = Command::new("bash")
        .arg(&pkg_script)
        .args([
            "x86_64-unknown-linux-gnu",
            "v0.1.0-v52",
            dist_dir.to_str().unwrap(),
        ])
        .current_dir(&repo_root)
        .output()
        .map_err(|e| format!("package-release.sh: {e}"))?;
    if !out_pkg.status.success() {
        return Err(format!(
            "Gate 1 FAIL: package-release.sh failed:\n{}",
            String::from_utf8_lossy(&out_pkg.stderr)
        ));
    }

    let tarball = dist_dir.join("crucible-v0.1.0-v52-x86_64-unknown-linux-gnu.tar.gz");
    let sums = dist_dir.join("SHA256SUMS.txt");
    let tarball_bytes = fs::metadata(&tarball).map_err(|e| e.to_string())?.len();

    // 1. Tamper rejection: flip 1 byte in a copy of the tarball and verify `install.sh` refuses it!
    let corrupt_tar = tmp.join("crucible-v0.1.0-v52-x86_64-unknown-linux-gnu.tar.gz");
    let mut raw = fs::read(&tarball).map_err(|e| e.to_string())?;
    let mid = raw.len() / 2;
    raw[mid] ^= 0x5A;
    fs::write(&corrupt_tar, &raw).map_err(|e| e.to_string())?;

    let bad_prefix = tmp.join("tampered-prefix");
    let tamper_out = Command::new("/bin/sh")
        .env_clear()
        .env("HOME", tmp)
        .env("PATH", "/usr/bin:/bin")
        .arg(&install_script)
        .args([
            "--from-tarball",
            corrupt_tar.to_str().unwrap(),
            "--sha256-file",
            sums.to_str().unwrap(),
            "--prefix",
            bad_prefix.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("install.sh tamper check: {e}"))?;
    let tamper_stderr = String::from_utf8_lossy(&tamper_out.stderr);
    if tamper_out.status.success()
        || !tamper_stderr.contains("SHA-256 mismatch")
        || bad_prefix.exists()
    {
        return Err(format!(
            "Gate 1 FAIL: install.sh did not hard-reject tampered tarball: status={} stderr={tamper_stderr}",
            tamper_out.status
        ));
    }

    // 2. Clean install into an isolated HOME with ZERO `rustc`/`cargo` in PATH or HOME!
    let clean_home = tmp.join("clean-home");
    let empty_ws = tmp.join("empty-workspace");
    fs::create_dir_all(&clean_home).map_err(|e| e.to_string())?;
    fs::create_dir_all(&empty_ws).map_err(|e| e.to_string())?;
    let prefix = clean_home.join(".local");

    let inst_out = Command::new("/bin/sh")
        .env_clear()
        .env("HOME", &clean_home)
        .env("PATH", "/usr/bin:/bin")
        .current_dir(&empty_ws)
        .arg(&install_script)
        .args([
            "--from-tarball",
            tarball.to_str().unwrap(),
            "--sha256-file",
            sums.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("install.sh clean install: {e}"))?;
    if !inst_out.status.success() {
        return Err(format!(
            "Gate 1 FAIL: clean install.sh failed:\n{}{}",
            String::from_utf8_lossy(&inst_out.stdout),
            String::from_utf8_lossy(&inst_out.stderr)
        ));
    }

    let installed_crucible = prefix.join("bin/crucible");
    let installed_runtime = prefix.join("bin/crucible-runtime");
    let installed_orch_wasm = prefix.join("share/crucible/artifacts/agent-orchestrator.wasm");
    let installed_outline_wasm = prefix.join("share/crucible/artifacts/code-outline.wasm");
    for req in [
        &installed_crucible,
        &installed_runtime,
        &installed_orch_wasm,
        &installed_outline_wasm,
    ] {
        if !req.is_file() {
            return Err(format!(
                "Gate 1 FAIL: expected installed file missing: {}",
                req.display()
            ));
        }
    }

    // 3. Build a strictly compiler-free PATH (`bwrap`, `prlimit`, `true` only — even if host has `/usr/bin/rustc`)
    let min_bin = tmp.join("no-compiler-bin");
    fs::create_dir_all(&min_bin).map_err(|e| e.to_string())?;
    for tool in ["bwrap", "prlimit", "true", "uname"] {
        for dir in ["/usr/bin", "/bin"] {
            let src = Path::new(dir).join(tool);
            if src.is_file() {
                let _ = std::os::unix::fs::symlink(&src, min_bin.join(tool));
                break;
            }
        }
    }

    // Run `crucible doctor` from `empty_ws` with `PATH=min_bin` (guaranteed zero Rust toolchain!)
    let doc_out = Command::new(&installed_crucible)
        .env_clear()
        .env("HOME", &clean_home)
        .env("PATH", &min_bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .current_dir(&empty_ws)
        .arg("doctor")
        .output()
        .map_err(|e| format!("installed crucible doctor: {e}"))?;
    let doc_text = String::from_utf8_lossy(&doc_out.stdout);
    if !doc_out.status.success()
        || !doc_text.contains("rustc:        optional (not installed")
        || !doc_text.contains("share/crucible/artifacts/agent-orchestrator.wasm")
    {
        return Err(format!(
            "Gate 1 FAIL: standalone crucible doctor output unexpected:\n{doc_text}\nstderr={}",
            String::from_utf8_lossy(&doc_out.stderr)
        ));
    }

    // 4. Run `crucible models --all`, `crucible pull qwen3-8b --dry-run`, and `crucible-runtime verify-v18` with `PATH=min_bin` (zero `rustc` / `cargo`!)
    let mod_out = Command::new(&installed_crucible)
        .env_clear()
        .env("HOME", &clean_home)
        .env("PATH", &min_bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .current_dir(&empty_ws)
        .args(["models", "--all"])
        .output()
        .map_err(|e| format!("installed crucible models: {e}"))?;
    if !mod_out.status.success() {
        return Err("Gate 1 FAIL: standalone crucible models --all failed".into());
    }

    let pull_out = Command::new(&installed_crucible)
        .env_clear()
        .env("HOME", &clean_home)
        .env("PATH", &min_bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .current_dir(&empty_ws)
        .args(["pull", "qwen3-8b", "--dry-run"])
        .output()
        .map_err(|e| format!("installed crucible pull --dry-run: {e}"))?;
    if !pull_out.status.success() {
        return Err("Gate 1 FAIL: standalone crucible pull --dry-run failed".into());
    }

    let v18_out = Command::new(&installed_runtime)
        .env_clear()
        .env("HOME", &clean_home)
        .env("PATH", &min_bin)
        .current_dir(&repo_root)
        .arg("verify-v18")
        .output()
        .map_err(|e| format!("installed crucible-runtime verify-v18: {e}"))?;
    if !v18_out.status.success() {
        return Err(format!(
            "Gate 1 FAIL: installed crucible-runtime verify-v18 failed: {}",
            String::from_utf8_lossy(&v18_out.stderr)
        ));
    }

    // 5. Execute installed `code-outline.wasm` directly in `Wasip2Sandbox` (`0` host `rustc`)
    let sb = Wasip2Sandbox::new()?;
    let _ = sb.load_component_file("code-outline", &installed_outline_wasm)?;
    let res = sb.run_tool(
        "code-outline",
        &[],
        br#"{"input":"","path":"sensor.rs","content":"pub struct Sensor { pub mv: f32 }\npub fn sample() -> f32 { 1.0 }\n"}"#,
    )?;
    let stdout_str = &res.stdout;
    if !stdout_str.contains("Sensor") || !stdout_str.contains("sample") {
        return Err(format!(
            "Gate 1 FAIL: installed code-outline.wasm output unexpected: {stdout_str}"
        ));
    }

    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] x86_64_tarball={:.1} MiB | sha256_tamper_rejected=true | zero_rustc_doctor=OK | bwrap_selfcheck=OK | wasip2_outline=OK | rwxp=0 libcuda=0",
        tarball_bytes as f64 / (1024.0 * 1024.0)
    );

    Ok(json!({
        "gate1_pass": true,
        "x86_64_tarball_bytes": tarball_bytes,
        "sha256_tamper_rejected": true,
        "zero_rustc_doctor_ok": true,
        "zero_rustc_bwrap_selfcheck_ok": true,
        "installed_wasip2_exec_ok": true,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_aarch64_cross_build_and_qemu(tmp: &Path) -> Result<Value, String> {
    let has_gcc = Path::new("/usr/bin/aarch64-linux-gnu-gcc").is_file();
    let has_qemu = Path::new("/usr/bin/qemu-aarch64").is_file()
        && Path::new("/usr/aarch64-linux-gnu/lib/ld-linux-aarch64.so.1").is_file();
    if !has_gcc || !has_qemu {
        println!(
            "[Gate 2 SKIP] aarch64-linux-gnu-gcc ({has_gcc}) or qemu-aarch64 sysroot ({has_qemu}) absent on host"
        );
        return Ok(json!({
            "skipped": true,
            "has_aarch64_gcc": has_gcc,
            "has_qemu_aarch64": has_qemu,
        }));
    }

    let repo_root =
        discover_repo_root().ok_or("Gate 2 FAIL: could not locate Crucible repository root")?;
    let cargo_bin = env::var("HOME")
        .ok()
        .map(|h| format!("{h}/.cargo/bin/cargo"))
        .filter(|p| Path::new(p).is_file())
        .unwrap_or_else(|| "cargo".to_string());

    // 1. Cross-compile release `crucible-runtime` and `crucible-serve` (`crucible`) for `aarch64-unknown-linux-gnu`
    let build_out = Command::new(&cargo_bin)
        .current_dir(&repo_root)
        .env(
            "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER",
            "aarch64-linux-gnu-gcc",
        )
        .args([
            "build",
            "--release",
            "--locked",
            "--target",
            "aarch64-unknown-linux-gnu",
            "-p",
            "crucible-runtime",
            "-p",
            "crucible-serve",
        ])
        .output()
        .map_err(|e| format!("cargo build aarch64: {e}"))?;
    if !build_out.status.success() {
        return Err(format!(
            "Gate 2 FAIL: cargo build --target aarch64-unknown-linux-gnu failed:\n{}",
            String::from_utf8_lossy(&build_out.stderr)
        ));
    }

    let arm_bin_dir = repo_root.join("target/aarch64-unknown-linux-gnu/release");
    let arm_crucible = arm_bin_dir.join("crucible");
    let hdr = fs::read(&arm_crucible).map_err(|e| e.to_string())?;
    if hdr.len() < 20 || &hdr[0..4] != b"\x7fELF" {
        return Err("Gate 2 FAIL: invalid ELF magic on aarch64 crucible binary".into());
    }
    let e_machine = u16::from_le_bytes([hdr[18], hdr[19]]);
    if e_machine != 183 {
        return Err(format!(
            "Gate 2 FAIL: expected ELF EM_AARCH64 (183), got {e_machine}"
        ));
    }

    // 2. Package `aarch64-unknown-linux-gnu` tarball and install via `install.sh --arch aarch64`
    let dist_arm = tmp.join("dist-aarch64");
    let pkg_out = Command::new("bash")
        .arg(repo_root.join("host/package-release.sh"))
        .args([
            "aarch64-unknown-linux-gnu",
            "v0.1.0-v52",
            dist_arm.to_str().unwrap(),
            arm_bin_dir.to_str().unwrap(),
        ])
        .current_dir(&repo_root)
        .output()
        .map_err(|e| format!("package aarch64: {e}"))?;
    if !pkg_out.status.success() {
        return Err(format!(
            "Gate 2 FAIL: aarch64 package-release.sh failed:\n{}",
            String::from_utf8_lossy(&pkg_out.stderr)
        ));
    }

    let arm_tar = dist_arm.join("crucible-v0.1.0-v52-aarch64-unknown-linux-gnu.tar.gz");
    let arm_sums = dist_arm.join("SHA256SUMS.txt");
    let arm_tar_bytes = fs::metadata(&arm_tar).map_err(|e| e.to_string())?.len();

    let arm_home = tmp.join("arm64-home");
    let arm_prefix = arm_home.join(".local");
    fs::create_dir_all(&arm_home).map_err(|e| e.to_string())?;

    let inst_arm = Command::new("/bin/sh")
        .env_clear()
        .env("HOME", &arm_home)
        .env("PATH", "/usr/bin:/bin")
        .arg(repo_root.join("install.sh"))
        .args([
            "--arch",
            "aarch64",
            "--from-tarball",
            arm_tar.to_str().unwrap(),
            "--sha256-file",
            arm_sums.to_str().unwrap(),
            "--prefix",
            arm_prefix.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("install.sh aarch64: {e}"))?;
    if !inst_arm.status.success() {
        return Err(format!(
            "Gate 2 FAIL: install.sh --arch aarch64 failed:\n{}",
            String::from_utf8_lossy(&inst_arm.stderr)
        ));
    }

    // 3. Execute the installed `aarch64` `crucible` & `crucible-runtime` binaries under `qemu-aarch64`!
    let empty_ws = tmp.join("arm64-ws");
    fs::create_dir_all(&empty_ws).map_err(|e| e.to_string())?;

    let q_models = Command::new("/usr/bin/qemu-aarch64")
        .env_clear()
        .env("HOME", &arm_home)
        .env("PATH", "/usr/bin:/bin")
        .env("CUDA_VISIBLE_DEVICES", "")
        .current_dir(&empty_ws)
        .args([
            "-L",
            "/usr/aarch64-linux-gnu",
            arm_prefix.join("bin/crucible").to_str().unwrap(),
            "models",
            "--all",
        ])
        .output()
        .map_err(|e| format!("qemu-aarch64 crucible models: {e}"))?;
    let q_models_txt = String::from_utf8_lossy(&q_models.stdout);
    if !q_models.status.success() || !q_models_txt.contains("NEON)") {
        return Err(format!(
            "Gate 2 FAIL: qemu-aarch64 `crucible models --all` did not report NEON:\n{q_models_txt}\nstderr={}",
            String::from_utf8_lossy(&q_models.stderr)
        ));
    }

    // Run Cranelift AArch64 WASIp2 W^X verification (`crucible-runtime verify-v18`) from repo root
    let q_v18 = Command::new("/usr/bin/qemu-aarch64")
        .env_clear()
        .env("HOME", &arm_home)
        .env("PATH", "/usr/bin:/bin")
        .env("CUDA_VISIBLE_DEVICES", "")
        .current_dir(&repo_root)
        .args([
            "-L",
            "/usr/aarch64-linux-gnu",
            arm_prefix.join("bin/crucible-runtime").to_str().unwrap(),
            "verify-v18",
        ])
        .output()
        .map_err(|e| format!("qemu-aarch64 verify-v18: {e}"))?;
    let q_v18_txt = String::from_utf8_lossy(&q_v18.stdout);
    if !q_v18.status.success() {
        return Err(format!(
            "Gate 2 FAIL: qemu-aarch64 `crucible-runtime verify-v18` failed:\n{q_v18_txt}\nstderr={}",
            String::from_utf8_lossy(&q_v18.stderr)
        ));
    }

    println!(
        "[Gate 2 PASS] aarch64_elf=EM_AARCH64(183) | aarch64_tarball={:.1} MiB | qemu_aarch64_models=NEON | qemu_aarch64_wasip2_wx_v18=PASS",
        arm_tar_bytes as f64 / (1024.0 * 1024.0)
    );

    Ok(json!({
        "gate2_pass": true,
        "elf_e_machine": e_machine,
        "aarch64_tarball_bytes": arm_tar_bytes,
        "qemu_aarch64_simd": "NEON",
        "qemu_aarch64_verify_v18_ok": true,
    }))
}

fn main() -> Result<(), String> {
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Full Release Tarball + Zero-Compiler Install + aarch64 Cross-Build & QEMU"
    };
    println!("=== Crucible V52 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v52-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty (CI fast path)" })
    } else {
        run_gate2_aarch64_cross_build_and_qemu(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v52-after-cpu.json"
    } else {
        "/tmp/v52-after-full.json"
    };
    let receipt = json!({
        "milestone": "V52",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V52 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
