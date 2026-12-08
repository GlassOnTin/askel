//! Askel V60 Verification (`askel-v60-verify`):
//! Pitch Alignment + Clean-Environment End-to-End Release Dry-Run:
//! 1. Audits `README.md`, `VISION.md`, and `SECURITY.md` for `0` hardcoded `/home/` paths,
//!    `0` em-dashes in `README.md`, and valid local relative links.
//! 2. Packages a full release tarball via `./host/package-release.sh`, verifies `./install.sh`
//!    rejects a tampered `SHA256SUMS.txt` before extraction, and installs into a scrubbed
//!    compiler-free `env -i` consumer environment (`0` `rustc`, `0` `cargo`, `0` `git`, `0` `python`).
//! 3. Replays the exact `README.md` CLI transcript (`askel doctor`, `askel tour --blocks`,
//!    `askel tool find "pcm -> csv"`, `askel tool forge ema_lp`, `askel tool forge scope`,
//!    `askel pack scope -o scope.ask`, `askel verify scope.ask`) plus cross-store `UntrustedAuthor`
//!    rejection and `--trust-pubkey` import using ONLY the installed `$PREFIX/bin/askel` binary.
//! 4. Gate 2 (live `1x` RTX 5090 `Qwen4-35B-A3B` via the installed `$PREFIX/bin/askel` tarball
//!    binary outside the git checkout, with `ASKEL_WASM_RUSTC=/nonexistent/rustc`): replays the
//!    exact `README.md` plasma shader prompt (`forge_wasm_tool` -> `cow_fold` -> `invoke_wasm_tool`
//!    -> `mmproj` visual inspection) and verifies clean exit.

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use askel_serve::wasm_tool_store::WasmToolStore;
use askel_serve::wasm_ui_server::parse_ppm_p6;
use serde_json::{json, Value};

fn audit_docs_and_links() -> Result<(), String> {
    let readme = fs::read_to_string("README.md").map_err(|e| format!("read README.md: {e}"))?;
    if readme.contains('\u{2014}') {
        return Err("DocAuditFail: README.md contains em-dash U+2014".into());
    }
    for doc in ["README.md", "VISION.md", "SECURITY.md", "AGENTS.md", "CONTRIBUTING.md"] {
        if Path::new(doc).is_file() {
            let text = fs::read_to_string(doc).map_err(|e| format!("read {doc}: {e}"))?;
            if text.contains("/home/") {
                return Err(format!("DocAuditFail: {doc} contains hardcoded /home/ path"));
            }
        }
    }
    for req_link in [
        "assets/askel-hero.webp",
        "VISION.md",
        "SECURITY.md",
        "AGENTS.md",
        "forge/verification",
        "NOTICE",
        "LICENSE",
    ] {
        if !Path::new(req_link).exists() {
            return Err(format!("DocAuditFail: broken README target '{req_link}'"));
        }
    }
    for expected_snippet in [
        "askel tool find \"pcm -> csv\"",
        "askel tool forge ema_lp",
        "askel tool forge scope",
        "askel pack scope -o scope.ask",
        "UntrustedAuthor",
        "AGPL-3.0-or-later",
    ] {
        if !readme.contains(expected_snippet) {
            return Err(format!(
                "DocAuditFail: README.md missing expected snippet '{expected_snippet}'"
            ));
        }
    }
    Ok(())
}

fn build_scrubbed_userland_bin(tmp: &Path) -> Result<PathBuf, String> {
    let bin = tmp.join("scrubbed-bin");
    fs::create_dir_all(&bin).map_err(|e| e.to_string())?;
    let allowed = [
        "awk", "basename", "bwrap", "cat", "chmod", "cp", "dirname", "env", "find", "grep",
        "gzip", "head", "install", "mkdir", "mktemp", "mv", "printf", "prlimit", "pwd", "rm",
        "sed", "sh", "sha256sum", "sleep", "sort", "tar", "tr", "true", "uname",
    ];
    for tool in allowed {
        for dir in ["/usr/bin", "/bin"] {
            let src = Path::new(dir).join(tool);
            if src.is_file() {
                let _ = std::os::unix::fs::symlink(&src, bin.join(tool));
                break;
            }
        }
    }
    for forbidden in ["rustc", "cargo", "rustup", "git", "python", "python3", "gcc", "cc"] {
        if bin.join(forbidden).exists() {
            return Err(format!("scrubbed-bin unexpectedly contains {forbidden}"));
        }
    }
    Ok(bin)
}

fn run_installed(
    askel: &Path,
    home: &Path,
    path_dir: &Path,
    tools_dir: &Path,
    cwd: &Path,
    args: &[&str],
) -> Result<(i32, Vec<u8>, String), String> {
    let out = Command::new(askel)
        .env_clear()
        .env("HOME", home)
        .env("PATH", path_dir)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("ASKEL_TERM_GFX", "off")
        .env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
        .env("ASKEL_TOOLS_DIR", tools_dir)
        .current_dir(cwd)
        .args(args)
        .output()
        .map_err(|e| format!("spawn installed askel {args:?}: {e}"))?;
    Ok((
        out.status.code().unwrap_or(-1),
        out.stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

fn run_gate1_release_dry_run(tmp: &Path) -> Result<(Value, PathBuf, PathBuf), String> {
    let t0 = Instant::now();
    audit_docs_and_links()?;

    let target = if cfg!(target_arch = "aarch64") {
        "aarch64-unknown-linux-gnu"
    } else {
        "x86_64-unknown-linux-gnu"
    };
    let ver = "v0.1.0-rc0";
    let dist_dir = tmp.join("dist");
    fs::create_dir_all(&dist_dir).map_err(|e| e.to_string())?;

    // Locate compiled bin_dir alongside current_exe
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let bin_dir = exe
        .parent()
        .ok_or("cannot determine parent dir of askel-v60-verify")?;

    // 1. Package release tarball via `./host/package-release.sh`
    let pkg_out = Command::new("bash")
        .arg("host/package-release.sh")
        .arg(target)
        .arg(ver)
        .arg(&dist_dir)
        .arg(bin_dir)
        .output()
        .map_err(|e| format!("package-release.sh: {e}"))?;
    if !pkg_out.status.success() {
        return Err(format!(
            "Gate 1 FAIL: package-release.sh failed: {}",
            String::from_utf8_lossy(&pkg_out.stderr)
        ));
    }
    let tarball = dist_dir.join(format!("askel-{ver}-{target}.tar.gz"));
    let sums = dist_dir.join("SHA256SUMS.txt");
    let tarball_bytes = fs::metadata(&tarball).map_err(|e| e.to_string())?.len();

    let scrubbed_bin = build_scrubbed_userland_bin(tmp)?;
    let clean_home = tmp.join("consumer-home");
    let prefix = clean_home.join(".local");
    fs::create_dir_all(&clean_home).map_err(|e| e.to_string())?;

    // 2. Verify tampered SHA256SUMS.txt is hard-rejected before touching `$PREFIX`
    let bad_sums = tmp.join("BAD_SHA256SUMS.txt");
    fs::write(
        &bad_sums,
        format!("0000000000000000000000000000000000000000000000000000000000000000  askel-{ver}-{target}.tar.gz\n"),
    )
    .map_err(|e| e.to_string())?;
    let bad_inst = Command::new("/bin/sh")
        .env_clear()
        .env("HOME", &clean_home)
        .env("PATH", &scrubbed_bin)
        .arg("install.sh")
        .args([
            "--from-tarball",
            tarball.to_str().unwrap(),
            "--sha256-file",
            bad_sums.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if bad_inst.status.success() || prefix.exists() {
        return Err("Gate 1 FAIL: install.sh accepted tampered SHA256SUMS.txt!".into());
    }

    // 3. Clean `env -i` install via `./install.sh`
    let ok_inst = Command::new("/bin/sh")
        .env_clear()
        .env("HOME", &clean_home)
        .env("PATH", &scrubbed_bin)
        .arg("install.sh")
        .args([
            "--from-tarball",
            tarball.to_str().unwrap(),
            "--sha256-file",
            sums.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if !ok_inst.status.success() {
        return Err(format!(
            "Gate 1 FAIL: install.sh failed: {}",
            String::from_utf8_lossy(&ok_inst.stderr)
        ));
    }
    let installed_askel = prefix.join("bin/askel");
    if !installed_askel.is_file() {
        return Err("Gate 1 FAIL: installed askel binary missing".into());
    }

    // 4. Replay exact README workflow in an empty consumer workspace with `0` rustc / `0` git
    let work_ws = tmp.join("consumer-ws");
    let author_tools = tmp.join("author-tools");
    fs::create_dir_all(&work_ws).map_err(|e| e.to_string())?;

    let (doc_c, doc_b, doc_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &author_tools,
        &work_ws,
        &["doctor"],
    )?;
    let doc_s = String::from_utf8_lossy(&doc_b);
    if doc_c != 0
        || !doc_s.contains("[READY]    Tier 1")
        || !doc_s.contains("[OPTIONAL] Tier 3")
    {
        return Err(format!("Gate 1 FAIL: installed askel doctor failed: out={doc_s} err={doc_e}"));
    }

    let (tour_c, tour_b, tour_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &author_tools,
        &work_ws,
        &["tour", "--blocks"],
    )?;
    let tour_s = String::from_utf8_lossy(&tour_b);
    if tour_c != 0 || !tour_s.contains("Tour complete in") || !tour_s.contains('▀') {
        return Err(format!("Gate 1 FAIL: installed askel tour --blocks failed: err={tour_e}"));
    }

    // Exact README commands:
    let (f_c, f_b, _) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &author_tools,
        &work_ws,
        &["tool", "find", "pcm -> csv"],
    )?;
    if f_c != 0 || !String::from_utf8_lossy(&f_b).contains("pcm_samples") {
        return Err("Gate 1 FAIL: README `askel tool find \"pcm -> csv\"` failed".into());
    }

    let (fg1_c, fg1_b, fg1_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &author_tools,
        &work_ws,
        &[
            "tool",
            "forge",
            "ema_lp",
            "stream: in=csv out=csv => 0.4*x + 0.6*y_prev",
            "--test-in",
            "0, 10, 10",
            "--test-expect",
            "0.0000,4.0000,6.4000",
            "--quickcheck",
            "no_trap",
        ],
    )?;
    if fg1_c != 0 || !String::from_utf8_lossy(&fg1_b).contains("0 rustc") {
        return Err(format!("Gate 1 FAIL: README `ema_lp` forge failed: {fg1_e}"));
    }

    let (fg2_c, _, fg2_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &author_tools,
        &work_ws,
        &[
            "tool",
            "forge",
            "scope",
            "pipe: tone_pcm |> pcm_samples |> ema_lp |> plot_svg |> svg_render",
            "--test-in",
            "660,12,0.85",
            "--test-expect",
            "P6",
        ],
    )?;
    if fg2_c != 0 {
        return Err(format!("Gate 1 FAIL: README `scope` forge failed: {fg2_e}"));
    }

    let (pk_c, _, pk_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &author_tools,
        &work_ws,
        &["pack", "scope", "-o", "scope.ask"],
    )?;
    if pk_c != 0 {
        return Err(format!("Gate 1 FAIL: README `askel pack scope` failed: {pk_e}"));
    }

    let (vf_c, vf_b, vf_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &author_tools,
        &work_ws,
        &["verify", "scope.ask"],
    )?;
    let vf_s = String::from_utf8_lossy(&vf_b);
    if vf_c != 0
        || !vf_s.contains("ML-DSA-65 signature VERIFIED")
        || !vf_s.contains("0 ambient hardware grants")
    {
        return Err(format!("Gate 1 FAIL: `askel verify scope.ask` failed: out={vf_s} err={vf_e}"));
    }
    let author_pub = vf_s
        .lines()
        .find_map(|l| l.strip_prefix("author_pubkey:"))
        .and_then(|r| r.split_whitespace().next())
        .ok_or("could not parse author_pubkey from verify output")?
        .to_string();

    // 5. Cross-machine unpack: default `UntrustedAuthor` rejection, then `--trust-pubkey` success!
    let peer_tools = tmp.join("peer-tools");
    let (un_bad_c, _, un_bad_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &peer_tools,
        &work_ws,
        &["unpack", "scope.ask"],
    )?;
    if un_bad_c == 0 || !un_bad_e.contains("UntrustedAuthor") {
        return Err(format!(
            "Gate 1 FAIL: expected UntrustedAuthor on foreign cartridge unpack, got code={un_bad_c} err={un_bad_e}"
        ));
    }

    let (un_ok_c, _, un_ok_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &peer_tools,
        &work_ws,
        &["unpack", "scope.ask", "--trust-pubkey", &author_pub],
    )?;
    if un_ok_c != 0 {
        return Err(format!("Gate 1 FAIL: `--trust-pubkey` unpack failed: {un_ok_e}"));
    }

    let (run_c, run_b, run_e) = run_installed(
        &installed_askel,
        &clean_home,
        &scrubbed_bin,
        &peer_tools,
        &work_ws,
        &["tool", "run", "scope", "--input", "660,12,0.85"],
    )?;
    let ppm = parse_ppm_p6(&run_b)
        .ok_or_else(|| format!("Gate 1 FAIL: unpacked scope did not emit P6 (c={run_c}): {run_e}"))?;
    if (ppm.width, ppm.height) != (320, 160) {
        return Err(format!("Gate 1 FAIL: expected 320x160 P6, got {}x{}", ppm.width, ppm.height));
    }

    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "Gate 1 FAIL: /proc/self/maps dirty: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    let dry_run_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Gate 1 PASS] docs_audit=OK | tarball={:.1}MiB (tamper=REJECTED) | scrubbed_env_install=OK (0 rustc/git/python) | readme_replay=320x160_P6 (UntrustedAuthor=REJECTED, --trust-pubkey=OK) | total={dry_run_ms:.0}ms | rwxp=0 libcuda=0",
        tarball_bytes as f64 / (1024.0 * 1024.0)
    );

    Ok((
        json!({
            "gate1_pass": true,
            "tarball_bytes": tarball_bytes,
            "dry_run_ms": dry_run_ms,
            "readme_scope_p6": [ppm.width, ppm.height],
            "rwxp_mappings": maps.rwxp_mappings,
            "libcuda_mappings": maps.libcuda_mappings,
        }),
        installed_askel,
        scrubbed_bin,
    ))
}

fn run_gate2_installed_live_gpu(
    tmp: &Path,
    installed_askel: &Path,
    scrubbed_bin: &Path,
) -> Result<Value, String> {
    let ws = tmp.join("live-readme-ws");
    let tools = tmp.join("live-readme-tools");
    fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    fs::create_dir_all(&tools).map_err(|e| e.to_string())?;

    let host_home = env::var("HOME").map_err(|_| "HOME not set for Gate 2 model lookup")?;
    let t0 = Instant::now();
    let mut child = Command::new(installed_askel)
        .env_clear()
        .env("HOME", &host_home)
        .env("PATH", scrubbed_bin)
        .env("ASKEL_TERM_GFX", "off")
        .env("ASKEL_WASM_RUSTC", "/nonexistent/rustc")
        .env("ASKEL_TOOLS_DIR", &tools)
        .current_dir(&ws)
        .args(["--gpus", "0", "--no-save", "."])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn installed askel --gpus 0: {e}"))?;

    if let Some(mut sin) = child.stdin.take() {
        sin.write_all(
            b"Forge a zero-rustc 160x80 P6 plasma shader named plasma_demo, invoke it at t=0.5 to inspect the frame, and describe its colors in one short sentence.\n/quit\n",
        )
        .map_err(|e| e.to_string())?;
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let stdout_s = String::from_utf8_lossy(&out.stdout);
    let stderr_s = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!(
            "Gate 2 FAIL: installed askel --gpus 0 failed: stdout={stdout_s} stderr={stderr_s}"
        ));
    }
    for req in [
        "forge_wasm_tool(plasma_demo)",
        "cow_fold: plasma_demo",
        "invoke_wasm_tool(plasma_demo)",
        "visual frame(s)",
    ] {
        if !stdout_s.contains(req) {
            return Err(format!(
                "Gate 2 FAIL: installed live transcript missing '{req}':\n{stdout_s}"
            ));
        }
    }

    println!(
        "[Gate 2 PASS] installed_tarball_gpu=OK ({elapsed_s:.2}s, 0 rustc, forge+cow_fold+mmproj_p6=VERIFIED)"
    );

    Ok(json!({
        "gate2_pass": true,
        "elapsed_s": elapsed_s,
    }))
}

fn main() -> Result<(), String> {
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI Clean Release Dry-Run (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Full Release Dry-Run + Installed Tarball Live Qwen4 GPU Verification"
    };
    println!("=== Askel V60 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("askel-v60-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let (g1, installed_askel, scrubbed_bin) = run_gate1_release_dry_run(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_installed_live_gpu(&tmp, &installed_askel, &scrubbed_bin)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v60-after-cpu.json"
    } else {
        "/tmp/v60-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V60",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V60 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
