//! `askel-bwrap-test` — human-facing `cargo test` inside the unprivileged `bwrap`
//! execution domain, plus a headless workspace selfcheck gate.
//!
//! - Default mode executes `cargo test --offline` inside the same
//!   `systemd-run --user --scope -p MemoryMax=16G` + `/usr/bin/bwrap --unshare-all`
//!   containment the agent harness uses (`run_contained_cargo_test`, read-only
//!   `Cargo.toml`, `Cargo.lock`, `build.rs`, `tests/`). The target workspace compiles
//!   offline inside the namespace, so it needs a warm `Cargo.lock` and registry.
//! - `--selfcheck` re-runs the parent workspace's full release-mode `cargo test --workspace`
//!   with the user-session bus scrubbed from the environment. Reusing the release target avoids
//!   rebuilding a second debug test tree in CI. This is the cold-start gate:
//!   it fails loudly if any test silently depends on a desktop session being attached.
//!   It also rejects toolchains older than the channel pinned in `rust-toolchain.toml`
//!   (`wasmtime 51` requires `rustc >= 1.97.0`), regardless of what PATH resolves to.

use std::path::{Path, PathBuf};
use std::process::Command;

use askel_serve::sandbox_exec::{default_immutable_rel_paths, run_contained_cargo_test};

const SCRUBBED_VARS: &[&str] = &["DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"];

fn print_usage() {
    println!(
        "Usage:\n  askel-bwrap-test [--ws <workspace_dir>] [--timeout <secs>] [-- <extra cargo args>]\n  askel-bwrap-test --selfcheck\n  askel-bwrap-test -h | --help"
    );
}

fn run_contained(ws: &PathBuf, timeout_secs: u64, extra: &[String]) -> Result<(), String> {
    let imm = default_immutable_rel_paths();
    let extra_ref: Vec<&str> = extra.iter().map(|s| s.as_str()).collect();
    let outcome = run_contained_cargo_test(ws, &imm, &extra_ref, timeout_secs)?;
    print!("{}", outcome.output);
    println!(
        "CONTAINED cargo test: ws={} exit={} passed={} failed={} timed_out={} wall={:.0}ms",
        ws.display(),
        outcome.exit_code,
        outcome.passed,
        outcome.failed,
        outcome.timed_out,
        outcome.wall_ms
    );
    if outcome.exit_code != 0 || outcome.failed > 0 {
        return Err("contained cargo test failed".into());
    }
    Ok(())
}

/// `channel = "x.y.z"` from the repo-root `rust-toolchain.toml` (plain line scan).
fn pinned_channel(root: &Path) -> Option<String> {
    let text = std::fs::read_to_string(root.join("rust-toolchain.toml")).ok()?;
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("channel") {
            let rest = rest.trim();
            let rest = rest.strip_prefix('=')?.trim();
            let rest = rest.trim_matches(|c| c == '"' || c == '\'').trim();
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
        }
    }
    None
}

/// `(major, minor, patch)` from a `rustc`/`cargo` version string, or `None` for
/// channels like `stable`/`nightly` that carry no numeric version.
fn parse_semver(s: &str) -> Option<(u64, u64, u64)> {
    for tok in s.split_whitespace() {
        let parts: Vec<&str> = tok.split('.').collect();
        if parts.len() >= 2 && parts[0].chars().all(|c| c.is_ascii_digit()) {
            return Some((
                parts[0].parse().ok()?,
                parts[1].parse().ok()?,
                parts.get(2).and_then(|p| p.parse().ok()).unwrap_or(0),
            ));
        }
    }
    None
}

fn semver_at_least(got: (u64, u64, u64), want: (u64, u64, u64)) -> bool {
    (got.0, got.1, got.2) >= (want.0, want.1, want.2)
}

/// Probe one candidate cargo executable under the pinned toolchain and return its
/// version string when it satisfies the channel numeric requirement.
fn probe_cargo_candidate(candidate: &str, channel: &Option<String>) -> Option<String> {
    let mut c = Command::new(candidate);
    c.arg("--version");
    if let Some(ch) = channel {
        c.env("RUSTUP_TOOLCHAIN", ch);
    }
    let out = c.output().ok()?;
    let ver = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if ver.is_empty() {
        return None;
    }
    if let Some(want) = channel.as_ref().and_then(|ch| parse_semver(ch)) {
        // Version line looks like `cargo 1.97.1 (...)` — parse the whole line; a
        // candidate without a parseable version inside it cannot be trusted.
        let got = parse_semver(&ver)?;
        if !semver_at_least(got, want) {
            eprintln!(
                "  rejected {candidate}: `{ver}` < required rustc {}.{}",
                want.0, want.1
            );
            return None;
        }
    }
    Some(ver)
}

/// Select a cargo able to build this workspace: `$CARGO`, then the rustup shim
/// location, then PATH. Selection is evidence-based (`--version` probe under the
/// pinned toolchain), so a stale distro cargo in PATH cannot leak in.
fn select_cargo(channel: &Option<String>) -> Result<(String, String), String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(c) = std::env::var("CARGO") {
        if !c.trim().is_empty() {
            candidates.push(c);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(format!("{home}/.cargo/bin/cargo"));
    }
    candidates.push("cargo".into());

    for candidate in &candidates {
        if let Some(ver) = probe_cargo_candidate(candidate, channel) {
            return Ok((candidate.clone(), ver));
        }
    }
    match channel {
        Some(ch) => Err(format!(
            "no cargo satisfies the pinned toolchain `{ch}` — install it with `rustup toolchain install {ch}`"
        )),
        None => Err("no runnable cargo found (set $CARGO or install rustup)".into()),
    }
}

fn run_selfcheck() -> Result<(), String> {
    // Prefer the caller's working directory when it is a askel workspace root
    // (so a copied binary tests the clone it is invoked in), falling back to the
    // build-time manifest location (<root>/forge/askel-serve -> two parents up).
    let cwd_root = std::env::current_dir()
        .ok()
        .filter(|d| d.join("Cargo.toml").is_file() && d.join("rust-toolchain.toml").is_file());
    let root = if let Some(d) = cwd_root {
        d
    } else {
        let serve_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        serve_dir
            .parent()
            .and_then(|p| p.parent())
            .map(|p| p.to_path_buf())
            .ok_or("cannot resolve repo root from CARGO_MANIFEST_DIR")?
    };

    let channel = pinned_channel(&root);
    let (cargo, ver) = select_cargo(&channel)?;

    let mut scrubbed = Vec::new();
    let mut cmd = Command::new(&cargo);
    for var in SCRUBBED_VARS {
        if std::env::var_os(var).is_some() {
            cmd.env_remove(var);
            scrubbed.push((*var).to_string());
        }
    }
    if let Some(ch) = &channel {
        cmd.env("RUSTUP_TOOLCHAIN", ch);
    }
    cmd.args(["test", "--workspace", "--release"])
        .current_dir(&root);
    println!(
        "SELFCHECK: `{cargo} test --workspace --release` in {} using `{ver}` with scrubbed [{}]",
        root.display(),
        scrubbed.join(", ")
    );
    let out = cmd.output().map_err(|e| format!("spawn cargo test: {e}"))?;
    print!("{}", String::from_utf8_lossy(&out.stdout));
    eprint!("{}", String::from_utf8_lossy(&out.stderr));
    if out.status.success() {
        println!("SELFCHECK: ok — workspace suite passes with zero ambient session authority");
        Ok(())
    } else {
        Err(format!(
            "selfcheck failed (exit {}) — a test depends on the scrubbed environment",
            out.status.code().unwrap_or(-1)
        ))
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help" || a == "help") {
        print_usage();
        return Ok(());
    }
    if args.iter().any(|a| a == "--selfcheck") {
        return run_selfcheck();
    }

    let mut ws = PathBuf::from(".");
    let mut timeout_secs: u64 = 900;
    let mut extra: Vec<String> = Vec::new();
    let mut i = 0;
    let mut passthrough = false;
    while i < args.len() {
        if !passthrough {
            match args[i].as_str() {
                "--" => passthrough = true,
                "--ws" if i + 1 < args.len() => {
                    ws = PathBuf::from(&args[i + 1]);
                    i += 1;
                }
                "--timeout" if i + 1 < args.len() => {
                    timeout_secs = args[i + 1].parse().map_err(|_| "bad --timeout".to_string())?;
                    i += 1;
                }
                other => return Err(format!("unknown argument '{other}' (run --help)")),
            }
        } else {
            extra.push(args[i].clone());
        }
        i += 1;
    }
    run_contained(&ws, timeout_secs, &extra)
}
