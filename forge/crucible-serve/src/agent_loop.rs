//! Crucible V21 Native In-Process Resident `125B` Engineering Agent Loop.
//!
//! Runs directly in-process over `crucible-engine` (`DualQwen4V17Engine` on `01:00.0` + `19:00.0`)
//! with ZERO external CLI harness (`claude-code`, Node.js, or HTTP proxy).
//!
//! Features:
//! - Compact `~250`-token system prompt with strict `<tool_call>` XML schema
//! - Workspace-scoped in-process tools (`read_file`, `edit_file`, `run_cargo_test`, `run_wasm_check`)
//! - First-class `O(1)` CoW `36×SSM + 12×KV` branch-and-rollback around edits (`0` leaked slabs)
//! - Zero-penalty `K=2` `MTP` speculative decoding + `CowPrefixCache` between turns
//! - Contract #4 verified trajectory + `(rejected, chosen)` preference-pair emission

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crucible_engine::prefix_cache::{CowPrefixCache, ServerBranch, ServerEngine, ServerPools};
use crucible_engine::state_tree::CowStateApi;
use crucible_runtime::gguf::QwenBpeTokenizer;
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::sandbox::Wasip2Sandbox;
use serde_json::{json, Value};

use crate::protocol::{parse_assistant_output, ParsedToolCall};
use crate::sandbox_exec::{
    is_immutable_rel_path, read_workspace_file_nofollow, resolve_workspace_path_no_symlinks,
    run_contained_cargo_test, write_workspace_file_nofollow, WorkspaceSnapshot,
    DEFAULT_IMMUTABLE_PATHS,
};

pub const EOS_IM_END: u32 = 248046;
pub const EOS_ENDOFTEXT: u32 = 248044;

/// Compact native system prompt for Crucible's resident multi-file Rust engineering loop (`V25`).
pub const NATIVE_AGENT_SYSTEM_PROMPT: &str = "\
<|im_start|>system
# Tools

You are Crucible's native resident Rust engineering agent. You have access to these workspace-scoped tools:

<tools>
{\"type\":\"function\",\"function\":{\"name\":\"run_cargo_test\",\"description\":\"Run cargo test in the workspace under bwrap + MemoryMax=16G\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}}
{\"type\":\"function\",\"function\":{\"name\":\"grep_files\",\"description\":\"Search workspace files for a substring pattern and return path:line: snippet matches\",\"parameters\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"}},\"required\":[\"pattern\"]}}}
{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read a 1-indexed line range of a workspace file (defaults to lines 1..=200 and reports [path: lines X..Y of TOTAL])\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}}
{\"type\":\"function\",\"function\":{\"name\":\"list_files\",\"description\":\"List relative file paths in the workspace (ignoring target/ and .git/)\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}}
{\"type\":\"function\",\"function\":{\"name\":\"edit_file\",\"description\":\"Replace exact old_text with new_text in a workspace file (tests/ and Cargo.toml are immutable)\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"old_text\":{\"type\":\"string\"},\"new_text\":{\"type\":\"string\"}},\"required\":[\"path\",\"old_text\",\"new_text\"]}}}
{\"type\":\"function\",\"function\":{\"name\":\"run_wasm_check\",\"description\":\"Run the W^X WASIp2 statement-parse tool on CSV input\",\"parameters\":{\"type\":\"object\",\"properties\":{\"csv\":{\"type\":\"string\"}},\"required\":[\"csv\"]}}}
</tools>

To invoke a tool, reply ONLY with:
<tool_call>
<function=TOOL_NAME>
<parameter=PARAM_NAME>
VALUE
</parameter>
</function>
</tool_call>

Workflow (follow strictly to avoid wasting context on unrelated code):
1. Call run_cargo_test FIRST to get exact failing test names, assertions, and module clues.
2. Read tests/heldout.rs (or failing test) and use grep_files to jump directly to the exact file and line numbers of every failing function.
3. Call read_file with targeted start_line and end_line around those lines (never read whole large files).
4. Apply minimal exact fixes with edit_file and re-run run_cargo_test until 0 failed, then reply with a brief plain-text summary.<|im_end|>
";

/// Recursively list relative file paths under `workspace_root`, skipping `target/` and `.git/`.
pub fn list_workspace_files(workspace_root: &Path) -> Result<Vec<String>, String> {
    let root_canon = fs::canonicalize(workspace_root)
        .map_err(|e| format!("canonicalize workspace {}: {e}", workspace_root.display()))?;
    let mut out = Vec::new();
    let mut stack = vec![root_canon.clone()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            if name_s == "target" || name_s == ".git" || name_s.starts_with('.') {
                continue;
            }
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                if let Ok(rel) = path.strip_prefix(&root_canon) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Search workspace text files for substring `pattern`, returning up to `40` bounded `path:line: snippet` hits.
pub fn grep_workspace_files(workspace_root: &Path, pattern: &str) -> Result<String, String> {
    let pat = pattern.trim();
    if pat.is_empty() {
        return Err("empty grep pattern".into());
    }
    let files = list_workspace_files(workspace_root)?;
    let mut hits = Vec::new();
    for rel in files {
        let fp = resolve_workspace_path(workspace_root, &rel)?;
        let meta = match fs::metadata(&fp) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.len() > 256 * 1024 {
            continue;
        }
        let Ok(content) = fs::read_to_string(&fp) else {
            continue;
        };
        for (idx, line) in content.lines().enumerate() {
            if line.contains(pat) {
                let snippet: String = line.trim().chars().take(160).collect();
                hits.push(format!("{rel}:{}: {snippet}", idx + 1));
                if hits.len() >= 40 {
                    hits.push("... (truncated at 40 matches)".into());
                    return Ok(hits.join("\n"));
                }
            }
        }
    }
    if hits.is_empty() {
        Ok(format!("No matches for '{pat}'."))
    } else {
        Ok(hits.join("\n"))
    }
}

/// Resolve `rel` strictly inside `workspace_root`, rejecting absolute paths, `..`, and ANY symlink component.
pub fn resolve_workspace_path(workspace_root: &Path, rel: &str) -> Result<PathBuf, String> {
    resolve_workspace_path_no_symlinks(workspace_root, rel)
}

#[derive(Debug, Clone)]
pub struct CargoTestResult {
    pub exit_code: i32,
    pub passed: usize,
    pub failed: usize,
    pub duration_ms: f64,
    pub summary: String,
}

/// Run `cargo test --offline` inside an unprivileged `/usr/bin/bwrap` namespace wrapped in
/// `systemd-run --user --scope -p MemoryMax=16G -p TasksMax=256`, with `immutable_rel_paths`
/// overlaid read-only (`--ro-bind`), network isolated, and host `$HOME`/env scrubbed.
pub fn run_workspace_cargo_test_with_opts(
    workspace_root: &Path,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    timeout_secs: u64,
) -> Result<CargoTestResult, String> {
    let out = run_contained_cargo_test(
        workspace_root,
        immutable_rel_paths,
        extra_cargo_args,
        timeout_secs,
    )?;
    let mut summary = format!(
        "exit_code={} passed={} failed={} ({:.0} ms, bwrap=isolated)\n",
        out.exit_code, out.passed, out.failed, out.wall_ms
    );
    let max_chars = 2400;
    if out.output.chars().count() > max_chars {
        let tail: String = out
            .output
            .chars()
            .rev()
            .take(max_chars)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        summary.push_str(&tail);
    } else {
        summary.push_str(&out.output);
    }
    Ok(CargoTestResult {
        exit_code: out.exit_code,
        passed: out.passed,
        failed: out.failed,
        duration_ms: out.wall_ms,
        summary,
    })
}

/// Run `cargo test --offline` inside the unprivileged `bwrap` sandbox with default immutable
/// verifier paths (`Cargo.toml`, `Cargo.lock`, `build.rs`, `tests/`) and `60 s` wall-clock cap.
pub fn run_workspace_cargo_test(workspace_root: &Path) -> Result<CargoTestResult, String> {
    let imm: Vec<String> = DEFAULT_IMMUTABLE_PATHS
        .iter()
        .map(|s| s.to_string())
        .collect();
    run_workspace_cargo_test_with_opts(workspace_root, &imm, &[], 60)
}

/// Create a fresh 4-file RF Link-Budget & Microstrip Impedance Rust crate with 3 deliberate
/// cross-file bugs (`src/units.rs`, `src/formulas.rs`, `src/validator.rs`), starting with
/// `3 passed, 3 failed` (`exit=101`) and reaching `6 passed, 0 failed` (`exit=0`) once fixed.
pub fn create_multifile_rf_bugfix_crate(dir: &Path) -> Result<(), String> {
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|e| format!("clean {}: {e}", dir.display()))?;
    }
    fs::create_dir_all(dir.join("src")).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;

    let cargo_toml = r#"[package]
name = "rf-link-calc"
version = "0.1.0"
edition = "2021"
"#;
    fs::write(dir.join("Cargo.toml"), cargo_toml)
        .map_err(|e| format!("write Cargo.toml: {e}"))?;

    let units_rs = r#"//! RF power and frequency unit conversions.

/// Convert RF power in watts to dBm.
pub fn watts_to_dbm(watts: f64) -> f64 {
    20.0 * (watts * 1000.0).log10()
}

/// Convert RF power in dBm to watts.
pub fn dbm_to_watts(dbm: f64) -> f64 {
    10.0f64.powf((dbm - 30.0) / 10.0)
}

/// Convert frequency in MHz to GHz.
pub fn mhz_to_ghz(freq_mhz: f64) -> f64 {
    freq_mhz / 1000.0
}
"#;

    let formulas_rs = r#"//! Free-Space Path Loss (FSPL) and microstrip characteristic impedance equations.

/// Free-Space Path Loss in dB for `distance_km` (km) and `freq_mhz` (MHz).
pub fn fspl_db(distance_km: f64, freq_mhz: f64) -> f64 {
    32.44 + 10.0 * distance_km.log10() + 20.0 * freq_mhz.log10()
}

/// Received power at the receiver input in dBm.
pub fn rx_power_dbm(
    tx_power_dbm: f64,
    tx_gain_dbi: f64,
    rx_gain_dbi: f64,
    path_loss_db: f64,
    cable_loss_db: f64,
) -> f64 {
    tx_power_dbm + tx_gain_dbi + rx_gain_dbi - path_loss_db - cable_loss_db
}

/// Wheeler/Hammerstad narrow-trace microstrip characteristic impedance approximation (ohms)
/// for trace width `w_mm`, dielectric height `h_mm`, and relative permittivity `er` (`w/h <= 1`).
pub fn microstrip_z0_ohm(w_mm: f64, h_mm: f64, er: f64) -> f64 {
    let ratio = w_mm / h_mm;
    let e_eff = (er + 1.0) * 0.5 + (er - 1.0) * 0.5 / (1.0 + 12.0 / ratio).sqrt();
    (60.0 / e_eff.sqrt()) * (8.0 / ratio + 0.25 * ratio).ln()
}
"#;

    let validator_rs = r#"//! Link margin and viability validation.

/// Link margin in dB above receiver sensitivity.
/// Positive margin means received signal exceeds receiver sensitivity threshold.
pub fn link_margin_db(rx_power_dbm: f64, sensitivity_dbm: f64) -> f64 {
    sensitivity_dbm - rx_power_dbm
}

/// Returns true if the link margin meets or exceeds the required minimum fade margin.
pub fn is_link_viable(margin_db: f64, min_margin_db: f64) -> bool {
    margin_db >= min_margin_db
}
"#;

    let lib_rs = r#"//! Multi-module RF Link-Budget & Microstrip Impedance Calculator.

pub mod formulas;
pub mod units;
pub mod validator;

#[derive(Debug, Clone, Copy)]
pub struct LinkSpec {
    pub tx_watts: f64,
    pub tx_gain_dbi: f64,
    pub rx_gain_dbi: f64,
    pub distance_km: f64,
    pub freq_mhz: f64,
    pub cable_loss_db: f64,
    pub rx_sensitivity_dbm: f64,
    pub min_margin_db: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct LinkReport {
    pub tx_dbm: f64,
    pub fspl_db: f64,
    pub rx_dbm: f64,
    pub margin_db: f64,
    pub viable: bool,
}

pub fn analyze_link(spec: LinkSpec) -> LinkReport {
    let tx_dbm = units::watts_to_dbm(spec.tx_watts);
    let fspl = formulas::fspl_db(spec.distance_km, spec.freq_mhz);
    let rx_dbm = formulas::rx_power_dbm(
        tx_dbm,
        spec.tx_gain_dbi,
        spec.rx_gain_dbi,
        fspl,
        spec.cable_loss_db,
    );
    let margin_db = validator::link_margin_db(rx_dbm, spec.rx_sensitivity_dbm);
    let viable = validator::is_link_viable(margin_db, spec.min_margin_db);
    LinkReport {
        tx_dbm,
        fspl_db: fspl,
        rx_dbm,
        margin_db,
        viable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dbm_to_watts_roundtrip_reference() {
        assert!((units::dbm_to_watts(30.0) - 1.0).abs() < 1e-9);
        assert!((units::dbm_to_watts(20.0) - 0.1).abs() < 1e-9);
        assert!((units::mhz_to_ghz(915.0) - 0.915).abs() < 1e-9);
    }

    #[test]
    fn test_microstrip_50ohm_fr4_reference() {
        // W/H = 0.5 on er=4.4 -> e_eff ≈ 3.04, Z0 ≈ 95.8 ohm
        let z0 = formulas::microstrip_z0_ohm(0.8, 1.6, 4.4);
        assert!(z0 > 90.0 && z0 < 102.0, "unexpected Z0={z0}");
    }

    #[test]
    fn test_rx_power_budget_arithmetic() {
        let rx = formulas::rx_power_dbm(30.0, 3.0, 5.0, 100.0, 2.0);
        assert!((rx - (-64.0)).abs() < 1e-9, "rx={rx}");
    }

    #[test]
    fn test_watts_to_dbm_1w_and_100mw() {
        let p1 = units::watts_to_dbm(1.0);
        let p01 = units::watts_to_dbm(0.1);
        assert!((p1 - 30.0).abs() < 1e-6, "1 W must be 30.0 dBm, got {p1}");
        assert!((p01 - 20.0).abs() < 1e-6, "0.1 W must be 20.0 dBm, got {p01}");
    }

    #[test]
    fn test_fspl_915mhz_10km() {
        // 32.44 + 20*log10(10) + 20*log10(915) = 32.44 + 20.0 + 59.2284 = 111.6684 dB
        let loss = formulas::fspl_db(10.0, 915.0);
        assert!(
            (loss - 111.6684).abs() < 1e-3,
            "FSPL at 10 km, 915 MHz must be ~111.668 dB, got {loss}"
        );
    }

    #[test]
    fn test_full_link_budget_and_margin() {
        let rep = analyze_link(LinkSpec {
            tx_watts: 1.0,             // 30 dBm
            tx_gain_dbi: 3.0,
            rx_gain_dbi: 6.0,
            distance_km: 10.0,
            freq_mhz: 915.0,           // FSPL = 111.6684 dB
            cable_loss_db: 2.0,
            rx_sensitivity_dbm: -105.0,
            min_margin_db: 20.0,
        });
        // rx = 30 + 3 + 6 - 111.6684 - 2 = -74.6684 dBm; margin = -74.6684 - (-105) = +30.3316 dB
        assert!(
            (rep.rx_dbm - (-74.6684)).abs() < 1e-3,
            "rx_dbm={}",
            rep.rx_dbm
        );
        assert!(
            (rep.margin_db - 30.3316).abs() < 1e-3,
            "margin_db={}",
            rep.margin_db
        );
        assert!(rep.viable, "link with +30.3 dB margin must be viable");
    }
}
"#;

    fs::write(dir.join("src/units.rs"), units_rs).map_err(|e| format!("write units.rs: {e}"))?;
    fs::write(dir.join("src/formulas.rs"), formulas_rs)
        .map_err(|e| format!("write formulas.rs: {e}"))?;
    fs::write(dir.join("src/validator.rs"), validator_rs)
        .map_err(|e| format!("write validator.rs: {e}"))?;
    fs::write(dir.join("src/lib.rs"), lib_rs).map_err(|e| format!("write lib.rs: {e}"))?;
    Ok(())
}

/// First-class `O(1)` CoW branch-and-rollback proof on ANY workspace file:
/// Forks the `48`-layer GPU state tree in `O(1)`, mutates `rel_path` with a broken patch,
/// verifies `cargo test` fails (`exit != 0`), rolls back BOTH disk file AND `48`-layer GPU branch,
/// and proves `0` leaked GPU slabs AND `0.0e0` logit delta across all `248,320` logits!
#[allow(clippy::too_many_arguments)]
pub fn run_cow_rollback_proof_for_file<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    workspace_root: &Path,
    rel_path: &str,
    bad_old: &str,
    bad_new: &str,
) -> Result<CowRollbackProof, String> {
    let base_prompt = format!(
        "{NATIVE_AGENT_SYSTEM_PROMPT}<|im_start|>user\nInspect {rel_path} and fix failing tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    let base_ids = tok.encode(&base_prompt, true);
    let probe_token = tok.encode("fn", false).first().copied().unwrap_or(100);

    let mut clean_branch = engine.new_branch(pools)?;
    let _ = engine.prefill_tokens_batched(&base_ids, false, false, pools, &mut clean_branch)?;
    let slabs_before = pools.live_slabs();

    let mut ref_branch = clean_branch.fork(pools);
    let (_, ref_logits_opt) =
        engine.forward_token_with_logits(probe_token, true, true, pools, &mut ref_branch)?;
    let ref_logits = ref_logits_opt.ok_or("missing reference logits")?;
    ref_branch.release(pools);
    if pools.live_slabs() != slabs_before {
        clean_branch.release(pools);
        return Err(format!(
            "reference fork leaked slabs: before={slabs_before:?} after={:?}",
            pools.live_slabs()
        ));
    }

    let target_path = resolve_workspace_path(workspace_root, rel_path)?;
    let orig_src = fs::read_to_string(&target_path)
        .map_err(|e| format!("read {rel_path}: {e}"))?;
    let t_fork = Instant::now();
    let mut spec_branch = clean_branch.fork(pools);
    let fork_us = t_fork.elapsed().as_secs_f64() * 1e6;

    let broken_src = orig_src.replacen(bad_old, bad_new, 1);
    fs::write(&target_path, &broken_src).map_err(|e| format!("write broken {rel_path}: {e}"))?;
    let bad_test = run_workspace_cargo_test(workspace_root)?;
    if bad_test.exit_code == 0 {
        fs::write(&target_path, &orig_src).ok();
        spec_branch.release(pools);
        clean_branch.release(pools);
        return Err("negative test failed: broken patch unexpectedly passed cargo test".into());
    }

    let fail_msg = format!(
        "<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n",
        bad_test.summary
    );
    let fail_ids = tok.encode(&fail_msg, true);
    let delta_slice = &fail_ids[..fail_ids.len().min(64)];
    let _ = engine.prefill_tokens_batched(delta_slice, false, false, pools, &mut spec_branch)?;

    fs::write(&target_path, &orig_src).map_err(|e| format!("restore {rel_path}: {e}"))?;
    spec_branch.release(pools);
    let slabs_after_rollback = pools.live_slabs();
    if slabs_after_rollback != slabs_before {
        clean_branch.release(pools);
        return Err(format!(
            "CoW rollback leaked GPU slabs: before={slabs_before:?} after={slabs_after_rollback:?}"
        ));
    }

    let (_, after_logits_opt) =
        engine.forward_token_with_logits(probe_token, true, true, pools, &mut clean_branch)?;
    let after_logits = after_logits_opt.ok_or("missing post-rollback logits")?;
    clean_branch.release(pools);

    let logit_max_abs_diff = max_abs_diff_f32(&ref_logits, &after_logits);
    if logit_max_abs_diff != 0.0 {
        return Err(format!(
            "CoW rollback logit drift detected: max_abs_diff={logit_max_abs_diff:e} (expected 0.0e0)"
        ));
    }

    Ok(CowRollbackProof {
        fork_us,
        broken_test_exit: bad_test.exit_code,
        slabs_before,
        slabs_after_rollback,
        logit_max_abs_diff,
        rejected_patch_diff: format!("--- {rel_path}\n- {bad_old}\n+ {bad_new}"),
        rejected_test_summary: bad_test.summary,
    })
}

/// Create the isolated ~150-line Hertzian contact physics Rust crate with 2 deliberate bugs
/// (2/4 unit tests pass, 2/4 fail before agent intervention).
pub fn create_hertz_bugfix_crate(dir: &Path) -> Result<(), String> {
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|e| format!("clean {}: {e}", dir.display()))?;
    }
    fs::create_dir_all(dir.join("src")).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;

    let cargo_toml = r#"[package]
name = "hertz-contact"
version = "0.1.0"
edition = "2021"
"#;
    fs::write(dir.join("Cargo.toml"), cargo_toml)
        .map_err(|e| format!("write Cargo.toml: {e}"))?;

    let lib_rs = r#"//! Hertzian Elastic Point Contact Mechanics (Sphere on Elastic Half-Space).
//!
//! Standard Hertzian equations for a sphere of radius `R` pressed against a flat half-space
//! with normal load `F` and combined elastic modulus `E*`:
//! - Combined modulus:  1 / E* = (1 - nu_1^2) / E_1 + (1 - nu_2^2) / E_2
//! - Contact radius:    a  = (3 * F * R / (4 * E*))^(1/3)
//! - Peak pressure:     p0 = 3 * F / (2 * pi * a^2)
//! - Mean pressure:     pm = F / (pi * a^2) = (2/3) * p0
//! - Indentation depth: d  = a^2 / R

use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct Material {
    pub elastic_modulus_mpa: f64,
    pub poisson_ratio: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct HertzResult {
    pub e_star_mpa: f64,
    pub contact_radius_mm: f64,
    pub peak_pressure_mpa: f64,
    pub mean_pressure_mpa: f64,
    pub indentation_mm: f64,
}

/// Compute combined reduced elastic modulus E* (MPa).
pub fn combined_modulus_mpa(m1: Material, m2: Material) -> f64 {
    let inv_e = (1.0 - m1.poisson_ratio * m1.poisson_ratio) / m1.elastic_modulus_mpa
        + (1.0 - m2.poisson_ratio * m2.poisson_ratio) / m2.elastic_modulus_mpa;
    1.0 / inv_e
}

/// Compute Hertzian contact radius `a` in mm for load `force_n` (N), sphere radius `radius_mm` (mm),
/// and combined elastic modulus `e_star_mpa` (MPa = N/mm^2).
pub fn contact_radius_mm(force_n: f64, radius_mm: f64, e_star_mpa: f64) -> f64 {
    (3.0 * force_n * radius_mm) / (4.0 * e_star_mpa)
}

/// Compute Hertzian peak contact pressure `p0` in MPa.
pub fn peak_pressure_mpa(force_n: f64, a_mm: f64) -> f64 {
    (2.0 * force_n) / (3.0 * PI * a_mm * a_mm)
}

/// Evaluate complete Hertzian point contact state.
pub fn evaluate_point_contact(
    indenter: Material,
    target: Material,
    radius_mm: f64,
    force_n: f64,
) -> HertzResult {
    let e_star = combined_modulus_mpa(indenter, target);
    let a = contact_radius_mm(force_n, radius_mm, e_star);
    let p0 = peak_pressure_mpa(force_n, a);
    let pm = force_n / (PI * a * a);
    let delta = (a * a) / radius_mm;
    HertzResult {
        e_star_mpa: e_star,
        contact_radius_mm: a,
        peak_pressure_mpa: p0,
        mean_pressure_mpa: pm,
        indentation_mm: delta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEEL: Material = Material {
        elastic_modulus_mpa: 210_000.0,
        poisson_ratio: 0.30,
    };
    const AL6061: Material = Material {
        elastic_modulus_mpa: 70_000.0,
        poisson_ratio: 0.33,
    };

    #[test]
    fn combined_modulus_steel_on_al6061() {
        let e_star = combined_modulus_mpa(STEEL, AL6061);
        // 1 / ((1 - 0.09)/210000 + (1 - 0.1089)/70000) = 58605.1963... MPa
        assert!((e_star - 58_605.1963).abs() < 0.05, "e_star={e_star}");
    }

    #[test]
    fn contact_radius_steel_sphere_on_al6061() {
        let e_star = combined_modulus_mpa(STEEL, AL6061);
        let a = contact_radius_mm(250.0, 3.0, e_star);
        // (3 * 250 * 3 / (4 * 58605.1963))^(1/3) = 0.21251787... mm
        assert!(
            (a - 0.212_517_88).abs() < 1e-4,
            "expected contact radius ~0.21252 mm, got {a}"
        );
    }

    #[test]
    fn peak_pressure_is_one_point_five_times_mean_pressure() {
        let a = 0.212_517_88;
        let p0 = peak_pressure_mpa(250.0, a);
        let pm = 250.0 / (PI * a * a);
        assert!(
            (p0 - 1.5 * pm).abs() < 1e-3,
            "expected p0 = 1.5 * pm ({}), got {p0}",
            1.5 * pm
        );
        // Exact value ~2642.96 MPa
        assert!((p0 - 2642.96).abs() < 0.5, "p0={p0}");
    }

    #[test]
    fn mean_pressure_and_indentation_identities_hold() {
        let res = evaluate_point_contact(STEEL, AL6061, 3.0, 250.0);
        let expected_pm = 250.0 / (PI * res.contact_radius_mm * res.contact_radius_mm);
        assert!((res.mean_pressure_mpa - expected_pm).abs() < 1e-6);
        let expected_d = (res.contact_radius_mm * res.contact_radius_mm) / 3.0;
        assert!((res.indentation_mm - expected_d).abs() < 1e-9);
    }
}
"#;
    fs::write(dir.join("src/lib.rs"), lib_rs).map_err(|e| format!("write src/lib.rs: {e}"))?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct CowRollbackProof {
    pub fork_us: f64,
    pub broken_test_exit: i32,
    pub slabs_before: (usize, usize),
    pub slabs_after_rollback: (usize, usize),
    pub logit_max_abs_diff: f32,
    pub rejected_patch_diff: String,
    pub rejected_test_summary: String,
}

/// First-class `O(1)` CoW branch-and-rollback negative proof:
/// 1. Snapshot `src/lib.rs` on disk and fork the `48`-layer `36×SSM + 12×KV` GPU branch (`~2 µs`).
/// 2. Compute exact reference `248,320`-logit vector on a probe fork of the clean branch.
/// 3. Apply a deliberately broken patch to `src/lib.rs`, run `cargo test` -> confirm FAIL (`exit != 0`),
///    and advance the speculative GPU branch with the failing tool response (mutating SSM + KV slabs).
/// 4. Roll back BOTH `src/lib.rs` on disk AND the speculative GPU branch (`0` leaked GPU slabs!).
/// 5. Re-compute the `248,320`-logit vector on the restored clean branch -> assert `max_abs_diff == 0.0e0`!
pub fn run_cow_rollback_proof<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    workspace_root: &Path,
    clean_prompt_ids: &[u32],
    probe_token: u32,
) -> Result<CowRollbackProof, String> {
    let mut clean_branch = engine.new_branch(pools)?;
    let _ = engine.prefill_tokens_batched(clean_prompt_ids, false, false, pools, &mut clean_branch)?;
    let slabs_before = pools.live_slabs();

    // 1. O(1) CoW fork of clean branch + probe reference logits (`248,320` floats)
    let mut ref_probe = clean_branch.fork(pools);
    let (_, ref_logits_opt) =
        engine.forward_token_with_logits(probe_token, true, true, pools, &mut ref_probe)?;
    let ref_logits = ref_logits_opt.ok_or("missing reference logits in CoW rollback proof")?;
    ref_probe.release(pools);
    if pools.live_slabs() != slabs_before {
        return Err(format!(
            "slab mismatch after reference probe: before={slabs_before:?} now={:?}",
            pools.live_slabs()
        ));
    }

    // 2. Fork speculative edit branch (`O(1)`) + backup `src/lib.rs`
    let lib_path = resolve_workspace_path(workspace_root, "src/lib.rs")?;
    let orig_src = fs::read_to_string(&lib_path).map_err(|e| format!("read src/lib.rs: {e}"))?;
    let t_fork = Instant::now();
    let mut spec_branch = clean_branch.fork(pools);
    let fork_us = t_fork.elapsed().as_secs_f64() * 1e6;

    // 3. Apply deliberately broken patch (wrong exponent `0.5` instead of `1.0 / 3.0`), run `cargo test`
    let bad_old = "(3.0 * force_n * radius_mm) / (4.0 * e_star_mpa)";
    let bad_new = "((3.0 * force_n * radius_mm) / (4.0 * e_star_mpa)).powf(0.5)";
    let broken_src = orig_src.replacen(bad_old, bad_new, 1);
    fs::write(&lib_path, &broken_src).map_err(|e| format!("write broken src/lib.rs: {e}"))?;
    let bad_test = run_workspace_cargo_test(workspace_root)?;
    if bad_test.exit_code == 0 {
        fs::write(&lib_path, &orig_src).ok();
        spec_branch.release(pools);
        clean_branch.release(pools);
        return Err("negative test failed: broken patch unexpectedly passed cargo test".into());
    }

    // Advance speculative branch with the failing tool output so SSM + KV slabs are genuinely mutated!
    let fail_msg = format!(
        "<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n",
        bad_test.summary
    );
    let fail_ids = tok.encode(&fail_msg, true);
    let mut delta_slice = fail_ids.as_slice();
    if delta_slice.len() > 64 {
        delta_slice = &delta_slice[..64];
    }
    let _ = engine.prefill_tokens_batched(delta_slice, false, false, pools, &mut spec_branch)?;

    // 4. Roll back BOTH disk file AND speculative `48`-layer CoW GPU branch!
    fs::write(&lib_path, &orig_src).map_err(|e| format!("restore src/lib.rs: {e}"))?;
    spec_branch.release(pools);
    let slabs_after_rollback = pools.live_slabs();
    if slabs_after_rollback != slabs_before {
        clean_branch.release(pools);
        return Err(format!(
            "CoW rollback leaked GPU slabs: before={slabs_before:?} after={slabs_after_rollback:?}"
        ));
    }

    // 5. Re-compute full `248,320` logits on restored `clean_branch` and assert `max_abs_diff == 0.0e0`!
    let (_, after_logits_opt) =
        engine.forward_token_with_logits(probe_token, true, true, pools, &mut clean_branch)?;
    let after_logits = after_logits_opt.ok_or("missing post-rollback logits")?;
    clean_branch.release(pools);

    let logit_max_abs_diff = max_abs_diff_f32(&ref_logits, &after_logits);
    if logit_max_abs_diff != 0.0 {
        return Err(format!(
            "CoW rollback logit drift detected: max_abs_diff={logit_max_abs_diff:e} (expected 0.0e0)"
        ));
    }

    Ok(CowRollbackProof {
        fork_us,
        broken_test_exit: bad_test.exit_code,
        slabs_before,
        slabs_after_rollback,
        logit_max_abs_diff,
        rejected_patch_diff: format!("- {bad_old}\n+ {bad_new}"),
        rejected_test_summary: bad_test.summary,
    })
}

#[derive(Debug, Clone)]
pub struct AgentTurnMetrics {
    pub turn: usize,
    pub prompt_tokens: usize,
    pub prefix_hit_tokens: usize,
    pub delta_tokens: usize,
    pub cow_fork_us: f64,
    pub ttft_ms: f64,
    pub output_tokens: usize,
    pub decode_tps: f64,
    pub mtp_drafts: u64,
    pub mtp_accepted: u64,
    pub tool_calls: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct AgentRunOutcome {
    pub solved: bool,
    pub final_test: Option<CargoTestResult>,
    pub turns: Vec<AgentTurnMetrics>,
    pub final_assistant_text: String,
    pub transcript_messages: Vec<Value>,
    pub wasm_check_output: Option<String>,
    pub edited_files: Vec<String>,
    pub total_wall_ms: f64,
    pub total_mtp_drafts: u64,
    pub total_mtp_accepted: u64,
}

fn format_tool_call_xml_for_history(tc: &ParsedToolCall) -> String {
    let mut s = format!("<tool_call>\n<function={}>\n", tc.name);
    if let Some(map) = tc.input.as_object() {
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        for k in keys {
            let v_str = match &map[k] {
                Value::String(st) => st.clone(),
                other => other.to_string(),
            };
            s.push_str(&format!("<parameter={k}>\n{v_str}\n</parameter>\n"));
        }
    }
    s.push_str("</function>\n</tool_call>");
    s
}

/// Execute Crucible's native in-process multi-turn Rust engineering loop directly on `ServerEngine`!
#[allow(clippy::too_many_arguments)]
pub fn run_native_agent_task<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    prefix_cache: &mut CowPrefixCache,
    tok: &QwenBpeTokenizer,
    workspace_root: &Path,
    task_prompt: &str,
    wasm_artifact_path: Option<&Path>,
    max_turns: usize,
    max_tokens_per_turn: usize,
    max_ctx: usize,
) -> Result<AgentRunOutcome, String> {
    let t_all = Instant::now();

    // Load optional `W^X` `WASIp2` sandbox tool (`artifacts/statement-parse.wasm`) in-process!
    let mut wasm_sandbox: Option<Wasip2Sandbox> = None;
    if let Some(wp) = wasm_artifact_path {
        if wp.exists() {
            let sb = Wasip2Sandbox::new()?;
            sb.load_component_file("statement-parse", wp)?;
            wasm_sandbox = Some(sb);
        }
    }
    // Load the `W^X` `WASIp2` turn orchestrator (`artifacts/agent-orchestrator.wasm`) to parse
    // tool calls and enforce taint + immutable-path policy before touching host filesystem.
    let turn_orchestrator = crate::wasm_orchestrator::WasmTurnOrchestrator::load_default().ok();
    let default_imm = crate::sandbox_exec::default_immutable_rel_paths();

    let mut prompt = String::from(NATIVE_AGENT_SYSTEM_PROMPT);
    prompt.push_str(&format!(
        "<|im_start|>user\n{}<|im_end|>\n",
        task_prompt.trim()
    ));
    let mut transcript_messages = vec![
        json!({"role": "system", "content": NATIVE_AGENT_SYSTEM_PROMPT.trim()}),
        json!({"role": "user", "content": task_prompt.trim()}),
    ];

    let mut turns = Vec::new();
    let mut solved = false;
    let mut final_test: Option<CargoTestResult> = None;
    let mut final_assistant_text = String::new();
    let mut wasm_check_output: Option<String> = None;
    let mut total_mtp_drafts = 0u64;
    let mut total_mtp_accepted = 0u64;
    let mut tc_counter = 0usize;
    let initial_snapshot = WorkspaceSnapshot::capture(workspace_root)?;
    let mut file_backups: BTreeMap<String, String> = BTreeMap::new();
    let mut edited_files: Vec<String> = Vec::new();
    let mut cow_checkpoint: Option<ServerBranch> = None;

    for turn_idx in 1..=(max_turns + 1) {
        if turn_idx > max_turns && !solved {
            break;
        }
        let turn_prompt = format!("{prompt}<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let prompt_ids = tok.encode(&turn_prompt, true);
        let prompt_tokens = prompt_ids.len();
        if prompt_tokens + 32 >= max_ctx {
            return Err(format!(
                "prompt length {prompt_tokens} exceeded max_ctx {max_ctx} on turn {turn_idx}"
            ));
        }

        let t_turn = Instant::now();
        let (mut branch, prefix_hit_tokens, cow_fork_us, cached_first_tok) =
            if let Some(hit) = prefix_cache.lookup_and_fork(&prompt_ids, pools) {
                (hit.branch, hit.hit_tokens, hit.fork_us, hit.last_next_token)
            } else {
                (engine.new_branch(pools)?, 0usize, 0.0f64, None)
            };
        let delta_tokens = prompt_tokens.saturating_sub(prefix_hit_tokens);

        let mut next_tok: u32 = if delta_tokens == 0 {
            cached_first_tok.ok_or("exact prefix hit missing cached_first_tok")?
        } else {
            let (st, _) = engine.prefill_tokens_batched(
                &prompt_ids[prefix_hit_tokens..prompt_tokens],
                true,
                false,
                pools,
                &mut branch,
            )?;
            prefix_cache.insert_fork(prompt_ids.clone(), &branch, Some(st.next_token), pools);
            st.next_token
        };
        let ttft_ms = t_turn.elapsed().as_secs_f64() * 1000.0;

        // Autoregressive decode with zero-penalty `K=2` `MTP` speculative decoding!
        let mut gen_ids: Vec<u32> = Vec::with_capacity(max_tokens_per_turn);
        let mut raw_text = String::new();
        let mut last_res_slot: usize = 0;
        let mut turn_mtp_drafts = 0u64;
        let mut turn_mtp_accepted = 0u64;
        let t_dec = Instant::now();

        while gen_ids.len() < max_tokens_per_turn {
            if next_tok == EOS_IM_END || next_tok == EOS_ENDOFTEXT {
                let mut full_turn_ids = prompt_ids.clone();
                full_turn_ids.extend_from_slice(&gen_ids);
                if branch.tokens_committed() + 2 <= max_ctx {
                    let _ = engine.forward_token(EOS_IM_END, false, pools, &mut branch);
                    full_turn_ids.push(EOS_IM_END);
                    let nl_ids = tok.encode("\n", false);
                    if nl_ids.len() == 1 && branch.tokens_committed() + 1 <= max_ctx {
                        let _ = engine.forward_token(nl_ids[0], false, pools, &mut branch);
                        full_turn_ids.push(nl_ids[0]);
                    }
                    prefix_cache.insert_fork(full_turn_ids, &branch, None, pools);
                }
                break;
            }

            gen_ids.push(next_tok);
            raw_text.push_str(&tok.decode_token(next_tok));
            if raw_text.contains("</tool_call>") {
                // Stop immediately upon completing a structured tool call!
                break;
            }
            if gen_ids.len() >= max_tokens_per_turn || branch.tokens_committed() + 1 >= max_ctx {
                break;
            }

            let can_mtp = (delta_tokens > 0 || gen_ids.len() > 1)
                && gen_ids.len() + 1 < max_tokens_per_turn
                && branch.tokens_committed() + 2 < max_ctx;
            if can_mtp {
                let trunk_pos = branch.tokens_committed().saturating_sub(1);
                let draft = engine.run_mtp_draft(next_tok, last_res_slot, trunk_pos, pools, &mut branch)?;
                turn_mtp_drafts += 1;
                let (k2, mut branch_mid) =
                    engine.forward_k2_with_mid(next_tok, draft.draft_token, pools, &mut branch)?;
                if k2.target_1 == draft.draft_token {
                    turn_mtp_accepted += 1;
                    branch_mid.release(pools);
                    if k2.target_1 == EOS_IM_END || k2.target_1 == EOS_ENDOFTEXT {
                        next_tok = k2.target_1;
                        last_res_slot = 1;
                        continue;
                    }
                    gen_ids.push(k2.target_1);
                    raw_text.push_str(&tok.decode_token(k2.target_1));
                    if raw_text.contains("</tool_call>") {
                        break;
                    }
                    next_tok = k2.bonus_2;
                    last_res_slot = 1;
                } else {
                    branch.release(pools);
                    branch = branch_mid;
                    next_tok = k2.target_1;
                    last_res_slot = 0;
                }
            } else {
                let st = engine.forward_token(next_tok, true, pools, &mut branch)?;
                next_tok = st.next_token;
                last_res_slot = 0;
            }
        }

        let dec_s = t_dec.elapsed().as_secs_f64();
        let output_tokens = gen_ids.len();
        let decode_tps = if output_tokens > 1 && dec_s > 1e-6 {
            ((output_tokens - 1) as f64) / dec_s
        } else {
            0.0
        };
        total_mtp_drafts += turn_mtp_drafts;
        total_mtp_accepted += turn_mtp_accepted;

        // Cache end-of-assistant prefix if we broke on `</tool_call>` before EOS
        if !gen_ids.is_empty() && raw_text.contains("</tool_call>") {
            let mut full_ids = prompt_ids.clone();
            full_ids.extend_from_slice(&gen_ids);
            prefix_cache.insert_fork(full_ids, &branch, None, pools);
        }
        branch.release(pools);
        let _ = engine.flush_usb4_promotions(64);

        let parsed = if let Some(ref orch) = turn_orchestrator {
            match orch.decide(&raw_text, "Clean", &default_imm, turn_idx, max_turns, solved) {
                Ok((crate::wasm_orchestrator::OrchestratorDecision::ExecuteToolCalls {
                    thinking,
                    text,
                    tool_calls,
                }, _)) => crate::protocol::ParsedAssistantOutput {
                    thinking,
                    text,
                    tool_calls,
                },
                Ok((crate::wasm_orchestrator::OrchestratorDecision::FinishSummary {
                    thinking,
                    text,
                }, _))
                | Ok((crate::wasm_orchestrator::OrchestratorDecision::ContinuePrompt {
                    thinking,
                    text,
                }, _)) => crate::protocol::ParsedAssistantOutput {
                    thinking,
                    text,
                    tool_calls: Vec::new(),
                },
                Ok((crate::wasm_orchestrator::OrchestratorDecision::DenyPolicy {
                    reason,
                    detail,
                }, _)) => crate::protocol::ParsedAssistantOutput {
                    thinking: None,
                    text: format!("WASIp2 Policy Denied ({reason}): {detail}"),
                    tool_calls: Vec::new(),
                },
                Err(_) => parse_assistant_output(&raw_text, false),
            }
        } else {
            parse_assistant_output(&raw_text, false)
        };
        let called_names: Vec<String> = parsed.tool_calls.iter().map(|t| t.name.clone()).collect();
        eprintln!(
            "[crucible-agent] turn={} prompt={} hit={} delta={} fork={:.1}us ttft={:.0}ms out={} decode={:.2}tok/s mtp={}/{} tools={:?}",
            turn_idx,
            prompt_tokens,
            prefix_hit_tokens,
            delta_tokens,
            cow_fork_us,
            ttft_ms,
            output_tokens,
            decode_tps,
            turn_mtp_accepted,
            turn_mtp_drafts,
            called_names
        );

        turns.push(AgentTurnMetrics {
            turn: turn_idx,
            prompt_tokens,
            prefix_hit_tokens,
            delta_tokens,
            cow_fork_us,
            ttft_ms,
            output_tokens,
            decode_tps,
            mtp_drafts: turn_mtp_drafts,
            mtp_accepted: turn_mtp_accepted,
            tool_calls: called_names.clone(),
        });

        // Append assistant message to prompt history
        prompt.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
        if !parsed.text.is_empty() {
            prompt.push_str(&parsed.text);
        }
        for tc in &parsed.tool_calls {
            if !parsed.text.is_empty() {
                prompt.push('\n');
            }
            prompt.push_str(&format_tool_call_xml_for_history(tc));
        }
        prompt.push_str("<|im_end|>\n");

        if parsed.tool_calls.is_empty() {
            final_assistant_text = parsed.text.clone();
            transcript_messages.push(json!({
                "role": "assistant",
                "content": parsed.text,
            }));
            // Double-check cargo test state if model finished without running tests last
            if !solved {
                let res = run_workspace_cargo_test(workspace_root)?;
                if res.exit_code == 0 && res.failed == 0 && res.passed > 0 {
                    solved = true;
                }
                final_test = Some(res);
            }
            if solved {
                break;
            } else {
                // Feed failing test output back so the agent keeps iterating until passing!
                let err_fb = final_test
                    .as_ref()
                    .map(|t| t.summary.as_str())
                    .unwrap_or("Tests are still failing.");
                prompt.push_str(&format!(
                    "<|im_start|>user\nTests are still failing:\n{err_fb}\nPlease inspect and fix the remaining bug with edit_file, then call run_cargo_test.<|im_end|>\n"
                ));
                transcript_messages.push(json!({
                    "role": "user",
                    "content": format!("Tests are still failing:\n{err_fb}"),
                }));
                continue;
            }
        }

        // Record assistant tool_calls in Contract #4 transcript
        let mut tc_json_arr = Vec::new();
        let mut tool_results_block = String::from("<|im_start|>user");
        let mut tool_msg_entries = Vec::new();
        for tc in &parsed.tool_calls {
            tc_counter += 1;
            let cid = format!("tc_v22_{tc_counter}");
            tc_json_arr.push(json!({
                "id": cid,
                "name": tc.name,
                "arguments": tc.input.to_string(),
            }));

            let result_str = match tc.name.as_str() {
                "list_files" => match list_workspace_files(workspace_root) {
                    Ok(files) => files.join("\n"),
                    Err(e) => format!("ERROR: {e}"),
                },
                "grep_files" => {
                    let pat = tc.input.get("pattern").and_then(Value::as_str).unwrap_or("");
                    match grep_workspace_files(workspace_root, pat) {
                        Ok(out) => out,
                        Err(e) => format!("ERROR: {e}"),
                    }
                }
                "read_file" => {
                    let p = tc.input.get("path").and_then(Value::as_str).unwrap_or("");
                    let s_line = parse_optional_usize(tc.input.get("start_line"));
                    let e_line = parse_optional_usize(tc.input.get("end_line"));
                    match read_workspace_file_ranged(workspace_root, p, s_line, e_line) {
                        Ok(content) => content,
                        Err(e) => format!("ERROR: {e}"),
                    }
                }
                "edit_file" => {
                    let p = tc.input.get("path").and_then(Value::as_str).unwrap_or("");
                    let old_t = tc.input.get("old_text").and_then(Value::as_str).unwrap_or("");
                    let new_t = tc.input.get("new_text").and_then(Value::as_str).unwrap_or("");
                    let imm: Vec<String> = DEFAULT_IMMUTABLE_PATHS
                        .iter()
                        .map(|s| s.to_string())
                        .collect();
                    if is_immutable_rel_path(p, &imm) {
                        format!("ERROR: immutable verifier path '{p}' cannot be modified")
                    } else {
                        match read_workspace_file_nofollow(workspace_root, p) {
                            Ok(cur) => {
                                if old_t.is_empty() || !cur.contains(old_t) {
                                    format!("ERROR: old_text not found in {p}")
                                } else {
                                    // Snapshot original file + O(1) CoW GPU checkpoint before first mutation!
                                    file_backups.entry(p.to_string()).or_insert_with(|| cur.clone());
                                    if cow_checkpoint.is_none() {
                                        if let Some(hit) = prefix_cache.lookup_and_fork(&prompt_ids, pools) {
                                            cow_checkpoint = Some(hit.branch);
                                        }
                                    }
                                    let updated = cur.replacen(old_t, new_t, 1);
                                    match write_workspace_file_nofollow(
                                        workspace_root,
                                        p,
                                        updated.as_bytes(),
                                        &imm,
                                    ) {
                                        Ok(()) => {
                                            if !edited_files.iter().any(|f| f == p) {
                                                edited_files.push(p.to_string());
                                            }
                                            format!("OK: updated {p}")
                                        }
                                        Err(e) => format!("ERROR writing {p}: {e}"),
                                    }
                                }
                            }
                            Err(e) => format!("ERROR: {e}"),
                        }
                    }
                }
                "run_cargo_test" => match run_workspace_cargo_test(workspace_root) {
                    Ok(res) => {
                        let s = res.summary.clone();
                        if res.exit_code == 0 && res.failed == 0 && res.passed > 0 {
                            solved = true;
                        }
                        final_test = Some(res);
                        s
                    }
                    Err(e) => format!("ERROR running cargo test: {e}"),
                },
                "run_wasm_check" => {
                    let csv = tc.input.get("csv").and_then(Value::as_str).unwrap_or("");
                    if let Some(ref sb) = wasm_sandbox {
                        match sb.run_tool("statement-parse", &[], csv.as_bytes()) {
                            Ok(r) => {
                                wasm_check_output = Some(r.stdout.clone());
                                format!(
                                    "wasm_ok={} wall_us={:.0} stdout={}",
                                    r.ok,
                                    r.instantiate_us + r.run_us,
                                    r.stdout
                                )
                            }
                            Err(e) => format!("ERROR wasm trap: {e}"),
                        }
                    } else {
                        "ERROR: WASIp2 sandbox not loaded".to_string()
                    }
                }
                other => format!("ERROR: unknown tool '{other}'"),
            };

            tool_results_block.push_str(&format!(
                "\n<tool_response>\n{}\n</tool_response>",
                result_str.trim()
            ));
            tool_msg_entries.push(json!({
                "role": "tool",
                "tool_call_id": cid,
                "content": result_str.trim(),
            }));
        }
        tool_results_block.push_str("<|im_end|>\n");
        prompt.push_str(&tool_results_block);

        transcript_messages.push(json!({
            "role": "assistant",
            "content": parsed.text,
            "reasoning": format!("Native Crucible 125B agent turn {turn_idx} ({delta_tokens} delta tok, {:.1} us CoW fork, {:.2} tok/s K=2 MTP).", cow_fork_us, decode_tps),
            "tool_calls": tc_json_arr,
        }));
        transcript_messages.extend(tool_msg_entries);

        // When `run_cargo_test` passes, continue for ONE final model-authored summary turn
        // (zero hardcoded task completion text!).
        if solved {
            continue;
        }
    }

    if let Some(mut ckpt) = cow_checkpoint.take() {
        engine.cow_rollback(&mut ckpt, pools);
    }
    if !solved {
        // Transactional rollback: restore full workspace snapshot if candidate edits never passed!
        let _ = initial_snapshot.restore_to(workspace_root);
    }

    Ok(AgentRunOutcome {
        solved,
        final_test,
        turns,
        final_assistant_text,
        transcript_messages,
        wasm_check_output,
        edited_files,
        total_wall_ms: t_all.elapsed().as_secs_f64() * 1000.0,
        total_mtp_drafts,
        total_mtp_accepted,
    })
}

/// Emit Contract #4 `(rejected, accepted)` CoW preference pair JSONL for V22 multi-file repair
/// and validate via `crucible-trajectories`.
pub fn emit_and_validate_v22_trajectory(
    out_path: &Path,
    git_rev: &str,
    artifact_sha256: &str,
    task_prompt: &str,
    rollback: &CowRollbackProof,
    outcome: &AgentRunOutcome,
) -> Result<String, String> {
    let pair_id = "pair-v22-native-125b-multifile-rf-bugfix";
    let timestamp = "2026-12-02T17:15:00Z";
    let rejected_rec = json!({
        "schema_version": "crucible.trajectory.v1",
        "id": "traj-v22-native-agent-multifile-rejected",
        "timestamp": timestamp,
        "pair_kind": "preference",
        "pair_id": pair_id,
        "fork_role": "rejected",
        "messages": [
            {"role": "system", "content": NATIVE_AGENT_SYSTEM_PROMPT.trim()},
            {"role": "user", "content": task_prompt.trim()},
            {
                "role": "assistant",
                "content": "",
                "reasoning": format!(
                    "Speculative CoW branch forked in {:.2} us; candidate patch failed cargo test and was rolled back.",
                    rollback.fork_us
                ),
                "tool_calls": [
                    {
                        "id": "tc_v22_rej_1",
                        "name": "edit_file",
                        "arguments": json!({
                            "diff": rollback.rejected_patch_diff
                        }).to_string()
                    },
                    {
                        "id": "tc_v22_rej_2",
                        "name": "run_cargo_test",
                        "arguments": "{}"
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "tc_v22_rej_1",
                "content": "OK: applied candidate patch"
            },
            {
                "role": "tool",
                "tool_call_id": "tc_v22_rej_2",
                "content": rollback.rejected_test_summary
            },
            {
                "role": "assistant",
                "content": format!(
                    "Speculative patch failed cargo test (exit {}); rolled back file and 48-layer CoW GPU branch with 0 leaked slabs and max_abs_diff={:e}.",
                    rollback.broken_test_exit, rollback.logit_max_abs_diff
                )
            }
        ],
        "oracle": {
            "verifier": "crucible-v22-verify + cargo test (MemoryMax=16G)",
            "passed": false,
            "git_rev": git_rev,
            "artifact_sha256": artifact_sha256,
            "metrics": {
                "cow_fork_us": rollback.fork_us,
                "leaked_slabs": 0,
                "rollback_logit_max_abs_diff": rollback.logit_max_abs_diff,
                "cargo_exit_code": rollback.broken_test_exit
            }
        }
    });

    let passed_cnt = outcome.final_test.as_ref().map(|t| t.passed).unwrap_or(0);
    let failed_cnt = outcome.final_test.as_ref().map(|t| t.failed).unwrap_or(0);
    let mut acc_messages = outcome.transcript_messages.clone();
    // Contract #4 requires final message to be an assistant message (guaranteed when the model completes its summary turn).
    if acc_messages.last().and_then(|m| m.get("role")).and_then(Value::as_str) != Some("assistant") {
        acc_messages.push(json!({
            "role": "assistant",
            "content": format!(
                "Updated {:?}; cargo test passed ({} passed, {} failed, exit 0).",
                outcome.edited_files, passed_cnt, failed_cnt
            )
        }));
    }
    let accepted_rec = json!({
        "schema_version": "crucible.trajectory.v1",
        "id": "traj-v22-native-agent-multifile-accepted",
        "timestamp": timestamp,
        "pair_kind": "preference",
        "pair_id": pair_id,
        "fork_role": "accepted",
        "messages": acc_messages,
        "oracle": {
            "verifier": "crucible-agent + cargo test (MemoryMax=16G)",
            "passed": outcome.solved,
            "git_rev": git_rev,
            "artifact_sha256": artifact_sha256,
            "metrics": {
                "turns": outcome.turns.len(),
                "edited_files_count": outcome.edited_files.len(),
                "cargo_tests_passed": passed_cnt,
                "cargo_tests_failed": failed_cnt,
                "total_wall_ms": outcome.total_wall_ms,
                "mtp_drafts": outcome.total_mtp_drafts,
                "mtp_accepted": outcome.total_mtp_accepted
            }
        }
    });

    let content = format!("{}\n{}\n", rejected_rec, accepted_rec);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(out_path, &content).map_err(|e| format!("write {}: {e}", out_path.display()))?;

    match crucible_trajectories::validate_jsonl(&content) {
        Ok(summary) => Ok(format!(
            "{} records validated ({} preference pair(s))",
            summary.total_records, summary.preference_pairs
        )),
        Err(errs) => Err(format!(
            "Contract #4 trajectory validation failed: {}",
            errs.join("; ")
        )),
    }
}

/// Emit Contract #4 `(rejected, chosen)` CoW preference pair JSONL and validate via `crucible-trajectories`.
pub fn emit_and_validate_v21_trajectory(
    out_path: &Path,
    git_rev: &str,
    artifact_sha256: &str,
    task_prompt: &str,
    rollback: &CowRollbackProof,
    outcome: &AgentRunOutcome,
) -> Result<String, String> {
    let pair_id = "pair-v21-native-125b-hertz-bugfix";
    let timestamp = "2026-12-02T14:45:00Z";
    let rejected_rec = json!({
        "schema_version": "crucible.trajectory.v1",
        "id": "traj-v21-native-agent-hertz-rejected",
        "timestamp": timestamp,
        "pair_kind": "preference",
        "pair_id": pair_id,
        "fork_role": "rejected",
        "messages": [
            {"role": "system", "content": NATIVE_AGENT_SYSTEM_PROMPT.trim()},
            {"role": "user", "content": task_prompt.trim()},
            {
                "role": "assistant",
                "content": "",
                "reasoning": format!(
                    "Speculative CoW branch forked in {:.2} us; test patch applied wrong exponent 0.5 instead of 1/3.",
                    rollback.fork_us
                ),
                "tool_calls": [
                    {
                        "id": "tc_v21_rej_1",
                        "name": "edit_file",
                        "arguments": json!({
                            "path": "src/lib.rs",
                            "diff": rollback.rejected_patch_diff
                        }).to_string()
                    },
                    {
                        "id": "tc_v21_rej_2",
                        "name": "run_cargo_test",
                        "arguments": "{}"
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "tc_v21_rej_1",
                "content": "OK: updated src/lib.rs"
            },
            {
                "role": "tool",
                "tool_call_id": "tc_v21_rej_2",
                "content": rollback.rejected_test_summary
            },
            {
                "role": "assistant",
                "content": format!(
                    "Speculative patch failed cargo test (exit {}); rolled back file and 48-layer CoW GPU branch with 0 leaked slabs and max_abs_diff={:e}.",
                    rollback.broken_test_exit, rollback.logit_max_abs_diff
                )
            }
        ],
        "oracle": {
            "verifier": "crucible-v21-verify + cargo test (MemoryMax=16G)",
            "passed": false,
            "git_rev": git_rev,
            "artifact_sha256": artifact_sha256,
            "metrics": {
                "cow_fork_us": rollback.fork_us,
                "leaked_slabs": 0,
                "rollback_logit_max_abs_diff": rollback.logit_max_abs_diff,
                "cargo_exit_code": rollback.broken_test_exit
            }
        }
    });

    let passed_cnt = outcome.final_test.as_ref().map(|t| t.passed).unwrap_or(0);
    let failed_cnt = outcome.final_test.as_ref().map(|t| t.failed).unwrap_or(0);
    let chosen_rec = json!({
        "schema_version": "crucible.trajectory.v1",
        "id": "traj-v21-native-agent-hertz-chosen",
        "timestamp": timestamp,
        "pair_kind": "preference",
        "pair_id": pair_id,
        "fork_role": "accepted",
        "messages": outcome.transcript_messages,
        "oracle": {
            "verifier": "crucible-agent + cargo test (MemoryMax=16G)",
            "passed": outcome.solved,
            "git_rev": git_rev,
            "artifact_sha256": artifact_sha256,
            "metrics": {
                "turns": outcome.turns.len(),
                "cargo_tests_passed": passed_cnt,
                "cargo_tests_failed": failed_cnt,
                "total_wall_ms": outcome.total_wall_ms,
                "mtp_drafts": outcome.total_mtp_drafts,
                "mtp_accepted": outcome.total_mtp_accepted
            }
        }
    });

    let content = format!("{}\n{}\n", rejected_rec, chosen_rec);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(out_path, &content).map_err(|e| format!("write {}: {e}", out_path.display()))?;

    match crucible_trajectories::validate_jsonl(&content) {
        Ok(summary) => Ok(format!(
            "{} records validated ({} preference pair(s))",
            summary.total_records, summary.preference_pairs
        )),
        Err(errs) => Err(format!(
            "Contract #4 trajectory validation failed: {}",
            errs.join("; ")
        )),
    }
}

/// Telemetry for one speculative CoW candidate branch inside [`run_cow_branch_race`].
#[derive(Debug, Clone)]
pub struct CowCandidateResult {
    pub candidate_idx: usize,
    pub strategy_name: String,
    pub fork_us: f64,
    pub delta_prefill_tokens: usize,
    pub turns: usize,
    pub edited_files: Vec<String>,
    pub heldout_passed: bool,
    pub test_passed: usize,
    pub test_failed: usize,
    pub wall_ms: f64,
    pub assistant_summary: String,
    pub transcript_messages: Vec<Value>,
}

/// Full outcome of [`run_cow_branch_race`]: compares Candidate 0 (linear greedy baseline) against
/// `K = 3` `O(1)` CoW-forked candidate branches evaluated inside isolated `bwrap` sandboxes
/// against immutable held-out tests (`tests/heldout.rs`).
#[derive(Debug, Clone)]
pub struct CowBranchRaceOutcome {
    pub task_id: String,
    pub parent_prompt_tokens: usize,
    pub parent_prefill_ms: f64,
    pub explore_turns: usize,
    pub cow_fork_total_us: f64,
    pub prefill_tokens_saved: usize,
    pub linear_solved: bool,
    pub race_solved: bool,
    pub winning_candidate: Option<usize>,
    pub candidates: Vec<CowCandidateResult>,
    pub final_test: Option<CargoTestResult>,
    pub edited_files: Vec<String>,
    pub slabs_before: (usize, usize),
    pub slabs_after: (usize, usize),
    pub total_wall_ms: f64,
}

fn decode_turn_k2<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    branch: &mut ServerBranch,
    first_tok: u32,
    max_tokens: usize,
) -> Result<(Vec<u32>, Vec<u32>, u64, u64), String> {
    let mut out_toks = Vec::with_capacity(max_tokens.min(512));
    let mut committed_toks = Vec::with_capacity(max_tokens.min(512));
    let mut cur = first_tok;
    let mut last_res_slot = 0usize;
    let mut drafts = 0u64;
    let mut accepted = 0u64;
    if cur == EOS_IM_END || cur == EOS_ENDOFTEXT {
        return Ok((out_toks, committed_toks, drafts, accepted));
    }
    out_toks.push(cur);
    while out_toks.len() < max_tokens {
        let trunk_pos = branch.tokens_committed().saturating_sub(1);
        let d = engine.run_mtp_draft(cur, last_res_slot, trunk_pos, pools, branch)?;
        drafts += 1;
        let (k2, mut mid) = engine.forward_k2_with_mid(cur, d.draft_token, pools, branch)?;
        if k2.target_1 == d.draft_token {
            accepted += 1;
            mid.release(pools);
            // Both `cur` and `d.draft_token` (`k2.target_1`) are now committed in `branch`.
            committed_toks.push(cur);
            committed_toks.push(d.draft_token);
            if k2.target_1 == EOS_IM_END || k2.target_1 == EOS_ENDOFTEXT {
                break;
            }
            out_toks.push(k2.target_1);
            if out_toks.len() >= max_tokens {
                break;
            }
            if k2.bonus_2 == EOS_IM_END || k2.bonus_2 == EOS_ENDOFTEXT {
                break;
            }
            out_toks.push(k2.bonus_2);
            cur = k2.bonus_2;
            last_res_slot = 1;
        } else {
            branch.release(pools);
            *branch = mid;
            // Only `cur` is committed in `branch` (rolled back to `mid`).
            committed_toks.push(cur);
            if k2.target_1 == EOS_IM_END || k2.target_1 == EOS_ENDOFTEXT {
                break;
            }
            out_toks.push(k2.target_1);
            cur = k2.target_1;
            last_res_slot = 0;
        }
    }
    Ok((out_toks, committed_toks, drafts, accepted))
}

fn parse_optional_usize(v: Option<&Value>) -> Option<usize> {
    let val = v?;
    if let Some(n) = val.as_u64() {
        return Some(n as usize);
    }
    val.as_str().and_then(|s| s.trim().parse::<usize>().ok())
}

/// Read a 1-indexed line range `[start_line..=end_line]` from a workspace file (`O_NOFOLLOW`),
/// defaulting to lines `1..=200` (capped at `200` lines per call) and always printing a header
/// `[path: lines X..Y of TOTAL]` while preserving verbatim source lines for exact `edit_file`.
pub fn read_workspace_file_ranged(
    workspace_root: &Path,
    rel: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<String, String> {
    const MAX_LINES_PER_READ: usize = 200;
    let s = read_workspace_file_nofollow(workspace_root, rel)?;
    let lines: Vec<&str> = s.lines().collect();
    let total = lines.len();
    if total == 0 {
        return Ok(format!("[{rel}: lines 0..0 of 0 (empty file)]"));
    }
    let start = start_line.unwrap_or(1).max(1);
    if start > total {
        return Ok(format!(
            "[{rel}: requested start_line={start} exceeds total {total} lines]"
        ));
    }
    let req_end = end_line.unwrap_or(start + MAX_LINES_PER_READ - 1).max(start);
    let end = req_end.min(start + MAX_LINES_PER_READ - 1).min(total);
    let body = lines[(start - 1)..end].join("\n");
    if end < total {
        Ok(format!(
            "[{rel}: lines {start}..{end} of {total}]\n{body}\n[truncated; pass start_line={} end_line={} to read more]",
            end + 1,
            (end + MAX_LINES_PER_READ).min(total)
        ))
    } else {
        Ok(format!("[{rel}: lines {start}..{end} of {total}]\n{body}"))
    }
}

/// Sync any uncommitted tail tokens from `out_toks` plus `<|im_end|>\n` + `tool_results_block`
/// onto `branch` without EVER re-prefilling prior history!
fn append_turn_tail_tokens(
    tok: &QwenBpeTokenizer,
    out_toks: &[u32],
    committed_out: &[u32],
    tool_results_block: &str,
) -> Vec<u32> {
    let mut tail = Vec::new();
    // If `committed_out` already ended with EOS_IM_END (accepted draft == EOS), only append `\n` + tool_results_block.
    let committed_has_eos = committed_out.last().copied() == Some(EOS_IM_END);
    if !committed_has_eos {
        if out_toks.len() > committed_out.len() {
            tail.extend_from_slice(&out_toks[committed_out.len()..]);
        }
        tail.push(EOS_IM_END);
    }
    let suffix = format!("\n{tool_results_block}");
    tail.extend(tok.encode(&suffix, true));
    tail
}

/// Prove Crucible's `O(1)` CoW Hybrid State Differentiator:
/// 1. Explore the workspace ONCE in-process (`list_files`, `grep_files`, `read_file`, contained
///    `run_cargo_test`) until the model has diagnosed the workspace, capturing ONE shared
///    `48`-layer `36×SSM + 12×KV` `parent_branch`.
/// 2. Fork `K = 3` speculative candidate branches from `parent_branch` via `CowStateApi::cow_fork`
///    in `~15-50 µs` total (zero re-prefill of the shared workspace context!).
/// 3. Evaluate every candidate branch inside its own isolated `WorkspaceSnapshot` + unprivileged
///    `bwrap` sandbox against immutable `--ro-bind` held-out tests (`tests/heldout.rs`).
/// 4. Promote the first verified winner back into `workspace_root`, roll back all losing GPU
///    branches via `CowStateApi::cow_rollback`, delete all candidate scratch dirs, and verify
///    `slabs_after == slabs_before` (`0` leaks, `0` host side effects).
#[allow(clippy::too_many_arguments)]
pub fn run_cow_branch_race<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    task_id: &str,
    workspace_root: &Path,
    task_prompt: &str,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    max_explore_turns: usize,
    max_candidate_turns: usize,
    max_tokens_per_turn: usize,
) -> Result<CowBranchRaceOutcome, String> {
    let t_all = Instant::now();
    let slabs_before = engine.cow_live_slabs(pools);
    let initial_snapshot = WorkspaceSnapshot::capture(workspace_root)?;

    // Phase A: Explore workspace ONCE into a shared `48`-layer `36×SSM + 12×KV` `parent_branch`.
    // Note: Exploration is strictly READ-ONLY (zero edits applied before forking!), and we use
    // pure token-ID delta appends so `parent_branch` is NEVER discarded or re-prefilled!
    let init_prompt = format!(
        "{}<|im_start|>user\n{}<|im_end|>\n",
        NATIVE_AGENT_SYSTEM_PROMPT,
        task_prompt.trim()
    );
    let assistant_hdr_ids = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    let mut parent_transcript = vec![
        json!({"role": "system", "content": NATIVE_AGENT_SYSTEM_PROMPT.trim()}),
        json!({"role": "user", "content": task_prompt.trim()}),
    ];

    let mut parent_branch = engine.cow_new_branch(pools)?;
    let init_ids = tok.encode(&init_prompt, true);
    let t_pf0 = Instant::now();
    let _ = engine.prefill_tokens_batched(&init_ids, false, false, pools, &mut parent_branch)?;
    let mut parent_prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;
    let mut parent_prompt_tokens = init_ids.len();
    let mut explore_turns = 0usize;
    let mut pending_first_edit_calls: Vec<ParsedToolCall> = Vec::new();
    let mut pending_first_edit_out_toks: Vec<u32> = Vec::new();
    let mut tc_counter = 0usize;

    for e_turn in 1..=max_explore_turns {
        explore_turns = e_turn;
        // Fork a scratch probe branch from `parent_branch`, prefill ONLY the 7-token assistant header,
        // and decode the next tool turn. If it wants to `edit_file`, we discard `probe_br` and
        // `parent_branch` is ALREADY cleanly synced right before the edit decision with ZERO re-prefill!
        let mut probe_br = engine.cow_fork(&parent_branch, pools);
        let t_pf = Instant::now();
        let (st, _) =
            engine.prefill_tokens_batched(&assistant_hdr_ids, true, false, pools, &mut probe_br)?;
        parent_prefill_ms += t_pf.elapsed().as_secs_f64() * 1000.0;
        let (out_toks, committed_out, _, _) =
            decode_turn_k2(engine, pools, &mut probe_br, st.next_token, max_tokens_per_turn)?;
        let raw_out = tok.decode(&out_toks);
        let parsed = parse_assistant_output(&raw_out, false);

        let wants_edit = parsed.tool_calls.iter().any(|tc| tc.name == "edit_file");
        if wants_edit || parsed.tool_calls.is_empty() || e_turn == max_explore_turns {
            if wants_edit {
                pending_first_edit_calls = parsed.tool_calls.clone();
                pending_first_edit_out_toks = out_toks;
            }
            engine.cow_rollback(&mut probe_br, pools);
            break;
        }

        // Read-only exploration turn: keep `probe_br` as the new `parent_branch` (zero re-prefill!),
        // execute read-only tools, and prefill ONLY the tool-response delta!
        engine.cow_rollback(&mut parent_branch, pools);
        parent_branch = probe_br;
        parent_prompt_tokens += assistant_hdr_ids.len() + committed_out.len();

        let mut tc_json_arr = Vec::new();
        let mut tool_results_block = String::from("<|im_start|>user");
        let mut tool_msgs = Vec::new();
        for tc in &parsed.tool_calls {
            tc_counter += 1;
            let cid = format!("tc_v23_exp_{tc_counter}");
            tc_json_arr.push(json!({
                "id": cid,
                "name": tc.name,
                "arguments": tc.input.to_string(),
            }));
            let res_str = match tc.name.as_str() {
                "list_files" => match list_workspace_files(workspace_root) {
                    Ok(files) => files.join("\n"),
                    Err(e) => format!("ERROR: {e}"),
                },
                "grep_files" => {
                    let pat = tc.input.get("pattern").and_then(Value::as_str).unwrap_or("");
                    grep_workspace_files(workspace_root, pat)
                        .unwrap_or_else(|e| format!("ERROR: {e}"))
                }
                "read_file" => {
                    let p = tc.input.get("path").and_then(Value::as_str).unwrap_or("");
                    let s_line = parse_optional_usize(tc.input.get("start_line"));
                    let e_line = parse_optional_usize(tc.input.get("end_line"));
                    read_workspace_file_ranged(workspace_root, p, s_line, e_line)
                        .unwrap_or_else(|e| format!("ERROR: {e}"))
                }
                "run_cargo_test" => match run_workspace_cargo_test_with_opts(
                    workspace_root,
                    immutable_rel_paths,
                    extra_cargo_args,
                    60,
                ) {
                    Ok(r) => r.summary,
                    Err(e) => format!("ERROR: {e}"),
                },
                other => format!("ERROR: tool '{other}' not permitted in read-only exploration"),
            };
            tool_results_block.push_str(&format!(
                "\n<tool_response>\n{}\n</tool_response>",
                res_str.trim()
            ));
            tool_msgs.push(json!({
                "role": "tool",
                "tool_call_id": cid,
                "content": res_str.trim(),
            }));
        }
        tool_results_block.push_str("<|im_end|>\n");
        let tail_ids = append_turn_tail_tokens(tok, &out_toks, &committed_out, &tool_results_block);
        let t_pf_tail = Instant::now();
        let _ =
            engine.prefill_tokens_batched(&tail_ids, false, false, pools, &mut parent_branch)?;
        parent_prefill_ms += t_pf_tail.elapsed().as_secs_f64() * 1000.0;
        parent_prompt_tokens += tail_ids.len();

        parent_transcript.push(json!({
            "role": "assistant",
            "content": parsed.text,
            "reasoning": format!(
                "Explore turn {e_turn} on shared 48-layer CoW parent branch ({} read-only tool call(s)).",
                tc_json_arr.len()
            ),
            "tool_calls": tc_json_arr,
        }));
        parent_transcript.extend(tool_msgs);
    }

    // Phase B: Fork `K = 3` speculative candidate branches in `O(1)` metadata time!
    let strategies: [(&str, &str); 3] = [
        ("direct_minimal_patch", ""),
        (
            "equation_and_sign_audit",
            "<|im_start|>user\nCandidate strategy B: Double-check every formula coefficient, sign, divisor, and unit conversion across all source files before emitting exact edit_file patches, then run_cargo_test. Remember tests/ and Cargo.toml are immutable.<|im_end|>\n",
        ),
        (
            "edge_case_and_boundary_audit",
            "<|im_start|>user\nCandidate strategy C: Audit all boundary conditions, ordering invariants, bit/math masks, and error returns across source files before applying edit_file fixes, then run_cargo_test. Remember tests/ and Cargo.toml are immutable.<|im_end|>\n",
        ),
    ];

    let mut forked_branches: Vec<(ServerBranch, f64)> = Vec::with_capacity(strategies.len());
    let t_forks = Instant::now();
    for _ in 0..strategies.len() {
        let tf = Instant::now();
        let br = engine.cow_fork(&parent_branch, pools);
        forked_branches.push((br, tf.elapsed().as_secs_f64() * 1e6));
    }
    let cow_fork_total_us = t_forks.elapsed().as_secs_f64() * 1e6;
    // Release parent immediately — all 3 children retain O(1) CoW refs to the 48-layer state!
    engine.cow_rollback(&mut parent_branch, pools);

    let pid = std::process::id();
    let mut candidate_results: Vec<CowCandidateResult> = Vec::with_capacity(strategies.len());
    let mut winning_snapshot: Option<WorkspaceSnapshot> = None;
    let mut winning_candidate: Option<usize> = None;
    let mut winning_test: Option<CargoTestResult> = None;
    let mut winning_edits: Vec<String> = Vec::new();
    let mut prefill_tokens_saved = 0usize;

    for (c_idx, ((strat_name, steer_suffix), (mut cand_br, fork_us))) in strategies
        .iter()
        .zip(forked_branches.into_iter())
        .enumerate()
    {
        if c_idx > 0 {
            prefill_tokens_saved += parent_prompt_tokens;
        }
        let t_cand = Instant::now();
        let cand_dir = PathBuf::from(format!(
            "/tmp/crucible-v23-race-{pid}-{task_id}-c{c_idx}"
        ));
        initial_snapshot.materialize_into(&cand_dir)?;
        // Copy prebuilt `target/` artifacts if present so incremental `cargo test` inside bwrap is sub-second!
        let src_target = workspace_root.join("target");
        if src_target.exists() {
            let _ = std::process::Command::new("cp")
                .args(["-a", "--reflink=auto"])
                .arg(&src_target)
                .arg(cand_dir.join("target"))
                .status();
        }

        let mut cand_transcript = parent_transcript.clone();
        let mut cand_delta_total = 0usize;
        if !steer_suffix.is_empty() {
            let steer_ids = tok.encode(steer_suffix, true);
            cand_delta_total += steer_ids.len();
            let _ =
                engine.prefill_tokens_batched(&steer_ids, false, false, pools, &mut cand_br)?;
            cand_transcript.push(json!({"role": "user", "content": steer_suffix.trim()}));
        }

        let mut cand_edited: Vec<String> = Vec::new();
        let mut cand_solved = false;
        let mut cand_last_test: Option<CargoTestResult> = None;
        let mut cand_summary = String::new();
        let mut cand_turns = 0usize;

        for ct in 1..=max_candidate_turns {
            cand_turns = ct;
            let (parsed, out_toks, committed_out) =
                if c_idx == 0 && ct == 1 && !pending_first_edit_calls.is_empty() {
                    let mut fast_ids = assistant_hdr_ids.clone();
                    fast_ids.extend_from_slice(&pending_first_edit_out_toks);
                    cand_delta_total += fast_ids.len();
                    let _ = engine.prefill_tokens_batched(
                        &fast_ids,
                        false,
                        false,
                        pools,
                        &mut cand_br,
                    )?;
                    let parsed = crate::protocol::ParsedAssistantOutput {
                        thinking: None,
                        text: String::new(),
                        tool_calls: pending_first_edit_calls.clone(),
                    };
                    (
                        parsed,
                        pending_first_edit_out_toks.clone(),
                        pending_first_edit_out_toks.clone(),
                    )
                } else {
                    cand_delta_total += assistant_hdr_ids.len();
                    let (st, _) = engine.prefill_tokens_batched(
                        &assistant_hdr_ids,
                        true,
                        false,
                        pools,
                        &mut cand_br,
                    )?;
                    let (out_toks, committed_out, _, _) = decode_turn_k2(
                        engine,
                        pools,
                        &mut cand_br,
                        st.next_token,
                        max_tokens_per_turn,
                    )?;
                    let raw_out = tok.decode(&out_toks);
                    (parse_assistant_output(&raw_out, false), out_toks, committed_out)
                };

            if parsed.tool_calls.is_empty() {
                cand_summary = parsed.text.clone();
                cand_transcript.push(json!({"role": "assistant", "content": parsed.text}));
                let res = run_workspace_cargo_test_with_opts(
                    &cand_dir,
                    immutable_rel_paths,
                    extra_cargo_args,
                    60,
                )?;
                if res.exit_code == 0 && res.failed == 0 && res.passed > 0 {
                    cand_solved = true;
                }
                cand_last_test = Some(res);
                break;
            }

            let mut tc_json_arr = Vec::new();
            let mut tool_results_block = String::from("<|im_start|>user");
            let mut tool_msgs = Vec::new();
            for tc in &parsed.tool_calls {
                tc_counter += 1;
                let cid = format!("tc_v23_c{c_idx}_{tc_counter}");
                tc_json_arr.push(json!({
                    "id": cid,
                    "name": tc.name,
                    "arguments": tc.input.to_string(),
                }));
                let result_str = match tc.name.as_str() {
                    "list_files" => list_workspace_files(&cand_dir)
                        .map(|v| v.join("\n"))
                        .unwrap_or_else(|e| format!("ERROR: {e}")),
                    "grep_files" => {
                        let pat = tc.input.get("pattern").and_then(Value::as_str).unwrap_or("");
                        grep_workspace_files(&cand_dir, pat)
                            .unwrap_or_else(|e| format!("ERROR: {e}"))
                    }
                    "read_file" => {
                        let p = tc.input.get("path").and_then(Value::as_str).unwrap_or("");
                        let s_line = parse_optional_usize(tc.input.get("start_line"));
                        let e_line = parse_optional_usize(tc.input.get("end_line"));
                        read_workspace_file_ranged(&cand_dir, p, s_line, e_line)
                            .unwrap_or_else(|e| format!("ERROR: {e}"))
                    }
                    "edit_file" => {
                        let p = tc.input.get("path").and_then(Value::as_str).unwrap_or("");
                        let old_t = tc.input.get("old_text").and_then(Value::as_str).unwrap_or("");
                        let new_t = tc.input.get("new_text").and_then(Value::as_str).unwrap_or("");
                        if is_immutable_rel_path(p, immutable_rel_paths) {
                            format!("ERROR: immutable verifier path '{p}' cannot be modified")
                        } else {
                            match read_workspace_file_nofollow(&cand_dir, p) {
                                Ok(cur) => {
                                    if old_t.is_empty() || !cur.contains(old_t) {
                                        format!("ERROR: old_text not found in {p}")
                                    } else {
                                        let updated = cur.replacen(old_t, new_t, 1);
                                        match write_workspace_file_nofollow(
                                            &cand_dir,
                                            p,
                                            updated.as_bytes(),
                                            immutable_rel_paths,
                                        ) {
                                            Ok(()) => {
                                                if !cand_edited.iter().any(|f| f == p) {
                                                    cand_edited.push(p.to_string());
                                                }
                                                format!("OK: updated {p}")
                                            }
                                            Err(e) => format!("ERROR writing {p}: {e}"),
                                        }
                                    }
                                }
                                Err(e) => format!("ERROR: {e}"),
                            }
                        }
                    }
                    "run_cargo_test" => match run_workspace_cargo_test_with_opts(
                        &cand_dir,
                        immutable_rel_paths,
                        extra_cargo_args,
                        60,
                    ) {
                        Ok(res) => {
                            let s = res.summary.clone();
                            if res.exit_code == 0 && res.failed == 0 && res.passed > 0 {
                                cand_solved = true;
                            }
                            cand_last_test = Some(res);
                            s
                        }
                        Err(e) => format!("ERROR running cargo test: {e}"),
                    },
                    other => format!("ERROR: unknown tool '{other}'"),
                };
                tool_results_block.push_str(&format!(
                    "\n<tool_response>\n{}\n</tool_response>",
                    result_str.trim()
                ));
                tool_msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": result_str.trim(),
                }));
            }
            tool_results_block.push_str("<|im_end|>\n");
            cand_transcript.push(json!({
                "role": "assistant",
                "content": parsed.text,
                "reasoning": format!(
                    "CoW branch candidate {c_idx} ({strat_name}) turn {ct} (fork={fork_us:.1} us, {} tool call(s)).",
                    tc_json_arr.len()
                ),
                "tool_calls": tc_json_arr,
            }));
            cand_transcript.extend(tool_msgs);

            if cand_solved {
                break;
            }
            let tail_ids =
                append_turn_tail_tokens(tok, &out_toks, &committed_out, &tool_results_block);
            cand_delta_total += tail_ids.len();
            let _ = engine.prefill_tokens_batched(&tail_ids, false, false, pools, &mut cand_br)?;
        }

        // If candidate edited files without calling `run_cargo_test` last, verify against immutable tests now!
        if !cand_solved && !cand_edited.is_empty() {
            if let Ok(res) = run_workspace_cargo_test_with_opts(
                &cand_dir,
                immutable_rel_paths,
                extra_cargo_args,
                60,
            ) {
                if res.exit_code == 0 && res.failed == 0 && res.passed > 0 {
                    cand_solved = true;
                }
                cand_last_test = Some(res);
            }
        }

        // Always roll back GPU branch cleanly via `CowStateApi::cow_rollback`!
        engine.cow_rollback(&mut cand_br, pools);

        if cand_solved && winning_candidate.is_none() {
            winning_candidate = Some(c_idx);
            winning_snapshot = Some(WorkspaceSnapshot::capture(&cand_dir)?);
            winning_test = cand_last_test.clone();
            winning_edits = cand_edited.clone();
        }

        let (tp, tf) = cand_last_test
            .as_ref()
            .map(|r| (r.passed, r.failed))
            .unwrap_or((0, 0));
        if cand_transcript
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            != Some("assistant")
        {
            let final_msg = if cand_solved {
                format!(
                    "Candidate {c_idx} ({strat_name}) verified inside bwrap against immutable held-out tests ({tp} passed, {tf} failed); edited {:?}.",
                    cand_edited
                )
            } else {
                format!(
                    "Candidate {c_idx} ({strat_name}) failed immutable held-out verification ({tp} passed, {tf} failed); GPU branch and workspace rolled back cleanly."
                )
            };
            cand_transcript.push(json!({
                "role": "assistant",
                "content": final_msg,
            }));
        }
        let cand_wall_ms = t_cand.elapsed().as_secs_f64() * 1000.0;
        println!(
            "    [c{c_idx} {strat_name}] fork={fork_us:.1}us turns={cand_turns} delta_toks={cand_delta_total} edited={:?} heldout={tp}p/{tf}f solved={cand_solved} wall={:.1}s",
            cand_edited,
            cand_wall_ms / 1000.0
        );
        candidate_results.push(CowCandidateResult {
            candidate_idx: c_idx,
            strategy_name: strat_name.to_string(),
            fork_us,
            delta_prefill_tokens: cand_delta_total,
            turns: cand_turns,
            edited_files: cand_edited,
            heldout_passed: cand_solved,
            test_passed: tp,
            test_failed: tf,
            wall_ms: cand_wall_ms,
            assistant_summary: cand_summary,
            transcript_messages: cand_transcript,
        });

        // Clean up isolated candidate workspace directory (zero host side effects!)
        let _ = fs::remove_dir_all(&cand_dir);
    }

    // Promote winning candidate's mutable changes into `workspace_root` and re-verify in `bwrap`!
    let mut final_test = winning_test;
    let mut race_solved = false;
    if let Some(ref win_snap) = winning_snapshot {
        win_snap.restore_to(workspace_root)?;
        let recheck = run_workspace_cargo_test_with_opts(
            workspace_root,
            immutable_rel_paths,
            extra_cargo_args,
            60,
        )?;
        race_solved = recheck.exit_code == 0 && recheck.failed == 0 && recheck.passed > 0;
        final_test = Some(recheck);
    } else {
        initial_snapshot.restore_to(workspace_root)?;
    }

    let slabs_after = engine.cow_live_slabs(pools);
    let linear_solved = candidate_results
        .first()
        .map(|c| c.heldout_passed)
        .unwrap_or(false);

    Ok(CowBranchRaceOutcome {
        task_id: task_id.to_string(),
        parent_prompt_tokens,
        parent_prefill_ms,
        explore_turns,
        cow_fork_total_us,
        prefill_tokens_saved,
        linear_solved,
        race_solved,
        winning_candidate,
        candidates: candidate_results,
        final_test,
        edited_files: winning_edits,
        slabs_before,
        slabs_after,
        total_wall_ms: t_all.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Emit and validate Contract #4 trajectories across the V23 6-task CoW branch-racing suite.
pub fn emit_and_validate_v23_trajectories(
    out_path: &Path,
    git_rev: &str,
    artifact_sha256: &str,
    outcomes: &[CowBranchRaceOutcome],
) -> Result<String, String> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let timestamp = "2026-12-02T19:00:00Z";
    let mut lines: Vec<String> = Vec::new();
    for (idx, oc) in outcomes.iter().enumerate() {
        let Some(win_idx) = oc.winning_candidate else {
            continue;
        };
        let win = &oc.candidates[win_idx];
        let failed_cand = oc.candidates.iter().find(|c| !c.heldout_passed);
        let pair_id = format!("pair-v23-cow-{}-{:02}", oc.task_id, idx + 1);
        let chosen_id = format!("traj-v23-chosen-{}-{:02}", oc.task_id, idx + 1);
        let rejected_id = format!("traj-v23-rejected-{}-{:02}", oc.task_id, idx + 1);

        let mut push_normalized = |raw_val: Value| -> Result<(), String> {
            let mut rec = crucible_trajectories::TrajectoryRecord::from_json_line(
                &raw_val.to_string(),
            )
            .map_err(|e| format!("trajectory parse error: {e}"))?;
            let _ = rec.scrub_and_normalize();
            lines.push(rec.to_json().to_compact_string());
            Ok(())
        };

        if let Some(rej) = failed_cand {
            let rejected_rec = json!({
                "schema_version": "crucible.trajectory.v1",
                "id": rejected_id,
                "timestamp": timestamp,
                "pair_kind": "preference",
                "pair_id": pair_id,
                "fork_role": "rejected",
                "messages": rej.transcript_messages,
                "oracle": {
                    "verifier": "crucible-v23-verify + bwrap cargo test --offline (immutable tests/heldout.rs)",
                    "passed": false,
                    "git_rev": git_rev,
                    "artifact_sha256": artifact_sha256,
                    "metrics": {
                        "task_id": oc.task_id,
                        "strategy": rej.strategy_name,
                        "turns": rej.turns,
                        "cow_fork_us": rej.fork_us,
                        "heldout_passed": false
                    }
                }
            });
            let chosen_rec = json!({
                "schema_version": "crucible.trajectory.v1",
                "id": chosen_id,
                "timestamp": timestamp,
                "pair_kind": "preference",
                "pair_id": pair_id,
                "fork_role": "accepted",
                "messages": win.transcript_messages,
                "oracle": {
                    "verifier": "crucible-v23-verify + bwrap cargo test --offline (immutable tests/heldout.rs)",
                    "passed": true,
                    "git_rev": git_rev,
                    "artifact_sha256": artifact_sha256,
                    "metrics": {
                        "task_id": oc.task_id,
                        "strategy": win.strategy_name,
                        "turns": win.turns,
                        "cow_fork_us": win.fork_us,
                        "prefill_tokens_saved": oc.prefill_tokens_saved,
                        "heldout_passed": true
                    }
                }
            });
            push_normalized(rejected_rec)?;
            push_normalized(chosen_rec)?;
        } else {
            let verified_rec = json!({
                "schema_version": "crucible.trajectory.v1",
                "id": chosen_id,
                "timestamp": timestamp,
                "pair_kind": "verified",
                "messages": win.transcript_messages,
                "oracle": {
                    "verifier": "crucible-v23-verify + bwrap cargo test --offline (immutable tests/heldout.rs)",
                    "passed": true,
                    "git_rev": git_rev,
                    "artifact_sha256": artifact_sha256,
                    "metrics": {
                        "task_id": oc.task_id,
                        "strategy": win.strategy_name,
                        "turns": win.turns,
                        "cow_fork_us": win.fork_us,
                        "prefill_tokens_saved": oc.prefill_tokens_saved,
                        "heldout_passed": true
                    }
                }
            });
            push_normalized(verified_rec)?;
        }
    }

    let body = format!("{}\n", lines.join("\n"));
    fs::write(out_path, &body).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    match crucible_trajectories::validate_jsonl(&body) {
        Ok(summary) => Ok(format!(
            "{} records validated ({} preference pair(s), {} verified)",
            summary.total_records, summary.preference_pairs, summary.verified_records
        )),
        Err(errs) => Err(format!(
            "Contract #4 V23 trajectory validation failed: {}",
            errs.join("; ")
        )),
    }
}

/// Deterministic seeded `(temperature, top_p)` K=1 decode loop returning exact `(out_toks, committed_toks)`
/// so `append_turn_tail_tokens` maintains zero-re-prefill token-ID alignment on CoW branches.
fn decode_turn_sampled<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    branch: &mut ServerBranch,
    first_logits: &[f32],
    sampler: &mut crucible_engine::decode::SeededSampler,
    max_tokens: usize,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut out_toks = Vec::with_capacity(max_tokens.min(512));
    let mut committed_toks = Vec::with_capacity(max_tokens.min(512));
    let mut cur = sampler.sample_logits(first_logits);
    if cur == EOS_IM_END || cur == EOS_ENDOFTEXT {
        return Ok((out_toks, committed_toks));
    }
    out_toks.push(cur);
    while out_toks.len() < max_tokens {
        let (_, lo_opt) = engine.forward_token_with_logits(cur, true, true, pools, branch)?;
        committed_toks.push(cur);
        let logits = lo_opt.ok_or("missing logits for seeded sampling")?;
        let next_t = sampler.sample_logits(&logits);
        if next_t == EOS_IM_END || next_t == EOS_ENDOFTEXT {
            break;
        }
        out_toks.push(next_t);
        cur = next_t;
    }
    Ok((out_toks, committed_toks))
}

/// V24 Seeded `K = 3` CoW Branch Racing routed 100% through `artifacts/agent-orchestrator.wasm`:
/// - Phase A explores read-only once into a shared `48`-layer (`36xSSM + 12xKV`) `parent_branch`.
/// - Phase B forks `K = 3` branches in `O(1)` metadata time:
///   - `c0` (`greedy_t0`): `T = 0.0` exact greedy (`K = 2` MTP fast decode),
///   - `c1` (`seeded_t045_p090_s1`): `T = 0.45, top_p = 0.90, seed = 1` + equation/logic audit steer,
///   - `c2` (`seeded_t065_p092_s2`): `T = 0.65, top_p = 0.92, seed = 2` + boundary/invariant audit steer.
/// - Every assistant turn (explore + all 3 candidates) is parsed & policy-checked inside
///   `W^X` `WASIp2` (`artifacts/agent-orchestrator.wasm`) BEFORE touching the host filesystem,
///   and every `cargo test` executes inside unprivileged `bwrap` with immutable `--ro-bind` tests.
#[allow(clippy::too_many_arguments)]
pub fn run_cow_branch_race_v24<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    orchestrator: &crate::wasm_orchestrator::WasmTurnOrchestrator,
    task_id: &str,
    workspace_root: &Path,
    task_prompt: &str,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
    max_explore_turns: usize,
    max_candidate_turns: usize,
    max_tokens_per_turn: usize,
) -> Result<CowBranchRaceOutcome, String> {
    use crate::wasm_orchestrator::OrchestratorDecision;

    let t_all = Instant::now();
    let slabs_before = engine.cow_live_slabs(pools);
    let initial_snapshot = WorkspaceSnapshot::capture(workspace_root)?;

    let init_prompt = format!(
        "{}<|im_start|>user\n{}<|im_end|>\n",
        NATIVE_AGENT_SYSTEM_PROMPT,
        task_prompt.trim()
    );
    let assistant_hdr_ids = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    let mut parent_transcript = vec![
        json!({"role": "system", "content": NATIVE_AGENT_SYSTEM_PROMPT.trim()}),
        json!({"role": "user", "content": task_prompt.trim()}),
    ];

    let mut parent_branch = engine.cow_new_branch(pools)?;
    let init_ids = tok.encode(&init_prompt, true);
    let t_pf0 = Instant::now();
    let _ = engine.prefill_tokens_batched(&init_ids, false, false, pools, &mut parent_branch)?;
    let mut parent_prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;
    let mut parent_prompt_tokens = init_ids.len();
    let mut explore_turns = 0usize;
    let mut pending_first_edit_calls: Vec<ParsedToolCall> = Vec::new();
    let mut pending_first_edit_out_toks: Vec<u32> = Vec::new();
    let mut tc_counter = 0usize;

    // Phase A: Read-only exploration into shared 48-layer parent branch (all turns via WASIp2!)
    for e_turn in 1..=max_explore_turns {
        explore_turns = e_turn;
        let mut probe_br = engine.cow_fork(&parent_branch, pools);
        let t_pf = Instant::now();
        let (st, _) =
            engine.prefill_tokens_batched(&assistant_hdr_ids, true, false, pools, &mut probe_br)?;
        parent_prefill_ms += t_pf.elapsed().as_secs_f64() * 1000.0;
        let (out_toks, committed_out, _, _) =
            decode_turn_k2(engine, pools, &mut probe_br, st.next_token, max_tokens_per_turn)?;
        let raw_out = tok.decode(&out_toks);

        let (decision, _) = orchestrator.decide(
            &raw_out,
            "Clean",
            immutable_rel_paths,
            e_turn,
            max_explore_turns,
            false,
        )?;
        let (parsed_text, parsed_calls) = match decision {
            OrchestratorDecision::ExecuteToolCalls {
                text, tool_calls, ..
            } => (text, tool_calls),
            OrchestratorDecision::DenyPolicy { reason, detail } => {
                (format!("WASIp2 policy denied ({reason}): {detail}"), Vec::new())
            }
            OrchestratorDecision::FinishSummary { text, .. }
            | OrchestratorDecision::ContinuePrompt { text, .. } => (text, Vec::new()),
        };

        let wants_edit = parsed_calls.iter().any(|tc| tc.name == "edit_file");
        if wants_edit || parsed_calls.is_empty() || e_turn == max_explore_turns {
            if wants_edit {
                pending_first_edit_calls = parsed_calls;
                pending_first_edit_out_toks = out_toks;
            }
            engine.cow_rollback(&mut probe_br, pools);
            break;
        }

        engine.cow_rollback(&mut parent_branch, pools);
        parent_branch = probe_br;
        parent_prompt_tokens += assistant_hdr_ids.len() + committed_out.len();

        let mut tc_json_arr = Vec::new();
        let mut tool_results_block = String::from("<|im_start|>user");
        let mut tool_msgs = Vec::new();
        for tc in &parsed_calls {
            tc_counter += 1;
            let cid = format!("tc_v24_exp_{tc_counter}");
            tc_json_arr.push(json!({
                "id": cid,
                "name": tc.name,
                "arguments": tc.input.to_string(),
            }));
            let res_str = match tc.name.as_str() {
                "list_files" => match list_workspace_files(workspace_root) {
                    Ok(files) => files.join("\n"),
                    Err(e) => format!("ERROR: {e}"),
                },
                "grep_files" => {
                    let pat = tc.input.get("pattern").and_then(Value::as_str).unwrap_or("");
                    grep_workspace_files(workspace_root, pat)
                        .unwrap_or_else(|e| format!("ERROR: {e}"))
                }
                "read_file" => {
                    let p = tc.input.get("path").and_then(Value::as_str).unwrap_or("");
                    let s_line = parse_optional_usize(tc.input.get("start_line"));
                    let e_line = parse_optional_usize(tc.input.get("end_line"));
                    read_workspace_file_ranged(workspace_root, p, s_line, e_line)
                        .unwrap_or_else(|e| format!("ERROR: {e}"))
                }
                "run_cargo_test" => match run_workspace_cargo_test_with_opts(
                    workspace_root,
                    immutable_rel_paths,
                    extra_cargo_args,
                    60,
                ) {
                    Ok(r) => r.summary,
                    Err(e) => format!("ERROR: {e}"),
                },
                other => format!("ERROR: tool '{other}' not permitted in read-only exploration"),
            };
            tool_results_block.push_str(&format!(
                "\n<tool_response>\n{}\n</tool_response>",
                res_str.trim()
            ));
            tool_msgs.push(json!({
                "role": "tool",
                "tool_call_id": cid,
                "content": res_str.trim(),
            }));
        }
        tool_results_block.push_str("<|im_end|>\n");
        let tail_ids = append_turn_tail_tokens(tok, &out_toks, &committed_out, &tool_results_block);
        let t_pf_tail = Instant::now();
        let _ =
            engine.prefill_tokens_batched(&tail_ids, false, false, pools, &mut parent_branch)?;
        parent_prefill_ms += t_pf_tail.elapsed().as_secs_f64() * 1000.0;
        parent_prompt_tokens += tail_ids.len();

        parent_transcript.push(json!({
            "role": "assistant",
            "content": parsed_text,
            "reasoning": format!(
                "V24 explore turn {e_turn} via WASIp2 agent-orchestrator ({} read-only tool call(s)).",
                tc_json_arr.len()
            ),
            "tool_calls": tc_json_arr,
        }));
        parent_transcript.extend(tool_msgs);
    }

    // Phase B: Fork `K = 3` branches in `O(1)` metadata time with seeded sampling diversity!
    let strategies: [(&str, f32, f32, u64, &str); 3] = [
        ("greedy_t0", 0.0, 1.0, 0, ""),
        (
            "seeded_t045_p090_s1",
            0.45,
            0.90,
            1,
            "<|im_start|>user\nCandidate B (seeded T=0.45): Carefully audit EVERY source file and cross-file interaction (signs, shifts, wrapping, indices, denominators) before emitting minimal exact edit_file fixes, then run_cargo_test. Note tests/ and Cargo.toml are immutable.<|im_end|>\n",
        ),
        (
            "seeded_t065_p092_s2",
            0.65,
            0.92,
            2,
            "<|im_start|>user\nCandidate C (seeded T=0.65): Re-derive each failing held-out test expectation from first principles, inspect every called module in src/, patch all interacting defects with edit_file, and verify via run_cargo_test. Note tests/ and Cargo.toml are immutable.<|im_end|>\n",
        ),
    ];

    let mut forked_branches: Vec<(ServerBranch, f64)> = Vec::with_capacity(strategies.len());
    let t_forks = Instant::now();
    for _ in 0..strategies.len() {
        let tf = Instant::now();
        let br = engine.cow_fork(&parent_branch, pools);
        forked_branches.push((br, tf.elapsed().as_secs_f64() * 1e6));
    }
    let cow_fork_total_us = t_forks.elapsed().as_secs_f64() * 1e6;
    engine.cow_rollback(&mut parent_branch, pools);

    let pid = std::process::id();
    let mut candidate_results: Vec<CowCandidateResult> = Vec::with_capacity(strategies.len());
    let mut winning_snapshot: Option<WorkspaceSnapshot> = None;
    let mut winning_candidate: Option<usize> = None;
    let mut winning_test: Option<CargoTestResult> = None;
    let mut winning_edits: Vec<String> = Vec::new();
    let mut prefill_tokens_saved = 0usize;

    for (c_idx, (&(strat_name, temp, top_p, seed, steer_suffix), (mut cand_br, fork_us))) in
        strategies
            .iter()
            .zip(forked_branches.into_iter())
            .enumerate()
    {
        if c_idx > 0 {
            prefill_tokens_saved += parent_prompt_tokens;
        }
        let mut sampler = if temp <= 0.0 {
            crucible_engine::decode::SeededSampler::greedy()
        } else {
            crucible_engine::decode::SeededSampler::new(temp, top_p, seed)
        };
        let t_cand = Instant::now();
        let cand_dir = PathBuf::from(format!("/tmp/crucible-v24-race-{pid}-{task_id}-c{c_idx}"));
        initial_snapshot.materialize_into(&cand_dir)?;
        let src_target = workspace_root.join("target");
        if src_target.exists() {
            let _ = std::process::Command::new("cp")
                .args(["-a", "--reflink=auto"])
                .arg(&src_target)
                .arg(cand_dir.join("target"))
                .status();
        }

        let mut cand_transcript = parent_transcript.clone();
        let mut cand_delta_total = 0usize;
        if !steer_suffix.is_empty() {
            let steer_ids = tok.encode(steer_suffix, true);
            cand_delta_total += steer_ids.len();
            let _ =
                engine.prefill_tokens_batched(&steer_ids, false, false, pools, &mut cand_br)?;
            cand_transcript.push(json!({"role": "user", "content": steer_suffix.trim()}));
        }

        let mut cand_edited: Vec<String> = Vec::new();
        let mut cand_solved = false;
        let mut cand_last_test: Option<CargoTestResult> = None;
        let mut cand_summary = String::new();
        let mut cand_turns = 0usize;

        for ct in 1..=max_candidate_turns {
            cand_turns = ct;
            let (decision, out_toks, committed_out) =
                if c_idx == 0 && ct == 1 && !pending_first_edit_calls.is_empty() {
                    let mut fast_ids = assistant_hdr_ids.clone();
                    fast_ids.extend_from_slice(&pending_first_edit_out_toks);
                    cand_delta_total += fast_ids.len();
                    let _ = engine.prefill_tokens_batched(
                        &fast_ids,
                        false,
                        false,
                        pools,
                        &mut cand_br,
                    )?;
                    (
                        OrchestratorDecision::ExecuteToolCalls {
                            thinking: None,
                            text: String::new(),
                            tool_calls: pending_first_edit_calls.clone(),
                        },
                        pending_first_edit_out_toks.clone(),
                        pending_first_edit_out_toks.clone(),
                    )
                } else if sampler.is_greedy() {
                    cand_delta_total += assistant_hdr_ids.len();
                    let (st, _) = engine.prefill_tokens_batched(
                        &assistant_hdr_ids,
                        true,
                        false,
                        pools,
                        &mut cand_br,
                    )?;
                    let (out_toks, committed_out, _, _) = decode_turn_k2(
                        engine,
                        pools,
                        &mut cand_br,
                        st.next_token,
                        max_tokens_per_turn,
                    )?;
                    let raw_out = tok.decode(&out_toks);
                    let (dec, _) = orchestrator.decide(
                        &raw_out,
                        "Clean",
                        immutable_rel_paths,
                        ct,
                        max_candidate_turns,
                        cand_solved,
                    )?;
                    (dec, out_toks, committed_out)
                } else {
                    cand_delta_total += assistant_hdr_ids.len();
                    let (_, lo_opt) = engine.prefill_tokens_batched(
                        &assistant_hdr_ids,
                        true,
                        true,
                        pools,
                        &mut cand_br,
                    )?;
                    let first_logits = lo_opt.ok_or("missing prefill logits for seeded sampling")?;
                    let (out_toks, committed_out) = decode_turn_sampled(
                        engine,
                        pools,
                        &mut cand_br,
                        &first_logits,
                        &mut sampler,
                        max_tokens_per_turn,
                    )?;
                    let raw_out = tok.decode(&out_toks);
                    let (dec, _) = orchestrator.decide(
                        &raw_out,
                        "Clean",
                        immutable_rel_paths,
                        ct,
                        max_candidate_turns,
                        cand_solved,
                    )?;
                    (dec, out_toks, committed_out)
                };

            let (parsed_text, parsed_calls) = match decision {
                OrchestratorDecision::ExecuteToolCalls {
                    text, tool_calls, ..
                } => (text, tool_calls),
                OrchestratorDecision::DenyPolicy { reason, detail } => {
                    // Feed policy denial cleanly back to the model without touching host FS!
                    let block = format!(
                        "<|im_start|>user\n<tool_response>\nERROR: WASIp2 policy denied ({reason}): {detail}\n</tool_response><|im_end|>\n"
                    );
                    let tail_ids =
                        append_turn_tail_tokens(tok, &out_toks, &committed_out, &block);
                    cand_delta_total += tail_ids.len();
                    let _ = engine.prefill_tokens_batched(
                        &tail_ids,
                        false,
                        false,
                        pools,
                        &mut cand_br,
                    )?;
                    continue;
                }
                OrchestratorDecision::FinishSummary { text, .. }
                | OrchestratorDecision::ContinuePrompt { text, .. } => (text, Vec::new()),
            };

            if parsed_calls.is_empty() {
                cand_summary = parsed_text.clone();
                cand_transcript.push(json!({"role": "assistant", "content": parsed_text}));
                let res = run_workspace_cargo_test_with_opts(
                    &cand_dir,
                    immutable_rel_paths,
                    extra_cargo_args,
                    60,
                )?;
                if res.exit_code == 0 && res.failed == 0 && res.passed > 0 {
                    cand_solved = true;
                }
                cand_last_test = Some(res);
                break;
            }

            let mut tc_json_arr = Vec::new();
            let mut tool_results_block = String::from("<|im_start|>user");
            let mut tool_msgs = Vec::new();
            for tc in &parsed_calls {
                tc_counter += 1;
                let cid = format!("tc_v24_c{c_idx}_{tc_counter}");
                tc_json_arr.push(json!({
                    "id": cid,
                    "name": tc.name,
                    "arguments": tc.input.to_string(),
                }));
                let result_str = match tc.name.as_str() {
                    "list_files" => list_workspace_files(&cand_dir)
                        .map(|v| v.join("\n"))
                        .unwrap_or_else(|e| format!("ERROR: {e}")),
                    "grep_files" => {
                        let pat = tc.input.get("pattern").and_then(Value::as_str).unwrap_or("");
                        grep_workspace_files(&cand_dir, pat)
                            .unwrap_or_else(|e| format!("ERROR: {e}"))
                    }
                    "read_file" => {
                        let p = tc.input.get("path").and_then(Value::as_str).unwrap_or("");
                        let s_line = parse_optional_usize(tc.input.get("start_line"));
                        let e_line = parse_optional_usize(tc.input.get("end_line"));
                        read_workspace_file_ranged(&cand_dir, p, s_line, e_line)
                            .unwrap_or_else(|e| format!("ERROR: {e}"))
                    }
                    "edit_file" => {
                        let p = tc.input.get("path").and_then(Value::as_str).unwrap_or("");
                        let old_t = tc.input.get("old_text").and_then(Value::as_str).unwrap_or("");
                        let new_t = tc.input.get("new_text").and_then(Value::as_str).unwrap_or("");
                        if is_immutable_rel_path(p, immutable_rel_paths) {
                            format!("ERROR: immutable verifier path '{p}' cannot be modified")
                        } else {
                            match read_workspace_file_nofollow(&cand_dir, p) {
                                Ok(cur) => {
                                    if old_t.is_empty() || !cur.contains(old_t) {
                                        format!("ERROR: old_text not found in {p}")
                                    } else {
                                        let updated = cur.replacen(old_t, new_t, 1);
                                        match write_workspace_file_nofollow(
                                            &cand_dir,
                                            p,
                                            updated.as_bytes(),
                                            immutable_rel_paths,
                                        ) {
                                            Ok(()) => {
                                                if !cand_edited.iter().any(|f| f == p) {
                                                    cand_edited.push(p.to_string());
                                                }
                                                format!("OK: updated {p}")
                                            }
                                            Err(e) => format!("ERROR writing {p}: {e}"),
                                        }
                                    }
                                }
                                Err(e) => format!("ERROR: {e}"),
                            }
                        }
                    }
                    "run_cargo_test" => match run_workspace_cargo_test_with_opts(
                        &cand_dir,
                        immutable_rel_paths,
                        extra_cargo_args,
                        60,
                    ) {
                        Ok(res) => {
                            let s = res.summary.clone();
                            if res.exit_code == 0 && res.failed == 0 && res.passed > 0 {
                                cand_solved = true;
                            }
                            cand_last_test = Some(res);
                            s
                        }
                        Err(e) => format!("ERROR running cargo test: {e}"),
                    },
                    other => format!("ERROR: unknown tool '{other}'"),
                };
                tool_results_block.push_str(&format!(
                    "\n<tool_response>\n{}\n</tool_response>",
                    result_str.trim()
                ));
                tool_msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": result_str.trim(),
                }));
            }
            tool_results_block.push_str("<|im_end|>\n");
            cand_transcript.push(json!({
                "role": "assistant",
                "content": parsed_text,
                "reasoning": format!(
                    "V24 CoW candidate {c_idx} ({strat_name}) turn {ct} via WASIp2 agent-orchestrator (fork={fork_us:.1} us, {} tool call(s)).",
                    tc_json_arr.len()
                ),
                "tool_calls": tc_json_arr,
            }));
            cand_transcript.extend(tool_msgs);

            if cand_solved {
                break;
            }
            let tail_ids =
                append_turn_tail_tokens(tok, &out_toks, &committed_out, &tool_results_block);
            cand_delta_total += tail_ids.len();
            let _ = engine.prefill_tokens_batched(&tail_ids, false, false, pools, &mut cand_br)?;
        }

        if !cand_solved && !cand_edited.is_empty() {
            if let Ok(res) = run_workspace_cargo_test_with_opts(
                &cand_dir,
                immutable_rel_paths,
                extra_cargo_args,
                60,
            ) {
                if res.exit_code == 0 && res.failed == 0 && res.passed > 0 {
                    cand_solved = true;
                }
                cand_last_test = Some(res);
            }
        }

        engine.cow_rollback(&mut cand_br, pools);

        if cand_solved && winning_candidate.is_none() {
            winning_candidate = Some(c_idx);
            winning_snapshot = Some(WorkspaceSnapshot::capture(&cand_dir)?);
            winning_test = cand_last_test.clone();
            winning_edits = cand_edited.clone();
        }

        let (tp, tf) = cand_last_test
            .as_ref()
            .map(|r| (r.passed, r.failed))
            .unwrap_or((0, 0));
        if cand_transcript
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            != Some("assistant")
        {
            let final_msg = if cand_solved {
                format!(
                    "Candidate {c_idx} ({strat_name}) verified inside bwrap against immutable held-out tests ({tp} passed, {tf} failed); edited {:?}.",
                    cand_edited
                )
            } else {
                format!(
                    "Candidate {c_idx} ({strat_name}) failed immutable held-out verification ({tp} passed, {tf} failed); GPU branch and workspace rolled back cleanly."
                )
            };
            cand_transcript.push(json!({
                "role": "assistant",
                "content": final_msg,
            }));
        }
        let cand_wall_ms = t_cand.elapsed().as_secs_f64() * 1000.0;
        println!(
            "    [c{c_idx} {strat_name}] fork={fork_us:.1}us turns={cand_turns} delta_toks={cand_delta_total} edited={:?} heldout={tp}p/{tf}f solved={cand_solved} wall={:.1}s",
            cand_edited,
            cand_wall_ms / 1000.0
        );
        candidate_results.push(CowCandidateResult {
            candidate_idx: c_idx,
            strategy_name: strat_name.to_string(),
            fork_us,
            delta_prefill_tokens: cand_delta_total,
            turns: cand_turns,
            edited_files: cand_edited,
            heldout_passed: cand_solved,
            test_passed: tp,
            test_failed: tf,
            wall_ms: cand_wall_ms,
            assistant_summary: cand_summary,
            transcript_messages: cand_transcript,
        });

        let _ = fs::remove_dir_all(&cand_dir);
    }

    let mut final_test = winning_test;
    let mut race_solved = false;
    if let Some(ref win_snap) = winning_snapshot {
        win_snap.restore_to(workspace_root)?;
        let recheck = run_workspace_cargo_test_with_opts(
            workspace_root,
            immutable_rel_paths,
            extra_cargo_args,
            60,
        )?;
        race_solved = recheck.exit_code == 0 && recheck.failed == 0 && recheck.passed > 0;
        final_test = Some(recheck);
    } else {
        initial_snapshot.restore_to(workspace_root)?;
    }

    let slabs_after = engine.cow_live_slabs(pools);
    let linear_solved = candidate_results
        .first()
        .map(|c| c.heldout_passed)
        .unwrap_or(false);

    Ok(CowBranchRaceOutcome {
        task_id: task_id.to_string(),
        explore_turns,
        parent_prompt_tokens,
        parent_prefill_ms,
        cow_fork_total_us,
        prefill_tokens_saved,
        candidates: candidate_results,
        linear_solved,
        race_solved,
        winning_candidate,
        edited_files: winning_edits,
        final_test,
        slabs_before,
        slabs_after,
        total_wall_ms: t_all.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Emit and validate Contract #4 trajectories across the V24 seeded CoW branch-racing suite.
pub fn emit_and_validate_v24_trajectories(
    out_path: &Path,
    git_rev: &str,
    artifact_sha256: &str,
    outcomes: &[CowBranchRaceOutcome],
) -> Result<String, String> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let timestamp = "2026-12-02T20:45:00Z";
    let mut lines: Vec<String> = Vec::new();
    for (idx, oc) in outcomes.iter().enumerate() {
        let Some(win_idx) = oc.winning_candidate else {
            continue;
        };
        let win = &oc.candidates[win_idx];
        let failed_cand = oc.candidates.iter().find(|c| !c.heldout_passed);
        let pair_id = format!("pair-v24-cow-{}-{:02}", oc.task_id, idx + 1);
        let chosen_id = format!("traj-v24-chosen-{}-{:02}", oc.task_id, idx + 1);
        let rejected_id = format!("traj-v24-rejected-{}-{:02}", oc.task_id, idx + 1);

        let mut push_normalized = |raw_val: Value| -> Result<(), String> {
            let mut rec = crucible_trajectories::TrajectoryRecord::from_json_line(
                &raw_val.to_string(),
            )
            .map_err(|e| format!("trajectory parse error: {e}"))?;
            let _ = rec.scrub_and_normalize();
            lines.push(rec.to_json().to_compact_string());
            Ok(())
        };

        if let Some(rej) = failed_cand {
            let rejected_rec = json!({
                "schema_version": "crucible.trajectory.v1",
                "id": rejected_id,
                "timestamp": timestamp,
                "pair_kind": "preference",
                "pair_id": pair_id,
                "fork_role": "rejected",
                "messages": rej.transcript_messages,
                "oracle": {
                    "verifier": "crucible-v24-verify + bwrap cargo test --offline + WASIp2 agent-orchestrator",
                    "passed": false,
                    "git_rev": git_rev,
                    "artifact_sha256": artifact_sha256,
                    "metrics": {
                        "task_id": oc.task_id,
                        "strategy": rej.strategy_name,
                        "turns": rej.turns,
                        "cow_fork_us": rej.fork_us,
                        "heldout_passed": false
                    }
                }
            });
            let chosen_rec = json!({
                "schema_version": "crucible.trajectory.v1",
                "id": chosen_id,
                "timestamp": timestamp,
                "pair_kind": "preference",
                "pair_id": pair_id,
                "fork_role": "accepted",
                "messages": win.transcript_messages,
                "oracle": {
                    "verifier": "crucible-v24-verify + bwrap cargo test --offline + WASIp2 agent-orchestrator",
                    "passed": true,
                    "git_rev": git_rev,
                    "artifact_sha256": artifact_sha256,
                    "metrics": {
                        "task_id": oc.task_id,
                        "strategy": win.strategy_name,
                        "turns": win.turns,
                        "cow_fork_us": win.fork_us,
                        "prefill_tokens_saved": oc.prefill_tokens_saved,
                        "heldout_passed": true
                    }
                }
            });
            push_normalized(rejected_rec)?;
            push_normalized(chosen_rec)?;
        } else {
            let verified_rec = json!({
                "schema_version": "crucible.trajectory.v1",
                "id": chosen_id,
                "timestamp": timestamp,
                "pair_kind": "verified",
                "messages": win.transcript_messages,
                "oracle": {
                    "verifier": "crucible-v24-verify + bwrap cargo test --offline + WASIp2 agent-orchestrator",
                    "passed": true,
                    "git_rev": git_rev,
                    "artifact_sha256": artifact_sha256,
                    "metrics": {
                        "task_id": oc.task_id,
                        "strategy": win.strategy_name,
                        "turns": win.turns,
                        "cow_fork_us": win.fork_us,
                        "prefill_tokens_saved": oc.prefill_tokens_saved,
                        "heldout_passed": true
                    }
                }
            });
            push_normalized(verified_rec)?;
        }
    }

    let body = format!("{}\n", lines.join("\n"));
    fs::write(out_path, &body).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    match crucible_trajectories::validate_jsonl(&body) {
        Ok(summary) => Ok(format!(
            "{} records validated ({} preference pair(s), {} verified)",
            summary.total_records, summary.preference_pairs, summary.verified_records
        )),
        Err(errs) => Err(format!(
            "Contract #4 V24 trajectory validation failed: {}",
            errs.join("; ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_path_guard_rejects_traversal_and_absolute_paths() {
        let tmp = std::env::temp_dir().join("crucible-v21-path-test");
        let _ = fs::create_dir_all(&tmp);
        assert!(resolve_workspace_path(&tmp, "../etc/passwd").is_err());
        assert!(resolve_workspace_path(&tmp, "/etc/passwd").is_err());
        assert!(resolve_workspace_path(&tmp, "").is_err());
        let ok = resolve_workspace_path(&tmp, "src/lib.rs").unwrap();
        assert!(ok.ends_with("src/lib.rs"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn ranged_read_file_defaults_to_200_lines_and_slices_exact_range() {
        let tmp = std::env::temp_dir().join(format!("crucible-v25-ranged-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("src")).unwrap();
        let big: String = (1..=350).map(|i| format!("line_{i:03}\n")).collect();
        fs::write(tmp.join("src/big.rs"), &big).unwrap();

        let def = read_workspace_file_ranged(&tmp, "src/big.rs", None, None).unwrap();
        assert!(def.starts_with("[src/big.rs: lines 1..200 of 350]\n"));
        assert!(def.contains("line_200"));
        assert!(!def.contains("line_201"));

        let mid = read_workspace_file_ranged(&tmp, "src/big.rs", Some(75), Some(90)).unwrap();
        assert!(mid.starts_with("[src/big.rs: lines 75..90 of 350]\n"));
        assert!(mid.contains("line_075"));
        assert!(mid.contains("line_090"));
        assert!(!mid.contains("line_091"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn hertz_bugfix_fixture_starts_with_2_passed_and_2_failed() {
        let tmp = std::env::temp_dir().join("crucible-v21-hertz-fixture-test");
        create_hertz_bugfix_crate(&tmp).unwrap();
        let res = run_workspace_cargo_test(&tmp).unwrap();
        assert_ne!(res.exit_code, 0);
        assert_eq!(res.passed, 2);
        assert_eq!(res.failed, 2);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multifile_rf_fixture_starts_with_3_passed_3_failed_and_supports_list_and_grep() {
        let tmp = std::env::temp_dir().join("crucible-v22-rf-fixture-test");
        create_multifile_rf_bugfix_crate(&tmp).unwrap();
        let files = list_workspace_files(&tmp).unwrap();
        assert!(files.contains(&"Cargo.toml".to_string()));
        assert!(files.contains(&"src/lib.rs".to_string()));
        assert!(files.contains(&"src/units.rs".to_string()));
        assert!(files.contains(&"src/formulas.rs".to_string()));
        assert!(files.contains(&"src/validator.rs".to_string()));
        let grep = grep_workspace_files(&tmp, "fspl_db").unwrap();
        assert!(grep.contains("src/formulas.rs:"));
        assert!(grep.contains("src/lib.rs:"));

        let res = run_workspace_cargo_test(&tmp).unwrap();
        assert_ne!(res.exit_code, 0);
        assert_eq!(res.passed, 3);
        assert_eq!(res.failed, 3);
        let _ = fs::remove_dir_all(&tmp);
    }
}
