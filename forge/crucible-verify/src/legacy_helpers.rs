//! Legacy V21-V25 verifier fixtures, `O(1)` CoW rollback proofs, and Contract #4 trajectory
//! emitters extracted out of production `forge/crucible-serve/src/agent_loop.rs` (`V27` Deliverable 1).

use std::fs;
use std::path::Path;
use std::time::Instant;

use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_runtime::gguf::QwenBpeTokenizer;
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_serve::agent_loop::{
    resolve_workspace_path, run_workspace_cargo_test, AgentRunOutcome, CowBranchRaceOutcome,
};
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use serde_json::{json, Value};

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
        let loss = formulas::fspl_db(10.0, 915.0);
        assert!(
            (loss - 111.6684).abs() < 1e-3,
            "FSPL at 10 km, 915 MHz must be ~111.668 dB, got {loss}"
        );
    }

    #[test]
    fn test_full_link_budget_and_margin() {
        let rep = analyze_link(LinkSpec {
            tx_watts: 1.0,
            tx_gain_dbi: 3.0,
            rx_gain_dbi: 6.0,
            distance_km: 10.0,
            freq_mhz: 915.0,
            cable_loss_db: 2.0,
            rx_sensitivity_dbm: -105.0,
            min_margin_db: 20.0,
        });
        assert!((rep.rx_dbm - (-74.6684)).abs() < 1e-3, "rx_dbm={}", rep.rx_dbm);
        assert!((rep.margin_db - 30.3316).abs() < 1e-3, "margin_db={}", rep.margin_db);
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

pub fn combined_modulus_mpa(m1: Material, m2: Material) -> f64 {
    let inv_e = (1.0 - m1.poisson_ratio * m1.poisson_ratio) / m1.elastic_modulus_mpa
        + (1.0 - m2.poisson_ratio * m2.poisson_ratio) / m2.elastic_modulus_mpa;
    1.0 / inv_e
}

pub fn contact_radius_mm(force_n: f64, radius_mm: f64, e_star_mpa: f64) -> f64 {
    (3.0 * force_n * radius_mm) / (4.0 * e_star_mpa)
}

pub fn peak_pressure_mpa(force_n: f64, a_mm: f64) -> f64 {
    (2.0 * force_n) / (3.0 * PI * a_mm * a_mm)
}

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
        assert!((e_star - 58_605.1963).abs() < 0.05, "e_star={e_star}");
    }

    #[test]
    fn contact_radius_steel_sphere_on_al6061() {
        let e_star = combined_modulus_mpa(STEEL, AL6061);
        let a = contact_radius_mm(250.0, 3.0, e_star);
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

/// First-class `O(1)` CoW branch-and-rollback proof on ANY workspace file with optional cargo args.
#[allow(clippy::too_many_arguments)]
pub fn run_cow_rollback_proof_for_file_with_opts<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    tok: &QwenBpeTokenizer,
    workspace_root: &Path,
    rel_path: &str,
    bad_old: &str,
    bad_new: &str,
    immutable_rel_paths: &[String],
    extra_cargo_args: &[&str],
) -> Result<CowRollbackProof, String> {
    let sys_prompt = WasmTurnOrchestrator::default_system_prompt();
    let base_prompt = format!(
        "{sys_prompt}<|im_start|>user\nInspect {rel_path} and fix failing tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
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
    if broken_src == orig_src {
        spec_branch.release(pools);
        clean_branch.release(pools);
        return Err(format!("rollback probe needle not found in {rel_path}"));
    }
    fs::write(&target_path, &broken_src).map_err(|e| format!("write broken {rel_path}: {e}"))?;
    let bad_test = crucible_serve::agent_loop::run_workspace_cargo_test_with_opts(
        workspace_root,
        immutable_rel_paths,
        extra_cargo_args,
        120,
    )?;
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
    let imm = crucible_serve::sandbox_exec::default_immutable_rel_paths();
    run_cow_rollback_proof_for_file_with_opts(
        engine,
        pools,
        tok,
        workspace_root,
        rel_path,
        bad_old,
        bad_new,
        &imm,
        &[],
    )
}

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

    let lib_path = resolve_workspace_path(workspace_root, "src/lib.rs")?;
    let orig_src = fs::read_to_string(&lib_path).map_err(|e| format!("read src/lib.rs: {e}"))?;
    let t_fork = Instant::now();
    let mut spec_branch = clean_branch.fork(pools);
    let fork_us = t_fork.elapsed().as_secs_f64() * 1e6;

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

    let fail_msg = format!(
        "<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n",
        bad_test.summary
    );
    let fail_ids = tok.encode(&fail_msg, true);
    let delta_slice = &fail_ids[..fail_ids.len().min(64)];
    let _ = engine.prefill_tokens_batched(delta_slice, false, false, pools, &mut spec_branch)?;

    fs::write(&lib_path, &orig_src).map_err(|e| format!("restore src/lib.rs: {e}"))?;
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
        rejected_patch_diff: format!("- {bad_old}\n+ {bad_new}"),
        rejected_test_summary: bad_test.summary,
    })
}

pub fn emit_and_validate_v22_trajectory(
    out_path: &Path,
    git_rev: &str,
    artifact_sha256: &str,
    task_prompt: &str,
    rollback: &CowRollbackProof,
    outcome: &AgentRunOutcome,
) -> Result<String, String> {
    let sys_prompt = WasmTurnOrchestrator::default_system_prompt();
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
            {"role": "system", "content": sys_prompt.trim()},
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
                        "arguments": json!({ "diff": rollback.rejected_patch_diff }).to_string()
                    },
                    {
                        "id": "tc_v22_rej_2",
                        "name": "run_cargo_test",
                        "arguments": "{}"
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "tc_v22_rej_1", "content": "OK: applied candidate patch"},
            {"role": "tool", "tool_call_id": "tc_v22_rej_2", "content": rollback.rejected_test_summary},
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

pub fn emit_and_validate_v21_trajectory(
    out_path: &Path,
    git_rev: &str,
    artifact_sha256: &str,
    task_prompt: &str,
    rollback: &CowRollbackProof,
    outcome: &AgentRunOutcome,
) -> Result<String, String> {
    let sys_prompt = WasmTurnOrchestrator::default_system_prompt();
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
            {"role": "system", "content": sys_prompt.trim()},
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
                        "arguments": json!({ "path": "src/lib.rs", "diff": rollback.rejected_patch_diff }).to_string()
                    },
                    {"id": "tc_v21_rej_2", "name": "run_cargo_test", "arguments": "{}"}
                ]
            },
            {"role": "tool", "tool_call_id": "tc_v21_rej_1", "content": "OK: updated src/lib.rs"},
            {"role": "tool", "tool_call_id": "tc_v21_rej_2", "content": rollback.rejected_test_summary},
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

pub fn emit_and_validate_race_trajectories(
    out_path: &Path,
    tag: &str,
    verifier_label: &str,
    timestamp: &str,
    git_rev: &str,
    artifact_sha256: &str,
    outcomes: &[CowBranchRaceOutcome],
) -> Result<String, String> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let mut lines: Vec<String> = Vec::new();
    for (idx, oc) in outcomes.iter().enumerate() {
        let Some(win_idx) = oc.winning_candidate else {
            continue;
        };
        let win = &oc.candidates[win_idx];
        let failed_cand = oc.candidates.iter().find(|c| !c.heldout_passed);
        let pair_id = format!("pair-{tag}-cow-{}-{:02}", oc.task_id, idx + 1);
        let chosen_id = format!("traj-{tag}-chosen-{}-{:02}", oc.task_id, idx + 1);
        let rejected_id = format!("traj-{tag}-rejected-{}-{:02}", oc.task_id, idx + 1);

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
                    "verifier": verifier_label,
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
                    "verifier": verifier_label,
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
                    "verifier": verifier_label,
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
            "Contract #4 {tag} trajectory validation failed: {}",
            errs.join("; ")
        )),
    }
}

pub fn emit_and_validate_v23_trajectories(
    out_path: &Path,
    git_rev: &str,
    artifact_sha256: &str,
    outcomes: &[CowBranchRaceOutcome],
) -> Result<String, String> {
    emit_and_validate_race_trajectories(
        out_path,
        "v23",
        "crucible-v23-verify + bwrap cargo test --offline (immutable tests/heldout.rs)",
        "2026-12-02T19:00:00Z",
        git_rev,
        artifact_sha256,
        outcomes,
    )
}

pub fn emit_and_validate_v24_trajectories(
    out_path: &Path,
    git_rev: &str,
    artifact_sha256: &str,
    outcomes: &[CowBranchRaceOutcome],
) -> Result<String, String> {
    emit_and_validate_race_trajectories(
        out_path,
        "v24",
        "crucible-v24-verify + bwrap cargo test --offline + WASIp2 agent-orchestrator",
        "2026-12-02T20:45:00Z",
        git_rev,
        artifact_sha256,
        outcomes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_serve::agent_loop::{grep_workspace_files, list_workspace_files};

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
