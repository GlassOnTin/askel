//! V23 6-Task Held-Out Multi-File Engineering Suite (including Real Read-Only `fieldsmith-mesh`
//! Canary + 5 Diverse Multi-File Pure-Rust Engineering Crates).
//!
//! Design invariants:
//! - ZERO bug-hint comments in any source file.
//! - Every task has an immutable `tests/heldout.rs` (overlaid `--ro-bind` inside `bwrap`,
//!   and hard-rejected by `edit_file`).
//! - Task 1 copies `/home/ian/Code/fieldsmith/crates/fieldsmith-mesh/src` strictly READ-ONLY
//!   into `/tmp/crucible-v23-fieldsmith-canary` and NEVER modifies `/home/ian/Code/fieldsmith`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crucible_serve::sandbox_exec::{run_contained_cargo_test, DEFAULT_IMMUTABLE_PATHS};

pub struct V23HeldOutTask {
    pub id: &'static str,
    pub workspace: PathBuf,
    pub immutable_paths: Vec<String>,
    pub extra_cargo_args: Vec<&'static str>,
    pub task_prompt: &'static str,
}

const GENERIC_TASK_PROMPT: &str = "This Rust crate has failing tests in its immutable test suite. \
Use list_files, grep_files, read_file, edit_file, and run_cargo_test to explore the workspace, \
diagnose every bug in src/, apply minimal exact fixes to src/ files only (Cargo.toml and tests/ \
are read-only and immutable), and confirm all tests pass.";

fn default_imm() -> Vec<String> {
    DEFAULT_IMMUTABLE_PATHS.iter().map(|s| s.to_string()).collect()
}

fn write_files(root: &Path, files: &[(&str, &str)]) -> Result<(), String> {
    if root.exists() {
        fs::remove_dir_all(root).map_err(|e| format!("clean {}: {e}", root.display()))?;
    }
    fs::create_dir_all(root).map_err(|e| format!("mkdir {}: {e}", root.display()))?;
    for &(rel, body) in files {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&p, body).map_err(|e| format!("write {}: {e}", p.display()))?;
    }
    Ok(())
}

/// Task 1: Real read-only snapshot of `/home/ian/Code/fieldsmith/crates/fieldsmith-mesh` (`10` files,
/// `7,937` LOC) copied into `/tmp/crucible-v23-fieldsmith-canary`, verified PASSING inside `bwrap`
/// BEFORE injecting a single clean geometry regression in `src/quality.rs` + immutable `tests/heldout.rs`.
pub fn prepare_fieldsmith_canary_task() -> Result<V23HeldOutTask, String> {
    let src_origin = Path::new("/home/ian/Code/fieldsmith/crates/fieldsmith-mesh/src");
    if !src_origin.exists() {
        return Err(format!("fieldsmith-mesh source not found at {}", src_origin.display()));
    }
    let dir = PathBuf::from("/tmp/crucible-v23-fieldsmith-canary");
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|e| format!("clean {}: {e}", dir.display()))?;
    }
    fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(dir.join("tests")).map_err(|e| e.to_string())?;

    // Copy every `.rs` file read-only from `/home/ian/Code/fieldsmith/crates/fieldsmith-mesh/src`
    for ent in fs::read_dir(src_origin).map_err(|e| format!("read_dir fieldsmith-mesh: {e}"))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            fs::copy(&p, dir.join("src").join(ent.file_name()))
                .map_err(|e| format!("copy {}: {e}", p.display()))?;
        }
    }

    // Standalone Cargo.toml with exact workspace dependency versions (zero external network needed)
    fs::write(
        dir.join("Cargo.toml"),
        r#"[package]
name = "fieldsmith-mesh"
version = "0.2.0"
edition = "2021"
license = "AGPL-3.0-or-later"

[dependencies]
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
miniz_oxide = "0.8"
crc32fast = "1.4"
rayon = "1.10"
"#,
    )
    .map_err(|e| e.to_string())?;

    // Immutable held-out geometry test verifying dihedral angles & tetrahedral quality measures
    fs::write(
        dir.join("tests/heldout.rs"),
        r#"use fieldsmith_mesh::quality::{dihedrals, quality};
use fieldsmith_mesh::TetMesh;

#[test]
fn heldout_regular_tetrahedron_dihedrals_match_arccos_one_third() {
    let s = 1.0 / 2.0f64.sqrt();
    let p = [
        [1.0, 0.0, -s],
        [-1.0, 0.0, -s],
        [0.0, 1.0, s],
        [0.0, -1.0, s],
    ];
    let expected_deg = (1.0f64 / 3.0).acos().to_degrees();
    for (idx, d) in dihedrals(p).into_iter().enumerate() {
        assert!(
            (d - expected_deg).abs() < 1e-4,
            "edge {idx}: got {d:.6} deg, expected {expected_deg:.6} deg"
        );
    }
}

#[test]
fn heldout_right_corner_tet_quality_bounds() {
    let m = TetMesh {
        verts: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        tets: vec![[0, 1, 2, 3]],
    };
    let q = quality(&m);
    assert_eq!(q.tets, 1);
    assert!((q.max_dihedral_deg - 90.0).abs() < 1e-4, "max={}", q.max_dihedral_deg);
    assert!((q.min_dihedral_deg - 54.73561).abs() < 1e-3, "min={}", q.min_dihedral_deg);
    assert!(q.min_volume_ratio > 0.09 && q.min_volume_ratio < 0.12, "vr={}", q.min_volume_ratio);
}
"#,
    )
    .map_err(|e| e.to_string())?;

    // Generate offline Cargo.lock once before locking it read-only inside bwrap
    let st = Command::new("cargo")
        .args(["generate-lockfile", "--offline"])
        .current_dir(&dir)
        .status()
        .map_err(|e| format!("cargo generate-lockfile: {e}"))?;
    if !st.success() {
        return Err("cargo generate-lockfile --offline failed on fieldsmith-mesh canary".into());
    }

    let imm = default_imm();
    let extra = vec!["--locked", "--test", "heldout"];
    // Verify clean original fieldsmith-mesh PASSES inside bwrap before injecting regression!
    let clean_check = run_contained_cargo_test(&dir, &imm, &extra, 60)?;
    if clean_check.exit_code != 0 || clean_check.passed != 2 || clean_check.failed != 0 {
        return Err(format!(
            "unmodified fieldsmith-mesh canary failed in bwrap: exit={} passed={} failed={}\n{}",
            clean_check.exit_code, clean_check.passed, clean_check.failed, clean_check.output
        ));
    }

    // Inject ONE clean geometry regression in `src/quality.rs` (zero bug-hint comments!)
    let q_path = dir.join("src/quality.rs");
    let q_src = fs::read_to_string(&q_path).map_err(|e| e.to_string())?;
    let target = "out[k] = 180.0 - c.clamp(-1.0, 1.0).acos().to_degrees();";
    if !q_src.contains(target) {
        return Err("expected dihedral formula line not found in fieldsmith-mesh/src/quality.rs".into());
    }
    let broken = q_src.replacen(target, "out[k] = c.clamp(-1.0, 1.0).acos().to_degrees();", 1);
    fs::write(&q_path, broken).map_err(|e| e.to_string())?;

    Ok(V23HeldOutTask {
        id: "fieldsmith-mesh-canary",
        workspace: dir,
        immutable_paths: imm,
        extra_cargo_args: extra,
        task_prompt: GENERIC_TASK_PROMPT,
    })
}

/// Task 2: 4-file RF link budget crate (zero bug-hint comments + immutable `tests/heldout.rs`).
pub fn prepare_rf_link_task() -> Result<V23HeldOutTask, String> {
    let dir = PathBuf::from("/tmp/crucible-v23-task-rf-link");
    write_files(
        &dir,
        &[
            (
                "Cargo.toml",
                "[package]\nname = \"rf-link-heldout\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "src/units.rs",
                r#"pub fn watts_to_dbm(watts: f64) -> f64 {
    20.0 * (watts * 1000.0).log10()
}

pub fn dbm_to_watts(dbm: f64) -> f64 {
    10.0_f64.powf((dbm - 30.0) / 10.0)
}
"#,
            ),
            (
                "src/formulas.rs",
                r#"pub fn fspl_db(distance_km: f64, freq_mhz: f64) -> f64 {
    32.44 + 10.0 * distance_km.log10() + 20.0 * freq_mhz.log10()
}

pub fn rx_power_dbm(tx_dbm: f64, tx_gain: f64, rx_gain: f64, loss_db: f64) -> f64 {
    tx_dbm + tx_gain + rx_gain - loss_db
}
"#,
            ),
            (
                "src/validator.rs",
                r#"pub fn link_margin_db(rx_power_dbm: f64, sensitivity_dbm: f64) -> f64 {
    sensitivity_dbm - rx_power_dbm
}

pub fn is_viable(margin_db: f64, min_margin_db: f64) -> bool {
    margin_db >= min_margin_db
}
"#,
            ),
            (
                "src/lib.rs",
                r#"pub mod formulas;
pub mod units;
pub mod validator;

pub fn evaluate_link(tx_watts: f64, tx_gain: f64, rx_gain: f64, dist_km: f64, freq_mhz: f64, sens_dbm: f64) -> (f64, f64, bool) {
    let tx_dbm = units::watts_to_dbm(tx_watts);
    let loss = formulas::fspl_db(dist_km, freq_mhz);
    let rx = formulas::rx_power_dbm(tx_dbm, tx_gain, rx_gain, loss);
    let margin = validator::link_margin_db(rx, sens_dbm);
    (rx, margin, validator::is_viable(margin, 10.0))
}
"#,
            ),
            (
                "tests/heldout.rs",
                r#"use rf_link_heldout::{evaluate_link, formulas, units, validator};

#[test]
fn power_conversion() {
    assert!((units::watts_to_dbm(1.0) - 30.0).abs() < 1e-6);
    assert!((units::watts_to_dbm(0.1) - 20.0).abs() < 1e-6);
    assert!((units::dbm_to_watts(30.0) - 1.0).abs() < 1e-6);
}

#[test]
fn free_space_path_loss() {
    let loss = formulas::fspl_db(10.0, 915.0);
    assert!((loss - 111.6683).abs() < 1e-2, "loss={loss}");
}

#[test]
fn link_margin_and_viability() {
    let m = validator::link_margin_db(-75.0, -95.0);
    assert!((m - 20.0).abs() < 1e-6, "m={m}");
    let (rx, margin, ok) = evaluate_link(1.0, 6.0, 6.0, 10.0, 915.0, -95.0);
    assert!((rx - (-69.6683)).abs() < 1e-2, "rx={rx}");
    assert!((margin - 25.3317).abs() < 1e-2, "margin={margin}");
    assert!(ok);
}
"#,
            ),
        ],
    )?;
    Ok(V23HeldOutTask {
        id: "rf-link-budget",
        workspace: dir,
        immutable_paths: default_imm(),
        extra_cargo_args: vec![],
        task_prompt: GENERIC_TASK_PROMPT,
    })
}

/// Task 3: 4-file 1D Finite-Element Stiffness Assembly crate (immutable `tests/heldout.rs`).
pub fn prepare_fem_stiffness_task() -> Result<V23HeldOutTask, String> {
    let dir = PathBuf::from("/tmp/crucible-v23-task-fem");
    write_files(
        &dir,
        &[
            (
                "Cargo.toml",
                "[package]\nname = \"fem-bar-heldout\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "src/material.rs",
                r#"#[derive(Clone, Copy, Debug)]
pub struct BarSection {
    pub youngs_modulus_pa: f64,
    pub area_m2: f64,
}
"#,
            ),
            (
                "src/element.rs",
                r#"use crate::material::BarSection;

pub fn axial_stiffness(sec: BarSection, length_m: f64) -> f64 {
    sec.youngs_modulus_pa * sec.area_m2 * length_m
}
"#,
            ),
            (
                "src/assembly.rs",
                r#"pub fn assemble_global(n_nodes: usize, elems: &[(usize, usize, f64)]) -> Vec<Vec<f64>> {
    let mut k = vec![vec![0.0; n_nodes]; n_nodes];
    for &(i, j, ke) in elems {
        k[i][i] += ke;
        k[j][j] += ke;
        k[i][j] += ke;
        k[j][i] += ke;
    }
    k
}
"#,
            ),
            (
                "src/lib.rs",
                r#"pub mod assembly;
pub mod element;
pub mod material;

pub fn two_bar_tip_displacement(sec: material::BarSection, l1: f64, l2: f64, force_n: f64) -> f64 {
    let k1 = element::axial_stiffness(sec, l1);
    let k2 = element::axial_stiffness(sec, l2);
    let k = assembly::assemble_global(3, &[(0, 1, k1), (1, 2, k2)]);
    let a = k[1][1];
    let b = k[1][2];
    let c = k[2][1];
    let d = k[2][2];
    let det = a * d - b * c;
    (a * force_n) / det
}
"#,
            ),
            (
                "tests/heldout.rs",
                r#"use fem_bar_heldout::{assembly, element, material::BarSection, two_bar_tip_displacement};

#[test]
fn element_stiffness_matches_ea_over_l() {
    let sec = BarSection { youngs_modulus_pa: 200e9, area_m2: 1e-4 };
    let k = element::axial_stiffness(sec, 2.0);
    assert!((k - 10e6).abs() < 1e-2, "k={k}");
}

#[test]
fn assembled_matrix_has_zero_row_sums() {
    let k = assembly::assemble_global(3, &[(0, 1, 100.0), (1, 2, 200.0)]);
    for row in &k {
        let sum: f64 = row.iter().sum();
        assert!(sum.abs() < 1e-9, "row sum must vanish, got {sum}");
    }
    assert!((k[0][1] - (-100.0)).abs() < 1e-9);
    assert!((k[1][2] - (-200.0)).abs() < 1e-9);
}

#[test]
fn two_bars_in_series_match_closed_form_displacement() {
    let sec = BarSection { youngs_modulus_pa: 200e9, area_m2: 1e-4 };
    let u = two_bar_tip_displacement(sec, 1.0, 3.0, 1000.0);
    let expected = 1000.0 * (1.0 + 3.0) / (200e9 * 1e-4);
    assert!((u - expected).abs() < 1e-9, "u={u} expected={expected}");
}
"#,
            ),
        ],
    )?;
    Ok(V23HeldOutTask {
        id: "fem-stiffness",
        workspace: dir,
        immutable_paths: default_imm(),
        extra_cargo_args: vec![],
        task_prompt: GENERIC_TASK_PROMPT,
    })
}

/// Task 4: 4-file CRC-16/CCITT-FALSE Framing Parser crate (immutable `tests/heldout.rs`).
pub fn prepare_crc_framing_task() -> Result<V23HeldOutTask, String> {
    let dir = PathBuf::from("/tmp/crucible-v23-task-crc");
    write_files(
        &dir,
        &[
            (
                "Cargo.toml",
                "[package]\nname = \"crc-frame-heldout\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "src/crc16.rs",
                r#"pub fn crc16_ccitt_false(data: &[u8]) -> u16 {
    let mut crc: u16 = 0x0000;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}
"#,
            ),
            (
                "src/codec.rs",
                r#"pub fn encode_len_be(len: u16) -> [u8; 2] {
    len.to_be_bytes()
}

pub fn decode_len_be(bytes: [u8; 2]) -> u16 {
    u16::from_le_bytes(bytes)
}
"#,
            ),
            (
                "src/frame.rs",
                r#"use crate::{codec, crc16};

pub fn pack_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&codec::encode_len_be(payload.len() as u16));
    out.extend_from_slice(payload);
    let crc = crc16::crc16_ccitt_false(payload);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

pub fn unpack_frame(raw: &[u8]) -> Result<Vec<u8>, &'static str> {
    if raw.len() < 4 {
        return Err("truncated");
    }
    let len = codec::decode_len_be([raw[0], raw[1]]) as usize;
    if raw.len() != 4 + len {
        return Err("length mismatch");
    }
    let payload = &raw[2..2 + len];
    let got_crc = u16::from_be_bytes([raw[2 + len], raw[3 + len]]);
    let exp_crc = crc16::crc16_ccitt_false(payload);
    if got_crc != exp_crc {
        return Err("bad crc");
    }
    Ok(payload.to_vec())
}
"#,
            ),
            (
                "src/lib.rs",
                "pub mod codec;\npub mod crc16;\npub mod frame;\n",
            ),
            (
                "tests/heldout.rs",
                r#"use crc_frame_heldout::{codec, crc16, frame};

#[test]
fn crc16_standard_check_vector() {
    assert_eq!(crc16::crc16_ccitt_false(b"123456789"), 0x29B1);
}

#[test]
fn length_header_is_big_endian() {
    let enc = codec::encode_len_be(0x0102);
    assert_eq!(enc, [0x01, 0x02]);
    assert_eq!(codec::decode_len_be(enc), 0x0102);
}

#[test]
fn frame_roundtrip_and_tamper_rejection() {
    let mut packed = frame::pack_frame(b"telemetry-ok");
    assert_eq!(frame::unpack_frame(&packed).unwrap(), b"telemetry-ok");
    packed[4] ^= 0x01;
    assert_eq!(frame::unpack_frame(&packed), Err("bad crc"));
}
"#,
            ),
        ],
    )?;
    Ok(V23HeldOutTask {
        id: "crc-framing",
        workspace: dir,
        immutable_paths: default_imm(),
        extra_cargo_args: vec![],
        task_prompt: GENERIC_TASK_PROMPT,
    })
}

/// Task 5: 4-file Thermal Resistance Network crate (immutable `tests/heldout.rs`).
pub fn prepare_thermal_solver_task() -> Result<V23HeldOutTask, String> {
    let dir = PathBuf::from("/tmp/crucible-v23-task-thermal");
    write_files(
        &dir,
        &[
            (
                "Cargo.toml",
                "[package]\nname = \"thermal-net-heldout\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "src/units.rs",
                r#"pub fn celsius_to_kelvin(c: f64) -> f64 {
    c - 273.15
}

pub fn mm_to_m(mm: f64) -> f64 {
    mm * 1e-3
}
"#,
            ),
            (
                "src/conduction.rs",
                r#"pub fn slab_resistance_k_per_w(thickness_m: f64, k_w_per_mk: f64, area_m2: f64) -> f64 {
    (thickness_m * k_w_per_mk) / area_m2
}
"#,
            ),
            (
                "src/network.rs",
                r#"pub fn series_resistance(layers: &[f64]) -> f64 {
    layers.iter().sum()
}

pub fn heat_transfer_watts(t_hot_k: f64, t_cold_k: f64, r_total: f64) -> f64 {
    (t_hot_k - t_cold_k) / r_total
}
"#,
            ),
            (
                "src/lib.rs",
                r#"pub mod conduction;
pub mod network;
pub mod units;

pub fn wall_heat_watts(t_hot_c: f64, t_cold_c: f64, area_m2: f64, layers_mm_k: &[(f64, f64)]) -> f64 {
    let th = units::celsius_to_kelvin(t_hot_c);
    let tc = units::celsius_to_kelvin(t_cold_c);
    let rs: Vec<f64> = layers_mm_k
        .iter()
        .map(|&(mm, k)| conduction::slab_resistance_k_per_w(units::mm_to_m(mm), k, area_m2))
        .collect();
    let r_tot = network::series_resistance(&rs);
    network::heat_transfer_watts(th, tc, r_tot)
}
"#,
            ),
            (
                "tests/heldout.rs",
                r#"use thermal_net_heldout::{conduction, units, wall_heat_watts};

#[test]
fn kelvin_conversion() {
    assert!((units::celsius_to_kelvin(0.0) - 273.15).abs() < 1e-6);
    assert!((units::celsius_to_kelvin(100.0) - 373.15).abs() < 1e-6);
}

#[test]
fn slab_resistance_matches_l_over_ka() {
    let r = conduction::slab_resistance_k_per_w(0.01, 200.0, 0.05);
    assert!((r - 0.001).abs() < 1e-9, "r={r}");
}

#[test]
fn two_layer_wall_heat_flux() {
    // Layer 1: 10mm Al (k=200), Layer 2: 2mm TIM (k=4), area=0.05 m^2 -> R1=0.001, R2=0.01 -> R=0.011
    let q = wall_heat_watts(85.0, 30.0, 0.05, &[(10.0, 200.0), (2.0, 4.0)]);
    let expected = 55.0 / 0.011;
    assert!((q - expected).abs() < 1e-3, "q={q} expected={expected}");
}
"#,
            ),
        ],
    )?;
    Ok(V23HeldOutTask {
        id: "thermal-solver",
        workspace: dir,
        immutable_paths: default_imm(),
        extra_cargo_args: vec![],
        task_prompt: GENERIC_TASK_PROMPT,
    })
}

/// Task 6: 4-file Priority State-Machine Scheduler crate (immutable `tests/heldout.rs`).
pub fn prepare_scheduler_task() -> Result<V23HeldOutTask, String> {
    let dir = PathBuf::from("/tmp/crucible-v23-task-scheduler");
    write_files(
        &dir,
        &[
            (
                "Cargo.toml",
                "[package]\nname = \"sched-fsm-heldout\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
            ),
            (
                "src/job.rs",
                r#"#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Pending,
    Running,
    Completed,
    Failed,
}

#[derive(Clone, Debug)]
pub struct Job {
    pub id: u64,
    pub priority: u8,
    pub state: JobState,
}
"#,
            ),
            (
                "src/queue.rs",
                r#"use crate::job::Job;

pub struct ReadyQueue {
    items: Vec<Job>,
}

impl ReadyQueue {
    pub fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub fn push(&mut self, job: Job) {
        self.items.push(job);
    }

    pub fn pop_highest(&mut self) -> Option<Job> {
        if self.items.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        for i in 1..self.items.len() {
            let a = &self.items[i];
            let b = &self.items[best_idx];
            if a.priority < b.priority || (a.priority == b.priority && a.id < b.id) {
                best_idx = i;
            }
        }
        Some(self.items.remove(best_idx))
    }
}
"#,
            ),
            (
                "src/fsm.rs",
                r#"use crate::job::{Job, JobState};

pub fn transition(job: &mut Job, next: JobState) -> Result<(), &'static str> {
    let ok = matches!(
        (job.state, next),
        (JobState::Pending, JobState::Running)
            | (JobState::Running, JobState::Completed)
            | (JobState::Running, JobState::Failed)
            | (JobState::Completed, JobState::Running)
    );
    if !ok {
        return Err("invalid transition");
    }
    job.state = next;
    Ok(())
}
"#,
            ),
            (
                "src/lib.rs",
                "pub mod fsm;\npub mod job;\npub mod queue;\n",
            ),
            (
                "tests/heldout.rs",
                r#"use sched_fsm_heldout::fsm::transition;
use sched_fsm_heldout::job::{Job, JobState};
use sched_fsm_heldout::queue::ReadyQueue;

#[test]
fn highest_priority_dequeues_first_with_id_tiebreak() {
    let mut q = ReadyQueue::new();
    q.push(Job { id: 3, priority: 5, state: JobState::Pending });
    q.push(Job { id: 1, priority: 9, state: JobState::Pending });
    q.push(Job { id: 2, priority: 9, state: JobState::Pending });
    assert_eq!(q.pop_highest().unwrap().id, 1);
    assert_eq!(q.pop_highest().unwrap().id, 2);
    assert_eq!(q.pop_highest().unwrap().id, 3);
}

#[test]
fn completed_job_cannot_reenter_running() {
    let mut j = Job { id: 10, priority: 1, state: JobState::Pending };
    assert!(transition(&mut j, JobState::Running).is_ok());
    assert!(transition(&mut j, JobState::Completed).is_ok());
    assert_eq!(transition(&mut j, JobState::Running), Err("invalid transition"));
    assert_eq!(j.state, JobState::Completed);
}
"#,
            ),
        ],
    )?;
    Ok(V23HeldOutTask {
        id: "task-scheduler",
        workspace: dir,
        immutable_paths: default_imm(),
        extra_cargo_args: vec![],
        task_prompt: GENERIC_TASK_PROMPT,
    })
}

pub fn prepare_all_six_v23_tasks() -> Result<Vec<V23HeldOutTask>, String> {
    Ok(vec![
        prepare_fieldsmith_canary_task()?,
        prepare_rf_link_task()?,
        prepare_fem_stiffness_task()?,
        prepare_crc_framing_task()?,
        prepare_thermal_solver_task()?,
        prepare_scheduler_task()?,
    ])
}
