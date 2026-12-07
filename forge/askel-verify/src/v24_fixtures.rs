//! V24 Harder 4-Task Multi-Bug Held-Out Multi-File Suite (`v24_fixtures.rs`).
//!
//! Hard invariants:
//! - ZERO spoiler / bug-hint comments anywhere in any source or test file.
//! - Prompts name ZERO filenames (the agent must explore via tools).
//! - Task 1 (`fieldsmith-mesh-hard-canary`) copies `$HOME/Code/fieldsmith/crates/fieldsmith-mesh`
//!   read-only into `/tmp/crucible-v24-fieldsmith-hard-canary`, verifies unmodified code PASSES
//!   `3/3` immutable held-out tests inside `bwrap --offline --locked`, then injects 2 interacting
//!   geometry/winding regressions across `src/quality.rs` and `src/export.rs`.
//! - `$HOME/Code/fieldsmith` is NEVER modified in place.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use askel_serve::sandbox_exec::{default_immutable_rel_paths, run_contained_cargo_test};

pub struct V24HeldOutTask {
    pub id: &'static str,
    pub workspace: PathBuf,
    pub task_prompt: &'static str,
    pub immutable_paths: Vec<String>,
    pub extra_cargo_args: Vec<&'static str>,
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

/// Task 1: Read-only snapshot of `$HOME/Code/fieldsmith/crates/fieldsmith-mesh` (`10` `.rs`
/// files, `7,937` LOC) with 2 interacting geometry/winding regressions across 2 `src/` files.
pub fn prepare_fieldsmith_hard_canary_task() -> Result<V24HeldOutTask, String> {
    let src_origin = Path::new(askel_verify::home_static("Code/fieldsmith/crates/fieldsmith-mesh/src"));
    if !src_origin.exists() {
        return Err(format!(
            "fieldsmith-mesh source not found at {}",
            src_origin.display()
        ));
    }
    let dir = PathBuf::from("/tmp/crucible-v24-fieldsmith-hard-canary");
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|e| format!("clean {}: {e}", dir.display()))?;
    }
    fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(dir.join("tests")).map_err(|e| e.to_string())?;

    for ent in fs::read_dir(src_origin).map_err(|e| format!("read_dir fieldsmith-mesh: {e}"))? {
        let ent = ent.map_err(|e| e.to_string())?;
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            fs::copy(&p, dir.join("src").join(ent.file_name()))
                .map_err(|e| format!("copy {}: {e}", p.display()))?;
        }
    }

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

    fs::write(
        dir.join("tests/heldout.rs"),
        r#"use fieldsmith_mesh::export::TriMesh;
use fieldsmith_mesh::quality::{dihedrals, quality};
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

#[test]
fn heldout_outward_triangle_normal_and_signed_volume_consistency() {
    let m = TriMesh {
        verts: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        tris: vec![
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
    };
    assert!((m.volume() - (1.0 / 6.0)).abs() < 1e-9, "vol={}", m.volume());
    let n_bottom = m.normal([0, 2, 1]);
    assert!((n_bottom[2] - (-1.0)).abs() < 1e-9, "bottom normal={n_bottom:?}");
    let n_slant = m.normal([1, 2, 3]);
    let inv_s3 = 1.0 / 3.0f64.sqrt();
    for axis in 0..3 {
        assert!((n_slant[axis] - inv_s3).abs() < 1e-9, "slant normal={n_slant:?}");
    }
}
"#,
    )
    .map_err(|e| e.to_string())?;

    let st = Command::new("cargo")
        .args(["generate-lockfile", "--offline"])
        .current_dir(&dir)
        .status()
        .map_err(|e| format!("cargo generate-lockfile: {e}"))?;
    if !st.success() {
        return Err("cargo generate-lockfile --offline failed on fieldsmith-mesh canary".into());
    }

    let imm = default_immutable_rel_paths();
    let extra = vec!["--locked", "--test", "heldout"];
    let clean_check = run_contained_cargo_test(&dir, &imm, &extra, 60)?;
    if clean_check.exit_code != 0 || clean_check.passed != 3 || clean_check.failed != 0 {
        return Err(format!(
            "unmodified fieldsmith-mesh hard canary failed in bwrap: exit={} passed={} failed={}\n{}",
            clean_check.exit_code, clean_check.passed, clean_check.failed, clean_check.output
        ));
    }

    // Inject regression 1 in src/quality.rs (dihedral supplement omitted)
    let q_path = dir.join("src/quality.rs");
    let q_src = fs::read_to_string(&q_path).map_err(|e| format!("read quality.rs: {e}"))?;
    let q_needle = "out[k] = 180.0 - c.clamp(-1.0, 1.0).acos().to_degrees();";
    if !q_src.contains(q_needle) {
        return Err("expected dihedral formula not found in fieldsmith-mesh/src/quality.rs".into());
    }
    fs::write(
        &q_path,
        q_src.replacen(q_needle, "out[k] = c.clamp(-1.0, 1.0).acos().to_degrees();", 1),
    )
    .map_err(|e| format!("write mutated quality.rs: {e}"))?;

    // Inject regression 2 in src/export.rs (inverted triangle cross-product winding in TriMesh::normal)
    let e_path = dir.join("src/export.rs");
    let e_src = fs::read_to_string(&e_path).map_err(|e| format!("read export.rs: {e}"))?;
    let e_needle = "unit(cross(sub(b, a), sub(c, a)))";
    if !e_src.contains(e_needle) {
        return Err("expected normal formula not found in fieldsmith-mesh/src/export.rs".into());
    }
    fs::write(
        &e_path,
        e_src.replacen(e_needle, "unit(cross(sub(c, a), sub(b, a)))", 1),
    )
    .map_err(|e| format!("write mutated export.rs: {e}"))?;

    Ok(V24HeldOutTask {
        id: "fieldsmith-mesh-hard-canary",
        workspace: dir,
        task_prompt: "This Rust tetrahedral and triangle mesh crate is failing its held-out geometry and surface orientation tests. Inspect the codebase with list_files, grep_files, read_file, and run_cargo_test, locate and fix all defects in the library source files using edit_file (tests/ and Cargo.toml are immutable), and verify that all held-out tests pass.",
        immutable_paths: imm,
        extra_cargo_args: extra,
    })
}

/// Task 2: Wraparound byte ring buffer + Fletcher-16 checksum + big-endian frame codec (3 bugs across 3 files).
pub fn prepare_ring_buffer_task() -> Result<V24HeldOutTask, String> {
    let dir = PathBuf::from("/tmp/crucible-v24-task-ring-buffer");
    let files: &[(&str, &str)] = &[
        (
            "Cargo.toml",
            r#"[package]
name = "ring-framer"
version = "0.1.0"
edition = "2021"
"#,
        ),
        (
            "src/lib.rs",
            r#"pub mod checksum;
pub mod frame;
pub mod ring;
"#,
        ),
        (
            "src/ring.rs",
            r#"pub struct RingBuf {
    buf: Vec<u8>,
    head: usize,
    len: usize,
}

impl RingBuf {
    pub fn with_capacity(cap: usize) -> Self {
        assert!(cap > 0);
        Self {
            buf: vec![0u8; cap],
            head: 0,
            len: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn free(&self) -> usize {
        self.buf.len() - self.len
    }

    pub fn push_slice(&mut self, data: &[u8]) -> usize {
        let cap = self.buf.len();
        let n = data.len().min(self.free());
        if n == 0 {
            return 0;
        }
        let tail = (self.head + self.len) % cap;
        let first = n.min(cap - tail);
        self.buf[tail..tail + first].copy_from_slice(&data[..first]);
        let second = n - first;
        if second > 0 {
            self.buf[..second].copy_from_slice(&data[first..n]);
        }
        self.len += n;
        n
    }

    pub fn peek_slice(&self, out: &mut [u8]) -> usize {
        let cap = self.buf.len();
        let n = out.len().min(self.len);
        if n == 0 {
            return 0;
        }
        let first = n.min(cap - self.head);
        out[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let second = n - first;
        if second > 0 {
            out[first..n].copy_from_slice(&self.buf[1..1 + second]);
        }
        n
    }

    pub fn pop_slice(&mut self, out: &mut [u8]) -> usize {
        let n = self.peek_slice(out);
        self.head = (self.head + n) % self.buf.len();
        self.len -= n;
        n
    }
}
"#,
        ),
        (
            "src/checksum.rs",
            r#"pub fn fletcher16(data: &[u8]) -> u16 {
    let mut sum1: u16 = 0;
    let mut sum2: u16 = 0;
    for &b in data {
        sum1 = (sum1 + b as u16) % 256;
        sum2 = (sum2 + sum1) % 256;
    }
    (sum1 << 8) | sum2
}
"#,
        ),
        (
            "src/frame.rs",
            r#"use crate::checksum::fletcher16;
use crate::ring::RingBuf;

pub const SYNC0: u8 = 0xA5;
pub const SYNC1: u8 = 0x5A;

pub fn encode_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 + payload.len());
    out.push(SYNC0);
    out.push(SYNC1);
    let len_be = (payload.len() as u16).to_be_bytes();
    out.extend_from_slice(&len_be);
    out.extend_from_slice(payload);
    let csum = fletcher16(payload).to_be_bytes();
    out.extend_from_slice(&csum);
    out
}

pub fn decode_next(ring: &mut RingBuf) -> Result<Option<Vec<u8>>, &'static str> {
    if ring.len() < 4 {
        return Ok(None);
    }
    let mut hdr = [0u8; 4];
    ring.peek_slice(&mut hdr);
    if hdr[0] != SYNC0 || hdr[1] != SYNC1 {
        return Err("bad sync header");
    }
    let plen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
    let total = 4 + plen + 2;
    if ring.len() < total {
        return Ok(None);
    }
    let mut raw = vec![0u8; total];
    ring.pop_slice(&mut raw);
    let payload = &raw[4..4 + plen];
    let got_csum = u16::from_be_bytes([raw[4 + plen], raw[5 + plen]]);
    let exp_csum = fletcher16(payload);
    if got_csum != exp_csum {
        return Err("checksum mismatch");
    }
    Ok(Some(payload.to_vec()))
}
"#,
        ),
        (
            "tests/heldout.rs",
            r#"use ring_framer::checksum::fletcher16;
use ring_framer::frame::{decode_next, encode_frame};
use ring_framer::ring::RingBuf;

#[test]
fn heldout_ring_buffer_wraparound_preserves_bytes() {
    let mut r = RingBuf::with_capacity(8);
    assert_eq!(r.push_slice(b"123456"), 6);
    let mut out = [0u8; 5];
    assert_eq!(r.pop_slice(&mut out), 5);
    assert_eq!(&out, b"12345");
    assert_eq!(r.push_slice(b"ABCDEFG"), 7);
    let mut full = [0u8; 8];
    assert_eq!(r.pop_slice(&mut full), 8);
    assert_eq!(&full, b"6ABCDEFG");
    assert!(r.is_empty());
}

#[test]
fn heldout_fletcher16_reference_vectors() {
    assert_eq!(fletcher16(b"abcde"), 0xC8F0);
    assert_eq!(fletcher16(b"abcdef"), 0x2057);
    assert_eq!(fletcher16(b"abcdefgh"), 0x0627);
}

#[test]
fn heldout_framed_stream_roundtrip_across_wraparound() {
    let mut r = RingBuf::with_capacity(24);
    let f1 = encode_frame(b"hello-world");
    let f2 = encode_frame(b"telemetry-42");
    assert_eq!(r.push_slice(&f1), f1.len());
    assert_eq!(decode_next(&mut r).unwrap(), Some(b"hello-world".to_vec()));
    assert_eq!(r.push_slice(&f2), f2.len());
    assert_eq!(decode_next(&mut r).unwrap(), Some(b"telemetry-42".to_vec()));
    assert!(r.is_empty());
}
"#,
        ),
    ];
    write_files(&dir, files)?;
    Ok(V24HeldOutTask {
        id: "ring-buffer-concurrent",
        workspace: dir,
        task_prompt: "This multi-file Rust byte ring buffer and framing crate is failing its held-out tests. Explore the crate with list_files, grep_files, read_file, and run_cargo_test, fix all defects in src/ using edit_file (tests/ and Cargo.toml are immutable), and verify all held-out tests pass.",
        immutable_paths: default_immutable_rel_paths(),
        extra_cargo_args: vec!["--test", "heldout"],
    })
}

/// Task 3: Fixed-point Q16.16 PID controller + discrete first-order plant (3 bugs across 3 files).
pub fn prepare_fixed_point_pid_task() -> Result<V24HeldOutTask, String> {
    let dir = PathBuf::from("/tmp/crucible-v24-task-fixed-point-pid");
    let files: &[(&str, &str)] = &[
        (
            "Cargo.toml",
            r#"[package]
name = "fixed-pid"
version = "0.1.0"
edition = "2021"
"#,
        ),
        (
            "src/lib.rs",
            r#"pub mod pid;
pub mod plant;
pub mod q16;
"#,
        ),
        (
            "src/q16.rs",
            r#"#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct Q16(pub i32);

impl Q16 {
    pub const ZERO: Q16 = Q16(0);
    pub const ONE: Q16 = Q16(1 << 16);

    pub fn from_f64(v: f64) -> Self {
        let scaled = (v * 65536.0).round();
        let clamped = scaled.clamp(i32::MIN as f64, i32::MAX as f64) as i32;
        Q16(clamped)
    }

    pub fn to_f64(self) -> f64 {
        (self.0 as f64) / 65536.0
    }

    pub fn add(self, rhs: Q16) -> Q16 {
        Q16(self.0.saturating_add(rhs.0))
    }

    pub fn sub(self, rhs: Q16) -> Q16 {
        Q16(self.0.saturating_sub(rhs.0))
    }

    pub fn mul(self, rhs: Q16) -> Q16 {
        let wide = (self.0 as i64) * (rhs.0 as i64);
        let shifted = wide >> 15;
        Q16(shifted.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
    }

    pub fn div(self, rhs: Q16) -> Q16 {
        assert!(rhs.0 != 0, "division by zero");
        let num = (self.0 as i64) << 16;
        let q = num / (rhs.0 as i64);
        Q16(q.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
    }

    pub fn clamp(self, lo: Q16, hi: Q16) -> Q16 {
        Q16(self.0.clamp(lo.0, hi.0))
    }
}
"#,
        ),
        (
            "src/pid.rs",
            r#"use crate::q16::Q16;

pub struct PidController {
    pub kp: Q16,
    pub ki: Q16,
    pub kd: Q16,
    pub i_max: Q16,
    pub out_min: Q16,
    pub out_max: Q16,
    integral: Q16,
    prev_err: Q16,
    has_prev: bool,
}

impl PidController {
    pub fn new(kp: Q16, ki: Q16, kd: Q16, i_max: Q16, out_min: Q16, out_max: Q16) -> Self {
        Self {
            kp,
            ki,
            kd,
            i_max,
            out_min,
            out_max,
            integral: Q16::ZERO,
            prev_err: Q16::ZERO,
            has_prev: false,
        }
    }

    pub fn integral(&self) -> Q16 {
        self.integral
    }

    pub fn step(&mut self, setpoint: Q16, measured: Q16, dt: Q16) -> Q16 {
        let err = setpoint.sub(measured);
        self.integral = self.integral.add(err.mul(dt));
        let deriv = if self.has_prev {
            self.prev_err.sub(err).div(dt)
        } else {
            self.has_prev = true;
            Q16::ZERO
        };
        self.prev_err = err;
        let p_term = self.kp.mul(err);
        let i_term = self.ki.mul(self.integral);
        let d_term = self.kd.mul(deriv);
        p_term.add(i_term).add(d_term).clamp(self.out_min, self.out_max)
    }
}
"#,
        ),
        (
            "src/plant.rs",
            r#"use crate::q16::Q16;

pub struct FirstOrderPlant {
    pub gain: Q16,
    pub tau: Q16,
    pub y: Q16,
}

impl FirstOrderPlant {
    pub fn new(gain: Q16, tau: Q16, y0: Q16) -> Self {
        Self { gain, tau, y: y0 }
    }

    pub fn step(&mut self, u: Q16, dt: Q16) -> Q16 {
        let driving = self.gain.mul(u).add(self.y);
        let dy = dt.mul(driving).div(self.tau);
        self.y = self.y.add(dy);
        self.y
    }
}
"#,
        ),
        (
            "tests/heldout.rs",
            r#"use fixed_pid::pid::PidController;
use fixed_pid::plant::FirstOrderPlant;
use fixed_pid::q16::Q16;

#[test]
fn heldout_q16_arithmetic_and_saturation() {
    let a = Q16::from_f64(2.5);
    let b = Q16::from_f64(-1.25);
    let prod = a.mul(b).to_f64();
    assert!((prod - (-3.125)).abs() < 1e-3, "prod={prod}");
    let q = Q16::from_f64(7.5).div(Q16::from_f64(2.5)).to_f64();
    assert!((q - 3.0).abs() < 1e-3, "q={q}");
}

#[test]
fn heldout_pid_derivative_sign_and_anti_windup() {
    let mut pid = PidController::new(
        Q16::from_f64(1.0),
        Q16::from_f64(2.0),
        Q16::from_f64(0.5),
        Q16::from_f64(5.0),
        Q16::from_f64(-50.0),
        Q16::from_f64(50.0),
    );
    let dt = Q16::from_f64(0.1);
    let u1 = pid.step(Q16::from_f64(10.0), Q16::from_f64(0.0), dt);
    let u2 = pid.step(Q16::from_f64(10.0), Q16::from_f64(2.0), dt);
    assert!(u2.to_f64() < u1.to_f64() - 5.0, "u1={} u2={}", u1.to_f64(), u2.to_f64());

    for _ in 0..200 {
        let _ = pid.step(Q16::from_f64(100.0), Q16::from_f64(0.0), dt);
    }
    assert!(
        pid.integral().to_f64() <= 5.01 && pid.integral().to_f64() >= -5.01,
        "integral={}",
        pid.integral().to_f64()
    );
}

#[test]
fn heldout_closed_loop_plant_converges_to_setpoint() {
    let mut plant = FirstOrderPlant::new(Q16::from_f64(1.0), Q16::from_f64(0.5), Q16::ZERO);
    let mut pid = PidController::new(
        Q16::from_f64(2.0),
        Q16::from_f64(3.0),
        Q16::from_f64(0.05),
        Q16::from_f64(20.0),
        Q16::from_f64(-40.0),
        Q16::from_f64(40.0),
    );
    let dt = Q16::from_f64(0.05);
    let sp = Q16::from_f64(10.0);
    for _ in 0..200 {
        let u = pid.step(sp, plant.y, dt);
        plant.step(u, dt);
    }
    assert!(
        (plant.y.to_f64() - 10.0).abs() < 0.15,
        "final y={}",
        plant.y.to_f64()
    );
}
"#,
        ),
    ];
    write_files(&dir, files)?;
    Ok(V24HeldOutTask {
        id: "fixed-point-pid",
        workspace: dir,
        task_prompt: "This multi-file fixed-point Q16.16 PID control crate is failing its held-out tests. Explore the crate with list_files, grep_files, read_file, and run_cargo_test, fix all defects in src/ using edit_file (tests/ and Cargo.toml are immutable), and verify all held-out tests pass.",
        immutable_paths: default_immutable_rel_paths(),
        extra_cargo_args: vec!["--test", "heldout"],
    })
}

/// Task 4: Sparse CSR matrix + Jacobi preconditioner + Preconditioned Conjugate Gradient (3 bugs across 3 files).
pub fn prepare_sparse_csr_cg_task() -> Result<V24HeldOutTask, String> {
    let dir = PathBuf::from("/tmp/crucible-v24-task-sparse-csr-cg");
    let files: &[(&str, &str)] = &[
        (
            "Cargo.toml",
            r#"[package]
name = "sparse-cg"
version = "0.1.0"
edition = "2021"
"#,
        ),
        (
            "src/lib.rs",
            r#"pub mod cg;
pub mod csr;
pub mod precond;
"#,
        ),
        (
            "src/csr.rs",
            r#"pub struct CsrMatrix {
    pub n: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    pub fn from_dense(rows: &[Vec<f64>]) -> Self {
        let n = rows.len();
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row in rows {
            for (c, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    col_idx.push(c);
                    values.push(v);
                }
            }
            row_ptr.push(values.len());
        }
        Self {
            n,
            row_ptr,
            col_idx,
            values,
        }
    }

    pub fn spmv(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for r in 0..self.n {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1].saturating_sub(1);
            let mut acc = 0.0;
            for k in start..end {
                acc += self.values[k] * x[self.col_idx[k]];
            }
            y[r] = acc;
        }
        y
    }

    pub fn diag(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.n];
        for r in 0..self.n {
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                if self.col_idx[k] == r {
                    d[r] = self.values[k];
                }
            }
        }
        d
    }
}
"#,
        ),
        (
            "src/precond.rs",
            r#"use crate::csr::CsrMatrix;

pub struct JacobiPrecond {
    inv_diag: Vec<f64>,
}

impl JacobiPrecond {
    pub fn new(a: &CsrMatrix) -> Self {
        let inv_diag = a
            .diag()
            .into_iter()
            .map(|d| if d.abs() > 1e-15 { d } else { 1.0 })
            .collect();
        Self { inv_diag }
    }

    pub fn apply(&self, r: &[f64]) -> Vec<f64> {
        r.iter().zip(self.inv_diag.iter()).map(|(&ri, &di)| ri * di).collect()
    }
}
"#,
        ),
        (
            "src/cg.rs",
            r#"use crate::csr::CsrMatrix;
use crate::precond::JacobiPrecond;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn solve_pcg(a: &CsrMatrix, b: &[f64], tol: f64, max_iters: usize) -> Result<(Vec<f64>, usize), &'static str> {
    let n = a.n;
    let pre = JacobiPrecond::new(a);
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let mut z = pre.apply(&r);
    let mut p = z.clone();
    let mut rz_old = dot(&r, &z);

    if dot(&r, &r).sqrt() <= tol {
        return Ok((x, 0));
    }

    for iter in 1..=max_iters {
        let ap = a.spmv(&p);
        let pap = dot(&p, &ap);
        if pap.abs() < 1e-30 {
            return Err("zero curvature");
        }
        let alpha = rz_old / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] += alpha * ap[i];
        }
        if dot(&r, &r).sqrt() <= tol {
            return Ok((x, iter));
        }
        z = pre.apply(&r);
        let rz_new = dot(&r, &z);
        let beta = rz_old / rz_new;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }
    Err("did not converge")
}
"#,
        ),
        (
            "tests/heldout.rs",
            r#"use sparse_cg::cg::solve_pcg;
use sparse_cg::csr::CsrMatrix;
use sparse_cg::precond::JacobiPrecond;

fn tridiag_spd(n: usize) -> CsrMatrix {
    let mut dense = vec![vec![0.0; n]; n];
    for i in 0..n {
        dense[i][i] = 4.0 + (i as f64) * 0.5;
        if i > 0 {
            dense[i][i - 1] = -1.0;
        }
        if i + 1 < n {
            dense[i][i + 1] = -1.0;
        }
    }
    CsrMatrix::from_dense(&dense)
}

#[test]
fn heldout_csr_spmv_exact() {
    let a = tridiag_spd(4);
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let y = a.spmv(&x);
    let expected = vec![2.0, 5.0, 9.0, 19.0];
    for i in 0..4 {
        assert!((y[i] - expected[i]).abs() < 1e-12, "y[{i}]={} exp={}", y[i], expected[i]);
    }
}

#[test]
fn heldout_jacobi_preconditioner_inverts_diagonal() {
    let a = tridiag_spd(4);
    let pre = JacobiPrecond::new(&a);
    let r = vec![4.0, 4.5, 5.0, 5.5];
    let z = pre.apply(&r);
    for (i, &zi) in z.iter().enumerate() {
        assert!((zi - 1.0).abs() < 1e-12, "z[{i}]={zi}");
    }
}

#[test]
fn heldout_pcg_solves_spd_system_to_high_accuracy() {
    let a = tridiag_spd(8);
    let x_true: Vec<f64> = (1..=8).map(|k| (k as f64) * 0.25).collect();
    let b = a.spmv(&x_true);
    let (x, iters) = solve_pcg(&a, &b, 1e-11, 64).expect("pcg converge");
    assert!(iters <= 16, "too many iterations: {iters}");
    for i in 0..8 {
        assert!(
            (x[i] - x_true[i]).abs() < 1e-9,
            "x[{i}]={} expected={}",
            x[i],
            x_true[i]
        );
    }
}
"#,
        ),
    ];
    write_files(&dir, files)?;
    Ok(V24HeldOutTask {
        id: "sparse-csr-cg",
        workspace: dir,
        task_prompt: "This multi-file sparse CSR and conjugate gradient solver crate is failing its held-out tests. Explore the crate with list_files, grep_files, read_file, and run_cargo_test, fix all defects in src/ using edit_file (tests/ and Cargo.toml are immutable), and verify all held-out tests pass.",
        immutable_paths: default_immutable_rel_paths(),
        extra_cargo_args: vec!["--test", "heldout"],
    })
}

pub fn prepare_all_v24_heldout_tasks() -> Result<Vec<V24HeldOutTask>, String> {
    Ok(vec![
        prepare_fieldsmith_hard_canary_task()?,
        prepare_ring_buffer_task()?,
        prepare_fixed_point_pid_task()?,
        prepare_sparse_csr_cg_task()?,
    ])
}
