//! Crucible V31 Canonical Verification Harness (`crucible-v31-verify`).
//!
//! Verifies live bare-metal `0000:49:00.0` (`vfio-pci`, zero `libcuda`) execution
//! of 6 production `sm_120` kernels parsed directly from unmodified `target/qwen4_sm120.cubin`
//! plus hardware Copy-Engine (`0xCAB5`) VRAM-to-VRAM CoW SSM state fork & rollback:
//!
//! 1. Pre-flight PCIe AER, USB4, display (`0000:79:00.0` `amdgpu`), and VRAM (`0 MiB`) audit.
//! 2. 3x consecutive unprivileged live bare-metal runs via `crucible-host kvm-run`
//!    (`--require-gsp --require-v6 --require-v7 --require-v31 --json`), verifying
//!    100% deterministic `FNV-1a-64` repeatability and `< 1 s` VFIO teardown.
//! 3. Bit-exact Plane C (`0000:01:00.0`, `CUDA_VISIBLE_DEVICES=0`, isolated child process)
//!    parity check on all 6 production kernels + `gdn_recurrence_sm120` step 2 + CoW SSM
//!    parent/branch state hashes using identical `crucible_gb202::stage_d` input generators.
//! 4. Post-run AER delta (`0/0/0`), USB4 stability, and `0 MiB` VRAM post-exit audit.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

use crucible_engine::cuda_driver::CudaContext;
use crucible_gb202::stage_b::fnv1a64;
use crucible_gb202::stage_d::{
    f32_slice_as_bytes, fill_gdn_init_state, fill_gdn_step_inputs, fill_gemv_q4_k_weights,
    fill_gemv_q6_k_weights, fill_gemv_q8_0_weights, fill_gemv_x, fill_rmsnorm_inputs,
    fill_swiglu_inputs, GDN_EPS, GDN_HEAD_DIM, GDN_K_HEADS, GDN_Q_ELEMS, GDN_SSM_BYTES,
    GDN_SSM_ELEMS, GDN_V_ELEMS, GDN_V_HEADS, GEMV_COLS, GEMV_Q4K_BYTES, GEMV_Q6K_BYTES,
    GEMV_Q80_BYTES, GEMV_ROWS, RMSNORM_EPS, RMSNORM_N, SWIGLU_N,
};
use serde_json::{json, Value};

const TARGET_VFIO_BDF: &str = "0000:49:00.0";
const KERNEL_ELF: &str = "crucible/kernel/target/x86_64-unknown-none/release/crucible-kernel";
const CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
const FW_BUNDLE_PATH: &str = ".cache/gb202-fw-bundle.bin";
const HOST_BIN: &str = "target/release/crucible-host";

fn read_sysfs_driver(bdf: &str) -> String {
    let link = format!("/sys/bus/pci/devices/{bdf}/driver");
    fs::read_link(&link)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "none".to_string())
}

fn read_aer_total(bdf: &str, file: &str) -> Result<u64, String> {
    let path = format!("/sys/bus/pci/devices/{bdf}/{file}");
    let text = fs::read_to_string(&path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let mut sum = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(k) = parts.next() else { continue };
        let Some(v) = parts.next() else { continue };
        if k.starts_with("TOTAL_") {
            return v
                .parse::<u64>()
                .map_err(|e| format!("bad AER total in {path}: {e}"));
        }
        if let Ok(n) = v.parse::<u64>() {
            sum = sum.saturating_add(n);
        }
    }
    Ok(sum)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AerSnapshot {
    correctable: u64,
    nonfatal: u64,
    fatal: u64,
}

fn snapshot_aer(bdf: &str) -> Result<AerSnapshot, String> {
    Ok(AerSnapshot {
        correctable: read_aer_total(bdf, "aer_dev_correctable")?,
        nonfatal: read_aer_total(bdf, "aer_dev_nonfatal")?,
        fatal: read_aer_total(bdf, "aer_dev_fatal")?,
    })
}

fn list_usb4_devices() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir("/sys/bus/thunderbolt/devices") {
        for ent in rd.flatten() {
            out.push(ent.file_name().to_string_lossy().into_owned());
        }
    }
    out.sort();
    out
}

fn query_nvidia_vram_mib() -> Result<BTreeMap<String, u64>, String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("failed to run nvidia-smi: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "nvidia-smi failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let mut map = BTreeMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let mut parts = line.split(',');
        let Some(bdf) = parts.next() else { continue };
        let Some(mib) = parts.next() else { continue };
        let norm_bdf = bdf.trim().trim_start_matches("0000").to_ascii_lowercase();
        let val = mib.trim().parse::<u64>().unwrap_or(u64::MAX);
        map.insert(norm_bdf, val);
    }
    Ok(map)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let out = Command::new("sha256sum")
        .arg(path)
        .output()
        .map_err(|e| format!("sha256sum {} failed: {e}", path.display()))?;
    if !out.status.success() {
        return Err(format!(
            "sha256sum {} failed: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let s = String::from_utf8_lossy(&out.stdout);
    Ok(s.split_whitespace().next().unwrap_or("").to_string())
}

fn run_plane_c_worker() -> Result<(), String> {
    let cubin = fs::read(CUBIN_PATH)
        .map_err(|e| format!("failed to read {CUBIN_PATH}: {e}"))?;
    let ctx = CudaContext::init_device(0, "01:00.0")?;
    let module = ctx.load_cubin(&cubin)?;

    let f_rms = module.get_fn("rmsnorm_sm120")?;
    let f_q4k = module.get_fn("gemv_q4_k_sm120")?;
    let f_q6k = module.get_fn("gemv_q6_k_sm120")?;
    let f_q80 = module.get_fn("gemv_q8_0_sm120")?;
    let f_swi = module.get_fn("swiglu_mul_sm120")?;
    let f_gdn = module.get_fn("gdn_recurrence_sm120")?;

    // 1. rmsnorm_sm120
    let mut rms_x = vec![0.0f32; RMSNORM_N];
    let mut rms_w = vec![0.0f32; RMSNORM_N];
    fill_rmsnorm_inputs(&mut rms_x, &mut rms_w);
    let d_rms_x = ctx.upload_f32(&rms_x)?;
    let d_rms_w = ctx.upload_f32(&rms_w)?;
    let d_rms_out = ctx.alloc_zeroed(RMSNORM_N * 4)?;
    let mut p_x = d_rms_x.ptr;
    let mut p_w = d_rms_w.ptr;
    let mut p_out = d_rms_out.ptr;
    let mut p_n = RMSNORM_N as i32;
    let mut p_eps = RMSNORM_EPS;
    let mut rms_args: [*mut c_void; 5] = [
        &mut p_x as *mut _ as *mut c_void,
        &mut p_w as *mut _ as *mut c_void,
        &mut p_out as *mut _ as *mut c_void,
        &mut p_n as *mut _ as *mut c_void,
        &mut p_eps as *mut _ as *mut c_void,
    ];
    ctx.launch_on(std::ptr::null_mut(), f_rms, [1, 1, 1], [256, 1, 1], 0, &mut rms_args)?;
    ctx.stream_sync(std::ptr::null_mut())?;
    let mut rms_out = vec![0.0f32; RMSNORM_N];
    ctx.copy_dtoh_sync(&mut rms_out, d_rms_out.ptr)?;
    let rmsnorm_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&rms_out)));

    // Shared GEMV x
    let mut gemv_x = vec![0.0f32; GEMV_COLS];
    fill_gemv_x(&mut gemv_x);
    let d_gemv_x = ctx.upload_f32(&gemv_x)?;
    let d_gemv_out = ctx.alloc_zeroed(GEMV_ROWS * 4)?;

    // 2. gemv_q4_k_sm120
    let mut w_q4k = vec![0u8; GEMV_Q4K_BYTES];
    fill_gemv_q4_k_weights(&mut w_q4k);
    let d_w_q4k = ctx.upload_bytes(&w_q4k)?;
    let mut pw = d_w_q4k.ptr;
    let mut px = d_gemv_x.ptr;
    let mut po = d_gemv_out.ptr;
    let mut pr = GEMV_ROWS as i32;
    let mut pc = GEMV_COLS as i32;
    let mut q4k_args: [*mut c_void; 5] = [
        &mut pw as *mut _ as *mut c_void,
        &mut px as *mut _ as *mut c_void,
        &mut po as *mut _ as *mut c_void,
        &mut pr as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
    ];
    ctx.launch_on(
        std::ptr::null_mut(),
        f_q4k,
        [(GEMV_ROWS / 4) as u32, 1, 1],
        [128, 1, 1],
        0,
        &mut q4k_args,
    )?;
    ctx.stream_sync(std::ptr::null_mut())?;
    let mut out_q4k = vec![0.0f32; GEMV_ROWS];
    ctx.copy_dtoh_sync(&mut out_q4k, d_gemv_out.ptr)?;
    let gemv_q4_k_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&out_q4k)));

    // 3. gemv_q6_k_sm120
    let mut w_q6k = vec![0u8; GEMV_Q6K_BYTES];
    fill_gemv_q6_k_weights(&mut w_q6k);
    let d_w_q6k = ctx.upload_bytes(&w_q6k)?;
    let mut pw6 = d_w_q6k.ptr;
    let mut q6k_args: [*mut c_void; 5] = [
        &mut pw6 as *mut _ as *mut c_void,
        &mut px as *mut _ as *mut c_void,
        &mut po as *mut _ as *mut c_void,
        &mut pr as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
    ];
    ctx.launch_on(
        std::ptr::null_mut(),
        f_q6k,
        [(GEMV_ROWS / 4) as u32, 1, 1],
        [128, 1, 1],
        0,
        &mut q6k_args,
    )?;
    ctx.stream_sync(std::ptr::null_mut())?;
    let mut out_q6k = vec![0.0f32; GEMV_ROWS];
    ctx.copy_dtoh_sync(&mut out_q6k, d_gemv_out.ptr)?;
    let gemv_q6_k_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&out_q6k)));

    // 4. gemv_q8_0_sm120
    let mut w_q80 = vec![0u8; GEMV_Q80_BYTES];
    let mut b_q80 = vec![0.0f32; GEMV_ROWS];
    fill_gemv_q8_0_weights(&mut w_q80, &mut b_q80);
    let d_w_q80 = ctx.upload_bytes(&w_q80)?;
    let d_b_q80 = ctx.upload_f32(&b_q80)?;
    let mut pw8 = d_w_q80.ptr;
    let mut pb8 = d_b_q80.ptr;
    let mut q80_args: [*mut c_void; 6] = [
        &mut pw8 as *mut _ as *mut c_void,
        &mut px as *mut _ as *mut c_void,
        &mut pb8 as *mut _ as *mut c_void,
        &mut po as *mut _ as *mut c_void,
        &mut pr as *mut _ as *mut c_void,
        &mut pc as *mut _ as *mut c_void,
    ];
    ctx.launch_on(
        std::ptr::null_mut(),
        f_q80,
        [(GEMV_ROWS / 4) as u32, 1, 1],
        [128, 1, 1],
        0,
        &mut q80_args,
    )?;
    ctx.stream_sync(std::ptr::null_mut())?;
    let mut out_q80 = vec![0.0f32; GEMV_ROWS];
    ctx.copy_dtoh_sync(&mut out_q80, d_gemv_out.ptr)?;
    let gemv_q8_0_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&out_q80)));

    // 5. swiglu_mul_sm120
    let mut gate = vec![0.0f32; SWIGLU_N];
    let mut up = vec![0.0f32; SWIGLU_N];
    fill_swiglu_inputs(&mut gate, &mut up);
    let d_gate = ctx.upload_f32(&gate)?;
    let d_up = ctx.upload_f32(&up)?;
    let mut pg = d_gate.ptr;
    let mut pu = d_up.ptr;
    let mut p_sn = SWIGLU_N as i32;
    let mut swi_args: [*mut c_void; 3] = [
        &mut pg as *mut _ as *mut c_void,
        &mut pu as *mut _ as *mut c_void,
        &mut p_sn as *mut _ as *mut c_void,
    ];
    ctx.launch_on(
        std::ptr::null_mut(),
        f_swi,
        [(SWIGLU_N / 256) as u32, 1, 1],
        [256, 1, 1],
        0,
        &mut swi_args,
    )?;
    ctx.stream_sync(std::ptr::null_mut())?;
    let mut out_swi = vec![0.0f32; SWIGLU_N];
    ctx.copy_dtoh_sync(&mut out_swi, d_gate.ptr)?;
    let swiglu_mul_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&out_swi)));

    // 6. gdn_recurrence_sm120 Step 1 + VRAM-to-VRAM CoW Fork + Step 2 + Rollback
    let mut ssm = vec![0.0f32; GDN_SSM_ELEMS];
    let mut ssm_a = vec![0.0f32; GDN_V_HEADS];
    let mut dt_bias = vec![0.0f32; GDN_V_HEADS];
    let mut ssm_norm = vec![0.0f32; GDN_HEAD_DIM];
    fill_gdn_init_state(&mut ssm, &mut ssm_a, &mut dt_bias, &mut ssm_norm);

    let mut q = vec![0.0f32; GDN_Q_ELEMS];
    let mut k = vec![0.0f32; GDN_Q_ELEMS];
    let mut v = vec![0.0f32; GDN_V_ELEMS];
    let mut z = vec![0.0f32; GDN_V_ELEMS];
    let mut alpha = vec![0.0f32; GDN_V_HEADS];
    let mut beta = vec![0.0f32; GDN_V_HEADS];
    fill_gdn_step_inputs(1, &mut q, &mut k, &mut v, &mut z, &mut alpha, &mut beta);

    let d_ssm_parent = ctx.upload_f32(&ssm)?;
    let d_ssm_branch = ctx.alloc_zeroed(GDN_SSM_BYTES)?;
    let d_q = ctx.upload_f32(&q)?;
    let d_k = ctx.upload_f32(&k)?;
    let d_v = ctx.upload_f32(&v)?;
    let d_z = ctx.upload_f32(&z)?;
    let d_alpha = ctx.upload_f32(&alpha)?;
    let d_beta = ctx.upload_f32(&beta)?;
    let d_ssm_a = ctx.upload_f32(&ssm_a)?;
    let d_dt_bias = ctx.upload_f32(&dt_bias)?;
    let d_ssm_norm = ctx.upload_f32(&ssm_norm)?;
    let d_y_out = ctx.alloc_zeroed(GDN_V_ELEMS * 4)?;

    let mut p_ssm = d_ssm_parent.ptr;
    let mut p_q = d_q.ptr;
    let mut p_k = d_k.ptr;
    let mut p_v = d_v.ptr;
    let mut p_z = d_z.ptr;
    let mut p_al = d_alpha.ptr;
    let mut p_be = d_beta.ptr;
    let mut p_a = d_ssm_a.ptr;
    let mut p_dt = d_dt_bias.ptr;
    let mut p_nm = d_ssm_norm.ptr;
    let mut p_y = d_y_out.ptr;
    let mut p_kh = GDN_K_HEADS as i32;
    let mut p_geps = GDN_EPS;

    let mut gdn_args1: [*mut c_void; 13] = [
        &mut p_ssm as *mut _ as *mut c_void,
        &mut p_q as *mut _ as *mut c_void,
        &mut p_k as *mut _ as *mut c_void,
        &mut p_v as *mut _ as *mut c_void,
        &mut p_z as *mut _ as *mut c_void,
        &mut p_al as *mut _ as *mut c_void,
        &mut p_be as *mut _ as *mut c_void,
        &mut p_a as *mut _ as *mut c_void,
        &mut p_dt as *mut _ as *mut c_void,
        &mut p_nm as *mut _ as *mut c_void,
        &mut p_y as *mut _ as *mut c_void,
        &mut p_kh as *mut _ as *mut c_void,
        &mut p_geps as *mut _ as *mut c_void,
    ];
    ctx.launch_on(
        std::ptr::null_mut(),
        f_gdn,
        [GDN_V_HEADS as u32, 1, 1],
        [GDN_HEAD_DIM as u32, 1, 1],
        0,
        &mut gdn_args1,
    )?;
    ctx.stream_sync(std::ptr::null_mut())?;
    let mut y1 = vec![0.0f32; GDN_V_ELEMS];
    ctx.copy_dtoh_sync(&mut y1, d_y_out.ptr)?;
    let gdn_step1_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&y1)));

    let mut ssm_p0 = vec![0.0f32; GDN_SSM_ELEMS];
    ctx.copy_dtoh_sync(&mut ssm_p0, d_ssm_parent.ptr)?;
    let cow_parent_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&ssm_p0)));

    // Clone parent -> branch DtoD and run Step 2 on branch
    ctx.copy_dtod_async(&d_ssm_branch, &d_ssm_parent, GDN_SSM_BYTES, std::ptr::null_mut())?;
    ctx.stream_sync(std::ptr::null_mut())?;

    fill_gdn_step_inputs(2, &mut q, &mut k, &mut v, &mut z, &mut alpha, &mut beta);
    ctx.copy_htod_sync(d_q.ptr, &q)?;
    ctx.copy_htod_sync(d_k.ptr, &k)?;
    ctx.copy_htod_sync(d_v.ptr, &v)?;
    ctx.copy_htod_sync(d_z.ptr, &z)?;
    ctx.copy_htod_sync(d_alpha.ptr, &alpha)?;
    ctx.copy_htod_sync(d_beta.ptr, &beta)?;

    let mut p_ssm2 = d_ssm_branch.ptr;
    let mut gdn_args2: [*mut c_void; 13] = [
        &mut p_ssm2 as *mut _ as *mut c_void,
        &mut p_q as *mut _ as *mut c_void,
        &mut p_k as *mut _ as *mut c_void,
        &mut p_v as *mut _ as *mut c_void,
        &mut p_z as *mut _ as *mut c_void,
        &mut p_al as *mut _ as *mut c_void,
        &mut p_be as *mut _ as *mut c_void,
        &mut p_a as *mut _ as *mut c_void,
        &mut p_dt as *mut _ as *mut c_void,
        &mut p_nm as *mut _ as *mut c_void,
        &mut p_y as *mut _ as *mut c_void,
        &mut p_kh as *mut _ as *mut c_void,
        &mut p_geps as *mut _ as *mut c_void,
    ];
    ctx.launch_on(
        std::ptr::null_mut(),
        f_gdn,
        [GDN_V_HEADS as u32, 1, 1],
        [GDN_HEAD_DIM as u32, 1, 1],
        0,
        &mut gdn_args2,
    )?;
    ctx.stream_sync(std::ptr::null_mut())?;
    let mut y2 = vec![0.0f32; GDN_V_ELEMS];
    ctx.copy_dtoh_sync(&mut y2, d_y_out.ptr)?;
    let gdn_step2_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&y2)));

    let mut ssm_b1 = vec![0.0f32; GDN_SSM_ELEMS];
    ctx.copy_dtoh_sync(&mut ssm_b1, d_ssm_branch.ptr)?;
    let cow_branch_fnv = format!("0x{:016x}", fnv1a64(f32_slice_as_bytes(&ssm_b1)));

    let payload = json!({
        "device_name": ctx.device_name,
        "pci_bus_id": ctx.pci_bus_id,
        "rmsnorm_fnv1a64": rmsnorm_fnv,
        "gemv_q4_k_fnv1a64": gemv_q4_k_fnv,
        "gemv_q6_k_fnv1a64": gemv_q6_k_fnv,
        "gemv_q8_0_fnv1a64": gemv_q8_0_fnv,
        "swiglu_mul_fnv1a64": swiglu_mul_fnv,
        "gdn_step1_fnv1a64": gdn_step1_fnv,
        "gdn_step2_fnv1a64": gdn_step2_fnv,
        "cow_parent_fnv_before": cow_parent_fnv,
        "cow_branch_fnv_after": cow_branch_fnv,
    });
    println!("{payload}");
    Ok(())
}

fn run_bare_metal_once(run_idx: usize) -> Result<Value, String> {
    let out = Command::new(HOST_BIN)
        .args([
            "kvm-run",
            "--vfio-bdf",
            TARGET_VFIO_BDF,
            "--initrd",
            FW_BUNDLE_PATH,
            "--require-gsp",
            "--require-v6",
            "--require-v7",
            "--require-v31",
            "--json",
        ])
        .output()
        .map_err(|e| format!("run {run_idx}: failed to spawn {HOST_BIN}: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!(
            "run {run_idx}: crucible-host exited with {:?}\nstderr: {stderr}\nstdout: {stdout}",
            out.status.code()
        ));
    }
    let val: Value = serde_json::from_str(&stdout)
        .map_err(|e| format!("run {run_idx}: failed to parse crucible-host JSON: {e}"))?;
    Ok(val)
}

fn str_field<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

fn u64_field(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn f64_field(v: &Value, key: &str) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(f64::NAN)
}

fn bool_field(v: &Value, key: &str) -> bool {
    v.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn run_verifier() -> Result<(), String> {
    println!("=== Crucible V31 Canonical Bare-Metal QMDV05_00 + Plane C Bit-Exact Parity Audit ===");

    // 1. Pre-flight artifact & hardware checks
    for p in [KERNEL_ELF, CUBIN_PATH, FW_BUNDLE_PATH, HOST_BIN] {
        if !Path::new(p).is_file() {
            return Err(format!("missing required artifact: {p}"));
        }
    }
    let kernel_sha = sha256_file(Path::new(KERNEL_ELF))?;
    let cubin_sha = sha256_file(Path::new(CUBIN_PATH))?;
    let bundle_bytes = fs::metadata(FW_BUNDLE_PATH)
        .map_err(|e| format!("stat {FW_BUNDLE_PATH}: {e}"))?
        .len();
    println!("  kernel ELF:   {KERNEL_ELF} (sha256={kernel_sha})");
    println!("  qwen4 cubin:  {CUBIN_PATH} (sha256={cubin_sha})");
    println!("  fw bundle V4: {FW_BUNDLE_PATH} ({bundle_bytes} bytes)");

    let drv_49 = read_sysfs_driver(TARGET_VFIO_BDF);
    let drv_79 = read_sysfs_driver("0000:79:00.0");
    if drv_49 != "vfio-pci" {
        return Err(format!("expected {TARGET_VFIO_BDF} on vfio-pci, got {drv_49}"));
    }
    if drv_79 != "amdgpu" {
        return Err(format!("expected 0000:79:00.0 on amdgpu, got {drv_79}"));
    }
    let aer_before = snapshot_aer(TARGET_VFIO_BDF)?;
    let usb4_before = list_usb4_devices();
    let vram_before = query_nvidia_vram_mib()?;
    println!(
        "  pre-flight:   49:00.0={drv_49} 79:00.0={drv_79} AER={}/{}/{} usb4_nodes={} vram={vram_before:?}",
        aer_before.correctable,
        aer_before.nonfatal,
        aer_before.fatal,
        usb4_before.len()
    );
    for (bdf, mib) in &vram_before {
        if *mib != 0 {
            return Err(format!("pre-flight VRAM not 0 MiB on {bdf}: {mib} MiB"));
        }
    }

    // 2. Execute 3x consecutive live bare-metal runs on 0000:49:00.0
    println!();
    println!("--- Phase 1: 3x Consecutive Live Bare-Metal Runs on {TARGET_VFIO_BDF} (vfio-pci, zero libcuda) ---");
    let mut runs = Vec::with_capacity(3);
    for idx in 1..=3 {
        let rep = run_bare_metal_once(idx)?;
        let gate_ok = bool_field(&rep, "gate_passed");
        let teardown_ms = f64_field(&rep, "teardown_ms");
        let total_ms = f64_field(&rep, "total_ms");
        let sd = rep
            .get("stage_d")
            .ok_or_else(|| format!("run {idx}: missing stage_d in report"))?;
        let sd_ok = bool_field(sd, "all_passed");
        let rc_ex = u64_field(sd, "diag_rc_except");
        println!(
            "  Run {idx}/3: gate_passed={gate_ok} stage_d_ok={sd_ok} total={total_ms:.1}ms teardown={teardown_ms:.1}ms stage_d_us={} cow_fork={}ns cow_rollback={}ns rc_faults={rc_ex}",
            u64_field(sd, "total_us"),
            u64_field(sd, "cow_fork_v2v_ns"),
            u64_field(sd, "cow_rollback_v2v_ns"),
        );
        if !gate_ok || !sd_ok || rc_ex != 0 || teardown_ms >= 1000.0 {
            return Err(format!("run {idx} failed gate criteria"));
        }
        runs.push(rep);
    }

    let hash_keys = [
        ("rmsnorm_sm120", "rmsnorm_fnv1a64"),
        ("gemv_q4_k_sm120", "gemv_q4_k_fnv1a64"),
        ("gemv_q6_k_sm120", "gemv_q6_k_fnv1a64"),
        ("gemv_q8_0_sm120", "gemv_q8_0_fnv1a64"),
        ("swiglu_mul_sm120", "swiglu_mul_fnv1a64"),
        ("gdn_recurrence_sm120 (step 1)", "gdn_step1_fnv1a64"),
        ("gdn_recurrence_sm120 (step 2)", "gdn_step2_fnv1a64"),
        ("cow_ssm_parent_before", "cow_parent_fnv_before"),
        ("cow_ssm_parent_after", "cow_parent_fnv_after"),
        ("cow_ssm_branch_after", "cow_branch_fnv_after"),
        ("cow_ssm_branch_restored", "cow_branch_fnv_restored"),
    ];

    let sd0 = runs[0].get("stage_d").unwrap();
    for (run_idx, rep) in runs.iter().enumerate().skip(1) {
        let sdi = rep.get("stage_d").unwrap();
        for (label, key) in &hash_keys {
            let h0 = str_field(sd0, key);
            let hi = str_field(sdi, key);
            if h0 != hi || h0.is_empty() {
                return Err(format!(
                    "3x determinism mismatch on {label} ({key}): run1={h0} vs run{}={hi}",
                    run_idx + 1
                ));
            }
        }
    }
    println!("  3x repeatability: PASS (11/11 FNV-1a-64 hashes identical across all 3 bare-metal boots)");

    // 3. Spawn isolated Plane C worker (0000:01:00.0, CUDA_VISIBLE_DEVICES=0)
    println!();
    println!("--- Phase 2: Plane C (0000:01:00.0, CUDA 13.3) Bit-Exact FNV-1a-64 Parity Comparator ---");
    let exe: PathBuf = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let pc_out = Command::new(&exe)
        .arg("--plane-c-worker")
        .env("CUDA_VISIBLE_DEVICES", "0")
        .output()
        .map_err(|e| format!("failed to spawn Plane C worker: {e}"))?;
    if !pc_out.status.success() {
        return Err(format!(
            "Plane C worker failed ({:?}):\nstdout: {}\nstderr: {}",
            pc_out.status.code(),
            String::from_utf8_lossy(&pc_out.stdout),
            String::from_utf8_lossy(&pc_out.stderr)
        ));
    }
    let pc_line = String::from_utf8_lossy(&pc_out.stdout)
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .ok_or_else(|| "Plane C worker emitted no JSON".to_string())?
        .to_string();
    let pc: Value = serde_json::from_str(&pc_line)
        .map_err(|e| format!("failed to parse Plane C JSON: {e}"))?;
    println!(
        "  Plane C device: {} ({})",
        str_field(&pc, "device_name"),
        str_field(&pc, "pci_bus_id")
    );

    let parity_checks = [
        ("rmsnorm_sm120", "rmsnorm_fnv1a64", "rmsnorm_max_abs_err", "rmsnorm_rel_l2_err", "rmsnorm_gpu_ns"),
        ("gemv_q4_k_sm120", "gemv_q4_k_fnv1a64", "gemv_q4_k_max_abs_err", "gemv_q4_k_rel_l2_err", "gemv_q4_k_gpu_ns"),
        ("gemv_q6_k_sm120", "gemv_q6_k_fnv1a64", "gemv_q6_k_max_abs_err", "gemv_q6_k_rel_l2_err", "gemv_q6_k_gpu_ns"),
        ("gemv_q8_0_sm120", "gemv_q8_0_fnv1a64", "gemv_q8_0_max_abs_err", "gemv_q8_0_rel_l2_err", "gemv_q8_0_gpu_ns"),
        ("swiglu_mul_sm120", "swiglu_mul_fnv1a64", "swiglu_mul_max_abs_err", "swiglu_mul_rel_l2_err", "swiglu_mul_gpu_ns"),
        ("gdn_recurrence (step 1)", "gdn_step1_fnv1a64", "gdn_step1_max_abs_err", "gdn_step1_rel_l2_err", "gdn_step1_gpu_ns"),
        ("gdn_recurrence (step 2)", "gdn_step2_fnv1a64", "gdn_step2_max_abs_err", "gdn_step2_rel_l2_err", "gdn_step2_gpu_ns"),
    ];

    let mut matched = 0usize;
    for (label, fnv_k, max_k, rel_k, ns_k) in &parity_checks {
        let bm_h = str_field(sd0, fnv_k);
        let pc_h = str_field(&pc, fnv_k);
        let exact = bm_h == pc_h && !bm_h.is_empty();
        if exact {
            matched += 1;
        }
        println!(
            "  [{tag}] {label:<24} bare-metal={bm_h} plane-c={pc_h} rel_l2={:.4e} max_abs={:.4e} gpu_ns={}",
            f64_field(sd0, rel_k),
            f64_field(sd0, max_k),
            u64_field(sd0, ns_k),
            tag = if exact { "EXACT" } else { "DIFF " }
        );
        if !exact {
            return Err(format!(
                "Plane C parity mismatch for {label}: bare-metal={bm_h} vs plane-c={pc_h}"
            ));
        }
    }

    // Also verify CoW SSM state hashes match Plane C bit-exact!
    let bm_p0 = str_field(sd0, "cow_parent_fnv_before");
    let bm_p1 = str_field(sd0, "cow_parent_fnv_after");
    let bm_b1 = str_field(sd0, "cow_branch_fnv_after");
    let bm_b2 = str_field(sd0, "cow_branch_fnv_restored");
    let pc_p0 = str_field(&pc, "cow_parent_fnv_before");
    let pc_b1 = str_field(&pc, "cow_branch_fnv_after");
    if bm_p0 != pc_p0 || bm_b1 != pc_b1 || bm_p1 != bm_p0 || bm_b2 != bm_p0 || bm_b1 == bm_p0 {
        return Err(format!(
            "CoW SSM state mismatch: bm_p0={bm_p0} bm_p1={bm_p1} bm_b1={bm_b1} bm_b2={bm_b2} pc_p0={pc_p0} pc_b1={pc_b1}"
        ));
    }
    println!(
        "  [EXACT] cow_ssm_v2v (256 KiB)    parent={bm_p0}=={bm_p1}==pc({pc_p0}) branch={bm_b1}==pc({pc_b1}) restored={bm_b2} fork={}ns rollback={}ns",
        u64_field(sd0, "cow_fork_v2v_ns"),
        u64_field(sd0, "cow_rollback_v2v_ns"),
    );
    println!("  Parity summary: {matched}/{} production kernel outputs + CoW SSM parent/branch/rollback states BIT-EXACT (100%)", parity_checks.len());

    // 4. Post-run hardware isolation, AER, USB4, and 0 MiB VRAM audit
    println!();
    println!("--- Phase 3: Post-Run AER, USB4, Display & 0 MiB VRAM Isolation Audit ---");
    let aer_after = snapshot_aer(TARGET_VFIO_BDF)?;
    let d_cor = aer_after.correctable.saturating_sub(aer_before.correctable);
    let d_nf = aer_after.nonfatal.saturating_sub(aer_before.nonfatal);
    let d_fat = aer_after.fatal.saturating_sub(aer_before.fatal);
    let usb4_after = list_usb4_devices();
    let drv_79_after = read_sysfs_driver("0000:79:00.0");
    let vram_after = query_nvidia_vram_mib()?;
    println!(
        "  PCIe AER delta on {TARGET_VFIO_BDF}: correctable={d_cor}, nonfatal={d_nf}, fatal={d_fat}"
    );
    println!(
        "  USB4 topology unchanged: {} ({} nodes), 0000:79:00.0 driver={drv_79_after}",
        usb4_before == usb4_after,
        usb4_after.len()
    );
    println!("  Post-exit NVIDIA VRAM: {vram_after:?}");

    if d_cor != 0 || d_nf != 0 || d_fat != 0 {
        return Err(format!(
            "non-zero PCIe AER delta on {TARGET_VFIO_BDF}: {d_cor}/{d_nf}/{d_fat}"
        ));
    }
    if usb4_before != usb4_after {
        return Err("USB4 device topology changed during runs".into());
    }
    if drv_79_after != "amdgpu" {
        return Err(format!("0000:79:00.0 driver changed to {drv_79_after}"));
    }
    for (bdf, mib) in &vram_after {
        if *mib != 0 {
            return Err(format!("post-exit VRAM leak on {bdf}: {mib} MiB"));
        }
    }

    println!();
    println!("VERDICT: PASS (V31 bare-metal 0000:49:00.0 QMDV05_00 production CUBIN + 7/7 Plane C bit-exact parity + VRAM-to-VRAM CoW SSM fork/rollback + 0/0/0 AER + 0 MiB VRAM)");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let res = if args.iter().any(|a| a == "--plane-c-worker") {
        run_plane_c_worker()
    } else {
        run_verifier()
    };
    if let Err(e) = res {
        eprintln!("VERDICT: FAIL — {e}");
        process::exit(1);
    }
}
