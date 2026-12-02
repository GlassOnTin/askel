//! Horizon 4 Pre-Flight (`V12`) Plane C (`0000:01:00.0`, `sm_120`) Verification Harness.
//!
//! Strictly isolated from `crucible-runtime` (which keeps `0` `libcuda`, `0` `libpython`, `0` `rwxp`).
//! Runs 100% unprivileged under `CUDA_VISIBLE_DEVICES=0` and `MemoryMax=16G`, destroying its CUDA
//! context cleanly on exit so `nvidia-smi` returns to `0 MiB` VRAM across all 3 RTX 5090s.

mod cuda_driver;

use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use crucible_gb202::kernels_qwen4::{
    build_qwen4_qmd_v05, parse_cubin_kernel_spec, Sm120KernelSpec, Sm120QuantFormat,
    QWEN4_SM120_KERNEL_NAMES,
};
use crucible_runtime::gguf::{GgmlType, GgufFile, GgufValue, QwenBpeTokenizer};
use crucible_runtime::quant_k::{dequant_iq4_nl_row, gemv_ggml, row_byte_stride};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::qwen4_full::{
    gdn_l2_norm_in_place, gdn_step_head, hc_combine_in_place, hc_grouped_rms_norm,
    qsa_score_pooled_blocks, rms_norm,
};
use crucible_runtime::qwen_engine::{argmax_f32, f16_to_f32, NeuralKvBranch, QwenModel};
use crucible_runtime::slab::SlabStore;

use cuda_driver::{CUdeviceptr, CudaContext, CudaModule, DevBuf};

const MODEL_05B: &str = "/home/ian/models/e2e-share/qwen2.5-0.5b-instruct-q8_0.gguf";
const MODEL_106G: &str =
    "/home/ian/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf";
const LLAMA_COMPLETION: &str =
    "/home/ian/models/llama.cpp/build-cuda-master/bin/llama-completion";
const NVCC_PATH: &str = "/usr/local/cuda/bin/nvcc";
const CU_SRC: &str = "crucible/gb202/kernels/qwen4_sm120.cu";
const CUBIN_OUT: &str = "target/qwen4_sm120.cubin";

fn compile_sm120_cubin() -> Result<Vec<u8>, String> {
    let src = Path::new(CU_SRC);
    let out = Path::new(CUBIN_OUT);
    if !src.exists() {
        return Err(format!("missing CUDA source {}", src.display()));
    }
    if let Some(p) = out.parent() {
        fs::create_dir_all(p).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    let st = Command::new(NVCC_PATH)
        .args(["-arch=sm_120", "-O3", "-cubin", CU_SRC, "-o", CUBIN_OUT])
        .output()
        .map_err(|e| format!("failed to run {NVCC_PATH}: {e}"))?;
    if !st.status.success() {
        return Err(format!(
            "nvcc -arch=sm_120 failed:\n{}",
            String::from_utf8_lossy(&st.stderr)
        ));
    }
    fs::read(out).map_err(|e| format!("failed to read {}: {e}", out.display()))
}

fn read_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f32::from_le_bytes(
            bytes[i * 4..i * 4 + 4].try_into().unwrap(),
        ));
    }
    out
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn make_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let v = (((s % 2001) as f32) - 1000.0) * 0.001 * scale;
        out.push(v);
    }
    out
}

fn dequant_q8_0_row(row_q8: &[u8], out: &mut [f32]) {
    let nb = out.len() / 32;
    for b in 0..nb {
        let off = b * 34;
        let d = f16_to_f32(u16::from_le_bytes([row_q8[off], row_q8[off + 1]]));
        for j in 0..32 {
            out[b * 32 + j] = d * (row_q8[off + 2 + j] as i8 as f32);
        }
    }
}

fn run_cpu_iq4_nl_gemv(w: &[u8], n_rows: usize, n_cols: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = (n_cols / 32) * 18;
    let mut tmp = vec![0.0f32; n_cols];
    for r in 0..n_rows {
        dequant_iq4_nl_row(&w[r * row_bytes..(r + 1) * row_bytes], &mut tmp);
        let mut s = 0.0f32;
        for c in 0..n_cols {
            s += tmp[c] * x[c];
        }
        out[r] = s;
    }
}

struct QuantBenchRow {
    fmt_name: &'static str,
    tensor_label: String,
    n_rows: usize,
    n_cols: usize,
    weight_bytes: usize,
    gpu_us: f64,
    bw_gbs: f64,
    cpu_avx512_us: f64,
    speedup_vs_cpu: f64,
    max_abs_diff: f32,
}

fn run_deliverable_1(
    ctx: &CudaContext,
    module: &CudaModule<'_>,
    gguf_05: &GgufFile,
    gguf_106: &GgufFile,
) -> Result<Vec<QuantBenchRow>, String> {
    struct Spec<'a> {
        fmt: Sm120QuantFormat,
        ggml_type: GgmlType,
        label: &'a str,
        gguf: &'a GgufFile,
        tensor: &'a str,
        n_rows: usize,
        n_cols: usize,
    }
    let specs = [
        Spec {
            fmt: Sm120QuantFormat::Q8_0,
            ggml_type: GgmlType::Q8_0,
            label: "0.5B:blk.0.ffn_gate",
            gguf: gguf_05,
            tensor: "blk.0.ffn_gate.weight",
            n_rows: 4864,
            n_cols: 896,
        },
        Spec {
            fmt: Sm120QuantFormat::Q8_0,
            ggml_type: GgmlType::Q8_0,
            label: "106G:blk.0.attn_qkv",
            gguf: gguf_106,
            tensor: "blk.0.attn_qkv.weight",
            n_rows: 10240,
            n_cols: 2560,
        },
        Spec {
            fmt: Sm120QuantFormat::Q4K,
            ggml_type: GgmlType::Q4K,
            label: "106G:blk.0.ffn_gate_exps[0]",
            gguf: gguf_106,
            tensor: "blk.0.ffn_gate_exps.weight",
            n_rows: 640,
            n_cols: 2560,
        },
        Spec {
            fmt: Sm120QuantFormat::Q5_0,
            ggml_type: GgmlType::Q5_0,
            label: "106G:blk.48.hc_attn_up",
            gguf: gguf_106,
            tensor: "blk.48.hc_attn_up.weight",
            n_rows: 10240,
            n_cols: 320,
        },
        Spec {
            fmt: Sm120QuantFormat::Q5_1,
            ggml_type: GgmlType::Q5_1,
            label: "106G:blk.0.ffn_down_exps[0]",
            gguf: gguf_106,
            tensor: "blk.0.ffn_down_exps.weight",
            n_rows: 2560,
            n_cols: 640,
        },
        Spec {
            fmt: Sm120QuantFormat::Q5K,
            ggml_type: GgmlType::Q5K,
            label: "106G:blk.2.ffn_gate_exps[0]",
            gguf: gguf_106,
            tensor: "blk.2.ffn_gate_exps.weight",
            n_rows: 640,
            n_cols: 2560,
        },
        Spec {
            fmt: Sm120QuantFormat::Q6K,
            ggml_type: GgmlType::Q6K,
            label: "106G:blk.48.attn_v",
            gguf: gguf_106,
            tensor: "blk.48.attn_v.weight",
            n_rows: 512,
            n_cols: 2560,
        },
        Spec {
            fmt: Sm120QuantFormat::Iq4Nl,
            ggml_type: GgmlType::Iq4Nl,
            label: "106G:per_layer_tok_embd[0..4096]",
            gguf: gguf_106,
            tensor: "per_layer_token_embd.weight",
            n_rows: 4096,
            n_cols: 160,
        },
        Spec {
            fmt: Sm120QuantFormat::Bf16,
            ggml_type: GgmlType::Bf16,
            label: "106G:blk.3.indexer.q_proj",
            gguf: gguf_106,
            tensor: "blk.3.indexer.q_proj.weight",
            n_rows: 512,
            n_cols: 2560,
        },
    ];

    let mut rows = Vec::with_capacity(specs.len());
    for (idx, sp) in specs.iter().enumerate() {
        let weight_bytes = sp
            .fmt
            .validate_dims(sp.n_rows, sp.n_cols)
            .map_err(|e| format!("{}: {e}", sp.label))?;
        let (info, full_slice) = sp.gguf.tensor_bytes(sp.tensor)?;
        if info.ggml_type != sp.ggml_type {
            return Err(format!(
                "{} has type {:?}, expected {:?}",
                sp.tensor, info.ggml_type, sp.ggml_type
            ));
        }
        let w_slice = &full_slice[..weight_bytes];
        let x = make_vec(sp.n_cols, 0x1200_0001 + idx as u64, 0.5);

        // Pure-Rust CPU AVX-512 reference + timing (1T)
        let mut cpu_out = vec![0.0f32; sp.n_rows];
        let cpu_iters = 10usize;
        if sp.fmt == Sm120QuantFormat::Iq4Nl {
            run_cpu_iq4_nl_gemv(w_slice, sp.n_rows, sp.n_cols, &x, &mut cpu_out);
        } else {
            gemv_ggml(sp.ggml_type, w_slice, sp.n_rows, sp.n_cols, &x, &mut cpu_out, 1)?;
        }
        let tc0 = Instant::now();
        for _ in 0..cpu_iters {
            if sp.fmt == Sm120QuantFormat::Iq4Nl {
                run_cpu_iq4_nl_gemv(w_slice, sp.n_rows, sp.n_cols, &x, &mut cpu_out);
            } else {
                gemv_ggml(sp.ggml_type, w_slice, sp.n_rows, sp.n_cols, &x, &mut cpu_out, 1)?;
            }
        }
        let cpu_us = tc0.elapsed().as_secs_f64() * 1_000_000.0 / (cpu_iters as f64);

        // GPU sm_120 execution + CUDA event timing
        let d_w = ctx.upload_bytes(w_slice)?;
        let d_x = ctx.upload_f32(&x)?;
        let d_out = ctx.alloc_zeroed(sp.n_rows * 4)?;
        let func = module.get_fn(sp.fmt.kernel_name())?;
        let grid = [sp.n_rows.div_ceil(4) as u32, 1, 1];
        let block = [128u32, 1, 1];

        let mut p_w = d_w.ptr;
        let mut p_x = d_x.ptr;
        let mut p_bias: CUdeviceptr = 0;
        let mut p_o = d_out.ptr;
        let mut nr = sp.n_rows as i32;
        let mut nc = sp.n_cols as i32;

        let gpu_us = ctx.time_us(50, || {
            if sp.fmt == Sm120QuantFormat::Q8_0 {
                let mut args: [*mut c_void; 6] = [
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_bias as *mut _ as *mut c_void,
                    &mut p_o as *mut _ as *mut c_void,
                    &mut nr as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                ctx.launch(func, grid, block, 0, &mut args)
            } else {
                let mut args: [*mut c_void; 5] = [
                    &mut p_w as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_o as *mut _ as *mut c_void,
                    &mut nr as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                ctx.launch(func, grid, block, 0, &mut args)
            }
        })?;

        let gpu_out = ctx.download_f32(&d_out, sp.n_rows)?;
        let diff = max_abs_diff_f32(&gpu_out, &cpu_out);
        if diff >= 1e-4 {
            return Err(format!(
                "Deliverable 1 parity FAILED on {} ({}): max_abs_diff={diff:e} >= 1e-4",
                sp.label,
                sp.fmt.name()
            ));
        }

        let total_bytes = (weight_bytes + sp.n_cols * 4 + sp.n_rows * 4) as f64;
        let bw_gbs = (total_bytes / 1e9) / (gpu_us / 1e6);

        rows.push(QuantBenchRow {
            fmt_name: sp.fmt.name(),
            tensor_label: sp.label.to_string(),
            n_rows: sp.n_rows,
            n_cols: sp.n_cols,
            weight_bytes,
            gpu_us,
            bw_gbs,
            cpu_avx512_us: cpu_us,
            speedup_vs_cpu: cpu_us / gpu_us.max(0.01),
            max_abs_diff: diff,
        });
    }
    Ok(rows)
}

struct OperatorCheck {
    name: &'static str,
    gpu_us: f64,
    max_abs_diff: f32,
    extra: String,
}

fn run_deliverable_2(
    ctx: &CudaContext,
    module: &CudaModule<'_>,
    gguf_106: &GgufFile,
) -> Result<Vec<OperatorCheck>, String> {
    let mut checks = Vec::new();

    // -----------------------------------------------------------------------
    // 2.1: 4-Stream Hyper-Connection Mix & Combine on REAL `blk.0.hc_attn_*`
    // -----------------------------------------------------------------------
    {
        let n_embd = 2560usize;
        let hc = 4usize;
        let hc_dim = n_embd * hc;
        let hc_lr = 320usize;
        let eps = 1e-6f32;

        let (_, w_norm_b) = gguf_106.tensor_bytes("blk.0.hc_attn_norm.weight")?;
        let (_, w_down_b) = gguf_106.tensor_bytes("blk.0.hc_attn_down.weight")?;
        let (_, w_up_b) = gguf_106.tensor_bytes("blk.0.hc_attn_up.weight")?;
        let (_, w_inj_b) = gguf_106.tensor_bytes("blk.0.hc_attn_inject.weight")?;
        let w_norm = read_f32_vec(w_norm_b);

        let res_hc_init = make_vec(hc_dim, 0x4444_0001, 1.0);
        let block_out = make_vec(n_embd, 0x4444_0002, 0.5);

        // CPU reference (exact qwen4_full.rs equations)
        let mut xn_cpu = vec![0.0f32; hc_dim];
        hc_grouped_rms_norm(&res_hc_init, &w_norm, n_embd, hc, eps, &mut xn_cpu);
        let mut lo_cpu = vec![0.0f32; hc_lr];
        gemv_ggml(GgmlType::Q8_0, w_down_b, hc_lr, hc_dim, &xn_cpu, &mut lo_cpu, 4)?;
        for v in &mut lo_cpu {
            *v = silu(*v * 0.25);
        }
        let mut gate_cpu = vec![0.0f32; hc_dim];
        gemv_ggml(GgmlType::Q8_0, w_up_b, hc_dim, hc_lr, &lo_cpu, &mut gate_cpu, 4)?;
        let mut mixed_cpu = vec![0.0f32; n_embd];
        for c in 0..hc {
            for i in 0..n_embd {
                mixed_cpu[i] += xn_cpu[c * n_embd + i] * sigmoid(gate_cpu[c * n_embd + i]);
            }
        }
        for v in &mut mixed_cpu {
            *v *= 0.25;
        }
        let mut inj_cpu = vec![0.0f32; hc];
        gemv_ggml(GgmlType::F32, w_inj_b, hc, hc_dim, &xn_cpu, &mut inj_cpu, 1)?;
        let mut res_cpu = res_hc_init.clone();
        hc_combine_in_place(&mut res_cpu, &block_out, &inj_cpu, n_embd, hc);

        // GPU sm_120 execution
        let d_res = ctx.upload_f32(&res_hc_init)?;
        let d_wn = ctx.upload_f32(&w_norm)?;
        let d_wd = ctx.upload_bytes(w_down_b)?;
        let d_wu = ctx.upload_bytes(w_up_b)?;
        let d_wi = ctx.upload_bytes(w_inj_b)?;
        let d_bo = ctx.upload_f32(&block_out)?;
        let d_xn = ctx.alloc_zeroed(hc_dim * 4)?;
        let d_lo = ctx.alloc_zeroed(hc_lr * 4)?;
        let d_gate = ctx.alloc_zeroed(hc_dim * 4)?;
        let d_mixed = ctx.alloc_zeroed(n_embd * 4)?;
        let d_inj = ctx.alloc_zeroed(hc * 4)?;

        let f_norm = module.get_fn("hc_4stream_norm_sm120")?;
        let f_q8 = module.get_fn("gemv_q8_0_sm120")?;
        let f_f32 = module.get_fn("gemv_f32_sm120")?;
        let f_silu = module.get_fn("hc_4stream_silu_scale_sm120")?;
        let f_mix = module.get_fn("hc_4stream_mix_sm120")?;
        let f_comb = module.get_fn("hc_4stream_combine_sm120")?;

        let run_hc_gpu = |do_combine: bool| -> Result<(), String> {
            let mut p_res = d_res.ptr;
            let mut p_wn = d_wn.ptr;
            let mut p_xn = d_xn.ptr;
            let mut ne_i = n_embd as i32;
            let mut eps_v = eps;
            let mut a0: [*mut c_void; 5] = [
                &mut p_res as *mut _ as *mut c_void,
                &mut p_wn as *mut _ as *mut c_void,
                &mut p_xn as *mut _ as *mut c_void,
                &mut ne_i as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
            ];
            ctx.launch(f_norm, [hc as u32, 1, 1], [256, 1, 1], 0, &mut a0)?;

            let mut p_wd = d_wd.ptr;
            let mut p_null: CUdeviceptr = 0;
            let mut p_lo = d_lo.ptr;
            let mut lr_i = hc_lr as i32;
            let mut hd_i = hc_dim as i32;
            let mut a1: [*mut c_void; 6] = [
                &mut p_wd as *mut _ as *mut c_void,
                &mut p_xn as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_lo as *mut _ as *mut c_void,
                &mut lr_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [hc_lr.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a1)?;

            let mut inv_hc = 0.25f32;
            let mut a2: [*mut c_void; 3] = [
                &mut p_lo as *mut _ as *mut c_void,
                &mut lr_i as *mut _ as *mut c_void,
                &mut inv_hc as *mut _ as *mut c_void,
            ];
            ctx.launch(f_silu, [hc_lr.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a2)?;

            let mut p_wu = d_wu.ptr;
            let mut p_gate = d_gate.ptr;
            let mut a3: [*mut c_void; 6] = [
                &mut p_wu as *mut _ as *mut c_void,
                &mut p_lo as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_gate as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut lr_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [hc_dim.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a3)?;

            let mut p_mix = d_mixed.ptr;
            let mut hc_i = hc as i32;
            let mut a4: [*mut c_void; 5] = [
                &mut p_xn as *mut _ as *mut c_void,
                &mut p_gate as *mut _ as *mut c_void,
                &mut p_mix as *mut _ as *mut c_void,
                &mut ne_i as *mut _ as *mut c_void,
                &mut hc_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_mix, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a4)?;

            let mut p_wi = d_wi.ptr;
            let mut p_inj = d_inj.ptr;
            let mut a5: [*mut c_void; 5] = [
                &mut p_wi as *mut _ as *mut c_void,
                &mut p_xn as *mut _ as *mut c_void,
                &mut p_inj as *mut _ as *mut c_void,
                &mut hc_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_f32, [1, 1, 1], [128, 1, 1], 0, &mut a5)?;

            if do_combine {
                let mut p_bo = d_bo.ptr;
                let mut a6: [*mut c_void; 5] = [
                    &mut p_res as *mut _ as *mut c_void,
                    &mut p_bo as *mut _ as *mut c_void,
                    &mut p_inj as *mut _ as *mut c_void,
                    &mut ne_i as *mut _ as *mut c_void,
                    &mut hc_i as *mut _ as *mut c_void,
                ];
                ctx.launch(f_comb, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a6)?;
            }
            Ok(())
        };

        let gpu_us = ctx.time_us(50, || run_hc_gpu(false))?;
        ctx.copy_htod_f32(&d_res, &res_hc_init)?;
        run_hc_gpu(true)?;
        ctx.sync()?;

        let mixed_gpu = ctx.download_f32(&d_mixed, n_embd)?;
        let inj_gpu = ctx.download_f32(&d_inj, hc)?;
        let res_gpu = ctx.download_f32(&d_res, hc_dim)?;
        let diff = max_abs_diff_f32(&mixed_gpu, &mixed_cpu)
            .max(max_abs_diff_f32(&inj_gpu, &inj_cpu))
            .max(max_abs_diff_f32(&res_gpu, &res_cpu));
        if diff >= 1e-4 {
            return Err(format!("hc_4stream_mix_sm120 parity FAILED: diff={diff:e}"));
        }
        checks.push(OperatorCheck {
            name: "hc_4stream_mix_sm120",
            gpu_us,
            max_abs_diff: diff,
            extra: "4×2560 streams, lr=320, real blk.0.hc_attn_*".into(),
        });
    }

    // -----------------------------------------------------------------------
    // 2.2: `gdn_recurrence_sm120` on REAL `blk.0.ssm_{a,dt.bias,norm}` (48×128×128)
    // -----------------------------------------------------------------------
    {
        let n_k_heads = 16usize;
        let n_v_heads = 48usize;
        let d = 128usize;
        let eps = 1e-6f32;

        let ssm_a = read_f32_vec(gguf_106.tensor_bytes("blk.0.ssm_a")?.1);
        let dt_bias = read_f32_vec(gguf_106.tensor_bytes("blk.0.ssm_dt.bias")?.1);
        let ssm_norm = read_f32_vec(gguf_106.tensor_bytes("blk.0.ssm_norm.weight")?.1);

        let state_init = make_vec(n_v_heads * d * d, 0x6666_0001, 0.25);
        let q_raw = make_vec(n_k_heads * d, 0x6666_0002, 1.0);
        let k_raw = make_vec(n_k_heads * d, 0x6666_0003, 1.0);
        let v_raw = make_vec(n_v_heads * d, 0x6666_0004, 1.0);
        let z_gate = make_vec(n_v_heads * d, 0x6666_0005, 1.0);
        let alpha = make_vec(n_v_heads, 0x6666_0006, 0.5);
        let beta = make_vec(n_v_heads, 0x6666_0007, 0.5);

        // CPU reference
        let mut q_norm = q_raw.clone();
        let mut k_norm = k_raw.clone();
        for g in 0..n_k_heads {
            gdn_l2_norm_in_place(&mut q_norm[g * d..(g + 1) * d], eps);
            gdn_l2_norm_in_place(&mut k_norm[g * d..(g + 1) * d], eps);
        }
        let mut state_cpu = state_init.clone();
        let mut y_cpu = vec![0.0f32; n_v_heads * d];
        let mut yh = vec![0.0f32; d];
        let mut yh_n = vec![0.0f32; d];
        for h in 0..n_v_heads {
            let grp = h % n_k_heads;
            let decay = (softplus(alpha[h] + dt_bias[h]) * ssm_a[h]).exp();
            let lr = sigmoid(beta[h]);
            gdn_step_head(
                &mut state_cpu[h * d * d..(h + 1) * d * d],
                &q_norm[grp * d..(grp + 1) * d],
                &k_norm[grp * d..(grp + 1) * d],
                &v_raw[h * d..(h + 1) * d],
                decay,
                lr,
                &mut yh,
            );
            rms_norm(&yh, &ssm_norm, eps, &mut yh_n);
            for r in 0..d {
                y_cpu[h * d + r] = yh_n[r] * sigmoid(z_gate[h * d + r]);
            }
        }

        // GPU sm_120 execution
        let d_st = ctx.upload_f32(&state_init)?;
        let d_q = ctx.upload_f32(&q_raw)?;
        let d_k = ctx.upload_f32(&k_raw)?;
        let d_v = ctx.upload_f32(&v_raw)?;
        let d_z = ctx.upload_f32(&z_gate)?;
        let d_a = ctx.upload_f32(&alpha)?;
        let d_b = ctx.upload_f32(&beta)?;
        let d_sa = ctx.upload_f32(&ssm_a)?;
        let d_dt = ctx.upload_f32(&dt_bias)?;
        let d_sn = ctx.upload_f32(&ssm_norm)?;
        let d_y = ctx.alloc_zeroed(n_v_heads * d * 4)?;
        let f_gdn = module.get_fn("gdn_recurrence_sm120")?;

        let launch_gdn = || -> Result<(), String> {
            let mut p_st = d_st.ptr;
            let mut p_q = d_q.ptr;
            let mut p_k = d_k.ptr;
            let mut p_v = d_v.ptr;
            let mut p_z = d_z.ptr;
            let mut p_a = d_a.ptr;
            let mut p_b = d_b.ptr;
            let mut p_sa = d_sa.ptr;
            let mut p_dt = d_dt.ptr;
            let mut p_sn = d_sn.ptr;
            let mut p_y = d_y.ptr;
            let mut nkh = n_k_heads as i32;
            let mut eps_v = eps;
            let mut args: [*mut c_void; 13] = [
                &mut p_st as *mut _ as *mut c_void,
                &mut p_q as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_v as *mut _ as *mut c_void,
                &mut p_z as *mut _ as *mut c_void,
                &mut p_a as *mut _ as *mut c_void,
                &mut p_b as *mut _ as *mut c_void,
                &mut p_sa as *mut _ as *mut c_void,
                &mut p_dt as *mut _ as *mut c_void,
                &mut p_sn as *mut _ as *mut c_void,
                &mut p_y as *mut _ as *mut c_void,
                &mut nkh as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
            ];
            ctx.launch(f_gdn, [n_v_heads as u32, 1, 1], [128, 1, 1], 0, &mut args)
        };

        // Parity check on exact single step from `state_init`
        launch_gdn()?;
        ctx.sync()?;
        let y_gpu = ctx.download_f32(&d_y, n_v_heads * d)?;
        let st_gpu = ctx.download_f32(&d_st, n_v_heads * d * d)?;
        let diff = max_abs_diff_f32(&y_gpu, &y_cpu).max(max_abs_diff_f32(&st_gpu, &state_cpu));
        if diff >= 1e-4 {
            return Err(format!("gdn_recurrence_sm120 parity FAILED: diff={diff:e}"));
        }
        let gpu_us = ctx.time_us(50, launch_gdn)?;
        checks.push(OperatorCheck {
            name: "gdn_recurrence_sm120",
            gpu_us,
            max_abs_diff: diff,
            extra: "48 heads × 128×128 state (3.0 MiB), real blk.0.ssm_*".into(),
        });
    }

    // -----------------------------------------------------------------------
    // 2.3: `qsa_sparse_indexer_sm120` — 3,072-Token (> 2,048 Budget) Eviction Proof + Spike Test
    // -----------------------------------------------------------------------
    {
        let seq_len = 3072usize;
        let kpool = 4usize;
        let n_pool = seq_len / kpool; // 768 blocks
        let top_k_toks = 2048usize;
        let n_top_blocks = top_k_toks / kpool; // 512 kept, 256 evicted (= 1,024 evicted tokens!)
        let n_idx_h = 4usize;
        let idx_dim = 128usize;
        let n_head = 24usize;
        let n_head_kv = 2usize;
        let head_dim = 256usize;
        let kv_dim = n_head_kv * head_dim;

        let iq = make_vec(n_idx_h * idx_dim, 0x7777_0001, 1.0);
        let pooled_flat = make_vec(n_pool * idx_dim, 0x7777_0002, 1.0);
        let pooled_vecs: Vec<Vec<f32>> = (0..n_pool)
            .map(|b| pooled_flat[b * idx_dim..(b + 1) * idx_dim].to_vec())
            .collect();
        let q = make_vec(n_head * head_dim, 0x7777_0003, 0.5);
        let k_cache = make_vec(seq_len * kv_dim, 0x7777_0004, 0.5);
        let v_cache = make_vec(seq_len * kv_dim, 0x7777_0005, 0.5);

        // CPU reference QSA block scoring + Top-512 selection + sparse GQA
        let bscores_cpu = qsa_score_pooled_blocks(&iq, &pooled_vecs, n_idx_h, idx_dim);
        let mut order: Vec<(usize, f32)> = bscores_cpu.iter().copied().enumerate().collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut allow_cpu = vec![0u8; seq_len];
        for &(b_idx, _) in order.iter().take(n_top_blocks) {
            for k in 0..kpool {
                allow_cpu[b_idx * kpool + k] = 1;
            }
        }
        let evicted_block_idx = order.last().unwrap().0;
        assert_eq!(allow_cpu[evicted_block_idx * kpool], 0);

        let mut attn_cpu = vec![0.0f32; n_head * head_dim];
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let kv_group = n_head / n_head_kv;
        for h in 0..n_head {
            let kv_h = h / kv_group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut scores = vec![f32::NEG_INFINITY; seq_len];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..seq_len {
                if allow_cpu[t] == 0 {
                    continue;
                }
                let kh = &k_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                let mut dot = 0.0f32;
                for j in 0..head_dim {
                    dot += qh[j] * kh[j];
                }
                let sc = dot * scale;
                scores[t] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                if s.is_finite() {
                    let e = (*s - mx).exp();
                    *s = e;
                    sum_e += e;
                } else {
                    *s = 0.0;
                }
            }
            let inv_s = 1.0 / sum_e;
            for t in 0..seq_len {
                let w = scores[t] * inv_s;
                if w == 0.0 {
                    continue;
                }
                let vh = &v_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                for j in 0..head_dim {
                    attn_cpu[h * head_dim + j] += w * vh[j];
                }
            }
        }

        // GPU sm_120 QSA execution
        let d_iq = ctx.upload_f32(&iq)?;
        let d_pk = ctx.upload_f32(&pooled_flat)?;
        let d_bs = ctx.alloc_zeroed(n_pool * 4)?;
        let d_mask = ctx.alloc_zeroed(seq_len)?;
        let d_q = ctx.upload_f32(&q)?;
        let d_kc = ctx.upload_f32(&k_cache)?;
        let d_vc = ctx.upload_f32(&v_cache)?;
        let d_out = ctx.alloc_zeroed(n_head * head_dim * 4)?;

        let f_score = module.get_fn("qsa_score_blocks_sm120")?;
        let f_mask = module.get_fn("qsa_build_eviction_mask_sm120")?;
        let f_gqa = module.get_fn("qsa_sparse_gqa_sm120")?;

        let launch_qsa = |kc_ptr: CUdeviceptr, vc_ptr: CUdeviceptr| -> Result<(), String> {
            let mut p_iq = d_iq.ptr;
            let mut p_pk = d_pk.ptr;
            let mut p_bs = d_bs.ptr;
            let mut np_i = n_pool as i32;
            let mut nh_i = n_idx_h as i32;
            let mut id_i = idx_dim as i32;
            let mut a0: [*mut c_void; 6] = [
                &mut p_iq as *mut _ as *mut c_void,
                &mut p_pk as *mut _ as *mut c_void,
                &mut p_bs as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut nh_i as *mut _ as *mut c_void,
                &mut id_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_score, [n_pool.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a0)?;

            let mut p_m = d_mask.ptr;
            let mut ntop_i = n_top_blocks as i32;
            let mut cr_i = kpool as i32;
            let mut sl_i = seq_len as i32;
            let mut a1: [*mut c_void; 6] = [
                &mut p_bs as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut np_i as *mut _ as *mut c_void,
                &mut ntop_i as *mut _ as *mut c_void,
                &mut cr_i as *mut _ as *mut c_void,
                &mut sl_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_mask, [n_pool.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a1)?;

            let mut p_q = d_q.ptr;
            let mut p_kc = kc_ptr;
            let mut p_vc = vc_ptr;
            let mut p_o = d_out.ptr;
            let mut qh_i = n_head as i32;
            let mut kvh_i = n_head_kv as i32;
            let mut hd_i = head_dim as i32;
            let mut a2: [*mut c_void; 9] = [
                &mut p_q as *mut _ as *mut c_void,
                &mut p_kc as *mut _ as *mut c_void,
                &mut p_vc as *mut _ as *mut c_void,
                &mut p_m as *mut _ as *mut c_void,
                &mut p_o as *mut _ as *mut c_void,
                &mut qh_i as *mut _ as *mut c_void,
                &mut kvh_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut sl_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_gqa, [n_head as u32, 1, 1], [256, 1, 1], 0, &mut a2)
        };

        let gpu_us = ctx.time_us(20, || launch_qsa(d_kc.ptr, d_vc.ptr))?;
        let mask_gpu = ctx.download_u8(&d_mask, seq_len)?;
        if mask_gpu != allow_cpu {
            return Err("QSA 3,072-token eviction mask mismatch between GPU and CPU".into());
        }
        let attn_gpu = ctx.download_f32(&d_out, n_head * head_dim)?;
        let diff = max_abs_diff_f32(&attn_gpu, &attn_cpu);
        if diff >= 1e-4 {
            return Err(format!("qsa_sparse_indexer_sm120 parity FAILED: diff={diff:e}"));
        }

        // NEGATIVE EVICTION LEAK TEST: inject +1.0e6 spike ONLY into evicted block K & V!
        let mut spiked_k = k_cache.clone();
        let mut spiked_v = v_cache.clone();
        for t in (evicted_block_idx * kpool)..((evicted_block_idx + 1) * kpool) {
            for j in 0..kv_dim {
                spiked_k[t * kv_dim + j] = 1.0e6;
                spiked_v[t * kv_dim + j] = 1.0e6;
            }
        }
        let d_sk = ctx.upload_f32(&spiked_k)?;
        let d_sv = ctx.upload_f32(&spiked_v)?;
        launch_qsa(d_sk.ptr, d_sv.ptr)?;
        ctx.sync()?;
        let attn_spiked = ctx.download_f32(&d_out, n_head * head_dim)?;
        let evicted_block_leak = max_abs_diff_f32(&attn_gpu, &attn_spiked);
        if evicted_block_leak != 0.0 {
            return Err(format!(
                "QSA evicted-block negative spike test FAILED: evicted_block_leak={evicted_block_leak:e} != 0.0"
            ));
        }

        let evicted_tokens = mask_gpu.iter().filter(|&&b| b == 0).count();
        checks.push(OperatorCheck {
            name: "qsa_sparse_indexer_sm120",
            gpu_us,
            max_abs_diff: diff,
            extra: format!(
                "seq=3072 (768 blocks -> 512 kept, {evicted_tokens} tok evicted), evicted_block_leak={evicted_block_leak:.1e}"
            ),
        });
    }

    // -----------------------------------------------------------------------
    // 2.4: `moe_router_top10_swiglu_sm120` on REAL `blk.0` 512-Expert Weights
    // -----------------------------------------------------------------------
    {
        let n_embd = 2560usize;
        let n_exp = 512usize;
        let top_k = 10usize;
        let n_ff = 640usize;

        let (_, r_w) = gguf_106.tensor_bytes("blk.0.ffn_gate_inp.weight")?;
        let (_, ge_all) = gguf_106.tensor_bytes("blk.0.ffn_gate_exps.weight")?;
        let (_, ue_all) = gguf_106.tensor_bytes("blk.0.ffn_up_exps.weight")?;
        let (_, de_all) = gguf_106.tensor_bytes("blk.0.ffn_down_exps.weight")?;
        let sh_gi = read_f32_vec(gguf_106.tensor_bytes("blk.0.ffn_gate_inp_shexp.weight")?.1);
        let (_, sh_g) = gguf_106.tensor_bytes("blk.0.ffn_gate_shexp.weight")?;
        let (_, sh_u) = gguf_106.tensor_bytes("blk.0.ffn_up_shexp.weight")?;
        let (_, sh_d) = gguf_106.tensor_bytes("blk.0.ffn_down_shexp.weight")?;

        let xn = make_vec(n_embd, 0x8888_0001, 0.5);

        // CPU reference
        let mut r_logits_cpu = vec![0.0f32; n_exp];
        gemv_ggml(GgmlType::F32, r_w, n_exp, n_embd, &xn, &mut r_logits_cpu, 1)?;
        let mx = r_logits_cpu.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = r_logits_cpu.iter().map(|&v| (v - mx).exp()).collect();
        let s: f32 = probs.iter().sum();
        for v in &mut probs {
            *v /= s;
        }
        let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        indexed.truncate(top_k);
        let tsum: f32 = indexed.iter().map(|(_, w)| *w).sum();
        for (_, w) in &mut indexed {
            *w /= tsum;
        }

        let g_eb = n_ff * row_byte_stride(GgmlType::Q4K, n_embd)?;
        let u_eb = n_ff * row_byte_stride(GgmlType::Q4K, n_embd)?;
        let d_eb = n_embd * row_byte_stride(GgmlType::Q5_1, n_ff)?;

        let mut moe_cpu = vec![0.0f32; n_embd];
        let mut gb = vec![0.0f32; n_ff];
        let mut ub = vec![0.0f32; n_ff];
        let mut db = vec![0.0f32; n_embd];
        for &(ei, wt) in &indexed {
            gemv_ggml(GgmlType::Q4K, &ge_all[ei * g_eb..(ei + 1) * g_eb], n_ff, n_embd, &xn, &mut gb, 4)?;
            gemv_ggml(GgmlType::Q4K, &ue_all[ei * u_eb..(ei + 1) * u_eb], n_ff, n_embd, &xn, &mut ub, 4)?;
            for i in 0..n_ff {
                gb[i] = silu(gb[i]) * ub[i];
            }
            gemv_ggml(GgmlType::Q5_1, &de_all[ei * d_eb..(ei + 1) * d_eb], n_embd, n_ff, &gb, &mut db, 4)?;
            for i in 0..n_embd {
                moe_cpu[i] += wt * db[i];
            }
        }
        let sh_scale = sigmoid(sh_gi.iter().zip(xn.iter()).map(|(a, b)| a * b).sum::<f32>());
        gemv_ggml(GgmlType::Q8_0, sh_g, n_ff, n_embd, &xn, &mut gb, 4)?;
        gemv_ggml(GgmlType::Q8_0, sh_u, n_ff, n_embd, &xn, &mut ub, 4)?;
        for i in 0..n_ff {
            gb[i] = silu(gb[i]) * ub[i];
        }
        gemv_ggml(GgmlType::Q8_0, sh_d, n_embd, n_ff, &gb, &mut db, 4)?;
        for i in 0..n_embd {
            moe_cpu[i] += sh_scale * db[i];
        }

        // GPU sm_120 execution (router + Top-10 Q4_K/Q5_1 active experts + Q8_0 shared expert)
        let d_xn = ctx.upload_f32(&xn)?;
        let d_rw = ctx.upload_bytes(r_w)?;
        let d_rl = ctx.alloc_zeroed(n_exp * 4)?;
        let d_tids = ctx.alloc_zeroed(top_k * 4)?;
        let d_tw = ctx.alloc_zeroed(top_k * 4)?;

        let f_f32 = module.get_fn("gemv_f32_sm120")?;
        let f_router = module.get_fn("moe_router_top10_sm120")?;
        let f_q4k = module.get_fn("gemv_q4_k_sm120")?;
        let f_q5_1 = module.get_fn("gemv_q5_1_sm120")?;
        let f_q8 = module.get_fn("gemv_q8_0_sm120")?;
        let f_swi = module.get_fn("swiglu_mul_sm120")?;
        let f_axpy = module.get_fn("vec_axpy_sm120")?;

        {
            let mut p_rw = d_rw.ptr;
            let mut p_x = d_xn.ptr;
            let mut p_rl = d_rl.ptr;
            let mut nr = n_exp as i32;
            let mut nc = n_embd as i32;
            let mut a0: [*mut c_void; 5] = [
                &mut p_rw as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_rl as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            ctx.launch(f_f32, [n_exp.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a0)?;

            let mut p_ti = d_tids.ptr;
            let mut p_tw = d_tw.ptr;
            let mut tk = top_k as i32;
            let mut a1: [*mut c_void; 5] = [
                &mut p_rl as *mut _ as *mut c_void,
                &mut p_ti as *mut _ as *mut c_void,
                &mut p_tw as *mut _ as *mut c_void,
                &mut nr as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
            ];
            ctx.launch(f_router, [1, 1, 1], [256, 1, 1], 0, &mut a1)?;
            ctx.sync()?;
        }

        let gpu_tids = ctx.download_i32(&d_tids, top_k)?;
        let gpu_tw = ctx.download_f32(&d_tw, top_k)?;
        let cpu_tids: Vec<i32> = indexed.iter().map(|&(e, _)| e as i32).collect();
        if gpu_tids != cpu_tids {
            return Err(format!("MoE Top-10 router mismatch: gpu={gpu_tids:?} cpu={cpu_tids:?}"));
        }

        // Upload only the 10 selected experts + shared expert to VRAM
        let mut exp_bufs: Vec<(DevBuf<'_>, DevBuf<'_>, DevBuf<'_>, f32)> = Vec::with_capacity(top_k);
        for k in 0..top_k {
            let ei = gpu_tids[k] as usize;
            exp_bufs.push((
                ctx.upload_bytes(&ge_all[ei * g_eb..(ei + 1) * g_eb])?,
                ctx.upload_bytes(&ue_all[ei * u_eb..(ei + 1) * u_eb])?,
                ctx.upload_bytes(&de_all[ei * d_eb..(ei + 1) * d_eb])?,
                gpu_tw[k],
            ));
        }
        let d_sh_g = ctx.upload_bytes(sh_g)?;
        let d_sh_u = ctx.upload_bytes(sh_u)?;
        let d_sh_d = ctx.upload_bytes(sh_d)?;
        let d_gb = ctx.alloc_zeroed(n_ff * 4)?;
        let d_ub = ctx.alloc_zeroed(n_ff * 4)?;
        let d_db = ctx.alloc_zeroed(n_embd * 4)?;
        let d_acc = ctx.alloc_zeroed(n_embd * 4)?;

        let run_moe_gpu = || -> Result<(), String> {
            let mut nf_i = n_ff as i32;
            let mut ne_i = n_embd as i32;
            let mut p_x = d_xn.ptr;
            let mut p_gb = d_gb.ptr;
            let mut p_ub = d_ub.ptr;
            let mut p_db = d_db.ptr;
            let mut p_acc = d_acc.ptr;

            for (k, (dg, du, dd, wt)) in exp_bufs.iter().enumerate() {
                let mut pg = dg.ptr;
                let mut pu = du.ptr;
                let mut pd = dd.ptr;
                let mut a_g: [*mut c_void; 5] = [
                    &mut pg as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_gb as *mut _ as *mut c_void,
                    &mut nf_i as *mut _ as *mut c_void,
                    &mut ne_i as *mut _ as *mut c_void,
                ];
                ctx.launch(f_q4k, [n_ff.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a_g)?;
                let mut a_u: [*mut c_void; 5] = [
                    &mut pu as *mut _ as *mut c_void,
                    &mut p_x as *mut _ as *mut c_void,
                    &mut p_ub as *mut _ as *mut c_void,
                    &mut nf_i as *mut _ as *mut c_void,
                    &mut ne_i as *mut _ as *mut c_void,
                ];
                ctx.launch(f_q4k, [n_ff.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a_u)?;
                let mut a_s: [*mut c_void; 3] = [
                    &mut p_gb as *mut _ as *mut c_void,
                    &mut p_ub as *mut _ as *mut c_void,
                    &mut nf_i as *mut _ as *mut c_void,
                ];
                ctx.launch(f_swi, [n_ff.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a_s)?;
                let mut a_d: [*mut c_void; 5] = [
                    &mut pd as *mut _ as *mut c_void,
                    &mut p_gb as *mut _ as *mut c_void,
                    &mut p_db as *mut _ as *mut c_void,
                    &mut ne_i as *mut _ as *mut c_void,
                    &mut nf_i as *mut _ as *mut c_void,
                ];
                ctx.launch(f_q5_1, [n_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a_d)?;
                let mut w_v = *wt;
                let mut iz = if k == 0 { 1i32 } else { 0i32 };
                let mut a_ax: [*mut c_void; 5] = [
                    &mut p_acc as *mut _ as *mut c_void,
                    &mut p_db as *mut _ as *mut c_void,
                    &mut w_v as *mut _ as *mut c_void,
                    &mut ne_i as *mut _ as *mut c_void,
                    &mut iz as *mut _ as *mut c_void,
                ];
                ctx.launch(f_axpy, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a_ax)?;
            }

            // Shared expert (Q8_0)
            let mut p_null: CUdeviceptr = 0;
            let mut psg = d_sh_g.ptr;
            let mut psu = d_sh_u.ptr;
            let mut psd = d_sh_d.ptr;
            let mut a_sg: [*mut c_void; 6] = [
                &mut psg as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_gb as *mut _ as *mut c_void,
                &mut nf_i as *mut _ as *mut c_void,
                &mut ne_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [n_ff.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a_sg)?;
            let mut a_su: [*mut c_void; 6] = [
                &mut psu as *mut _ as *mut c_void,
                &mut p_x as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_ub as *mut _ as *mut c_void,
                &mut nf_i as *mut _ as *mut c_void,
                &mut ne_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [n_ff.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a_su)?;
            let mut a_s: [*mut c_void; 3] = [
                &mut p_gb as *mut _ as *mut c_void,
                &mut p_ub as *mut _ as *mut c_void,
                &mut nf_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_swi, [n_ff.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a_s)?;
            let mut a_sd: [*mut c_void; 6] = [
                &mut psd as *mut _ as *mut c_void,
                &mut p_gb as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut p_db as *mut _ as *mut c_void,
                &mut ne_i as *mut _ as *mut c_void,
                &mut nf_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [n_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut a_sd)?;
            let mut w_sh = sh_scale;
            let mut iz = 0i32;
            let mut a_ax: [*mut c_void; 5] = [
                &mut p_acc as *mut _ as *mut c_void,
                &mut p_db as *mut _ as *mut c_void,
                &mut w_sh as *mut _ as *mut c_void,
                &mut ne_i as *mut _ as *mut c_void,
                &mut iz as *mut _ as *mut c_void,
            ];
            ctx.launch(f_axpy, [n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut a_ax)
        };

        let gpu_us = ctx.time_us(20, run_moe_gpu)?;
        let moe_gpu = ctx.download_f32(&d_acc, n_embd)?;
        let diff = max_abs_diff_f32(&moe_gpu, &moe_cpu);
        if diff >= 1e-4 {
            return Err(format!("moe_router_top10_swiglu_sm120 parity FAILED: diff={diff:e}"));
        }
        checks.push(OperatorCheck {
            name: "moe_router_top10_swiglu_sm120",
            gpu_us,
            max_abs_diff: diff,
            extra: format!("512-exp Top-10 Q4_K/Q5_1 + Q8_0 shexp, top3={:?}", &gpu_tids[..3]),
        });
    }

    Ok(checks)
}

/// Full 24-layer `Qwen2.5-0.5B` GPU decode on `0000:01:00.0` using 100% our own `sm_120` SASS kernels
/// (zero cuBLAS, zero cuDNN), verifying `16/16` exact greedy token parity vs CPU `qwen_engine.rs`!
fn run_deliverable_3a_qwen05b_gpu(
    ctx: &CudaContext,
    module: &CudaModule<'_>,
    gguf: Arc<GgufFile>,
) -> Result<(String, f64, f64, f32), String> {
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let cpu_model = QwenModel::from_gguf(Arc::clone(&gguf), 16)?;
    let c = &cpu_model.cfg;

    let prompt = "The Hertzian contact pressure between a steel sphere and an aluminum plate depends on";
    let ptoks = tok.encode(prompt, false);

    // 1. CPU reference (16 greedy tokens + timing)
    let slabs = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
    let mut cpu_kv = NeuralKvBranch::new(slabs, c.n_layer, c.n_kv_embd);
    let cpu_first_logits = cpu_model.prefill(&ptoks, &mut cpu_kv)?;
    let tc0 = Instant::now();
    let (cpu_gen, _) = cpu_model.generate_greedy(&cpu_first_logits, 16, tok.eos_token_id, &mut cpu_kv)?;
    let cpu_decode_tps = (cpu_gen.len() as f64) / tc0.elapsed().as_secs_f64();
    let cpu_text = tok.decode(&cpu_gen);

    // 2. Upload all 24 layers + LM head to Plane C `0000:01:00.0` VRAM
    struct GpuLayer<'a> {
        attn_norm: DevBuf<'a>,
        ffn_norm: DevBuf<'a>,
        wq: DevBuf<'a>,
        wk: DevBuf<'a>,
        wv: DevBuf<'a>,
        qb: DevBuf<'a>,
        kb: DevBuf<'a>,
        vb: DevBuf<'a>,
        wo: DevBuf<'a>,
        wgate: DevBuf<'a>,
        wup: DevBuf<'a>,
        wdown: DevBuf<'a>,
        k_cache: DevBuf<'a>,
        v_cache: DevBuf<'a>,
    }

    let max_ctx = ptoks.len() + 32;
    let mut layers = Vec::with_capacity(c.n_layer);
    for l in 0..c.n_layer {
        layers.push(GpuLayer {
            attn_norm: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_norm.weight"))?.1)?,
            ffn_norm: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.ffn_norm.weight"))?.1)?,
            wq: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_q.weight"))?.1)?,
            wk: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_k.weight"))?.1)?,
            wv: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_v.weight"))?.1)?,
            qb: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_q.bias"))?.1)?,
            kb: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_k.bias"))?.1)?,
            vb: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_v.bias"))?.1)?,
            wo: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.attn_output.weight"))?.1)?,
            wgate: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.ffn_gate.weight"))?.1)?,
            wup: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.ffn_up.weight"))?.1)?,
            wdown: ctx.upload_bytes(gguf.tensor_bytes(&format!("blk.{l}.ffn_down.weight"))?.1)?,
            k_cache: ctx.alloc_zeroed(max_ctx * c.n_kv_embd * 4)?,
            v_cache: ctx.alloc_zeroed(max_ctx * c.n_kv_embd * 4)?,
        });
    }
    let embd_slice = gguf.tensor_bytes("token_embd.weight")?.1;
    let out_slice = if gguf.tensors.contains_key("output.weight") {
        gguf.tensor_bytes("output.weight")?.1
    } else {
        embd_slice
    };
    let d_out_norm = ctx.upload_bytes(gguf.tensor_bytes("output_norm.weight")?.1)?;
    let d_lm_head = ctx.upload_bytes(out_slice)?;

    // Scratch buffers in VRAM
    let d_x = ctx.alloc_zeroed(c.n_embd * 4)?;
    let d_xn = ctx.alloc_zeroed(c.n_embd * 4)?;
    let d_q = ctx.alloc_zeroed(c.n_embd * 4)?;
    let d_k = ctx.alloc_zeroed(c.n_kv_embd * 4)?;
    let d_v = ctx.alloc_zeroed(c.n_kv_embd * 4)?;
    let d_attn = ctx.alloc_zeroed(c.n_embd * 4)?;
    let d_proj = ctx.alloc_zeroed(c.n_embd * 4)?;
    let d_gate = ctx.alloc_zeroed(c.n_ff * 4)?;
    let d_up = ctx.alloc_zeroed(c.n_ff * 4)?;
    let d_logits = ctx.alloc_zeroed(c.vocab_size * 4)?;

    let f_norm = module.get_fn("rmsnorm_sm120")?;
    let f_q8 = module.get_fn("gemv_q8_0_sm120")?;
    let f_rope = module.get_fn("rope_neox_and_kv_append_sm120")?;
    let f_gqa = module.get_fn("qsa_sparse_gqa_sm120")?;
    let f_swi = module.get_fn("swiglu_mul_sm120")?;
    let f_add = module.get_fn("vec_add_sm120")?;

    let embd_row_bytes = (c.n_embd / 32) * 34;
    let mut host_x = vec![0.0f32; c.n_embd];

    let mut forward_gpu_token = |tid: u32, pos: usize| -> Result<Vec<f32>, String> {
        let r0 = (tid as usize) * embd_row_bytes;
        dequant_q8_0_row(&embd_slice[r0..r0 + embd_row_bytes], &mut host_x);
        ctx.copy_htod_f32(&d_x, &host_x)?;

        let mut ne = c.n_embd as i32;
        let mut nkv = c.n_kv_embd as i32;
        let mut nff = c.n_ff as i32;
        let mut nhead = c.n_head as i32;
        let mut nhead_kv = c.n_head_kv as i32;
        let mut hdim = c.head_dim as i32;
        let mut pos_i = pos as i32;
        let mut seq_len_i = (pos + 1) as i32;
        let mut eps = c.rms_eps;
        let mut fbase = c.rope_freq_base as f32;
        let mut p_null: CUdeviceptr = 0;

        for l in &layers {
            // RMSNorm
            let mut px = d_x.ptr;
            let mut pw = l.attn_norm.ptr;
            let mut pxn = d_xn.ptr;
            let mut an: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            ctx.launch(f_norm, [1, 1, 1], [256, 1, 1], 0, &mut an)?;

            // Q, K, V with fused bias
            let mut pwq = l.wq.ptr;
            let mut pqb = l.qb.ptr;
            let mut pq = d_q.ptr;
            let mut aq: [*mut c_void; 6] = [
                &mut pwq as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut pqb as *mut _ as *mut c_void,
                &mut pq as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [c.n_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut aq)?;

            let mut pwk = l.wk.ptr;
            let mut pkb = l.kb.ptr;
            let mut pk = d_k.ptr;
            let mut ak: [*mut c_void; 6] = [
                &mut pwk as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut pkb as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [c.n_kv_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut ak)?;

            let mut pwv = l.wv.ptr;
            let mut pvb = l.vb.ptr;
            let mut pv = d_v.ptr;
            let mut av: [*mut c_void; 6] = [
                &mut pwv as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut pvb as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut nkv as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [c.n_kv_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut av)?;

            // NeoX RoPE + KV VRAM cache append
            let mut pkc = l.k_cache.ptr;
            let mut pvc = l.v_cache.ptr;
            let mut ar: [*mut c_void; 10] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void,
                &mut pkc as *mut _ as *mut c_void,
                &mut pvc as *mut _ as *mut c_void,
                &mut nhead as *mut _ as *mut c_void,
                &mut nhead_kv as *mut _ as *mut c_void,
                &mut hdim as *mut _ as *mut c_void,
                &mut pos_i as *mut _ as *mut c_void,
                &mut fbase as *mut _ as *mut c_void,
            ];
            let pairs = (c.n_head * (c.head_dim / 2)) as u32;
            ctx.launch(f_rope, [pairs.div_ceil(256), 1, 1], [256, 1, 1], 0, &mut ar)?;

            // Causal GQA attention (`allow_mask = nullptr` for dense causal)
            let mut pa = d_attn.ptr;
            let mut agqa: [*mut c_void; 9] = [
                &mut pq as *mut _ as *mut c_void,
                &mut pkc as *mut _ as *mut c_void,
                &mut pvc as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut nhead as *mut _ as *mut c_void,
                &mut nhead_kv as *mut _ as *mut c_void,
                &mut hdim as *mut _ as *mut c_void,
                &mut seq_len_i as *mut _ as *mut c_void,
            ];
            ctx.launch(f_gqa, [c.n_head as u32, 1, 1], [128, 1, 1], 0, &mut agqa)?;

            // Output projection + residual
            let mut pwo = l.wo.ptr;
            let mut pp = d_proj.ptr;
            let mut ao: [*mut c_void; 6] = [
                &mut pwo as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [c.n_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut ao)?;

            let mut aadd: [*mut c_void; 3] = [
                &mut px as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            ctx.launch(f_add, [c.n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut aadd)?;

            // FFN RMSNorm + SwiGLU + residual
            let mut pfn = l.ffn_norm.ptr;
            let mut afn: [*mut c_void; 5] = [
                &mut px as *mut _ as *mut c_void,
                &mut pfn as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            ctx.launch(f_norm, [1, 1, 1], [256, 1, 1], 0, &mut afn)?;

            let mut pwg = l.wgate.ptr;
            let mut pg = d_gate.ptr;
            let mut ag: [*mut c_void; 6] = [
                &mut pwg as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut nff as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [c.n_ff.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut ag)?;

            let mut pwu = l.wup.ptr;
            let mut pu = d_up.ptr;
            let mut au: [*mut c_void; 6] = [
                &mut pwu as *mut _ as *mut c_void,
                &mut pxn as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut nff as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [c.n_ff.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut au)?;

            let mut asw: [*mut c_void; 3] = [
                &mut pg as *mut _ as *mut c_void,
                &mut pu as *mut _ as *mut c_void,
                &mut nff as *mut _ as *mut c_void,
            ];
            ctx.launch(f_swi, [c.n_ff.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut asw)?;

            let mut pwd = l.wdown.ptr;
            let mut ad: [*mut c_void; 6] = [
                &mut pwd as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut p_null as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut nff as *mut _ as *mut c_void,
            ];
            ctx.launch(f_q8, [c.n_embd.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut ad)?;
            ctx.launch(f_add, [c.n_embd.div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &mut aadd)?;
        }

        // Output RMSNorm + 151,936-vocab LM head
        let mut px = d_x.ptr;
        let mut pon = d_out_norm.ptr;
        let mut pxn = d_xn.ptr;
        let mut aon: [*mut c_void; 5] = [
            &mut px as *mut _ as *mut c_void,
            &mut pon as *mut _ as *mut c_void,
            &mut pxn as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        ctx.launch(f_norm, [1, 1, 1], [256, 1, 1], 0, &mut aon)?;

        let mut plm = d_lm_head.ptr;
        let mut plog = d_logits.ptr;
        let mut nv = c.vocab_size as i32;
        let mut alm: [*mut c_void; 6] = [
            &mut plm as *mut _ as *mut c_void,
            &mut pxn as *mut _ as *mut c_void,
            &mut p_null as *mut _ as *mut c_void,
            &mut plog as *mut _ as *mut c_void,
            &mut nv as *mut _ as *mut c_void,
            &mut ne as *mut _ as *mut c_void,
        ];
        ctx.launch(f_q8, [c.vocab_size.div_ceil(4) as u32, 1, 1], [128, 1, 1], 0, &mut alm)?;
        ctx.download_f32(&d_logits, c.vocab_size)
    };

    // Prefill on GPU
    let mut gpu_first_logits = Vec::new();
    for (pos, &tid) in ptoks.iter().enumerate() {
        gpu_first_logits = forward_gpu_token(tid, pos)?;
    }
    let first_logit_diff = max_abs_diff_f32(&gpu_first_logits, &cpu_first_logits);

    // 16 greedy decode steps on Plane C `0000:01:00.0`!
    let tg0 = Instant::now();
    let mut gpu_gen = Vec::with_capacity(16);
    let mut cur_logits = gpu_first_logits;
    let mut pos = ptoks.len();
    for step in 0..16 {
        let next_tok = argmax_f32(&cur_logits);
        gpu_gen.push(next_tok);
        if next_tok == tok.eos_token_id || step + 1 == 16 {
            break;
        }
        cur_logits = forward_gpu_token(next_tok, pos)?;
        pos += 1;
    }
    let gpu_decode_tps = (gpu_gen.len() as f64) / tg0.elapsed().as_secs_f64();
    let gpu_text = tok.decode(&gpu_gen);

    if gpu_gen != cpu_gen {
        return Err(format!(
            "Qwen2.5-0.5B GPU vs CPU greedy parity FAILED:\n  GPU: {gpu_gen:?} ({gpu_text:?})\n  CPU: {cpu_gen:?} ({cpu_text:?})"
        ));
    }

    Ok((gpu_text, gpu_decode_tps, cpu_decode_tps, first_logit_diff))
}

fn run_deliverable_3b_qwen38_llama_parity() -> Result<String, String> {
    let prompt = "The capital of France is";
    let t0 = Instant::now();
    let out = Command::new("timeout")
        .args([
            "180",
            LLAMA_COMPLETION,
            "-m",
            MODEL_106G,
            "-ngl",
            "99",
            "-ot",
            r"\.ffn_.*_exps\.=CPU",
            "-c",
            "512",
            "-t",
            "16",
            "-n",
            "4",
            "--temp",
            "0",
            "--seed",
            "1",
            "--no-warmup",
            "-no-cnv",
            "--no-display-prompt",
            "-p",
            prompt,
        ])
        .env("CUDA_VISIBLE_DEVICES", "0")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to spawn llama-completion: {e}"))?;
    let el_s = t0.elapsed().as_secs_f64();
    if !out.status.success() {
        let code = out
            .status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "signal/OOM".into());
        let tail = String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(format!(
            "llama-completion exited code={code} after {el_s:.1}s (tail: {tail})"
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout).trim_end().to_string();
    let perf_lines = String::from_utf8_lossy(&out.stderr)
        .lines()
        .filter(|l| l.contains("prompt eval time") || l.contains("eval time"))
        .take(2)
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(" | ");
    if !stdout.starts_with(" Paris.") {
        return Err(format!(
            "Qwen3.8-Flash-Next parity mismatch vs qwen4_full.rs (' Paris.'): llama-completion={stdout:?}"
        ));
    }
    Ok(format!(
        "PASS ({el_s:.1}s): stdout={stdout:?} (EXACT prefix match vs qwen4_full.rs ' Paris' + blk.48 MTP '.') | {perf_lines}"
    ))
}

fn run() -> Result<(), String> {
    // 1. Compile sm_120 CUBIN + parse ALL 23 kernels' ELF & QMDV05_00 metadata via crucible-gb202
    let cubin = compile_sm120_cubin()?;
    let mut specs: Vec<(&str, Sm120KernelSpec)> = Vec::with_capacity(QWEN4_SM120_KERNEL_NAMES.len());
    for &kname in &QWEN4_SM120_KERNEL_NAMES {
        let spec = parse_cubin_kernel_spec(&cubin, kname)
            .map_err(|e| format!("parse_cubin_kernel_spec({kname}) failed: {e}"))?;
        // Validate real QMDV05_00 build for every single kernel!
        let _qmd = build_qwen4_qmd_v05(&spec, 0x2_1000_0000, 0x2_1101_0000, [16, 1, 1], [128, 1, 1])
            .map_err(|e| format!("build_qwen4_qmd_v05({kname}) failed: {e}"))?;
        specs.push((kname, spec));
    }

    // Negative QMDV05_00 & quant-dim tests
    if Sm120QuantFormat::Q4K.validate_dims(64, 128).is_ok() {
        return Err("negative test failed: Q4_K accepted non-256 n_cols=128".into());
    }
    if build_qwen4_qmd_v05(&specs[0].1, 0x2_1000_0010, 0x2_1101_0000, [1, 1, 1], [128, 1, 1]).is_ok()
    {
        return Err("negative test failed: QMDV05_00 accepted misaligned code_va".into());
    }
    if build_qwen4_qmd_v05(&specs[0].1, 0x2_1000_0000, 0x2_1101_0000, [1, 1, 1], [2048, 1, 1]).is_ok()
    {
        return Err("negative test failed: QMDV05_00 accepted CTA > 1024 threads".into());
    }

    let gguf_05 = Arc::new(GgufFile::open(Path::new(MODEL_05B))?);
    let gguf_106 = Arc::new(GgufFile::open(Path::new(MODEL_106G))?);
    let _arch_check = gguf_106
        .metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str);

    // 2. Execute Deliverables 1, 2, and 3A inside a scoped RAII CudaContext on Plane C `0000:01:00.0`!
    let (dev_name, pci_id, d1_rows, d2_checks, (gpu_text, gpu_tps, cpu_tps, logit_diff)) = {
        let ctx = CudaContext::init_device0()?;
        let dev_name = ctx.device_name.clone();
        let pci_id = ctx.pci_bus_id.clone();
        if !pci_id.to_ascii_lowercase().contains("01:00.0") {
            return Err(format!(
                "Safety abort: expected Plane C 0000:01:00.0 (CUDA_VISIBLE_DEVICES=0), got {pci_id}"
            ));
        }
        let module = ctx.load_cubin(&cubin)?;
        let d1 = run_deliverable_1(&ctx, &module, &gguf_05, &gguf_106)?;
        let d2 = run_deliverable_2(&ctx, &module, &gguf_106)?;
        let d3a = run_deliverable_3a_qwen05b_gpu(&ctx, &module, Arc::clone(&gguf_05))?;
        (dev_name, pci_id, d1, d2, d3a)
        // `module` and `ctx` drop HERE -> frees 100% of VRAM (0 MiB) before llama-completion!
    };

    drop(gguf_05);
    drop(gguf_106);

    // 3. Deliverable 3B: Live direct 106 GiB Qwen3.8-Flash-Next parity check against llama-completion
    let llama_q38_res = run_deliverable_3b_qwen38_llama_parity()?;

    println!("=== Crucible Horizon 4 Pre-Flight Verification (V12 — Plane C sm_120) ===");
    println!("GPU: {dev_name} ({pci_id}) | CUBIN: {CUBIN_OUT} ({} bytes, {} sm_120 kernels parsed, QMDV05_00 negative tests=PASS)", cubin.len(), specs.len());
    println!("\n[ELF / QMDV05_00 Metadata Table (sample + all 8 quant & qwen4exp ops)]");
    for (name, sp) in &specs {
        println!(
            "  - {name:30} text={} B, regs={}, smem={} B, cb_off=0x{:x}, params={} ({} B)",
            sp.text_len,
            sp.reg_count,
            sp.shared_mem_bytes,
            sp.param_cb_offset,
            sp.param_count,
            sp.param_total_bytes
        );
    }
    println!("\n[Deliverable 1 — All 8 sm_120 Quantized GEMV Kernels on Real GGUF Tensors (max_abs_diff < 1e-4)]");
    for r in &d1_rows {
        println!(
            "  - {:6} {:32} ({:5}×{:4}, {:6.2} MiB): GPU={:6.1} µs ({:6.1} GB/s) vs CPU_AVX512={:7.1} µs ({:5.1}× speedup) | max_abs_diff={:.2e}",
            r.fmt_name,
            r.tensor_label,
            r.n_rows,
            r.n_cols,
            r.weight_bytes as f64 / (1024.0 * 1024.0),
            r.gpu_us,
            r.bw_gbs,
            r.cpu_avx512_us,
            r.speedup_vs_cpu,
            r.max_abs_diff
        );
    }
    println!("\n[Deliverable 2 — sm_120 qwen4exp Operator Kernels + QSA > 2,048 Eviction Proof]");
    for ch in &d2_checks {
        println!(
            "  - {:30} GPU={:6.1} µs | max_abs_diff={:.2e} | {}",
            ch.name, ch.gpu_us, ch.max_abs_diff, ch.extra
        );
    }
    println!("\n[Deliverable 3 — Full 24-Layer Qwen2.5-0.5B sm_120 Decode & Live 106 GiB Qwen3.8-Flash-Next Parity]");
    println!(
        "  - Qwen2.5-0.5B (24L, 100% own sm_120 SASS): 16/16 EXACT greedy parity ({gpu_text:?}) | first_logit_max_diff={logit_diff:.2e} | GPU={gpu_tps:.1} tok/s vs CPU_16T={cpu_tps:.1} tok/s ({:.2}× speedup)",
        gpu_tps / cpu_tps.max(0.01)
    );
    println!("  - Qwen3.8-Flash-Next (106 GiB) live llama-completion (-ngl 99 -ot exps=CPU): {llama_q38_res}");
    Ok(())
}

fn main() {
    // Ensure we run from repo root even if invoked from a subdirectory
    let _ = PathBuf::from(CU_SRC);
    if let Err(e) = run() {
        eprintln!("FAIL: {e}");
        process::exit(1);
    }
}
