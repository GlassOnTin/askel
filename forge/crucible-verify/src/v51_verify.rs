//! Crucible V51 Verification: Multi-Architecture (`sm_80+` Ampere / Ada / Hopper / Blackwell + PTX)
//! CUDA Fatbin & Pure-Rust `0 MiB`-VRAM `Qwen4` (`qwen4`/`qwen4exp`) Hybrid CPU Mode
//! (`crucible-v51-verify`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::nvml::NvmlProbe;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_runtime::gguf::{GgmlType, GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::qwen_engine::{argmax_f32, NeuralKvBranch, QwenModel};
use crucible_runtime::sha256::sha256_bytes;
use crucible_runtime::slab::SlabStore;
use crucible_serve::cli_ux::{discover_cuda_module, discover_model};
use crucible_serve::cpu_mux::{
    load_cpu_parked_from_nvme, park_cpu_branch, save_cpu_parked_to_nvme, wake_cpu_branch,
};
use crucible_serve::model_catalog::{
    evaluate_model_fit, is_blackwell_sm120_gpu_name, is_cuda_sm80_plus_gpu_name, FitTier,
    GpuCardInfo, HardwareProfile,
};
use crucible_serve::wasm_tool_store::WasmToolStore;
use serde_json::{json, Value};

const MIB: u64 = 1024 * 1024;

// Minimal GGUF v3 binary builder for headless CI verification of 2-shard fused `qwen4` CPU models.
enum KvVal {
    Str(String),
    U64(u64),
    F32(f32),
    U64Arr(Vec<u64>),
}

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    bytes: Vec<u8>,
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_v3(path: &Path, kvs: &[(&str, KvVal)], tensors: &[TensorSpec]) -> Result<(), String> {
    let mut hdr = Vec::with_capacity(4096);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (k, v) in kvs {
        push_gguf_str(&mut hdr, k);
        match v {
            KvVal::Str(s) => {
                hdr.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(&mut hdr, s);
            }
            KvVal::U64(u) => {
                hdr.extend_from_slice(&10u32.to_le_bytes());
                hdr.extend_from_slice(&u.to_le_bytes());
            }
            KvVal::F32(f) => {
                hdr.extend_from_slice(&6u32.to_le_bytes());
                hdr.extend_from_slice(&f.to_le_bytes());
            }
            KvVal::U64Arr(arr) => {
                hdr.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
                hdr.extend_from_slice(&10u32.to_le_bytes()); // U64 elem
                hdr.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for &x in arr {
                    hdr.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }

    let mut cur_off = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        cur_off = (cur_off + 31) & !31;
        offsets.push(cur_off);
        push_gguf_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
        hdr.extend_from_slice(&cur_off.to_le_bytes());
        cur_off += t.bytes.len() as u64;
    }

    while hdr.len() % 32 != 0 {
        hdr.push(0);
    }
    let data_base = hdr.len();
    hdr.resize(data_base + (cur_off as usize), 0);
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        let start = data_base + (off as usize);
        hdr[start..start + t.bytes.len()].copy_from_slice(&t.bytes);
    }
    fs::write(path, &hdr).map_err(|e| format!("write {}: {e}", path.display()))
}

fn f32_bytes_seeded(len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as i32 - (1 << 23)) as f32 / ((1 << 23) as f32);
        out.extend_from_slice(&(u * scale).to_le_bytes());
    }
    out
}

fn f16_ones_bytes(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&0x3C00u16.to_le_bytes()); // 1.0 in IEEE-754 F16
    }
    out
}

/// Build a tiny deterministic 2-shard `qwen4` GGUF (`4` trunk layers = `3x SSM + 1x FullAttn`,
/// `hc_mult=4`, fused `hc_*_down_inject`, fused `attn_qkv_gate`, fused `ssm_beta_alpha`, `F16` norms,
/// `blk.1` PLE with `per_layer_token_embd.weight` in sibling shard-2, and `2` MoE experts).
fn build_synthetic_2shard_qwen4(dir: &Path) -> Result<PathBuf, String> {
    let n_embd = 32usize;
    let vocab = 16usize;
    let hc_mult = 4usize;
    let hc_dim = n_embd * hc_mult; // 128
    let hc_lr = 8usize;
    let n_head = 2usize;
    let n_head_kv = 1usize;
    let head_dim = 32usize;
    let rope_dim = 16usize;
    let ssm_grp = 1usize;
    let ssm_state = 16usize;
    let ssm_tsr = 2usize;
    let ssm_inner = 32usize;
    let qkv_dim = 2 * ssm_grp * ssm_state + ssm_inner; // 64
    let ssm_k = 4usize;
    let n_exp = 2usize;
    let top_k = 1usize;
    let n_ff = 32usize;
    let idx_h = 2usize;
    let idx_dim = 32usize;
    let ple_h_per_ng = 2usize;
    let ple_hdim = 32usize;

    let shard1 = dir.join("tiny-qwen4-00001-of-00002.gguf");
    let shard2 = dir.join("tiny-qwen4-00002-of-00002.gguf");

    // Shard 2 holds `per_layer_token_embd.weight` (`[32, 32]` F32)
    write_gguf_v3(
        &shard2,
        &[("general.architecture", KvVal::Str("qwen4".into()))],
        &[TensorSpec {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![ple_hdim as u64, 32],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(ple_hdim * 32, 777, 0.05),
        }],
    )?;

    let kvs = vec![
        ("general.architecture", KvVal::Str("qwen4".into())),
        ("general.name", KvVal::Str("Tiny-Qwen4-2Shard".into())),
        ("qwen4.block_count", KvVal::U64(4)),
        ("qwen4.nextn_predict_layers", KvVal::U64(0)),
        ("qwen4.embedding_length", KvVal::U64(n_embd as u64)),
        ("qwen4.attention.head_count", KvVal::U64(n_head as u64)),
        ("qwen4.attention.head_count_kv", KvVal::U64(n_head_kv as u64)),
        ("qwen4.attention.key_length", KvVal::U64(head_dim as u64)),
        ("qwen4.rope.dimension_count", KvVal::U64(rope_dim as u64)),
        ("qwen4.rope.freq_base", KvVal::F32(1_000_000.0)),
        ("qwen4.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("qwen4.expert_count", KvVal::U64(n_exp as u64)),
        ("qwen4.expert_used_count", KvVal::U64(top_k as u64)),
        ("qwen4.expert_feed_forward_length", KvVal::U64(n_ff as u64)),
        ("qwen4.expert_shared_feed_forward_length", KvVal::U64(n_ff as u64)),
        ("qwen4.ssm.conv_kernel", KvVal::U64(ssm_k as u64)),
        ("qwen4.ssm.state_size", KvVal::U64(ssm_state as u64)),
        ("qwen4.ssm.group_count", KvVal::U64(ssm_grp as u64)),
        ("qwen4.ssm.time_step_rank", KvVal::U64(ssm_tsr as u64)),
        ("qwen4.ssm.inner_size", KvVal::U64(ssm_inner as u64)),
        ("qwen4.full_attention_interval", KvVal::U64(4)),
        ("qwen4.hyper_connection.count", KvVal::U64(hc_mult as u64)),
        ("qwen4.hyper_connection.low_rank", KvVal::U64(hc_lr as u64)),
        ("qwen4.attention.indexer.head_count", KvVal::U64(idx_h as u64)),
        ("qwen4.attention.indexer.key_length", KvVal::U64(idx_dim as u64)),
        ("qwen4.attention.indexer.top_k", KvVal::U64(16)),
        ("qwen4.attention.compress_ratios", KvVal::U64Arr(vec![0, 0, 0, 2])),
        ("qwen4.ple.layers", KvVal::U64Arr(vec![1])),
        ("qwen4.ple.ngram_size", KvVal::U64(3)),
        ("qwen4.ple.heads_per_ngram", KvVal::U64(ple_h_per_ng as u64)),
        ("qwen4.embedding_length_per_layer_input", KvVal::U64(ple_hdim as u64)),
        ("qwen4.ple.conv_kernel", KvVal::U64(4)),
        ("qwen4.ple.eos_token_id", KvVal::U64(15)),
        ("qwen4.ple.layer_multipliers", KvVal::U64Arr(vec![3, 5, 7])),
        ("qwen4.ple.head_offsets", KvVal::U64Arr(vec![0, 8, 16, 24])),
        ("qwen4.ple.head_vocab_sizes", KvVal::U64Arr(vec![8, 8, 8, 8])),
    ];

    let mut ts = vec![
        TensorSpec {
            name: "token_embd.weight".into(),
            dims: vec![n_embd as u64, vocab as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_embd * vocab, 1, 0.1),
        },
        TensorSpec {
            name: "output_hc_norm.weight".into(),
            dims: vec![hc_dim as u64],
            ggml_type: GgmlType::F16,
            bytes: f16_ones_bytes(hc_dim),
        },
        TensorSpec {
            name: "output_hc_down.weight".into(),
            dims: vec![hc_dim as u64, hc_lr as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(hc_dim * hc_lr, 2, 0.05),
        },
        TensorSpec {
            name: "output_hc_up.weight".into(),
            dims: vec![hc_lr as u64, hc_dim as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(hc_lr * hc_dim, 3, 0.05),
        },
        TensorSpec {
            name: "output.weight".into(),
            dims: vec![n_embd as u64, vocab as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_embd * vocab, 4, 0.1),
        },
        // blk.1 PLE weights (`F16` ple_conv1d exercises multi-type norm/conv conversion!)
        TensorSpec {
            name: "blk.1.ple_key.weight".into(),
            dims: vec![(4 * ple_hdim) as u64, hc_dim as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded((4 * ple_hdim) * hc_dim, 10, 0.05),
        },
        TensorSpec {
            name: "blk.1.ple_value.weight".into(),
            dims: vec![(4 * ple_hdim) as u64, n_embd as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded((4 * ple_hdim) * n_embd, 11, 0.05),
        },
        TensorSpec {
            name: "blk.1.ple_norm_key.weight".into(),
            dims: vec![hc_dim as u64],
            ggml_type: GgmlType::F16,
            bytes: f16_ones_bytes(hc_dim),
        },
        TensorSpec {
            name: "blk.1.ple_norm_query.weight".into(),
            dims: vec![hc_dim as u64],
            ggml_type: GgmlType::F16,
            bytes: f16_ones_bytes(hc_dim),
        },
        TensorSpec {
            name: "blk.1.ple_norm_conv.weight".into(),
            dims: vec![hc_dim as u64],
            ggml_type: GgmlType::F16,
            bytes: f16_ones_bytes(hc_dim),
        },
        TensorSpec {
            name: "blk.1.ple_conv1d.weight".into(),
            dims: vec![4, hc_dim as u64],
            ggml_type: GgmlType::F16,
            bytes: f16_ones_bytes(4 * hc_dim),
        },
    ];

    for il in 0..4usize {
        let base_seed = 100 + (il as u64) * 30;
        // Fused `hc_{attn,ffn}_down_inject.weight`!
        for tag in ["attn", "ffn"] {
            let s = base_seed + if tag == "attn" { 0 } else { 5 };
            ts.push(TensorSpec {
                name: format!("blk.{il}.hc_{tag}_norm.weight"),
                dims: vec![hc_dim as u64],
                ggml_type: GgmlType::F16,
                bytes: f16_ones_bytes(hc_dim),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.hc_{tag}_down_inject.weight"),
                dims: vec![hc_dim as u64, (hc_lr + hc_mult) as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(hc_dim * (hc_lr + hc_mult), s + 1, 0.04),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.hc_{tag}_up.weight"),
                dims: vec![hc_lr as u64, hc_dim as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(hc_lr * hc_dim, s + 2, 0.04),
            });
        }

        if il < 3 {
            // Fused `attn_qkv_gate.weight` and fused `ssm_beta_alpha.weight`!
            ts.push(TensorSpec {
                name: format!("blk.{il}.attn_qkv_gate.weight"),
                dims: vec![n_embd as u64, (qkv_dim + ssm_inner) as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(n_embd * (qkv_dim + ssm_inner), base_seed + 10, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.ssm_beta_alpha.weight"),
                dims: vec![n_embd as u64, (2 * ssm_tsr) as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(n_embd * 2 * ssm_tsr, base_seed + 11, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.ssm_conv1d.weight"),
                dims: vec![ssm_k as u64, qkv_dim as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(ssm_k * qkv_dim, base_seed + 12, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.ssm_a"),
                dims: vec![ssm_tsr as u64],
                ggml_type: GgmlType::F32,
                bytes: [-0.5f32, -0.8f32]
                    .iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect(),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.ssm_dt.bias"),
                dims: vec![ssm_tsr as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(ssm_tsr, base_seed + 13, 0.02),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.ssm_norm.weight"),
                dims: vec![ssm_state as u64],
                ggml_type: GgmlType::F16,
                bytes: f16_ones_bytes(ssm_state),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.ssm_out.weight"),
                dims: vec![ssm_inner as u64, n_embd as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(ssm_inner * n_embd, base_seed + 14, 0.05),
            });
        } else {
            let q_dim = n_head * head_dim;
            let kv_dim = n_head_kv * head_dim;
            ts.push(TensorSpec {
                name: format!("blk.{il}.attn_q.weight"),
                dims: vec![n_embd as u64, (2 * q_dim) as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(n_embd * 2 * q_dim, base_seed + 15, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.attn_k.weight"),
                dims: vec![n_embd as u64, kv_dim as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(n_embd * kv_dim, base_seed + 16, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.attn_v.weight"),
                dims: vec![n_embd as u64, kv_dim as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(n_embd * kv_dim, base_seed + 17, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.attn_q_norm.weight"),
                dims: vec![head_dim as u64],
                ggml_type: GgmlType::F16,
                bytes: f16_ones_bytes(head_dim),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.attn_k_norm.weight"),
                dims: vec![head_dim as u64],
                ggml_type: GgmlType::F16,
                bytes: f16_ones_bytes(head_dim),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.attn_output.weight"),
                dims: vec![q_dim as u64, n_embd as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(q_dim * n_embd, base_seed + 18, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.indexer.q_proj.weight"),
                dims: vec![n_embd as u64, (idx_h * idx_dim) as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(n_embd * idx_h * idx_dim, base_seed + 19, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.indexer.k_proj.weight"),
                dims: vec![n_embd as u64, idx_dim as u64],
                ggml_type: GgmlType::F32,
                bytes: f32_bytes_seeded(n_embd * idx_dim, base_seed + 20, 0.05),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.indexer.q_norm.weight"),
                dims: vec![idx_dim as u64],
                ggml_type: GgmlType::F16,
                bytes: f16_ones_bytes(idx_dim),
            });
            ts.push(TensorSpec {
                name: format!("blk.{il}.indexer.k_norm.weight"),
                dims: vec![idx_dim as u64],
                ggml_type: GgmlType::F16,
                bytes: f16_ones_bytes(idx_dim),
            });
        }

        // MoE tensors (`2` routed experts + `1` shared expert)
        ts.push(TensorSpec {
            name: format!("blk.{il}.ffn_gate_inp.weight"),
            dims: vec![n_embd as u64, n_exp as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_embd * n_exp, base_seed + 21, 0.05),
        });
        ts.push(TensorSpec {
            name: format!("blk.{il}.ffn_gate_exps.weight"),
            dims: vec![n_embd as u64, n_ff as u64, n_exp as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_embd * n_ff * n_exp, base_seed + 22, 0.05),
        });
        ts.push(TensorSpec {
            name: format!("blk.{il}.ffn_up_exps.weight"),
            dims: vec![n_embd as u64, n_ff as u64, n_exp as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_embd * n_ff * n_exp, base_seed + 23, 0.05),
        });
        ts.push(TensorSpec {
            name: format!("blk.{il}.ffn_down_exps.weight"),
            dims: vec![n_ff as u64, n_embd as u64, n_exp as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_ff * n_embd * n_exp, base_seed + 24, 0.05),
        });
        ts.push(TensorSpec {
            name: format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            dims: vec![n_embd as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_embd, base_seed + 25, 0.05),
        });
        ts.push(TensorSpec {
            name: format!("blk.{il}.ffn_gate_shexp.weight"),
            dims: vec![n_embd as u64, n_ff as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_embd * n_ff, base_seed + 26, 0.05),
        });
        ts.push(TensorSpec {
            name: format!("blk.{il}.ffn_up_shexp.weight"),
            dims: vec![n_embd as u64, n_ff as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_embd * n_ff, base_seed + 27, 0.05),
        });
        ts.push(TensorSpec {
            name: format!("blk.{il}.ffn_down_shexp.weight"),
            dims: vec![n_ff as u64, n_embd as u64],
            ggml_type: GgmlType::F32,
            bytes: f32_bytes_seeded(n_ff * n_embd, base_seed + 28, 0.05),
        });
    }

    write_gguf_v3(&shard1, &kvs, &ts)?;
    Ok(shard1)
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. Multi-architecture `sm_80+` GPU classification & `Qwen4` CPU fallback
    for sm80_plus in [
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA GeForce RTX 3090",
        "NVIDIA GeForce RTX 4090",
        "NVIDIA L40S",
        "NVIDIA RTX 6000 Ada Generation",
        "NVIDIA H100 80GB HBM3",
        "NVIDIA H200",
        "NVIDIA GeForce RTX 5090",
        "NVIDIA RTX PRO 6000 Blackwell",
    ] {
        if !is_cuda_sm80_plus_gpu_name(sm80_plus) {
            return Err(format!("Gate 1 FAIL: rejected sm_80+ GPU '{sm80_plus}'"));
        }
    }
    for pre_ampere in [
        "NVIDIA GeForce GTX 1080 Ti",
        "NVIDIA GeForce GTX 1660 Super",
        "NVIDIA GeForce RTX 2080 Ti",
        "Tesla T4",
        "Tesla V100-SXM2-32GB",
        "Tesla P100-PCIE-16GB",
    ] {
        if is_cuda_sm80_plus_gpu_name(pre_ampere) {
            return Err(format!("Gate 1 FAIL: accepted pre-sm_80 GPU '{pre_ampere}'"));
        }
    }
    if !is_blackwell_sm120_gpu_name("NVIDIA GeForce RTX 5090")
        || is_blackwell_sm120_gpu_name("NVIDIA GeForce RTX 4090")
    {
        return Err("Gate 1 FAIL: is_blackwell_sm120_gpu_name regression".into());
    }

    // Verify `evaluate_model_fit` routes `Qwen4-35B-A3B` to `gpu` on 1x A100 80GB / 2x RTX 3090,
    // AND routes `Qwen4-35B-A3B` to `cpu` (`0 MiB VRAM`) on a 64 GiB CPU-only workstation!
    let hw_a100 = HardwareProfile {
        cpu_model: "EPYC".into(),
        logical_threads: 32,
        avx512_vnni: true,
        avx2: true,
        ram_total_mib: 128_000,
        ram_avail_mib: 96_000,
        cgroup_mem_max_mib: None,
        gpus: vec![GpuCardInfo {
            index: 0,
            pci_bus_id: "0000:01:00.0".into(),
            name: "NVIDIA A100-SXM4-80GB".into(),
            vram_total_mib: 81_559,
            vram_used_mib: 0,
            sm_120_capable: is_cuda_sm80_plus_gpu_name("NVIDIA A100-SXM4-80GB"),
            pcie_link_width: Some(16),
        }],
        cubin_available: true,
    };
    let fit_a100 = evaluate_model_fit(23_572 * MIB, 11_151 * MIB, true, "35B", &hw_a100);
    if fit_a100.backend != "gpu" || fit_a100.tier != FitTier::Optimal {
        return Err(format!("Gate 1 FAIL: A100 80GB fit mismatch: {fit_a100:?}"));
    }

    let hw_cpu_64g = HardwareProfile {
        cpu_model: "Ryzen".into(),
        logical_threads: 16,
        avx512_vnni: true,
        avx2: true,
        ram_total_mib: 65_536,
        ram_avail_mib: 56_000,
        cgroup_mem_max_mib: None,
        gpus: vec![],
        cubin_available: false,
    };
    let fit_cpu_q4 = evaluate_model_fit(23_572 * MIB, 11_151 * MIB, true, "35B", &hw_cpu_q4_ref(&hw_cpu_64g));
    if fit_cpu_q4.backend != "cpu" || !fit_cpu_q4.tier.is_runnable() {
        return Err(format!(
            "Gate 1 FAIL: 64 GiB CPU-only host did not mark Qwen4 runnable on CPU: {fit_cpu_q4:?}"
        ));
    }

    // 2. End-to-end synthetic 2-shard `qwen4` (`SSM + FullAttn + MoE + PLE`) through `QwenModel`,
    // CoW `fork()`, `park_cpu_branch` (`0` live slabs), and `CRUCCPU\0 + CRUCHYB1` NVMe cold wake!
    let shard1_path = build_synthetic_2shard_qwen4(tmp)?;
    let gguf = Arc::new(GgufFile::open(&shard1_path)?);
    let model = QwenModel::from_gguf(Arc::clone(&gguf), 4)?;
    let slabs = Arc::new(SlabStore::new(4 * 1024 * 1024, None)?);
    let mut br = NeuralKvBranch::new(
        Arc::clone(&slabs),
        model.cfg.n_layer,
        model.cfg.n_kv_embd,
    );
    let prompt_ids = [1u32, 2, 3, 4, 5, 6];
    let _ = model.prefill(&prompt_ids, &mut br)?;

    let mut fork_br = br.fork()?;
    let ref_logits = model.forward_token(7, &mut fork_br)?;
    let _ = fork_br.release_all()?;

    let parked = park_cpu_branch(br)?;
    if slabs.stats().live_slab_count != 0 {
        return Err(format!(
            "Gate 1 FAIL: park_cpu_branch leaked {} slabs",
            slabs.stats().live_slab_count
        ));
    }

    let snap_path = tmp.join("tiny-qwen4.cruccpu");
    let m_sha = sha256_bytes(b"tiny-qwen4-2shard");
    let l_sha = sha256_bytes(b"tiny-ledger");
    let _ = save_cpu_parked_to_nvme(&parked, &snap_path, m_sha, l_sha)
        .map_err(|e| format!("save_cpu_parked_to_nvme: {e:?}"))?;
    let loaded_parked = load_cpu_parked_from_nvme(&snap_path, m_sha, l_sha)
        .map_err(|e| format!("load_cpu_parked_from_nvme: {e:?}"))?;
    let mut woke_br = wake_cpu_branch(&loaded_parked, Arc::clone(&slabs))?;
    let woke_logits = model.forward_token(7, &mut woke_br)?;
    let wake_diff = max_abs_diff_f32(&ref_logits, &woke_logits);
    if wake_diff != 0.0 {
        return Err(format!(
            "Gate 1 FAIL: Qwen4 CPU NVMe CRUCHYB1 cold-wake diff {wake_diff:.3e} != 0.0"
        ));
    }
    let _ = woke_br.release_all()?;
    if slabs.stats().live_slab_count != 0 {
        return Err("Gate 1 FAIL: woke_br release_all leaked slabs".into());
    }

    // 3. Audit `qwen4_cuda.fatbin` when present on host (`0xBA55ED50` magic + 5 SASS arches + PTX)
    let mut fatbin_arches = Vec::new();
    if let Some(mod_path) = discover_cuda_module() {
        if mod_path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.ends_with(".fatbin"))
        {
            let fb = fs::read(&mod_path).map_err(|e| e.to_string())?;
            if fb.len() < 16 || u32::from_le_bytes([fb[0], fb[1], fb[2], fb[3]]) != 0xBA55_ED50 {
                return Err(format!(
                    "Gate 1 FAIL: invalid CUDA fatbin header magic in {}",
                    mod_path.display()
                ));
            }
            if Path::new("/usr/local/cuda/bin/cuobjdump").is_file() {
                let out = Command::new("/usr/local/cuda/bin/cuobjdump")
                    .args(["--list-elf", "--list-ptx"])
                    .arg(&mod_path)
                    .output()
                    .map_err(|e| e.to_string())?;
                let text = String::from_utf8_lossy(&out.stdout);
                for arch in ["sm_80", "sm_86", "sm_89", "sm_90", "sm_120", ".ptx"] {
                    if !text.contains(arch) {
                        return Err(format!(
                            "Gate 1 FAIL: qwen4_cuda.fatbin missing '{arch}' in cuobjdump:\n{text}"
                        ));
                    }
                    fatbin_arches.push(arch.to_string());
                }
            }
        }
    }

    // 4. `/proc/self/maps` audit: 0 RWX, 0 libcuda, 0 libpython
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] sm80_plus_classifier=OK | cpu_qwen4_2shard_wake_diff={wake_diff:.3e} | fatbin_targets={fatbin_arches:?} | rwxp=0 libcuda=0"
    );

    Ok(json!({
        "gate1_pass": true,
        "a100_fit_backend": fit_a100.backend,
        "cpu_64g_qwen4_backend": fit_cpu_q4.backend,
        "synthetic_qwen4_nvme_wake_diff": wake_diff,
        "fatbin_targets": fatbin_arches,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

#[inline]
fn hw_cpu_q4_ref(hw: &HardwareProfile) -> &HardwareProfile {
    hw
}

fn run_gate2_fatbin_gpu_vs_cpu_qwen4_parity(tmp: &Path) -> Result<Value, String> {
    let disc = discover_model(true, None)?;
    let fatbin_path = discover_cuda_module().ok_or("missing qwen4_cuda.fatbin for Gate 2")?;
    let fatbin_name = fatbin_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("qwen4_cuda.fatbin")
        .to_string();
    if !fatbin_name.ends_with(".fatbin") {
        return Err(format!(
            "Gate 2 FAIL: expected discover_cuda_module() to select qwen4_cuda.fatbin, got {fatbin_name}"
        ));
    }
    let fatbin_bytes = fs::read(&fatbin_path).map_err(|e| format!("read fatbin: {e}"))?;
    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let eos_id = tok.eos_token_id;

    let prompt = "<|im_start|>user\nWhat is 6 * 7? Answer with digits only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let ids = tok.encode(prompt, true);

    // 2. Run on 1x RTX 5090 loaded directly from 5-arch `qwen4_cuda.fatbin`:
    //    - Capture live attached NVML `compute_cap` (`nvmlDeviceGetCudaComputeCapability`)
    //    - Measure exact IEEE-754 FP32 prefill logits (`MMQ=off, MMVQ=off`) for 0.99999+ CPU parity
    //    - Measure production INT8 Tensor Core `MMQ`/`MMVQ` prefill + decode speed & greedy answer
    let (gpu0_cc, gpu_fp32_logits, gpu_mmq_logits, gpu_tokens, gpu_tok_s, gpu_load_s) = {
        let t_load = Instant::now();
        let ctx0 = CudaContext::init_device_allow_all(0, "")?;
        let attached_nvml = NvmlProbe::snapshot()?;
        let cc = attached_nvml.first().and_then(|g| g.compute_cap);
        let mod0 = ctx0.load_cubin(&fatbin_bytes)?;
        let mut gpu_eng = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
        let _ = gpu_eng.prewarm_hot_cache()?;
        let load_s = t_load.elapsed().as_secs_f64();

        let mut engine = ServerEngine::Single(gpu_eng);
        let mut pools = ServerPools::Single(GpuSlabPool::new());

        // Reference FP32 pass (`MMQ=off, MMVQ=off`) for bit-near cross-device parity vs CPU FP32
        if let ServerEngine::Single(ref mut e) = engine {
            e.set_use_mmq(false);
            e.set_use_mmvq(false);
        }
        let mut br_ref = engine.new_branch(&mut pools)?;
        let (_, fp32_logits_opt) =
            engine.prefill_tokens_batched(&ids, true, true, &mut pools, &mut br_ref)?;
        let fp32_logits = fp32_logits_opt.ok_or("missing GPU FP32 prefill logits")?;
        br_ref.release(&mut pools);
        if pools.live_slabs().0 != 0 {
            return Err("Gate 2 FAIL: leaked GPU FP32 reference slabs".into());
        }

        // Production INT8 `MMQ`/`MMVQ` pass
        if let ServerEngine::Single(ref mut e) = engine {
            e.set_use_mmq(true);
            e.set_use_mmvq(true);
        }
        let mut br = engine.new_branch(&mut pools)?;
        let (step0, p_logits_opt) =
            engine.prefill_tokens_batched(&ids, true, true, &mut pools, &mut br)?;
        let p_logits = p_logits_opt.ok_or("missing GPU MMQ prefill logits")?;

        let mut gen = Vec::new();
        let mut cur_tok = step0.next_token;
        gen.push(cur_tok);
        let t_dec = Instant::now();
        for _ in 0..7 {
            if cur_tok == eos_id {
                break;
            }
            let st = engine.forward_token(cur_tok, true, &mut pools, &mut br)?;
            cur_tok = st.next_token;
            gen.push(cur_tok);
        }
        let dec_steps = gen.len().saturating_sub(1).max(1);
        let tok_s = (dec_steps as f64) / t_dec.elapsed().as_secs_f64();
        br.release(&mut pools);
        if pools.live_slabs().0 != 0 {
            return Err("Gate 2 FAIL: leaked GPU slabs".into());
        }
        (cc, fp32_logits, p_logits, gen, tok_s, load_s)
    };
    if !matches!(gpu0_cc, Some((maj, _)) if maj >= 8) {
        return Err(format!(
            "Gate 2 FAIL: expected live NVML compute_cap >= (8, 0), got {gpu0_cc:?}"
        ));
    }
    let gpu_text = tok.decode(&gpu_tokens);

    // 3. Run the EXACT SAME `23 GiB` `Qwen4-35B-A3B-UD-Q4_K_XL` on 0 MiB VRAM Pure-Rust CPU!
    let cpu_gguf = Arc::new(GgufFile::open(&disc.path)?);
    let t_cpu_load = Instant::now();
    let cpu_model = QwenModel::from_gguf(cpu_gguf, 16)?;
    let cpu_load_ms = t_cpu_load.elapsed().as_secs_f64() * 1000.0;

    let slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
    let mut cpu_br = NeuralKvBranch::new(
        Arc::clone(&slabs),
        cpu_model.cfg.n_layer,
        cpu_model.cfg.n_kv_embd,
    );
    let cpu_prefill_logits = cpu_model.prefill(&ids, &mut cpu_br)?;

    let cos_fp32 = cosine_sim_f32(&gpu_fp32_logits, &cpu_prefill_logits);
    let cos_mmq = cosine_sim_f32(&gpu_mmq_logits, &cpu_prefill_logits);
    if cos_fp32 < 0.9999 {
        return Err(format!(
            "Gate 2 FAIL: GPU fatbin FP32 vs CPU Qwen4 logit cosine {cos_fp32:.6} < 0.9999"
        ));
    }
    if cos_mmq < 0.97 {
        return Err(format!(
            "Gate 2 FAIL: GPU fatbin INT8 MMQ vs CPU Qwen4 logit cosine {cos_mmq:.6} < 0.97"
        ));
    }

    // Verify CoW fork + CRUCHYB1 NVMe roundtrip on real 23 GiB Qwen4-35B-A3B!
    let mut cpu_fork = cpu_br.fork()?;
    let first_tok = argmax_f32(&cpu_prefill_logits);
    let t_step1 = Instant::now();
    let fork_step1_logits = cpu_model.forward_token(first_tok, &mut cpu_fork)?;
    let cpu_tok_s = 1.0 / t_step1.elapsed().as_secs_f64();
    let _ = cpu_fork.release_all()?;

    let parked_real = park_cpu_branch(cpu_br)?;
    let snap_real = tmp.join("real-qwen4.cruccpu");
    let m_sha = sha256_bytes(b"qwen4-35b-a3b");
    let l_sha = sha256_bytes(prompt.as_bytes());
    let _ = save_cpu_parked_to_nvme(&parked_real, &snap_real, m_sha, l_sha)
        .map_err(|e| format!("save real Qwen4 CPU snap: {e:?}"))?;
    let loaded_real = load_cpu_parked_from_nvme(&snap_real, m_sha, l_sha)
        .map_err(|e| format!("load real Qwen4 CPU snap: {e:?}"))?;
    let mut woke_real = wake_cpu_branch(&loaded_real, Arc::clone(&slabs))?;
    let woke_step1_logits = cpu_model.forward_token(first_tok, &mut woke_real)?;
    let real_wake_diff = max_abs_diff_f32(&fork_step1_logits, &woke_step1_logits);
    if real_wake_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL: real Qwen4-35B-A3B CPU NVMe wake diff {real_wake_diff:.3e} != 0.0"
        ));
    }

    let mut cpu_tokens = vec![first_tok, argmax_f32(&woke_step1_logits)];
    while *cpu_tokens.last().unwrap() != eos_id && cpu_tokens.len() < gpu_tokens.len() {
        let prev = *cpu_tokens.last().unwrap();
        let l = cpu_model.forward_token(prev, &mut woke_real)?;
        cpu_tokens.push(argmax_f32(&l));
    }
    let _ = woke_real.release_all()?;
    if slabs.stats().live_slab_count != 0 {
        return Err("Gate 2 FAIL: leaked CPU slabs after real Qwen4 run".into());
    }
    let cpu_text = tok.decode(&cpu_tokens);
    if !gpu_text.contains("42") || !cpu_text.contains("42") {
        return Err(format!(
            "Gate 2 FAIL: expected '42' from both GPU fatbin ({gpu_text:?}) and CPU Qwen4 ({cpu_text:?})"
        ));
    }

    println!(
        "[Gate 2 PASS] nvml_cc={gpu0_cc:?} | fatbin={fatbin_name} ({:.1} MiB) gpu_load={gpu_load_s:.2}s gpu_tok_s={gpu_tok_s:.1} ({gpu_text:?}) | cpu_qwen4_load={cpu_load_ms:.1}ms cpu_tok_s={cpu_tok_s:.2} ({cpu_text:?}) | fp32_cos={cos_fp32:.6} mmq_cos={cos_mmq:.6} | cpu_nvme_wake_diff={real_wake_diff:.3e}",
        fatbin_bytes.len() as f64 / (1024.0 * 1024.0),
    );

    Ok(json!({
        "gate2_pass": true,
        "nvml_compute_cap": gpu0_cc,
        "fatbin_path": fatbin_name,
        "fatbin_bytes": fatbin_bytes.len(),
        "gpu_load_s": gpu_load_s,
        "gpu_decode_tok_s": gpu_tok_s,
        "gpu_answer": gpu_text.trim(),
        "cpu_load_ms": cpu_load_ms,
        "cpu_decode_tok_s": cpu_tok_s,
        "cpu_answer": cpu_text.trim(),
        "gpu_fp32_vs_cpu_logit_cosine": cos_fp32,
        "gpu_mmq_vs_cpu_logit_cosine": cos_mmq,
        "cpu_nvme_wake_diff": real_wake_diff,
    }))
}

fn main() -> Result<(), String> {
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live 5-Arch CUDA Fatbin + 0-VRAM Pure-Rust Qwen4 Cross-Device Parity"
    };
    println!("=== Crucible V51 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v51-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_fatbin_gpu_vs_cpu_qwen4_parity(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v51-after-cpu.json"
    } else {
        "/tmp/v51-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V51",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V51 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
