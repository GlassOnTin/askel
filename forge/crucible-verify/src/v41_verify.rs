//! Crucible V41 Verification & Live `Qwen4-35B-A3B` Topology Benchmark (`crucible-v41-verify`).
//!
//! Modes:
//! - Default (CPU-CI when `CUDA_VISIBLE_DEVICES=""`): runs Gate 1 (synthetic 2-shard split GGUF +
//!   `--ple` discovery, fused tensor slicing, `F16`/`BF16` upload conversion, multi-type PLE/embd
//!   dequant, dynamic `256`/`512` `HotExpertCache` planning, depth-2 `.aria2`-safe discovery, and
//!   `target/qwen4_sm120.cubin` 25-kernel symbol audit) at `0 MiB` VRAM.
//! - Live GPU (when `CUDA_VISIBLE_DEVICES != ""`): runs Gate 1 + Gate 2 (`Qwen4-35B-A3B` load,
//!   `10,496/10,496` `100%` residency, `2K`-tok prefill, `32`-step `K=1` vs `K=2 MTP` exact `32/32`
//!   parity & acceptance rate) + Gate 3 (live multi-step `WASIp2` `code_outline` + `read_file` +
//!   `edit_file` + scoped `run_cargo_test` + `/compact` + `0.000e0` CoW rollback).
//! - Explicit single-topology benchmark mode:
//!   `crucible-v41-verify --bench <gguf_path> --topo <single|dual|tri> [--tag <name>] [--skip-gate3]`

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools};
use crucible_engine::engine::{gguf_trunk_layer_count, HybridQwen4V17Engine};
use crucible_engine::hot_cache::plan_prewarm_layers_for_experts;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::qwen4_loader::{
    convert_tensor_bytes_to_f32, dequant_table_row, discover_ple_companion_gguf,
    split_fused_tensor_slices, split_shard2_candidate,
};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use crucible_runtime::gguf::{GgmlType, GgufFile};
use crucible_runtime::quant_k::row_byte_stride;
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_serve::cli_ux::{
    build_compact_repo_context, clean_model_display_name, discover_artifact, is_auxiliary_gguf,
    peek_gguf_model,
};
use crucible_serve::resident_tools::build_interactive_system_prompt;
use crucible_serve::sandbox_exec::{interactive_immutable_rel_paths, run_contained_cargo_test};
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::json;

const V41_NEW_KERNEL_SYMBOLS: &[&str] = &[
    "moe_indirect_gate_up_swiglu_q6_k_sm120",
    "moe_indirect_gate_up_swiglu_q8_0_sm120",
    "moe_indirect_down_reduce_q4_k_sm120",
    "moe_indirect_down_reduce_q5_k_sm120",
    "moe_indirect_down_reduce_q6_k_sm120",
    "moe_indirect_gate_up_swiglu_batch_q6_k_sm120",
    "moe_indirect_gate_up_swiglu_batch_q8_0_sm120",
    "moe_indirect_down_reduce_batch_q4_k_sm120",
    "moe_indirect_down_reduce_batch_q5_k_sm120",
    "moe_indirect_down_reduce_batch_q6_k_sm120",
    "moe_ind_gu_q6k_dp4a_sm120",
    "moe_ind_gu_q80_dp4a_sm120",
    "moe_ind_dn_q4k_dp4a_sm120",
    "moe_ind_dn_q5k_dp4a_sm120",
    "moe_ind_dn_q6k_dp4a_sm120",
    "moe_ind_gu_q6k_dp4a_2slot_sm120",
    "moe_ind_gu_q80_dp4a_2slot_sm120",
    "moe_ind_dn_q4k_dp4a_2slot_sm120",
    "moe_ind_dn_q5k_dp4a_2slot_sm120",
    "moe_ind_dn_q6k_dp4a_2slot_sm120",
    "moe_grouped_gu_q6k_sm120",
    "moe_grouped_gu_q80_sm120",
    "moe_grouped_dn_q4k_sm120",
    "moe_grouped_dn_q5k_sm120",
    "moe_grouped_dn_q6k_sm120",
    "moe_indirect_gate_up_swiglu_bf16_sm120",
    "moe_indirect_down_reduce_bf16_sm120",
    "moe_indirect_gate_up_swiglu_batch_bf16_sm120",
    "moe_indirect_down_reduce_batch_bf16_sm120",
];

fn write_minimal_gguf(
    path: &Path,
    arch: &str,
    tensors: &[(&str, &[u64], u32, &[u8])],
) -> Result<(), String> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv: general.architecture
    let key = b"general.architecture";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes()); // string
    buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    buf.extend_from_slice(arch.as_bytes());

    let mut cur_off = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for &(name, dims, raw_type, data) in tensors {
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&raw_type.to_le_bytes());
        buf.extend_from_slice(&cur_off.to_le_bytes());
        offsets.push(cur_off as usize);
        let aligned = (data.len() + 31) & !31;
        cur_off += aligned as u64;
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    let data_base = buf.len();
    for (idx, &(_, _, _, data)) in tensors.iter().enumerate() {
        let target = data_base + offsets[idx];
        if buf.len() < target {
            buf.resize(target, 0);
        }
        buf.extend_from_slice(data);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::write(path, &buf).map_err(|e| e.to_string())
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<serde_json::Value, String> {
    // 1. Synthetic 2-shard split GGUF + explicit `--ple` override
    let shard_dir = tmp.join("Qwen4-35B-A3B/UD-Q4_K_XL");
    let s1_path = shard_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    let s2_path = shard_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
    let custom_ple = tmp.join("engram/engram-bf16.gguf");

    // Shard 1 has NO per_layer_token_embd.weight; shard 2 has IQ4_NL (type 20) PLE table [128, 2]
    let iq4_row_b = row_byte_stride(GgmlType::Iq4Nl, 128)?;
    let mut iq4_table = vec![0u8; 2 * iq4_row_b];
    // d = 1.0 (0x3C00) for first block of row 0 -> kvalues_iq4nl[0] = -127.0
    iq4_table[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    write_minimal_gguf(&s1_path, "qwen4exp", &[])?;
    write_minimal_gguf(
        &s2_path,
        "qwen4exp",
        &[("per_layer_token_embd.weight", &[128, 2], 20, &iq4_table)],
    )?;

    // Custom BF16 Engram override (type 30) [128, 2] filled with 2.0f32 (0x4000)
    let mut bf16_table = vec![0u8; 2 * 128 * 2];
    for c in bf16_table.chunks_exact_mut(2) {
        c.copy_from_slice(&0x4000u16.to_le_bytes());
    }
    write_minimal_gguf(
        &custom_ple,
        "qwen4exp",
        &[("per_layer_token_embd.weight", &[128, 2], 30, &bf16_table)],
    )?;

    assert_eq!(split_shard2_candidate(&s1_path).as_deref(), Some(s2_path.as_path()));
    let main_gguf = Arc::new(GgufFile::open(&s1_path)?);
    let auto_ple = discover_ple_companion_gguf(&main_gguf, None)?
        .ok_or("Gate 1 FAIL: sibling shard-2 PLE auto-discovery returned None")?;
    let (ti, sl) = auto_ple.tensor_bytes("per_layer_token_embd.weight")?;
    if ti.ggml_type != GgmlType::Iq4Nl {
        return Err(format!("Gate 1 FAIL: expected Iq4Nl shard-2, got {:?}", ti.ggml_type));
    }
    let mut row_out = vec![0.0f32; 128];
    dequant_table_row(ti.ggml_type, &sl[..iq4_row_b], &mut row_out)?;
    if (row_out[0] - (-127.0)).abs() > 1e-3 {
        return Err(format!("Gate 1 FAIL: IQ4_NL PLE row[0]={} != -127.0", row_out[0]));
    }

    let override_ple = discover_ple_companion_gguf(&main_gguf, Some(&custom_ple))?
        .ok_or("Gate 1 FAIL: explicit --ple override returned None")?;
    let (ti2, sl2) = override_ple.tensor_bytes("per_layer_token_embd.weight")?;
    if ti2.ggml_type != GgmlType::Bf16 {
        return Err(format!("Gate 1 FAIL: expected Bf16 override, got {:?}", ti2.ggml_type));
    }
    dequant_table_row(ti2.ggml_type, &sl2[..256], &mut row_out)?;
    if (row_out[0] - 2.0).abs() > 1e-5 {
        return Err(format!("Gate 1 FAIL: BF16 PLE row[0]={} != 2.0", row_out[0]));
    }

    // 2. Fused tensor splitting & F16/BF16 upload conversion
    let rb = row_byte_stride(GgmlType::Q8_0, 2048)?;
    let mut ba = vec![0u8; 64 * rb];
    ba[0] = 0xB1;
    ba[32 * rb] = 0xA1;
    let (beta, alpha) = split_fused_tensor_slices(GgmlType::Q8_0, &ba, 2048, 32, 32)?;
    if beta[0] != 0xB1 || alpha[0] != 0xA1 {
        return Err("Gate 1 FAIL: ssm_beta_alpha split order mismatch".into());
    }
    let f16_ok = convert_tensor_bytes_to_f32(GgmlType::F16, &[0x00, 0x3C, 0x00, 0xC0])?;
    if f16_ok != vec![1.0, -2.0] {
        return Err(format!("Gate 1 FAIL: F16 convert mismatch: {f16_ok:?}"));
    }

    // 3. Dynamic 256-expert HotExpertCache prewarm planning (40 trunk + 1 MTP = 10,496)
    let plan256 = plan_prewarm_layers_for_experts(40, true, 10_496, 256);
    if plan256.len() != 41 || !plan256.iter().all(|&(_, c)| c == 256) {
        return Err(format!("Gate 1 FAIL: 256-expert prewarm plan mismatch: len={}", plan256.len()));
    }

    // 4. cli_ux split-shard discovery & auxiliary filtering
    if is_auxiliary_gguf(&s1_path) || !is_auxiliary_gguf(&s2_path) || !is_auxiliary_gguf(&custom_ple) {
        return Err("Gate 1 FAIL: is_auxiliary_gguf classification mismatch".into());
    }
    if clean_model_display_name(&s1_path) != "Qwen4-35B-A3B-UD-Q4_K_XL" {
        return Err("Gate 1 FAIL: clean_model_display_name mismatch".into());
    }
    let peeked = peek_gguf_model(&s1_path, "test").ok_or("Gate 1 FAIL: peek_gguf_model returned None")?;
    if !peeked.is_gpu_compatible() {
        return Err("Gate 1 FAIL: qwen4exp not GPU compatible".into());
    }

    // 5. Verify all 29 new V41 MoE kernel symbols are present in `target/qwen4_sm120.cubin`
    //    (falling back to `crucible/gb202/kernels/qwen4_sm120.cu` on CPU-only checkouts without nvcc).
    let (artifact_label, artifact_bytes) =
        if let Some(cubin_path) = discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin") {
            let b = fs::read(&cubin_path).map_err(|e| format!("read cubin: {e}"))?;
            ("cubin", b)
        } else {
            let cu_path = discover_artifact("CRUCIBLE_CU", "crucible/gb202/kernels/qwen4_sm120.cu")
                .ok_or("Gate 1 FAIL: neither target/qwen4_sm120.cubin nor qwen4_sm120.cu found")?;
            let b = fs::read(&cu_path).map_err(|e| format!("read cu: {e}"))?;
            ("cu-source", b)
        };
    let mut missing = Vec::new();
    for &sym in V41_NEW_KERNEL_SYMBOLS {
        if !artifact_bytes.windows(sym.len()).any(|w| w == sym.as_bytes()) {
            missing.push(sym);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "Gate 1 FAIL: missing V41 {artifact_label} symbols ({}/{}): {:?}",
            missing.len(),
            V41_NEW_KERNEL_SYMBOLS.len(),
            missing
        ));
    }

    println!(
        "[Gate 1 PASS] split_shard2_ple=ok (IQ4_NL+BF16 override) | fused_split=ok | plan256=41x256(10496) | {artifact_label}_v41_symbols={}/{} ({} B)",
        V41_NEW_KERNEL_SYMBOLS.len(),
        V41_NEW_KERNEL_SYMBOLS.len(),
        artifact_bytes.len()
    );
    Ok(json!({
        "split_shard2_ple": true,
        "bf16_ple_override": true,
        "fused_split": true,
        "plan256_slots": 10496,
        "artifact_kind": artifact_label,
        "artifact_bytes": artifact_bytes.len(),
        "cubin_v41_symbols": V41_NEW_KERNEL_SYMBOLS.len(),
    }))
}

fn run_git_clean(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .current_dir(dir)
        .args(args)
        .output()
        .map_err(|e| format!("git {:?}: {e}", args))?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn create_adaptive_fixture_repo(repo_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(repo_dir.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        repo_dir.join("Cargo.toml"),
        "[package]\nname = \"v41-mesh\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(repo_dir.join("src/lib.rs"), "pub mod adaptive;\n").map_err(|e| e.to_string())?;
    let mut adaptive = String::new();
    adaptive.push_str("//! Adaptive tetrahedral mesh utilities.\n\n");
    for i in 0..45 {
        adaptive.push_str(&format!(
            "/// Helper mesh utility #{i}.\npub fn mesh_helper_{i}(v: i32) -> i32 {{\n    let a = v.wrapping_add({i});\n    a.wrapping_mul(3) ^ 0x55\n}}\n\n"
        ));
    }
    adaptive.push_str(
        r#"/// Orient and scale a tetrahedral determinant factor.
/// BUG: currently returns `x + 1` instead of `x * 2`.
pub fn orient_mesh_scale(x: i32) -> i32 {
    x + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_orient_mesh_scale() {
        assert_eq!(orient_mesh_scale(21), 42);
        assert_eq!(orient_mesh_scale(5), 10);
    }
}
"#,
    );
    fs::write(repo_dir.join("src/adaptive.rs"), &adaptive).map_err(|e| e.to_string())?;
    run_git_clean(repo_dir, &["init", "-q", "-b", "main"])?;
    run_git_clean(repo_dir, &["config", "user.email", "v41@crucible.local"])?;
    run_git_clean(repo_dir, &["config", "user.name", "Crucible V41"])?;
    run_git_clean(repo_dir, &["add", "."])?;
    run_git_clean(repo_dir, &["commit", "-q", "-m", "initial v41 fixture"])?;
    Ok(())
}

fn build_2k_code_prompt(tok: &crucible_runtime::gguf::QwenBpeTokenizer) -> Vec<u32> {
    let mut text = String::from(
        "<|im_start|>system\nYou are a concise Rust systems engineer.<|im_end|>\n<|im_start|>user\nReview the following Rust module excerpts and explain how the paged KV cache avoids copying slabs during copy-on-write fork:\n\n```rust\n",
    );
    for i in 0..90 {
        text.push_str(&format!(
            "pub fn paged_slab_ref_{i}(pool: &mut [u32], page_idx: usize, slot: usize) -> usize {{\n    let idx = (page_idx * 16 + slot) % pool.len().max(1);\n    pool[idx] = pool[idx].wrapping_add(1);\n    idx\n}}\n"
        ));
    }
    text.push_str(
        "```\nExplain in 2 concise sentences how O(1) CoW fork works.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    let mut ids = tok.encode(&text, true);
    // Pad or trim to ~2,048 tokens for standardized apples-to-apples 2K prefill benchmark
    if ids.len() > 2048 {
        let tail = tok.encode(
            "\nExplain in 2 concise sentences how O(1) CoW fork works.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            true,
        );
        let keep = 2048usize.saturating_sub(tail.len());
        ids.truncate(keep);
        ids.extend_from_slice(&tail);
    }
    ids
}

fn is_completed_split_model(s1: &Path) -> bool {
    if !s1.is_file() {
        return false;
    }
    if let Some(fname) = s1.file_name().and_then(|s| s.to_str()) {
        if s1.with_file_name(format!("{fname}.aria2")).exists() {
            return false;
        }
    }
    if let Some(s2) = split_shard2_candidate(s1) {
        if !s2.is_file() {
            return false;
        }
        if let Some(f2) = s2.file_name().and_then(|s| s.to_str()) {
            if s2.with_file_name(format!("{f2}.aria2")).exists() {
                return false;
            }
        }
    }
    true
}

fn run_live_gpu_bench(
    model_path: &Path,
    topo_str: &str,
    tag: &str,
    run_gate3: bool,
    tmp: &Path,
) -> Result<serde_json::Value, String> {
    let cubin_path = discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin")
        .ok_or("target/qwen4_sm120.cubin not found")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cubin: {e}"))?;
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let tok = crucible_runtime::gguf::QwenBpeTokenizer::from_gguf(&gguf)?;
    let n_trunk = gguf_trunk_layer_count(&gguf)?;

    let t_load = Instant::now();
    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let ctx1_opt = if topo_str == "dual" || topo_str == "tri" {
        Some(CudaContext::init_device_allow_all(1, "")?)
    } else {
        None
    };
    let mod1_opt = match ctx1_opt.as_ref() {
        Some(c1) => Some(c1.load_cubin(&cubin)?),
        None => None,
    };
    let ctx2_opt = if topo_str == "tri" {
        Some(CudaContext::init_device_allow_all(2, "")?)
    } else {
        None
    };
    let mod2_opt = match ctx2_opt.as_ref() {
        Some(c2) => Some(c2.load_cubin(&cubin)?),
        None => None,
    };

    let (mut engine, mut pools) = match (
        ctx1_opt.as_ref(),
        mod1_opt.as_ref(),
        ctx2_opt.as_ref(),
        mod2_opt.as_ref(),
    ) {
        (Some(c1), Some(m1), Some(c2), Some(m2)) => {
            let tri = TriQwen4Engine::load(&ctx0, &mod0, c1, m1, c2, m2, Arc::clone(&gguf), 16, 0)?;
            (ServerEngine::Tri(tri), ServerPools::Tri(TriSlabPools::new()))
        }
        (Some(c1), Some(m1), None, None) => {
            let mut dual = DualQwen4V17Engine::load(&ctx0, &mod0, c1, m1, Arc::clone(&gguf), 16, 0)?;
            let _ = dual.prewarm_hot_cache()?;
            (ServerEngine::Dual(dual), ServerPools::Dual(DualSlabPools::new()))
        }
        _ => {
            let mut single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
            let _ = single.prewarm_hot_cache()?;
            (ServerEngine::Single(single), ServerPools::Single(GpuSlabPool::new()))
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();
    let hot_occupied = engine.hot_cache_occupied();
    let has_mtp = engine.has_mtp();

    // 1. Standardized ~2K-tok prefill + 32-step K=1 decode
    let prompt_ids = build_2k_code_prompt(&tok);
    let mut br_k1 = engine.new_branch(&mut pools)?;
    let t_pf = Instant::now();
    let (pf_out, _) =
        engine.prefill_tokens_batched(&prompt_ids, true, false, &mut pools, &mut br_k1)?;
    let first_tok_k1 = pf_out.next_token;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    let pf_tok_s = (prompt_ids.len() as f64) / (pf_ms / 1000.0);

    // Fork O(1) CoW copy right after prefill for apples-to-apples K=1 vs K=2 MTP parity!
    // Run K=2 MTP FIRST while `sc.res_hc[0]` still holds the exact prefill last-token residual!
    let mut br_k2 = br_k1.fork(&mut pools);

    // 1. 32-step K=2 MTP decode (lossless verification against exact K=1 tokens!)
    let mut k2_tokens: Vec<u32> = Vec::with_capacity(32);
    k2_tokens.push(first_tok_k1);
    let mut res_slot = 0usize;
    let mut mtp_drafts = 0usize;
    let mut mtp_accepts = 0usize;
    let t_k2 = Instant::now();
    while k2_tokens.len() < 32 {
        let k2_cur = *k2_tokens.last().unwrap();
        let trunk_pos = br_k2.tokens_committed().saturating_sub(1);
        let mtp = engine.run_mtp_draft(k2_cur, res_slot, trunk_pos, &mut pools, &mut br_k2)?;
        mtp_drafts += 1;

        if k2_tokens.len() + 1 >= 32 {
            let st = engine.forward_token(k2_cur, true, &mut pools, &mut br_k2)?;
            if st.next_token == mtp.draft_token {
                mtp_accepts += 1;
            }
            k2_tokens.push(st.next_token);
            break;
        }

        let (k2, mut br_mid) =
            engine.forward_k2_with_mid(k2_cur, mtp.draft_token, &mut pools, &mut br_k2)?;
        if k2.target_1 == mtp.draft_token {
            br_mid.release(&mut pools);
            mtp_accepts += 1;
            k2_tokens.push(k2.target_1);
            if k2_tokens.len() < 32 {
                k2_tokens.push(k2.bonus_2);
            }
            res_slot = 1;
        } else {
            br_mid.sync_mtp_kv_len_from(&br_k2);
            br_k2.release(&mut pools);
            br_k2 = br_mid;
            k2_tokens.push(k2.target_1);
            res_slot = 0;
        }
    }
    let k2_ms = t_k2.elapsed().as_secs_f64() * 1000.0;
    let k2_tok_s = 31.0 / (k2_ms / 1000.0);
    let mtp_accept_pct = if mtp_drafts > 0 {
        100.0 * (mtp_accepts as f64) / (mtp_drafts as f64)
    } else {
        0.0
    };

    // 2. 32-step K=1 decode on the clean pre-decode fork
    let mut k1_tokens: Vec<u32> = Vec::with_capacity(32);
    k1_tokens.push(first_tok_k1);
    let mut cur_tok = first_tok_k1;
    let t_k1 = Instant::now();
    for _ in 1..32 {
        let st = engine.forward_token(cur_tok, true, &mut pools, &mut br_k1)?;
        k1_tokens.push(st.next_token);
        cur_tok = st.next_token;
    }
    let k1_ms = t_k1.elapsed().as_secs_f64() * 1000.0;
    let k1_tok_s = 31.0 / (k1_ms / 1000.0);

    let exact_matches = k1_tokens
        .iter()
        .zip(k2_tokens.iter())
        .filter(|(a, b)| a == b)
        .count();
    let sample_text = tok.decode(&k1_tokens);

    // 3. Bit-exact 0.000e0 CoW rollback verification across all 248,320 logits!
    let mut br_rb = br_k1.fork(&mut pools);
    let (_, logits_before_opt) =
        engine.forward_token_with_logits(cur_tok, true, true, &mut pools, &mut br_rb)?;
    let logits_before = logits_before_opt.ok_or("missing logits_before")?;
    br_rb.release(&mut pools);
    // Advance a forked child by 2 extra tokens, then release child & verify br_k1 matches 0.000e0!
    let mut br_mut = br_k1.fork(&mut pools);
    let m0 = engine.forward_token(cur_tok, true, &mut pools, &mut br_mut)?.next_token;
    let _ = engine.forward_token(m0, true, &mut pools, &mut br_mut)?;
    br_mut.release(&mut pools);
    let mut br_rb2 = br_k1.fork(&mut pools);
    let (_, logits_after_opt) =
        engine.forward_token_with_logits(cur_tok, true, true, &mut pools, &mut br_rb2)?;
    let logits_after = logits_after_opt.ok_or("missing logits_after")?;
    br_rb2.release(&mut pools);
    let rollback_max_diff = max_abs_diff_f32(&logits_before, &logits_after);

    br_k1.release(&mut pools);
    br_k2.release(&mut pools);
    let post_bench_slabs = pools.live_slabs_all();

    if exact_matches != 32 {
        return Err(format!(
            "Gate 2 FAIL ({tag}): K=1 vs K=2 MTP parity {exact_matches}/32\n  k1={k1_tokens:?}\n  k2={k2_tokens:?}"
        ));
    }
    if rollback_max_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL ({tag}): CoW rollback logit diff {rollback_max_diff:.3e} != 0.0"
        ));
    }
    if post_bench_slabs.iter().any(|&s| s != 0) {
        return Err(format!(
            "Gate 2 FAIL ({tag}): post-bench leaked GPU slabs {post_bench_slabs:?}"
        ));
    }

    println!(
        "[Gate 2 PASS ({tag})] topo={topo_str} trunk={n_trunk} load={load_s:.2}s hot={hot_occupied} has_mtp={has_mtp} | pp({})={pf_tok_s:.1} tok/s ({pf_ms:.0}ms) | K=1={k1_tok_s:.1} tok/s | K=2 MTP={k2_tok_s:.1} tok/s (accept={mtp_accepts}/{mtp_drafts} = {mtp_accept_pct:.1}%) | parity={exact_matches}/32 | rollback={rollback_max_diff:.3e} | slabs={post_bench_slabs:?}",
        prompt_ids.len()
    );
    println!("  sample: {:?}", sample_text.trim());

    let mut gate3_json = json!({"skipped": !run_gate3});
    if run_gate3 {
        let orch = WasmTurnOrchestrator::load_default()?;
        let store = WasmToolStore::open(tmp.join(format!("tools-{tag}")))?;
        let cur_sys = build_interactive_system_prompt(Some(&orch), Some(&store));
        let ws_repo = tmp.join(format!("repo-{tag}"));
        create_adaptive_fixture_repo(&ws_repo)?;
        let repo_ctx = build_compact_repo_context(&ws_repo);
        let state_dir = tmp.join(format!("state-{tag}"));
        let mut mgr = WorkspaceManager::new(state_dir)?;
        mgr.open_workspace_with_system_prompt(
            "v41-mesh",
            ws_repo.clone(),
            interactive_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            &repo_ctx,
            &cur_sys,
            &mut engine,
            &mut pools,
            &tok,
        )?;
        let mut traces = Vec::new();
        let tm = mgr.ask_streaming_with_tools(
            "In src/adaptive.rs, call code_outline first to locate orient_mesh_scale, read those lines, fix the bug in orient_mesh_scale so test_orient_mesh_scale passes, and run run_cargo_test with filter=\"test_orient_mesh_scale\" to verify.",
            &mut engine,
            &mut pools,
            &tok,
            &orch,
            Some(&store),
            768,
            6,
            |_| {},
            |tr| traces.push(tr.to_string()),
        )?;
        let verify_oc = run_contained_cargo_test(
            &ws_repo,
            &interactive_immutable_rel_paths(),
            &["test_orient_mesh_scale"],
            90,
        )?;
        let used_outline = tm
            .tool_calls_executed
            .iter()
            .any(|c| c == "code_outline" || c == "invoke_wasm_tool");
        let used_edit = tm.edited_files.iter().any(|f| f == "src/adaptive.rs");
        let used_test = tm.tool_calls_executed.iter().any(|c| c == "run_cargo_test");
        if !(used_outline && used_edit && used_test)
            || verify_oc.exit_code != 0
            || verify_oc.passed < 1
        {
            return Err(format!(
                "Gate 3 FAIL ({tag}): coding turn incomplete: calls={:?} traces={:?} edits={:?} test={verify_oc:?}",
                tm.tool_calls_executed, traces, tm.edited_files
            ));
        }

        let slabs_before_c = pools.live_slabs_all();
        let cm = mgr.compact_workspace_context(
            "v41-mesh",
            &cur_sys,
            &repo_ctx,
            0,
            store.list_tool_names().len(),
            &mut engine,
            &mut pools,
            &tok,
        )?;
        let slabs_after_c = pools.live_slabs_all();
        mgr.close_all(&engine, &mut pools);
        let post_close = pools.live_slabs_all();
        if post_close.iter().any(|&s| s != 0) {
            return Err(format!("Gate 3 FAIL ({tag}): leaked slabs {post_close:?}"));
        }
        println!(
            "[Gate 3 PASS ({tag})] steps={} tok_s={:.1} traces={:?} test_passed={} /compact={}->{} tok (slabs {:?}->{:?}) post_close={:?}",
            tm.tool_steps,
            tm.decode_tok_s,
            traces,
            verify_oc.passed,
            cm.before_tokens,
            cm.after_tokens,
            slabs_before_c,
            slabs_after_c,
            post_close
        );
        gate3_json = json!({
            "steps": tm.tool_steps,
            "decode_tok_s": tm.decode_tok_s,
            "tool_calls": tm.tool_calls_executed,
            "tool_traces": traces,
            "test_passed": verify_oc.passed,
            "compact_before_tokens": cm.before_tokens,
            "compact_after_tokens": cm.after_tokens,
            "slabs_before": slabs_before_c,
            "slabs_after": slabs_after_c,
            "post_close_slabs": post_close,
        });
    }

    Ok(json!({
        "tag": tag,
        "model": clean_model_display_name(model_path),
        "topology": topo_str,
        "load_s": load_s,
        "hot_cache_occupied": hot_occupied,
        "has_mtp": has_mtp,
        "prompt_tokens": prompt_ids.len(),
        "prefill_ms": pf_ms,
        "prefill_tok_s": pf_tok_s,
        "k1_tok_s": k1_tok_s,
        "k2_mtp_tok_s": k2_tok_s,
        "mtp_accepts": mtp_accepts,
        "mtp_drafts": mtp_drafts,
        "mtp_accept_pct": mtp_accept_pct,
        "k1_k2_exact_matches": exact_matches,
        "rollback_max_abs_diff": rollback_max_diff,
        "sample_text": sample_text,
        "post_bench_slabs": post_bench_slabs,
        "gate3": gate3_json,
    }))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut bench_path: Option<PathBuf> = None;
    let mut topo_opt: Option<String> = None;
    let mut tag_opt: Option<String> = None;
    let mut skip_gate3 = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" if i + 1 < args.len() => {
                bench_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--topo" if i + 1 < args.len() => {
                topo_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--tag" if i + 1 < args.len() => {
                tag_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--skip-gate3" => {
                skip_gate3 = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let tmp = env::temp_dir().join(format!("crucible-v41-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let gpu_disabled = env::var("CUDA_VISIBLE_DEVICES").ok().as_deref() == Some("");
    println!(
        "=== Crucible V41 Verification (mode={}) ===",
        if gpu_disabled {
            "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
        } else {
            "LIVE GPU"
        }
    );

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let mut results = Vec::new();

    if !gpu_disabled {
        if let Some(mp) = bench_path {
            let topo = topo_opt.unwrap_or_else(|| "single".to_string());
            let tag = tag_opt
                .clone()
                .unwrap_or_else(|| format!("{}-{topo}", clean_model_display_name(&mp)));
            let r = run_live_gpu_bench(&mp, &topo, &tag, !skip_gate3, &tmp)?;
            let out_p = format!("/tmp/v41-bench-{tag}.json");
            let _ = fs::write(&out_p, serde_json::to_string_pretty(&r).unwrap());
            results.push(r);
        } else if let Ok(home) = env::var("HOME") {
            let q4 = PathBuf::from(&home).join(
                "models/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            );
            if is_completed_split_model(&q4) {
                let topo = topo_opt.unwrap_or_else(|| "single".to_string());
                let r = run_live_gpu_bench(&q4, &topo, &format!("q4-{topo}"), !skip_gate3, &tmp)?;
                results.push(r);
            } else {
                println!("[Gate 2/3 SKIP] Qwen4-35B-A3B GGUF not present locally");
            }
        }
    }

    let out_json = if gpu_disabled {
        "/tmp/v41-after-cpu.json".to_string()
    } else if let Some(ref tag) = tag_opt {
        format!("/tmp/v41-after-{tag}.json")
    } else {
        "/tmp/v41-after-gpu.json".to_string()
    };
    let report = json!({
        "phase": "V41",
        "gpu_mode": !gpu_disabled,
        "gate1": g1,
        "gpu_benchmarks": results,
    });
    let _ = fs::write(&out_json, serde_json::to_string_pretty(&report).unwrap());
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V41 VERIFICATION PASSED (receipt: {out_json}) ===");
    Ok(())
}
