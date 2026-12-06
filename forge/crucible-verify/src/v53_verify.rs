//! Crucible V53 Verification (`crucible-v53-verify`):
//! Long-Context GPU (`2.2K` & `8K` QSA Sparse `CUgraphExec`) and CPU (`512p+32d` & `2048p+64d`
//! `AVX-512 VNNI`) Decode Benchmark + Parity Harness vs `llama-completion`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::prefix_cache::{ServerBranch, ServerEngine, ServerPools};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::quant_k::{
    dot_2rows_q4_k_q8_k, dot_4rows_q4_k_q8_k, dot_q4_k_q8_k_scalar, quantize_row_q8_k, BlockQ8K,
    Q4_K_BLOCK_BYTES, QK_K,
};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::qwen_engine::{NeuralKvBranch, QwenModel};
use crucible_runtime::slab::SlabStore;
use crucible_serve::cli_ux::{discover_cuda_module, discover_model};
use crucible_serve::wasm_tool_store::WasmToolStore;
use serde_json::{json, Value};

const CPU_Q4K_PATH: &str = "/tmp/crucible-v26-quants/qwen2.5-1.5b-q4_k_m.gguf";

fn median(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn resolve_llama_bin() -> Option<PathBuf> {
    if let Ok(p) = env::var("CRUCIBLE_LLAMA_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(home) = env::var("HOME") {
        for rel in [
            "models/llama.cpp/build-cuda-master/bin/llama-completion",
            "models/llama.cpp/build/bin/llama-completion",
        ] {
            let cand = PathBuf::from(&home).join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn parse_llama_perf(stderr: &str) -> (f64, f64) {
    let mut pf_tps = 0.0;
    let mut dc_tps = 0.0;
    for line in stderr.lines() {
        if line.contains("prompt eval time") && line.contains("tokens per second") {
            if let Some(part) = line.split(',').last() {
                if let Some(tok) = part.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<f64>() {
                        pf_tps = v;
                    }
                }
            }
        } else if line.contains("eval time")
            && !line.contains("prompt eval time")
            && line.contains("tokens per second")
        {
            if let Some(part) = line.split(',').last() {
                if let Some(tok) = part.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<f64>() {
                        dc_tps = v;
                    }
                }
            }
        }
    }
    (pf_tps, dc_tps)
}

fn build_code_prompt_tokens(tok: &QwenBpeTokenizer, target_tokens: usize) -> (String, Vec<u32>) {
    let src = fs::read_to_string("forge/crucible-engine/src/hot_cache.rs")
        .unwrap_or_else(|_| "pub fn step(x: f32) -> f32 { x * 0.5 + 1.0 }\n".repeat(300));
    let mut text = String::from(
        "<|im_start|>user\nAnalyze the invariants and memory layout of this Rust module:\n```rust\n",
    );
    while tok.encode(&text, true).len() < target_tokens {
        for line in src.lines() {
            text.push_str(line);
            text.push('\n');
            if tok.encode(&text, true).len() >= target_tokens {
                break;
            }
        }
    }
    text.push_str("```\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let ids = tok.encode(&text, true);
    (text, ids)
}

fn run_gate1_cpu_ci() -> Result<Value, String> {
    let nb = 6usize;
    let n_cols = nb * QK_K;
    let row_bytes = nb * Q4_K_BLOCK_BYTES;
    let mut w = vec![0u8; 4 * row_bytes];
    let mut s = 0x5353_4E56_2026_0001u64;
    for r in 0..4 {
        for b in 0..nb {
            let off = r * row_bytes + b * Q4_K_BLOCK_BYTES;
            w[off..off + 2].copy_from_slice(&0x3000u16.to_le_bytes());
            w[off + 2..off + 4].copy_from_slice(&0x2C00u16.to_le_bytes());
            for k in 4..Q4_K_BLOCK_BYTES {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                w[off + k] = (s & 0xFF) as u8;
            }
        }
    }
    let mut x = vec![0.0f32; n_cols];
    for v in &mut x {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *v = (((s % 2001) as f32) - 1000.0) * 0.0025;
    }
    let mut x_q8k = vec![BlockQ8K::default(); nb];
    quantize_row_q8_k(&x, &mut x_q8k);

    let mut ref_vals = [0.0f32; 4];
    for r in 0..4 {
        ref_vals[r] = dot_q4_k_q8_k_scalar(&w[r * row_bytes..(r + 1) * row_bytes], &x_q8k);
    }
    let (v0, v1) = dot_2rows_q4_k_q8_k(&w[0..row_bytes], &w[row_bytes..2 * row_bytes], &x_q8k);
    let (v2, v3) = dot_2rows_q4_k_q8_k(
        &w[2 * row_bytes..3 * row_bytes],
        &w[3 * row_bytes..4 * row_bytes],
        &x_q8k,
    );
    let simd_vals = [v0, v1, v2, v3];
    let simd4_vals = dot_4rows_q4_k_q8_k(
        &w[0..row_bytes],
        &w[row_bytes..2 * row_bytes],
        &w[2 * row_bytes..3 * row_bytes],
        &w[3 * row_bytes..4 * row_bytes],
        &x_q8k,
    );
    let diff = max_abs_diff_f32(&ref_vals, &simd_vals).max(max_abs_diff_f32(&ref_vals, &simd4_vals));
    let diff_2v4 = max_abs_diff_f32(&simd_vals, &simd4_vals);
    if diff > 1e-3 || diff_2v4 != 0.0 {
        return Err(format!(
            "Gate 1 FAIL: Q4_K x Q8_K SIMD vs scalar diff {diff:.3e} > 1e-3 or 2v4 diff {diff_2v4:.3e} != 0"
        ));
    }

    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!("[Gate 1 PASS] q4k_q8k_parity_diff={diff:.3e} | rwxp=0 libcuda=0");

    Ok(json!({
        "gate1_pass": true,
        "q4k_q8k_max_abs_diff": diff,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn bench_cpu_vs_llama(n_runs: usize, threads: usize, tmp: &Path) -> Result<Value, String> {
    let cpu_path = Path::new(CPU_Q4K_PATH);
    if !cpu_path.is_file() {
        return Ok(json!({ "skipped": true, "reason": "CPU Q4_K_M model not present" }));
    }
    let llama_bin = resolve_llama_bin();
    let gguf = Arc::new(GgufFile::open(cpu_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf(Arc::clone(&gguf), threads)?;

    let mut cases_json = serde_json::Map::new();
    for &(label, n_prompt, n_decode) in &[("512p_32d", 512usize, 32usize), ("2048p_64d", 2048, 64)]
    {
        let (prompt_txt, prompt_ids) = build_code_prompt_tokens(&tok, n_prompt);
        let pfile = tmp.join(format!("cpu-{label}.txt"));
        fs::write(&pfile, &prompt_txt).map_err(|e| e.to_string())?;

        let mut c_pf = Vec::new();
        let mut c_dc = Vec::new();
        let mut l_pf = Vec::new();
        let mut l_dc = Vec::new();

        for trial in 1..=n_runs {
            let slabs = Arc::new(SlabStore::new(128 * 1024 * 1024, None)?);
            let mut kv = NeuralKvBranch::new(slabs, model.cfg.n_layer, model.cfg.n_kv_embd);
            let t0 = Instant::now();
            let logits = model.prefill(&prompt_ids, &mut kv)?;
            let pf_tps = (prompt_ids.len() as f64) / t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let (gen, _) = model.generate_greedy(&logits, n_decode, u32::MAX, &mut kv)?;
            let dc_tps = (gen.len().saturating_sub(1).max(1) as f64) / t1.elapsed().as_secs_f64();
            let _ = kv.release_all();
            c_pf.push(pf_tps);
            c_dc.push(dc_tps);

            if let Some(ref lb) = llama_bin {
                let out = Command::new(lb)
                    .env("CUDA_VISIBLE_DEVICES", "")
                    .args([
                        "-m",
                        CPU_Q4K_PATH,
                        "-f",
                        pfile.to_str().unwrap(),
                        "-n",
                        &n_decode.to_string(),
                        "-c",
                        "4096",
                        "--temp",
                        "0",
                        "-ngl",
                        "0",
                        "-t",
                        &threads.to_string(),
                        "--no-display-prompt",
                        "--no-conversation",
                    ])
                    .output()
                    .map_err(|e| format!("llama cpu {label}: {e}"))?;
                let (lp, ld) = parse_llama_perf(&String::from_utf8_lossy(&out.stderr));
                l_pf.push(lp);
                l_dc.push(ld);
                println!(
                    "  [CPU {label} #{trial}/{n_runs}] Crucible: pf={pf_tps:.1} dc={dc_tps:.2} tok/s | llama.cpp: pf={lp:.1} dc={ld:.2} tok/s"
                );
            }
        }
        let cpf = median(c_pf);
        let cdc = median(c_dc);
        let lpf = median(l_pf);
        let ldc = median(l_dc);
        let dc_pct = if ldc > 0.0 { (cdc / ldc) * 100.0 } else { 0.0 };
        println!(
            "  [CPU {label} Median] Crucible: pf={cpf:.1} dc={cdc:.2} tok/s | llama.cpp: pf={lpf:.1} dc={ldc:.2} tok/s (dc={dc_pct:.1}%)"
        );
        cases_json.insert(
            label.to_string(),
            json!({
                "prompt_tokens": prompt_ids.len(),
                "decode_tokens": n_decode,
                "crucible_prefill_tok_s": cpf,
                "crucible_decode_tok_s": cdc,
                "llama_prefill_tok_s": lpf,
                "llama_decode_tok_s": ldc,
                "decode_vs_llama_pct": dc_pct,
            }),
        );
    }
    Ok(Value::Object(cases_json))
}

fn run_k2_mtp_loop<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    br_k2: &mut ServerBranch,
    first_tok: u32,
    n_total: usize,
) -> Result<(Vec<u32>, f64, f64), String> {
    let mut k2_tokens = Vec::with_capacity(n_total + 1);
    k2_tokens.push(first_tok);
    let mut res_slot = 0usize;
    let mut drafts = 0usize;
    let mut accepts = 0usize;
    let t0 = Instant::now();
    while k2_tokens.len() < n_total {
        let cur = *k2_tokens.last().unwrap();
        let trunk_pos = br_k2.tokens_committed().saturating_sub(1);
        let mtp = engine.run_mtp_draft(cur, res_slot, trunk_pos, pools, br_k2)?;
        drafts += 1;
        if k2_tokens.len() + 1 >= n_total {
            let st = engine.forward_token(cur, true, pools, br_k2)?;
            if st.next_token == mtp.draft_token {
                accepts += 1;
            }
            k2_tokens.push(st.next_token);
            break;
        }
        let (k2, mut br_mid) = engine.forward_k2_with_mid(cur, mtp.draft_token, pools, br_k2)?;
        if k2.target_1 == mtp.draft_token {
            br_mid.release(pools);
            accepts += 1;
            k2_tokens.push(k2.target_1);
            if k2_tokens.len() < n_total {
                k2_tokens.push(k2.bonus_2);
            }
            res_slot = 1;
        } else {
            br_mid.sync_mtp_kv_len_from(br_k2);
            br_k2.release(pools);
            *br_k2 = br_mid;
            k2_tokens.push(k2.target_1);
            res_slot = 0;
        }
    }
    let tok_s = ((n_total - 1) as f64) / t0.elapsed().as_secs_f64();
    let acc_pct = if drafts > 0 {
        100.0 * (accepts as f64) / (drafts as f64)
    } else {
        0.0
    };
    Ok((k2_tokens, tok_s, acc_pct))
}

fn bench_gpu_single_qwen4_long_ctx(n_runs: usize) -> Result<Value, String> {
    let disc = discover_model(true, None)?;
    let mod_path = discover_cuda_module().ok_or("missing qwen4_cuda.fatbin / qwen4_sm120.cubin")?;
    let mod_bytes = fs::read(&mod_path).map_err(|e| e.to_string())?;
    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let (_, ids_2k) = build_code_prompt_tokens(&tok, 2240);
    let mut ids_8k = Vec::with_capacity(8200);
    while ids_8k.len() < 8192 {
        ids_8k.extend_from_slice(&ids_2k);
    }
    ids_8k.truncate(8192);

    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let cuda_mod = ctx0.load_cubin(&mod_bytes)?;
    let mut raw_eng = HybridQwen4V17Engine::load(&ctx0, &cuda_mod, Arc::clone(&gguf), 16, 0)?;
    let (hot_slots, _, _) = raw_eng.prewarm_hot_cache()?;
    let mut engine = ServerEngine::Single(raw_eng);
    let mut pools = ServerPools::Single(GpuSlabPool::new());

    // Warmup K=1 & K=2 CUDA graph captures before timed trials
    {
        let mut wb = engine.new_branch(&mut pools)?;
        let (s0, _) = engine.prefill_tokens_batched(&ids_2k[..64], true, false, &mut pools, &mut wb)?;
        let mut wb2 = wb.fork(&mut pools);
        let _ = engine.forward_token(s0.next_token, true, &mut pools, &mut wb)?;
        let _ = run_k2_mtp_loop(&mut engine, &mut pools, &mut wb2, s0.next_token, 4)?;
        wb.release(&mut pools);
        wb2.release(&mut pools);
    }

    // 1. `2.2K` (`> 2,048` QSA sparse) `N=n_runs` (`K=1` & `K=2 MTP`, `128` total tokens)
    let mut k1_2k = Vec::new();
    let mut k2_2k = Vec::new();
    let mut pf_2k = Vec::new();
    for r in 1..=n_runs {
        let mut br1 = engine.new_branch(&mut pools)?;
        let t_pf = Instant::now();
        let (st0, _) = engine.prefill_tokens_batched(&ids_2k, true, false, &mut pools, &mut br1)?;
        let pf_tps = (ids_2k.len() as f64) / t_pf.elapsed().as_secs_f64();
        pf_2k.push(pf_tps);

        let mut br2 = br1.fork(&mut pools);

        let mut k1_toks = vec![st0.next_token];
        let mut cur = st0.next_token;
        let t_k1 = Instant::now();
        for _ in 1..128 {
            let st = engine.forward_token(cur, true, &mut pools, &mut br1)?;
            cur = st.next_token;
            k1_toks.push(cur);
        }
        let k1_tps = 127.0 / t_k1.elapsed().as_secs_f64();
        k1_2k.push(k1_tps);
        br1.release(&mut pools);

        let (k2_toks, k2_tps, acc_pct) =
            run_k2_mtp_loop(&mut engine, &mut pools, &mut br2, st0.next_token, 128)?;
        k2_2k.push(k2_tps);
        br2.release(&mut pools);

        if k1_toks != k2_toks {
            return Err(format!(
                "Gate 2 FAIL: 2.2K K=1 vs K=2 MTP greedy mismatch at trial {r}"
            ));
        }

        println!(
            "  [GPU 1x5090 2.2K #{r}/{n_runs}] pf={pf_tps:.1} | K=1={k1_tps:.1} tok/s | K=2 MTP={k2_tps:.1} tok/s ({acc_pct:.1}% acc, 128/128 exact)"
        );
    }

    // 2. `8K` (`8,192` tok) long-context QSA sparse decode (`64` tokens) + CoW fork/rollback parity (`0.000e0`)
    let mut br8 = engine.new_branch(&mut pools)?;
    let t_pf8 = Instant::now();
    let (st8_0, _) = engine.prefill_tokens_batched(&ids_8k, true, false, &mut pools, &mut br8)?;
    let pf8_tps = (ids_8k.len() as f64) / t_pf8.elapsed().as_secs_f64();

    // CoW fork at `pos = 8,192` -> mutate child 8 steps -> verify parent produces bit-exact `248,320` logits!
    let mut parent_chk = br8.fork(&mut pools);
    let (_, ref_logits_opt) =
        engine.forward_token_with_logits(st8_0.next_token, true, true, &mut pools, &mut parent_chk)?;
    let ref_logits = ref_logits_opt.ok_or("missing 8K ref logits")?;
    parent_chk.release(&mut pools);

    let mut child_mut = br8.fork(&mut pools);
    let mut c_tok = st8_0.next_token;
    for _ in 0..8 {
        let st = engine.forward_token(c_tok, true, &mut pools, &mut child_mut)?;
        c_tok = st.next_token;
    }
    child_mut.release(&mut pools);

    let mut parent_after = br8.fork(&mut pools);
    let (_, after_logits_opt) =
        engine.forward_token_with_logits(st8_0.next_token, true, true, &mut pools, &mut parent_after)?;
    let after_logits = after_logits_opt.ok_or("missing 8K after logits")?;
    let cow_8k_diff = max_abs_diff_f32(&ref_logits, &after_logits);
    parent_after.release(&mut pools);
    if cow_8k_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL: 8K CoW fork/rollback logit diff {cow_8k_diff:.3e} != 0.0"
        ));
    }

    let mut br8_k2 = br8.fork(&mut pools);
    let (replays_before, rollbacks_before) = match &engine {
        ServerEngine::Single(e) => (e.graph_replays, e.fast_path_rollbacks),
        _ => (0, 0),
    };
    let mut k1_8k_toks = vec![st8_0.next_token];
    let mut cur8 = st8_0.next_token;
    let t_8k_k1 = Instant::now();
    for _ in 1..64 {
        let st = engine.forward_token(cur8, true, &mut pools, &mut br8)?;
        cur8 = st.next_token;
        k1_8k_toks.push(cur8);
    }
    let k1_8k_tps = 63.0 / t_8k_k1.elapsed().as_secs_f64();
    let (replays_8k, rollbacks_8k) = match &engine {
        ServerEngine::Single(e) => (
            e.graph_replays - replays_before,
            e.fast_path_rollbacks - rollbacks_before,
        ),
        _ => (0, 0),
    };
    br8.release(&mut pools);

    let (k2_8k_toks, k2_8k_tps, acc8_pct) =
        run_k2_mtp_loop(&mut engine, &mut pools, &mut br8_k2, st8_0.next_token, 64)?;
    br8_k2.release(&mut pools);

    if k1_8k_toks != k2_8k_toks {
        return Err("Gate 2 FAIL: 8K K=1 vs K=2 MTP greedy mismatch".into());
    }
    if pools.live_slabs().0 != 0 {
        return Err(format!(
            "Gate 2 FAIL: leaked {} GPU slabs",
            pools.live_slabs().0
        ));
    }

    let pf2_med = median(pf_2k);
    let k1_2k_med = median(k1_2k);
    let k2_2k_med = median(k2_2k);

    println!(
        "[GPU 1x5090 Qwen4-35B-A3B] hot={hot_slots} | 2.2K: pf={pf2_med:.1} K=1={k1_2k_med:.1} K=2={k2_2k_med:.1} tok/s | 8K: pf={pf8_tps:.1} K=1={k1_8k_tps:.1} K=2={k2_8k_tps:.1} tok/s ({acc8_pct:.1}% acc, replays={replays_8k}/63 rollbacks={rollbacks_8k} cow_diff={cow_8k_diff:.3e})"
    );

    Ok(json!({
        "model": disc.display_name,
        "hot_experts": hot_slots,
        "ctx_2k": {
            "prompt_tokens": ids_2k.len(),
            "prefill_tok_s": pf2_med,
            "k1_decode_tok_s": k1_2k_med,
            "k2_mtp_decode_tok_s": k2_2k_med,
        },
        "ctx_8k": {
            "prompt_tokens": ids_8k.len(),
            "prefill_tok_s": pf8_tps,
            "k1_decode_tok_s": k1_8k_tps,
            "k2_mtp_decode_tok_s": k2_8k_tps,
            "graph_replays": replays_8k,
            "rollbacks": rollbacks_8k,
            "cow_rollback_diff": cow_8k_diff,
        }
    }))
}

fn run_child_tri_125b(model_path: &Path) -> Result<(), String> {
    let mod_path = discover_cuda_module().ok_or("missing CUDA module")?;
    let mod_bytes = fs::read(&mod_path).map_err(|e| e.to_string())?;
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let (_, ids) = build_code_prompt_tokens(&tok, 2240);

    let c0 = CudaContext::init_device_allow_all(0, "")?;
    let c1 = CudaContext::init_device_allow_all(1, "")?;
    let c2 = CudaContext::init_device_allow_all(2, "")?;
    let m0 = c0.load_cubin(&mod_bytes)?;
    let m1 = c1.load_cubin(&mod_bytes)?;
    let m2 = c2.load_cubin(&mod_bytes)?;
    let raw_tri = TriQwen4Engine::load(&c0, &m0, &c1, &m1, &c2, &m2, Arc::clone(&gguf), 16, 0)?;
    let mut engine = ServerEngine::Tri(raw_tri);
    let mut pools = ServerPools::Tri(TriSlabPools::new());

    // Warmup graph captures
    {
        let mut wb = engine.new_branch(&mut pools)?;
        let (s0, _) = engine.prefill_tokens_batched(&ids[..64], true, false, &mut pools, &mut wb)?;
        let mut wb2 = wb.fork(&mut pools);
        let _ = engine.forward_token(s0.next_token, true, &mut pools, &mut wb)?;
        let _ = run_k2_mtp_loop(&mut engine, &mut pools, &mut wb2, s0.next_token, 4)?;
        wb.release(&mut pools);
        wb2.release(&mut pools);
    }

    let mut br1 = engine.new_branch(&mut pools)?;
    let t_pf = Instant::now();
    let (st0, _) = engine.prefill_tokens_batched(&ids, true, false, &mut pools, &mut br1)?;
    let pf_tps = (ids.len() as f64) / t_pf.elapsed().as_secs_f64();
    let mut br2 = br1.fork(&mut pools);

    let mut cur = st0.next_token;
    let t_k1 = Instant::now();
    for _ in 1..128 {
        let st = engine.forward_token(cur, true, &mut pools, &mut br1)?;
        cur = st.next_token;
    }
    let k1_tps = 127.0 / t_k1.elapsed().as_secs_f64();
    br1.release(&mut pools);

    let (_, k2_tps, acc_pct) =
        run_k2_mtp_loop(&mut engine, &mut pools, &mut br2, st0.next_token, 128)?;
    br2.release(&mut pools);

    println!(
        "TRI_JSON:{}",
        json!({
            "prompt_tokens": ids.len(),
            "prefill_tok_s": pf_tps,
            "k1_decode_tok_s": k1_tps,
            "k2_mtp_decode_tok_s": k2_tps,
            "k2_accept_pct": acc_pct,
        })
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut tag = String::from("after");
    let mut n_runs = 3usize;
    let mut with_tri = false;
    let mut tri_only = false;
    let mut cpu_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--child-tri" if i + 1 < args.len() => {
                return run_child_tri_125b(Path::new(&args[i + 1]));
            }
            "--tag" if i + 1 < args.len() => {
                tag = args[i + 1].clone();
                i += 2;
            }
            "--n-runs" if i + 1 < args.len() => {
                n_runs = args[i + 1].parse().map_err(|e| format!("--n-runs: {e}"))?;
                i += 2;
            }
            "--with-tri" => {
                with_tri = true;
                i += 1;
            }
            "--tri-only" => {
                with_tri = true;
                tri_only = true;
                i += 1;
            }
            "--cpu-only" => {
                cpu_only = true;
                i += 1;
            }
            other => return Err(format!("unknown arg '{other}'")),
        }
    }

    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live CPU + Long-Context GPU Decode Benchmark"
    };
    println!("=== Crucible V53 Verification (tag={tag}, mode={mode_label}) ===");

    let g1 = run_gate1_cpu_ci()?;
    if cpu_ci {
        let receipt_path = "/tmp/v53-after-cpu-ci.json";
        let receipt = json!({ "milestone": "V53", "mode": mode_label, "gate1": g1 });
        let _ = fs::write(receipt_path, serde_json::to_string_pretty(&receipt).unwrap());
        println!("=== V53 VERIFICATION PASSED (receipt: {receipt_path}) ===");
        return Ok(());
    }

    let tmp = env::temp_dir().join(format!("crucible-v53-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let receipt_path = format!("/tmp/v53-{tag}-gpu.json");
    let existing: Option<Value> = if tri_only {
        fs::read_to_string(&receipt_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
    } else {
        None
    };

    let cpu_bench = if let Some(ref ex) = existing {
        ex.get("cpu_bench").cloned().unwrap_or(json!({ "skipped": true }))
    } else {
        bench_cpu_vs_llama(n_runs, 16, &tmp)?
    };
    let gpu_single = if cpu_only {
        json!({ "skipped": true })
    } else if let Some(ref ex) = existing {
        ex.get("gpu_single_35b")
            .cloned()
            .unwrap_or(json!({ "skipped": true }))
    } else {
        bench_gpu_single_qwen4_long_ctx(n_runs)?
    };

    let gpu_tri = if with_tri {
        let home = env::var("HOME").unwrap_or_default();
        let cand_a = PathBuf::from(&home)
            .join("models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf");
        let cand_b =
            PathBuf::from(&home).join("models/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf");
        let m125 = if cand_a.is_file() { cand_a } else { cand_b };
        if m125.is_file() {
            let exe = env::current_exe().map_err(|e| e.to_string())?;
            let out = Command::new(&exe)
                .args(["--child-tri", m125.to_str().unwrap()])
                .output()
                .map_err(|e| e.to_string())?;
            let txt = String::from_utf8_lossy(&out.stdout);
            if !out.status.success() {
                return Err(format!(
                    "child tri 125B failed:\n{txt}\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let line = txt
                .lines()
                .find_map(|l| l.strip_prefix("TRI_JSON:"))
                .ok_or("missing TRI_JSON")?;
            let mut val: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
            if let Some(lb) = resolve_llama_bin() {
                let gguf = GgufFile::open(&m125)?;
                let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
                let (ptxt, _) = build_code_prompt_tokens(&tok, 2240);
                let pf = tmp.join("tri-prompt.txt");
                fs::write(&pf, &ptxt).map_err(|e| e.to_string())?;
                let lout = Command::new(&lb)
                    .args([
                        "-m",
                        m125.to_str().unwrap(),
                        "-f",
                        pf.to_str().unwrap(),
                        "-n",
                        "128",
                        "--temp",
                        "0",
                        "-ngl",
                        "999",
                        "-c",
                        "4096",
                        "-t",
                        "16",
                        "--no-display-prompt",
                        "--no-conversation",
                        "--no-warmup",
                    ])
                    .output()
                    .map_err(|e| e.to_string())?;
                let (lpf, ldc) = parse_llama_perf(&String::from_utf8_lossy(&lout.stderr));
                val["llama_prefill_tok_s"] = json!(lpf);
                val["llama_decode_tok_s"] = json!(ldc);
                println!(
                    "[GPU 3x5090 125B 2.2K] Crucible: pf={:.1} K=1={:.1} K=2={:.1} tok/s | llama.cpp: pf={lpf:.1} dc={ldc:.1} tok/s",
                    val["prefill_tok_s"].as_f64().unwrap_or(0.0),
                    val["k1_decode_tok_s"].as_f64().unwrap_or(0.0),
                    val["k2_mtp_decode_tok_s"].as_f64().unwrap_or(0.0),
                );
            }
            val
        } else {
            json!({ "skipped": true })
        }
    } else {
        json!({ "skipped": true })
    };

    let receipt = json!({
        "milestone": "V53",
        "tag": tag,
        "gate1": g1,
        "cpu_bench": cpu_bench,
        "gpu_single_35b": gpu_single,
        "gpu_tri_125b": gpu_tri,
    });
    let _ = fs::write(&receipt_path, serde_json::to_string_pretty(&receipt).unwrap());
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V53 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
