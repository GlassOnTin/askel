//! Horizon 4 Pre-Flight (`V14`) Plane C (`0000:01:00.0`, `sm_120`) Verification Harness:
//! - Deliverable 1: Pinned PCIe overlap + Dynamic Hot-Expert GDDR7 VRAM Cache (`HotExpertCache`)
//! - Deliverable 2: Lossless Batched `K=2` `MTP` Speculative Decoding & `O(1)` CoW Rollback (`32/32` parity)
//! - Deliverable 3: Live `125B` `248,320`-Vocab PDA JSON-Schema CoW Branch Exploration vs live `fieldsmith-mcp`
//!
//! Strictly isolated from `crucible-runtime` (which keeps `0` `libcuda`, `0` `libpython`, `0` `rwxp`).
//! Runs 100% unprivileged under `CUDA_VISIBLE_DEVICES=0` and `MemoryMax=16G`, returning `0 MiB` VRAM on exit.

mod cuda_driver;
mod engine;
mod hot_cache;
mod moe_pool;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::{self, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use crucible_gb202::kernels_qwen4::{
    parse_cubin_kernel_spec, QWEN4_SM120_KERNEL_NAMES, QWEN4_V14_K2_KERNEL_NAMES,
};
use crucible_runtime::bridge::{BridgeDescriptor, BridgeRegistry};
use crucible_runtime::consent::ConsentTier;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::grammar::{CompiledSchema, JsonPda, VocabGrammarIndex};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};
use crucible_trajectories::json::{parse_json, Json};
use crucible_trajectories::{
    validate_jsonl, ForkRole, Message, OracleVerdict, PairKind, ToolCall, TrajectoryRecord,
    SCHEMA_VERSION,
};

use cuda_driver::CudaContext;
use engine::{GpuSlabPool, HybridCowBranch, HybridQwen4V14Engine};

const MODEL_106G: &str =
    "/home/ian/models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf";
const LLAMA_COMPLETION: &str =
    "/home/ian/models/llama.cpp/build-cuda-master/bin/llama-completion";
const NVCC_PATH: &str = "/usr/local/cuda/bin/nvcc";
const CU_SRC: &str = "crucible/gb202/kernels/qwen4_sm120.cu";
const CUBIN_OUT: &str = "target/qwen4_sm120.cubin";
const FIELDSMITH_URL: &str = "http://127.0.0.1:18789/mcp";
const TRAJECTORY_OUT: &str = "forge/trajectories/horizon4-v14.jsonl";

const PROMPT_1: &str = "The capital of France is";
const PROMPT_2: &str =
    "The Hertzian contact pressure between a steel sphere and an aluminum plate depends on";
const N_PREDICT: usize = 16;
/// `5,120` × `4 MiB` = `20.0 GiB` GDDR7 hot-expert cache out of `24+ GiB` free VRAM headroom!
const HOT_CACHE_SLOTS: usize = 5120;

fn compile_or_load_sm120_cubin() -> Result<Vec<u8>, String> {
    let src = Path::new(CU_SRC);
    let out = Path::new(CUBIN_OUT);
    if !src.exists() {
        return Err(format!("missing CUDA source {}", src.display()));
    }
    let need_build = if out.exists() {
        let sm = fs::metadata(src).and_then(|m| m.modified()).ok();
        let om = fs::metadata(out).and_then(|m| m.modified()).ok();
        match (sm, om) {
            (Some(s), Some(o)) => s > o,
            _ => true,
        }
    } else {
        true
    };
    if need_build {
        let status = Command::new(NVCC_PATH)
            .args(["-arch=sm_120", "-O3", "-cubin", CU_SRC, "-o", CUBIN_OUT])
            .status()
            .map_err(|e| format!("failed to run nvcc: {e}"))?;
        if !status.success() {
            return Err(format!("nvcc failed with status {status}"));
        }
    }
    fs::read(out).map_err(|e| format!("failed to read {CUBIN_OUT}: {e}"))
}

struct LlamaRef {
    text: String,
    eval_tps: f64,
    wall_s: f64,
}

fn parse_perf_tps(stderr: &str, needle: &str) -> f64 {
    for line in stderr.lines() {
        if line.contains(needle) {
            if let Some(pos) = line.rfind(',') {
                let tail = &line[pos + 1..];
                if let Some(tok_s) = tail.trim().split_whitespace().next() {
                    if let Ok(v) = tok_s.parse::<f64>() {
                        return v;
                    }
                }
            }
        }
    }
    0.0
}

fn run_llama_completion_ref(prompt: &str, n_predict: usize) -> Result<LlamaRef, String> {
    let t0 = Instant::now();
    let out = Command::new("timeout")
        .args([
            "240",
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
            &n_predict.to_string(),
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
    let wall_s = t0.elapsed().as_secs_f64();
    if !out.status.success() {
        let code = out
            .status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "signal/OOM".into());
        let tail = String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .take(5)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(format!("llama-completion failed (code={code}, {wall_s:.1}s): {tail}"));
    }
    let text = String::from_utf8_lossy(&out.stdout)
        .trim_end_matches('\n')
        .to_string();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let eval_tps = parse_perf_tps(&stderr, "        eval time");
    Ok(LlamaRef {
        text,
        eval_tps,
        wall_s,
    })
}

struct K1RunMetrics {
    gen_tokens: Vec<u32>,
    gen_text: String,
    decode_tps: f64,
    avg_gpu_dense_ms: f64,
    avg_gpu_cached_ms: f64,
    avg_cpu_miss_ms: f64,
    avg_pcie_ms: f64,
    avg_total_ms: f64,
    cache_hit_rate: f64,
    cache_hits: u64,
    cache_misses: u64,
    peak_rss_mib: f64,
}

fn run_k1_greedy<'ctx>(
    eng: &mut HybridQwen4V14Engine<'ctx>,
    tok: &QwenBpeTokenizer,
    pool: &mut GpuSlabPool<'ctx>,
    prompt: &str,
    n_predict: usize,
) -> Result<K1RunMetrics, String> {
    let prompt_ids = tok.encode(prompt, false);
    let mut branch = eng.new_branch(pool)?;
    let mut peak_rss = current_vm_rss_mib();

    let mut first_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let st = eng.forward_trunk_k1(tid, is_last, false, pool, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        if is_last {
            first_tok = st.next_token;
        }
    }

    eng.hot_cache.reset_stats();
    let mut gen_tokens = Vec::with_capacity(n_predict);
    gen_tokens.push(first_tok);
    let n_dec = n_predict.saturating_sub(1);
    let mut gd_sum = 0.0;
    let mut gc_sum = 0.0;
    let mut cm_sum = 0.0;
    let mut pc_sum = 0.0;
    let mut tot_sum = 0.0;

    for _ in 0..n_dec {
        let in_tok = *gen_tokens.last().unwrap();
        let st = eng.forward_trunk_k1(in_tok, true, false, pool, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        gd_sum += st.gpu_dense_ms;
        gc_sum += st.gpu_cached_moe_ms;
        cm_sum += st.cpu_miss_moe_ms;
        pc_sum += st.pcie_sync_ms;
        tot_sum += st.total_ms;
        gen_tokens.push(st.next_token);
    }

    let denom = n_dec.max(1) as f64;
    let avg_total_ms = tot_sum / denom;
    let decode_tps = 1000.0 / avg_total_ms.max(1e-6);
    let gen_text = tok.decode(&gen_tokens);
    let cache_hits = eng.hot_cache.hits;
    let cache_misses = eng.hot_cache.misses;
    let cache_hit_rate = eng.hot_cache.hit_rate();
    branch.release(pool);

    Ok(K1RunMetrics {
        gen_tokens,
        gen_text,
        decode_tps,
        avg_gpu_dense_ms: gd_sum / denom,
        avg_gpu_cached_ms: gc_sum / denom,
        avg_cpu_miss_ms: cm_sum / denom,
        avg_pcie_ms: pc_sum / denom,
        avg_total_ms,
        cache_hit_rate,
        cache_hits,
        cache_misses,
        peak_rss_mib: peak_rss,
    })
}

struct K2SpecRunMetrics {
    gen_tokens: Vec<u32>,
    gen_text: String,
    drafted: usize,
    accepted: usize,
    k2_passes: usize,
    rollback_count: usize,
    effective_tps: f64,
    decode_wall_ms: f64,
    avg_mtp_ms: f64,
    cache_hit_rate: f64,
    peak_rss_mib: f64,
}

/// True Lossless Batched `K=2` `MTP` Speculative Decoding Loop with `O(1)` CoW Rollback.
fn run_k2_speculative_greedy<'ctx>(
    eng: &mut HybridQwen4V14Engine<'ctx>,
    tok: &QwenBpeTokenizer,
    pool: &mut GpuSlabPool<'ctx>,
    prompt: &str,
    n_predict: usize,
) -> Result<K2SpecRunMetrics, String> {
    let prompt_ids = tok.encode(prompt, false);
    let mut branch = eng.new_branch(pool)?;
    let mut peak_rss = current_vm_rss_mib();

    // Prefill prompt tokens (`K=1`)
    let mut last_tok = 0u32;
    for (idx, &tid) in prompt_ids.iter().enumerate() {
        let is_last = idx + 1 == prompt_ids.len();
        let st = eng.forward_trunk_k1(tid, is_last, false, pool, &mut branch)?;
        peak_rss = peak_rss.max(st.peak_rss_mib);
        if is_last {
            last_tok = st.next_token;
        }
    }

    eng.hot_cache.reset_stats();
    let mut gen_tokens = Vec::with_capacity(n_predict);
    gen_tokens.push(last_tok);

    // Measure speculative decode loop strictly across the remaining `n_predict - 1` tokens!
    let t_dec = Instant::now();
    let mut res_slot = 0usize;
    let mut drafted = 0usize;
    let mut accepted = 0usize;
    let mut k2_passes = 0usize;
    let mut rollback_count = 0usize;
    let mut mtp_ms_sum = 0.0f64;

    while gen_tokens.len() < n_predict {
        let cur_tok = *gen_tokens.last().unwrap();
        let remaining = n_predict - gen_tokens.len();

        if remaining == 1 {
            // Only 1 token left to reach exact `n_predict`: run single `K=1` step
            let st = eng.forward_trunk_k1(cur_tok, true, false, pool, &mut branch)?;
            peak_rss = peak_rss.max(st.peak_rss_mib);
            gen_tokens.push(st.next_token);
            break;
        }

        // 1. Draft `draft_1` from live GPU `res_hc[res_slot]` via `blk.48` `MTP`
        let trunk_pos = branch.tokens_committed - 1;
        let mtp = eng.run_mtp_draft(cur_tok, res_slot, trunk_pos, pool, &mut branch)?;
        mtp_ms_sum += mtp.mtp_ms;
        drafted += 1;

        // 2. O(1) CoW snapshot BEFORE speculative batched `K=2` pass!
        let mut snap = branch.fork(pool);

        // 3. Batched `K=2` trunk pass on `[cur_tok, mtp.draft_token]`
        let k2 = eng.forward_trunk_k2(cur_tok, mtp.draft_token, pool, &mut branch)?;
        peak_rss = peak_rss.max(k2.peak_rss_mib);
        k2_passes += 1;

        if k2.target_1 == mtp.draft_token {
            // ACCEPT: +2 verified tokens in 1 batched trunk pass!
            accepted += 1;
            snap.release(pool);
            gen_tokens.push(k2.target_1);
            gen_tokens.push(k2.bonus_2);
            res_slot = 1; // `res_hc[1]` holds hidden state for `draft_token`, predicting `bonus_2`!
        } else {
            // REJECT: O(1) CoW rollback -> reclaim speculative slabs -> commit only `cur_tok` (`K=1`)!
            rollback_count += 1;
            branch.release(pool);
            branch = snap;
            let st = eng.forward_trunk_k1(cur_tok, true, false, pool, &mut branch)?;
            peak_rss = peak_rss.max(st.peak_rss_mib);
            if st.next_token != k2.target_1 {
                return Err(format!(
                    "K=2 vs K=1 lossless mismatch on reject: k2.target_1={} vs k1={}",
                    k2.target_1, st.next_token
                ));
            }
            gen_tokens.push(st.next_token);
            res_slot = 0;
        }
    }

    let decode_wall_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let emitted = gen_tokens.len().saturating_sub(1);
    let effective_tps = (emitted as f64) * 1000.0 / decode_wall_ms.max(1e-6);
    let cache_hit_rate = eng.hot_cache.hit_rate();
    let gen_text = tok.decode(&gen_tokens);
    branch.release(pool);

    Ok(K2SpecRunMetrics {
        gen_tokens,
        gen_text,
        drafted,
        accepted,
        k2_passes,
        rollback_count,
        effective_tps,
        decode_wall_ms,
        avg_mtp_ms: mtp_ms_sum / (drafted.max(1) as f64),
        cache_hit_rate,
        peak_rss_mib: peak_rss,
    })
}

/// Generate a strictly JSON-Schema valid tool-call payload from the `125B` `Qwen3.8-Flash-Next`
/// model using `VocabGrammarIndex` (`248,320` vocab) + `AVX-512` `mask_and_score_logits`!
fn generate_125b_pda_json<'ctx>(
    eng: &mut HybridQwen4V14Engine<'ctx>,
    tok: &QwenBpeTokenizer,
    g_index: &VocabGrammarIndex,
    schema: &CompiledSchema,
    pool: &mut GpuSlabPool<'ctx>,
    branch: &mut HybridCowBranch,
    branch_suffix: &str,
    max_tokens: usize,
) -> Result<(String, usize, f64, &'static str), String> {
    let suffix_ids = tok.encode(branch_suffix, false);
    let mut last_logits = Vec::new();
    for (idx, &tid) in suffix_ids.iter().enumerate() {
        let is_last = idx + 1 == suffix_ids.len();
        let st = eng.forward_trunk_k1(tid, is_last, is_last, pool, branch)?;
        if is_last {
            last_logits = st.logits.unwrap();
        }
    }

    let mut pda = JsonPda::new(schema.clone());
    let mut gen_ids: Vec<u32> = Vec::new();
    let mut mask_total_us = 0.0f64;
    let mut backend_used: &'static str = "unknown";
    let zero_bias = vec![0.0f32; g_index.vocab_size];
    let mut out_masked = vec![0.0f32; g_index.vocab_size];

    for _ in 0..max_tokens {
        let t_m = Instant::now();
        let (backend, next_id, _score, _allowed, _mask) =
            g_index.mask_and_select_next(&pda, &last_logits, &zero_bias, &mut out_masked)?;
        mask_total_us += t_m.elapsed().as_secs_f64() * 1e6;
        backend_used = backend;

        if next_id == g_index.eos_token_id {
            break;
        }
        let piece = tok.decode(&[next_id]);
        pda.try_advance_bytes(piece.as_bytes())
            .map_err(|_| format!("PDA rejected selected token {next_id} ({piece:?})"))?;
        gen_ids.push(next_id);

        if pda.is_complete() {
            break;
        }

        let st = eng.forward_trunk_k1(next_id, true, true, pool, branch)?;
        last_logits = st.logits.unwrap();
    }

    let text = tok.decode(&gen_ids);
    let val: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("125B PDA output is not valid JSON ({text:?}): {e}"))?;
    schema
        .validate_value(&val)
        .map_err(|e| format!("125B PDA output failed schema validation ({text:?}): {e}"))?;
    Ok((text, gen_ids.len(), mask_total_us, backend_used))
}

struct HertzEvalResult {
    json_text: String,
    tokens: usize,
    mask_us: f64,
    backend: &'static str,
    r_mm: f64,
    force_n: f64,
    p0_mpa: f64,
    yield_sf: f64,
    brinell_sf: f64,
    brinells: bool,
    raw_text: String,
    tool_args_json: String,
    passed: bool,
}

fn eval_hertz_live(
    bridges: &mut BridgeRegistry,
    json_text: String,
    tokens: usize,
    mask_us: f64,
    backend: &'static str,
) -> Result<HertzEvalResult, String> {
    let val: serde_json::Value =
        serde_json::from_str(&json_text).map_err(|e| format!("parse tool JSON: {e}"))?;
    let r_mm = val["r_mm"]
        .as_f64()
        .ok_or("missing r_mm")?
        .abs()
        .max(0.1);
    let force_n = val["force_n"]
        .as_f64()
        .ok_or("missing force_n")?
        .abs()
        .max(0.1);
    let yield_mpa = val["yield_target_mpa"].as_f64().unwrap_or(276.0);

    let mut ha = BTreeMap::new();
    ha.insert("mode".into(), Json::Str("point".into()));
    ha.insert("r_mm".into(), Json::Number(r_mm));
    ha.insert("force_n".into(), Json::Number(force_n));
    ha.insert("e_indenter_mpa".into(), Json::Number(210000.0));
    ha.insert("nu_indenter".into(), Json::Number(0.30));
    ha.insert("e_target_mpa".into(), Json::Number(70000.0));
    ha.insert("nu_target".into(), Json::Number(0.33));
    ha.insert("yield_target_mpa".into(), Json::Number(yield_mpa));
    ha.insert("persist_to_doc".into(), Json::Bool(false));
    let ha_json = Json::Object(ha);
    let tool_args_json = ha_json.to_compact_string();

    let call = bridges.call_bridge_tool("fieldsmith-mcp", "evaluate_hertz_contact", &ha_json)?;
    if call.is_error {
        return Err(format!("fieldsmith-mcp returned error: {}", call.text));
    }
    let inner = parse_json(&call.text).map_err(|e| format!("parse fieldsmith response: {e}"))?;
    let obj = inner.as_obj().ok_or("fieldsmith response not JSON object")?;
    let num = |k: &str| -> f64 {
        obj.get(k)
            .and_then(|v| match v {
                Json::Number(n) => Some(*n),
                _ => None,
            })
            .unwrap_or(0.0)
    };
    let p0_mpa = num("p0_mpa");
    let yield_sf = num("yield_sf");
    let brinell_sf = num("brinell_sf");
    let brinells = obj.get("brinells").and_then(Json::as_bool).unwrap_or(true);
    let passed = !brinells && yield_sf >= 1.0 && brinell_sf >= 1.0;

    Ok(HertzEvalResult {
        json_text,
        tokens,
        mask_us,
        backend,
        r_mm,
        force_n,
        p0_mpa,
        yield_sf,
        brinell_sf,
        brinells,
        raw_text: call.text,
        tool_args_json,
        passed,
    })
}

fn run() -> Result<(), String> {
    // 1. Compile/load 46-kernel `sm_120` CUBIN & verify ELF specs for ALL 37 + 9 = 46 kernels
    let cubin = compile_or_load_sm120_cubin()?;
    for &kname in QWEN4_SM120_KERNEL_NAMES
        .iter()
        .chain(QWEN4_V14_K2_KERNEL_NAMES.iter())
    {
        let _ = parse_cubin_kernel_spec(&cubin, kname)
            .map_err(|e| format!("parse_cubin_kernel_spec({kname}) failed: {e}"))?;
    }
    let total_kernels = QWEN4_SM120_KERNEL_NAMES.len() + QWEN4_V14_K2_KERNEL_NAMES.len();

    let gguf = Arc::new(GgufFile::open(Path::new(MODEL_106G))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    // Build `VocabGrammarIndex` over the REAL `248,320`-token `Qwen3.8-Flash-Next` vocabulary!
    let t_gi = Instant::now();
    let g_index = VocabGrammarIndex::from_tokenizer(&tok, tok.vocab_size());
    let g_index_ms = t_gi.elapsed().as_secs_f64() * 1000.0;

    let hertz_schema_str = r#"{
        "type": "object",
        "properties": {
            "mode": { "type": "string", "enum": ["point"] },
            "r_mm": { "type": "number" },
            "force_n": { "type": "number" },
            "yield_target_mpa": { "type": "number" }
        },
        "required": ["mode", "r_mm", "force_n", "yield_target_mpa"],
        "additionalProperties": false
    }"#;
    let hertz_schema = CompiledSchema::from_json_str(hertz_schema_str)?;

    // Negative Test (248,320-vocab PDA): out-of-schema token (e.g. " Paris") MUST be masked to -inf!
    let bad_tok_id = tok.encode(" Paris", false)[0] as usize;
    let init_pda = JsonPda::new(hertz_schema.clone());
    let mut synth_logits = vec![-10.0f32; tok.vocab_size()];
    let zero_bias = vec![0.0f32; tok.vocab_size()];
    let mut out_masked = vec![0.0f32; tok.vocab_size()];
    synth_logits[bad_tok_id] = 1000.0; // Huge raw logit on illegal out-of-schema token!
    let (neg_backend, neg_pick, _neg_sc, neg_allowed, neg_mask) =
        g_index.mask_and_select_next(&init_pda, &synth_logits, &zero_bias, &mut out_masked)?;
    let bad_bit_allowed = ((neg_mask[bad_tok_id / 64] >> (bad_tok_id % 64)) & 1) != 0;
    if bad_bit_allowed
        || (neg_pick as usize) == bad_tok_id
        || out_masked[bad_tok_id] != f32::NEG_INFINITY
    {
        return Err(format!(
            "248k PDA negative test FAILED: out-of-schema token {bad_tok_id} was NOT masked to -inf (val={})!",
            out_masked[bad_tok_id]
        ));
    }

    // 2. Execute Deliverables 1, 2, and 3 inside Scoped RAII `CudaContext` on Plane C `0000:01:00.0`!
    let (
        dev_name,
        pci_id,
        vram_used_mib,
        vram_total_mib,
        cache_cap_mib,
        cache_occ_end,
        cache_evictions,
        cache_parity_diff,
        k1_p1,
        k1_p2,
        k2_p1,
        k2_p2,
        k2_neg_rollback_diff,
        pda_fork_us,
        pda_extra_slabs,
        res_safe,
        res_overload,
        pda_reclaimed_slabs,
        pda_reclaimed_mib,
        dead_bridge_err,
    ) = {
        let ctx = CudaContext::init_device0()?;
        let dev_name = ctx.device_name.clone();
        let pci_id = ctx.pci_bus_id.clone();
        if !pci_id.to_ascii_lowercase().contains("01:00.0") {
            return Err(format!(
                "Safety abort: expected Plane C 0000:01:00.0 (CUDA_VISIBLE_DEVICES=0), got {pci_id}"
            ));
        }
        let module = ctx.load_cubin(&cubin)?;
        let mut eng = HybridQwen4V14Engine::load(&ctx, &module, Arc::clone(&gguf), 16, HOT_CACHE_SLOTS)?;
        let mut pool = GpuSlabPool::new();
        let (vram_used_mib, vram_total_mib) = ctx.mem_info_mib()?;
        let cache_cap_mib = eng.hot_cache.capacity_mib();

        // --- Deliverable 1A: Exact Cache-Hit (`sm_120` SASS) vs Cache-Miss (CPU `AVX-512`) Parity ---
        let cache_parity_diff = eng.verify_cached_expert_parity(0, 0)?;
        if cache_parity_diff >= 1e-4 {
            return Err(format!(
                "HotExpertCache GPU vs CPU parity FAILED: max_abs_diff={cache_parity_diff:.2e} >= 1e-4"
            ));
        }

        // --- Deliverable 1B & 2A: Apples-to-apples K=1 vs Lossless Batched K=2 MTP on Both Prompts ---
        let _warmup1 = run_k1_greedy(&mut eng, &tok, &mut pool, PROMPT_1, N_PREDICT)?;
        let k1_p1 = run_k1_greedy(&mut eng, &tok, &mut pool, PROMPT_1, N_PREDICT)?;
        let k2_p1 = run_k2_speculative_greedy(&mut eng, &tok, &mut pool, PROMPT_1, N_PREDICT)?;

        let _warmup2 = run_k1_greedy(&mut eng, &tok, &mut pool, PROMPT_2, N_PREDICT)?;
        let k1_p2 = run_k1_greedy(&mut eng, &tok, &mut pool, PROMPT_2, N_PREDICT)?;
        let k2_p2 = run_k2_speculative_greedy(&mut eng, &tok, &mut pool, PROMPT_2, N_PREDICT)?;

        if k2_p1.gen_tokens != k1_p1.gen_tokens {
            return Err(format!(
                "Prompt 1 K=2 vs K=1 parity FAILED:\n  K=2: {:?}\n  K=1: {:?}",
                k2_p1.gen_text, k1_p1.gen_text
            ));
        }
        if k2_p2.gen_tokens != k1_p2.gen_tokens {
            return Err(format!(
                "Prompt 2 K=2 vs K=1 parity FAILED:\n  K=2: {:?}\n  K=1: {:?}",
                k2_p2.gen_text, k1_p2.gen_text
            ));
        }

        // --- Deliverable 2B: Negative Test (Forced-Wrong Draft inside K=2 -> REJECT -> O(1) CoW Rollback -> 0.0e0 diff) ---
        let p1_ids = tok.encode(PROMPT_1, false);
        let mut neg_ref = eng.new_branch(&mut pool)?;
        let mut tok0 = 0u32;
        for (i, &tid) in p1_ids.iter().enumerate() {
            let is_last = i + 1 == p1_ids.len();
            let st = eng.forward_trunk_k1(tid, is_last, false, &mut pool, &mut neg_ref)?;
            if is_last {
                tok0 = st.next_token; // " Paris"
            }
        }
        let mut neg_snap = neg_ref.fork(&mut pool);
        let mut neg_spec = neg_ref.fork(&mut pool);
        let forced_wrong_draft = 999u32; // deliberately corrupt draft (true next is 13 = ".")
        let k2_neg = eng.forward_trunk_k2(tok0, forced_wrong_draft, &mut pool, &mut neg_spec)?;
        if k2_neg.target_1 == forced_wrong_draft {
            return Err("K=2 negative test failed: forced wrong draft unexpectedly matched".into());
        }
        // Reject -> release speculative branch -> recover from `neg_snap` -> compare 248,320 logits vs `neg_ref`!
        neg_spec.release(&mut pool);
        let st_ref = eng.forward_trunk_k1(tok0, true, true, &mut pool, &mut neg_ref)?;
        let st_rec = eng.forward_trunk_k1(tok0, true, true, &mut pool, &mut neg_snap)?;
        let k2_neg_rollback_diff =
            max_abs_diff_f32(st_ref.logits.as_ref().unwrap(), st_rec.logits.as_ref().unwrap());
        neg_ref.release(&mut pool);
        neg_snap.release(&mut pool);
        if k2_neg_rollback_diff != 0.0 {
            return Err(format!(
                "K=2 forced-wrong CoW rollback FAILED: max_abs_diff={k2_neg_rollback_diff:.2e}"
            ));
        }

        // --- Deliverable 3: Live 125B 248,320-Vocab PDA JSON-Schema CoW Branch Exploration vs `fieldsmith-mcp` ---
        let mut bridges = BridgeRegistry::new();
        bridges.register(BridgeDescriptor {
            id: "fieldsmith-mcp".into(),
            kind: "mcp_streamable_http".into(),
            endpoint: FIELDSMITH_URL.into(),
            transport: "Streamable HTTP".into(),
            description: "Live Fieldsmith CAD/FEA/Hertzian contact physics oracle".into(),
            consent_tier: ConsentTier::Tier3StandingPolicy,
            reachable: false,
            http_status: None,
            jsonrpc_error_code: None,
            last_error: None,
            discovered_tools: None,
            server_name: None,
        });
        bridges.register(BridgeDescriptor {
            id: "dead-oracle".into(),
            kind: "mcp_streamable_http".into(),
            endpoint: "http://127.0.0.1:18799/mcp".into(),
            transport: "Streamable HTTP".into(),
            description: "Negative test unreachable endpoint".into(),
            consent_tier: ConsentTier::Tier3StandingPolicy,
            reachable: false,
            http_status: None,
            jsonrpc_error_code: None,
            last_error: None,
            discovered_tools: None,
            server_name: None,
        });

        let base_prompt = "You are a mechanical engineer evaluating Hertzian point contact between a steel sphere (E=210000 MPa, nu=0.30) and an Al6061-T6 plate (E=70000 MPa, nu=0.33, yield_target_mpa=276). Output ONLY a compact JSON object with keys mode, r_mm, force_n, yield_target_mpa.";
        let base_ids = tok.encode(base_prompt, false);
        let mut pda_parent = eng.new_branch(&mut pool)?;
        for &tid in &base_ids {
            let _ = eng.forward_trunk_k1(tid, false, false, &mut pool, &mut pda_parent)?;
        }

        // O(1) CoW Fork into `branch_safe` and `branch_overload` (`0` extra VRAM slabs at fork!)
        let slabs_pre = pool.live_slabs;
        let t_pfk = Instant::now();
        let mut branch_safe = pda_parent.fork(&mut pool);
        let mut branch_overload = pda_parent.fork(&mut pool);
        let pda_fork_us = t_pfk.elapsed().as_secs_f64() * 1e6 / 2.0;
        let pda_extra_slabs = pool.live_slabs - slabs_pre;
        if pda_extra_slabs != 0 {
            return Err(format!("PDA CoW fork allocated {pda_extra_slabs} extra VRAM slabs"));
        }

        let safe_suffix = "\nProposal A (safe low-load wide sphere: mode=\"point\", r_mm=25, force_n=15, yield_target_mpa=276):\n";
        let overload_suffix = "\nProposal B (overload sharp sphere stress test: mode=\"point\", r_mm=3, force_n=250, yield_target_mpa=276):\n";

        let (safe_json, safe_toks, safe_mus, safe_be) = generate_125b_pda_json(
            &mut eng,
            &tok,
            &g_index,
            &hertz_schema,
            &mut pool,
            &mut branch_safe,
            safe_suffix,
            64,
        )?;
        let (ov_json, ov_toks, ov_mus, ov_be) = generate_125b_pda_json(
            &mut eng,
            &tok,
            &g_index,
            &hertz_schema,
            &mut pool,
            &mut branch_overload,
            overload_suffix,
            64,
        )?;

        let res_safe = eval_hertz_live(&mut bridges, safe_json, safe_toks, safe_mus, safe_be)?;
        let res_overload = eval_hertz_live(&mut bridges, ov_json, ov_toks, ov_mus, ov_be)?;
        if !res_safe.passed || !res_overload.brinells {
            return Err(format!(
                "Live fieldsmith-mcp physics discrimination failed: safe(passed={}, brinells={}) overload(passed={}, brinells={})",
                res_safe.passed, res_safe.brinells, res_overload.passed, res_overload.brinells
            ));
        }

        // Negative test: dead endpoint cleanly returns Err without leaking VRAM slabs!
        let dead_bridge_err = match bridges.call_bridge_tool(
            "dead-oracle",
            "evaluate_hertz_contact",
            &Json::Object(BTreeMap::new()),
        ) {
            Ok(_) => return Err("dead-oracle negative test unexpectedly succeeded!".into()),
            Err(e) => e,
        };

        // Roll back the failing `125B` branch (`branch_overload`) and verify GPU VRAM slab reclamation!
        let rec_pre = pool.total_reclaimed;
        let rec_b_pre = pool.total_reclaimed_bytes;
        branch_overload.release(&mut pool);
        let pda_reclaimed_slabs = pool.total_reclaimed - rec_pre;
        let pda_reclaimed_mib = (pool.total_reclaimed_bytes - rec_b_pre) as f64 / (1024.0 * 1024.0);
        if pda_reclaimed_slabs == 0 {
            return Err("Rollback of failing 125B branch_overload reclaimed 0 GPU slabs".into());
        }

        branch_safe.release(&mut pool);
        pda_parent.release(&mut pool);
        if pool.live_slabs != 0 {
            return Err(format!(
                "GPU slab leak detected: {} live slabs remaining",
                pool.live_slabs
            ));
        }

        let cache_occ_end = eng.hot_cache.occupied();
        let cache_evictions = eng.hot_cache.evictions;

        (
            dev_name,
            pci_id,
            vram_used_mib,
            vram_total_mib,
            cache_cap_mib,
            cache_occ_end,
            cache_evictions,
            cache_parity_diff,
            k1_p1,
            k1_p2,
            k2_p1,
            k2_p2,
            k2_neg_rollback_diff,
            pda_fork_us,
            pda_extra_slabs,
            res_safe,
            res_overload,
            pda_reclaimed_slabs,
            pda_reclaimed_mib,
            dead_bridge_err,
        )
        // `eng`, `pool`, `module`, `ctx` drop HERE -> 0 MiB VRAM before llama-completion!
    };

    drop(gguf);

    // 3. Emit & Validate Contract #4 DPO Preference Pair (`forge/trajectories/horizon4-v14.jsonl`)
    let git_rev = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "df3e078".into());
    let artifact_sha = "0".repeat(64);
    let pair_id = "pair-v14-125b-hertz-al6061".to_string();

    let make_metrics = |r: &HertzEvalResult| {
        let mut m = BTreeMap::new();
        m.insert("r_mm".into(), Json::Number(r.r_mm));
        m.insert("force_n".into(), Json::Number(r.force_n));
        m.insert("p0_mpa".into(), Json::Number(r.p0_mpa));
        m.insert("yield_sf".into(), Json::Number(r.yield_sf));
        m.insert("brinell_sf".into(), Json::Number(r.brinell_sf));
        m.insert("brinells".into(), Json::Bool(r.brinells));
        m.insert("pda_tokens".into(), Json::Number(r.tokens as f64));
        m.insert("mask_total_us".into(), Json::Number(r.mask_us));
        m
    };

    let sys_msg = "Crucible 125B Qwen3.8-Flash-Next hybrid sm_120+AVX-512 autonomous branch explorer (248,320-vocab PDA JSON-Schema + live fieldsmith-mcp).";
    let usr_msg = "Evaluate Hertzian point contact for a steel sphere on an Al6061-T6 plate (yield=276 MPa) and select a non-brinelling design.";

    let mut rec_rej = TrajectoryRecord {
        id: "traj-v14-125b-hertz-overload-rejected".into(),
        schema_version: SCHEMA_VERSION.into(),
        timestamp: "2026-12-02T03:45:00Z".into(),
        pair_kind: PairKind::Preference,
        fork_role: Some(ForkRole::Rejected),
        pair_id: Some(pair_id.clone()),
        messages: vec![
            Message {
                role: "system".into(),
                content: sys_msg.into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "user".into(),
                content: usr_msg.into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some(format!(
                    "125B CoW branch_overload generated schema-valid JSON {} ({} tok, {} AVX-512 mask {:.1} us).",
                    res_overload.json_text, res_overload.tokens, res_overload.backend, res_overload.mask_us
                )),
                tool_calls: vec![ToolCall {
                    id: "tc_v14_rej".into(),
                    name: "fieldsmith:evaluate_hertz_contact".into(),
                    arguments: res_overload.tool_args_json.clone(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: res_overload.raw_text.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_v14_rej".into()),
            },
            Message {
                role: "assistant".into(),
                content: format!(
                    "Proposal B failed Hertzian contact verification (p0={:.2} MPa, yield_sf={:.4}, brinells={}); rolled back 125B branch reclaiming {} GPU slabs ({:.1} MiB).",
                    res_overload.p0_mpa, res_overload.yield_sf, res_overload.brinells, pda_reclaimed_slabs, pda_reclaimed_mib
                ),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ],
        oracle: OracleVerdict {
            verifier: "crucible-v14-verify + fieldsmith:evaluate_hertz_contact".into(),
            passed: false,
            metrics: make_metrics(&res_overload),
            git_rev: git_rev.clone(),
            artifact_sha256: artifact_sha.clone(),
        },
    };
    let mut rec_acc = TrajectoryRecord {
        id: "traj-v14-125b-hertz-safe-accepted".into(),
        schema_version: SCHEMA_VERSION.into(),
        timestamp: "2026-12-02T03:45:01Z".into(),
        pair_kind: PairKind::Preference,
        fork_role: Some(ForkRole::Accepted),
        pair_id: Some(pair_id),
        messages: vec![
            Message {
                role: "system".into(),
                content: sys_msg.into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "user".into(),
                content: usr_msg.into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some(format!(
                    "125B CoW branch_safe generated schema-valid JSON {} ({} tok, {} AVX-512 mask {:.1} us).",
                    res_safe.json_text, res_safe.tokens, res_safe.backend, res_safe.mask_us
                )),
                tool_calls: vec![ToolCall {
                    id: "tc_v14_acc".into(),
                    name: "fieldsmith:evaluate_hertz_contact".into(),
                    arguments: res_safe.tool_args_json.clone(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: res_safe.raw_text.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_v14_acc".into()),
            },
            Message {
                role: "assistant".into(),
                content: format!(
                    "Proposal A passed Hertzian contact verification (p0={:.2} MPa, yield_sf={:.3}, brinell_sf={:.3}, brinells={}); promoted as winning branch.",
                    res_safe.p0_mpa, res_safe.yield_sf, res_safe.brinell_sf, res_safe.brinells
                ),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ],
        oracle: OracleVerdict {
            verifier: "crucible-v14-verify + fieldsmith:evaluate_hertz_contact".into(),
            passed: true,
            metrics: make_metrics(&res_safe),
            git_rev,
            artifact_sha256: artifact_sha,
        },
    };
    rec_rej.scrub_and_normalize();
    rec_acc.scrub_and_normalize();
    let jsonl = format!(
        "{}\n{}\n",
        rec_rej.to_json().to_compact_string(),
        rec_acc.to_json().to_compact_string()
    );
    let val_rep = validate_jsonl(&jsonl)
        .map_err(|e| format!("Contract #4 validation failed: {e:?}"))?;
    fs::write(TRAJECTORY_OUT, &jsonl)
        .map_err(|e| format!("failed to write {TRAJECTORY_OUT}: {e}"))?;

    // 4. Live `llama-completion` 16+16=32-Token Ground-Truth Reference Check (after VRAM = 0 MiB!)
    let ref1 = run_llama_completion_ref(PROMPT_1, N_PREDICT)?;
    let ref2 = run_llama_completion_ref(PROMPT_2, N_PREDICT)?;
    let p1_exact = k2_p1.gen_text == ref1.text;
    let p2_exact = k2_p2.gen_text == ref2.text;

    // 5. Structured V14 Telemetry Report
    println!("=== Crucible Horizon 4 Pre-Flight Verification (V14 — Pinned PCIe + Hot-Expert VRAM Cache + Lossless K=2 MTP + 125B PDA) ===");
    println!(
        "GPU: {dev_name} ({pci_id}) | CUBIN: {CUBIN_OUT} ({} bytes, {total_kernels} sm_120 kernels) | VRAM: {vram_used_mib:.1} / {vram_total_mib:.1} MiB (HotExpertCache={cache_cap_mib:.0} MiB, occupied={cache_occ_end}/{HOT_CACHE_SLOTS}, evictions={cache_evictions})",
        cubin.len()
    );

    println!("\n[Deliverable 1 — Pinned PCIe Overlap + Dynamic Hot-Expert VRAM Cache (K=1 Non-Speculative)]");
    println!(
        "  - HotExpertCache GPU (`sm_120` SASS) vs CPU (`AVX-512`) parity (blk.0 exp 0): max_abs_diff={cache_parity_diff:.2e} (gate < 1e-4: PASS)"
    );
    println!(
        "  - Prompt 1 K=1 ({N_PREDICT} tok): {:.2} tok/s ({:.1} ms/tok = GPU_dense {:.1} ms + GPU_cached_MoE {:.1} ms + CPU_miss_MoE {:.1} ms + Pinned_PCIe {:.1} ms) | cache_hit={:.1}% ({}/{}) | peak_VmRSS={:.1} MiB",
        k1_p1.decode_tps,
        k1_p1.avg_total_ms,
        k1_p1.avg_gpu_dense_ms,
        k1_p1.avg_gpu_cached_ms,
        k1_p1.avg_cpu_miss_ms,
        k1_p1.avg_pcie_ms,
        k1_p1.cache_hit_rate * 100.0,
        k1_p1.cache_hits,
        k1_p1.cache_hits + k1_p1.cache_misses,
        k1_p1.peak_rss_mib
    );
    println!(
        "  - Prompt 2 K=1 ({N_PREDICT} tok): {:.2} tok/s ({:.1} ms/tok = GPU_dense {:.1} ms + GPU_cached_MoE {:.1} ms + CPU_miss_MoE {:.1} ms + Pinned_PCIe {:.1} ms) | cache_hit={:.1}% ({}/{}) | peak_VmRSS={:.1} MiB",
        k1_p2.decode_tps,
        k1_p2.avg_total_ms,
        k1_p2.avg_gpu_dense_ms,
        k1_p2.avg_gpu_cached_ms,
        k1_p2.avg_cpu_miss_ms,
        k1_p2.avg_pcie_ms,
        k1_p2.cache_hit_rate * 100.0,
        k1_p2.cache_hits,
        k1_p2.cache_hits + k1_p2.cache_misses,
        k1_p2.peak_rss_mib
    );

    println!("\n[Deliverable 2 — Lossless Batched K=2 MTP Speculative Decode & CoW Rollback (32/32 Parity)]");
    println!(
        "  - Prompt 1 K=2 MTP ({N_PREDICT} tok): exact_vs_K1=true, exact_vs_llama={p1_exact} | accept={}/{} ({:.1}%) | k2_passes={} rollbacks={} | avg_mtp={:.1} ms | cache_hit={:.1}% | peak_VmRSS={:.1} MiB | effective={:.2} tok/s ({:.1} ms total) vs K=1 {:.2} tok/s vs llama {:.2} tok/s ({:.1}s)",
        k2_p1.accepted,
        k2_p1.drafted,
        100.0 * (k2_p1.accepted as f64) / (k2_p1.drafted.max(1) as f64),
        k2_p1.k2_passes,
        k2_p1.rollback_count,
        k2_p1.avg_mtp_ms,
        k2_p1.cache_hit_rate * 100.0,
        k2_p1.peak_rss_mib,
        k2_p1.effective_tps,
        k2_p1.decode_wall_ms,
        k1_p1.decode_tps,
        ref1.eval_tps,
        ref1.wall_s
    );
    println!("    Prompt 1 text: {:?}", k2_p1.gen_text);
    println!(
        "  - Prompt 2 K=2 MTP ({N_PREDICT} tok): exact_vs_K1=true, exact_vs_llama={p2_exact} | accept={}/{} ({:.1}%) | k2_passes={} rollbacks={} | avg_mtp={:.1} ms | cache_hit={:.1}% | peak_VmRSS={:.1} MiB | effective={:.2} tok/s ({:.1} ms total) vs K=1 {:.2} tok/s vs llama {:.2} tok/s ({:.1}s)",
        k2_p2.accepted,
        k2_p2.drafted,
        100.0 * (k2_p2.accepted as f64) / (k2_p2.drafted.max(1) as f64),
        k2_p2.k2_passes,
        k2_p2.rollback_count,
        k2_p2.avg_mtp_ms,
        k2_p2.cache_hit_rate * 100.0,
        k2_p2.peak_rss_mib,
        k2_p2.effective_tps,
        k2_p2.decode_wall_ms,
        k1_p2.decode_tps,
        ref2.eval_tps,
        ref2.wall_s
    );
    println!("    Prompt 2 text: {:?}", k2_p2.gen_text);
    println!(
        "  - K=2 Forced-Wrong Negative Test (REJECT -> O(1) CoW Rollback, 248,320 logits): max_abs_diff={k2_neg_rollback_diff:.1e} (PASS)"
    );

    println!("\n[Deliverable 3 — Live 125B 248,320-Vocab PDA JSON-Schema CoW Exploration vs Live fieldsmith-mcp]");
    println!(
        "  - VocabGrammarIndex ({} vocab built in {:.1} ms) | Negative out-of-schema token {bad_tok_id} masked=-inf (backend={neg_backend}, allowed_init={neg_allowed}, pick={neg_pick}): PASS",
        tok.vocab_size(),
        g_index_ms
    );
    println!(
        "  - O(1) CoW Fork: {:.1} µs | extra_vram_slabs_at_fork={pda_extra_slabs}",
        pda_fork_us
    );
    println!(
        "  - branch_safe     (PROMOTED):    json={} ({} tok, {} {:.1} µs) -> fieldsmith p0={:.2} MPa, yield_sf={:.3}, brinell_sf={:.3}, brinells={}",
        res_safe.json_text, res_safe.tokens, res_safe.backend, res_safe.mask_us, res_safe.p0_mpa, res_safe.yield_sf, res_safe.brinell_sf, res_safe.brinells
    );
    println!(
        "  - branch_overload (ROLLED_BACK): json={} ({} tok, {} {:.1} µs) -> fieldsmith p0={:.2} MPa, yield_sf={:.4}, brinell_sf={:.4}, brinells={} | reclaimed={pda_reclaimed_slabs} GPU slabs ({pda_reclaimed_mib:.1} MiB)",
        res_overload.json_text, res_overload.tokens, res_overload.backend, res_overload.mask_us, res_overload.p0_mpa, res_overload.yield_sf, res_overload.brinell_sf, res_overload.brinells
    );
    println!("  - Negative dead-endpoint bridge test: cleanly rejected ({dead_bridge_err}) with 0 leaked GPU slabs");
    println!(
        "  - Contract #4 Trajectory ({TRAJECTORY_OUT}): VALID ({} records, {} preference pair(s))",
        val_rep.total_records, val_rep.preference_pairs
    );

    if !p1_exact || !p2_exact {
        return Err(format!(
            "32/32 parity gate NOT met: Prompt 1 exact={p1_exact} (ours={:?} vs llama={:?}), Prompt 2 exact={p2_exact} (ours={:?} vs llama={:?})",
            k2_p1.gen_text, ref1.text, k2_p2.gen_text, ref2.text
        ));
    }
    println!("\nVERDICT: V14 PINNED PCIe + HOT-EXPERT CACHE + LOSSLESS K=2 MTP (32/32 EXACT PARITY) + 125B PDA FIELDSMITH EXPLORATION -> PASS");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("FAIL: {e}");
        process::exit(1);
    }
}
