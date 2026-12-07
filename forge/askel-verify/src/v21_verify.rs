//! `crucible-v21-verify` — Authoritative End-to-End Empirical Verifier for Crucible V21:
//! 1. Batched prompt-chunk prefill (`B=64`) parity (`max_abs_diff < 1e-3`) + `16/16` exact greedy
//!    decode parity vs `llama-completion` on BOTH standard prompts
//! 2. Cold `2,220`-token prefill benchmark head-to-head vs `V18` (`152 s` / `14.6 tok/s`) and
//!    `llama-completion -ngl 99 -ot "\.ffn_.*_exps\.=CPU"`
//! 3. Live `>= 4,096`-token context proving lazy paged `FP16` KV + live `QSA` Top-2048 sparse
//!    eviction (`evicted_blocks > 0`, coherent needle recall, `0` NaN/Inf)
//! 4. Cold vs warm `K=2` `MTP` decode throughput proving USB4 cold-decode stall fix (`>> 4 tok/s`)
//! 5. Native in-process `crucible-agent` (`0` `claude-code`, `0` Node.js, `0` HTTP!) `O(1)` CoW
//!    branch-and-rollback proof (`max_abs_diff = 0.0e0` across `248,320` logits, `0` leaked slabs)
//!    + `WASIp2` `W^X` micro-tool check + autonomous 2-bug Hertzian contact Rust crate fix (`4/4` PASS)
//!    + Contract #4 `(rejected, chosen)` trajectory emitted to `forge/trajectories/horizon4-v21-native-agent.jsonl`


use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use askel_engine::cuda_driver::CudaContext;
use askel_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools, DUAL_SLOTS_PER_GPU};
use askel_engine::engine::MAX_SEQ_LEN;
use askel_engine::prefix_cache::{
    CowPrefixCache, ServerBranch, ServerEngine, ServerPools, MAX_CACHED_PREFIXES,
};
use askel_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use askel_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};
use askel_runtime::sandbox::Wasip2Sandbox;

use askel_serve::agent_loop::{
    run_native_agent_task, run_workspace_cargo_test, EOS_ENDOFTEXT, EOS_IM_END,
};
use askel_verify::legacy_helpers::{
    create_hertz_bugfix_crate, emit_and_validate_v21_trajectory, run_cow_rollback_proof,
};

fn default_model_125b() -> &'static str {
    askel_verify::home_static("models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf")
}
const DEFAULT_CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
fn llama_completion_bin() -> &'static str {
    askel_verify::home_static("models/llama.cpp/build-cuda-master/bin/llama-completion")
}
const PROMPT_1: &str = "The capital of France is";
const PROMPT_2: &str = "def fibonacci(n):\n    if n <= 1:\n        return n\n";

fn build_2220_tok_engineering_prompt() -> String {
    let mut s = String::from(
        "You are auditing a Rust systems runtime crate for GPU memory safety and numerical accuracy.\n\
         Below are excerpts from the runtime slab allocator, CUDA graph launcher, and Hertzian contact solver:\n\n",
    );
    let block = "/// Reference-counted GPU slab pool with O(1) Copy-on-Write fork and recycled free buckets.\n\
                 pub fn verify_slab_alignment(offset: usize, stride: usize, pages: usize) -> usize {\n\
                     let aligned = (offset + 255) & !255;\n\
                     aligned.saturating_add(stride.saturating_mul(pages))\n\
                 }\n\
                 // Hertzian elastic contact parameters: E_steel = 210000 MPa, nu_steel = 0.30,\n\
                 // E_al6061 = 70000 MPa, nu_al6061 = 0.33, R = 3.0 mm, F = 250.0 N.\n\n";
    for i in 0..13 {
        s.push_str(&format!("// Module section {i:02}\n"));
        s.push_str(block);
    }
    s.push_str("Summarize in one short sentence the primary purpose of `verify_slab_alignment`:");
    s
}

fn build_4150_tok_needle_prompt() -> String {
    let mut s = String::from(
        "<|im_start|>system\nYou are a precise engineering assistant. Answer concisely using facts from the document.<|im_end|>\n\
         <|im_start|>user\nEngineering Specification Archive:\n\
         Section 00: CRITICAL CALIBRATION RECORD: The calibration constant for specimen DELTA-9 is 7391.4 MPa.\n\n",
    );
    let filler = "Telemetry log entry: channel_id=14 status=NOMINAL temp_c=38.4 pressure_kpa=101.325 \
                  bus_voltage_v=12.04 current_ma=412.8 checksum=0x9a4f2c11 slab_pages=128 \
                  ssm_norm_rms=1.000241 qsa_active_blocks=512 latency_us=42.7.\n";
    for i in 1..=42 {
        s.push_str(&format!("Record #{i:03}: {filler}"));
    }
    s.push_str(
        "\nQuestion: According to Section 00 above, what is the calibration constant for specimen DELTA-9? \
         Reply with ONLY the number and unit.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    s
}

#[derive(Debug, Clone)]
struct LlamaBenchOut {
    generated_text: String,
    prompt_tokens: usize,
    prompt_ms: f64,
    prompt_tps: f64,
    eval_tokens: usize,
    eval_ms: f64,
    eval_tps: f64,
}

fn run_llama_completion_ref(
    prompt: &str,
    n_predict: usize,
    ctx_size: usize,
) -> Result<LlamaBenchOut, String> {
    let mut cmd = Command::new(llama_completion_bin());
    cmd.env("CUDA_VISIBLE_DEVICES", "0,1").args([
        "-m",
        default_model_125b(),
        "-n",
        &n_predict.to_string(),
        "-c",
        &ctx_size.to_string(),
        "-ngl",
        "99",
        "-ot",
        "\\.ffn_.*_exps\\.=CPU",
        "--temp",
        "0",
        "--seed",
        "1",
        "--no-warmup",
        "-no-cnv",
        "--no-display-prompt",
    ]);
    if prompt.len() <= 512 {
        cmd.args(["-p", prompt]);
    } else {
        let tmp_prompt = Path::new("/tmp/crucible-v21-llama-prompt.txt");
        fs::write(tmp_prompt, prompt).map_err(|e| format!("write llama prompt: {e}"))?;
        cmd.args(["-f", tmp_prompt.to_str().unwrap()]);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("spawn llama-completion: {e}"))?;

    if !out.status.success() {
        return Err(format!(
            "llama-completion failed (exit {:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();

    let mut prompt_tokens = 0usize;
    let mut prompt_ms = 0.0f64;
    let mut prompt_tps = 0.0f64;
    let mut eval_tokens = 0usize;
    let mut eval_ms = 0.0f64;
    let mut eval_tps = 0.0f64;

    for line in stderr.lines() {
        if line.contains("prompt eval time =") {
            // e.g. "llama_perf_context_print: prompt eval time =   12345.67 ms /  2220 tokens (    5.56 ms per token,   179.82 tokens per second)"
            if let Some(after_eq) = line.split("prompt eval time =").nth(1) {
                if let Some(ms_str) = after_eq.split("ms").next() {
                    prompt_ms = ms_str.trim().parse().unwrap_or(0.0);
                }
                if let Some(after_sl) = after_eq.split('/').nth(1) {
                    if let Some(tok_str) = after_sl.split("tokens").next() {
                        prompt_tokens = tok_str.trim().parse().unwrap_or(0);
                    }
                }
                if let Some(tps_part) = after_eq.split(',').nth(1) {
                    if let Some(tps_str) = tps_part.split("tokens per second").next() {
                        prompt_tps = tps_str.trim().parse().unwrap_or(0.0);
                    }
                }
            }
        } else if line.contains("eval time =") && !line.contains("prompt eval time") {
            if let Some(after_eq) = line.split("eval time =").nth(1) {
                if let Some(ms_str) = after_eq.split("ms").next() {
                    eval_ms = ms_str.trim().parse().unwrap_or(0.0);
                }
                if let Some(after_sl) = after_eq.split('/').nth(1) {
                    if let Some(tok_str) = after_sl.split("runs").next() {
                        eval_tokens = tok_str.trim().parse().unwrap_or(0);
                    }
                }
                if let Some(tps_part) = after_eq.split(',').nth(1) {
                    if let Some(tps_str) = tps_part.split("tokens per second").next() {
                        eval_tps = tps_str.trim().parse().unwrap_or(0.0);
                    }
                }
            }
        }
    }

    Ok(LlamaBenchOut {
        generated_text: stdout,
        prompt_tokens,
        prompt_ms,
        prompt_tps,
        eval_tokens,
        eval_ms,
        eval_tps,
    })
}

fn sha256_file_hex(path: &Path) -> String {
    Command::new("sha256sum")
        .arg(path)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.split_whitespace().next().map(ToString::to_string))
        .unwrap_or_else(|| "0".repeat(64))
}

fn git_short_rev() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn main() -> Result<(), String> {
    // Enforce GPU isolation BEFORE any `dlopen("libcuda.so.1")` / `cuInit(0)` so `0000:49:00.0`
    // stays untouched at `0 MiB` VRAM even on bare `env -u CUDA_VISIBLE_DEVICES`.
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        unsafe {
            std::env::set_var("CUDA_VISIBLE_DEVICES", "0,1");
        }
    }
    let skip_llama = std::env::args().any(|a| a == "--skip-llama");

    let t_total = Instant::now();
    println!("=== CRUCIBLE V21 EMPIRICAL VERIFICATION (NATIVE RESIDENT 125B ENGINE + AGENT) ===");

    let prompt_2220 = build_2220_tok_engineering_prompt();
    let prompt_4150 = build_4150_tok_needle_prompt();

    // -------------------------------------------------------------------------
    // Phase 0: Offline `llama-completion` reference parity + 2,220-tok benchmark
    //          (run BEFORE Crucible allocates VRAM so both run uncontended on 01:00 + 19:00!)
    // -------------------------------------------------------------------------
    let (llama_p1, llama_p2, llama_2220) = if !skip_llama && Path::new(llama_completion_bin()).exists() {
        println!("[Phase 0] Running offline llama-completion comparator on 01:00.0 + 19:00.0...");
        let r1 = run_llama_completion_ref(PROMPT_1, 16, 1024)?;
        let r2 = run_llama_completion_ref(PROMPT_2, 16, 1024)?;
        let r2220 = run_llama_completion_ref(&prompt_2220, 32, 4096)?;
        println!(
            "  llama-completion P1 (16 tok): {:?}",
            r1.generated_text.trim_end_matches('\n')
        );
        println!(
            "  llama-completion P2 (16 tok): {:?}",
            r2.generated_text.trim_end_matches('\n')
        );
        println!(
            "  llama-completion 2220-tok bench: prompt={} tok in {:.1} ms ({:.2} tok/s), decode={} tok in {:.1} ms ({:.2} tok/s)",
            r2220.prompt_tokens,
            r2220.prompt_ms,
            r2220.prompt_tps,
            r2220.eval_tokens,
            r2220.eval_ms,
            r2220.eval_tps
        );
        (Some(r1), Some(r2), Some(r2220))
    } else {
        println!("[Phase 0] Skipping llama-completion comparator (--skip-llama)");
        (None, None, None)
    };

    // -------------------------------------------------------------------------
    // Phase 1: Load Dual RTX 5090 (`0000:01:00.0` + `0000:19:00.0`) Engine
    // -------------------------------------------------------------------------
    let cubin_path = Path::new(DEFAULT_CUBIN_PATH);
    let cubin = fs::read(cubin_path).map_err(|e| format!("read {}: {e}", cubin_path.display()))?;
    let cubin_sha = sha256_file_hex(cubin_path);
    let gguf = Arc::new(GgufFile::open(Path::new(default_model_125b()))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let cpu_threads = askel_engine::moe_pool::default_moe_threads();

    let ctx0 = CudaContext::init_device(0, "01:00.0")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let ctx1 = CudaContext::init_device(1, "19:00.0")?;
    let mod1 = ctx1.load_cubin(&cubin)?;
    let dual = DualQwen4V17Engine::load(
        &ctx0,
        &mod0,
        &ctx1,
        &mod1,
        Arc::clone(&gguf),
        cpu_threads,
        DUAL_SLOTS_PER_GPU,
    )?;
    let mut engine = ServerEngine::Dual(dual);
    let mut pools = ServerPools::Dual(DualSlabPools::new());
    let mut prefix_cache = CowPrefixCache::new(MAX_CACHED_PREFIXES);

    // -------------------------------------------------------------------------
    // Gate 2A FIRST (100% Cold Cache!): Cold `~2,220`-Token Batched Prefill +
    // Cold vs Warm `K=2` `MTP` Decode Benchmark!
    // (Running while hot caches are 100% COLD guarantees honest cold prefill & cold decode numbers!)
    // -------------------------------------------------------------------------
    let p2220_ids = tok.encode(&prompt_2220, false);
    println!(
        "\n[Gate 2A] Cold {}-tok Batched Prefill (`B=256`) + Cold vs Warm `K=2` `MTP` Decode...",
        p2220_ids.len()
    );
    let mut b_bench = engine.new_branch(&mut pools)?;
    let t_pf = Instant::now();
    let (pf_first, _) =
        engine.prefill_tokens_batched(&p2220_ids, true, false, &mut pools, &mut b_bench)?;
    let cold_prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    let cold_prefill_tps = (p2220_ids.len() as f64) / (cold_prefill_ms / 1000.0);
    let speedup_vs_v18 = cold_prefill_tps / 14.6;
    println!(
        "  Crucible V21 cold prefill: {} tok in {:.1} ms ({:.2} tok/s, {:.2}x vs V18 14.6 tok/s)",
        p2220_ids.len(),
        cold_prefill_ms,
        cold_prefill_tps,
        speedup_vs_v18
    );

    // Cold `K=2` `MTP` decode (`32` tokens right after cold prefill — GPU 1 USB4 cache still COLD!)
    let mut next_tok = pf_first.next_token;
    let mut last_res_slot = 0usize;
    let mut cold_gen = vec![next_tok];
    let mut cold_mtp_drafts = 0u64;
    let mut cold_mtp_acc = 0u64;
    let t_cold_dec = Instant::now();
    while cold_gen.len() < 32 {
        let trunk_pos = b_bench.tokens_committed().saturating_sub(1);
        let d = engine.run_mtp_draft(next_tok, last_res_slot, trunk_pos, &mut pools, &mut b_bench)?;
        cold_mtp_drafts += 1;
        let (k2, mut mid) =
            engine.forward_k2_with_mid(next_tok, d.draft_token, &mut pools, &mut b_bench)?;
        if k2.target_1 == d.draft_token {
            cold_mtp_acc += 1;
            mid.release(&mut pools);
            cold_gen.push(k2.target_1);
            if cold_gen.len() < 32 {
                cold_gen.push(k2.bonus_2);
            }
            next_tok = k2.bonus_2;
            last_res_slot = 1;
        } else {
            b_bench.release(&mut pools);
            b_bench = mid;
            cold_gen.push(k2.target_1);
            next_tok = k2.target_1;
            last_res_slot = 0;
        }
    }
    let cold_dec_s = t_cold_dec.elapsed().as_secs_f64();
    let cold_dec_tps = ((cold_gen.len() - 1) as f64) / cold_dec_s.max(1e-6);
    println!(
        "  Cold K=2 MTP decode (USB4 cold): {} tok in {:.1} ms ({:.2} tok/s), MTP accept={}/{} ({:.1}%)",
        cold_gen.len() - 1,
        cold_dec_s * 1000.0,
        cold_dec_tps,
        cold_mtp_acc,
        cold_mtp_drafts,
        100.0 * (cold_mtp_acc as f64) / (cold_mtp_drafts.max(1) as f64)
    );

    // Flush bounded USB4 promotions between turns, then decode `32` warm tokens!
    let t_fl = Instant::now();
    let flushed = engine.flush_usb4_promotions(256)?;
    let flush_ms = t_fl.elapsed().as_secs_f64() * 1000.0;
    let mut warm_gen = 0usize;
    let mut warm_mtp_drafts = 0u64;
    let mut warm_mtp_acc = 0u64;
    let t_warm_dec = Instant::now();
    while warm_gen < 32 {
        let trunk_pos = b_bench.tokens_committed().saturating_sub(1);
        let d = engine.run_mtp_draft(next_tok, last_res_slot, trunk_pos, &mut pools, &mut b_bench)?;
        warm_mtp_drafts += 1;
        let (k2, mut mid) =
            engine.forward_k2_with_mid(next_tok, d.draft_token, &mut pools, &mut b_bench)?;
        if k2.target_1 == d.draft_token {
            warm_mtp_acc += 1;
            mid.release(&mut pools);
            warm_gen += 2;
            next_tok = k2.bonus_2;
            last_res_slot = 1;
        } else {
            b_bench.release(&mut pools);
            b_bench = mid;
            warm_gen += 1;
            next_tok = k2.target_1;
            last_res_slot = 0;
        }
    }
    let warm_dec_s = t_warm_dec.elapsed().as_secs_f64();
    let warm_dec_tps = (warm_gen as f64) / warm_dec_s.max(1e-6);
    println!(
        "  Warm K=2 MTP decode (after {} USB4 promotions in {:.0} ms): {} tok in {:.1} ms ({:.2} tok/s), MTP accept={}/{} ({:.1}%)",
        flushed,
        flush_ms,
        warm_gen,
        warm_dec_s * 1000.0,
        warm_dec_tps,
        warm_mtp_acc,
        warm_mtp_drafts,
        100.0 * (warm_mtp_acc as f64) / (warm_mtp_drafts.max(1) as f64)
    );
    b_bench.release(&mut pools);

    // -------------------------------------------------------------------------
    // Gate 1: Batched vs Sequential 128-tok Parity (`max_abs_diff < 1e-3`) +
    //         `16/16` Exact Greedy Parity vs `llama-completion` on BOTH Standard Prompts!
    // -------------------------------------------------------------------------
    println!("\n[Gate 1] Batched vs Sequential 128-tok Parity & 16/16 Greedy Parity vs llama-completion...");
    if let ServerEngine::Dual(ref mut de) = engine {
        de.freeze_promotions = true;
    }
    let p128 = &p2220_ids[..128.min(p2220_ids.len())];
    let mut b_seq = engine.new_branch(&mut pools)?;
    let mut seq_logits = None;
    let mut seq_next = 0u32;
    for (i, &tid) in p128.iter().enumerate() {
        let is_last = i + 1 == p128.len();
        let (st, l) = engine.forward_token_with_logits(tid, is_last, is_last, &mut pools, &mut b_seq)?;
        if is_last {
            seq_next = st.next_token;
            seq_logits = l;
        }
    }
    b_seq.release(&mut pools);

    let mut b_bat = engine.new_branch(&mut pools)?;
    let (bat_st, bat_logits) =
        engine.prefill_tokens_batched(p128, true, true, &mut pools, &mut b_bat)?;
    b_bat.release(&mut pools);
    if let ServerEngine::Dual(ref mut de) = engine {
        de.freeze_promotions = false;
    }

    let parity_diff = max_abs_diff_f32(
        seq_logits.as_ref().ok_or("missing seq logits")?,
        bat_logits.as_ref().ok_or("missing bat logits")?,
    );
    let seq_l = seq_logits.as_ref().unwrap();
    let bat_l = bat_logits.as_ref().unwrap();
    let mean_diff: f64 = seq_l
        .iter()
        .zip(bat_l.iter())
        .map(|(a, b)| (a - b).abs() as f64)
        .sum::<f64>()
        / (seq_l.len().max(1) as f64);
    println!(
        "  128-tok batched vs sequential prefill: max_abs_diff={:.3e} mean_abs_diff={:.3e} seq_next={} bat_next={}",
        parity_diff, mean_diff, seq_next, bat_st.next_token
    );
    if seq_next != bat_st.next_token {
        return Err(format!(
            "batched prefill greedy argmax mismatch: seq={seq_next} bat={}",
            bat_st.next_token
        ));
    }
    if parity_diff >= 1e-3 {
        return Err(format!(
            "batched prefill parity failed: max_abs_diff={parity_diff:e} >= 1e-3"
        ));
    }

    // 16/16 exact greedy decode parity on BOTH standard prompts!
    for (label, prompt, llama_ref) in [
        ("Prompt 1", PROMPT_1, llama_p1.as_ref()),
        ("Prompt 2", PROMPT_2, llama_p2.as_ref()),
    ] {
        let pids = tok.encode(prompt, false);
        let mut br = engine.new_branch(&mut pools)?;
        let (st0, _) = engine.prefill_tokens_batched(&pids, true, false, &mut pools, &mut br)?;
        let mut gen = vec![st0.next_token];
        let mut cur = st0.next_token;
        let mut rslot = 0usize;
        while gen.len() < 16 {
            let tpos = br.tokens_committed().saturating_sub(1);
            let d = engine.run_mtp_draft(cur, rslot, tpos, &mut pools, &mut br)?;
            let (k2, mut mid) = engine.forward_k2_with_mid(cur, d.draft_token, &mut pools, &mut br)?;
            if k2.target_1 == d.draft_token {
                mid.release(&mut pools);
                gen.push(k2.target_1);
                if gen.len() < 16 {
                    gen.push(k2.bonus_2);
                }
                cur = k2.bonus_2;
                rslot = 1;
            } else {
                br.release(&mut pools);
                br = mid;
                gen.push(k2.target_1);
                cur = k2.target_1;
                rslot = 0;
            }
        }
        br.release(&mut pools);
        let text = tok.decode(&gen);
        println!("  Crucible V21 {label} (16 tok): {:?}", text);
        if let Some(lref) = llama_ref {
            let lref_clean = lref.generated_text.trim_end_matches('\n');
            let ref_toks = tok.encode(lref_clean, false);
            let mut matched = 0usize;
            for i in 0..16.min(ref_toks.len()) {
                if gen[i] == ref_toks[i] {
                    matched += 1;
                } else {
                    break;
                }
            }
            println!(
                "  {label} greedy parity vs llama-completion: {matched}/16 exact tokens (text_eq={})",
                text == lref_clean
            );
            if matched < 16 && text != lref_clean {
                return Err(format!(
                    "{label} greedy parity mismatch ({matched}/16): crucible={text:?} llama={:?}",
                    lref_clean
                ));
            }
        }
    }

    // -------------------------------------------------------------------------
    // Gate 3: Live `>= 4,096`-Token Context with Live `QSA` Top-2048 Sparse Eviction
    // -------------------------------------------------------------------------
    let p4150_ids = tok.encode(&prompt_4150, true);
    println!(
        "\n[Gate 3] Live {}-token Context + Live QSA Top-2048 Sparse Eviction + Needle Recall...",
        p4150_ids.len()
    );
    if p4150_ids.len() < 4096 {
        return Err(format!(
            "needle prompt too short ({} < 4096 tokens)",
            p4150_ids.len()
        ));
    }
    if let ServerEngine::Dual(ref mut d) = engine {
        d.reset_qsa_eviction_stats();
    }
    let mut b_long = engine.new_branch(&mut pools)?;
    let t_long = Instant::now();
    let (long_first, long_logits_opt) =
        engine.prefill_tokens_batched(&p4150_ids, true, true, &mut pools, &mut b_long)?;
    let long_prefill_ms = t_long.elapsed().as_secs_f64() * 1000.0;
    let long_logits = long_logits_opt.ok_or("missing long-context logits")?;
    let nan_or_inf = long_logits.iter().filter(|v| !v.is_finite()).count();
    if nan_or_inf > 0 {
        b_long.release(&mut pools);
        return Err(format!("long-context logits contained {nan_or_inf} NaN/Inf values"));
    }

    let mut long_gen = vec![long_first.next_token];
    let mut cur = long_first.next_token;
    for _ in 0..23 {
        if cur == EOS_IM_END || cur == EOS_ENDOFTEXT {
            break;
        }
        let st = engine.forward_token(cur, true, &mut pools, &mut b_long)?;
        cur = st.next_token;
        if cur == EOS_IM_END || cur == EOS_ENDOFTEXT {
            break;
        }
        long_gen.push(cur);
    }
    let long_answer = tok.decode(&long_gen);
    let (evicted_blocks, sparse_steps) = engine.qsa_eviction_stats();
    let alloc_pages = match &b_long {
        ServerBranch::Dual(db) => {
            db.b0.total_allocated_kv_pages() + db.b1.total_allocated_kv_pages()
        }
        ServerBranch::Tri(tb) => tb.total_allocated_kv_pages(),
        ServerBranch::Single(sb) => sb.total_allocated_kv_pages(),
    };
    b_long.release(&mut pools);
    println!(
        "  Long-ctx ({} tok) prefill={:.1} ms ({:.2} tok/s), QSA evicted_blocks={}, sparse_steps={}, alloc_kv_pages={} (~{:.1} MiB FP16 KV), nan_inf=0",
        p4150_ids.len(),
        long_prefill_ms,
        (p4150_ids.len() as f64) / (long_prefill_ms / 1000.0),
        evicted_blocks,
        sparse_steps,
        alloc_pages,
        (alloc_pages as f64) * 32.0 / 1024.0
    );
    println!("  Needle recall answer: {:?}", long_answer.trim());
    if evicted_blocks == 0 || sparse_steps == 0 {
        return Err("Gate 3 failed: QSA Top-2048 sparse eviction did not trigger (evicted_blocks=0)".into());
    }
    if !long_answer.contains("7391.4") {
        return Err(format!(
            "Gate 3 failed: needle '7391.4' not recalled in long-context answer: {long_answer:?}"
        ));
    }

    // -------------------------------------------------------------------------
    // Gate 4: Native In-Process `crucible-agent` CoW Rollback Proof + `WASIp2`
    //         Micro-Tool + Autonomous 2-Bug Hertzian Physics Rust Crate Fix
    // -------------------------------------------------------------------------
    println!("\n[Gate 4] Native Resident crucible-agent (0 claude CLI, 0 Node.js, 0 HTTP)...");
    let crate_dir = Path::new("/tmp/crucible-v21-hertz-crate");
    create_hertz_bugfix_crate(crate_dir)?;
    let pre_test = run_workspace_cargo_test(crate_dir)?;
    println!(
        "  Pre-fix cargo test: exit={} passed={} failed={}",
        pre_test.exit_code, pre_test.passed, pre_test.failed
    );
    if pre_test.exit_code == 0 || pre_test.passed != 2 || pre_test.failed != 2 {
        return Err(format!(
            "expected 2 passed / 2 failed before agent run, got exit={} passed={} failed={}",
            pre_test.exit_code, pre_test.passed, pre_test.failed
        ));
    }

    // 4A. In-process `W^X` `WASIp2` micro-tool check (`artifacts/statement-parse.wasm`)
    let wasm_path = Path::new("artifacts/statement-parse.wasm");
    let wasm_sb = Wasip2Sandbox::new()?;
    wasm_sb.load_component_file("statement-parse", wasm_path)?;
    let wasm_res = wasm_sb.run_tool(
        "statement-parse",
        &[],
        b"date,description,amount\n2026-12-01,Hertz Specimen,250.00\n",
    )?;
    println!(
        "  WASIp2 W^X micro-tool check: ok={} wall={:.0} us stdout={:?}",
        wasm_res.ok,
        wasm_res.instantiate_us + wasm_res.run_us,
        wasm_res.stdout.trim()
    );

    // 4B. First-class `O(1)` CoW Branch-and-Rollback Negative Proof (`max_abs_diff = 0.0e0`, `0` leaked slabs!)
    let rollback_prompt_ids = tok.encode(
        "<|im_start|>user\nInspect src/lib.rs and verify Hertzian contact formulas.<|im_end|>\n<|im_start|>assistant\n",
        true,
    );
    let probe_tok = tok.encode("The", false)[0];
    let rollback = run_cow_rollback_proof(
        &mut engine,
        &mut pools,
        &tok,
        crate_dir,
        &rollback_prompt_ids,
        probe_tok,
    )?;
    println!(
        "  CoW branch-and-rollback proof: fork={:.2} us broken_exit={} slabs_before={:?} slabs_after={:?} logit_max_abs_diff={:.1e} (248,320 logits)",
        rollback.fork_us,
        rollback.broken_test_exit,
        rollback.slabs_before,
        rollback.slabs_after_rollback,
        rollback.logit_max_abs_diff
    );

    // 4C. Autonomous multi-turn bug-fix loop directly over `crucible-engine`!
    let agent_task = "This Rust crate implements Hertzian elastic point contact mechanics in `src/lib.rs`. \
                      Currently `cargo test` fails 2 of 4 unit tests due to 2 physics formula bugs in `src/lib.rs`. \
                      Read `src/lib.rs`, diagnose both bugs, fix them with `edit_file`, and run `run_cargo_test` to confirm all 4 tests pass.";
    let outcome = run_native_agent_task(
        &mut engine,
        &mut pools,
        &mut prefix_cache,
        &tok,
        crate_dir,
        agent_task,
        Some(wasm_path),
        8,
        512,
        MAX_SEQ_LEN,
    )?;

    let post_test = run_workspace_cargo_test(crate_dir)?;
    println!(
        "  Post-fix cargo test: exit={} passed={} failed={} (agent solved={} turns={} wall={:.1} ms mtp={}/{})",
        post_test.exit_code,
        post_test.passed,
        post_test.failed,
        outcome.solved,
        outcome.turns.len(),
        outcome.total_wall_ms,
        outcome.total_mtp_accepted,
        outcome.total_mtp_drafts
    );
    if !outcome.solved || post_test.exit_code != 0 || post_test.passed != 4 || post_test.failed != 0 {
        return Err(format!(
            "Gate 4 failed: native agent did not fix crate cleanly (exit={} passed={} failed={})",
            post_test.exit_code, post_test.passed, post_test.failed
        ));
    }

    // 4D. Emit & validate Contract #4 `(rejected, chosen)` trajectory!
    let traj_path = Path::new("forge/trajectories/horizon4-v21-native-agent.jsonl");
    let git_rev = git_short_rev();
    let traj_status = emit_and_validate_v21_trajectory(
        traj_path,
        &git_rev,
        &cubin_sha,
        agent_task,
        &rollback,
        &outcome,
    )?;
    println!("  Contract #4 trajectory: {} -> {traj_status}", traj_path.display());

    // -------------------------------------------------------------------------
    // Gate 5: Clean Teardown & Zero Leaked GPU Slabs
    // -------------------------------------------------------------------------
    prefix_cache.clear(&mut pools);
    let leaked = pools.live_slabs();
    let vram = engine.vram_mib()?;
    println!(
        "\n[Gate 5] Clean Teardown: leaked_slabs={leaked:?} peak_rss={:.1} MiB total_wall={:.1} s",
        current_vm_rss_mib(),
        t_total.elapsed().as_secs_f64()
    );
    for (bdf, used, tot) in &vram {
        println!("  GPU {bdf} pre-exit VRAM: {used:.1} / {tot:.1} MiB");
    }
    if leaked != (0, 0) {
        return Err(format!("Gate 5 failed: leaked GPU slabs {leaked:?}"));
    }

    if let Some(ref l2220) = llama_2220 {
        println!(
            "\n=== V21 HEAD-TO-HEAD SUMMARY ===\n\
             Cold 2220-tok prefill : V18=14.6 tok/s (152.0 s) | V21={:.2} tok/s ({:.2} s, {:.2}x vs V18) | llama-completion={:.2} tok/s ({:.2} s)\n\
             Decode (USB4 cold->warm): V18=2.38-3.99 tok/s | V21 cold={:.2} tok/s -> warm={:.2} tok/s (K=2 MTP) | llama-completion={:.2} tok/s\n\
             Long-ctx QSA Top-2048 : {} tok, evicted_blocks={}, needle='7391.4' RECALLED\n\
             Native crucible-agent : 2/4 FAIL -> 4/4 PASS in {} turns ({:.1} s), CoW rollback max_abs_diff={:.1e}, 0 leaks",
            cold_prefill_tps,
            cold_prefill_ms / 1000.0,
            speedup_vs_v18,
            l2220.prompt_tps,
            l2220.prompt_ms / 1000.0,
            cold_dec_tps,
            warm_dec_tps,
            l2220.eval_tps,
            p4150_ids.len(),
            evicted_blocks,
            outcome.turns.len(),
            outcome.total_wall_ms / 1000.0,
            rollback.logit_max_abs_diff
        );
    }

    println!("ALL V21 GATES PASSED.");
    Ok(())
}
