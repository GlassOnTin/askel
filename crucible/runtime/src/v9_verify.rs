//! Horizon 3 Stage B (`V9`) end-to-end unprivileged verification suite:
//! 1. Zero-copy GGUF v3 validation (`qwen2.5-0.5b` + 106 GiB `Qwen3.8-Flash-Next` in `< 200 ms`)
//! 2. Real 151,936-token Qwen BPE tokenizer exact parity vs `llama-tokenize`
//! 3. Real AVX-512 `Q8_0` neural `Qwen2.5-0.5B` forward pass writing real `K`/`V` slabs into CoW
//!    state trees, greedy token parity vs `llama-completion -ngl 0 --temp 0 --top-k 1`
//! 4. Bit-exact real neural CoW `fork()` proof (`max_abs_diff == 0.0` vs clean un-forked prefill)
//! 5. Raw Linux `io_uring` cold-process restart wake (Process 1 -> Process 2, `< 50 ms`, bit-exact
//!    next-token logits) + real `0.5B -> 1.5B` Canonical Replay Ledger checkpoint-swap rebuild (Process 3)
//! 6. Live `/proc/<pid>/maps` hygiene (`0` `rwxp`, `0` `libcuda.so`, `0` `libpython*`) + Contract #4 trajectory.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use crucible_trajectories::json::{parse_json, Json};
use crucible_trajectories::{
    validate_jsonl, Message, OracleVerdict, PairKind, ToolCall, TrajectoryRecord, SCHEMA_VERSION,
};

use crate::gguf::{GgufFile, QwenBpeTokenizer};
use crate::qwen_engine::{
    argmax_f32, save_cold_manifest, wake_or_rebuild_app, ColdWakeOutcome, NeuralKvBranch, QwenModel,
};
use crate::sandbox::inspect_proc_self_maps;
use crate::sha256::{digest_to_hex, sha256_bytes, Sha256};
use crate::slab::SlabStore;

pub fn default_model_05b() -> std::path::PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::PathBuf::from(home).join("models/e2e-share/qwen2.5-0.5b-instruct-q8_0.gguf")
}

pub fn default_model_15b() -> std::path::PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::PathBuf::from(home).join("models/e2e-share/qwen2.5-1.5b-instruct-q8_0.gguf")
}

pub fn default_model_106g() -> std::path::PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::PathBuf::from(home)
        .join("models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf")
}

pub fn default_llama_bin_dir() -> std::path::PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::PathBuf::from(home).join("models/llama.cpp/build-cuda-master/bin")
}

const COLD_LEDGER_TEXT: &str =
    "Base Root: Crucible engineering ledger. Material Al6061-T6 has yield strength 276 MPa. The capital of France";
const COLD_PROBE_SUFFIX: &str = " is";

fn hash_f32_slice(vals: &[f32]) -> String {
    let mut h = Sha256::new();
    for &v in vals {
        h.update(&v.to_le_bytes());
    }
    digest_to_hex(&h.finalize())
}

fn current_git_rev() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn current_exe_sha256() -> String {
    env::current_exe()
        .ok()
        .and_then(|p| fs::read(p).ok())
        .map(|b| digest_to_hex(&sha256_bytes(&b)))
        .unwrap_or_else(|| digest_to_hex(&sha256_bytes(b"crucible-runtime")))
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8)
}

/// Process 1 helper: compile `app/bench` with real `Q8_0` neural KV slabs into `slab_dir` via
/// raw Linux `io_uring`, run a probe token, emit structured JSON, and exit.
pub fn cmd_cold_compile(
    model_path: &Path,
    slab_dir: &Path,
    app_name: &str,
) -> Result<(), String> {
    let _ = fs::remove_dir_all(slab_dir);
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf(Arc::clone(&gguf), default_threads())?;
    let slabs = Arc::new(SlabStore::new(32 * 1024 * 1024, Some(slab_dir.to_path_buf()))?);

    let ledger_tokens = tok.encode(COLD_LEDGER_TEXT, false);
    let mut kv = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let t0 = Instant::now();
    let prefill_logits = model.prefill(&ledger_tokens, &mut kv)?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let manifest = save_cold_manifest(
        slab_dir,
        &model,
        app_name,
        COLD_LEDGER_TEXT,
        &mut kv,
        &prefill_logits,
    )?;

    // Fork a probe branch from the persisted state and run COLD_PROBE_SUFFIX to record exact logits
    let mut probe_kv = kv.fork()?;
    let probe_toks = tok.encode(COLD_PROBE_SUFFIX, false);
    let probe_logits = model.prefill(&probe_toks, &mut probe_kv)?;
    let probe_next = argmax_f32(&probe_logits);
    let probe_logits_sha = hash_f32_slice(&probe_logits);
    let st = slabs.stats();
    let maps = inspect_proc_self_maps()?;

    let mut out = BTreeMap::new();
    out.insert("pid".into(), Json::Number(std::process::id() as f64));
    out.insert("model_sha256".into(), Json::Str(manifest.model_sha256));
    out.insert("ledger_hash".into(), Json::Str(manifest.ledger_hash));
    out.insert("tokens_committed".into(), Json::Number(manifest.tokens_committed as f64));
    out.insert("slabs_committed".into(), Json::Number(kv.total_committed_slabs() as f64));
    out.insert("prefill_ms".into(), Json::Number(prefill_ms));
    out.insert("io_uring_active".into(), Json::Bool(st.io_uring_active));
    out.insert("io_uring_sqes".into(), Json::Number(st.io_uring_sqes as f64));
    out.insert("io_uring_cqes".into(), Json::Number(st.io_uring_cqes as f64));
    out.insert("nvme_persisted".into(), Json::Number(st.nvme_persisted_slabs as f64));
    out.insert("probe_next_token".into(), Json::Number(probe_next as f64));
    out.insert("probe_next_text".into(), Json::Str(tok.decode_token(probe_next)));
    out.insert("probe_logits_sha256".into(), Json::Str(probe_logits_sha));
    out.insert("probe_top1_logit".into(), Json::Number(probe_logits[probe_next as usize] as f64));
    out.insert("maps_clean".into(), Json::Bool(maps.is_clean()));
    println!("{}", Json::Object(out).to_compact_string());
    Ok(())
}

/// Process 2 / Process 3 helper: cold-wake from `slab_dir` via raw Linux `io_uring`, or rebuild
/// automatically from the Canonical Replay Ledger when `model_sha256` changes (`0.5B -> 1.5B`).
pub fn cmd_cold_wake(model_path: &Path, slab_dir: &Path, app_name: &str) -> Result<(), String> {
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf(Arc::clone(&gguf), default_threads())?;
    let slabs = Arc::new(SlabStore::new(32 * 1024 * 1024, Some(slab_dir.to_path_buf()))?);

    let (mut kv, outcome, rebuilt_logits) =
        wake_or_rebuild_app(slab_dir, app_name, &model, &tok, Arc::clone(&slabs))?;
    let maps = inspect_proc_self_maps()?;
    let st = slabs.stats();

    let mut out = BTreeMap::new();
    out.insert("pid".into(), Json::Number(std::process::id() as f64));
    out.insert("model_name".into(), Json::Str(model.cfg.name.clone()));
    out.insert("model_sha256".into(), Json::Str(model.model_sha256().to_string()));
    out.insert("io_uring_active".into(), Json::Bool(st.io_uring_active));
    out.insert("maps_clean".into(), Json::Bool(maps.is_clean()));

    match outcome {
        ColdWakeOutcome::WokeFromNvme {
            wake_ms,
            slabs_hydrated,
            io_uring_sqes,
            io_uring_cqes,
            ..
        } => {
            // Run the exact same probe suffix on the woken KV state (zero re-prefill of prefix!)
            let probe_toks = tok.encode(COLD_PROBE_SUFFIX, false);
            let probe_logits = model.prefill(&probe_toks, &mut kv)?;
            let probe_next = argmax_f32(&probe_logits);
            let probe_logits_sha = hash_f32_slice(&probe_logits);
            out.insert("outcome".into(), Json::Str("woke_from_nvme".into()));
            out.insert("wake_ms".into(), Json::Number(wake_ms));
            out.insert("slabs_hydrated".into(), Json::Number(slabs_hydrated as f64));
            out.insert("io_uring_sqes".into(), Json::Number(io_uring_sqes as f64));
            out.insert("io_uring_cqes".into(), Json::Number(io_uring_cqes as f64));
            out.insert("probe_next_token".into(), Json::Number(probe_next as f64));
            out.insert("probe_next_text".into(), Json::Str(tok.decode_token(probe_next)));
            out.insert("probe_logits_sha256".into(), Json::Str(probe_logits_sha));
            out.insert("probe_top1_logit".into(), Json::Number(probe_logits[probe_next as usize] as f64));
        }
        ColdWakeOutcome::RebuiltOnCheckpointSwap {
            old_model_sha256,
            new_model_sha256,
            rebuild_ms,
            tokens_replayed,
            new_slabs_committed,
        } => {
            let init_logits = rebuilt_logits.ok_or("missing rebuilt logits")?;
            let (gen_ids, _) = model.generate_greedy(&init_logits, 8, tok.eos_token_id, &mut kv)?;
            let gen_text = tok.decode(&gen_ids);
            out.insert("outcome".into(), Json::Str("rebuilt_on_checkpoint_swap".into()));
            out.insert("old_model_sha256".into(), Json::Str(old_model_sha256));
            out.insert("new_model_sha256".into(), Json::Str(new_model_sha256));
            out.insert("rebuild_ms".into(), Json::Number(rebuild_ms));
            out.insert("tokens_replayed".into(), Json::Number(tokens_replayed as f64));
            out.insert("new_slabs_committed".into(), Json::Number(new_slabs_committed as f64));
            out.insert(
                "generated_tokens".into(),
                Json::Array(gen_ids.iter().map(|&id| Json::Number(id as f64)).collect()),
            );
            out.insert("generated_text".into(), Json::Str(gen_text));
        }
    }
    println!("{}", Json::Object(out).to_compact_string());
    Ok(())
}

/// Run external `llama-tokenize --no-bos` on CPU and parse the exact integer token IDs.
fn run_llama_tokenize(llama_bin_dir: &Path, model_path: &Path, prompt: &str) -> Result<Vec<u32>, String> {
    let bin = llama_bin_dir.join("llama-tokenize");
    let out = Command::new(&bin)
        .env("LD_LIBRARY_PATH", llama_bin_dir)
        .args(["-m", &model_path.display().to_string(), "--no-bos", "-p", prompt])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
    if !out.status.success() {
        return Err(format!(
            "llama-tokenize failed ({:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut ids = Vec::new();
    for line in stdout.lines() {
        if let Some((left, _)) = line.split_once("->") {
            if let Ok(id) = left.trim().parse::<u32>() {
                ids.push(id);
            }
        }
    }
    Ok(ids)
}

/// Run external `llama-completion -no-cnv -ngl 0 --temp 0 --top-k 1` on CPU and return generated text.
fn run_llama_greedy(
    llama_bin_dir: &Path,
    model_path: &Path,
    prompt: &str,
    n_predict: usize,
) -> Result<String, String> {
    let bin = llama_bin_dir.join("llama-completion");
    let out = Command::new(&bin)
        .env("LD_LIBRARY_PATH", llama_bin_dir)
        .args([
            "-m",
            &model_path.display().to_string(),
            "-no-cnv",
            "-ngl",
            "0",
            "--temp",
            "0",
            "--top-k",
            "1",
            "-n",
            &n_predict.to_string(),
            "--no-display-prompt",
            "--no-warmup",
            "-p",
            prompt,
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to run {}: {e}", bin.display()))?;
    if !out.status.success() {
        return Err(format!(
            "llama-completion failed ({:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn spawn_self_json(args: &[&str]) -> Result<Json, String> {
    let exe = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    let out = Command::new(&exe)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("spawn {} {:?} failed: {e}", exe.display(), args))?;
    if !out.status.success() {
        return Err(format!(
            "child {:?} failed: stdout='{}' stderr='{}'",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim().starts_with('{'))
        .ok_or_else(|| format!("child {:?} emitted no JSON: {stdout}", args))?;
    parse_json(line)
}

fn j_str(j: &Json, k: &str) -> Result<String, String> {
    j.as_obj()
        .and_then(|o| o.get(k))
        .and_then(Json::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| format!("missing string '{k}' in {}", j.to_compact_string()))
}

fn j_num(j: &Json, k: &str) -> Result<f64, String> {
    j.as_obj()
        .and_then(|o| o.get(k))
        .and_then(|v| match v {
            Json::Number(n) => Some(*n),
            _ => None,
        })
        .ok_or_else(|| format!("missing number '{k}' in {}", j.to_compact_string()))
}

fn j_bool(j: &Json, k: &str) -> bool {
    j.as_obj()
        .and_then(|o| o.get(k))
        .and_then(Json::as_bool)
        .unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_verify_v9(
    model_05b: &Path,
    model_15b: &Path,
    model_106g: &Path,
    llama_bin_dir: &Path,
    slab_dir: &Path,
    traj_out: Option<&Path>,
) -> Result<(), String> {
    // -----------------------------------------------------------------------
    // 1. Live Process Hygiene (/proc/<pid>/maps)
    // -----------------------------------------------------------------------
    let maps = inspect_proc_self_maps()?;
    if !maps.is_clean() {
        return Err(format!(
            "process hygiene FAILED: rwxp={}, libcuda={}, libpython={}",
            maps.rwxp_mappings, maps.libcuda_mappings, maps.libpython_mappings
        ));
    }

    // -----------------------------------------------------------------------
    // 2. Zero-Copy GGUF v3 Validation (0.5B + 106 GiB Qwen3.8-Flash-Next < 200 ms)
    // -----------------------------------------------------------------------
    let t05 = Instant::now();
    let gguf_05 = Arc::new(GgufFile::open(model_05b)?);
    let parse_05_ms = t05.elapsed().as_secs_f64() * 1000.0;
    let sum_05 = gguf_05.summary();

    let t106 = Instant::now();
    let gguf_106 = GgufFile::open(model_106g)?;
    let parse_106_ms = t106.elapsed().as_secs_f64() * 1000.0;
    let sum_106 = gguf_106.summary();
    drop(gguf_106);

    if parse_106_ms >= 200.0 {
        return Err(format!(
            "106 GiB GGUF zero-copy parse took {parse_106_ms:.2} ms (gate < 200 ms)"
        ));
    }
    if sum_106.block_count != 49
        || sum_106.expert_count != 512
        || sum_106.kv_block_count != 12
        || sum_106.ssm_block_count != 36
        || sum_106.nextn_predict_layers != 1
    {
        return Err(format!("unexpected 106 GiB Qwen3.8-Flash-Next summary: {sum_106:?}"));
    }

    // -----------------------------------------------------------------------
    // 3. Real 151,936-Token Qwen BPE Tokenizer 100% Parity vs live llama-tokenize
    // -----------------------------------------------------------------------
    let tok = QwenBpeTokenizer::from_gguf(&gguf_05)?;
    let tok_prompts = [
        r#"Pin ⌀ 6.0 mm @ 12.5 µs: {"tool":"hertz","fn":"fn main() { 42 }"}"#,
        "The Hertzian contact pressure between a steel sphere and an aluminum plate depends on",
        "Don't panic! It's 3.14159 mm, isn't it?\nlet x: Vec<u32> = vec![1, 2, 3];",
        r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"evaluate_hertz_contact","arguments":{"r_mm":25.0,"force_n":15.0}}}"#,
    ];
    let mut tok_total_checked = 0usize;
    for (idx, p) in tok_prompts.iter().enumerate() {
        let ours = tok.encode(p, false);
        let llama_ids = run_llama_tokenize(llama_bin_dir, model_05b, p)?;
        if ours != llama_ids {
            return Err(format!(
                "Tokenizer mismatch on prompt[{idx}]:\n  ours ({}) = {:?}\n  llama ({}) = {:?}",
                ours.len(),
                ours,
                llama_ids.len(),
                llama_ids
            ));
        }
        if tok.decode(&ours) != *p {
            return Err(format!("Tokenizer decode roundtrip failed on prompt[{idx}]"));
        }
        tok_total_checked += ours.len();
    }

    // -----------------------------------------------------------------------
    // 4. Real AVX-512 Q8_0 Qwen2.5-0.5B Neural Inference + llama.cpp Greedy Parity
    // -----------------------------------------------------------------------
    let threads = default_threads();
    let model = QwenModel::from_gguf(Arc::clone(&gguf_05), threads)?;
    let (q8_avx512_us, q8_scalar_us, q8_max_diff) = model.bench_q8_0_avx512_vs_scalar();
    let q8_speedup = q8_scalar_us / q8_avx512_us.max(0.01);

    let slabs = Arc::new(SlabStore::new(64 * 1024 * 1024, None)?);
    let gen_prompt =
        "The Hertzian contact pressure between a steel sphere and an aluminum plate depends on";
    let gen_prompt_ids = tok.encode(gen_prompt, false);

    let mut kv_gen = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let t_pf = Instant::now();
    let init_logits = model.prefill(&gen_prompt_ids, &mut kv_gen)?;
    let pf_sec = t_pf.elapsed().as_secs_f64();
    let prefill_tok_s = (gen_prompt_ids.len() as f64) / pf_sec.max(1e-6);

    const N_GEN: usize = 16;
    let t_dec = Instant::now();
    let (crucible_gen_ids, _) =
        model.generate_greedy(&init_logits, N_GEN, tok.eos_token_id, &mut kv_gen)?;
    let dec_sec = t_dec.elapsed().as_secs_f64();
    // 1st token comes from init_logits; remaining (len - 1) tokens each ran forward_token
    let decode_steps = crucible_gen_ids.len().saturating_sub(1).max(1);
    let decode_tok_s = (decode_steps as f64) / dec_sec.max(1e-6);
    let crucible_gen_text = tok.decode(&crucible_gen_ids);

    // Compare against live llama-completion -ngl 0 --temp 0 --top-k 1 -n 16
    let llama_raw = run_llama_greedy(llama_bin_dir, model_05b, gen_prompt, N_GEN)?;
    let llama_clean = llama_raw.trim_end_matches(&['\r', '\n'][..]);
    let llama_gen_ids = run_llama_tokenize(llama_bin_dir, model_05b, llama_clean)?;
    let crucible_trimmed = crucible_gen_text.trim_end_matches(&['\r', '\n'][..]);
    let mut matched_prefix_tokens = 0usize;
    for (a, b) in crucible_gen_ids.iter().zip(llama_gen_ids.iter()) {
        if a == b {
            matched_prefix_tokens += 1;
        } else {
            break;
        }
    }
    let exact_text_match = crucible_trimmed == llama_clean;
    if !exact_text_match {
        return Err(format!(
            "Greedy generation mismatch vs llama.cpp ({matched_prefix_tokens}/{} tokens matched):\n  crucible: {:?}\n  llama:    {:?}",
            crucible_gen_ids.len(),
            crucible_trimmed,
            llama_clean
        ));
    }

    // -----------------------------------------------------------------------
    // 5. Real Neural CoW `fork()` Proof (< 5 ms + Bit-Exact Logits vs Clean Prefill)
    // -----------------------------------------------------------------------
    let shared_prefix = "In mechanical engineering, the SI unit of";
    let suffix_a = " pressure is the";
    let suffix_b = " force is the";
    let ids_p = tok.encode(shared_prefix, false);
    let ids_a = tok.encode(suffix_a, false);
    let ids_b = tok.encode(suffix_b, false);

    let mut kv_base = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let _ = model.prefill(&ids_p, &mut kv_base)?;
    kv_base.commit_all_tails()?;
    let slabs_before_fork = slabs.stats().live_slab_count;

    let t_fa = Instant::now();
    let mut kv_fork_a = kv_base.fork()?;
    let fork_a_us = t_fa.elapsed().as_secs_f64() * 1_000_000.0;

    let t_fb = Instant::now();
    let mut kv_fork_b = kv_base.fork()?;
    let fork_b_us = t_fb.elapsed().as_secs_f64() * 1_000_000.0;

    let slabs_after_fork = slabs.stats().live_slab_count;
    if slabs_after_fork != slabs_before_fork {
        return Err(format!(
            "neural CoW fork allocated extra slabs ({slabs_after_fork} != {slabs_before_fork})"
        ));
    }
    if fork_a_us >= 5_000.0 || fork_b_us >= 5_000.0 {
        return Err(format!("neural CoW fork exceeded 5 ms: a={fork_a_us:.1} us b={fork_b_us:.1} us"));
    }

    let logits_fork_a = model.prefill(&ids_a, &mut kv_fork_a)?;
    let logits_fork_b = model.prefill(&ids_b, &mut kv_fork_b)?;
    let (gen_fork_a, _) = model.generate_greedy(&logits_fork_a, 4, tok.eos_token_id, &mut kv_fork_a)?;
    let (gen_fork_b, _) = model.generate_greedy(&logits_fork_b, 4, tok.eos_token_id, &mut kv_fork_b)?;

    // Clean un-forked prefills from scratch
    let mut clean_ids_a = ids_p.clone();
    clean_ids_a.extend_from_slice(&ids_a);
    let mut kv_clean_a = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let logits_clean_a = model.prefill(&clean_ids_a, &mut kv_clean_a)?;

    let mut clean_ids_b = ids_p.clone();
    clean_ids_b.extend_from_slice(&ids_b);
    let mut kv_clean_b = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let logits_clean_b = model.prefill(&clean_ids_b, &mut kv_clean_b)?;

    let max_diff_a = logits_fork_a
        .iter()
        .zip(logits_clean_a.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let max_diff_b = logits_fork_b
        .iter()
        .zip(logits_clean_b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    if max_diff_a != 0.0 || max_diff_b != 0.0 {
        return Err(format!(
            "CoW fork logits diverged from clean prefill: max_diff_a={max_diff_a} max_diff_b={max_diff_b}"
        ));
    }

    // -----------------------------------------------------------------------
    // 6. Cold-Process Restart Wake (Process 1 -> Process 2) & Real 0.5B -> 1.5B Rebuild (Process 3)
    // -----------------------------------------------------------------------
    let cold_dir = slab_dir.to_path_buf();
    let m05_str = model_05b.display().to_string();
    let m15_str = model_15b.display().to_string();
    let dir_str = cold_dir.display().to_string();

    let p1 = spawn_self_json(&[
        "cold-compile",
        "--model",
        &m05_str,
        "--slab-dir",
        &dir_str,
        "--app",
        "app/bench",
    ])?;
    let p2 = spawn_self_json(&[
        "cold-wake",
        "--model",
        &m05_str,
        "--slab-dir",
        &dir_str,
        "--app",
        "app/bench",
    ])?;
    let p3 = spawn_self_json(&[
        "cold-wake",
        "--model",
        &m15_str,
        "--slab-dir",
        &dir_str,
        "--app",
        "app/bench",
    ])?;

    let p1_pid = j_num(&p1, "pid")? as u64;
    let p2_pid = j_num(&p2, "pid")? as u64;
    let p3_pid = j_num(&p3, "pid")? as u64;
    if p1_pid == p2_pid || p2_pid == p3_pid {
        return Err("cold-restart processes did not have distinct PIDs".into());
    }
    if !j_bool(&p1, "io_uring_active") || !j_bool(&p2, "io_uring_active") {
        return Err("raw Linux io_uring was not active during cold-compile / cold-wake".into());
    }
    if !j_bool(&p1, "maps_clean") || !j_bool(&p2, "maps_clean") || !j_bool(&p3, "maps_clean") {
        return Err("child process failed /proc/<pid>/maps hygiene check".into());
    }
    let p2_outcome = j_str(&p2, "outcome")?;
    let p2_wake_ms = j_num(&p2, "wake_ms")?;
    if p2_outcome != "woke_from_nvme" || p2_wake_ms >= 50.0 {
        return Err(format!(
            "Process 2 cold wake failed: outcome={p2_outcome} wake_ms={p2_wake_ms:.2}"
        ));
    }
    let p1_sha = j_str(&p1, "probe_logits_sha256")?;
    let p2_sha = j_str(&p2, "probe_logits_sha256")?;
    if p1_sha != p2_sha {
        return Err(format!(
            "Cold-restart logits SHA-256 mismatch: P1={p1_sha} != P2={p2_sha}"
        ));
    }
    let p3_outcome = j_str(&p3, "outcome")?;
    if p3_outcome != "rebuilt_on_checkpoint_swap" {
        return Err(format!(
            "Process 3 0.5B->1.5B did not trigger checkpoint-swap rebuild: outcome={p3_outcome}"
        ));
    }
    let p3_gen_text = j_str(&p3, "generated_text")?;
    let p3_rebuild_ms = j_num(&p3, "rebuild_ms")?;
    let p3_replayed = j_num(&p3, "tokens_replayed")? as usize;
    let p3_new_slabs = j_num(&p3, "new_slabs_committed")? as usize;

    // -----------------------------------------------------------------------
    // 7. Auto-Emit & Validate Contract #4 Trajectory (forge/trajectories/horizon3-v9.jsonl)
    // -----------------------------------------------------------------------
    let git_rev = current_git_rev();
    let artifact_sha256 = current_exe_sha256();
    let mut metrics = BTreeMap::new();
    metrics.insert("gguf_106g_parse_ms".into(), Json::Number(parse_106_ms));
    metrics.insert("gguf_106g_blocks".into(), Json::Number(sum_106.block_count as f64));
    metrics.insert("gguf_106g_experts".into(), Json::Number(sum_106.expert_count as f64));
    metrics.insert("gguf_106g_kv_blocks".into(), Json::Number(sum_106.kv_block_count as f64));
    metrics.insert("gguf_106g_ssm_blocks".into(), Json::Number(sum_106.ssm_block_count as f64));
    metrics.insert("tokenizer_exact_tokens_checked".into(), Json::Number(tok_total_checked as f64));
    metrics.insert("q8_0_avx512_us".into(), Json::Number(q8_avx512_us));
    metrics.insert("q8_0_scalar_us".into(), Json::Number(q8_scalar_us));
    metrics.insert("q8_0_avx512_speedup".into(), Json::Number(q8_speedup));
    metrics.insert("prefill_tok_s".into(), Json::Number(prefill_tok_s));
    metrics.insert("decode_tok_s".into(), Json::Number(decode_tok_s));
    metrics.insert("greedy_tokens_matched".into(), Json::Number(crucible_gen_ids.len() as f64));
    metrics.insert("neural_cow_fork_a_us".into(), Json::Number(fork_a_us));
    metrics.insert("neural_cow_fork_b_us".into(), Json::Number(fork_b_us));
    metrics.insert("cow_fork_max_abs_logit_diff".into(), Json::Number(max_diff_a.max(max_diff_b) as f64));
    metrics.insert("cold_wake_ms".into(), Json::Number(p2_wake_ms));
    metrics.insert("cold_wake_io_uring_sqes".into(), Json::Number(j_num(&p2, "io_uring_sqes")?));
    metrics.insert("cold_wake_io_uring_cqes".into(), Json::Number(j_num(&p2, "io_uring_cqes")?));
    metrics.insert("checkpoint_swap_rebuild_ms".into(), Json::Number(p3_rebuild_ms));
    metrics.insert("rwxp_mappings".into(), Json::Number(maps.rwxp_mappings as f64));
    metrics.insert("libcuda_mappings".into(), Json::Number(maps.libcuda_mappings as f64));
    metrics.insert("libpython_mappings".into(), Json::Number(maps.libpython_mappings as f64));

    let mut rec = TrajectoryRecord {
        id: "traj-h3b-v9-gguf-avx512-qwen-cow-iouring-cold-wake".into(),
        schema_version: SCHEMA_VERSION.into(),
        timestamp: "2026-12-02T00:35:00Z".into(),
        pair_kind: PairKind::Verified,
        fork_role: None,
        pair_id: None,
        messages: vec![
            Message {
                role: "system".into(),
                content: "Crucible Horizon 3 Stage B unprivileged resident runtime (zero-copy GGUF v3, 151,936-token Qwen BPE, AVX-512 Q8_0 neural engine, CoW KV slabs, raw Linux io_uring NVMe cold wake).".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "user".into(),
                content: "Validate zero-copy GGUF v3 headers on qwen2.5-0.5b and 106 GiB Qwen3.8-Flash-Next, verify 100% Qwen BPE and 16-token greedy parity vs llama.cpp, prove bit-exact neural CoW fork(), and verify raw Linux io_uring cold-process restart wake plus real 0.5B->1.5B checkpoint-swap rebuild.".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message {
                role: "assistant".into(),
                content: String::new(),
                reasoning: Some("Execute crucible-runtime verify-v9 against local Qwen2.5-0.5B, Qwen2.5-1.5B, 106 GiB Qwen3.8-Flash-Next, and CPU llama.cpp oracles to collect empirical parity, CoW fork diff, and multi-process io_uring cold-wake metrics.".into()),
                tool_calls: vec![ToolCall {
                    id: "tc_v9_1".into(),
                    name: "crucible_runtime_verify_v9".into(),
                    arguments: r#"{"model_05b":"qwen2.5-0.5b-instruct-q8_0.gguf","model_15b":"qwen2.5-1.5b-instruct-q8_0.gguf","model_106g":"Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf"}"#.into(),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: format!(
                    "gguf_106g={parse_106_ms:.2}ms(49blk,512exp,12kv,36ssm,1mtp) bpe_parity={tok_total_checked}/{tok_total_checked} q8_0_avx512={q8_speedup:.2}x greedy_16tok_exact=true prefill={prefill_tok_s:.1}tok/s decode={decode_tok_s:.1}tok/s cow_fork=({fork_a_us:.1}us,{fork_b_us:.1}us,max_diff=0.0) cold_wake={p2_wake_ms:.2}ms(bit_exact_logits=true,io_uring=true) swap_05b_15b={p3_rebuild_ms:.1}ms(replayed={p3_replayed}tok)"
                ),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("tc_v9_1".into()),
            },
            Message {
                role: "assistant".into(),
                content: format!(
                    "Horizon 3 Stage B (V9) passed all gates unprivileged: 106 GiB Qwen3.8-Flash-Next zero-copy parsed in {parse_106_ms:.2} ms, 100% Qwen BPE and 16/16 greedy token parity vs llama.cpp on Qwen2.5-0.5B ({prefill_tok_s:.1} tok/s prefill, {decode_tok_s:.1} tok/s decode, {q8_speedup:.2}x AVX-512 Q8_0 speedup), bit-exact CoW fork() (max_abs_diff=0.0 in {fork_a_us:.1} us), raw Linux io_uring cold-process restart wake in {p2_wake_ms:.2} ms with bit-exact logits across PIDs {p1_pid}->{p2_pid}, and automatic 0.5B->1.5B ledger checkpoint-swap rebuild in PID {p3_pid}."
                ),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ],
        oracle: OracleVerdict {
            verifier: "crucible-runtime verify-v9 + llama-tokenize + llama-completion -ngl 0 --temp 0 + 3-process io_uring cold-wake".into(),
            passed: true,
            metrics,
            git_rev,
            artifact_sha256,
        },
    };
    rec.scrub_and_normalize();
    let jsonl = format!("{}\n", rec.to_json().to_compact_string());
    let summary = validate_jsonl(&jsonl)
        .map_err(|e| format!("V9 trajectory failed Contract #4 validation: {e:?}"))?;
    if let Some(out_p) = traj_out {
        if let Some(parent) = out_p.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
        fs::write(out_p, &jsonl)
            .map_err(|e| format!("failed to write {}: {e}", out_p.display()))?;
    }

    println!("=== Crucible Horizon 3 Stage B Verification (V9) ===");
    println!(
        "Process hygiene (/proc/{}/maps): PASS (rwxp={}, rxp={}, libcuda={}, libpython={})",
        maps.pid, maps.rwxp_mappings, maps.rxp_mappings, maps.libcuda_mappings, maps.libpython_mappings
    );
    println!(
        "Zero-copy GGUF v3 (0.5B): {:.2} ms | arch={} blocks={} embd={} heads={}/{} vocab={} sha={}...",
        parse_05_ms, sum_05.architecture, sum_05.block_count, sum_05.embedding_length, sum_05.head_count, sum_05.head_count_kv, sum_05.vocab_size, &sum_05.header_sha256[..16]
    );
    println!(
        "Zero-copy GGUF v3 (106 GiB Qwen3.8-Flash-Next): {:.2} ms (gate < 200 ms: PASS) | arch={} tensors={} blocks={} experts={} (active={}) kv={} ssm={} mtp={}",
        parse_106_ms, sum_106.architecture, sum_106.tensor_count, sum_106.block_count, sum_106.expert_count, sum_106.expert_used_count, sum_106.kv_block_count, sum_106.ssm_block_count, sum_106.nextn_predict_layers
    );
    println!(
        "Qwen2 BPE Tokenizer (151,936 vocab, {} merges): PASS ({}/{} prompts, {} tokens 100% exact vs llama-tokenize)",
        tok.merge_count(),
        tok_prompts.len(),
        tok_prompts.len(),
        tok_total_checked
    );
    println!(
        "AVX-512 Q8_0 GEMV (blk.0.ffn_gate 896×4864, 1T): avx512={q8_avx512_us:.1} µs vs scalar={q8_scalar_us:.1} µs ({q8_speedup:.2}× speedup, max_diff={q8_max_diff:.2e})"
    );
    println!(
        "Real Neural Qwen2.5-0.5B ({threads}T): prefill={prefill_tok_s:.1} tok/s | decode={decode_tok_s:.1} tok/s | greedy parity vs llama.cpp={}/{} EXACT ({:?})",
        crucible_gen_ids.len(),
        N_GEN,
        crucible_trimmed
    );
    println!(
        "Real Neural CoW fork() (24 layers): fork_A={fork_a_us:.1} µs, fork_B={fork_b_us:.1} µs (gate < 5000 µs: PASS, extra_slabs=0) | max_abs_logit_diff=(A:{max_diff_a:.1e}, B:{max_diff_b:.1e}) | fork_A=>{:?} fork_B=>{:?}",
        tok.decode(&gen_fork_a),
        tok.decode(&gen_fork_b),
    );
    println!(
        "Cold-Process Restart Wake (raw io_uring, PID {p1_pid} -> PID {p2_pid}): wake={p2_wake_ms:.2} ms (gate < 50 ms: PASS) | slabs_hydrated={} sqes={} cqes={} | next_tok={}({:?}) | logits_sha256={}... BIT-EXACT",
        j_num(&p2, "slabs_hydrated")? as usize,
        j_num(&p2, "io_uring_sqes")? as u64,
        j_num(&p2, "io_uring_cqes")? as u64,
        j_num(&p2, "probe_next_token")? as u32,
        j_str(&p2, "probe_next_text")?,
        &p2_sha[..16],
    );
    println!(
        "Real 0.5B -> 1.5B Checkpoint-Swap Rebuild (PID {p3_pid}): rebuild={p3_rebuild_ms:.1} ms | replayed={p3_replayed} tok -> {p3_new_slabs} slabs (28 layers) | 1.5B gen={:?}",
        p3_gen_text
    );
    println!(
        "Contract #4 Trajectory: VALID ({} record(s), out={})",
        summary.total_records,
        traj_out
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "in-memory".into())
    );
    Ok(())
}
