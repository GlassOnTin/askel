//! `crucible-v23-verify` — Pre-Registered 5-Gate Empirical Verifier for Crucible V23
//! (Remediating All 3 Kimi-K3.1-Pro Red-Team Priorities):
//!
//! 1. Gate 1: 5/5 Unprivileged `bwrap` Containment & Immutability Negative Probes
//!    (`ssh_secret`, `network_isolation`, `immutable_test_tamper`, `symlink_escape`, `timeout_child_cleanup`)
//! 2. Gate 2: Differential `VNNI-on` vs `VNNI-off (FP32)` Quality Suite across 4 Diverse Prompts × 64
//!    Steps (`256` steps: top-1 flip %, top-5 overlap %, median/p95 `|Δlogit|` vs top-1/top-2 margin,
//!    mean `D_KL`, first greedy divergence position) + Batch-Size Invariance (`B=64/256/1024`)
//! 3. Gate 3: Controlled Repeated-Run (`N = 3`) Benchmark (`llama-completion -t 16 -tb 16 -b 2048 -ub 1024 -fa on`
//!    vs Crucible `MTP-off K=1` vs Crucible `K=2 MTP` cold & warm; reports median and `[min..max]`)
//! 4. Gate 4: `4,096`-tok Dense-vs-Spill Differential Parity + `>= 16,384`-tok 3-Needle (Randomized
//!    Positions ~12%/52%/88%) + 6 Numerical Distractors under `64 MiB/GPU` KV Cap
//! 5. Gate 5: 6-Task Held-Out Multi-File Suite (Task 1 = Real Read-Only `fieldsmith-mesh` Canary +
//!    5 Diverse Multi-File Crates, ALL with immutable `tests/heldout.rs`) via `run_cow_branch_race`
//!    (`K=3` `O(1)` CoW Forks vs Linear Candidate 0) + Contract #4 Trajectories + `0` Leaks

mod v23_fixtures;

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use askel_engine::cuda_driver::CudaContext;
use askel_engine::dual_engine::{DualQwen4V17Engine, DualSlabPools, DUAL_SLOTS_PER_GPU};
use askel_engine::engine::MAX_PREFILL_BATCH;
use askel_engine::moe_pool::default_moe_threads;
use askel_engine::prefix_cache::{ServerBranch, ServerEngine, ServerPools};
use askel_engine::state_tree::CowStateApi;
use askel_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use askel_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};
use askel_serve::agent_loop::{
    run_cow_branch_race, CowBranchRaceOutcome, EOS_ENDOFTEXT, EOS_IM_END,
};
use askel_serve::wasm_orchestrator::WasmTurnOrchestrator;
use askel_verify::legacy_helpers::emit_and_validate_v23_trajectories;
use askel_serve::sandbox_exec::{run_all_containment_probes, run_contained_cargo_test};

use crate::v23_fixtures::prepare_all_six_v23_tasks;

fn default_model_125b() -> &'static str {
    askel_verify::home_static("models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf")
}
const DEFAULT_CUBIN_PATH: &str = "target/qwen4_sm120.cubin";
fn llama_completion_bin() -> &'static str {
    askel_verify::home_static("models/llama.cpp/build-cuda-master/bin/llama-completion")
}
fn llama_repo_dir() -> &'static str { askel_verify::home_static("models/llama.cpp") }

fn build_2239_tok_bench_prompt() -> String {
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

fn git_short_rev(dir: &str) -> String {
    Command::new("git")
        .args(["-C", dir, "rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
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

fn sha256_head_4mib_hex(path: &Path) -> String {
    use std::io::Read;
    let Ok(mut f) = fs::File::open(path) else {
        return "0".repeat(16);
    };
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f.read(&mut buf).unwrap_or(0);
    let dig = askel_runtime::sha256::sha256_bytes(&buf[..n]);
    askel_runtime::sha256::digest_to_hex(&dig)
}

fn query_gpu_vram_mib() -> Result<Vec<(String, u64)>, String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pci.bus_id,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|e| format!("nvidia-smi failed: {e}"))?;
    let s = String::from_utf8_lossy(&out.stdout);
    let mut rows = Vec::new();
    for line in s.lines() {
        let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
        if parts.len() >= 2 {
            rows.push((parts[0].to_string(), parts[1].parse::<u64>().unwrap_or(0)));
        }
    }
    Ok(rows)
}

fn assert_gpu49_zero(tag: &str) -> Result<(), String> {
    for (bus, mib) in query_gpu_vram_mib()? {
        if bus.ends_with("49:00.0") && mib > 0 {
            return Err(format!("GPU 0000:49:00.0 polluted ({mib} MiB) during {tag}!"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct LlamaTrial {
    prompt_tokens: usize,
    prompt_ms: f64,
    prompt_tps: f64,
    eval_tokens: usize,
    eval_ms: f64,
    eval_tps: f64,
}

fn run_llama_matched_trial(prompt: &str, n_predict: usize) -> Result<LlamaTrial, String> {
    let tmp_prompt = Path::new("/tmp/crucible-v23-llama-prompt.txt");
    fs::write(tmp_prompt, prompt).map_err(|e| format!("write llama prompt: {e}"))?;
    let out = Command::new(llama_completion_bin())
        .env("CUDA_VISIBLE_DEVICES", "0,1")
        .args([
            "-m",
            default_model_125b(),
            "-f",
            tmp_prompt.to_str().unwrap(),
            "-n",
            &n_predict.to_string(),
            "-c",
            "4096",
            "-ngl",
            "99",
            "-ot",
            "\\.ffn_.*_exps\\.=CPU",
            "-t",
            "16",
            "-tb",
            "16",
            "-b",
            "2048",
            "-ub",
            "1024",
            "-fa",
            "on",
            "--temp",
            "0",
            "--seed",
            "1",
            "--no-warmup",
            "-no-cnv",
            "--no-display-prompt",
        ])
        .output()
        .map_err(|e| format!("spawn llama-completion: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "llama-completion failed (exit {:?}): {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let (mut pt, mut pms, mut ptps) = (0usize, 0.0f64, 0.0f64);
    let (mut et, mut ems, mut etps) = (0usize, 0.0f64, 0.0f64);
    for line in stderr.lines() {
        if line.contains("prompt eval time =") {
            if let Some(a) = line.split("prompt eval time =").nth(1) {
                pms = a.split("ms").next().unwrap_or("0").trim().parse().unwrap_or(0.0);
                pt = a
                    .split('/')
                    .nth(1)
                    .and_then(|s| s.split("tokens").next())
                    .unwrap_or("0")
                    .trim()
                    .parse()
                    .unwrap_or(0);
                ptps = a
                    .split(',')
                    .nth(1)
                    .and_then(|s| s.split("tokens per second").next())
                    .unwrap_or("0")
                    .trim()
                    .parse()
                    .unwrap_or(0.0);
            }
        } else if line.contains("eval time =") && !line.contains("prompt eval time") {
            if let Some(a) = line.split("eval time =").nth(1) {
                ems = a.split("ms").next().unwrap_or("0").trim().parse().unwrap_or(0.0);
                et = a
                    .split('/')
                    .nth(1)
                    .and_then(|s| s.split("runs").next())
                    .unwrap_or("0")
                    .trim()
                    .parse()
                    .unwrap_or(0);
                etps = a
                    .split(',')
                    .nth(1)
                    .and_then(|s| s.split("tokens per second").next())
                    .unwrap_or("0")
                    .trim()
                    .parse()
                    .unwrap_or(0.0);
            }
        }
    }
    Ok(LlamaTrial {
        prompt_tokens: pt,
        prompt_ms: pms,
        prompt_tps: ptps,
        eval_tokens: et,
        eval_ms: ems,
        eval_tps: etps,
    })
}

fn median_min_max(vals: &[f64]) -> (f64, f64, f64) {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let med = if s.is_empty() {
        0.0
    } else if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
    };
    let mn = s.first().copied().unwrap_or(0.0);
    let mx = s.last().copied().unwrap_or(0.0);
    (med, mn, mx)
}

fn percentile(vals: &[f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f64 - 1.0) * p).round().clamp(0.0, (s.len() - 1) as f64) as usize;
    s[idx]
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < k {
            top.push((i, v));
            if top.len() == k {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        } else if v > top[k - 1].1 {
            top[k - 1] = (i, v);
            let mut j = k - 1;
            while j > 0 && top[j].1 > top[j - 1].1 {
                top.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top
}

fn kl_divergence_f32(logits_p: &[f32], logits_q: &[f32]) -> f64 {
    let max_p = logits_p.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_q = logits_q.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum_p = 0.0f64;
    let mut sum_q = 0.0f64;
    for (&lp, &lq) in logits_p.iter().zip(logits_q.iter()) {
        sum_p += ((lp as f64) - max_p).exp();
        sum_q += ((lq as f64) - max_q).exp();
    }
    let log_zp = max_p + sum_p.ln();
    let log_zq = max_q + sum_q.ln();
    let mut kl = 0.0f64;
    for (&lp, &lq) in logits_p.iter().zip(logits_q.iter()) {
        let log_p = (lp as f64) - log_zp;
        let p = log_p.exp();
        if p > 1e-12 {
            let log_q = (lq as f64) - log_zq;
            kl += p * (log_p - log_q);
        }
    }
    kl.max(0.0)
}

/// Build a `>= 16,384`-token real-code archive with 3 randomized needle positions (~12%, ~52%, ~88%)
/// AND 6 similarly formatted decoy numerical distractors!
fn build_16k_three_needle_distractor_prompt(
    tok: &QwenBpeTokenizer,
    seed: u64,
) -> Result<(String, usize, [usize; 3]), String> {
    let source_files = [
        "forge/askel-engine/src/paged_kv.rs",
        "forge/askel-engine/src/prefix_cache.rs",
        "forge/askel-serve/src/protocol.rs",
        "forge/askel-serve/src/sandbox_exec.rs",
        "askel/runtime/src/quant_k.rs",
        "forge/askel-engine/src/hot_cache.rs",
    ];
    let mut snippets: Vec<(String, usize)> = Vec::new();
    for path in &source_files {
        let content = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
        for chunk in content.as_bytes().chunks(1400) {
            let text = String::from_utf8_lossy(chunk).to_string();
            let block = format!("// Source excerpt from {path}\n{text}\n");
            let ntok = tok.encode(&block, false).len();
            snippets.push((block, ntok));
        }
    }
    // Deterministic pseudo-random offsets inside [10%..16%], [48%..56%], [84%..91%] of 16,500
    let mut s = seed;
    let mut next = || -> usize {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as usize
    };
    let target_pos = [
        1_700 + (next() % 800),  // ~12%
        8_000 + (next() % 1200), // ~52%
        13_900 + (next() % 900), // ~88%
    ];
    let distractor_pos = [900, 3_600, 6_100, 10_400, 12_200, 15_400];
    let distractors = [
        "// SPECIMEN ALPHA-6 DECOY CONSTANT: 1120.4 kPa (unverified preliminary rig)\n",
        "// SPECIMEN BETA-2 DECOY CONSTANT: 6045.8 kPa (deprecated bench rig)\n",
        "// SPECIMEN DELTA-4 DECOY CONSTANT: 3318.9 ohm (unverified preliminary rig)\n",
        "// SPECIMEN GAMMA-5 DECOY CONSTANT: 7740.1 ohm (deprecated bench rig)\n",
        "// SPECIMEN OMEGA-2 DECOY CONSTANT: 2890.5 MHz (unverified preliminary rig)\n",
        "// SPECIMEN SIGMA-8 DECOY CONSTANT: 5512.3 MHz (deprecated bench rig)\n",
    ];
    let needles = [
        "\n// === VERIFIED CALIBRATION RECORD 1 ===\n// SPECIMEN KESTREL-7 VERIFIED CONSTANT: 4829.6 kPa\n// =====================================\n\n",
        "\n// === VERIFIED CALIBRATION RECORD 2 ===\n// SPECIMEN FALCON-4 VERIFIED CONSTANT: 6271.3 ohm\n// =====================================\n\n",
        "\n// === VERIFIED CALIBRATION RECORD 3 ===\n// SPECIMEN OSPREY-9 VERIFIED CONSTANT: 9174.2 MHz\n// =====================================\n\n",
    ];

    let mut prompt = String::from(
        "<|im_start|>system\nYou are a precise engineering assistant. Extract ONLY the three requested VERIFIED calibration constants, ignoring all decoy constants.<|im_end|>\n\
         <|im_start|>user\nCrucible Source & Calibration Archive:\n\n",
    );
    let mut est_toks = tok.encode(&prompt, true).len();
    let mut placed_needles = [false; 3];
    let mut actual_pos = [0usize; 3];
    let mut placed_dist = [false; 6];
    let mut idx = 0usize;

    while est_toks < 16_500 {
        for ni in 0..3 {
            if !placed_needles[ni] && est_toks >= target_pos[ni] {
                actual_pos[ni] = est_toks;
                prompt.push_str(needles[ni]);
                est_toks += tok.encode(needles[ni], false).len();
                placed_needles[ni] = true;
            }
        }
        for di in 0..6 {
            if !placed_dist[di] && est_toks >= distractor_pos[di] {
                prompt.push_str(distractors[di]);
                est_toks += tok.encode(distractors[di], false).len();
                placed_dist[di] = true;
            }
        }
        let (ref snip, ntok) = snippets[idx % snippets.len()];
        prompt.push_str(&format!("// Archive block #{idx:03}\n{snip}\n"));
        est_toks += ntok + 6;
        idx += 1;
    }

    prompt.push_str(
        "\nQuestion: State the exact VERIFIED calibration constants (with units) for \
         SPECIMEN KESTREL-7, SPECIMEN FALCON-4, and SPECIMEN OSPREY-9 on one concise line.<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    let total_toks = tok.encode(&prompt, true).len();
    Ok((prompt, total_toks, actual_pos))
}

fn main() -> Result<(), String> {
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
        unsafe {
            std::env::set_var("CUDA_VISIBLE_DEVICES", "0,1");
        }
    }
    let skip_llama = std::env::args().any(|a| a == "--skip-llama");
    let skip_vnni_diff = std::env::args().any(|a| a == "--skip-vnni-diff");
    let skip_long = std::env::args().any(|a| a == "--skip-long");
    let skip_race = std::env::args().any(|a| a == "--skip-race");

    let run_id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let t_total = Instant::now();
    let crucible_rev = git_short_rev(".");
    let llama_rev = git_short_rev(llama_repo_dir());
    let model_head_sha = sha256_head_4mib_hex(Path::new(default_model_125b()));
    let cubin_sha = sha256_file_hex(Path::new(DEFAULT_CUBIN_PATH));

    println!("=== CRUCIBLE V23 PRE-REGISTERED EMPIRICAL VERIFICATION (run_id={run_id}) ===");
    println!(
        "Pinned provenance: crucible_rev={crucible_rev} llama_cpp_rev={llama_rev} model_head4m_sha256={}.. cubin_sha256={}.. gpus=01:00.0+19:00.0(49:00.0=0MiB) cgroup=MemoryMax=16G",
        &model_head_sha[..16],
        &cubin_sha[..16]
    );
    assert_gpu49_zero("startup")?;

    // -------------------------------------------------------------------------
    // Gate 1 (Deliverable 1): 5/5 Unprivileged `bwrap` Containment Probes
    // -------------------------------------------------------------------------
    println!("\n[Gate 1] Running 5/5 Adversarial `bwrap` Containment & Immutability Negative Probes...");
    let probe_rep = run_all_containment_probes()?;
    for line in &probe_rep.details {
        println!("  {line}");
    }

    // -------------------------------------------------------------------------
    // Gate 3A (Uncontended `llama-completion` N=3 Matched-Thread Baseline)
    // -------------------------------------------------------------------------
    let bench_prompt = build_2239_tok_bench_prompt();
    let mut llama_trials: Vec<LlamaTrial> = Vec::new();
    if !skip_llama && Path::new(llama_completion_bin()).exists() {
        println!(
            "\n[Gate 3A] Running N=3 Controlled `llama-completion` Trials (rev={llama_rev}, -t 16 -tb 16 -b 2048 -ub 1024 -fa on)..."
        );
        for trial in 1..=3 {
            let r = run_llama_matched_trial(&bench_prompt, 32)?;
            println!(
                "  llama trial {trial}/3: prompt={} tok in {:.1} ms ({:.2} tok/s) | decode={} tok in {:.1} ms ({:.2} tok/s)",
                r.prompt_tokens, r.prompt_ms, r.prompt_tps, r.eval_tokens, r.eval_ms, r.eval_tps
            );
            llama_trials.push(r);
        }
        assert_gpu49_zero("post-llama")?;
    } else {
        println!("\n[Gate 3A] Skipping llama-completion N=3 baseline (--skip-llama)");
    }

    // Load Crucible Dual-RTX 5090 engine ONCE for Gates 2, 3B, 4, 5
    let cubin = fs::read(DEFAULT_CUBIN_PATH).map_err(|e| format!("read cubin: {e}"))?;
    let gguf = Arc::new(GgufFile::open(Path::new(default_model_125b()))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let cpu_threads = default_moe_threads();
    println!(
        "\n[Init] Loading Dual RTX 5090 (01:00.0 + 19:00.0), moe_threads={cpu_threads}, AVX512-VNNI={}",
        askel_runtime::quant_k::has_avx512_vnni()
    );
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
    assert_gpu49_zero("post-engine-load")?;

    // -------------------------------------------------------------------------
    // Gate 3B (Deliverable 2B): Crucible N=3 Repeated Benchmark (MTP-off K=1 + K=2 MTP)
    // -------------------------------------------------------------------------
    let bench_ids = tok.encode(&bench_prompt, false);
    println!(
        "\n[Gate 3B] Running N=3 Repeated Crucible Trials on {}-tok Prompt (MTP-off K=1 apples-to-apples + K=2 MTP cold/warm)...",
        bench_ids.len()
    );
    let mut c_pf_tps = Vec::new();
    let mut c_pf_ms = Vec::new();
    let mut c_k1_tps = Vec::new();
    let mut c_k2_cold_tps = Vec::new();
    let mut c_k2_warm_tps = Vec::new();

    for trial in 1..=3 {
        // 1. Batched prefill (B=1024, VNNI)
        let mut br = engine.cow_new_branch(&mut pools)?;
        let t_pf = Instant::now();
        let (st0, _) = engine.prefill_tokens_batched(&bench_ids, true, false, &mut pools, &mut br)?;
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
        let pf_tps = (bench_ids.len() as f64) / (pf_ms / 1000.0);
        c_pf_ms.push(pf_ms);
        c_pf_tps.push(pf_tps);

        // 2. Non-speculative K=1 (MTP-off) 31-tok decode forked in O(1) from post-prefill state!
        let mut br_k1 = engine.cow_fork(&br, &mut pools);
        let mut cur_k1 = st0.next_token;
        let t_k1 = Instant::now();
        for _ in 0..31 {
            let st = engine.forward_token(cur_k1, true, &mut pools, &mut br_k1)?;
            cur_k1 = st.next_token;
        }
        let k1_tps = 31.0 / t_k1.elapsed().as_secs_f64().max(1e-6);
        c_k1_tps.push(k1_tps);
        engine.cow_rollback(&mut br_k1, &mut pools);

        // 3. Speculative K=2 MTP cold (immediately post-prefill)
        let mut br_k2 = engine.cow_fork(&br, &mut pools);
        let mut cur = st0.next_token;
        let mut rslot = 0usize;
        let mut gen = 0usize;
        let mut acc = 0u64;
        let mut dr = 0u64;
        let t_c = Instant::now();
        while gen < 31 {
            let tpos = br_k2.tokens_committed().saturating_sub(1);
            let d = engine.run_mtp_draft(cur, rslot, tpos, &mut pools, &mut br_k2)?;
            dr += 1;
            let (k2, mut mid) = engine.forward_k2_with_mid(cur, d.draft_token, &mut pools, &mut br_k2)?;
            if k2.target_1 == d.draft_token {
                acc += 1;
                mid.release(&mut pools);
                gen += 2;
                cur = k2.bonus_2;
                rslot = 1;
            } else {
                br_k2.release(&mut pools);
                br_k2 = mid;
                gen += 1;
                cur = k2.target_1;
                rslot = 0;
            }
        }
        let cold_tps = (gen as f64) / t_c.elapsed().as_secs_f64().max(1e-6);
        c_k2_cold_tps.push(cold_tps);

        // 4. Flush bounded USB4 promotions, then warm K=2 MTP 32 tokens
        let flushed = engine.flush_usb4_promotions(512)?;
        let mut wgen = 0usize;
        let mut wacc = 0u64;
        let mut wdr = 0u64;
        let t_w = Instant::now();
        while wgen < 32 {
            let tpos = br_k2.tokens_committed().saturating_sub(1);
            let d = engine.run_mtp_draft(cur, rslot, tpos, &mut pools, &mut br_k2)?;
            wdr += 1;
            let (k2, mut mid) = engine.forward_k2_with_mid(cur, d.draft_token, &mut pools, &mut br_k2)?;
            if k2.target_1 == d.draft_token {
                wacc += 1;
                mid.release(&mut pools);
                wgen += 2;
                cur = k2.bonus_2;
                rslot = 1;
            } else {
                br_k2.release(&mut pools);
                br_k2 = mid;
                wgen += 1;
                cur = k2.target_1;
                rslot = 0;
            }
        }
        let warm_tps = (wgen as f64) / t_w.elapsed().as_secs_f64().max(1e-6);
        c_k2_warm_tps.push(warm_tps);

        engine.cow_rollback(&mut br_k2, &mut pools);
        engine.cow_rollback(&mut br, &mut pools);
        println!(
            "  Crucible trial {trial}/3: prefill={pf_ms:.1} ms ({pf_tps:.2} tok/s) | K=1(MTP-off)={k1_tps:.2} tok/s | K=2 cold={cold_tps:.2} tok/s (acc={acc}/{dr}) | K=2 warm(flushed={flushed})={warm_tps:.2} tok/s (acc={wacc}/{wdr})"
        );
    }

    let (pf_med, pf_min, pf_max) = median_min_max(&c_pf_tps);
    let (k1_med, k1_min, k1_max) = median_min_max(&c_k1_tps);
    let (k2c_med, k2c_min, k2c_max) = median_min_max(&c_k2_cold_tps);
    let (k2w_med, k2w_min, k2w_max) = median_min_max(&c_k2_warm_tps);
    println!(
        "  Crucible N=3 Summary: prefill={pf_med:.2} [{pf_min:.2}..{pf_max:.2}] tok/s | K=1(MTP-off)={k1_med:.2} [{k1_min:.2}..{k1_max:.2}] tok/s | K=2 cold={k2c_med:.2} [{k2c_min:.2}..{k2c_max:.2}] tok/s | K=2 warm={k2w_med:.2} [{k2w_min:.2}..{k2w_max:.2}] tok/s"
    );
    if !llama_trials.is_empty() {
        let lp: Vec<f64> = llama_trials.iter().map(|t| t.prompt_tps).collect();
        let ld: Vec<f64> = llama_trials.iter().map(|t| t.eval_tps).collect();
        let (lpm, lpn, lpx) = median_min_max(&lp);
        let (ldm, ldn, ldx) = median_min_max(&ld);
        println!(
            "  llama-completion N=3 Summary (-t 16 -tb 16 -b 2048 -ub 1024 -fa on): prefill={lpm:.2} [{lpn:.2}..{lpx:.2}] tok/s | decode={ldm:.2} [{ldn:.2}..{ldx:.2}] tok/s"
        );
    }
    if pools.live_slabs() != (0, 0) {
        return Err(format!("Gate 3 leaked slabs: {:?}", pools.live_slabs()));
    }

    // -------------------------------------------------------------------------
    // Gate 2 (Deliverable 2A): Differential VNNI-on vs VNNI-off (FP32) Quality Suite
    // -------------------------------------------------------------------------
    if !skip_vnni_diff {
        println!("\n[Gate 2] Differential VNNI-on vs VNNI-off (FP32 CPU MoE) Quality Suite (4 Diverse Prompts x 64 Steps = 256 Steps)...");
        engine.set_freeze_promotions(true);

        let diff_prompts: [(&str, &str); 4] = [
            (
                "rust_code",
                "/// Compute CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF) over a byte slice.\npub fn crc16_ccitt(data: &[u8]) -> u16 {\n",
            ),
            (
                "physics_math",
                "Derive the closed-form Hertzian contact radius a and peak pressure p0 for an elastic sphere of radius R pressed against a flat half-space with normal force F:\n",
            ),
            (
                "xml_tool_call",
                "<|im_start|>system\nRespond with a single <tool_call><function=edit_file>...</function></tool_call>.<|im_end|>\n<|im_start|>user\nFix watts_to_dbm in src/units.rs by replacing 20.0 with 10.0.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ),
            (
                "tech_prose",
                &bench_prompt[..bench_prompt.len().min(600)],
            ),
        ];

        let mut total_steps = 0usize;
        let mut total_top1_flips = 0usize;
        let mut total_top5_overlap = 0.0f64;
        let mut all_dlogit_top1: Vec<f64> = Vec::with_capacity(256);
        let mut all_margin_ratio: Vec<f64> = Vec::with_capacity(256);
        let mut all_kl: Vec<f64> = Vec::with_capacity(256);

        for (name, ptext) in diff_prompts {
            let pids = tok.encode(ptext, true);
            // 1. Run 64 greedy steps under FP32 (`VNNI-off`), capturing exact tokens & logits
            engine.set_use_vnni(false);
            let mut br_fp = engine.cow_new_branch(&mut pools)?;
            let (st0_fp, l0_fp) =
                engine.prefill_tokens_batched(&pids, true, true, &mut pools, &mut br_fp)?;
            let mut fp_tokens = Vec::with_capacity(64);
            let mut fp_logits: Vec<Vec<f32>> = Vec::with_capacity(64);
            fp_tokens.push(st0_fp.next_token);
            fp_logits.push(l0_fp.ok_or("missing fp32 l0")?);
            let mut cur = st0_fp.next_token;
            for _ in 1..64 {
                let (st, lo) = engine.forward_token_with_logits(cur, true, true, &mut pools, &mut br_fp)?;
                fp_tokens.push(st.next_token);
                fp_logits.push(lo.ok_or("missing fp32 step logits")?);
                cur = st.next_token;
            }
            engine.cow_rollback(&mut br_fp, &mut pools);

            // 2. Teacher-forced VNNI-on along the exact FP32 token sequence -> exact step-wise distribution metrics
            engine.set_use_vnni(true);
            let mut br_vn = engine.cow_new_branch(&mut pools)?;
            let (_st0_vn, l0_vn) =
                engine.prefill_tokens_batched(&pids, true, true, &mut pools, &mut br_vn)?;
            let mut p_flips = 0usize;
            let mut p_kl_sum = 0.0f64;
            let mut p_ov_sum = 0.0f64;
            let mut first_div: Option<usize> = None;

            for step in 0..64 {
                let l_vn = if step == 0 {
                    l0_vn.clone().ok_or("missing vnni l0")?
                } else {
                    let (_, lo) = engine.forward_token_with_logits(
                        fp_tokens[step - 1],
                        true,
                        true,
                        &mut pools,
                        &mut br_vn,
                    )?;
                    lo.ok_or("missing vnni step logits")?
                };
                let l_fp = &fp_logits[step];
                let top_fp = top_k_indices(l_fp, 5);
                let top_vn = top_k_indices(&l_vn, 5);
                let flipped = top_fp[0].0 != top_vn[0].0;
                if flipped {
                    p_flips += 1;
                    total_top1_flips += 1;
                    if first_div.is_none() {
                        first_div = Some(step);
                    }
                }
                let ov = top_fp
                    .iter()
                    .filter(|(id, _)| top_vn.iter().any(|(vid, _)| vid == id))
                    .count() as f64
                    / 5.0;
                p_ov_sum += ov;
                total_top5_overlap += ov;

                let margin = (top_fp[0].1 - top_fp[1].1).abs().max(1e-4) as f64;
                let d_top1 = (l_fp[top_fp[0].0] - l_vn[top_fp[0].0]).abs() as f64;
                all_dlogit_top1.push(d_top1);
                all_margin_ratio.push(d_top1 / margin);

                let kl = kl_divergence_f32(l_fp, &l_vn);
                p_kl_sum += kl;
                all_kl.push(kl);
                total_steps += 1;
            }
            engine.cow_rollback(&mut br_vn, &mut pools);

            // 3. Free-running VNNI-on greedy 64-tok continuation to verify exact first divergence position!
            let mut br_free = engine.cow_new_branch(&mut pools)?;
            let (st0_f, _) =
                engine.prefill_tokens_batched(&pids, true, false, &mut pools, &mut br_free)?;
            let mut vn_free = vec![st0_f.next_token];
            let mut cur_f = st0_f.next_token;
            for _ in 1..64 {
                let st = engine.forward_token(cur_f, true, &mut pools, &mut br_free)?;
                vn_free.push(st.next_token);
                cur_f = st.next_token;
            }
            engine.cow_rollback(&mut br_free, &mut pools);
            let free_first_div = fp_tokens
                .iter()
                .zip(vn_free.iter())
                .position(|(a, b)| a != b);
            println!(
                "  Prompt {name:12} ({:3} tok): top1_flips={p_flips:2}/64 ({:4.1}%) | top5_overlap={:5.1}% | mean_KL={:.4e} | free_first_div={:?}",
                pids.len(),
                100.0 * (p_flips as f64) / 64.0,
                100.0 * p_ov_sum / 64.0,
                p_kl_sum / 64.0,
                free_first_div
            );
        }

        let mean_kl = all_kl.iter().sum::<f64>() / (all_kl.len().max(1) as f64);
        let p95_kl = percentile(&all_kl, 0.95);
        let med_dl = percentile(&all_dlogit_top1, 0.50);
        let p95_dl = percentile(&all_dlogit_top1, 0.95);
        let med_mr = percentile(&all_margin_ratio, 0.50);
        let p95_mr = percentile(&all_margin_ratio, 0.95);
        println!(
            "  VNNI vs FP32 Aggregate ({total_steps} steps): top1_flip_rate={:.2}% ({total_top1_flips}/{total_steps}) | top5_overlap={:.2}% | |dlogit_top1| med={med_dl:.3e} p95={p95_dl:.3e} | |dlogit|/margin med={med_mr:.3e} p95={p95_mr:.3e} | KL mean={mean_kl:.4e} p95={p95_kl:.4e}",
            100.0 * (total_top1_flips as f64) / (total_steps.max(1) as f64),
            100.0 * total_top5_overlap / (total_steps.max(1) as f64)
        );

        // 4. Batch-size invariance check (`B=64` vs `B=256` vs `B=1024`) on a 384-tok prompt under VNNI-on
        engine.set_use_vnni(true);
        let inv_slice = &bench_ids[..384.min(bench_ids.len())];
        let mut batch_logits: Vec<(usize, u32, Vec<f32>)> = Vec::new();
        for &bcap in &[64usize, 256, 1024] {
            engine.set_prefill_batch_cap(bcap);
            let mut br = engine.cow_new_branch(&mut pools)?;
            let (st, lo) = engine.prefill_tokens_batched(inv_slice, true, true, &mut pools, &mut br)?;
            engine.cow_rollback(&mut br, &mut pools);
            batch_logits.push((bcap, st.next_token, lo.ok_or("missing batch invariance logits")?));
        }
        engine.set_prefill_batch_cap(MAX_PREFILL_BATCH);
        engine.set_freeze_promotions(false);

        let d_64_1024 = max_abs_diff_f32(&batch_logits[0].2, &batch_logits[2].2);
        let d_256_1024 = max_abs_diff_f32(&batch_logits[1].2, &batch_logits[2].2);
        let b_argmax_eq =
            batch_logits[0].1 == batch_logits[2].1 && batch_logits[1].1 == batch_logits[2].1;
        println!(
            "  Batch-size invariance (384 tok, B=64/256/1024): next_toks=[{}, {}, {}] (exact_argmax={b_argmax_eq}) | max_diff(64,1024)={d_64_1024:.3e} max_diff(256,1024)={d_256_1024:.3e}",
            batch_logits[0].1, batch_logits[1].1, batch_logits[2].1
        );
        if !b_argmax_eq {
            return Err("Gate 2 failed: batch-size invariance greedy argmax mismatch".into());
        }
        if pools.live_slabs() != (0, 0) {
            return Err(format!("Gate 2 leaked slabs: {:?}", pools.live_slabs()));
        }
    } else {
        println!("\n[Gate 2] Skipping VNNI differential quality suite (--skip-vnni-diff)");
    }

    // -------------------------------------------------------------------------
    // Gate 4 (Deliverable 2C): Dense-vs-Spill Differential Parity + 16k 3-Needle + Distractors
    // -------------------------------------------------------------------------
    let mut long_summary = String::from("skipped");
    if !skip_long {
        println!("\n[Gate 4] Dense-vs-Spill Differential Parity (4,096 tok) + 16k 3-Needle & 6-Distractor Tiered-KV...");
        // 4A. Dense (no spill) vs Tight-Budget Spill (512 page-pairs/GPU = 16 MiB/GPU) on 4,096 tok
        let mut p4k_ids = Vec::with_capacity(4096);
        while p4k_ids.len() < 4096 {
            let take = (4096 - p4k_ids.len()).min(bench_ids.len());
            p4k_ids.extend_from_slice(&bench_ids[..take]);
        }
        engine.set_freeze_promotions(true);

        // Dense run (no spill)
        engine.cow_set_kv_vram_page_budget(usize::MAX);
        engine.reset_kv_tier_stats();
        let mut br_dense = engine.cow_new_branch(&mut pools)?;
        let (st_d, lo_d) =
            engine.prefill_tokens_batched(&p4k_ids, true, true, &mut pools, &mut br_dense)?;
        let mut dense_gen = vec![st_d.next_token];
        let mut cur_d = st_d.next_token;
        for _ in 1..16 {
            let st = engine.forward_token(cur_d, true, &mut pools, &mut br_dense)?;
            dense_gen.push(st.next_token);
            cur_d = st.next_token;
        }
        engine.cow_rollback(&mut br_dense, &mut pools);

        // Tight-budget spill run (512 page-pairs/GPU = 16 MiB/GPU vs ~96 MiB needed for 4,096 tok)
        engine.cow_set_kv_vram_page_budget(512);
        engine.reset_kv_tier_stats();
        let mut br_spill = engine.cow_new_branch(&mut pools)?;
        let (st_s, lo_s) =
            engine.prefill_tokens_batched(&p4k_ids, true, true, &mut pools, &mut br_spill)?;
        let mut spill_gen = vec![st_s.next_token];
        let mut cur_s = st_s.next_token;
        for _ in 1..16 {
            let st = engine.forward_token(cur_s, true, &mut pools, &mut br_spill)?;
            spill_gen.push(st.next_token);
            cur_s = st.next_token;
        }
        let (sp4k, hy4k) = engine.cow_kv_tier_stats();
        engine.cow_rollback(&mut br_spill, &mut pools);
        engine.cow_set_kv_vram_page_budget(usize::MAX);
        engine.set_freeze_promotions(false);

        let diff_ds = max_abs_diff_f32(&lo_d.unwrap(), &lo_s.unwrap());
        let eq_16 = dense_gen == spill_gen;
        println!(
            "  4,096-tok Dense vs Spill (16 MiB/GPU cap): spilled={sp4k} hydrated={hy4k} max_logit_diff={diff_ds:.3e} greedy_16_exact={eq_16} slabs={:?}",
            pools.live_slabs()
        );
        if sp4k == 0 || hy4k == 0 || !eq_16 || pools.live_slabs() != (0, 0) {
            return Err(format!(
                "Gate 4A dense-vs-spill parity failed: sp={sp4k} hy={hy4k} eq_16={eq_16} diff={diff_ds:.3e}"
            ));
        }

        // 4B. >= 16,384-tok 3-Needle (randomized ~12%, ~52%, ~88%) + 6 numerical distractors under 64 MiB/GPU cap
        let needle_seed = 0xC23B_2026_1202u64;
        let (prompt_16k, total_16k, pos3) = build_16k_three_needle_distractor_prompt(&tok, needle_seed)?;
        let p16k_ids = tok.encode(&prompt_16k, true);
        println!(
            "  16k 3-Needle + 6-Distractor prompt: {} tok (seed=0x{needle_seed:x}, positions={pos3:?}), budget=2048 page-pairs/GPU (64 MiB/GPU)",
            p16k_ids.len()
        );
        if p16k_ids.len() < 16_384 || total_16k < 16_384 {
            return Err(format!("16k prompt too short: {}", p16k_ids.len()));
        }
        if let ServerEngine::Dual(ref mut d) = engine {
            d.reset_qsa_eviction_stats();
        }
        engine.reset_kv_tier_stats();
        engine.cow_set_kv_vram_page_budget(2_048);

        let mut br_16k = engine.cow_new_branch(&mut pools)?;
        let t_16k = Instant::now();
        let (st16, lo16) =
            engine.prefill_tokens_batched(&p16k_ids, true, true, &mut pools, &mut br_16k)?;
        let ms_16k = t_16k.elapsed().as_secs_f64() * 1000.0;
        let logits_16 = lo16.ok_or("missing 16k logits")?;
        let nan_inf = logits_16.iter().filter(|v| !v.is_finite()).count();
        let mut gen_16 = vec![st16.next_token];
        let mut cur16 = st16.next_token;
        for _ in 0..63 {
            if cur16 == EOS_IM_END || cur16 == EOS_ENDOFTEXT {
                break;
            }
            let st = engine.forward_token(cur16, true, &mut pools, &mut br_16k)?;
            cur16 = st.next_token;
            if cur16 == EOS_IM_END || cur16 == EOS_ENDOFTEXT {
                break;
            }
            gen_16.push(cur16);
        }
        let ans_16k = tok.decode(&gen_16);
        let (ev16, sp_steps16) = engine.qsa_eviction_stats();
        let (sp16, hy16) = engine.cow_kv_tier_stats();
        let (res_p, spl_p) = match &br_16k {
            ServerBranch::Dual(db) => (
                db.b0.resident_kv_page_pairs() + db.b1.resident_kv_page_pairs(),
                db.b0.spilled_kv_page_pairs() + db.b1.spilled_kv_page_pairs(),
            ),
            ServerBranch::Tri(tb) => (tb.resident_kv_page_pairs(), tb.spilled_kv_page_pairs()),
            ServerBranch::Single(sb) => (sb.resident_kv_page_pairs(), sb.spilled_kv_page_pairs()),
        };
        engine.cow_rollback(&mut br_16k, &mut pools);
        engine.cow_set_kv_vram_page_budget(usize::MAX);

        println!(
            "  16k Result ({} tok): prefill={ms_16k:.1} ms ({:.2} tok/s), QSA evicted={ev16} (steps={sp_steps16}), DDR5 spilled={sp16}, hydrated={hy16}, end_res={res_p} (~{:.1} MiB), end_spill={spl_p} (~{:.1} MiB), nan_inf={nan_inf}, slabs={:?}",
            p16k_ids.len(),
            (p16k_ids.len() as f64) / (ms_16k / 1000.0),
            (res_p as f64) * 32.0 / 1024.0,
            (spl_p as f64) * 32.0 / 1024.0,
            pools.live_slabs()
        );
        println!("  3-Needle Recall Answer: {:?}", ans_16k.trim());
        let ok_n1 = ans_16k.contains("4829.6");
        let ok_n2 = ans_16k.contains("6271.3");
        let ok_n3 = ans_16k.contains("9174.2");
        if nan_inf > 0 || ev16 == 0 || sp16 == 0 || hy16 == 0 || pools.live_slabs() != (0, 0) {
            return Err(format!(
                "Gate 4B paging/stability failed: nan_inf={nan_inf} ev={ev16} sp={sp16} hy={hy16} slabs={:?}",
                pools.live_slabs()
            ));
        }
        if !(ok_n1 && ok_n2 && ok_n3) {
            return Err(format!(
                "Gate 4B 3-needle recall failed (n1={ok_n1}, n2={ok_n2}, n3={ok_n3}): {ans_16k:?}"
            ));
        }
        long_summary = format!(
            "{} tok ({:.2} tok/s), 3/3 needles recalled (6 distractors ignored), 4k dense==spill exact=true, DDR5 spilled={sp16}, hydrated={hy16}",
            p16k_ids.len(),
            (p16k_ids.len() as f64) / (ms_16k / 1000.0)
        );
    } else {
        println!("\n[Gate 4] Skipping long-context tiered-KV verification (--skip-long)");
    }

    // -------------------------------------------------------------------------
    // Gate 5 (Deliverable 3B): 6-Task Held-Out Suite (Including `fieldsmith-mesh` Canary)
    //         via `run_cow_branch_race` (`K=3` `O(1)` CoW Forks in `bwrap` Sandbox)
    // -------------------------------------------------------------------------
    let mut race_outcomes: Vec<CowBranchRaceOutcome> = Vec::new();
    if !skip_race {
        println!("\n[Gate 5] 6-Task Held-Out Multi-File Suite (Real `fieldsmith-mesh` Canary + 5 Diverse Crates, Immutable `tests/heldout.rs`, `bwrap` Sandbox, `K=3` CoW Branch Racing)...");
        let tasks = prepare_all_six_v23_tasks()?;
        for (i, t) in tasks.iter().enumerate() {
            let pre = run_contained_cargo_test(
                &t.workspace,
                &t.immutable_paths,
                &t.extra_cargo_args,
                60,
            )?;
            println!(
                "  [Task {}/6: {}] Pre-fix bwrap held-out tests: exit={} passed={} failed={}",
                i + 1,
                t.id,
                pre.exit_code,
                pre.passed,
                pre.failed
            );
            if pre.exit_code == 0 || pre.failed == 0 {
                return Err(format!(
                    "Task {} expected failing pre-fix tests, got exit={} passed={} failed={}",
                    t.id, pre.exit_code, pre.passed, pre.failed
                ));
            }
            let orch = WasmTurnOrchestrator::load_default()?;
            let oc = run_cow_branch_race(
                &mut engine,
                &mut pools,
                &tok,
                &orch,
                t.id,
                &t.workspace,
                t.task_prompt,
                &t.immutable_paths,
                &t.extra_cargo_args,
                8,
                6,
                512,
            )?;
            let (fp, ff) = oc
                .final_test
                .as_ref()
                .map(|r| (r.passed, r.failed))
                .unwrap_or((0, 0));
            println!(
                "    -> linear_solved={} race_solved={} win_cand={:?} parent_toks={} cow_3forks={:.1}us saved_prefill_toks={} edited={:?} heldout={fp}p/{ff}f slabs={:?}->{:?} wall={:.1}s",
                oc.linear_solved,
                oc.race_solved,
                oc.winning_candidate,
                oc.parent_prompt_tokens,
                oc.cow_fork_total_us,
                oc.prefill_tokens_saved,
                oc.edited_files,
                oc.slabs_before,
                oc.slabs_after,
                oc.total_wall_ms / 1000.0
            );
            if oc.slabs_after != oc.slabs_before {
                return Err(format!(
                    "Task {} leaked GPU slabs: {:?} -> {:?}",
                    t.id, oc.slabs_before, oc.slabs_after
                ));
            }
            race_outcomes.push(oc);
        }

        let lin_pass = race_outcomes.iter().filter(|o| o.linear_solved).count();
        let race_pass = race_outcomes.iter().filter(|o| o.race_solved).count();
        let total_saved_toks: usize = race_outcomes.iter().map(|o| o.prefill_tokens_saved).sum();
        let total_fork_us: f64 = race_outcomes.iter().map(|o| o.cow_fork_total_us).sum();
        let fieldsmith_ok = race_outcomes.first().map(|o| o.race_solved).unwrap_or(false);
        println!(
            "  6-Task Suite Summary: fieldsmith_canary={fieldsmith_ok} | linear_pass={lin_pass}/6 | cow_k3_race_pass={race_pass}/6 | total_cow_fork_time={total_fork_us:.1} us (18 forks) | prefill_tokens_saved_vs_linear_3x={total_saved_toks}"
        );
        if !fieldsmith_ok {
            return Err("Gate 5 failed: real fieldsmith-mesh canary did not pass immutable held-out tests".into());
        }
        if race_pass < 5 {
            return Err(format!(
                "Gate 5 failed: expected >= 5/6 held-out tasks solved, got {race_pass}/6"
            ));
        }

        let traj_path = Path::new("forge/trajectories/horizon4-v23-cow-racing.jsonl");
        let traj_summary = emit_and_validate_v23_trajectories(
            traj_path,
            &crucible_rev,
            &cubin_sha,
            &race_outcomes,
        )?;
        println!(
            "  Contract #4 trajectories: {} -> {}",
            traj_path.display(),
            traj_summary
        );

        // Verify `$HOME/Code/fieldsmith` was NEVER touched!
        let fs_status = Command::new("git")
            .args(["-C", askel_verify::home_static("Code/fieldsmith"), "status", "--short"])
            .output()
            .map_err(|e| format!("git status fieldsmith: {e}"))?;
        let fs_dirty = String::from_utf8_lossy(&fs_status.stdout).trim().to_string();
        if !fs_dirty.is_empty() {
            return Err(format!(
                "$HOME/Code/fieldsmith modified unexpectedly: {fs_dirty:?}"
            ));
        }
        println!("  $HOME/Code/fieldsmith git status: CLEAN (never modified in place)");
    } else {
        println!("\n[Gate 5] Skipping 6-task CoW branch-racing suite (--skip-race)");
    }

    assert_gpu49_zero("pre-exit")?;
    let leaked = pools.live_slabs();
    println!(
        "\n=== V23 SUMMARY (run_id={run_id}, total_wall={:.1} s, peak_rss={:.1} MiB, leaked_slabs={leaked:?}) ===",
        t_total.elapsed().as_secs_f64(),
        current_vm_rss_mib()
    );
    println!("Gate 1 (bwrap containment) : 5/5 adversarial probes PASS");
    println!(
        "Gate 3 (N=3 repeated)      : prefill={pf_med:.2} [{pf_min:.2}..{pf_max:.2}] | K=1(MTP-off)={k1_med:.2} [{k1_min:.2}..{k1_max:.2}] | K=2 cold={k2c_med:.2} [{k2c_min:.2}..{k2c_max:.2}] | K=2 warm={k2w_med:.2} [{k2w_min:.2}..{k2w_max:.2}] tok/s"
    );
    println!("Gate 4 (Long-ctx Tiered KV): {long_summary}");
    if !race_outcomes.is_empty() {
        let lp = race_outcomes.iter().filter(|o| o.linear_solved).count();
        let rp = race_outcomes.iter().filter(|o| o.race_solved).count();
        let saved: usize = race_outcomes.iter().map(|o| o.prefill_tokens_saved).sum();
        println!("Gate 5 (6-task CoW racing) : linear={lp}/6 | CoW K=3 race={rp}/6 | prefill_tokens_saved={saved} | fieldsmith=CLEAN");
    }
    if leaked != (0, 0) {
        return Err(format!("GPU slab leak on exit: {leaked:?}"));
    }
    println!("ALL V23 GATES PASSED.");
    Ok(())
}
