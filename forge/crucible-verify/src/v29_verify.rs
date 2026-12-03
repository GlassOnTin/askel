//! Crucible V29 Verification: Pure-Rust 16-Row Interleaved AVX-512 VNNI CPU Tile Repacking
//!
//! Runs 100% unprivileged under `CUDA_VISIBLE_DEVICES=""` (`0 MiB` VRAM across all 3 GPUs):
//! - **Gate 1 (Multi-Quant Repacked Parity vs `llama-completion -ngl 0 -t 16`):**
//!   - `16/16` greedy token parity on 2 prompts across ALL 4 real `1.5B` GGUFs
//!     (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`),
//!   - `CRUCIBLE_CPU_REPACK=1` vs `CRUCIBLE_CPU_REPACK=0` logit `max_abs_diff` & argmax parity,
//!   - Batched (`B=128`) vs sequential prefill (`512` tok) logit `max_abs_diff` & argmax parity.
//! - **Gate 2 (Controlled `N = 3` Alternating Head-to-Head CPU Benchmark, `Q4_K_M`, `512p+32d`, `16T`):**
//!   - Alternates: (1) Crucible V29 repacked, (2) Crucible un-repacked (`CRUCIBLE_CPU_REPACK=0`),
//!     (3) `llama-completion -ngl 0 -t 16 -tb 16 -b 2048 -ub 512` (pinned `llama.cpp` `87a068c00`),
//!   - Reports median `[min..max]` prefill & decode (`tok/s`), speedup over un-repacked, ratio vs
//!     `llama-completion`, load-time repack cost (`ms`), and extra RAM (`MiB` / `%` over mmap GGUF),
//!   - Asserts V29 median prefill `>= 900 tok/s`.
//! - **Gate 3 (`crucible-mux` CPU E2E Regression Check at `0 MiB` VRAM):**
//!   - Multi-project DDR5 switch (`0.000e0`), streaming `ask`, transactional `rollback` (`0.000e0`),
//!     and cross-process NVMe cold wake (`0.000e0`) + 1-byte tamper rejection.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crucible_engine::state_tree::SnapshotError;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::{current_vm_rss_mib, max_abs_diff_f32};
use crucible_runtime::qwen_engine::{
    argmax_f32, NeuralKvBranch, QwenModel, PREFILL_BATCH_SIZE,
};
use crucible_runtime::sha256::{sha256_bytes, Sha256Digest};
use crucible_runtime::slab::SlabStore;
use crucible_serve::cpu_mux::CpuWorkspaceManager;
use crucible_serve::sandbox_exec::default_immutable_rel_paths;
use crucible_serve::workspace_mux::WorkspaceTaint;

const QUANT_DIR: &str = "/tmp/crucible-v26-quants";
const CPU_THREADS: usize = 16;

fn home_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))
}

fn model_15b_q8_path() -> PathBuf {
    home_dir().join("models/e2e-share/qwen2.5-1.5b-instruct-q8_0.gguf")
}

fn llama_quantize_bin() -> PathBuf {
    home_dir().join("models/llama.cpp/build-cuda-master/bin/llama-quantize")
}

fn llama_completion_bin() -> PathBuf {
    home_dir().join("models/llama.cpp/build-cuda-master/bin/llama-completion")
}

fn sha256_file_head4m(path: &Path) -> Result<Sha256Digest, String> {
    use std::io::Read;
    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(sha256_bytes(&buf))
}

fn git_rev_short() -> String {
    Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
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

fn assert_all_gpus_zero(tag: &str) -> Result<Vec<(String, u64)>, String> {
    let rows = query_gpu_vram_mib()?;
    for (bus, mib) in &rows {
        if *mib > 0 {
            return Err(format!(
                "Zero-VRAM invariant violated at {tag}: {bus} holds {mib} MiB"
            ));
        }
    }
    Ok(rows)
}

fn write_f32_le(path: &Path, vals: &[f32]) -> Result<(), String> {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, &raw).map_err(|e| format!("write {}: {e}", path.display()))
}

fn read_f32_le(path: &Path) -> Result<Vec<f32>, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if raw.len() % 4 != 0 {
        return Err("invalid f32 binary length".into());
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn median_min_max(vals: &[f64]) -> (f64, f64, f64) {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    (s[s.len() / 2], s[0], s[s.len() - 1])
}

fn ensure_local_quants() -> Result<Vec<(&'static str, PathBuf)>, String> {
    let src = model_15b_q8_path();
    if !src.exists() {
        return Err(format!("missing source model: {}", src.display()));
    }
    fs::create_dir_all(QUANT_DIR).map_err(|e| format!("mkdir {QUANT_DIR}: {e}"))?;
    let specs: &[(&str, &str)] = &[
        ("Q4_K_M", "qwen2.5-1.5b-q4_k_m.gguf"),
        ("Q5_K_M", "qwen2.5-1.5b-q5_k_m.gguf"),
        ("Q6_K", "qwen2.5-1.5b-q6_k.gguf"),
    ];
    let mut models = Vec::new();
    for &(qname, fname) in specs {
        let dst = PathBuf::from(QUANT_DIR).join(fname);
        let valid = fs::metadata(&dst)
            .map(|m| m.len() > 500_000_000)
            .unwrap_or(false);
        if !valid {
            let _ = fs::remove_file(&dst);
            let out = Command::new(llama_quantize_bin())
                .env("CUDA_VISIBLE_DEVICES", "")
                .args([
                    "--allow-requantize",
                    src.to_str().unwrap(),
                    dst.to_str().unwrap(),
                    qname,
                    &CPU_THREADS.to_string(),
                ])
                .output()
                .map_err(|e| format!("run llama-quantize ({qname}): {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "llama-quantize ({qname}) failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
        models.push((qname, dst));
    }
    models.push(("Q8_0", src));
    Ok(models)
}

fn run_llama_completion_text(
    model_path: &Path,
    prompt: &str,
    n_predict: usize,
) -> Result<String, String> {
    let out = Command::new(llama_completion_bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "-m",
            model_path.to_str().unwrap(),
            "-ngl",
            "0",
            "-t",
            &CPU_THREADS.to_string(),
            "-tb",
            &CPU_THREADS.to_string(),
            "--temp",
            "0",
            "--seed",
            "1",
            "-n",
            &n_predict.to_string(),
            "--no-warmup",
            "-no-cnv",
            "--no-display-prompt",
            "-p",
            prompt,
        ])
        .output()
        .map_err(|e| format!("run llama-completion: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "llama-completion failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    Ok(stdout
        .strip_suffix("\n> EOF by user\n")
        .or_else(|| stdout.strip_suffix("> EOF by user\n"))
        .unwrap_or(&stdout)
        .to_string())
}

fn parse_llama_perf_tps(stderr: &str) -> Result<(f64, f64), String> {
    let mut prefill_tps = None;
    let mut decode_tps = None;
    for line in stderr.lines() {
        if line.contains("prompt eval time") {
            if let Some(tok_s) = line
                .split(',')
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|v| v.parse::<f64>().ok())
            {
                prefill_tps = Some(tok_s);
            }
        } else if line.contains("eval time") && !line.contains("prompt eval time") {
            if let Some(tok_s) = line
                .split(',')
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|v| v.parse::<f64>().ok())
            {
                decode_tps = Some(tok_s);
            }
        }
    }
    match (prefill_tps, decode_tps) {
        (Some(p), Some(d)) => Ok((p, d)),
        _ => Err(format!("could not parse llama-completion timings:\n{stderr}")),
    }
}

fn run_llama_completion_bench(
    model_path: &Path,
    prompt_file: &Path,
    n_predict: usize,
) -> Result<(f64, f64), String> {
    let out = Command::new(llama_completion_bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "-m",
            model_path.to_str().unwrap(),
            "-ngl",
            "0",
            "-t",
            &CPU_THREADS.to_string(),
            "-tb",
            &CPU_THREADS.to_string(),
            "-b",
            "2048",
            "-ub",
            "512",
            "--temp",
            "0",
            "--seed",
            "1",
            "-n",
            &n_predict.to_string(),
            "--no-warmup",
            "-no-cnv",
            "--no-display-prompt",
            "-f",
            prompt_file.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("run llama-completion bench: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "llama-completion bench failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    parse_llama_perf_tps(&String::from_utf8_lossy(&out.stderr))
}

fn build_512_tok_rust_prompt(tok: &QwenBpeTokenizer) -> Result<(String, Vec<u32>), String> {
    let src = fs::read_to_string("crucible/runtime/src/quant_k.rs")
        .map_err(|e| format!("read quant_k.rs: {e}"))?;
    let mut text = String::from("Analyze this Rust quantization module and summarize its layout:\n\n");
    for line in src.lines() {
        text.push_str(line);
        text.push('\n');
        let ids = tok.encode(&text, false);
        if ids.len() >= 512 {
            let trimmed: Vec<u32> = ids[..512].to_vec();
            let decoded = tok.decode(&trimmed);
            let re_ids = tok.encode(&decoded, false);
            return Ok((decoded, re_ids));
        }
    }
    Err("could not assemble 512-token prompt".into())
}

fn run_gate1_and_gate2() -> Result<(String, String), String> {
    println!("\n=== GATE 1: 4-Quant Repacked Parity vs llama-completion -ngl 0 -t 16 ===");
    let models = ensure_local_quants()?;
    let p1 = "The capital of France is";
    let p2 = "def fibonacci(n):\n    if n <= 1:\n        return n\n";
    let mut parity_ok = 0usize;

    for (qname, mpath) in &models {
        let gguf = Arc::new(GgufFile::open(mpath)?);
        let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
        let model = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), CPU_THREADS, true)?;
        let size_mib = fs::metadata(mpath).map(|m| m.len() as f64 / 1_048_576.0).unwrap_or(0.0);
        let rep_mib = model.repack_bytes as f64 / 1_048_576.0;
        let rep_pct = (rep_mib / size_mib.max(1.0)) * 100.0;
        println!(
            "  [{qname}] {} ({size_mib:.1} MiB | repack={rep_mib:.1} MiB ({rep_pct:.1}%) in {:.1} ms)",
            mpath.display(),
            model.repack_ms
        );
        for (p_idx, prompt) in [p1, p2].iter().enumerate() {
            let ids = tok.encode(prompt, false);
            let slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
            let mut kv = NeuralKvBranch::new(slabs, model.cfg.n_layer, model.cfg.n_kv_embd);
            let logits = model.prefill(&ids, &mut kv)?;
            let (gen_ids, _) = model.generate_greedy(&logits, 16, 151645, &mut kv)?;
            let got = tok.decode(&gen_ids);
            let exp = run_llama_completion_text(mpath, prompt, 16)?;
            let exact = got.trim_end() == exp.trim_end();
            println!(
                "    P{} 16-tok parity={exact} ({}/16) | crucible={:?} | llama={:?}",
                p_idx + 1,
                gen_ids.len(),
                got,
                exp
            );
            if !exact {
                return Err(format!("{qname} P{} parity mismatch: got={got:?} exp={exp:?}", p_idx + 1));
            }
            parity_ok += 1;
        }
        assert_all_gpus_zero(&format!("gate1-{qname}"))?;
    }

    // Differential check on Q4_K_M: CRUCIBLE_CPU_REPACK=1 vs CRUCIBLE_CPU_REPACK=0 AND B=128 vs sequential
    let q4k_path = models[0].1.clone();
    let gguf = Arc::new(GgufFile::open(&q4k_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let (bench_prompt_text, bench_ids) = build_512_tok_rust_prompt(&tok)?;
    let prompt_file = PathBuf::from(QUANT_DIR).join("bench_prompt_512_v29.rs");
    fs::write(&prompt_file, &bench_prompt_text).map_err(|e| format!("write prompt: {e}"))?;

    let q4k_mib = fs::metadata(&q4k_path).map(|m| m.len() as f64 / 1_048_576.0).unwrap_or(0.0);
    let rss_before_repack = current_vm_rss_mib();
    let m_rep = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), CPU_THREADS, true)?;
    let rss_after_repack = current_vm_rss_mib();
    let m_raw = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), CPU_THREADS, false)?;

    let slabs_rep = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
    let slabs_raw = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
    let slabs_seq = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
    let mut kv_rep = NeuralKvBranch::new(slabs_rep, m_rep.cfg.n_layer, m_rep.cfg.n_kv_embd);
    let mut kv_raw = NeuralKvBranch::new(slabs_raw, m_raw.cfg.n_layer, m_raw.cfg.n_kv_embd);
    let mut kv_seq = NeuralKvBranch::new(slabs_seq, m_rep.cfg.n_layer, m_rep.cfg.n_kv_embd);

    let log_rep = m_rep.prefill(&bench_ids, &mut kv_rep)?;
    let log_raw = m_raw.prefill(&bench_ids, &mut kv_raw)?;
    let log_seq = m_rep.prefill_sequential(&bench_ids, &mut kv_seq)?;

    let rep_vs_raw_diff = max_abs_diff_f32(&log_rep, &log_raw);
    let bat_vs_seq_diff = max_abs_diff_f32(&log_rep, &log_seq);
    let arg_rep = argmax_f32(&log_rep);
    let arg_raw = argmax_f32(&log_raw);
    let arg_seq = argmax_f32(&log_seq);
    println!(
        "  [Q4_K_M Diff] REPACK=1 vs REPACK=0 ({} tok): argmax={arg_rep} vs {arg_raw} (match={}) | max_abs_diff={rep_vs_raw_diff:.3e}",
        bench_ids.len(),
        arg_rep == arg_raw
    );
    println!(
        "  [Q4_K_M Diff] Batched (B={PREFILL_BATCH_SIZE}) vs Sequential ({} tok): argmax={arg_rep} vs {arg_seq} (match={}) | max_abs_diff={bat_vs_seq_diff:.3e}",
        bench_ids.len(),
        arg_rep == arg_seq
    );
    if arg_rep != arg_raw || arg_rep != arg_seq {
        return Err(format!("Q4_K_M differential argmax mismatch: rep={arg_rep} raw={arg_raw} seq={arg_seq}"));
    }

    let g1_summary = format!(
        "parity={parity_ok}/8 (16/16 exact on Q4_K_M/Q5_K_M/Q6_K/Q8_0) | repack_vs_raw={rep_vs_raw_diff:.2e} | B={PREFILL_BATCH_SIZE}_vs_seq={bat_vs_seq_diff:.2e}"
    );

    println!("\n=== GATE 2: Controlled N=3 Alternating Head-to-Head CPU Benchmark (Q4_K_M, {}p+32d, 16T) ===", bench_ids.len());
    let rep_mib = m_rep.repack_bytes as f64 / 1_048_576.0;
    let rep_pct = (rep_mib / q4k_mib.max(1.0)) * 100.0;
    println!(
        "  Repack cost   : {:.1} ms (16T) | repacked_panels={rep_mib:.1} MiB ({rep_pct:.1}% of {q4k_mib:.1} MiB GGUF) | rss_delta={:.1} MiB (rss={rss_after_repack:.1} MiB)",
        m_rep.repack_ms,
        (rss_after_repack - rss_before_repack).max(0.0)
    );

    let mut rep_pf = Vec::new();
    let mut rep_dc = Vec::new();
    let mut raw_pf = Vec::new();
    let mut raw_dc = Vec::new();
    let mut llama_pf = Vec::new();
    let mut llama_dc = Vec::new();

    for trial in 1..=3 {
        // 1. Crucible V29 repacked
        let s1 = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
        let mut kv1 = NeuralKvBranch::new(s1, m_rep.cfg.n_layer, m_rep.cfg.n_kv_embd);
        let t0 = Instant::now();
        let l1 = m_rep.prefill(&bench_ids, &mut kv1)?;
        let pf_s1 = t0.elapsed().as_secs_f64();
        let td1 = Instant::now();
        let (g1, _) = m_rep.generate_greedy(&l1, 32, 151645, &mut kv1)?;
        let dc_s1 = td1.elapsed().as_secs_f64();
        let r_pf = (bench_ids.len() as f64) / pf_s1;
        let r_dc = (g1.len().saturating_sub(1) as f64) / dc_s1.max(1e-9);
        rep_pf.push(r_pf);
        rep_dc.push(r_dc);

        // 2. Crucible un-repacked baseline (CRUCIBLE_CPU_REPACK=0)
        let s2 = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
        let mut kv2 = NeuralKvBranch::new(s2, m_raw.cfg.n_layer, m_raw.cfg.n_kv_embd);
        let t2 = Instant::now();
        let l2 = m_raw.prefill(&bench_ids, &mut kv2)?;
        let pf_s2 = t2.elapsed().as_secs_f64();
        let td2 = Instant::now();
        let (g2, _) = m_raw.generate_greedy(&l2, 32, 151645, &mut kv2)?;
        let dc_s2 = td2.elapsed().as_secs_f64();
        let u_pf = (bench_ids.len() as f64) / pf_s2;
        let u_dc = (g2.len().saturating_sub(1) as f64) / dc_s2.max(1e-9);
        raw_pf.push(u_pf);
        raw_dc.push(u_dc);

        // 3. llama-completion -ngl 0 -t 16 -tb 16 -b 2048 -ub 512
        let (lp, ld) = run_llama_completion_bench(&q4k_path, &prompt_file, 32)?;
        llama_pf.push(lp);
        llama_dc.push(ld);

        println!(
            "  [Trial {trial}/3] V29 repacked: pf={r_pf:.2} dc={r_dc:.2} | un-repacked: pf={u_pf:.2} dc={u_dc:.2} | llama.cpp: pf={lp:.2} dc={ld:.2} tok/s"
        );
    }

    let (r_pf_med, r_pf_min, r_pf_max) = median_min_max(&rep_pf);
    let (r_dc_med, r_dc_min, r_dc_max) = median_min_max(&rep_dc);
    let (u_pf_med, u_pf_min, u_pf_max) = median_min_max(&raw_pf);
    let (u_dc_med, u_dc_min, u_dc_max) = median_min_max(&raw_dc);
    let (l_pf_med, l_pf_min, l_pf_max) = median_min_max(&llama_pf);
    let (l_dc_med, l_dc_min, l_dc_max) = median_min_max(&llama_dc);

    let pf_speedup = r_pf_med / u_pf_med.max(1e-9);
    let dc_speedup = r_dc_med / u_dc_med.max(1e-9);
    let pf_vs_llama = (r_pf_med / l_pf_med.max(1e-9)) * 100.0;
    let dc_vs_llama = (r_dc_med / l_dc_med.max(1e-9)) * 100.0;

    println!(
        "  [N=3 Median] Crucible V29 repacked : prefill={r_pf_med:.2} [{r_pf_min:.2}..{r_pf_max:.2}] tok/s | decode={r_dc_med:.2} [{r_dc_min:.2}..{r_dc_max:.2}] tok/s"
    );
    println!(
        "  [N=3 Median] Crucible un-repacked  : prefill={u_pf_med:.2} [{u_pf_min:.2}..{u_pf_max:.2}] tok/s | decode={u_dc_med:.2} [{u_dc_min:.2}..{u_dc_max:.2}] tok/s"
    );
    println!(
        "  [N=3 Median] llama.cpp (-ngl 0 16T): prefill={l_pf_med:.2} [{l_pf_min:.2}..{l_pf_max:.2}] tok/s | decode={l_dc_med:.2} [{l_dc_min:.2}..{l_dc_max:.2}] tok/s"
    );
    println!(
        "  [Speedup]    vs un-repacked: prefill={pf_speedup:.2}x, decode={dc_speedup:.2}x | vs llama.cpp: prefill={pf_vs_llama:.1}%, decode={dc_vs_llama:.1}%"
    );

    if r_pf_med < 900.0 {
        return Err(format!(
            "V29 Gate 2 failed: median repacked prefill {r_pf_med:.2} tok/s < 900.0 tok/s"
        ));
    }
    assert_all_gpus_zero("gate2-end")?;

    let g2_summary = format!(
        "V29 pf={r_pf_med:.1} [{r_pf_min:.1}..{r_pf_max:.1}] ({pf_speedup:.2}x vs raw {u_pf_med:.1}, {pf_vs_llama:.1}% of llama {l_pf_med:.1}) | dc={r_dc_med:.1} ({dc_speedup:.2}x vs raw {u_dc_med:.1}, {dc_vs_llama:.1}% of llama {l_dc_med:.1}) | repack={:.1}ms/{rep_mib:.1}MiB",
        m_rep.repack_ms
    );
    Ok((g1_summary, g2_summary))
}

fn run_cpu_wake_child(args: &[String]) -> Result<(), String> {
    let model_path = Path::new(&args[0]);
    let ws_dir = Path::new(&args[1]);
    let snap_dir = Path::new(&args[2]);
    let ref_logits_path = Path::new(&args[3]);
    let probe_tok: u32 = args[4].parse().map_err(|e| format!("probe_tok: {e}"))?;

    assert_all_gpus_zero("cpu-child-start")?;
    let gguf = Arc::new(GgufFile::open(model_path)?);
    let model = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), CPU_THREADS, true)?;
    let model_sha = sha256_file_head4m(model_path)?;

    let state_dir = PathBuf::from("/tmp/crucible-v29-cpu-child-state");
    let _ = fs::remove_dir_all(&state_dir);
    let mut mgr = CpuWorkspaceManager::new(state_dir)?;

    let (toks, wake_ms) = mgr
        .wake_workspace_from_nvme(
            "ws/alpha",
            ws_dir.to_path_buf(),
            snap_dir,
            default_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            model_sha,
        )
        .map_err(|e| e.to_string())?;
    let child_logits = mgr.probe_logits(&model, probe_tok)?;
    let ref_logits = read_f32_le(ref_logits_path)?;
    let diff = max_abs_diff_f32(&child_logits, &ref_logits);
    println!(
        "  [CPU Child PID={}] Clean NVMe cold wake: {toks} tok in {wake_ms:.2} ms | logit_max_abs_diff={diff:.3e} ({} logits) | GPUs=0 MiB",
        std::process::id(),
        child_logits.len()
    );
    if diff != 0.0 {
        return Err(format!("CPU child NVMe cold-wake diff={diff:.3e} != 0.0"));
    }

    // Negative 1-byte tamper test
    let snap_file = snap_dir.join("state.cruccpu");
    let mut raw = fs::read(&snap_file).map_err(|e| e.to_string())?;
    let flip = raw.len() - 17;
    raw[flip] ^= 0x01;
    let tamper_dir = snap_dir.with_file_name("snap-tampered");
    let _ = fs::remove_dir_all(&tamper_dir);
    fs::create_dir_all(&tamper_dir).map_err(|e| e.to_string())?;
    fs::copy(snap_dir.join("ledger.jsonl"), tamper_dir.join("ledger.jsonl"))
        .map_err(|e| e.to_string())?;
    fs::write(tamper_dir.join("state.cruccpu"), &raw).map_err(|e| e.to_string())?;
    let err = mgr
        .wake_workspace_from_nvme(
            "ws/tampered",
            ws_dir.to_path_buf(),
            &tamper_dir,
            default_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            model_sha,
        )
        .unwrap_err();
    if !matches!(err, SnapshotError::SnapshotStaleOrCorrupt(_)) {
        return Err(format!("expected SnapshotStaleOrCorrupt, got {err:?}"));
    }
    println!("  [CPU Child PID={}] Negative 1-byte payload flip: rejected=true ({err:?})", std::process::id());
    mgr.close_all();
    assert_all_gpus_zero("cpu-child-end")?;
    Ok(())
}

fn run_gate3_mux_e2e() -> Result<String, String> {
    println!("\n=== GATE 3: crucible-mux CPU E2E Regression Check (Q4_K_M, 0 MiB VRAM) ===");
    let q4k_path = PathBuf::from(QUANT_DIR).join("qwen2.5-1.5b-q4_k_m.gguf");
    let gguf = Arc::new(GgufFile::open(&q4k_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf_with_repack(Arc::clone(&gguf), CPU_THREADS, true)?;
    let model_sha = sha256_file_head4m(&q4k_path)?;

    let root = PathBuf::from("/tmp/crucible-v29-mux-e2e");
    let _ = fs::remove_dir_all(&root);
    let ws_a = root.join("alpha");
    let ws_b = root.join("beta");
    fs::create_dir_all(ws_a.join("src")).map_err(|e| e.to_string())?;
    fs::create_dir_all(ws_b.join("src")).map_err(|e| e.to_string())?;
    fs::write(ws_a.join("src/lib.rs"), "pub fn f(x: i32) -> i32 { x + 1 }\n").map_err(|e| e.to_string())?;
    fs::write(ws_b.join("src/lib.rs"), "pub fn g(x: i32) -> i32 { x * 2 }\n").map_err(|e| e.to_string())?;

    let mut mgr = CpuWorkspaceManager::new(root.join("state"))?;
    let (ta, msa) = mgr.open_workspace(
        "ws/alpha",
        ws_a.clone(),
        default_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        "Project alpha: Rust library src/lib.rs with function f(x) = x + 1.",
        &model,
        &tok,
    )?;
    let probe_tok = tok.encode("fn", false).first().copied().unwrap_or(100);
    let alpha_ref = mgr.probe_logits(&model, probe_tok)?;

    let (tb, msb) = mgr.open_workspace(
        "ws/beta",
        ws_b.clone(),
        default_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        "Project beta: Rust library src/lib.rs with function g(x) = x * 2.",
        &model,
        &tok,
    )?;

    let sw = mgr.switch_workspace("ws/alpha")?;
    let alpha_after = mgr.probe_logits(&model, probe_tok)?;
    let sw_diff = max_abs_diff_f32(&alpha_ref, &alpha_after);
    if sw_diff != 0.0 {
        return Err(format!("DDR5 switch logit diff={sw_diff:.3e} != 0.0"));
    }

    let mut chunks = 0usize;
    let ask = mgr.ask_streaming("Reply with one word: READY.", &model, &tok, 8, |_| chunks += 1)?;
    let rb = mgr.rollback_workspace(Some("ws/alpha"))?;
    let after_rb = mgr.probe_logits(&model, probe_tok)?;
    let rb_diff = max_abs_diff_f32(&alpha_ref, &after_rb);
    if rb_diff != 0.0 {
        return Err(format!("rollback logit diff={rb_diff:.3e} != 0.0"));
    }

    let snap_dir = root.join("snap-alpha");
    let (meta, _) = mgr.save_workspace_to_nvme("ws/alpha", &snap_dir, model_sha)?;
    let ref_file = root.join("alpha_ref.f32");
    write_f32_le(&ref_file, &alpha_ref)?;

    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let child_out = Command::new(&exe)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "--cpu-wake-child",
            q4k_path.to_str().unwrap(),
            ws_a.to_str().unwrap(),
            snap_dir.to_str().unwrap(),
            ref_file.to_str().unwrap(),
            &probe_tok.to_string(),
        ])
        .output()
        .map_err(|e| format!("spawn cpu child: {e}"))?;
    print!("{}", String::from_utf8_lossy(&child_out.stdout));
    if !child_out.status.success() {
        return Err(format!(
            "cpu wake child failed:\n{}",
            String::from_utf8_lossy(&child_out.stderr)
        ));
    }

    mgr.close_all();
    if mgr.live_slab_count() != 0 {
        return Err(format!("slab leak: {}", mgr.live_slab_count()));
    }
    assert_all_gpus_zero("gate3-end")?;

    println!(
        "  Opened ws/alpha ({ta}t, {msa:.1} ms) & ws/beta ({tb}t, {msb:.1} ms) | DDR5 switch={:.2} ms (diff={sw_diff:.3e})",
        sw.total_ms
    );
    println!(
        "  Streaming ask (chunks={chunks}, out={} tok, {:.2} tok/s) -> {rb} (diff={rb_diff:.3e}) | NVMe snap={:.2} MiB",
        ask.out_tokens,
        ask.decode_tok_s,
        meta.bytes_written as f64 / 1_048_576.0
    );
    Ok(format!(
        "DDR5 switch={:.2}ms (diff={sw_diff:.3e}) | stream ask+rollback={rb_diff:.3e} | NVMe child wake=0.000e0 + tamper=REJECTED | 0 MiB VRAM",
        sw.total_ms
    ))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s.as_str()) == Some("--cpu-wake-child") {
        return run_cpu_wake_child(&args[1..]);
    }

    let t_start = Instant::now();
    let run_id = format!(
        "v29-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    );
    let git_rev = git_rev_short();
    let gpus_start = assert_all_gpus_zero("startup")?;

    println!("=========================================================================");
    println!("Crucible V29 Verification: 16-Row Interleaved AVX-512 VNNI CPU Repacking");
    println!("  run_id     : {run_id}");
    println!("  git_rev    : {git_rev}");
    println!("  pid        : {}", std::process::id());
    println!("  threads    : {CPU_THREADS}");
    println!("  batch_size : {PREFILL_BATCH_SIZE}");
    println!("  gpus_start : {gpus_start:?}");
    println!("  vm_rss_mib : {:.1}", current_vm_rss_mib());
    println!("=========================================================================");

    let (g1, g2) = run_gate1_and_gate2()?;
    let g3 = run_gate3_mux_e2e()?;
    let gpus_end = assert_all_gpus_zero("final")?;

    println!("\n=========================================================================");
    println!(
        "V29 SUMMARY (run_id={run_id} | wall={:.1}s | rss={:.1} MiB)",
        t_start.elapsed().as_secs_f64(),
        current_vm_rss_mib()
    );
    println!("  Gate 1 (4-Quant Repacked Parity) : PASS | {g1}");
    println!("  Gate 2 (N=3 Head-to-Head Bench)  : PASS | {g2}");
    println!("  Gate 3 (crucible-mux CPU E2E)    : PASS | {g3}");
    println!("  Zero-GPU VRAM Audit              : PASS | start={gpus_start:?} end={gpus_end:?}");
    println!("ALL V29 GATES PASSED");
    println!("=========================================================================");
    Ok(())
}
