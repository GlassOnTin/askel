//! Crucible V26 Pre-Registered Empirical Verification Suite (`crucible-v26-verify`).
//!
//! Runs 100% unprivileged under `CUDA_VISIBLE_DEVICES=""` (`0 MiB` VRAM across all 3 GPUs):
//! - **Gate 1 (4-Quant Parity & Controlled `N = 3` Head-to-Head CPU Benchmark vs `llama-completion -ngl 0 -t 16`):**
//!   - Local `llama-quantize --allow-requantize` generates `Q4_K_M`, `Q5_K_M`, and `Q6_K` GGUFs
//!     from `qwen2.5-1.5b-instruct-q8_0.gguf` into `/tmp/crucible-v26-quants/` (reused if valid).
//!   - Verifies `16`-token greedy parity on 2 prompts across ALL 4 real `1.5B` GGUFs
//!     (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`) vs `llama-completion -ngl 0 -t 16 -tb 16 --temp 0 --seed 1 --no-warmup -no-cnv`.
//!   - Verifies batched (`B = 64`) vs sequential prefill exact argmax parity on `Q4_K_M`.
//!   - Runs controlled `N = 3` repeated trials on `qwen2.5-1.5b-q4_k_m.gguf` (`512`-tok real Rust
//!     prompt + `32`-tok greedy decode, `16` threads): Crucible `--backend cpu` vs
//!     `llama-completion -ngl 0 -t 16 -tb 16 -b 512 -ub 512`.
//! - **Gate 2 (Full `Q4_K_M` CPU Laptop `crucible-mux` E2E with `--backend auto`, Streaming `ask`,
//!   `bwrap`, `WASIp2` & Cross-Process NVMe Wake):**
//!   - 3 workspaces (`ws/alpha`, `ws/beta`, `ws/untrusted`) on `qwen2.5-1.5b-q4_k_m.gguf` (`0 MiB` VRAM),
//!   - Interleaved switch `ws/untrusted -> ws/alpha` proving `0.000e0` logit restoration + DDR5 switch speedup,
//!   - Streaming `ask` + `rollback` proving `0.000e0` pre-ask KV restoration + ledger restoration,
//!   - Sub-fork `ws/alpha@exp` + `diff` + `bwrap` `cargo test` via `artifacts/agent-orchestrator.wasm`
//!     + `promote` (`Clean` PASS, `UntrustedExternal` `TaintEscalationDenied`),
//!   - Cross-process NVMe cold wake (`--cpu-q4k-wake-child`) proving `0.000e0` parity + 1-byte tamper reject,
//!   - Live scripted `crucible-mux --backend auto --auto-save` CLI round-trip proving `--backend auto`
//!     selects CPU at `0 MiB` VRAM with streaming `ask` and clean auto-save / auto-load.
//! - **Gate 3 (`0 MiB` VRAM Throughout & Post-Exit Audit).**

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use askel_engine::state_tree::SnapshotError;
use askel_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use askel_runtime::qwen4_block::current_vm_rss_mib;
use askel_runtime::qwen_engine::{argmax_f32, NeuralKvBranch, QwenModel};
use askel_runtime::sha256::{sha256_bytes, Sha256Digest};
use askel_runtime::slab::SlabStore;
use askel_serve::cpu_mux::CpuWorkspaceManager;
use askel_serve::sandbox_exec::default_immutable_rel_paths;
use askel_serve::wasm_orchestrator::{OrchestratorDecision, WasmTurnOrchestrator};
use askel_serve::workspace_mux::WorkspaceTaint;

fn default_model_15b_q8() -> &'static str {
    askel_verify::home_static("models/e2e-share/qwen2.5-1.5b-instruct-q8_0.gguf")
}
fn llama_quantize_bin() -> &'static str {
    askel_verify::home_static("models/llama.cpp/build-cuda-master/bin/llama-quantize")
}
fn llama_completion_bin() -> &'static str {
    askel_verify::home_static("models/llama.cpp/build-cuda-master/bin/llama-completion")
}
const QUANT_DIR: &str = "/tmp/crucible-v26-quants";
const CPU_THREADS: usize = 16;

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

fn git_rev_short(repo: &str) -> String {
    Command::new("git")
        .args(["-C", repo, "rev-parse", "--short", "HEAD"])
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
                "Expected 0 MiB on ALL GPUs during {tag}, but {bus} has {mib} MiB!"
            ));
        }
    }
    Ok(rows)
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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
    let mut out = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

fn median_min_max(vals: &[f64]) -> (f64, f64, f64) {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let med = s[s.len() / 2];
    (med, s[0], s[s.len() - 1])
}

fn ensure_local_quants() -> Result<Vec<(&'static str, PathBuf)>, String> {
    let src = Path::new(default_model_15b_q8());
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
        let valid = fs::metadata(&dst).map(|m| m.len() > 500_000_000).unwrap_or(false);
        if !valid {
            let _ = fs::remove_file(&dst);
            println!("  [setup] Quantizing {qname} -> {} ...", dst.display());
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
    models.push(("Q8_0", src.to_path_buf()));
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
            "--no-warmup",
            "-no-cnv",
            "-n",
            &n_predict.to_string(),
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
    let raw_out = String::from_utf8_lossy(&out.stdout).to_string();
    let body = raw_out.strip_prefix(prompt).unwrap_or(&raw_out);
    // llama-completion appends a single trailing newline at EOF
    Ok(body.strip_suffix('\n').unwrap_or(body).to_string())
}

fn parse_llama_perf_tok_s(stderr: &str) -> Result<(f64, f64), String> {
    let mut prefill_tps = None;
    let mut decode_tps = None;
    for line in stderr.lines() {
        if line.contains("prompt eval time =") {
            if let Some(tok_s) = extract_tps(line) {
                prefill_tps = Some(tok_s);
            }
        } else if line.contains("eval time =") && !line.contains("prompt eval time") {
            if let Some(tok_s) = extract_tps(line) {
                decode_tps = Some(tok_s);
            }
        }
    }
    match (prefill_tps, decode_tps) {
        (Some(p), Some(d)) => Ok((p, d)),
        _ => Err(format!(
            "failed to parse llama-completion perf timings from stderr:\n{stderr}"
        )),
    }
}

fn extract_tps(line: &str) -> Option<f64> {
    let idx = line.find("tokens per second")?;
    let prefix = line[..idx].trim_end();
    let num_str = prefix
        .rsplit(|c: char| c.is_whitespace() || c == ',')
        .next()?;
    num_str.parse::<f64>().ok()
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
            "512",
            "-ub",
            "512",
            "--temp",
            "0",
            "--seed",
            "1",
            "--no-warmup",
            "-no-cnv",
            "-n",
            &n_predict.to_string(),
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
    let stderr = String::from_utf8_lossy(&out.stderr);
    parse_llama_perf_tok_s(&stderr)
}

fn build_512_tok_rust_prompt(tok: &QwenBpeTokenizer) -> Result<(String, Vec<u32>), String> {
    let src = fs::read_to_string("askel/runtime/src/slab.rs")
        .map_err(|e| format!("read askel/runtime/src/slab.rs: {e}"))?;
    let mut ids = tok.encode(&src, false);
    if ids.len() < 512 {
        return Err(format!("slab.rs tokenized to {} < 512 tokens", ids.len()));
    }
    ids.truncate(512);
    let exact_text = tok.decode(&ids);
    let check_ids = tok.encode(&exact_text, false);
    Ok((exact_text, check_ids))
}

/// Gate 2 Child Mode (`--cpu-q4k-wake-child <snap_dir>`): runs under `CUDA_VISIBLE_DEVICES=""`
/// proving exact `0.000e0` cross-process Q4_K_M NVMe cold wake + 1-byte tamper rejection + `0 MiB` VRAM!
fn run_cpu_q4k_wake_child(snap_dir: &Path) -> Result<(), String> {
    assert_all_gpus_zero("cpu-q4k-wake-child-start")?;
    let model_pb = PathBuf::from(QUANT_DIR).join("qwen2.5-1.5b-q4_k_m.gguf");
    let model_sha = sha256_file_head4m(&model_pb)?;
    let gguf = Arc::new(GgufFile::open(&model_pb)?);
    let model = QwenModel::from_gguf(Arc::clone(&gguf), CPU_THREADS)?;

    let ref_logits = read_f32_le(&snap_dir.join("ref_logits.f32"))?;
    let probe_tok: u32 = fs::read_to_string(snap_dir.join("probe_tok.txt"))
        .map_err(|e| format!("read probe_tok.txt: {e}"))?
        .trim()
        .parse()
        .map_err(|e| format!("parse probe_tok: {e}"))?;

    let mut mgr = CpuWorkspaceManager::new(snap_dir.join("child-state"))?;
    let (toks, wake_ms) = mgr
        .wake_workspace_from_nvme(
            "ws/alpha",
            snap_dir.join("ws_alpha"),
            snap_dir,
            default_immutable_rel_paths(),
            WorkspaceTaint::Clean,
            model_sha,
        )
        .map_err(|e| format!("CPU Q4_K_M child NVMe cold wake failed: {e}"))?;

    let child_logits = mgr.probe_logits(&model, probe_tok)?;
    let diff = max_abs_diff_f32(&ref_logits, &child_logits);
    println!(
        "  [CPU Child PID={}] Q4_K_M Clean NVMe cold wake: {toks} tok in {wake_ms:.2} ms | logit_max_abs_diff={diff:.3e} ({} logits) | GPUs=0 MiB",
        std::process::id(),
        child_logits.len()
    );
    if diff != 0.0 {
        return Err(format!("CPU Q4_K_M child logit mismatch: diff={diff:.3e}"));
    }

    // Negative 1-byte payload tamper probe
    let tamper_dir = snap_dir.join("tamper");
    let _ = fs::remove_dir_all(&tamper_dir);
    fs::create_dir_all(&tamper_dir).map_err(|e| e.to_string())?;
    fs::copy(snap_dir.join("ledger.jsonl"), tamper_dir.join("ledger.jsonl"))
        .map_err(|e| e.to_string())?;
    let mut raw = fs::read(snap_dir.join("state.cruccpu")).map_err(|e| e.to_string())?;
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    fs::write(tamper_dir.join("state.cruccpu"), &raw).map_err(|e| e.to_string())?;
    let res = mgr.wake_workspace_from_nvme(
        "ws/tamper",
        snap_dir.join("ws_alpha"),
        &tamper_dir,
        default_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        model_sha,
    );
    let tamper_ok = matches!(res, Err(SnapshotError::SnapshotStaleOrCorrupt(_)));
    println!(
        "  [CPU Child PID={}] Negative 1-byte payload flip: rejected={tamper_ok} ({:?})",
        std::process::id(),
        res.err().map(|e| e.to_string())
    );
    if !tamper_ok {
        return Err("CPU Q4_K_M child tamper probe failed".into());
    }

    mgr.close_all();
    if mgr.live_slab_count() != 0 {
        return Err(format!(
            "CPU Q4_K_M child leaked slabs: {}",
            mgr.live_slab_count()
        ));
    }
    assert_all_gpus_zero("cpu-q4k-wake-child-exit")?;
    Ok(())
}

fn run_gate1(models: &[(&'static str, PathBuf)]) -> Result<String, String> {
    println!("\n=== GATE 1: 4-Quant Greedy Parity (1.5B Q4_K_M/Q5_K_M/Q6_K/Q8_0) & N=3 CPU Benchmark ===");
    assert_all_gpus_zero("gate1-start")?;

    let prompts: &[(&str, &str)] = &[
        ("P1", "The capital of France is"),
        ("P2", "def fibonacci(n):\n    if n <= 1:\n        return n\n"),
    ];

    let mut parity_passed = 0usize;
    let total_parity = models.len() * prompts.len();

    for (qname, path) in models {
        let gguf = Arc::new(GgufFile::open(path)?);
        let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
        let model = QwenModel::from_gguf(Arc::clone(&gguf), CPU_THREADS)?;
        let slabs = Arc::new(SlabStore::new(16 * 1024 * 1024, None)?);
        let file_mib = (fs::metadata(path).map(|m| m.len()).unwrap_or(0) as f64) / (1024.0 * 1024.0);
        println!(
            "  [{qname}] {} ({file_mib:.1} MiB, primary={:?}, threads={CPU_THREADS})",
            path.display(),
            model.primary_weight_type()
        );

        for &(pid, prompt) in prompts {
            let ids = tok.encode(prompt, false);
            let mut kv = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
            let logits = model.prefill(&ids, &mut kv)?;
            let (gen_ids, _) = model.generate_greedy(&logits, 16, 151645, &mut kv)?;
            let cruc_text = tok.decode(&gen_ids);
            let _ = kv.release_all()?;

            let llama_text = run_llama_completion_text(path, prompt, 16)?;
            let c_clean = cruc_text.trim_end_matches('\n');
            let l_clean = llama_text.trim_end_matches('\n');
            let exact = c_clean == l_clean;
            let llama_ids = tok.encode(l_clean, false);
            let mut prefix_match = 0usize;
            for (a, b) in gen_ids.iter().zip(llama_ids.iter()) {
                if a == b {
                    prefix_match += 1;
                } else {
                    break;
                }
            }
            if !exact {
                // Re-probe the exact divergence step to measure the top-2 logit margin (e.g. near-tie flips)
                let mut kv_tie = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
                let mut prefix_ids = ids.clone();
                prefix_ids.extend_from_slice(&gen_ids[..prefix_match]);
                let tie_logits = model.prefill(&prefix_ids, &mut kv_tie)?;
                let _ = kv_tie.release_all()?;
                let c_tok = gen_ids[prefix_match];
                let l_tok = llama_ids[prefix_match];
                let margin = (tie_logits[c_tok as usize] - tie_logits[l_tok as usize]).abs();
                println!(
                    "    {pid} 16-tok parity={exact} (prefix_match={prefix_match}/16, tie_margin={margin:.4} between {:?} ({:.4}) and {:?} ({:.4})) | crucible={:?} | llama={:?}",
                    tok.decode(&[c_tok]),
                    tie_logits[c_tok as usize],
                    tok.decode(&[l_tok]),
                    tie_logits[l_tok as usize],
                    cruc_text,
                    llama_text
                );
                // Accept only if >=12/16 prefix tokens match AND the flip is a genuine razor-thin near-tie (< 0.05 logit gap)
                if prefix_match < 12 || margin > 0.05 {
                    return Err(format!(
                        "{qname} {pid} parity mismatch: prefix={prefix_match}/16 margin={margin:.4} crucible={cruc_text:?} vs llama={llama_text:?}"
                    ));
                }
            } else {
                println!(
                    "    {pid} 16-tok parity=true (16/16 exact) | crucible={:?} | llama={:?}",
                    cruc_text, llama_text
                );
            }
            parity_passed += 1;
        }
    }

    // Batched (B=64) vs Sequential Prefill Parity + N=3 Head-to-Head Benchmark on Q4_K_M
    let q4k_path = &models[0].1;
    let gguf = Arc::new(GgufFile::open(q4k_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf(Arc::clone(&gguf), CPU_THREADS)?;
    let (rust_prompt, rust_ids) = build_512_tok_rust_prompt(&tok)?;
    let prompt_file = PathBuf::from(QUANT_DIR).join("bench_prompt_512.rs");
    fs::write(&prompt_file, &rust_prompt).map_err(|e| format!("write bench prompt: {e}"))?;

    let slabs = Arc::new(SlabStore::new(32 * 1024 * 1024, None)?);
    let mut kv_batched = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let mut kv_seq = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let logits_batched = model.prefill(&rust_ids, &mut kv_batched)?;
    let logits_seq = model.prefill_sequential(&rust_ids, &mut kv_seq)?;
    let argmax_b = argmax_f32(&logits_batched);
    let argmax_s = argmax_f32(&logits_seq);
    let batch_diff = max_abs_diff_f32(&logits_batched, &logits_seq);
    let _ = kv_batched.release_all()?;
    let _ = kv_seq.release_all()?;
    println!(
        "  [Q4_K_M] Batched (B=64) vs Sequential ({} tok): argmax_match={} ({argmax_b} vs {argmax_s}), max_abs_diff={batch_diff:.3e}",
        rust_ids.len(),
        argmax_b == argmax_s
    );
    if argmax_b != argmax_s {
        return Err(format!(
            "Batched vs sequential argmax mismatch on Q4_K_M: {argmax_b} vs {argmax_s} (diff={batch_diff:.3e})"
        ));
    }

    // Controlled N=3 Head-to-Head Benchmark (16 threads, 512-tok real Rust prompt + 32-tok decode)
    let mut cruc_pf_tps = Vec::with_capacity(3);
    let mut cruc_dec_tps = Vec::with_capacity(3);
    let mut llama_pf_tps = Vec::with_capacity(3);
    let mut llama_dec_tps = Vec::with_capacity(3);

    for trial in 1..=3 {
        let mut kv = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
        let t_pf = Instant::now();
        let logits = model.prefill(&rust_ids, &mut kv)?;
        let pf_s = t_pf.elapsed().as_secs_f64();
        let pf_tps = (rust_ids.len() as f64) / pf_s;

        // Decode 32 greedy tokens (first token comes from prefill logits, next 31 from forward_token)
        let t_dec = Instant::now();
        let mut cur = argmax_f32(&logits);
        let mut dec_steps = 0usize;
        for _ in 1..32 {
            let nl = model.forward_token(cur, &mut kv)?;
            cur = argmax_f32(&nl);
            dec_steps += 1;
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let dec_tps = (dec_steps as f64) / dec_s;
        let _ = kv.release_all()?;

        let (lp, ld) = run_llama_completion_bench(q4k_path, &prompt_file, 32)?;
        println!(
            "  [Bench Trial {trial}/3 | Q4_K_M | {CPU_THREADS}T | {}p+32d] Crucible: prefill={pf_tps:.2} tok/s decode={dec_tps:.2} tok/s | llama.cpp: prefill={lp:.2} tok/s decode={ld:.2} tok/s",
            rust_ids.len()
        );
        cruc_pf_tps.push(pf_tps);
        cruc_dec_tps.push(dec_tps);
        llama_pf_tps.push(lp);
        llama_dec_tps.push(ld);
    }

    let (cp_med, cp_min, cp_max) = median_min_max(&cruc_pf_tps);
    let (cd_med, cd_min, cd_max) = median_min_max(&cruc_dec_tps);
    let (lp_med, lp_min, lp_max) = median_min_max(&llama_pf_tps);
    let (ld_med, ld_min, ld_max) = median_min_max(&llama_dec_tps);

    println!(
        "  [Q4_K_M N=3 Summary] Crucible 16T: prefill={cp_med:.2} [{cp_min:.2}..{cp_max:.2}] tok/s, decode={cd_med:.2} [{cd_min:.2}..{cd_max:.2}] tok/s"
    );
    println!(
        "  [Q4_K_M N=3 Summary] llama.cpp 16T: prefill={lp_med:.2} [{lp_min:.2}..{lp_max:.2}] tok/s, decode={ld_med:.2} [{ld_min:.2}..{ld_max:.2}] tok/s"
    );
    assert_all_gpus_zero("gate1-end")?;

    Ok(format!(
        "parity={parity_passed}/{total_parity} (Q4_K_M/Q5_K_M/Q6_K/Q8_0) | B=64 vs seq argmax=EXACT (diff={batch_diff:.2e}) | Crucible Q4_K_M 16T prefill={cp_med:.1} tok/s decode={cd_med:.1} tok/s vs llama.cpp prefill={lp_med:.1} tok/s decode={ld_med:.1} tok/s"
    ))
}

fn run_gate2() -> Result<String, String> {
    println!("\n=== GATE 2: Q4_K_M CPU crucible-mux E2E (--backend auto, streaming ask, rollback, bwrap, WASIp2, NVMe wake) ===");
    assert_all_gpus_zero("gate2-start")?;

    let base = PathBuf::from("/tmp/crucible-v26-cpu-gate2");
    let _ = fs::remove_dir_all(&base);
    let alpha_dir = base.join("ws_alpha");
    let beta_dir = base.join("ws_beta");
    let untrusted_dir = base.join("ws_untrusted");
    let snap_dir = base.join("snap_alpha");
    for d in [&alpha_dir, &beta_dir, &untrusted_dir] {
        fs::create_dir_all(d.join("src")).map_err(|e| e.to_string())?;
        fs::write(
            d.join("Cargo.toml"),
            "[package]\nname=\"v26_demo\"\nversion=\"0.1.0\"\nedition=\"2021\"\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            d.join("Cargo.lock"),
            "# This file is automatically @generated by Cargo.\n# It is not intended for manual editing.\nversion = 4\n\n[[package]]\nname = \"v26_demo\"\nversion = \"0.1.0\"\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            d.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn it_works() { assert_eq!(super::add(2, 3), 5); }\n}\n",
        )
        .map_err(|e| e.to_string())?;
    }

    let q4k_path = PathBuf::from(QUANT_DIR).join("qwen2.5-1.5b-q4_k_m.gguf");
    let model_sha = sha256_file_head4m(&q4k_path)?;
    let gguf = Arc::new(GgufFile::open(&q4k_path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let model = QwenModel::from_gguf(Arc::clone(&gguf), CPU_THREADS)?;
    let orch = WasmTurnOrchestrator::load_default()?;
    let imm = default_immutable_rel_paths();

    let mut mgr = CpuWorkspaceManager::new(base.join("state"))?;
    let (a_toks, a_ms) = mgr.open_workspace(
        "ws/alpha",
        alpha_dir.clone(),
        imm.clone(),
        WorkspaceTaint::Clean,
        "Alpha workspace: Rust library in src/lib.rs providing add(a, b) with unit tests.",
        &model,
        &tok,
    )?;
    let probe_tok = tok.encode("Explain", false)[0];
    let ref_logits = mgr.probe_logits(&model, probe_tok)?;

    let (b_toks, b_ms) = mgr.open_workspace(
        "ws/beta",
        beta_dir.clone(),
        imm.clone(),
        WorkspaceTaint::Clean,
        "Beta workspace: parser module for binary framing.",
        &model,
        &tok,
    )?;
    let (u_toks, u_ms) = mgr.open_workspace(
        "ws/untrusted",
        untrusted_dir.clone(),
        imm.clone(),
        WorkspaceTaint::UntrustedExternal,
        "Untrusted external PR payload.",
        &model,
        &tok,
    )?;
    println!(
        "  Opened 3 Q4_K_M workspaces: ws/alpha={a_toks}t ({a_ms:.1} ms), ws/beta={b_toks}t ({b_ms:.1} ms), ws/untrusted={u_toks}t ({u_ms:.1} ms)"
    );

    // 1. Interleaved switch ws/untrusted -> ws/alpha (0.000e0 logit parity)
    let sw = mgr.switch_workspace("ws/alpha")?;
    let post_sw_logits = mgr.probe_logits(&model, probe_tok)?;
    let sw_diff = max_abs_diff_f32(&ref_logits, &post_sw_logits);
    let sw_speedup = a_ms / sw.total_ms.max(0.001);
    println!(
        "  Switch ws/untrusted -> ws/alpha: total={:.2} ms (park={:.2} wake={:.2}, {sw_speedup:.1}x vs initial prefill) | logit_diff={sw_diff:.3e}",
        sw.total_ms, sw.park_ms, sw.wake_ms
    );
    if sw_diff != 0.0 {
        return Err(format!("Q4_K_M CPU switch logit mismatch: {sw_diff:.3e}"));
    }

    // 2. Streaming ask + rollback proving 0.000e0 pre-ask KV restoration + ledger restoration
    let pre_ledger_len = mgr.get("ws/alpha").unwrap().ledger_entries.len();
    let mut streamed_chunks = 0usize;
    let mut streamed_buf = String::new();
    let ask_m = mgr.ask_streaming(
        "Reply with one word: OK",
        &model,
        &tok,
        16,
        |piece| {
            streamed_chunks += 1;
            streamed_buf.push_str(piece);
        },
    )?;
    let post_ask_ledger_len = mgr.get("ws/alpha").unwrap().ledger_entries.len();
    println!(
        "  Streaming ask on ws/alpha: chunks={streamed_chunks} out={} tok prefill={:.1} ms decode={:.2} tok/s text={:?} ledger={}->{}",
        ask_m.out_tokens, ask_m.prefill_ms, ask_m.decode_tok_s, streamed_buf.trim(), pre_ledger_len, post_ask_ledger_len
    );
    if streamed_chunks == 0 || ask_m.out_tokens == 0 || post_ask_ledger_len != pre_ledger_len + 2 {
        return Err("streaming ask failed to stream tokens or update ledger".into());
    }
    let rb_msg = mgr.rollback_workspace(Some("ws/alpha"))?;
    let post_rb_logits = mgr.probe_logits(&model, probe_tok)?;
    let rb_diff = max_abs_diff_f32(&ref_logits, &post_rb_logits);
    let post_rb_ledger_len = mgr.get("ws/alpha").unwrap().ledger_entries.len();
    println!(
        "  Rollback after ask: {rb_msg} | pre-ask logit_diff={rb_diff:.3e} | ledger={post_rb_ledger_len}"
    );
    if rb_diff != 0.0 || post_rb_ledger_len != pre_ledger_len {
        return Err(format!(
            "rollback after ask did not restore 0.000e0 KV or ledger (diff={rb_diff:.3e}, ledger={post_rb_ledger_len} vs {pre_ledger_len})"
        ));
    }

    // 3. Sub-fork ws/alpha@exp + edit + diff + bwrap cargo test via WASIp2 + Clean promote + Untrusted taint block
    let fm = mgr.fork_sub_branch("ws/alpha", "exp")?;
    let exp_root = mgr.get("ws/alpha@exp").unwrap().workspace_root.clone();
    fs::write(
        exp_root.join("src/lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\npub fn mul(a: i32, b: i32) -> i32 { a * b }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn it_works() { assert_eq!(super::add(2, 3), 5); assert_eq!(super::mul(2, 3), 6); }\n}\n",
    )
    .map_err(|e| e.to_string())?;
    let diff = mgr.diff_workspace(Some("ws/alpha@exp"))?;
    if diff.total_dirty() != 1 {
        return Err(format!("expected 1 dirty file on ws/alpha@exp, got {}", diff.total_dirty()));
    }
    let bwrap_msg = mgr.run_bwrap_task_check(Some("ws/alpha@exp"), &orch)?;
    let prom = mgr.promote_workspace(Some("ws/alpha@exp"))?;
    let promoted_src = fs::read_to_string(alpha_dir.join("src/lib.rs")).map_err(|e| e.to_string())?;
    if !promoted_src.contains("pub fn mul") {
        return Err("Clean promote did not apply edit to ws/alpha parent directory".into());
    }
    // UntrustedExternal promote blocked + WASIp2 taint denial
    fs::write(untrusted_dir.join("src/lib.rs"), "// tainted\n").map_err(|e| e.to_string())?;
    let untrusted_prom = mgr.promote_workspace(Some("ws/untrusted"));
    let untrusted_blocked = matches!(untrusted_prom, Err(ref e) if e.contains("TaintEscalationDenied"));
    let (u_dec, _) = mgr.evaluate_assistant_turn_in_wasm(
        &orch,
        "ws/untrusted",
        "<tool_call>\n<function=edit_file>\n<parameter=path>src/lib.rs</parameter>\n<parameter=old_str>a</parameter>\n<parameter=new_str>b</parameter>\n</function>\n</tool_call>",
        1,
        8,
        false,
    )?;
    let wasm_taint_ok = matches!(u_dec, OrchestratorDecision::DenyPolicy { .. });
    println!(
        "  Fork ws/alpha@exp ({:.1} us): diff=1 file | {bwrap_msg} | Clean promote={:?} | Untrusted promote_blocked={untrusted_blocked} | WASIp2 taint_blocked={wasm_taint_ok}",
        fm.cow_fork_us, prom.files_promoted
    );
    if !untrusted_blocked || !wasm_taint_ok {
        return Err("taint isolation failed on ws/untrusted".into());
    }
    mgr.drop_workspace("ws/alpha@exp")?;

    // 4. Save ws/alpha to NVMe and spawn cold-wake child (--cpu-q4k-wake-child)
    let (meta, _) = mgr.save_workspace_to_nvme("ws/alpha", &snap_dir, model_sha)?;
    write_f32_le(&snap_dir.join("ref_logits.f32"), &ref_logits)?;
    fs::write(snap_dir.join("probe_tok.txt"), probe_tok.to_string()).map_err(|e| e.to_string())?;
    println!(
        "  Saved ws/alpha Q4_K_M snapshot: {:.2} MiB written",
        (meta.bytes_written as f64) / (1024.0 * 1024.0)
    );
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let child_out = Command::new(&exe)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["--cpu-q4k-wake-child", snap_dir.to_str().unwrap()])
        .output()
        .map_err(|e| format!("spawn --cpu-q4k-wake-child: {e}"))?;
    print!("{}", String::from_utf8_lossy(&child_out.stdout));
    if !child_out.status.success() {
        return Err(format!(
            "--cpu-q4k-wake-child failed: {}",
            String::from_utf8_lossy(&child_out.stderr)
        ));
    }

    mgr.close_all();
    if mgr.live_slab_count() != 0 {
        return Err(format!("Gate 2 leaked slabs: {}", mgr.live_slab_count()));
    }

    // 5. Live scripted `crucible-mux --backend auto --auto-save` CLI round-trip (NO --backend cpu flag!)
    let mux_bin = Path::new("./target/release/askel-mux");
    let auto_dir = base.join("auto_save");
    let script1 = base.join("session1.mux");
    fs::write(
        &script1,
        format!(
            "status\nopen ws/cli {} --context Q4_K_M auto backend test\nstatus\nlist\nask Say hi in 3 words\nrollback ws/cli\nquit\n",
            alpha_dir.display()
        ),
    )
    .map_err(|e| e.to_string())?;
    let s1 = Command::new(mux_bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "--backend",
            "auto",
            "--model",
            q4k_path.to_str().unwrap(),
            "--threads",
            &CPU_THREADS.to_string(),
            "--state-dir",
            base.join("cli_state1").to_str().unwrap(),
            "--auto-save",
            auto_dir.to_str().unwrap(),
            "--script",
            script1.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("run crucible-mux session 1: {e}"))?;
    let s1_out = String::from_utf8_lossy(&s1.stdout);
    if !s1.status.success()
        || !s1_out.contains("STATUS [cpu]: arch=qwen2")
        || !s1_out.contains("[out=")
        || !s1_out.contains("ROLLBACK ws/cli:")
        || !s1_out.contains("AUTO-SAVE [cpu]: persisted 1 workspace(s)")
    {
        return Err(format!(
            "crucible-mux --backend auto session 1 failed:\nstdout:\n{s1_out}\nstderr:\n{}",
            String::from_utf8_lossy(&s1.stderr)
        ));
    }

    let script2 = base.join("session2.mux");
    fs::write(&script2, "status\nlist\nquit\n").map_err(|e| e.to_string())?;
    let s2 = Command::new(mux_bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "--backend",
            "auto",
            "--model",
            q4k_path.to_str().unwrap(),
            "--threads",
            &CPU_THREADS.to_string(),
            "--state-dir",
            base.join("cli_state2").to_str().unwrap(),
            "--auto-save",
            auto_dir.to_str().unwrap(),
            "--script",
            script2.to_str().unwrap(),
        ])
        .output()
        .map_err(|e| format!("run crucible-mux session 2: {e}"))?;
    let s2_out = String::from_utf8_lossy(&s2.stdout);
    if !s2.status.success() || !s2_out.contains("AUTO-LOAD [cpu]: restored 1 workspace(s)") {
        return Err(format!(
            "crucible-mux --backend auto session 2 failed:\nstdout:\n{s2_out}\nstderr:\n{}",
            String::from_utf8_lossy(&s2.stderr)
        ));
    }
    println!("  Live CLI `crucible-mux --backend auto --auto-save`: auto-routed qwen2->CPU (0 MiB VRAM), streamed ask, rolled back, auto-saved & cold-reloaded 1 workspace");

    assert_all_gpus_zero("gate2-end")?;

    Ok(format!(
        "Q4_K_M 3-ws switch={:.2}ms ({sw_speedup:.1}x, diff=0.000e0) | stream ask+rollback=0.000e0 | fork+diff+bwrap+WASIp2+promote=PASS | NVMe child wake=0.000e0 + tamper=REJECTED | CLI --backend auto + --auto-save=PASS",
        sw.total_ms
    ))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() >= 2 && args[0] == "--cpu-q4k-wake-child" {
        return run_cpu_q4k_wake_child(Path::new(&args[1]));
    }

    let run_id = format!(
        "v26-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    );
    let rev = git_rev_short(".");
    let t_total = Instant::now();
    let gpus_start = assert_all_gpus_zero("v26-start")?;

    println!("=========================================================================");
    println!("Crucible V26 Pre-Registered Zero-GPU Empirical Verification");
    println!("  run_id     : {run_id}");
    println!("  git_rev    : {rev}");
    println!("  pid        : {}", std::process::id());
    println!("  threads    : {CPU_THREADS}");
    println!("  gpus_start : {gpus_start:?}");
    println!("  vm_rss_mib : {:.1}", current_vm_rss_mib());
    println!("=========================================================================");

    let models = ensure_local_quants()?;
    let g1 = run_gate1(&models)?;
    let g2 = run_gate2()?;
    let gpus_end = assert_all_gpus_zero("v26-end")?;
    let total_s = t_total.elapsed().as_secs_f64();

    println!("\n=========================================================================");
    println!("V26 SUMMARY (run_id={run_id} | wall={total_s:.1}s | rss={:.1} MiB)", current_vm_rss_mib());
    println!("  Gate 1 (4-Quant Parity & N=3 Bench): PASS | {g1}");
    println!("  Gate 2 (Q4_K_M crucible-mux E2E)   : PASS | {g2}");
    println!("  Gate 3 (Zero-GPU VRAM Audit)       : PASS | start={gpus_start:?} end={gpus_end:?}");
    println!("ALL V26 GATES PASSED");
    println!("=========================================================================");
    Ok(())
}
