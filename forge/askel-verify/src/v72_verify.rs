//! Askel V72 Verification (`askel-v72-verify`): MFlashKV-inspired NVMe KV
//! tier, Stage 1 (global exact-LRU planner + write-once generation-keyed
//! 32 KiB blocks + io_uring transport, default-off via `ASKEL_KV_NVME_DIR`).
//!
//! Gate 1 (CPU-only, this landing):
//!   1A. LOC caps: V72 new/changed-module table + full v63 cap-table re-assert.
//!   1B. SASS no-change audit (`scripts/verify_sass_sm120.py`) + cubin sha256
//!       + kernel-source cleanliness vs HEAD (V72 claims zero cubin change).
//!   1C. Real-store receipts on a real directory: roundtrip, write-once
//!       collision, generation separation, batched read, prefetch staging,
//!       CRC-corruption-as-miss, stale-manifest refusal, quota rejection,
//!       drop_session, age sweep, transport stats.
//!   1D. Planner receipts (decision-only, real store as transport):
//!       default-config inertness (zero I/O), stage-session disjointness,
//!       fork namespace, grow preservation, global cross-branch exact-LRU
//!       victim order + protection, DDR5→NVMe demote/persist/hydrate data
//!       path, generation invalidation (sibling keep), quota-floor counting,
//!       prefetch proposal/submit/staging, warm-up persist planning.
//!   1E. CPU logit parity (dense `qwen2.5-1.5b-instruct-q8_0`, v9 pattern —
//!       deviation from the plan's `qwen4_full`, recorded in V72.md):
//!       Run A (`SlabStore` in-memory) vs Run B (`SlabStore` NVMe dir):
//!       identical greedy tokens AND per-step `max_abs_diff == 0.0`;
//!       Run B `nvme_persisted > 0` + io_uring active; Run A control clean.
//!       Run C: cold compile → cold wake child processes (pub
//!       `v9_verify::cmd_cold_compile`/`cmd_cold_wake`): `probe_logits_sha256`
//!       equal, `outcome == woke_from_nvme`, `nvme_persisted > 0`.
//!   1F. `/proc/self/maps` audit (`rwxp == 0`, `libcuda == 0`, `libpython == 0`).
//!
//! Gate 2 (GPU window, HUMAN APPROVAL REQUIRED to open; harness implemented):
//!   Assertions A1–A9 are pre-registered in `forge/verification/V72.md`
//!   BEFORE the run, per house style. `--gate2-only` runs the orchestrator:
//!   preflight refuses cleanly (exit 1) while any GPU holds >= 50 MiB (the
//!   harness never stops host services itself); with idle GPUs it spawns one
//!   cold child process per (config, trial) — `off` (legacy graph fast path),
//!   `control` (budget set, planner off: isolates the graph-path effect),
//!   `on` (planner + NVMe tier) — and codes the A1–A9 receipts:
//!   A1 token+logit parity: HARD for ON-vs-CONTROL (identical tokens,
//!   bit-exact sampled full-vocab logits); OFF pairs recorded informationally
//!   (V74 revision — pre-existing graph-vs-CPU sparse-length selection
//!   divergence, see `V72.md` "Gate 2, run 1"), A2 tier counters with
//!   pre-registered sanity
//!   bounds, A3 decode tok/s medians + like-for-like ratios (recorded, not a
//!   speedup claim), A4 multi-branch capacity + block dedup + parity vs the
//!   DDR5-only run, A5 CoW fork/mutate/rollback with `SpilledNvme` present
//!   (0.0 on the full logit vector + NVMe CRC re-verify + 0 leaked slabs),
//!   A6 manifest cache identity + stale-flip refusal + sampled block hashes,
//!   A7 quota-floor 4K-ctx step-time ratio (documented degradation), A8
//!   kill -9 mid-decode → restart → corrupt canary is a miss → tokens
//!   regenerate identically → 0 panics, A9 post-exit VRAM.
//!   `--gate2-dry-run` verifies the comparison/bound/median logic on synthetic
//!   inputs (CPU-only, no GPU, no model) before the window opens.

use std::collections::{BTreeSet, HashSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use askel_engine::cuda_driver::CudaContext;
use askel_engine::kv_block_planner::{DemoteTarget, GlobalKvPlanner, PageState, PlannerConfig};
use askel_engine::nvml::NvmlProbe;
use askel_engine::prefix_cache::{ServerBranch, ServerEngine, ServerPools};
use askel_engine::tri_engine::{TriQwen4Engine, TriSlabPools};
use askel_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use askel_runtime::kv_nvme::{NvmeKvBlockStore, NvmeStoreConfig};
use askel_runtime::kv_transport::{kv_block_crc32, AlignedBuf, BlockKey, KvBlockTransport, KV_BLOCK_BYTES};
use askel_runtime::qwen4_block::max_abs_diff_f32;
use askel_runtime::qwen_engine::{argmax_f32, NeuralKvBranch, QwenModel};
use askel_runtime::sha256::{digest_to_hex, sha256_bytes};
use askel_runtime::slab::SlabStore;
use askel_runtime::v9_verify::{cmd_cold_compile, cmd_cold_wake, default_model_15b};
use askel_serve::cli_ux::discover_cuda_module;
use askel_serve::wasm_tool_store::WasmToolStore;
use serde_json::{json, Value};

/// Prompt for the CPU parity runs (fixed text → fixed token ids → deterministic).
const V72_LEDGER_TEXT: &str = "Base Root: Askel engineering ledger. Material Al6061-T6 has yield strength 276 MPa. The capital of France is Paris. The MFlashKV design ports a global exact-LRU planner over paged KV blocks. Decode-time NVMe tiering keeps forged-tool branches live beyond VRAM and DDR5. Write-once generation keys make CoW siblings share immutable blocks. Ledger replay remains authoritative for every cache.";
const V72_DECODE_STEPS: usize = 16;

fn count_lines(rel: &str) -> Result<usize, String> {
    let text = fs::read_to_string(rel).map_err(|e| format!("read {rel}: {e}"))?;
    Ok(text.lines().count())
}

fn block_key(session: u64, kv_slot: u32, page: u32, generation: u32) -> BlockKey {
    BlockKey { session, kv_slot, page, generation }
}

/// Deterministic pseudo-KV block payload (no RNG; re-runnable).
fn block_pattern(seed: u8) -> Vec<u8> {
    (0..KV_BLOCK_BYTES)
        .map(|i| ((i as u64 * 131 + seed as u64 * 7919) % 251) as u8)
        .collect()
}

fn open_store(dir: &Path, model_sha: &str, ledger_sha: &str, cfg: NvmeStoreConfig) -> Result<NvmeKvBlockStore, String> {
    NvmeKvBlockStore::open(dir, model_sha, ledger_sha, cfg)
        .map_err(|e| format!("open KV store {}: {e}", dir.display()))
}

fn parse_child_json(stdout: &[u8]) -> Result<Value, String> {
    let text = String::from_utf8_lossy(stdout).to_string();
    let mut found: Option<Value> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('{') {
            if let Ok(v) = serde_json::from_str::<Value>(line) {
                found = Some(v);
            }
        }
    }
    found.ok_or_else(|| format!("no JSON line in child output:\n{text}"))
}

// ---------------------------------------------------------------------------
// 1A. LOC caps: v63 table re-asserted verbatim + V72 module table
// ---------------------------------------------------------------------------

fn run_loc_caps() -> Result<Value, String> {
    // v63 rows re-asserted unchanged (v63's own cap table is NOT edited).
    let v63_rows: &[(&str, usize)] = &[
        ("forge/askel-serve/src/workspace_mux.rs", 2650),
        ("forge/askel-serve/src/cpu_mux.rs", 2450),
        ("forge/askel-serve/src/wasm_tool_store.rs", 1950),
        ("forge/askel-serve/src/wasm_cartridge.rs", 1200),
        ("forge/askel-serve/src/wasm_laws.rs", 1050),
        ("forge/askel-serve/src/wasm_io_pipe.rs", 900),
        ("forge/askel-serve/src/wasm_kernel_codegen.rs", 1200),
        ("forge/askel-serve/src/wasm_prelude_forge.rs", 900),
        ("forge/askel-serve/src/agent_loop.rs", 1100),
        ("forge/askel-engine/src/engine.rs", 2250),
        ("forge/askel-serve/src/tour_doctor.rs", 380),
        ("forge/askel-serve/src/hw_setting.rs", 500),
        ("forge/askel-serve/src/hw_trace.rs", 400),
        ("forge/askel-serve/src/model_catalog.rs", 1450),
        ("askel/runtime/src/hw_bus.rs", 1250),
    ];
    // V72 table: new modules + changed modules touched by the NVMe KV tier.
    // Caps are set ~3% above the landed actuals (recorded in V72.md).
    let v72_rows: &[(&str, usize)] = &[
        ("forge/askel-engine/src/kv_block_planner.rs", 1300),
        ("forge/askel-engine/src/state_tree.rs", 2900),
        ("forge/askel-engine/src/decode.rs", 3300),
        ("forge/askel-engine/src/prefill.rs", 1650),
        ("forge/askel-engine/src/prefix_cache.rs", 1180),
        ("forge/askel-engine/src/graph_exec.rs", 2650),
        ("forge/askel-engine/src/paged_kv.rs", 360),
        ("askel/runtime/src/kv_nvme.rs", 1320),
        ("askel/runtime/src/kv_transport.rs", 280),
        ("askel/runtime/src/io_uring.rs", 800),
    ];

    let mut loc = serde_json::Map::new();
    let mut checked = 0usize;
    for (group, rows) in [("v63_reassert", v63_rows), ("v72", v72_rows)] {
        for &(rel, cap) in rows {
            if !Path::new(rel).is_file() {
                continue; // mirrors v63: absent files are skipped
            }
            let n = count_lines(rel)?;
            if n > cap {
                return Err(format!("Gate 1 FAIL: LOC cap exceeded for {rel}: {n} > {cap}"));
            }
            loc.insert(rel.to_string(), json!({ "lines": n, "cap": cap, "group": group }));
            checked += 1;
        }
    }
    println!("[Gate 1A] LOC caps: {checked} rows under cap (v63 table re-asserted + V72 table)");
    Ok(json!({ "rows_checked": checked, "loc": Value::Object(loc) }))
}

// ---------------------------------------------------------------------------
// 1B. SASS no-change audit + cubin identity + kernel-source cleanliness
// ---------------------------------------------------------------------------

fn run_sass_audit() -> Result<Value, String> {
    // V72 claims zero cubin/kernel change: the kernel sources and the build +
    // audit scripts must be pristine vs HEAD (status catches untracked too).
    let status = Command::new("git")
        .args([
            "status",
            "--porcelain",
            "--",
            "askel/gb202/kernels",
            "host/build-cuda-fatbin.sh",
            "scripts/verify_sass_sm120.py",
        ])
        .output()
        .map_err(|e| format!("git status: {e}"))?;
    let kernel_dirty = String::from_utf8_lossy(&status.stdout).trim().to_string();
    if !kernel_dirty.is_empty() {
        return Err(format!(
            "Gate 1 FAIL: kernel/cubin build inputs changed vs HEAD (V72 claims zero cubin change):\n{kernel_dirty}"
        ));
    }

    let mut out = json!({
        "kernel_source_clean_vs_head": true,
        "sass_ran": false,
    });
    if Path::new("target/qwen4_sm120.cubin").is_file()
        && Path::new("scripts/verify_sass_sm120.py").is_file()
        && Path::new("/usr/local/cuda/bin/nvdisasm").is_file()
    {
        let s_out = Command::new("python3")
            .args([
                "scripts/verify_sass_sm120.py",
                "--json",
                "target/qwen4_sm120.cubin",
            ])
            .output()
            .map_err(|e| format!("verify_sass_sm120.py: {e}"))?;
        if !s_out.status.success() {
            return Err(format!(
                "Gate 1 FAIL: SASS audit failed:\n{}\n{}",
                String::from_utf8_lossy(&s_out.stdout),
                String::from_utf8_lossy(&s_out.stderr)
            ));
        }
        let total_kernels = serde_json::from_slice::<Value>(&s_out.stdout)
            .ok()
            .and_then(|v| v["total_kernels"].as_u64())
            .unwrap_or(0);
        let cubin = fs::read("target/qwen4_sm120.cubin").map_err(|e| e.to_string())?;
        out["sass_ran"] = json!(true);
        out["total_kernels"] = json!(total_kernels);
        out["cubin_sha256"] = json!(digest_to_hex(&sha256_bytes(&cubin)));
        out["cubin_bytes"] = json!(cubin.len());
        println!(
            "[Gate 1B] SASS audit: {total_kernels} kernels, 0 spills/hot-FP64 | cubin sha256={} ({} B) | kernel sources clean vs HEAD",
            out["cubin_sha256"].as_str().unwrap_or("?"),
            cubin.len()
        );
    } else {
        out["reason"] = json!("cubin, audit script, or nvdisasm absent — audit skipped (recorded, not passed)");
        println!("[Gate 1B] SASS audit SKIPPED (inputs absent); kernel sources clean vs HEAD");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 1C. Real-store receipts (NvmeKvBlockStore on a real directory)
// ---------------------------------------------------------------------------

fn run_store_receipts(root: &Path) -> Result<Value, String> {
    let model_sha = "v72-gate1-model";
    let ledger_sha = "v72-gate1-ledger";
    let mut out = serde_json::Map::new();

    // -- roundtrip + write-once + generation separation + batch + prefetch --
    let dir = root.join("store-roundtrip");
    let _ = fs::remove_dir_all(&dir);
    let cfg = NvmeStoreConfig {
        direct_io: true,
        quota_bytes: 64 * 1024 * 1024,
        staging_slots: 16,
        batch_qd: 8,
    };
    let concrete = Arc::new(open_store(&dir, model_sha, ledger_sha, cfg)?);
    let io_engine = concrete.io_engine().to_string();
    let store: Arc<dyn KvBlockTransport> = concrete.clone();

    let k_rt = block_key(100, 0, 0, 0);
    let pat_rt = block_pattern(7);
    store.write_once(&k_rt, &pat_rt).map_err(|e| format!("write_once: {e}"))?;
    if !store.contains(&k_rt) {
        return Err("Gate 1C FAIL: contains() false after write_once".into());
    }
    // Write-once collision: same key, different bytes → refused.
    let dup = store.write_once(&k_rt, &block_pattern(8));
    let dup_err = dup.unwrap_err();
    if !dup_err.contains("already exists") {
        return Err(format!("Gate 1C FAIL: duplicate write_once error unexpected: {dup_err}"));
    }
    // Generation separation: gen+1 under the same (session, slot, page) is a
    // distinct immutable block.
    let k_gen1 = block_key(100, 0, 0, 1);
    let pat_gen1 = block_pattern(9);
    store.write_once(&k_gen1, &pat_gen1).map_err(|e| format!("write_once gen1: {e}"))?;

    // Synchronous readback.
    let mut dst = vec![0u8; KV_BLOCK_BYTES];
    store.read_into(&k_rt, &mut dst).map_err(|e| format!("read_into: {e}"))?;
    if dst != pat_rt {
        return Err("Gate 1C FAIL: read_into bytes differ from written block".into());
    }

    // Batched read, order-preserved.
    let mut dsts: Vec<AlignedBuf> = vec![AlignedBuf::new()?, AlignedBuf::new()?];
    store
        .read_batch(&[k_rt, k_gen1], &mut dsts)
        .map_err(|e| format!("read_batch: {e}"))?;
    if dsts[0].as_slice() != pat_rt.as_slice() || dsts[1].as_slice() != pat_gen1.as_slice() {
        return Err("Gate 1C FAIL: read_batch order/content mismatch".into());
    }

    // Prefetch staging: submit → poll → take (consumed once).
    let k_pf = block_key(100, 1, 2, 0);
    let pat_pf = block_pattern(10);
    store.write_once(&k_pf, &pat_pf).map_err(|e| format!("write_once pf: {e}"))?;
    let accepted = store.prefetch_submit(&[k_pf]).map_err(|e| format!("prefetch_submit: {e}"))?;
    if accepted != 1 {
        return Err(format!("Gate 1C FAIL: prefetch_submit accepted {accepted} != 1"));
    }
    let mut staged = None;
    for _ in 0..10 {
        store.prefetch_poll().map_err(|e| format!("prefetch_poll: {e}"))?;
        if let Some(s) = store.take_staged(&k_pf) {
            staged = Some(s);
            break;
        }
        thread::sleep(Duration::from_millis(2));
    }
    let staged = staged.ok_or("Gate 1C FAIL: prefetched block never staged")?;
    if staged.buf.as_slice() != pat_pf.as_slice() {
        return Err("Gate 1C FAIL: staged block bytes differ".into());
    }
    if store.take_staged(&k_pf).is_some() {
        return Err("Gate 1C FAIL: take_staged did not consume once".into());
    }

    // Stats + teardown.
    let st = store.stats();
    let used_before = concrete.used_bytes();
    store.drop_session(100).map_err(|e| format!("drop_session: {e}"))?;
    if store.contains(&k_rt) {
        return Err("Gate 1C FAIL: contains() true after drop_session".into());
    }
    out.insert(
        "roundtrip".to_string(),
        json!({
            "io_engine": io_engine,
            "write_once_ok": true,
            "duplicate_write_once_refused": dup_err,
            "generation_separate_block": true,
            "read_into_equal": true,
            "read_batch_order_preserved": true,
            "crc32_of_block": kv_block_crc32(&pat_rt),
            "prefetch_submit_accepted": accepted,
            "prefetch_staged_hit": true,
            "prefetch_take_consumes_once": true,
            "transport_stats": {
                "reads": st.reads, "read_bytes": st.read_bytes,
                "writes": st.writes, "write_bytes": st.write_bytes,
                "prefetch_issued": st.prefetch_issued, "prefetch_completed": st.prefetch_completed,
                "errors": st.errors,
            },
            "used_bytes_after_writes": used_before,
            "drop_session_unlinks": true,
        }),
    );
    println!(
        "[Gate 1C] store roundtrip OK (io_engine={io_engine}, writes={}, read_bytes={}, prefetch staged+consumed, drop_session unlinks)",
        st.writes, st.read_bytes
    );

    // -- CRC corruption detected as miss (flip a payload byte behind the store's back) --
    let dir = root.join("store-corrupt");
    let _ = fs::remove_dir_all(&dir);
    let k_corrupt = block_key(200, 1, 3, 0);
    {
        let s = open_store(&dir, model_sha, ledger_sha, NvmeStoreConfig::default())?;
        s.write_once(&k_corrupt, &block_pattern(42)).map_err(|e| format!("corrupt write: {e}"))?;
    } // store dropped: index cached in memory, file on disk only
    let payload = dir
        .join("sessions")
        .join(format!("{:016x}.payload", 200u64));
    let mut raw = fs::read(&payload).map_err(|e| format!("read payload: {e}"))?;
    if raw.len() <= KV_BLOCK_BYTES / 2 {
        return Err(format!("Gate 1C FAIL: payload unexpectedly short: {} B", raw.len()));
    }
    raw[KV_BLOCK_BYTES / 2] ^= 0xFF;
    fs::write(&payload, &raw).map_err(|e| format!("write payload: {e}"))?;
    let reopened = open_store(&dir, model_sha, ledger_sha, NvmeStoreConfig::default())?;
    if !reopened.contains(&k_corrupt) {
        return Err("Gate 1C FAIL: index lost the block after reopen (expected contains()==true)".into());
    }
    let mut dst = vec![0u8; KV_BLOCK_BYTES];
    let cerr = reopened.read_into(&k_corrupt, &mut dst).unwrap_err();
    if !cerr.contains("corrupt") {
        return Err(format!("Gate 1C FAIL: CRC corruption not surfaced as corrupt: {cerr}"));
    }
    let cerr_stats = reopened.stats();
    out.insert(
        "crc_corruption".to_string(),
        json!({ "detected_as": cerr, "index_retains_block": true, "stats_errors": cerr_stats.errors }),
    );
    println!("[Gate 1C] CRC corruption → miss: {cerr}");

    // -- stale manifest refusal (VISION.md:71 cache-identity contract) --
    let dir = root.join("store-stale");
    let _ = fs::remove_dir_all(&dir);
    {
        let s = open_store(&dir, model_sha, "ledger-gen-A", NvmeStoreConfig::default())?;
        s.write_once(&block_key(400, 0, 0, 0), &block_pattern(11))
            .map_err(|e| format!("stale write: {e}"))?;
    }
    let stale_err = match open_store(&dir, model_sha, "ledger-gen-B", NvmeStoreConfig::default()) {
        Ok(_) => {
            return Err("Gate 1C FAIL: store reopened under a diverged ledger identity".into())
        }
        Err(e) => e,
    };
    if !stale_err.contains("stale") {
        return Err(format!("Gate 1C FAIL: stale-manifest error unexpected: {stale_err}"));
    }
    out.insert("stale_manifest_refused".to_string(), json!(stale_err));
    println!("[Gate 1C] stale manifest refused: {stale_err}");

    // -- quota rejection --
    let dir = root.join("store-quota");
    let _ = fs::remove_dir_all(&dir);
    let qconcrete = Arc::new(open_store(
        &dir,
        model_sha,
        ledger_sha,
        NvmeStoreConfig { quota_bytes: (KV_BLOCK_BYTES * 2) as u64, ..NvmeStoreConfig::default() },
    )?);
    let qstore: Arc<dyn KvBlockTransport> = qconcrete.clone();
    for page in 0..2u32 {
        qstore
            .write_once(&block_key(500, 0, page, 0), &block_pattern(page as u8 + 20))
            .map_err(|e| format!("quota write page {page}: {e}"))?;
    }
    let qerr = qstore
        .write_once(&block_key(500, 0, 2, 0), &block_pattern(22))
        .unwrap_err();
    if !qerr.contains("quota") {
        return Err(format!("Gate 1C FAIL: quota overrun error unexpected: {qerr}"));
    }
    if qconcrete.used_bytes() != (KV_BLOCK_BYTES * 2) as u64 {
        return Err(format!(
            "Gate 1C FAIL: used_bytes {} != 2 blocks past quota refusal",
            qconcrete.used_bytes()
        ));
    }
    out.insert(
        "quota".to_string(),
        json!({ "quota_bytes": (KV_BLOCK_BYTES * 2) as u64, "writes_accepted": 2, "refusal": qerr, "used_bytes": qconcrete.used_bytes() }),
    );
    println!("[Gate 1C] quota rejection OK: {qerr} after 2/{}-block quota", KV_BLOCK_BYTES * 2);

    // -- age sweep --
    let dir = root.join("store-sweep");
    let _ = fs::remove_dir_all(&dir);
    let sw = open_store(&dir, model_sha, ledger_sha, NvmeStoreConfig::default())?;
    let k_sweep = block_key(300, 0, 0, 0);
    sw.write_once(&k_sweep, &block_pattern(31)).map_err(|e| format!("sweep write: {e}"))?;
    thread::sleep(Duration::from_millis(2));
    let removed = sw
        .sweep_sessions_older_than(Duration::from_secs(0))
        .map_err(|e| format!("sweep: {e}"))?;
    if removed < 1 {
        return Err(format!("Gate 1C FAIL: sweep removed {removed} sessions (expected >= 1)"));
    }
    if sw.contains(&k_sweep) {
        return Err("Gate 1C FAIL: swept session still reported by contains()".into());
    }
    out.insert("sweep".to_string(), json!({ "sessions_removed": removed, "contains_after": false }));
    println!("[Gate 1C] age sweep OK: {removed} session(s) removed");

    Ok(Value::Object(out))
}

// ---------------------------------------------------------------------------
// 1D. Planner receipts (decision-only; real store behind the transport trait)
// ---------------------------------------------------------------------------

fn run_planner_receipts(root: &Path) -> Result<Value, String> {
    let dir = root.join("store-planner");
    let _ = fs::remove_dir_all(&dir);
    let store: Arc<dyn KvBlockTransport> =
        Arc::new(open_store(&dir, "v72-planner-model", "v72-planner-ledger", NvmeStoreConfig::default())?);
    let mut out = serde_json::Map::new();

    // -- S1: default-config inertness + decision-only (zero transport I/O) --
    {
        let io0 = store.stats();
        let planner = GlobalKvPlanner::new(Arc::clone(&store), PlannerConfig::default());
        let b = planner.register_branch_stage(0, 2, 8)?;
        planner.set_resident(b, 0, &[0, 1, 2, 3])?;
        let plan = planner.plan_demotions()?;
        if !plan.hbm_victims.is_empty() || !plan.nvme_victims.is_empty() {
            return Err("Gate 1D FAIL: default-config planner demoted without a budget".into());
        }
        let states = planner.resolve(b, 0, &[0, 1, 2, 3])?;
        if !states.iter().all(|s| *s == PageState::Resident) {
            return Err("Gate 1D FAIL: default-config planner lost residency".into());
        }
        let io1 = store.stats();
        if io1.reads != io0.reads || io1.writes != io0.writes || io1.errors != io0.errors {
            return Err("Gate 1D FAIL: planner-only operations touched the transport".into());
        }
        out.insert(
            "s1_default_config_inert".to_string(),
            json!({
                "demotions_planned": 0,
                "resident_resolved": states.len(),
                "transport_io_delta": { "reads": io1.reads - io0.reads, "writes": io1.writes - io0.writes, "errors": io1.errors - io0.errors },
            }),
        );
        println!("[Gate 1D S1] default config inert: 0 demotions, 4 Resident resolved, transport I/O delta 0 (decision-only)");
    }

    // -- S2: stage-session disjointness + fork namespace + first-bump generations --
    {
        let planner = GlobalKvPlanner::new(Arc::clone(&store), PlannerConfig::default());
        let s0 = planner.register_branch_stage(0, 1, 2)?;
        let s1 = planner.register_branch_stage(1, 1, 2)?;
        let s2 = planner.register_branch_stage(2, 1, 2)?;
        let g0 = planner.bump_generation(s0, 0, 0)?;
        let g1 = planner.bump_generation(s1, 0, 0)?;
        let g2 = planner.bump_generation(s2, 0, 0)?;
        let fork_id = planner.register_fork(s0, 1, 2)?;
        let gf = planner.bump_generation(fork_id, 0, 0)?;
        let sessions: BTreeSet<u64> = [g0.session, g1.session, g2.session, gf.session].into_iter().collect();
        if sessions.len() != 4 {
            return Err(format!("Gate 1D FAIL: stage/fork sessions not disjoint: {sessions:?}"));
        }
        for (name, k) in [("stage0", g0), ("stage1", g1), ("stage2", g2), ("fork", gf)] {
            if k.generation != 1 {
                return Err(format!("Gate 1D FAIL: first bump_generation on {name} gave generation {}", k.generation));
            }
        }
        if fork_id == s0 || fork_id == s1 || fork_id == s2 {
            return Err("Gate 1D FAIL: fork id collides with a stage branch id".into());
        }
        planner.unregister_branch(fork_id);
        let branches_after = planner.stats().branches;
        if branches_after != 3 {
            return Err(format!("Gate 1D FAIL: branches after unregister {branches_after} != 3"));
        }
        out.insert(
            "s2_sessions_disjoint".to_string(),
            json!({
                "stage_sessions": [g0.session, g1.session, g2.session],
                "fork_session": gf.session,
                "all_distinct": true,
                "first_bump_generation": 1,
                "fork_id_distinct": true,
                "branches_after_unregister": branches_after,
            }),
        );
        println!("[Gate 1D S2] stage sessions disjoint (3 stages + fork), first bump generation 1, unregister keeps siblings");
    }

    // -- S3: grow_branch preserves existing state --
    {
        let planner = GlobalKvPlanner::new(Arc::clone(&store), PlannerConfig::default());
        let gb = planner.register_branch_stage(3, 1, 2)?;
        planner.set_resident(gb, 0, &[0])?;
        planner.grow_branch(gb, 1, 8)?;
        planner.grow_branch(gb, 1, 8)?; // no-op must be Ok
        let st = planner.resolve(gb, 0, &[0, 7])?;
        if st[0] != PageState::Resident || st[1] != PageState::Absent {
            return Err(format!("Gate 1D FAIL: grow_branch lost state: {st:?}"));
        }
        out.insert(
            "s3_grow_preserves".to_string(),
            json!({ "grown_states": ["Resident", "Absent"], "noop_grow": "ok" }),
        );
        println!("[Gate 1D S3] grow_branch 2→8 pages: page 0 kept Resident, page 7 Absent, no-op re-grow OK");
    }

    // -- S4: global cross-branch exact-LRU victim order + protection --
    {
        let planner = GlobalKvPlanner::new(
            Arc::clone(&store),
            PlannerConfig { hbm_budget_page_pairs: 2, ..PlannerConfig::default() },
        );
        let a = planner.register_branch_stage(4, 1, 4)?;
        let b = planner.register_branch_stage(5, 1, 4)?;
        planner.set_resident(a, 0, &[0, 1, 2, 3])?;
        planner.set_resident(b, 0, &[0, 1])?;
        // Touch order defines recency: A0 oldest ... A3 newest.
        for (br, pg) in [(a, 0u32), (b, 0), (a, 1), (b, 1), (a, 2), (a, 3)] {
            planner.touch(br, 0, &[pg])?;
        }
        let plan = planner.plan_demotions()?;
        let victims: Vec<(u64, u32)> = plan.hbm_victims.iter().map(|v| (v.branch, v.page)).collect();
        let expected = vec![(a, 0u32), (b, 0), (a, 1), (b, 1)];
        if victims != expected {
            return Err(format!(
                "Gate 1D FAIL: global LRU victims {victims:?} != coldest-first expected {expected:?}"
            ));
        }
        // Execute the plan engine-side (DDR5 target), then verify state + counters.
        for v in &plan.hbm_victims {
            planner.set_demoted(v.branch, v.slot, &[v.page], DemoteTarget::Ddr5)?;
        }
        let st = planner.stats();
        if st.hbm_demotions != 4 || st.resident_page_pairs != 2 {
            return Err(format!(
                "Gate 1D FAIL: after execution hbm_demotions={} resident={} (expected 4/2)",
                st.hbm_demotions, st.resident_page_pairs
            ));
        }
        let resolve_a = planner.resolve(a, 0, &[0, 2, 3])?;
        if resolve_a[0] != PageState::Ddr5 || resolve_a[1] != PageState::Resident || resolve_a[2] != PageState::Resident {
            return Err(format!("Gate 1D FAIL: post-execution resolve wrong: {resolve_a:?}"));
        }

        // Protection: the coldest page is skipped when protected.
        let p2 = GlobalKvPlanner::new(
            Arc::clone(&store),
            PlannerConfig { hbm_budget_page_pairs: 1, ..PlannerConfig::default() },
        );
        let c = p2.register_branch_stage(6, 1, 2)?;
        p2.set_resident(c, 0, &[0, 1])?;
        p2.touch(c, 0, &[0])?;
        p2.touch(c, 0, &[1])?;
        p2.protect(c, 0, &[0])?;
        let plan2 = p2.plan_demotions()?;
        let v2: Vec<u32> = plan2.hbm_victims.iter().map(|v| v.page).collect();
        if v2 != vec![1u32] {
            return Err(format!("Gate 1D FAIL: protection ignored: victims {v2:?} != [1]"));
        }
        out.insert(
            "s4_global_lru".to_string(),
            json!({
                "hbm_victims_coldest_first": victims.len(),
                "victims_are_cross_branch": true,
                "hbm_demotions_after_execute": st.hbm_demotions,
                "resident_after_execute": st.resident_page_pairs,
                "protected_page_skipped": true,
            }),
        );
        println!("[Gate 1D S4] global cross-branch LRU: victims [(A,0),(B,0),(A,1),(B,1)] coldest-first under budget 2; protected coldest page skipped");
    }

    // -- S5..S9 on one planner: DDR5→NVMe demote/persist/hydrate, generation
    //    invalidation, quota floor, prefetch, warm-up persist planning. --
    let p5 = GlobalKvPlanner::new(
        Arc::clone(&store),
        PlannerConfig { ddr5_high_water_pages: 1, ..PlannerConfig::default() },
    );
    let d = p5.register_branch_stage(2, 1, 4)?;
    p5.set_demoted(d, 0, &[0, 1, 2], DemoteTarget::Ddr5)?;
    let plan = p5.plan_demotions()?;
    if plan.nvme_victims.len() != 2 {
        return Err(format!(
            "Gate 1D FAIL: expected 2 DDR5→NVMe victims (high-water 1, ddr5 3), got {}",
            plan.nvme_victims.len()
        ));
    }
    let k0 = plan.nvme_victims[0].key.ok_or("Gate 1D FAIL: victim 0 missing minted key")?;
    let k1 = plan.nvme_victims[1].key.ok_or("Gate 1D FAIL: victim 1 missing minted key")?;
    if plan.nvme_victims[0].page != 0 || plan.nvme_victims[1].page != 1 || k0 == k1 {
        return Err(format!("Gate 1D FAIL: NVMe victims wrong: {:?} keys {k0:?} {k1:?}", plan.nvme_victims));
    }
    // Engine-side persist simulation: write-once under the minted keys.
    let pat0 = block_pattern(11);
    let pat1 = block_pattern(12);
    store.write_once(&k0, &pat0).map_err(|e| format!("S5 persist k0: {e}"))?;
    store.write_once(&k1, &pat1).map_err(|e| format!("S5 persist k1: {e}"))?;
    p5.set_demoted(d, 0, &[0], DemoteTarget::Nvme(k0))?;
    p5.set_demoted(d, 0, &[1], DemoteTarget::Nvme(k1))?;
    let st5 = p5.resolve(d, 0, &[0, 1, 2])?;
    if st5[0] != PageState::Nvme(k0) || st5[1] != PageState::Nvme(k1) || st5[2] != PageState::Ddr5 {
        return Err(format!("Gate 1D FAIL: S5 resolve wrong: {st5:?}"));
    }
    // Hydrate readback (bytes + CRC).
    let mut buf = vec![0u8; KV_BLOCK_BYTES];
    store.read_into(&k0, &mut buf).map_err(|e| format!("S5 readback: {e}"))?;
    if buf != pat0 {
        return Err("Gate 1D FAIL: S5 readback bytes differ".into());
    }
    let p5stats = p5.stats();
    if p5stats.ddr5_demotions != 2 {
        return Err(format!(
            "Gate 1D FAIL: ddr5_demotions {} != 2",
            p5stats.ddr5_demotions
        ));
    }
    out.insert(
        "s5_ddr5_to_nvme_path".to_string(),
        json!({
            "nvme_victims": 2,
            "minted_keys_distinct": true,
            "persisted_write_once": true,
            "resolve_after_execute": ["Nvme", "Nvme", "Ddr5"],
            "hydrate_readback_equal": true,
            "hydrate_crc32": kv_block_crc32(&pat0),
            "ddr5_demotions": p5stats.ddr5_demotions,
        }),
    );
    println!("[Gate 1D S5] DDR5→NVMe path: 2 victims with minted keys, persisted, resolved Nvme/Nvme/Ddr5, readback + CRC OK");

    // S6: generation invalidation — sibling's old block stays valid.
    let new_key = p5.bump_generation(d, 0, 0)?;
    if new_key.generation != 2 {
        return Err(format!(
            "Gate 1D FAIL: bump_generation gave {} (expected 2 after S5 mint)",
            new_key.generation
        ));
    }
    let pat_b = block_pattern(13);
    store.write_once(&new_key, &pat_b).map_err(|e| format!("S6 write: {e}"))?;
    if !store.contains(&k0) {
        return Err("Gate 1D FAIL: old-generation block vanished (sibling keep violated)".into());
    }
    let mut buf_old = vec![0u8; KV_BLOCK_BYTES];
    store.read_into(&k0, &mut buf_old).map_err(|e| format!("S6 read old: {e}"))?;
    let mut buf_new = vec![0u8; KV_BLOCK_BYTES];
    store.read_into(&new_key, &mut buf_new).map_err(|e| format!("S6 read new: {e}"))?;
    if buf_old != pat0 || buf_new != pat_b {
        return Err("Gate 1D FAIL: S6 generation separation readback wrong".into());
    }
    out.insert(
        "s6_generation_invalidation".to_string(),
        json!({
            "old_key": { "generation": k0.generation },
            "new_key": { "generation": new_key.generation },
            "old_block_still_valid_for_siblings": true,
            "both_generations_read_back_distinct": true,
        }),
    );
    println!("[Gate 1D S6] generation invalidation: gen {} → {} re-spill, old block intact, both read back distinct", k0.generation, new_key.generation);

    // S7: quota floor counting.
    let below_small = p5.note_quota_floor(100);
    let below_large = p5.note_quota_floor(600);
    if !below_small || below_large || !p5.below_quota_floor() {
        return Err("Gate 1D FAIL: quota-floor counting wrong".into());
    }
    if p5.stats().below_quota_floor_steps != 1 {
        return Err("Gate 1D FAIL: below_quota_floor_steps != 1".into());
    }
    out.insert(
        "s7_quota_floor".to_string(),
        json!({ "note_100_below": below_small, "note_600_below": below_large, "steps_counted": p5.stats().below_quota_floor_steps }),
    );
    println!("[Gate 1D S7] quota floor: 100 page-pairs below (<512) counted once; 600 not below");

    // S8: prefetch proposal → submit → staging hit (lossless over-fetch).
    p5.note_kept(d, 0, &[1])?;
    let proposals = p5.plan_prefetch(d, 0, &[2])?;
    if proposals.len() != 2 || proposals[0] != (0u32, k0) || proposals[1] != (1u32, k1) {
        return Err(format!("Gate 1D FAIL: prefetch proposals wrong: {proposals:?}"));
    }
    let pkeys: Vec<BlockKey> = proposals.iter().map(|(_, k)| *k).collect();
    let accepted = store.prefetch_submit(&pkeys).map_err(|e| format!("S8 submit: {e}"))?;
    if accepted != 2 {
        return Err(format!("Gate 1D FAIL: prefetch_submit accepted {accepted} != 2"));
    }
    p5.note_prefetch_submitted(accepted);
    let mut hit0 = None;
    let mut hit1 = None;
    for _ in 0..10 {
        if hit0.is_none() {
            hit0 = store.take_staged(&k0);
        }
        if hit1.is_none() {
            hit1 = store.take_staged(&k1);
        }
        if hit0.is_some() && hit1.is_some() {
            break;
        }
        store.prefetch_poll().map_err(|e| format!("S8 poll: {e}"))?;
        thread::sleep(Duration::from_millis(2));
    }
    let (hit0, hit1) = (hit0.ok_or("Gate 1D FAIL: S8 k0 never staged")?, hit1.ok_or("Gate 1D FAIL: S8 k1 never staged")?);
    if hit0.buf.as_slice() != pat0.as_slice() || hit1.buf.as_slice() != pat1.as_slice() {
        return Err("Gate 1D FAIL: S8 staged bytes differ".into());
    }
    let p5stats = p5.stats();
    if p5stats.prefetch_proposed < 2 || p5stats.prefetch_submitted != 2 {
        return Err(format!(
            "Gate 1D FAIL: prefetch accounting proposed={} submitted={} (expected >=2/2)",
            p5stats.prefetch_proposed, p5stats.prefetch_submitted
        ));
    }
    out.insert(
        "s8_prefetch".to_string(),
        json!({
            "proposed_pages": [proposals[0].0, proposals[1].0],
            "submitted": accepted,
            "staged_hits": 2,
            "staged_bytes_equal": true,
            "prefetch_proposed_stat": p5stats.prefetch_proposed,
            "prefetch_submitted_stat": p5stats.prefetch_submitted,
        }),
    );
    println!("[Gate 1D S8] prefetch: pages [0,1] proposed under Nvme state, 2 submitted, 2 staged hits with exact bytes");

    // S9: warm-up persist planning (Resident warm-up page gets a minted key;
    // already-persisted warm-up pages are kept but not re-persisted).
    let w = p5.register_branch_stage(3, 1, 4)?;
    p5.set_resident(w, 0, &[3])?;
    p5.note_warmup(w, 0, &[3])?;
    let items = p5.plan_warmup_persist(w)?;
    if items.len() != 1 || items[0].0 != 0 || items[0].1 != 3 || items[0].2.generation != 1 {
        return Err(format!("Gate 1D FAIL: warm-up persist plan wrong: {items:?}"));
    }
    let wk = items[0].2;
    let pat_w = block_pattern(21);
    store.write_once(&wk, &pat_w).map_err(|e| format!("S9 persist: {e}"))?;
    p5.set_demoted(w, 0, &[3], DemoteTarget::Nvme(wk))?;
    let items2 = p5.plan_warmup_persist(w)?;
    if !items2.is_empty() {
        return Err(format!("Gate 1D FAIL: re-planned warm-up persisted again: {items2:?}"));
    }
    out.insert(
        "s9_warmup_persist".to_string(),
        json!({ "planned_items": 1, "minted_generation": 1, "persisted": true, "replan_empty_after_persist": true }),
    );
    println!("[Gate 1D S9] warm-up persist: 1 item minted gen 1, persisted, re-plan empty");

    // Final planner snapshot (cross-scenario counters on the shared planner).
    let fin = p5.stats();
    out.insert(
        "final_planner_stats".to_string(),
        json!({
            "branches": fin.branches,
            "resident_page_pairs": fin.resident_page_pairs,
            "ddr5_page_pairs": fin.ddr5_page_pairs,
            "nvme_pages": fin.nvme_pages,
            "hbm_demotions": fin.hbm_demotions,
            "ddr5_demotions": fin.ddr5_demotions,
            "promotions": fin.promotions,
            "prefetch_proposed": fin.prefetch_proposed,
            "prefetch_submitted": fin.prefetch_submitted,
            "hydrate_from_staging": fin.hydrate_from_staging,
            "hydrate_sync": fin.hydrate_sync,
            "sync_stall_us": fin.sync_stall_us,
            "below_quota_floor_steps": fin.below_quota_floor_steps,
            "quota_floor_breach": fin.quota_floor_breach,
        }),
    );
    store.flush();
    println!("[Gate 1D] planner receipts S1-S9 complete");
    Ok(Value::Object(out))
}

// ---------------------------------------------------------------------------
// 1E. CPU logit parity (dense 1.5B; SlabStore NVMe path is numerically neutral)
// ---------------------------------------------------------------------------

struct ParityRun {
    tokens: Vec<u32>,
    step_logits: Vec<Vec<f32>>,
    wall_ms: f64,
    committed_slabs: usize,
    nvme_persisted: u64,
    io_uring_active: bool,
}

fn parity_run(model: &QwenModel, tokens: &[u32], slab_dir: Option<PathBuf>) -> Result<ParityRun, String> {
    let slabs = Arc::new(SlabStore::new(32 * 1024 * 1024, slab_dir)?);
    let mut kv = NeuralKvBranch::new(Arc::clone(&slabs), model.cfg.n_layer, model.cfg.n_kv_embd);
    let t0 = Instant::now();
    let mut logits = model.prefill(tokens, &mut kv)?;
    let mut step_logits = vec![logits.clone()];
    let mut tokens_out = Vec::with_capacity(V72_DECODE_STEPS);
    for _ in 0..V72_DECODE_STEPS {
        let next = argmax_f32(&logits);
        tokens_out.push(next);
        logits = model.forward_token(next, &mut kv)?;
        step_logits.push(logits.clone());
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    kv.commit_all_tails()?;
    slabs.flush_nvme();
    let st = slabs.stats();
    Ok(ParityRun {
        tokens: tokens_out,
        step_logits,
        wall_ms,
        committed_slabs: kv.total_committed_slabs(),
        nvme_persisted: st.nvme_persisted_slabs,
        io_uring_active: st.io_uring_active,
    })
}

fn run_cpu_parity(artifact: &Path, model_path: &Path) -> Result<Value, String> {
    let gguf = Arc::new(GgufFile::open(model_path).map_err(|e| format!("open gguf: {e}"))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let tokens = tok.encode(V72_LEDGER_TEXT, false);
    if tokens.len() < 32 {
        return Err(format!("Gate 1E FAIL: prompt too short: {} tokens", tokens.len()));
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8);
    let model = QwenModel::from_gguf(Arc::clone(&gguf), threads)?;

    // Run A: in-memory SlabStore (control).
    let run_a = parity_run(&model, &tokens, None)?;
    // Run B: SlabStore with NVMe persistence directory.
    let dir_b = artifact.join("slabstore-nvme-runB");
    let _ = fs::remove_dir_all(&dir_b);
    let run_b = parity_run(&model, &tokens, Some(dir_b.clone()))?;

    if run_a.tokens != run_b.tokens {
        return Err(format!(
            "Gate 1E FAIL: greedy tokens differ: A={:?} B={:?}",
            run_a.tokens, run_b.tokens
        ));
    }
    if run_a.step_logits.len() != run_b.step_logits.len() {
        return Err("Gate 1E FAIL: step count mismatch".into());
    }
    let mut worst = 0.0f32;
    for (i, (la, lb)) in run_a.step_logits.iter().zip(run_b.step_logits.iter()).enumerate() {
        let d = max_abs_diff_f32(la, lb);
        if d > worst {
            worst = d;
        }
        if d != 0.0 {
            return Err(format!("Gate 1E FAIL: step {i} logit max_abs_diff {d:.3e} != 0.0"));
        }
    }
    if run_a.nvme_persisted != 0 || run_a.io_uring_active {
        return Err(format!(
            "Gate 1E FAIL: in-memory control shows NVMe activity (persisted={}, io_uring={})",
            run_a.nvme_persisted, run_a.io_uring_active
        ));
    }
    if run_b.nvme_persisted == 0 {
        return Err("Gate 1E FAIL: Run B persisted 0 slabs — NVMe path not exercised".into());
    }
    if !run_b.io_uring_active {
        return Err("Gate 1E FAIL: Run B io_uring inactive".into());
    }

    let steps_compared = run_a.step_logits.len();
    println!(
        "[Gate 1E] CPU parity ({} prompt tokens, {V72_DECODE_STEPS} decode steps, {steps_compared} logit steps): max_abs_diff={worst:.3e}, tokens identical | A wall={:.0}ms B wall={:.0}ms | B nvme_persisted={} slabs (io_uring active), committed A={} B={}",
        tokens.len(),
        run_a.wall_ms,
        run_b.wall_ms,
        run_b.nvme_persisted,
        run_a.committed_slabs,
        run_b.committed_slabs,
    );
    Ok(json!({
        "model_path": model_path.to_string_lossy(),
        "prompt_tokens": tokens.len(),
        "decode_steps": V72_DECODE_STEPS,
        "steps_compared": steps_compared,
        "tokens_identical": true,
        "max_abs_diff": worst,
        "run_a": {
            "wall_ms": run_a.wall_ms,
            "committed_slabs": run_a.committed_slabs,
            "nvme_persisted": run_a.nvme_persisted,
            "io_uring_active": run_a.io_uring_active,
        },
        "run_b": {
            "slab_dir": dir_b.to_string_lossy(),
            "wall_ms": run_b.wall_ms,
            "committed_slabs": run_b.committed_slabs,
            "nvme_persisted": run_b.nvme_persisted,
            "io_uring_active": run_b.io_uring_active,
        },
    }))
}

// ---------------------------------------------------------------------------
// 1E (Run C). Cold compile → cold wake across processes (v9 pattern)
// ---------------------------------------------------------------------------

fn run_cold_wake(artifact: &Path, model_path: &Path) -> Result<Value, String> {
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let slab_dir = artifact.join("cold-slabs");
    let app = "v72-cold-probe";

    let t0 = Instant::now();
    let out_c = Command::new(&exe)
        .arg("--child-cold-compile")
        .arg(model_path)
        .arg(&slab_dir)
        .arg(app)
        .output()
        .map_err(|e| format!("spawn cold-compile child: {e}"))?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !out_c.status.success() {
        return Err(format!(
            "Gate 1E cold-compile child failed:\n{}\n{}",
            String::from_utf8_lossy(&out_c.stdout),
            String::from_utf8_lossy(&out_c.stderr)
        ));
    }
    let compile = parse_child_json(&out_c.stdout)?;
    if compile["io_uring_active"].as_bool() != Some(true) {
        return Err("Gate 1E FAIL: cold-compile io_uring inactive".into());
    }
    let nvme_persisted = compile["nvme_persisted"].as_u64().unwrap_or(0);
    if nvme_persisted == 0 {
        return Err("Gate 1E FAIL: cold-compile persisted 0 slabs".into());
    }
    if compile["maps_clean"].as_bool() != Some(true) {
        return Err("Gate 1E FAIL: cold-compile proc maps not clean".into());
    }
    let sha_c = compile["probe_logits_sha256"]
        .as_str()
        .ok_or("Gate 1E FAIL: missing compile probe_logits_sha256")?
        .to_string();

    let t1 = Instant::now();
    let out_w = Command::new(&exe)
        .arg("--child-cold-wake")
        .arg(model_path)
        .arg(&slab_dir)
        .arg(app)
        .output()
        .map_err(|e| format!("spawn cold-wake child: {e}"))?;
    let wake_ms = t1.elapsed().as_secs_f64() * 1000.0;
    if !out_w.status.success() {
        return Err(format!(
            "Gate 1E cold-wake child failed:\n{}\n{}",
            String::from_utf8_lossy(&out_w.stdout),
            String::from_utf8_lossy(&out_w.stderr)
        ));
    }
    let wake = parse_child_json(&out_w.stdout)?;
    if wake["outcome"].as_str() != Some("woke_from_nvme") {
        return Err(format!("Gate 1E FAIL: wake outcome != woke_from_nvme: {wake:?}"));
    }
    let sha_w = wake["probe_logits_sha256"]
        .as_str()
        .ok_or("Gate 1E FAIL: missing wake probe_logits_sha256")?;
    if sha_w != sha_c {
        return Err(format!(
            "Gate 1E FAIL: probe logits sha mismatch: compile={sha_c} wake={sha_w}"
        ));
    }
    let slabs_hydrated = wake["slabs_hydrated"].as_u64().unwrap_or(0);
    if slabs_hydrated == 0 {
        return Err("Gate 1E FAIL: wake hydrated 0 slabs".into());
    }
    if wake["maps_clean"].as_bool() != Some(true) {
        return Err("Gate 1E FAIL: cold-wake proc maps not clean".into());
    }
    if wake["io_uring_active"].as_bool() != Some(true) {
        return Err("Gate 1E FAIL: cold-wake io_uring inactive".into());
    }

    println!(
        "[Gate 1E] cold-wake (Run C): compile {compile_ms:.0}ms → wake {wake_ms:.0}ms | outcome=woke_from_nvme slabs_hydrated={slabs_hydrated} nvme_persisted={nvme_persisted} | probe_logits_sha256 bit-exact across processes"
    );
    Ok(json!({
        "model_path": model_path.to_string_lossy(),
        "slab_dir": slab_dir.to_string_lossy(),
        "app_name": app,
        "compile_ms": compile_ms,
        "wake_ms": wake_ms,
        "outcome": wake["outcome"].clone(),
        "slabs_hydrated": slabs_hydrated,
        "nvme_persisted": nvme_persisted,
        "probe_logits_sha256_compile": sha_c,
        "probe_logits_sha256_wake": sha_w.to_string(),
        "probe_logits_sha256_equal": true,
        "compile_pid": compile["pid"].clone(),
        "wake_pid": wake["pid"].clone(),
        "io_uring_active": true,
        "maps_clean": true,
    }))
}

// ---------------------------------------------------------------------------
// 1F. /proc/self/maps audit
// ---------------------------------------------------------------------------

fn run_maps_audit() -> Result<Value, String> {
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1F FAIL: /proc/self/maps dirty: {maps:?}"));
    }
    println!("[Gate 1F] proc maps clean: rwxp=0 libcuda=0 libpython=0");
    Ok(json!({
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
        "libpython_mappings": maps.libpython_mappings,
    }))
}

// ---------------------------------------------------------------------------
// Gate 2: GPU window harness — assertions A1–A9 pre-registered in
// forge/verification/V72.md. Preflight refuses while any GPU holds VRAM
// (house idle threshold, v63/v71 pattern); the harness never stops services.
// ---------------------------------------------------------------------------

/// House idle threshold (v63 `assert_all_gpus_idle`): >= 50 MiB = resident.
/// (The A8 canary session is per-run unique — review finding 4 — generated
/// in `run_gate2_inner`, not a fixed constant.)
const G2_IDLE_THRESHOLD_MIB: u64 = 50;
/// Expected 125B vocab width (v63 CoW receipt: 248,320 logits).
const G2_VOCAB_EXPECTED: usize = 248_320;
/// Page-pairs per MiB (1 MiB / 32 KiB K+V block).
const G2_PAIRS_PER_MIB: u64 = 1024 * 1024 / 32768;
/// LOC cap for this harness file itself. Registered HERE, in the Gate-2
/// path — the v63/v72/v73 cap tables are NOT edited (V73 H6 is the LOC
/// authority for engine/runtime modules).
const G2_HARNESS_LOC_CAP: usize = 3360;

fn median_f64(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

fn sha256_file_head4m(path: &Path) -> Result<[u8; 32], String> {
    use std::io::Read;
    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let n = f.read(&mut buf).map_err(|e| format!("read {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(sha256_bytes(&buf))
}

fn tokens_sha256(tokens: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    digest_to_hex(&sha256_bytes(&bytes))
}

fn json_u32_vec(v: &Value) -> Vec<u32> {
    v.as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect())
        .unwrap_or_default()
}

/// Deterministic prompt: tile the fixed ledger text to exactly `ctx` tokens.
fn build_prompt_tokens(tok: &QwenBpeTokenizer, ctx: usize) -> Result<Vec<u32>, String> {
    let base = tok.encode(V72_LEDGER_TEXT, false);
    if base.is_empty() {
        return Err("prompt base encoded to 0 tokens".into());
    }
    let mut ids = Vec::with_capacity(ctx);
    while ids.len() < ctx {
        ids.extend_from_slice(&base);
    }
    ids.truncate(ctx);
    Ok(ids)
}

/// Sampled decode-forward indices for full-logit download (5 spread steps).
fn sample_step_indices(decode: usize) -> Vec<usize> {
    let last = decode.saturating_sub(2);
    let mut v: Vec<usize> = (0..5).map(|f| (last * f) / 4).collect();
    v.sort();
    v.dedup();
    v
}

fn write_f32_le(path: &Path, v: &[f32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    fs::write(path, &bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn read_f32_le(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("logit file {} length {} % 4 != 0", path.display(), bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

// -- pure comparison / bound logic (unit-exercised by --gate2-dry-run) ------

fn check_token_parity(a: &[u32], b: &[u32], label: &str) -> Result<(), String> {
    if a == b {
        Ok(())
    } else {
        let first_diff = a.iter().zip(b.iter()).position(|(x, y)| x != y);
        Err(format!(
            "{label}: token sequences differ (len {} vs {}, first diff at {first_diff:?})",
            a.len(),
            b.len()
        ))
    }
}

/// Informational token comparison for the OFF pairs (V74 revision): the
/// static graph and the CPU-orchestrated path keep different QSA boundary
/// sets at sparse lengths (pre-existing engine property, V72.md "Gate 2,
/// run 1"), so token identity is only asserted for the like-for-like
/// ON-vs-CONTROL pair. OFF-pair differences are recorded, never fatal.
fn token_diff_info(a: &[u32], b: &[u32]) -> Value {
    let first_diff = a.iter().zip(b.iter()).position(|(x, y)| x != y);
    json!({
        "equal": a == b,
        "len_a": a.len(),
        "len_b": b.len(),
        "first_diff": first_diff,
        "sha_a": tokens_sha256(a),
        "sha_b": tokens_sha256(b),
    })
}

/// NaN/inf-aware strict logit diff (V72 review finding 2): `max_abs_diff_f32`
/// folds with `f32::max`, which returns the non-NaN operand — a NaN-vs-finite
/// pair would read 0.0 (false PASS), and its `zip` truncates without a length
/// check. Any non-finite logit in either set is a hard violation here.
fn g2_strict_logit_diff(a: &[f32], b: &[f32], label: &str) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err(format!("{label}: logit length mismatch {} vs {}", a.len(), b.len()));
    }
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        if !x.is_finite() {
            return Err(format!("{label}: non-finite logit in first set at index {i}: {x}"));
        }
        if !y.is_finite() {
            return Err(format!("{label}: non-finite logit in second set at index {i}: {y}"));
        }
    }
    Ok(max_abs_diff_f32(a, b))
}

/// Compare two sampled-logit files bit-exactly (NaN/inf-aware); returns
/// (vocab len, diff). Hard-fails on any non-finite logit or length mismatch.
fn check_logit_pair_files(pa: &Path, pb: &Path, label: &str) -> Result<(usize, f32), String> {
    let a = read_f32_le(pa)?;
    let b = read_f32_le(pb)?;
    let d = g2_strict_logit_diff(&a, &b, label)?;
    if d != 0.0 {
        return Err(format!("{label}: logit max_abs_diff {d:.3e} != 0.0 (len {})", a.len()));
    }
    Ok((a.len(), d))
}

/// A2 pre-registered sanity bounds: prefetch hit rate > 0 when over-fetch was
/// submitted; sync stalls bounded by 10x the decode wall.
fn check_counter_sanity(planner: &Value, decode_wall_ms: f64, label: &str) -> Result<Value, String> {
    let staging = planner["hydrate_from_staging"].as_u64().unwrap_or(0);
    let sync = planner["hydrate_sync"].as_u64().unwrap_or(0);
    let submitted = planner["prefetch_submitted"].as_u64().unwrap_or(0);
    let stall_us = planner["sync_stall_us"].as_u64().unwrap_or(0);
    let den = staging + sync;
    if submitted > 0 && den == 0 {
        return Err(format!(
            "{label}: prefetch submitted {submitted} but zero hydrations recorded — tier counters empty"
        ));
    }
    let hit_rate = if den > 0 { staging as f64 / den as f64 } else { 0.0 };
    if submitted > 0 && den > 0 && hit_rate <= 0.0 {
        return Err(format!(
            "{label}: pre-registered bound violated — prefetch_submitted={submitted} but hit rate 0 (staging={staging}, sync={sync})"
        ));
    }
    let stall_bound_us = (decode_wall_ms * 1000.0 * 10.0) as u64;
    if stall_us > stall_bound_us {
        return Err(format!(
            "{label}: sync_stall_us={stall_us} exceeds 10x decode wall ({stall_bound_us} us) — stall accounting unbounded"
        ));
    }
    Ok(json!({
        "prefetch_hit_rate": hit_rate,
        "hydrate_from_staging": staging,
        "hydrate_sync": sync,
        "prefetch_submitted": submitted,
        "sync_stall_us": stall_us,
        "stall_bound_us": stall_bound_us,
    }))
}

/// A4 capacity record (INFORMATIONAL — V72.md "Gate 2, run 2"): the store is
/// write-once generation-keyed and never deletes superseded generations
/// within a process, and it is shared by every ON child in the run, so
/// `store_bytes` can exceed the summed logical branch footprint with zero
/// duplicate storage of live pages. The hard dedup evidence is the child-side
/// fork-time reference scan (`duplicated_refs > 0`); this ratio is recorded
/// for capacity context only and never fails the gate.
fn record_capacity(store_bytes: u64, sum_branch_bytes: u64, label: &str) -> Value {
    json!({
        "label": label,
        "store_bytes": store_bytes,
        "sum_branch_bytes": sum_branch_bytes,
        "store_over_sum_ratio": if sum_branch_bytes > 0 {
            store_bytes as f64 / sum_branch_bytes as f64
        } else {
            0.0
        },
        "store_below_sum": store_bytes < sum_branch_bytes,
        "note": "informational capacity record: write-once generation churn (re-spill under fresh keys without in-process deletion of superseded blocks) can exceed the logical footprint with zero duplicate storage of live pages; hard dedup evidence = duplicated_refs",
    })
}

/// Harness self-cap: this file's LOC (registered in the Gate-2 path only).
fn run_harness_loc_cap() -> Result<Value, String> {
    let n = count_lines("forge/askel-verify/src/v72_verify.rs")?;
    if n > G2_HARNESS_LOC_CAP {
        return Err(format!(
            "Gate 2 FAIL: harness LOC cap exceeded: v72_verify.rs {n} > {G2_HARNESS_LOC_CAP}"
        ));
    }
    Ok(json!({ "file": "forge/askel-verify/src/v72_verify.rs", "lines": n, "cap": G2_HARNESS_LOC_CAP }))
}

fn g2_vram_snapshot() -> (Vec<u64>, Option<String>) {
    match NvmlProbe::snapshot() {
        Ok(snap) => (snap.iter().map(|g| g.used_mib).collect(), None),
        Err(e) => (Vec::new(), Some(e)),
    }
}

fn g2_assert_idle(stage: &str) -> Result<Vec<u64>, String> {
    let (used, err) = g2_vram_snapshot();
    if let Some(e) = err {
        return Err(format!("VRAM snapshot failed at {stage}: {e}"));
    }
    for m in &used {
        if *m >= G2_IDLE_THRESHOLD_MIB {
            return Err(format!(
                "GPU VRAM {m} MiB >= {G2_IDLE_THRESHOLD_MIB} at {stage} — a resident process holds VRAM (the harness never stops services itself)"
            ));
        }
    }
    Ok(used)
}

/// KV dir placement rule (mirrors `askel_main::kv_planner_from_dir`): never
/// `/`, never the nvme0 boot drive; the device is recorded in the receipt.
fn g2_check_placement(kv_dir: &Path) -> Result<(String, String), String> {
    // Raw-path rejections first (no directory is created for a refused dir).
    let raw = kv_dir.to_string_lossy().to_string();
    if raw == "/" {
        return Err("kv dir must not be `/`".into());
    }
    if raw.starts_with("/var") {
        return Err(format!(
            "kv dir {raw} is under /var (nvme0 boot drive) — refusing (placement rule)"
        ));
    }
    fs::create_dir_all(kv_dir).map_err(|e| format!("create kv dir {}: {e}", kv_dir.display()))?;
    let canon = fs::canonicalize(kv_dir).map_err(|e| format!("canonicalize {}: {e}", kv_dir.display()))?;
    let canon_s = canon.to_string_lossy().to_string();
    if canon_s == "/" || canon_s.starts_with("/var") {
        return Err(format!("kv dir {canon_s} resolves onto the boot drive — refusing (placement rule)"));
    }
    let df_src = Command::new("df")
        .args(["--output=source", &canon_s])
        .output()
        .ok()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .nth(1)
                .unwrap_or("")
                .trim()
                .to_string()
        })
        .unwrap_or_default();
    if df_src.starts_with("/dev/nvme0") {
        return Err(format!(
            "kv dir {canon_s} is backed by {df_src} (nvme0 boot drive) — refusing; point --kv-nvme-dir at a data drive"
        ));
    }
    Ok((canon_s, df_src))
}

fn session_listing(kv_dir: &Path) -> Result<Vec<Value>, String> {
    let dir = kv_dir.join("sessions");
    let mut v = Vec::new();
    if dir.is_dir() {
        for e in fs::read_dir(&dir).map_err(|e| format!("read sessions: {e}"))? {
            let e = e.map_err(|e| e.to_string())?;
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with(".payload") {
                let len = e.metadata().map(|m| m.len()).unwrap_or(0);
                v.push(json!({ "file": name, "bytes": len }));
            }
        }
    }
    v.sort_by(|a, b| {
        a["file"]
            .as_str()
            .unwrap_or("")
            .cmp(b["file"].as_str().unwrap_or(""))
    });
    Ok(v)
}

// -- Gate-2 child: one cold engine load per (config, scenario, run) ---------

/// Scan a Tri branch's planner tables for `SpilledNvme` page keys.
fn scan_nvme_keys(br: &ServerBranch) -> Result<Vec<BlockKey>, String> {
    let mut keys = Vec::new();
    if let ServerBranch::Tri(t) = br {
        for b in [&t.b0, &t.b1, &t.b2] {
            let Some(tier) = b.nvme.as_ref() else { continue };
            for slot in 0..b.kv_k_pages.len() {
                let n = b.kv_k_pages[slot].len();
                if n == 0 {
                    continue;
                }
                let pages: Vec<u32> = (0..n as u32).collect();
                let states = tier
                    .planner
                    .resolve(tier.branch_id, slot as u32, &pages)
                    .map_err(|e| format!("resolve slot {slot}: {e}"))?;
                for st in states.iter() {
                    if let PageState::Nvme(k) = st {
                        keys.push(*k);
                    }
                }
            }
        }
    }
    Ok(keys)
}

#[allow(clippy::too_many_arguments)]
fn g2_standard_run<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    ids: &[u32],
    decode: usize,
    sample_steps: &[usize],
    progress_every: usize,
    run_id: &str,
    artifact: &Path,
    planner: Option<&GlobalKvPlanner>,
    out: &mut Value,
) -> Result<(), String> {
    let mut br = engine.new_branch(pools)?;
    let t_pf = Instant::now();
    let (st0, _) = engine.prefill_tokens_batched(ids, true, false, pools, &mut br)?;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    let mut tokens = vec![st0.next_token];
    let mut cur = st0.next_token;
    let mut sampled: Vec<Value> = Vec::new();
    let t0 = Instant::now();
    for i in 0..decode.saturating_sub(1) {
        let sample = sample_steps.contains(&i);
        let (st, lg) = engine.forward_token_with_logits(cur, true, sample, pools, &mut br)?;
        if let Some(lg) = lg {
            let p = artifact.join(format!("gate2-logits-{run_id}-s{i}.bin"));
            write_f32_le(&p, &lg)?;
            sampled.push(json!({ "step": i, "len": lg.len(), "file": p.to_string_lossy() }));
        }
        cur = st.next_token;
        tokens.push(cur);
        if progress_every > 0 && tokens.len() % progress_every == 0 {
            println!("V72_PROGRESS:{}", json!({ "run_id": run_id, "tokens": tokens.len(), "prefix": tokens }));
        }
    }
    let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tok_s = if dec_ms > 0.0 {
        (decode.saturating_sub(1)) as f64 / (dec_ms / 1000.0)
    } else {
        0.0
    };
    // V72 review finding 3: engagement snapshot BEFORE release —
    // `unregister_branch` subtracts residency/NVMe counts from the global
    // planner stats, so a post-release snapshot cannot prove engagement.
    if let Some(pl) = planner {
        let pst = pl.stats();
        out["planner_stats_at_end_of_scenario"] = json!({
            "branches": pst.branches,
            "resident_page_pairs": pst.resident_page_pairs,
            "ddr5_page_pairs": pst.ddr5_page_pairs,
            "nvme_pages": pst.nvme_pages,
            "hbm_demotions": pst.hbm_demotions,
            "ddr5_demotions": pst.ddr5_demotions,
            "promotions": pst.promotions,
            "prefetch_proposed": pst.prefetch_proposed,
            "prefetch_submitted": pst.prefetch_submitted,
            "hydrate_from_staging": pst.hydrate_from_staging,
            "hydrate_sync": pst.hydrate_sync,
            "sync_stall_us": pst.sync_stall_us,
            "below_quota_floor_steps": pst.below_quota_floor_steps,
        });
    }
    br.release(pools);
    let live = pools.live_slabs_all();
    let live_sum: usize = live.iter().sum();
    if live_sum != 0 {
        return Err(format!("child: leaked GPU slabs after {run_id}: {live:?}"));
    }
    out["prefill_ms"] = json!(pf_ms);
    out["decode_ms"] = json!(dec_ms);
    out["decode_tok_s"] = json!(tok_s);
    out["tokens"] = json!(tokens);
    out["tokens_sha256"] = json!(tokens_sha256(&tokens));
    out["sampled_logits"] = json!(sampled);
    out["live_slabs_after"] = json!(live_sum);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn g2_multibranch_run<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    ids: &[u32],
    branch_decode: usize,
    planner: Option<&GlobalKvPlanner>,
    store: Option<&NvmeKvBlockStore>,
    kv_dir: Option<&Path>,
    out: &mut Value,
) -> Result<(), String> {
    // Shared-prefix forge-fold shape: prefill P, fork two children (the O(1)
    // CoW checkpoint primitive), decode each independently. The planner's
    // stage-scoped fork sessions + Arc-shared blocks are what dedup measures.
    let mut p = engine.new_branch(pools)?;
    let t_pf = Instant::now();
    let (st0, _) = engine.prefill_tokens_batched(ids, true, false, pools, &mut p)?;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    let mut c1 = p.fork(pools);
    let mut c2 = p.fork(pools);
    // V72 review finding 7: real dedup evidence — NVMe blocks referenced by
    // ≥2 branches. Measured AT FORK time: the children's planner tables are
    // seeded from the cloned slot tables, so inherited `SpilledNvme` handles
    // (owner-session keys) appear in both parent and child scans. Scanning
    // after the children's decode would be noisy (win-set hydration promotes
    // inherited pages); the fork-time reference multiplicity is the dedup.
    // ON runs only: the CONTROL child has no planner and no NVMe blocks (it
    // exists for token parity), so the scan/assert would false-fail there.
    let mut dedup = json!({
        "config": "control_no_planner",
        "keys_p": 0, "keys_c1": 0, "keys_c2": 0,
        "total_refs": 0, "distinct_union": 0, "duplicated_refs": 0,
        "shared_p_c1": 0, "shared_p_c2": 0, "shared_c1_c2": 0,
    });
    if planner.is_some() {
        let keys_p: HashSet<BlockKey> = scan_nvme_keys(&p)?.into_iter().collect();
        let keys_c1: HashSet<BlockKey> = scan_nvme_keys(&c1)?.into_iter().collect();
        let keys_c2: HashSet<BlockKey> = scan_nvme_keys(&c2)?.into_iter().collect();
        let union: HashSet<BlockKey> = keys_p
            .iter()
            .chain(keys_c1.iter())
            .chain(keys_c2.iter())
            .copied()
            .collect();
        let total_refs = keys_p.len() + keys_c1.len() + keys_c2.len();
        let duplicated_refs = total_refs - union.len();
        if duplicated_refs == 0 {
            return Err(format!(
                "child: A4 dedup not exercised — 0 NVMe blocks referenced by ≥2 branches at fork time (p={}, c1={}, c2={}); the prefix never reached NVMe before the forks",
                keys_p.len(), keys_c1.len(), keys_c2.len()
            ));
        }
        dedup = json!({
            "config": "on",
            "keys_p": keys_p.len(),
            "keys_c1": keys_c1.len(),
            "keys_c2": keys_c2.len(),
            "total_refs": total_refs,
            "distinct_union": union.len(),
            "duplicated_refs": duplicated_refs,
            "shared_p_c1": keys_p.intersection(&keys_c1).count(),
            "shared_p_c2": keys_p.intersection(&keys_c2).count(),
            "shared_c1_c2": keys_c1.intersection(&keys_c2).count(),
        });
    }
    let mut tok1 = vec![st0.next_token];
    let mut cur = st0.next_token;
    for _ in 0..branch_decode.saturating_sub(1) {
        cur = engine.forward_token(cur, true, pools, &mut c1)?.next_token;
        tok1.push(cur);
    }
    let mut tok2 = vec![st0.next_token];
    let mut cur = st0.next_token;
    for _ in 0..branch_decode.saturating_sub(1) {
        cur = engine.forward_token(cur, true, pools, &mut c2)?.next_token;
        tok2.push(cur);
    }
    // Σ branch bytes = logical KV footprint of all live branches (planner
    // page-pairs × 32 KiB), measured BEFORE release unregisters them.
    let mut sum_pairs = 0usize;
    if let Some(pl) = planner {
        let st = pl.stats();
        out["planner_stats_at_measure"] = json!({
            "resident_page_pairs": st.resident_page_pairs,
            "ddr5_page_pairs": st.ddr5_page_pairs,
            "nvme_pages": st.nvme_pages,
            "hbm_demotions": st.hbm_demotions,
            "ddr5_demotions": st.ddr5_demotions,
            "promotions": st.promotions,
            "hydrate_from_staging": st.hydrate_from_staging,
            "hydrate_sync": st.hydrate_sync,
            "sync_stall_us": st.sync_stall_us,
        });
        sum_pairs = st.resident_page_pairs + st.ddr5_page_pairs + st.nvme_pages;
    }
    let sum_branch_bytes = (sum_pairs as u64) * KV_BLOCK_BYTES as u64;
    let store_bytes = store.map(|s| s.used_bytes()).unwrap_or(0);
    let session_files = match kv_dir {
        Some(d) => session_listing(d)?.len(),
        None => 0,
    };
    // (Dedup key scans happen at fork time above — review finding 7; the Σ
    // measurement above is the capacity record.)
    c1.release(pools);
    c2.release(pools);
    p.release(pools);
    let live = pools.live_slabs_all();
    let live_sum: usize = live.iter().sum();
    if live_sum != 0 {
        return Err(format!("child: leaked GPU slabs after multibranch: {live:?}"));
    }
    out["prefill_ms"] = json!(pf_ms);
    out["branch_decode"] = json!(branch_decode);
    out["tokens_c1"] = json!(tok1);
    out["tokens_c2"] = json!(tok2);
    out["tokens_c1_sha256"] = json!(tokens_sha256(&tok1));
    out["tokens_c2_sha256"] = json!(tokens_sha256(&tok2));
    out["sum_branch_pairs"] = json!(sum_pairs);
    out["sum_branch_bytes"] = json!(sum_branch_bytes);
    out["store_bytes"] = json!(store_bytes);
    out["session_files"] = json!(session_files);
    out["dedup"] = dedup;
    out["live_slabs_after"] = json!(live_sum);
    Ok(())
}

fn g2_cow_run<'c0, 'c1>(
    engine: &mut ServerEngine<'c0, 'c1>,
    pools: &mut ServerPools<'c0, 'c1>,
    ids: &[u32],
    transport: &Arc<dyn KvBlockTransport>,
    out: &mut Value,
) -> Result<(), String> {
    // A5: fork/mutate/rollback with SpilledNvme pages present (v63 CoW
    // pattern + NVMe CRC re-verify of the parent's blocks afterwards).
    let mut p = engine.new_branch(pools)?;
    let t_pf = Instant::now();
    let (st0, _) = engine.prefill_tokens_batched(ids, true, false, pools, &mut p)?;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    let mut cur = st0.next_token;
    for _ in 0..16 {
        cur = engine.forward_token(cur, true, pools, &mut p)?.next_token;
    }
    let keys_before = scan_nvme_keys(&p)?;
    if keys_before.is_empty() {
        return Err(
            "child: cow scenario found 0 SpilledNvme pages — the tier was not exercised (HBM budget too generous or decode too short)".into(),
        );
    }
    let mut pb = p.fork(pools);
    let (_, ref_lg) = engine.forward_token_with_logits(cur, true, true, pools, &mut pb)?;
    let ref_lg = ref_lg.ok_or("child: cow missing ref logits")?;
    pb.release(pools);

    let mut cm = p.fork(pools);
    let mut ct = cur;
    for _ in 0..6 {
        ct = engine.forward_token(ct, true, pools, &mut cm)?.next_token;
    }
    cm.release(pools);

    let mut pa = p.fork(pools);
    let (_, aft_lg) = engine.forward_token_with_logits(cur, true, true, pools, &mut pa)?;
    let aft_lg = aft_lg.ok_or("child: cow missing post-CoW logits")?;
    pa.release(pools);
    // V72 review finding 2: strict comparator — equal lengths and finite
    // logits are hard violations otherwise (max_abs_diff_f32 masks NaN and
    // truncates silently).
    let cow_diff = g2_strict_logit_diff(&ref_lg, &aft_lg, "A5 cow rollback")?;

    // CRC re-verify: every parent NVMe block present before the cycle still
    // reads back clean (write-once: mutation is impossible by construction).
    let mut crc_ok = 0usize;
    let mut buf = vec![0u8; KV_BLOCK_BYTES];
    for k in &keys_before {
        transport
            .read_into(k, &mut buf)
            .map_err(|e| format!("child: cow CRC re-verify failed for key {k:?}: {e}"))?;
        crc_ok += 1;
    }
    let keys_after = scan_nvme_keys(&p)?;
    p.release(pools);
    let live = pools.live_slabs_all();
    let live_sum: usize = live.iter().sum();
    if live_sum != 0 {
        return Err(format!("child: leaked GPU slabs after cow: {live:?}"));
    }
    out["prefill_ms"] = json!(pf_ms);
    out["cow_warmup_steps"] = json!(16);
    out["cow_mutate_steps"] = json!(6);
    out["cow_diff"] = json!(cow_diff);
    out["logit_len"] = json!(ref_lg.len());
    out["keys_before"] = json!(keys_before.len());
    out["keys_after"] = json!(keys_after.len());
    out["crc_ok"] = json!(crc_ok);
    out["live_slabs_after"] = json!(live_sum);
    Ok(())
}

fn child_gate2(cfg: &Value) -> Result<(), String> {
    let config = cfg["config"].as_str().ok_or("child: missing config")?.to_string();
    let scenario = cfg["scenario"].as_str().ok_or("child: missing scenario")?.to_string();
    let model = PathBuf::from(cfg["model"].as_str().ok_or("child: missing model")?);
    let artifact = PathBuf::from(cfg["artifact"].as_str().ok_or("child: missing artifact")?);
    let kv_dir = cfg["kv_dir"].as_str().map(PathBuf::from);
    let run_id = cfg["run_id"].as_str().unwrap_or("run").to_string();
    let ctx = cfg["ctx"].as_u64().unwrap_or(4096) as usize;
    let decode = cfg["decode"].as_u64().unwrap_or(128) as usize;
    let model_sha = cfg["model_sha"].as_str().ok_or("child: missing model_sha")?.to_string();
    let ledger_sha = cfg["ledger_sha"].as_str().ok_or("child: missing ledger_sha")?.to_string();
    let hbm_pairs = cfg["hbm_budget_page_pairs"].as_u64().unwrap_or(0) as usize;
    let ddr5_pairs = cfg["ddr5_high_water_pages"].as_u64().unwrap_or(0) as usize;
    let quota_bytes = cfg["quota_bytes"].as_u64().unwrap_or(8u64 << 30);
    let prefetch_bytes = cfg["prefetch_bytes_per_step"].as_u64().unwrap_or(2u64 << 20);
    let progress_every = cfg["progress_every"].as_u64().unwrap_or(0) as usize;
    let canary = cfg["canary"].as_bool().unwrap_or(false);
    let branch_decode = cfg["branch_decode"].as_u64().unwrap_or(64) as usize;
    let sample_steps: Vec<usize> = cfg["sample_steps"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect())
        .unwrap_or_default();

    if !model.is_file() {
        return Err(format!("child: model missing at {}", model.display()));
    }
    if config == "on" && kv_dir.is_none() {
        return Err("child: config=on requires kv_dir".into());
    }

    // Tier store (ON only), opened before the engine so the A8 canary lands
    // even if the GPU load fails.
    let store_concrete: Option<Arc<NvmeKvBlockStore>> = if config == "on" {
        let dir = kv_dir.as_ref().unwrap();
        let s = Arc::new(open_store(
            dir,
            &model_sha,
            &ledger_sha,
            NvmeStoreConfig { direct_io: true, quota_bytes, staging_slots: 16, batch_qd: 8 },
        )?);
        if canary {
            // V72 review finding 4: the canary session is per-run unique
            // (parent-generated), so a second window run within the 24h orphan
            // window never collides with a prior (possibly corrupted) canary.
            let cs = cfg["canary_session"]
                .as_u64()
                .ok_or("child: canary=true requires canary_session")?;
            let k = block_key(cs, 0, 0, 0);
            s.write_once(&k, &block_pattern(0xFE))
                .map_err(|e| format!("child: canary write: {e}"))?;
        }
        Some(s)
    } else {
        None
    };
    let transport: Option<Arc<dyn KvBlockTransport>> = match store_concrete.as_ref() {
        Some(s) => {
            let concrete: Arc<NvmeKvBlockStore> = Arc::clone(s);
            let t: Arc<dyn KvBlockTransport> = concrete;
            Some(t)
        }
        None => None,
    };
    let planner: Option<Arc<GlobalKvPlanner>> = transport.as_ref().map(|t| {
        Arc::new(GlobalKvPlanner::new(
            Arc::clone(t),
            PlannerConfig {
                hbm_budget_page_pairs: hbm_pairs,
                ddr5_high_water_pages: ddr5_pairs,
                prefetch_bytes_per_step: prefetch_bytes as usize,
                ..PlannerConfig::default()
            },
        ))
    });

    let mut out = json!({
        "config": config,
        "scenario": scenario,
        "run_id": run_id,
        "ctx": ctx,
        "decode": decode,
        "model_sha256": model_sha,
        "ledger_sha256": ledger_sha,
        "hbm_budget_page_pairs": hbm_pairs,
        "ddr5_high_water_pages": ddr5_pairs,
    });

    // GPU load (v63 child pattern): 3 contexts, Tri 125B engine.
    let mod_path = discover_cuda_module().ok_or("child: missing CUDA module")?;
    let mod_bytes = fs::read(&mod_path).map_err(|e| format!("child: read cubin: {e}"))?;
    let gguf = Arc::new(GgufFile::open(&model).map_err(|e| format!("child: open gguf: {e}"))?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
    let ids = build_prompt_tokens(&tok, ctx)?;
    out["prompt_tokens"] = json!(ids.len());

    let c0 = CudaContext::init_device_allow_all(0, "").map_err(|e| format!("child: cuda dev 0: {e}"))?;
    let c1 = CudaContext::init_device_allow_all(1, "").map_err(|e| format!("child: cuda dev 1: {e}"))?;
    let c2 = CudaContext::init_device_allow_all(2, "").map_err(|e| format!("child: cuda dev 2: {e}"))?;
    let m0 = c0.load_cubin(&mod_bytes).map_err(|e| format!("child: cubin dev 0: {e}"))?;
    let m1 = c1.load_cubin(&mod_bytes).map_err(|e| format!("child: cubin dev 1: {e}"))?;
    let m2 = c2.load_cubin(&mod_bytes).map_err(|e| format!("child: cubin dev 2: {e}"))?;
    let raw = TriQwen4Engine::load(&c0, &m0, &c1, &m1, &c2, &m2, Arc::clone(&gguf), 16, 0)
        .map_err(|e| format!("child: tri engine load: {e}"))?;
    let mut engine = ServerEngine::Tri(raw);
    let mut pools = ServerPools::Tri(TriSlabPools::new());

    if let Some(p) = &planner {
        engine.attach_nvme_planner(Arc::clone(p));
    }
    if config == "control" {
        // Budget-set, planner-off control: same effective HBM page-pair budget
        // per GPU as the ON run's global budget spread over 3 stages — the
        // legacy DDR5-only CPU-orchestrated path (isolates the graph-path
        // effect from the tier effect, pre-registered A3).
        engine.set_kv_vram_page_budget((hbm_pairs / 3).max(1));
    }

    // Warmup block (identical across configs): graph capture / CPU-path warm.
    {
        let wlen = ids.len().min(64);
        let mut wb = engine.new_branch(&mut pools)?;
        let (s0, _) = engine.prefill_tokens_batched(&ids[..wlen], true, false, &mut pools, &mut wb)?;
        let mut cur = s0.next_token;
        for _ in 0..8 {
            cur = engine.forward_token(cur, true, &mut pools, &mut wb)?.next_token;
        }
        wb.release(&mut pools);
    }

    match scenario.as_str() {
        "standard" | "victim" | "restart" => {
            g2_standard_run(
                &mut engine,
                &mut pools,
                &ids,
                decode,
                &sample_steps,
                progress_every,
                &run_id,
                &artifact,
                planner.as_ref().map(|p| p.as_ref()),
                &mut out,
            )?;
        }
        "multibranch" => {
            g2_multibranch_run(
                &mut engine,
                &mut pools,
                &ids,
                branch_decode,
                planner.as_ref().map(|p| p.as_ref()),
                store_concrete.as_ref().map(|s| s.as_ref()),
                kv_dir.as_deref(),
                &mut out,
            )?;
        }
        "cow" => {
            let t = transport.as_ref().ok_or("child: cow scenario requires config=on")?;
            g2_cow_run(&mut engine, &mut pools, &ids, t, &mut out)?;
        }
        other => return Err(format!("child: unknown scenario '{other}'")),
    }

    // Engine-side DDR5 counters (all three stages) + planner/store snapshot.
    if let ServerEngine::Tri(e) = &engine {
        out["kv_pages_hydrated_from_ddr5"] = json!(
            e.stage0.kv_pages_hydrated_from_ddr5
                + e.stage1.kv_pages_hydrated_from_ddr5
                + e.stage2.kv_pages_hydrated_from_ddr5
        );
        out["kv_pages_spilled_to_ddr5"] = json!(
            e.stage0.kv_pages_spilled_to_ddr5
                + e.stage1.kv_pages_spilled_to_ddr5
                + e.stage2.kv_pages_spilled_to_ddr5
        );
        // V72 review finding 1: graph_replays telemetry proves whether the
        // static CUgraphExec fast path actually engaged (hot-cache gated,
        // `stage_use_graph_k1`). Without it, A3's "graph-path effect" label
        // for CONTROL/OFF is unproven.
        let g0 = e.stage0.graph_replays;
        let g1 = e.stage1.graph_replays;
        let g2 = e.stage2.graph_replays;
        out["graph_replays"] = json!({
            "stage0": g0, "stage1": g1, "stage2": g2,
            "min": g0.min(g1).min(g2),
            "sum": g0 + g1 + g2,
        });
    }
    if let (Some(pl), Some(st)) = (&planner, &store_concrete) {
        let pst = pl.stats();
        out["planner_stats"] = json!({
            "branches": pst.branches,
            "resident_page_pairs": pst.resident_page_pairs,
            "ddr5_page_pairs": pst.ddr5_page_pairs,
            "nvme_pages": pst.nvme_pages,
            "hbm_demotions": pst.hbm_demotions,
            "ddr5_demotions": pst.ddr5_demotions,
            "promotions": pst.promotions,
            "prefetch_proposed": pst.prefetch_proposed,
            "prefetch_submitted": pst.prefetch_submitted,
            "hydrate_from_staging": pst.hydrate_from_staging,
            "hydrate_sync": pst.hydrate_sync,
            "sync_stall_us": pst.sync_stall_us,
            "below_quota_floor_steps": pst.below_quota_floor_steps,
            "quota_floor_breach": pst.quota_floor_breach,
            "transport": {
                "reads": pst.transport.reads, "read_bytes": pst.transport.read_bytes,
                "writes": pst.transport.writes, "write_bytes": pst.transport.write_bytes,
                "prefetch_issued": pst.transport.prefetch_issued,
                "prefetch_completed": pst.transport.prefetch_completed,
                "errors": pst.transport.errors,
            },
        });
        out["kv_store"] = json!({
            "used_bytes": st.used_bytes(),
            "io_engine": st.io_engine(),
            "session_files": session_listing(kv_dir.as_ref().unwrap())?.len(),
        });
    }
    println!("V72_TRI_JSON:{out}");
    Ok(())
}

// -- Gate-2 parent: orchestration + A1–A9 assertions -------------------------

struct Gate2Opts {
    model: PathBuf,
    kv_dir: PathBuf,
    artifact_dir: PathBuf,
    ctx: usize,
    decode: usize,
    runs: usize,
    hbm_budget_mb: usize,
    ddr5_highwater_mb: usize,
    quota_gb: usize,
    prefetch_mib: usize,
}

impl Gate2Opts {
    fn hbm_pairs(&self) -> u64 {
        (self.hbm_budget_mb as u64).saturating_mul(G2_PAIRS_PER_MIB)
    }
    fn ddr5_pairs(&self) -> u64 {
        (self.ddr5_highwater_mb as u64).saturating_mul(G2_PAIRS_PER_MIB)
    }
}

fn default_model_125b() -> PathBuf {
    let home = env::var("HOME").unwrap_or_default();
    for rel in [
        "models/Qwen3.8-Flash-Next/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf",
        "models/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf",
    ] {
        let p = PathBuf::from(&home).join(rel);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("/nonexistent/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP-merged.gguf")
}

#[allow(clippy::too_many_arguments)]
fn g2_child_cfg(
    opts: &Gate2Opts,
    model_sha: &str,
    ledger_sha: &str,
    config: &str,
    scenario: &str,
    run_id: &str,
    ctx: usize,
    decode: usize,
    sample_steps: &[usize],
    extra: Value,
) -> Value {
    let mut v = json!({
        "config": config,
        "scenario": scenario,
        "model": opts.model.to_string_lossy(),
        "artifact": opts.artifact_dir.to_string_lossy(),
        "kv_dir": opts.kv_dir.to_string_lossy(),
        "run_id": run_id,
        "ctx": ctx,
        "decode": decode,
        "model_sha": model_sha,
        "ledger_sha": ledger_sha,
        "hbm_budget_page_pairs": opts.hbm_pairs(),
        "ddr5_high_water_pages": opts.ddr5_pairs(),
        "quota_bytes": (opts.quota_gb as u64) << 30,
        "prefetch_bytes_per_step": (opts.prefetch_mib as u64) << 20,
        "sample_steps": sample_steps,
    });
    if let (Value::Object(base), Value::Object(over)) = (&mut v, &extra) {
        for (k, val) in over {
            base.insert(k.clone(), val.clone());
        }
    }
    v
}

/// V72 review finding 3: child stderr is CAPTURED, not discarded — the V73
/// fail-soft warning "NVMe KV tier degraded to DDR5-only" would otherwise let
/// a tier-less ON run pass every assertion (a degraded receipt proves nothing
/// about the NVMe tier). Any child whose stderr carries that warning fails.
fn spawn_child_g2(exe: &Path, cfg: &Value) -> Result<Value, String> {
    let run_id = cfg["run_id"].as_str().unwrap_or("?").to_string();
    let out = Command::new(exe)
        .arg("--child-gate2")
        .arg(cfg.to_string())
        .output()
        .map_err(|e| format!("spawn gate2 child {run_id}: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    if !out.status.success() {
        return Err(format!(
            "gate2 child {run_id} failed:\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
        ));
    }
    if stderr.contains("degraded to DDR5-only") {
        return Err(format!(
            "gate2 child {run_id}: the NVMe tier DEGRADED to DDR5-only mid-run — \
             this receipt would not prove tier behavior:\n{stderr}"
        ));
    }
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("V72_TRI_JSON:"))
        .ok_or_else(|| format!("child {run_id} produced no V72_TRI_JSON:\n{stdout}\n{stderr}"))?;
    let mut v: Value =
        serde_json::from_str(line).map_err(|e| format!("parse child JSON ({run_id}): {e}\n{line}"))?;
    let degraded = stderr.lines().filter(|l| l.contains("degraded to DDR5-only")).count();
    v["_child_stderr_lines"] = json!(stderr.lines().count());
    v["_child_degraded_warnings"] = json!(degraded);
    // V74: persist every child's full JSON so a later cross-trial failure
    // keeps the per-child receipts on disk (run 1 lost them when A1 aborted).
    if let Some(artifact) = cfg["artifact"].as_str() {
        let dump = Path::new(artifact).join(format!("{run_id}.json"));
        fs::write(&dump, serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?)
            .map_err(|e| format!("persist child json {}: {e}", dump.display()))?;
    }
    Ok(v)
}

/// V72 review finding 3: an ON trial must PROVABLY engage the NVMe tier or
/// its receipt is meaningless. Asserted against the PRE-RELEASE planner
/// snapshot (`unregister_branch` subtracts residency/NVMe counts on release).
fn g2_check_engagement(v: &Value, label: &str) -> Result<Value, String> {
    let st = &v["planner_stats_at_end_of_scenario"];
    let nvme_pages = st["nvme_pages"].as_u64().unwrap_or(0);
    let hbm_dem = st["hbm_demotions"].as_u64().unwrap_or(0);
    let ddr5_dem = st["ddr5_demotions"].as_u64().unwrap_or(0);
    let proposed = st["prefetch_proposed"].as_u64().unwrap_or(0);
    let submitted = st["prefetch_submitted"].as_u64().unwrap_or(0);
    let used = v["kv_store"]["used_bytes"].as_u64().unwrap_or(0);
    let degraded = v["_child_degraded_warnings"].as_u64().unwrap_or(0);
    if degraded > 0 {
        return Err(format!("{label}: {degraded} tier-degrade warnings in child stderr"));
    }
    if nvme_pages == 0 {
        return Err(format!("{label}: tier did not engage — nvme_pages == 0 at scenario end (pre-release snapshot)"));
    }
    if hbm_dem + ddr5_dem == 0 {
        return Err(format!("{label}: tier did not engage — 0 demotions (hbm={hbm_dem}, ddr5_to_nvme={ddr5_dem})"));
    }
    if proposed + submitted == 0 {
        return Err(format!("{label}: no prefetch activity (proposed={proposed}, submitted={submitted})"));
    }
    if used == 0 {
        return Err(format!("{label}: kv store used_bytes == 0 — no blocks reached NVMe"));
    }
    Ok(json!({
        "nvme_pages": nvme_pages,
        "hbm_demotions": hbm_dem,
        "ddr5_to_nvme_demotions": ddr5_dem,
        "prefetch_proposed": proposed,
        "prefetch_submitted": submitted,
        "store_used_bytes": used,
        "degraded_warnings": degraded,
    }))
}

fn run_gate2_inner(
    opts: &Gate2Opts,
    artifact: &Path,
    exe: &Path,
    receipt: &mut Value,
) -> Result<Value, String> {
    let mut summary_rows: Vec<String> = Vec::new();

    // -- 0. inputs + placement rule --
    if !opts.model.is_file() {
        return Err(format!("--model missing: {}", opts.model.display()));
    }
    let (kv_canon, kv_dev) = g2_check_placement(&opts.kv_dir)?;
    receipt["kv_dir"] = json!({ "path": kv_canon, "df_source": kv_dev });
    let model_sha = digest_to_hex(&sha256_file_head4m(&opts.model)?);
    let ledger_sha = digest_to_hex(&sha256_bytes(V72_LEDGER_TEXT.as_bytes()));
    receipt["identity"] = json!({
        "model_path": opts.model.to_string_lossy(),
        "model_sha256_head4m": model_sha,
        "ledger_sha256": ledger_sha,
    });

    // -- 1. preflight: refuse while any GPU holds VRAM (harness never stops
    //       services; the operator opens the window per the approved plan) --
    let (vram, vram_err) = g2_vram_snapshot();
    receipt["preflight_vram_mib"] = json!(vram);
    if let Some(e) = &vram_err {
        receipt["vram_error"] = json!(e);
    }
    if vram.is_empty() {
        return Err(format!(
            "preflight: NVML snapshot empty{} — no GPUs visible; the 125B Tri harness needs 3",
            match &vram_err {
                Some(e) => format!(" ({e})"),
                None => String::new(),
            }
        ));
    }
    if vram.iter().any(|&m| m >= G2_IDLE_THRESHOLD_MIB) {
        receipt["refused"] = json!(true);
        return Err(format!(
            "preflight REFUSED: GPU VRAM resident {vram:?} MiB (>= {G2_IDLE_THRESHOLD_MIB}). \
             Stop the resident GPU service in the human-approved window, then re-run \
             (AGENTS.md: the harness never stops host services itself)."
        ));
    }
    if vram.len() < 3 {
        return Err(format!("preflight: {} GPUs online — the Tri 125B harness needs 3", vram.len()));
    }
    receipt["gpus"] = json!(vram.len());
    println!("[Gate 2 preflight] GPUs idle: {vram:?} MiB | {} GPUs | kv dir {kv_canon} ({kv_dev})", vram.len());

    let sample_steps = sample_step_indices(opts.decode);

    // -- A1/A2/A3: runs x {off, control, on}, standard scenario --
    let mut off_tps: Vec<f64> = Vec::new();
    let mut control_tps: Vec<f64> = Vec::new();
    let mut on_tps: Vec<f64> = Vec::new();
    let mut on_decode_ms: Vec<f64> = Vec::new();
    let mut on_planners: Vec<Value> = Vec::new();
    let mut on_counters: Vec<Value> = Vec::new();
    let mut a1_trials: Vec<Value> = Vec::new();
    let mut engagement_rows: Vec<Value> = Vec::new();
    let mut off_graph_replays: Vec<u64> = Vec::new();

    for trial in 1..=opts.runs {
        g2_assert_idle(&format!("pre-trial-{trial}"))?;
        let mut toks: Vec<(String, Vec<u32>)> = Vec::new();
        let mut per_trial = json!({ "trial": trial });
        for config in ["off", "control", "on"] {
            let run_id = format!("{config}-t{trial}");
            let cfg = g2_child_cfg(
                opts, &model_sha, &ledger_sha, config, "standard",
                &run_id, opts.ctx, opts.decode, &sample_steps, json!({}),
            );
            let v = spawn_child_g2(exe, &cfg)?;
            let t = json_u32_vec(&v["tokens"]);
            toks.push((config.to_string(), t));
            let tps = v["decode_tok_s"].as_f64().unwrap_or(0.0);
            match config {
                "off" => off_tps.push(tps),
                "control" => control_tps.push(tps),
                _ => {
                    on_tps.push(tps);
                    on_decode_ms.push(v["decode_ms"].as_f64().unwrap_or(0.0));
                    // Pre-release snapshot: `unregister_branch` subtracts
                    // residency/NVMe counts on release, so the post-run
                    // snapshot cannot evidence engagement or tier counts.
                    on_planners.push(v["planner_stats_at_end_of_scenario"].clone());
                    on_counters.push(json!({
                        "run_id": run_id,
                        "kv_pages_hydrated_from_ddr5": v["kv_pages_hydrated_from_ddr5"],
                        "kv_pages_spilled_to_ddr5": v["kv_pages_spilled_to_ddr5"],
                        "kv_store": v["kv_store"],
                    }));
                }
            }
            per_trial[config] = v;
        }

        // A1 per trial (V74 revision, pre-registered in V72.md before run 2):
        // the HARD pair is ON-vs-CONTROL — the structural losslessness pair
        // (same CPU-orchestrated selection path; the tier only changes where
        // bytes come from). Gate-2 run 1 falsified cross-config token
        // identity: the static graph's in-graph selection kernel
        // (`qsa_select_top_k_sm120`: `sc>0?sc:0` clamp + ascending tie-break)
        // and the CPU selector (`select_top_qsa_blocks`: total_cmp +
        // higher-index tie-break) keep different boundary sets at sparse
        // lengths and flipped a greedy token at step 106 — a pre-existing
        // engine property, not a tier property. OFF-pair tokens and logits
        // are recorded informationally. Engagement runs FIRST so a vacuous ON
        // trial fails with the right diagnosis (run 1 let A1 mask it).
        let get = |name: &str| toks.iter().find(|(n, _)| n == name).map(|(_, t)| t.clone()).unwrap_or_default();
        let (t_off, t_ctl, t_on) = (get("off"), get("control"), get("on"));
        let engagement = g2_check_engagement(&per_trial["on"], &format!("A1 on-run t{trial}"))?;
        engagement_rows.push(engagement);
        check_token_parity(&t_ctl, &t_on, &format!("A1 trial {trial} ON vs CONTROL"))?;
        let off_vs_ctl = token_diff_info(&t_off, &t_ctl);
        let off_vs_on = token_diff_info(&t_off, &t_on);

        let mut worst_ctl = 0.0f32;
        let mut info_on_off = 0.0f32;
        let mut info_ctl_off = 0.0f32;
        let mut logit_len = 0usize;
        for s in &sample_steps {
            let f_on = artifact.join(format!("gate2-logits-on-t{trial}-s{s}.bin"));
            let f_ctl = artifact.join(format!("gate2-logits-control-t{trial}-s{s}.bin"));
            let f_off = artifact.join(format!("gate2-logits-off-t{trial}-s{s}.bin"));
            let (len, d1) = check_logit_pair_files(&f_on, &f_ctl, &format!("A1 trial {trial} step {s} ON vs CONTROL"))?;
            worst_ctl = worst_ctl.max(d1);
            let v_on = read_f32_le(&f_on)?;
            let v_ctl = read_f32_le(&f_ctl)?;
            let v_off = read_f32_le(&f_off)?;
            info_on_off = info_on_off.max(
                g2_strict_logit_diff(&v_on, &v_off, &format!("A1 trial {trial} step {s} ON vs OFF (informational)"))?,
            );
            info_ctl_off = info_ctl_off.max(
                g2_strict_logit_diff(&v_ctl, &v_off, &format!("A1 trial {trial} step {s} CONTROL vs OFF (informational)"))?,
            );
            logit_len = len;
        }
        if logit_len != G2_VOCAB_EXPECTED {
            return Err(format!(
                "A1 trial {trial}: sampled logit len {logit_len} != expected vocab {G2_VOCAB_EXPECTED}"
            ));
        }
        off_graph_replays.push(per_trial["off"]["graph_replays"]["min"].as_u64().unwrap_or(0));
        per_trial["a1"] = json!({
            "tokens_on_vs_control_identical": true,
            "token_count": t_on.len(),
            "tokens_sha256": { "off": tokens_sha256(&t_off), "control": tokens_sha256(&t_ctl), "on": tokens_sha256(&t_on) },
            "tokens_off_vs_control_informational": off_vs_ctl,
            "tokens_off_vs_on_informational": off_vs_on,
            "sample_steps": sample_steps,
            "logit_len": logit_len,
            "on_vs_control_max_abs_diff": worst_ctl,
            "on_vs_off_logit_delta_informational": info_on_off,
            "control_vs_off_logit_delta_informational": info_ctl_off,
            "note": "hard pair: ON-vs-CONTROL tokens + 0.0 sampled logits (structural losslessness); OFF pairs recorded informationally — the graph-vs-CPU sparse-length selection divergence is a pre-existing engine property (V72.md, Gate-2 run 1)",
            "graph_replays_min_per_stage": {
                "off": per_trial["off"]["graph_replays"]["min"],
                "control": per_trial["control"]["graph_replays"]["min"],
                "on": per_trial["on"]["graph_replays"]["min"],
            },
        });
        a1_trials.push(per_trial);
        g2_assert_idle(&format!("post-trial-{trial}"))?;
    }
    receipt["a1"] = json!({
        "trials": opts.runs,
        "rows": a1_trials,
        "tokens_on_vs_control_identical": true,
        "on_vs_control_logit_max_abs_diff": 0.0,
        "scope_note": "V74 revision (pre-registered in V72.md before run 2): hard token identity + 0.0 sampled logits for ON-vs-CONTROL only; OFF-pair tokens and logits are recorded informationally — Gate-2 run 1 showed the static graph and the CPU selector keep different QSA boundary sets at sparse lengths (pre-existing engine property, token flip at step 106)",
    });
    // Run-2 postmortem: the console summary must reflect the receipt rows —
    // the hard pair is ON-vs-CONTROL; the OFF pairs are informational and
    // their first-diff is reported as measured, never as an equality claim.
    let off_first_diff = a1_trials
        .first()
        .and_then(|r| r["a1"]["tokens_off_vs_control_informational"]["first_diff"].as_u64());
    let off_token_label = match off_first_diff {
        Some(d) => format!("first diff at step {d}"),
        None => "sequences equal".to_string(),
    };
    summary_rows.push(format!(
        "[Gate 2 A1 PASS] tokens ON==CONTROL across {} trials ({} tokens each, hard); ON-vs-CONTROL sampled logits ({} steps x {G2_VOCAB_EXPECTED}) max_abs_diff=0.000e0 (hard); OFF pairs informational ({off_token_label}; graph-vs-CPU selection path, pre-existing); tier engagement proven on every ON trial",
        opts.runs,
        opts.decode,
        sample_steps.len(),
    ));
    println!("{}", summary_rows.last().unwrap());

    // -- A2: tier counters with pre-registered sanity bounds --
    let mut a2_rows: Vec<Value> = Vec::new();
    for (i, ps) in on_planners.iter().enumerate() {
        let row = check_counter_sanity(ps, on_decode_ms[i], &format!("A2 on-run t{}", i + 1))?;
        a2_rows.push(json!({
            "trial": i + 1,
            "bounds": row,
            "engine_counters": on_counters[i],
            "below_quota_floor_steps": ps["below_quota_floor_steps"],
            "demotions": { "hbm": ps["hbm_demotions"], "ddr5_to_nvme": ps["ddr5_demotions"] },
            "promotions": ps["promotions"],
        }));
    }
    receipt["a2"] = json!({ "rows": a2_rows, "tier_engagement": engagement_rows });
    let a0 = &a2_rows[0]["bounds"];
    summary_rows.push(format!(
        "[Gate 2 A2 PASS] counters in pre-registered bounds: hit_rate={:.3} (staging={} sync={}), sync_stall_us={} <= bound {}, below_quota_floor_steps={}; tier engagement proven on {} ON trial(s) (nvme_pages/demotions/prefetch/store-bytes > 0, 0 degrade warnings)",
        a0["prefetch_hit_rate"].as_f64().unwrap_or(0.0),
        a0["hydrate_from_staging"].as_u64().unwrap_or(0),
        a0["hydrate_sync"].as_u64().unwrap_or(0),
        a0["sync_stall_us"].as_u64().unwrap_or(0),
        a0["stall_bound_us"].as_u64().unwrap_or(0),
        receipt["a2"]["rows"][0]["below_quota_floor_steps"].as_u64().unwrap_or(0),
        engagement_rows.len(),
    ));
    println!("{}", summary_rows.last().unwrap());

    // -- A3: decode tok/s medians + like-for-like ratios (recorded, not a
    //       speedup claim; CONTROL isolates the graph-path disable) --
    let med_off = median_f64(&off_tps);
    let med_control = median_f64(&control_tps);
    let med_on = median_f64(&on_tps);
    if med_off <= 0.0 || med_control <= 0.0 || med_on <= 0.0 {
        return Err(format!("A3: non-positive median tok/s (off={med_off}, control={med_control}, on={med_on})"));
    }
    // V72 review finding 1: the "graph-path effect" label for CONTROL/OFF is
    // only meaningful if OFF actually replayed the static graph (hot-cache
    // gated) — the graph_replays telemetry proves or disproves it per trial.
    let graph_path_proven = !off_graph_replays.is_empty() && off_graph_replays.iter().all(|&g| g > 0);
    let a3_note = if graph_path_proven {
        "OFF engaged the static graph in every trial (graph_replays > 0), so CONTROL/OFF isolates the graph-path disable; ON slower when the working set exceeds the HBM budget is the pre-registered expectation — ratio documents the regime, no speedup claim"
    } else {
        "OFF did NOT replay the static graph in every trial (hot-cache gated, graph_replays telemetry in rows) — CONTROL/OFF is then NOT a proven graph-path effect; ratios recorded, not interpreted"
    };
    receipt["a3"] = json!({
        "runs_per_config": opts.runs,
        "median_tok_s": { "off": med_off, "control": med_control, "on": med_on },
        "all_tok_s": { "off": off_tps, "control": control_tps, "on": on_tps },
        "control_over_off_graph_path_effect": med_control / med_off,
        "on_over_control_tier_effect": med_on / med_control,
        "off_graph_replays_min_per_stage": off_graph_replays,
        "graph_path_proven": graph_path_proven,
        "note": a3_note,
    });
    summary_rows.push(format!(
        "[Gate 2 A3] decode tok/s medians (N={}): OFF={med_off:.1} CONTROL={med_control:.1} ON={med_on:.1} | CONTROL/OFF={:.3} (graph-path effect {}proven) | ON/CONTROL={:.3} (tier effect) — recorded, not a speedup claim",
        opts.runs, med_control / med_off,
        if graph_path_proven { "" } else { "NOT " },
        med_on / med_control,
    ));
    println!("{}", summary_rows.last().unwrap());

    // -- A4: capacity beyond DDR5 — multi-branch + measured dedup + parity --
    g2_assert_idle("pre-a4")?;
    let mb_on = spawn_child_g2(
        exe,
        &g2_child_cfg(opts, &model_sha, &ledger_sha, "on", "multibranch", "a4-on", opts.ctx, opts.decode, &sample_steps, json!({ "branch_decode": 64 })),
    )?;
    g2_assert_idle("pre-a4-control")?;
    let mb_ctl = spawn_child_g2(
        exe,
        &g2_child_cfg(opts, &model_sha, &ledger_sha, "control", "multibranch", "a4-control", opts.ctx, opts.decode, &sample_steps, json!({ "branch_decode": 64 })),
    )?;
    let c1_on = json_u32_vec(&mb_on["tokens_c1"]);
    let c1_ctl = json_u32_vec(&mb_ctl["tokens_c1"]);
    let c2_on = json_u32_vec(&mb_on["tokens_c2"]);
    let c2_ctl = json_u32_vec(&mb_ctl["tokens_c2"]);
    check_token_parity(&c1_ctl, &c1_on, "A4 branch-1 tokens CONTROL vs ON")?;
    check_token_parity(&c2_ctl, &c2_on, "A4 branch-2 tokens CONTROL vs ON")?;
    let capacity = record_capacity(
        mb_on["store_bytes"].as_u64().unwrap_or(0),
        mb_on["sum_branch_bytes"].as_u64().unwrap_or(0),
        "A4",
    );
    if mb_on["kv_store"]["used_bytes"].as_u64().unwrap_or(0) == 0 {
        return Err("A4: kv_nvme used_bytes == 0 — the tier never received blocks".into());
    }
    // V72 review finding 7 + run-2 postmortem: the store<Σ inequality also
    // holds from HBM+DDR5 residency alone with ZERO dedup, and write-once
    // generation churn makes it invalid as an assertion, so it is recorded
    // as CAPACITY evidence only (never fatal). The dedup evidence is
    // `duplicated_refs` (NVMe blocks referenced by ≥2 branches through
    // inherited Arc handles), asserted non-zero in the child and re-checked
    // here. `store_bytes` is this child's loaded-session total (per-process
    // accounting), so the ratio measures the scenario's write amplification.
    let dedup_shared = mb_on["dedup"].clone();
    let duplicated_refs = dedup_shared["duplicated_refs"].as_u64().unwrap_or(0);
    if duplicated_refs == 0 {
        return Err("A4: duplicated_refs == 0 — no dedup evidence (child-side check should have caught this)".into());
    }
    receipt["a4"] = json!({
        "branches": 2,
        "branch_decode_tokens": 64,
        "parity_vs_ddr5_only": true,
        "tokens_c1_sha256": mb_on["tokens_c1_sha256"],
        "tokens_c2_sha256": mb_on["tokens_c2_sha256"],
        "dedup_shared_blocks": dedup_shared,
        "capacity_record": capacity,
        "session_files": mb_on["session_files"],
        "planner_stats_at_measure": mb_on["planner_stats_at_measure"],
        "note": "fork = the O(1) CoW checkpoint primitive; dedup evidence = duplicated_refs (shared prefix blocks referenced by ≥2 branches, written once under the owner's session); the store-vs-Σ ratio is an informational capacity record — write-once generation churn re-spills demoted pages under fresh keys, so the stored bytes measure write amplification, not duplicate live pages",
    });
    summary_rows.push(format!(
        "[Gate 2 A4 PASS] 2-branch multibranch: parity vs DDR5-only run identical; measured dedup: {duplicated_refs} duplicated block references (p∩c1={}, p∩c2={}, distinct union={}); capacity recorded (informational, write amplification): store={} B vs Σ branch={} B (below_sum={}) | session_files={}",
        dedup_shared["shared_p_c1"].as_u64().unwrap_or(0),
        dedup_shared["shared_p_c2"].as_u64().unwrap_or(0),
        dedup_shared["distinct_union"].as_u64().unwrap_or(0),
        capacity["store_bytes"].as_u64().unwrap_or(0),
        capacity["sum_branch_bytes"].as_u64().unwrap_or(0),
        capacity["store_below_sum"].as_bool().unwrap_or(false),
        mb_on["session_files"].as_u64().unwrap_or(0),
    ));
    println!("{}", summary_rows.last().unwrap());

    // -- A5: CoW fork/mutate/rollback with SpilledNvme present --
    g2_assert_idle("pre-a5")?;
    let cow = spawn_child_g2(
        exe,
        &g2_child_cfg(opts, &model_sha, &ledger_sha, "on", "cow", "a5-cow", opts.ctx, opts.decode, &sample_steps, json!({})),
    )?;
    let cow_diff = cow["cow_diff"].as_f64().unwrap_or(-1.0);
    if cow_diff != 0.0 {
        return Err(format!("A5: CoW rollback logit diff {cow_diff:.3e} != 0.0"));
    }
    let logit_len = cow["logit_len"].as_u64().unwrap_or(0) as usize;
    if logit_len != G2_VOCAB_EXPECTED {
        return Err(format!("A5: logit len {logit_len} != expected vocab {G2_VOCAB_EXPECTED}"));
    }
    let keys_before = cow["keys_before"].as_u64().unwrap_or(0);
    let crc_ok = cow["crc_ok"].as_u64().unwrap_or(0);
    if keys_before == 0 || crc_ok != keys_before {
        return Err(format!("A5: NVMe CRC re-verify incomplete: {crc_ok}/{keys_before}"));
    }
    receipt["a5"] = json!({
        "cow_diff": cow_diff,
        "logit_len": logit_len,
        "nvme_keys_before_cycle": keys_before,
        "nvme_keys_after_cycle": cow["keys_after"],
        "crc_reverified": crc_ok,
        "leaked_slabs": cow["live_slabs_after"],
        "note": "parent NVMe blocks re-read CRC-clean after mutate+rollback; write-once keys make mutation impossible by construction",
    });
    summary_rows.push(format!(
        "[Gate 2 A5 PASS] CoW fork/mutate/rollback with {keys_before} SpilledNvme pages: cow_diff=0.000e0 on {G2_VOCAB_EXPECTED} logits, {crc_ok}/{keys_before} parent NVMe blocks CRC-reverified, 0 leaked slabs",
    ));
    println!("{}", summary_rows.last().unwrap());

    // -- A6: cache identity + stale-flip refusal + sampled block hashes --
    let manifest_path = opts.kv_dir.join("manifest.json");
    let mraw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("A6: read manifest {}: {e}", manifest_path.display()))?;
    let mv: Value = serde_json::from_str(&mraw).map_err(|e| format!("A6: parse manifest: {e}"))?;
    if mv["magic"].as_str() != Some("ASKVKV1") || mv["version"].as_u64() != Some(1) {
        return Err(format!("A6: manifest magic/version unexpected: {mv:?}"));
    }
    if mv["block_bytes"].as_u64() != Some(KV_BLOCK_BYTES as u64) {
        return Err(format!("A6: manifest block_bytes {} != {KV_BLOCK_BYTES}", mv["block_bytes"]));
    }
    if mv["model_sha256"].as_str() != Some(model_sha.as_str()) {
        return Err(format!(
            "A6: manifest model_sha256 {} != run {}",
            mv["model_sha256"].as_str().unwrap_or("?"), model_sha
        ));
    }
    if mv["ledger_sha256"].as_str() != Some(ledger_sha.as_str()) {
        return Err(format!(
            "A6: manifest ledger_sha256 {} != run {}",
            mv["ledger_sha256"].as_str().unwrap_or("?"), ledger_sha
        ));
    }
    let stale_err = match NvmeKvBlockStore::open(
        &opts.kv_dir,
        &model_sha,
        &format!("stale-flip-{ledger_sha}"),
        NvmeStoreConfig::default(),
    ) {
        Ok(_) => return Err("A6: stale-manifest flip was NOT refused".into()),
        Err(e) => e,
    };
    if !stale_err.contains("stale") {
        return Err(format!("A6: stale-flip error unexpected: {stale_err}"));
    }
    let mut samples: Vec<Value> = Vec::new();
    let sess_dir = opts.kv_dir.join("sessions");
    if sess_dir.is_dir() {
        use std::io::Read;
        let mut entries: Vec<Value> = session_listing(&opts.kv_dir)?;
        entries.truncate(6);
        for e in &entries {
            let name = e["file"].as_str().unwrap_or("");
            let p = sess_dir.join(name);
            let mut f = fs::File::open(&p).map_err(|e| format!("A6: open {name}: {e}"))?;
            let mut head = vec![0u8; 1024 * 1024];
            let n = f.read(&mut head).map_err(|e| format!("A6: read {name}: {e}"))?;
            head.truncate(n);
            samples.push(json!({
                "file": name,
                "bytes": e["bytes"],
                "head1m_sha256": digest_to_hex(&sha256_bytes(&head)),
            }));
        }
    }
    receipt["a6"] = json!({
        "manifest": {
            "magic": mv["magic"], "version": mv["version"], "block_bytes": mv["block_bytes"],
            "model_sha256": mv["model_sha256"], "ledger_sha256": mv["ledger_sha256"],
            "matches_run_identity": true,
        },
        "stale_flip_refused": stale_err,
        "sample_block_hashes": samples,
        "fallback_note": "stale-manifest refusal → planner None → legacy DDR5-only path (askel_main warns and continues); that path's parity is the A1 OFF/CONTROL tokens",
    });
    summary_rows.push(format!(
        "[Gate 2 A6 PASS] manifest identity matches run (model head-4MiB sha {model_sha}…, ledger sha {ledger_sha}…); stale flip refused: {stale_err}; {} sampled session-file hashes recorded",
        samples.len(),
    ));
    println!("{}", summary_rows.last().unwrap());

    // -- A7: quota-floor probe (4K ctx; documented degradation, not pass/fail) --
    let (a7_on_ms, a7_off_ms, a7_below_floor) = if opts.ctx == 4096 {
        let on_step: Vec<f64> = on_decode_ms.iter().map(|ms| ms / (opts.decode - 1) as f64).collect();
        let off_step: Vec<f64> = {
            let mut v = Vec::new();
            for t in &a1_trials {
                v.push(t["off"]["decode_ms"].as_f64().unwrap_or(0.0) / (opts.decode - 1) as f64);
            }
            v
        };
        let below: u64 = on_planners
            .iter()
            .map(|p| p["below_quota_floor_steps"].as_u64().unwrap_or(0))
            .sum();
        (median_f64(&on_step), median_f64(&off_step), below)
    } else {
        g2_assert_idle("pre-a7-on")?;
        let on = spawn_child_g2(
            exe,
            &g2_child_cfg(opts, &model_sha, &ledger_sha, "on", "standard", "a7-on", 4096, opts.decode, &sample_steps, json!({})),
        )?;
        g2_assert_idle("pre-a7-off")?;
        let off = spawn_child_g2(
            exe,
            &g2_child_cfg(opts, &model_sha, &ledger_sha, "off", "standard", "a7-off", 4096, opts.decode, &sample_steps, json!({})),
        )?;
        let on_step = on["decode_ms"].as_f64().unwrap_or(0.0) / (opts.decode - 1) as f64;
        let off_step = off["decode_ms"].as_f64().unwrap_or(0.0) / (opts.decode - 1) as f64;
        let below = on["planner_stats"]["below_quota_floor_steps"].as_u64().unwrap_or(0);
        receipt["a7_dedicated_runs"] = json!({ "on": on["decode_ms"], "off": off["decode_ms"] });
        (on_step, off_step, below)
    };
    if a7_below_floor == 0 {
        return Err(
            "A7: below_quota_floor_steps == 0 — the 4K trial never went below the 8K-token/request floor; receipt invalid".into(),
        );
    }
    if a7_off_ms <= 0.0 {
        return Err("A7: OFF step time non-positive".into());
    }
    let ratio = a7_on_ms / a7_off_ms;
    receipt["a7"] = json!({
        "ctx": 4096,
        "reused_main_runs": opts.ctx == 4096,
        "on_step_ms_median": a7_on_ms,
        "off_step_ms_median": a7_off_ms,
        "step_time_ratio_on_over_off": ratio,
        "below_quota_floor_steps": a7_below_floor,
        "note": "documented degradation receipt, not pass/fail (paper: 3.8–5.6× below the floor; single-drive Askel expectation recorded, not assumed)",
    });
    summary_rows.push(format!(
        "[Gate 2 A7] 4K-ctx quota-floor probe: below_quota_floor_steps={a7_below_floor}; step-time ratio ON/OFF={ratio:.2}× (recorded degradation, not pass/fail)",
    ));
    println!("{}", summary_rows.last().unwrap());

    // -- A8: kill -9 mid-decode → restart → corrupt canary is a miss --
    // V72 review finding 4: the canary session is per-run unique, so a second
    // window run within the 24h orphan window never collides with a prior
    // (possibly corrupted) canary. Finding 5: the victim's stderr goes to a
    // FILE — a piped stderr that nobody drains during the progress loop can
    // overflow the pipe and hang the child.
    let canary_session: u64 = {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        nanos ^ ((std::process::id() as u64) << 32)
    };
    g2_assert_idle("pre-a8-victim")?;
    let vcfg = g2_child_cfg(
        opts, &model_sha, &ledger_sha, "on", "victim", "a8-victim", 2048, 128, &sample_steps,
        json!({ "progress_every": 16, "canary": true, "canary_session": canary_session }),
    );
    let victim_stderr_path =
        artifact.join(format!("gate2-a8-victim-{}.stderr.log", std::process::id()));
    let victim_stderr_file = fs::File::create(&victim_stderr_path)
        .map_err(|e| format!("A8: create victim stderr log: {e}"))?;
    let mut victim = Command::new(exe)
        .arg("--child-gate2")
        .arg(vcfg.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(victim_stderr_file))
        .spawn()
        .map_err(|e| format!("A8: spawn victim child: {e}"))?;
    let stdout = victim.stdout.take().ok_or("A8: victim stdout missing")?;
    let mut victim_prefix: Vec<u32> = Vec::new();
    let mut reached_kill_point = false;
    // The reader stays ALIVE until after the kill: dropping it first would
    // expose the victim to EPIPE on its next progress println! (a Rust
    // `println!` write failure panics), polluting the panic check below.
    let mut lines = BufReader::new(stdout).lines();
    while let Some(line) = lines.next() {
        let line = line.map_err(|e| format!("A8: read victim stdout: {e}"))?;
        if let Some(rest) = line.strip_prefix("V72_PROGRESS:") {
            let v: Value = serde_json::from_str(rest).map_err(|e| format!("A8: progress parse: {e}"))?;
            victim_prefix = json_u32_vec(&v["prefix"]);
            if victim_prefix.len() >= 64 {
                reached_kill_point = true;
                break;
            }
        }
    }
    if !reached_kill_point {
        let _ = victim.wait();
        drop(lines);
        let stderr_log = fs::read_to_string(&victim_stderr_path).unwrap_or_default();
        return Err(format!(
            "A8: victim ended before the 64-token kill point:\n--- stderr log ({}) ---\n{stderr_log}",
            victim_stderr_path.display()
        ));
    }
    victim.kill().map_err(|e| format!("A8: kill victim: {e}"))?;
    let victim_status = victim.wait().map_err(|e| format!("A8: wait victim after kill: {e}"))?;
    drop(lines);
    let victim_stderr = fs::read_to_string(&victim_stderr_path).unwrap_or_default();
    if victim_stderr.contains("panicked") {
        return Err(format!(
            "A8: victim child panicked before the kill point:\n{victim_stderr}"
        ));
    }
    let victim_degraded = victim_stderr
        .lines()
        .filter(|l| l.contains("degraded to DDR5-only"))
        .count();
    if victim_degraded > 0 {
        return Err(format!(
            "A8: victim degraded the tier to DDR5-only ({victim_degraded} warnings) — the durability receipt would not prove NVMe-tier behavior:\n{victim_stderr}"
        ));
    }
    println!(
        "[Gate 2 A8] victim SIGKILLed at {} tokens (exit code {:?}, success {}, degrade warnings {}, stderr log {})",
        victim_prefix.len(),
        victim_status.code(),
        victim_status.success(),
        victim_degraded,
        victim_stderr_path.display(),
    );

    // Corrupt the canary block behind the store's back (simulates a torn
    // write): flip a payload byte at block midpoint.
    let canary_payload = opts
        .kv_dir
        .join("sessions")
        .join(format!("{:016x}.payload", canary_session));
    if !canary_payload.is_file() {
        return Err(format!(
            "A8: canary payload missing at {} — the victim never wrote it",
            canary_payload.display()
        ));
    }
    let mut raw = fs::read(&canary_payload).map_err(|e| format!("A8: read canary: {e}"))?;
    if raw.len() <= KV_BLOCK_BYTES / 2 {
        return Err(format!("A8: canary payload unexpectedly short: {} B", raw.len()));
    }
    raw[KV_BLOCK_BYTES / 2] ^= 0xFF;
    fs::write(&canary_payload, &raw).map_err(|e| format!("A8: corrupt canary: {e}"))?;
    let sessions_before = session_listing(&opts.kv_dir)?;

    // Restart: fresh process, fresh per-process session entropy → the torn
    // victim session is never referenced again (V73 orphan semantics); the
    // tier re-initializes and the run regenerates from scratch.
    g2_assert_idle("pre-a8-restart")?;
    let rcfg = g2_child_cfg(
        opts, &model_sha, &ledger_sha, "on", "restart", "a8-restart", 2048, 128, &sample_steps,
        json!({}),
    );
    let rout = Command::new(exe)
        .arg("--child-gate2")
        .arg(rcfg.to_string())
        .output()
        .map_err(|e| format!("A8: spawn restart child: {e}"))?;
    let rstderr = String::from_utf8_lossy(&rout.stderr).to_string();
    if !rout.status.success() {
        return Err(format!(
            "A8: restart child failed:\n{}\n{rstderr}",
            String::from_utf8_lossy(&rout.stdout),
        ));
    }
    let rstdout = String::from_utf8_lossy(&rout.stdout).to_string();
    let rline = rstdout
        .lines()
        .find_map(|l| l.strip_prefix("V72_TRI_JSON:"))
        .ok_or("A8: restart child produced no V72_TRI_JSON")?;
    let restart: Value =
        serde_json::from_str(rline).map_err(|e| format!("A8: restart JSON parse: {e}"))?;
    if rstderr.contains("panicked") {
        return Err(format!("A8: restart child panicked:\n{rstderr}"));
    }
    // V72 review finding 3: a degraded restart proves nothing about the
    // NVMe tier — fail loudly instead of banking the receipt.
    let degraded = rstderr.lines().filter(|l| l.contains("degraded to DDR5-only")).count();
    if degraded > 0 {
        return Err(format!(
            "A8: restart child degraded the tier to DDR5-only ({degraded} warnings):\n{rstderr}"
        ));
    }
    let r_tokens = json_u32_vec(&restart["tokens"]);
    let cmp_len = victim_prefix.len().min(64);
    // V72 review finding 5: guard the slices — a short token list is an Err,
    // not a panic (a panic here would skip the receipt write).
    if victim_prefix.len() < cmp_len || r_tokens.len() < cmp_len {
        return Err(format!(
            "A8: token lists too short for the {cmp_len}-token compare (victim {}, restart {})",
            victim_prefix.len(),
            r_tokens.len(),
        ));
    }
    check_token_parity(
        &victim_prefix[..cmp_len],
        &r_tokens[..cmp_len],
        "A8 restart prefix vs victim (pre-kill deterministic greedy)",
    )?;
    let restart_engagement = g2_check_engagement(&restart, "A8 restart")?;
    if restart["kv_store"]["used_bytes"].as_u64().unwrap_or(0) == 0 {
        return Err("A8: restart re-initialized the store with 0 used bytes".into());
    }

    // Parent-side store probe: the corrupted canary is a miss (CRC) and the
    // index still knows it. Wording correction (review finding 4): every
    // store open age-sweeps >24h orphans, so "non-destructive" here means
    // "touches no other session" — the probe additionally drops its OWN
    // canary session so a second window run within 24h starts clean.
    let probe = open_store(
        &opts.kv_dir,
        &model_sha,
        &ledger_sha,
        NvmeStoreConfig::default(),
    )?;
    let canary_key = block_key(canary_session, 0, 0, 0);
    if !probe.contains(&canary_key) {
        return Err("A8: canary key vanished after crash/restart".into());
    }
    let mut buf = vec![0u8; KV_BLOCK_BYTES];
    // Review nit (same class as finding 5): an unexpected Ok must land in the
    // receipt as an Err, not a panic that skips the receipt write.
    let cerr = match probe.read_into(&canary_key, &mut buf) {
        Ok(()) => {
            return Err(
                "A8: corrupted canary read SUCCEEDED — CRC not enforced (expected a corrupt miss)".to_string(),
            )
        }
        Err(e) => e,
    };
    if !cerr.contains("corrupt") {
        return Err(format!("A8: corrupted canary not surfaced as corrupt: {cerr}"));
    }
    let sessions_after = session_listing(&opts.kv_dir)?;
    probe
        .drop_session(canary_session)
        .map_err(|e| format!("A8: canary cleanup drop_session: {e}"))?;
    if probe.contains(&canary_key) {
        return Err("A8: canary survived drop_session cleanup — a second run would collide".into());
    }
    receipt["a8"] = json!({
        "killed_at_tokens": victim_prefix.len(),
        "kill_signal": "SIGKILL (std::process::Child::kill)",
        "victim_exit_code": victim_status.code(),
        "victim_stderr_log": victim_stderr_path.to_string_lossy(),
        "victim_tier_degraded_warnings": victim_degraded,
        "canary_session": canary_session,
        "canary_corrupted_byte_offset": KV_BLOCK_BYTES / 2,
        "corrupt_read_error": cerr,
        "canary_index_retained": true,
        "canary_dropped_after_probe": true,
        "restart_tokens": r_tokens.len(),
        "restart_prefix_matches_victim": true,
        "restart_prefix_len": cmp_len,
        "restart_panics": 0,
        "restart_tier_degraded_warnings": degraded,
        "restart_engagement": restart_engagement,
        "restart_used_bytes": restart["kv_store"]["used_bytes"],
        "sessions_before_restart": sessions_before,
        "sessions_after_restart": sessions_after,
        "note": "ledger-replay fallback: KV is a regenerable cache (VISION.md:71) — the restart re-spilled under a fresh per-process session; the torn victim session is never referenced again (V73 orphan semantics; open-time sweep reclaims >24h orphans)",
    });
    summary_rows.push(format!(
        "[Gate 2 A8 PASS] kill -9 at {} tokens → restart: tier re-engaged ({} NVMe pages), {cmp_len}-token prefix identical, corrupt canary (session {canary_session:016x}) surfaced as miss ({cerr}) and dropped, 0 panics, 0 degrade warnings",
        victim_prefix.len(),
        restart_engagement["nvme_pages"].as_u64().unwrap_or(0),
    ));
    println!("{}", summary_rows.last().unwrap());

    // -- A9: post-exit VRAM (house invariant) --
    let (post_vram, post_err) = g2_vram_snapshot();
    if let Some(e) = &post_err {
        return Err(format!("A9: post-exit NVML snapshot failed: {e}"));
    }
    if post_vram.iter().any(|&m| m >= G2_IDLE_THRESHOLD_MIB) {
        return Err(format!(
            "A9: post-exit VRAM {post_vram:?} MiB >= {G2_IDLE_THRESHOLD_MIB} (house invariant expects [0,0,0]-class)"
        ));
    }
    let exact_zero = post_vram.iter().all(|&m| m == 0);
    receipt["a9"] = json!({
        "postflight_vram_mib": post_vram,
        "idle_threshold_mib": G2_IDLE_THRESHOLD_MIB,
        "exact_zero": exact_zero,
    });
    summary_rows.push(format!(
        "[Gate 2 A9 PASS] post-exit VRAM {post_vram:?} MiB (exact zeros: {exact_zero}; house idle threshold {G2_IDLE_THRESHOLD_MIB} MiB)",
    ));
    println!("{}", summary_rows.last().unwrap());

    receipt["harness_loc_cap"] = run_harness_loc_cap()?;
    receipt["summary"] = json!(summary_rows);
    Ok(json!({ "summary_rows": summary_rows.len() }))
}

fn run_gate2(opts: &Gate2Opts, artifact: &Path) -> Result<(), String> {
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let mut receipt = json!({
        "milestone": "V72",
        "mode": "gate2",
        "artifact_dir": artifact.to_string_lossy(),
        "passed": false,
    });
    let result = run_gate2_inner(opts, artifact, &exe, &mut receipt);
    receipt["total_ms"] = json!(t0.elapsed().as_secs_f64() * 1000.0);
    match &result {
        Ok(_) => receipt["passed"] = json!(true),
        Err(e) => {
            receipt["error"] = json!(e);
        }
    }
    let receipt_path = artifact.join("receipt.json");
    fs::write(
        &receipt_path,
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write receipt: {e}"))?;
    match result {
        Ok(_) => {
            println!(
                "[Gate 2 PASS] A1-A9 | {} ms",
                receipt["total_ms"].as_f64().unwrap_or(0.0) as u64
            );
            println!("=== V72 GATE 2 PASSED (receipt: {}) ===", receipt_path.display());
            Ok(())
        }
        Err(e) => {
            eprintln!("[Gate 2 FAIL] {e}");
            eprintln!("receipt: {}", receipt_path.display());
            Err(e)
        }
    }
}

// -- Gate-2 dry run: CPU-only self-test of the comparison/bound logic --------

fn expect_err<F>(f: F, expect_contains: &str, label: &str) -> Result<String, String>
where
    F: FnOnce() -> Result<Value, String>,
{
    match f() {
        Ok(_) => Err(format!("dry-run {label}: expected rejection but got Ok")),
        Err(e) => {
            if !e.contains(expect_contains) {
                Err(format!("dry-run {label}: error '{e}' lacks '{expect_contains}'"))
            } else {
                Ok(e)
            }
        }
    }
}

fn run_gate2_dry_run(artifact: &Path) -> Result<(), String> {
    let mut checks: Vec<String> = Vec::new();

    // 1. token parity: pass + detected violation.
    let a = vec![1u32, 2, 3, 42];
    check_token_parity(&a, &a, "dry parity")?;
    checks.push("token_parity_pass".into());
    let bad = vec![1u32, 2, 3, 43];
    expect_err(
        || check_token_parity(&a, &bad, "dry").map(|()| json!(null)),
        "differ",
        "token_parity_violation",
    )?;
    checks.push("token_parity_violation_detected".into());

    // 1b. informational token comparator (V74 revision): OFF-pair mismatches
    //     are recorded, never fatal.
    let info = token_diff_info(&a, &bad);
    if info["equal"].as_bool() != Some(false) || info["first_diff"].as_u64() != Some(3) {
        return Err(format!("dry-run token_diff_info wrong: {info}"));
    }
    checks.push("token_diff_info_recorded".into());

    // 2. logit files: identical → 0.0; one-ulp flip → detected.
    let v: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.5 - 128.0).collect();
    let pa = artifact.join("dry-logits-a.bin");
    let pb = artifact.join("dry-logits-b.bin");
    write_f32_le(&pa, &v)?;
    write_f32_le(&pb, &v)?;
    let (len, d) = check_logit_pair_files(&pa, &pb, "dry logits")?;
    if len != 1024 || d != 0.0 {
        return Err(format!("dry-run logit pair: len {len} diff {d}"));
    }
    checks.push("logit_pair_identical_zero".into());
    let mut v2 = v.clone();
    v2[7] = f32::from_bits(v[7].to_bits() + 1); // one ulp
    write_f32_le(&pb, &v2)?;
    expect_err(
        || check_logit_pair_files(&pa, &pb, "dry logits").map(|x| json!(x.1 as f64)),
        "!= 0.0",
        "logit_pair_one_ulp",
    )?;
    checks.push("logit_pair_one_ulp_detected".into());

    // 2b. strict comparator (review finding 2): NaN / inf / length mismatch
    //     are hard violations — bare max_abs_diff_f32 masks NaN and truncates.
    let mut vn = v.clone();
    vn[3] = f32::NAN;
    write_f32_le(&pb, &vn)?;
    expect_err(
        || check_logit_pair_files(&pa, &pb, "dry nan").map(|x| json!(x.1 as f64)),
        "non-finite",
        "logit_nan_detected",
    )?;
    checks.push("logit_nan_detected".into());
    let mut vi = v.clone();
    vi[5] = f32::INFINITY;
    write_f32_le(&pb, &vi)?;
    expect_err(
        || check_logit_pair_files(&pa, &pb, "dry inf").map(|x| json!(x.1 as f64)),
        "non-finite",
        "logit_inf_detected",
    )?;
    checks.push("logit_inf_detected".into());
    let vshort = v[..512].to_vec();
    write_f32_le(&pb, &vshort)?;
    expect_err(
        || check_logit_pair_files(&pa, &pb, "dry len").map(|x| json!(x.1 as f64)),
        "length mismatch",
        "logit_length_mismatch_detected",
    )?;
    checks.push("logit_length_mismatch_detected".into());

    // 3. counter sanity: healthy passes; zero-hit and unbounded-stall detected.
    let healthy = json!({ "hydrate_from_staging": 10, "hydrate_sync": 2, "prefetch_submitted": 12, "sync_stall_us": 500 });
    let row = check_counter_sanity(&healthy, 1000.0, "dry counters")?;
    if (row["prefetch_hit_rate"].as_f64().unwrap_or(-1.0) - 10.0 / 12.0).abs() > 1e-9 {
        return Err("dry-run healthy hit rate wrong".into());
    }
    checks.push("counter_sanity_pass".into());
    let zero_hit = json!({ "hydrate_from_staging": 0, "hydrate_sync": 3, "prefetch_submitted": 5, "sync_stall_us": 10 });
    expect_err(
        || check_counter_sanity(&zero_hit, 1000.0, "dry"),
        "hit rate 0",
        "counter_zero_hit",
    )?;
    checks.push("counter_zero_hit_detected".into());
    let empty = json!({ "hydrate_from_staging": 0, "hydrate_sync": 0, "prefetch_submitted": 5, "sync_stall_us": 0 });
    expect_err(
        || check_counter_sanity(&empty, 1000.0, "dry"),
        "counters empty",
        "counter_empty_hydration",
    )?;
    checks.push("counter_empty_hydration_detected".into());
    let stalled = json!({ "hydrate_from_staging": 1, "hydrate_sync": 1, "prefetch_submitted": 2, "sync_stall_us": 1u64 << 50 });
    expect_err(
        || check_counter_sanity(&stalled, 1000.0, "dry"),
        "unbounded",
        "counter_unbounded_stall",
    )?;
    checks.push("counter_unbounded_stall_detected".into());

    // 4. capacity record (run-2 postmortem): below-sum and above-sum cases
    //    are both recorded and neither is fatal — write-once generation
    //    churn makes the store<Σ inequality informational, while the hard
    //    dedup evidence is the child-side duplicated_refs scan.
    let cap_below = record_capacity(100, 200, "dry capacity below");
    if cap_below["store_below_sum"].as_bool() != Some(true) {
        return Err(format!("dry-run capacity below-sum wrong: {cap_below}"));
    }
    checks.push("capacity_below_sum_recorded".into());
    let cap_above = record_capacity(300, 200, "dry capacity above");
    if cap_above["store_below_sum"].as_bool() != Some(false) {
        return Err(format!("dry-run capacity above-sum wrong: {cap_above}"));
    }
    checks.push("capacity_above_sum_recorded".into());

    // 4b. engagement check (review finding 3): an ON child that did not
    //     provably engage the tier (or degraded mid-run) must be rejected.
    let engaged = json!({
        "planner_stats_at_end_of_scenario": { "nvme_pages": 10, "hbm_demotions": 5, "ddr5_demotions": 3, "prefetch_proposed": 4, "prefetch_submitted": 2 },
        "kv_store": { "used_bytes": 327680 },
        "_child_degraded_warnings": 0,
    });
    g2_check_engagement(&engaged, "dry engagement")?;
    checks.push("engagement_pass".into());
    let degraded_child = json!({
        "planner_stats_at_end_of_scenario": { "nvme_pages": 0, "hbm_demotions": 0, "ddr5_demotions": 0, "prefetch_proposed": 0, "prefetch_submitted": 0 },
        "kv_store": { "used_bytes": 0 },
        "_child_degraded_warnings": 1,
    });
    expect_err(
        || g2_check_engagement(&degraded_child, "dry"),
        "degrade",
        "engagement_degraded_detected",
    )?;
    checks.push("engagement_degraded_detected".into());
    let vacuous_child = json!({
        "planner_stats_at_end_of_scenario": { "nvme_pages": 0, "hbm_demotions": 0, "ddr5_demotions": 0, "prefetch_proposed": 0, "prefetch_submitted": 0 },
        "kv_store": { "used_bytes": 0 },
        "_child_degraded_warnings": 0,
    });
    expect_err(
        || g2_check_engagement(&vacuous_child, "dry"),
        "did not engage",
        "engagement_vacuous_detected",
    )?;
    checks.push("engagement_vacuous_detected".into());

    // 5. median: odd + even.
    if median_f64(&[3.0, 1.0, 2.0]) != 2.0 || (median_f64(&[4.0, 1.0, 3.0, 2.0]) - 2.5).abs() > 1e-12 {
        return Err("dry-run median wrong".into());
    }
    checks.push("median_pass".into());

    // 6. sample-step geometry for the standard decode shape.
    let ss = sample_step_indices(128);
    if ss != vec![0usize, 31, 63, 94, 126] {
        return Err(format!("dry-run sample_step_indices(128) = {ss:?}"));
    }
    checks.push(format!("sample_steps_{ss:?}"));

    // 7. placement rule: hard rejections are deterministic; a data-drive dir
    //    passes when HOME is not on nvme0.
    match g2_check_placement(Path::new("/")) {
        Err(e) if e.contains("must not be `/`") => checks.push("placement_root_rejected".into()),
        other => return Err(format!("dry-run: `/` placement check: {other:?}")),
    }
    let var_dir = Path::new("/var/tmp/askel-v72-dryrun-probe");
    match g2_check_placement(var_dir) {
        Err(e) if e.contains("/var") => checks.push("placement_var_rejected".into()),
        other => {
            let _ = fs::remove_dir_all(var_dir);
            return Err(format!("dry-run: /var placement check: {other:?}"));
        }
    }
    let _ = fs::remove_dir_all(var_dir);
    let home = env::var("HOME").unwrap_or_default();
    let data_kv = PathBuf::from(&home).join(".cache/askel-v72-dryrun-kv");
    match g2_check_placement(&data_kv) {
        Ok((canon, dev)) => {
            checks.push(format!("placement_data_drive_ok_{canon}_{dev}"));
            let _ = fs::remove_dir_all(&data_kv);
        }
        Err(e) if e.contains("nvme0") => {
            checks.push("placement_data_drive_skipped_home_on_nvme0".into());
        }
        Err(e) => return Err(format!("dry-run placement: {e}")),
    }

    // 8. prompt builder (needs a tokenizer; uses the Gate-1 dense model when
    //    present — CPU-only, no GPU, no service).
    let model15 = default_model_15b();
    if model15.is_file() {
        let gguf = Arc::new(GgufFile::open(&model15).map_err(|e| format!("open gguf: {e}"))?);
        let tok = QwenBpeTokenizer::from_gguf(&gguf)?;
        let t1 = build_prompt_tokens(&tok, 512)?;
        let t2 = build_prompt_tokens(&tok, 512)?;
        if t1.len() != 512 || t1 != t2 {
            return Err("dry-run prompt builder non-deterministic or wrong length".into());
        }
        checks.push("prompt_builder_deterministic_512".into());
    } else {
        checks.push("prompt_builder_skipped_no_model".into());
    }

    // 9. harness self-cap.
    let loc = run_harness_loc_cap()?;

    let receipt = json!({
        "milestone": "V72",
        "mode": "gate2-dry-run",
        "gpu_used": false,
        "services_touched": false,
        "artifact_dir": artifact.to_string_lossy(),
        "checks": checks,
        "harness_loc_cap": loc,
        "passed": true,
    });
    let path = artifact.join("receipt-gate2-dry-run.json");
    fs::write(
        &path,
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write receipt: {e}"))?;
    println!(
        "[Gate 2 DRY-RUN PASS] {} comparison/bound checks (token parity, logit bit-exactness, counter bounds, dedup, median, sample steps, placement, prompt builder, LOC cap {}) | receipt: {}",
        checks.len(),
        loc["lines"].as_u64().unwrap_or(0),
        path.display(),
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn parse_usize(v: &str, name: &str) -> Result<usize, String> {
    v.parse::<usize>()
        .map_err(|e| format!("arg {name}: '{v}' is not a usize ({e})"))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();

    // Child modes (Run C): one JSON line on stdout, then exit.
    if args.len() == 4 && args[0] == "--child-cold-compile" {
        return cmd_cold_compile(Path::new(&args[1]), Path::new(&args[2]), &args[3]);
    }
    if args.len() == 4 && args[0] == "--child-cold-wake" {
        return cmd_cold_wake(Path::new(&args[1]), Path::new(&args[2]), &args[3]);
    }
    // Gate-2 child: one JSON config arg; V72_PROGRESS lines + final
    // V72_TRI_JSON line on stdout, diagnostics on stderr.
    if args.len() == 2 && args[0] == "--child-gate2" {
        let cfg: Value =
            serde_json::from_str(&args[1]).map_err(|e| format!("child cfg JSON: {e}"))?;
        return child_gate2(&cfg);
    }

    let mut gate2_only = false;
    let mut gate2_dry = false;
    let mut skip_loc = false;
    let mut artifact_dir: Option<PathBuf> = None;
    let mut model_override: Option<PathBuf> = None;
    let mut kv_dir: Option<PathBuf> = None;
    let mut ctx: Option<usize> = None;
    let mut decode: Option<usize> = None;
    let mut runs: Option<usize> = None;
    let mut hbm_budget_mb: Option<usize> = None;
    let mut ddr5_highwater_mb: Option<usize> = None;
    let mut quota_gb: Option<usize> = None;
    let mut prefetch_mib: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gate1-only" => i += 1,
            // V73 grew state_tree/kv_nvme/io_uring past the v72 LOC ratchet; the
            // raised caps live in v73_verify. --skip-loc re-runs the BEHAVIORAL
            // receipts (store/planner/parity/cold-wake) without the stale ratchet.
            "--skip-loc" => {
                skip_loc = true;
                i += 1;
            }
            "--gate2-only" => {
                gate2_only = true;
                i += 1;
            }
            "--gate2-dry-run" => {
                gate2_dry = true;
                i += 1;
            }
            "--artifact-dir" if i + 1 < args.len() => {
                artifact_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--kv-nvme-dir" if i + 1 < args.len() => {
                kv_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--ctx" if i + 1 < args.len() => {
                ctx = Some(parse_usize(&args[i + 1], "--ctx")?);
                i += 2;
            }
            "--decode" if i + 1 < args.len() => {
                decode = Some(parse_usize(&args[i + 1], "--decode")?);
                i += 2;
            }
            "--runs" if i + 1 < args.len() => {
                runs = Some(parse_usize(&args[i + 1], "--runs")?);
                i += 2;
            }
            "--hbm-budget-mb" if i + 1 < args.len() => {
                hbm_budget_mb = Some(parse_usize(&args[i + 1], "--hbm-budget-mb")?);
                i += 2;
            }
            "--ddr5-highwater-mb" if i + 1 < args.len() => {
                ddr5_highwater_mb = Some(parse_usize(&args[i + 1], "--ddr5-highwater-mb")?);
                i += 2;
            }
            "--quota-gb" if i + 1 < args.len() => {
                quota_gb = Some(parse_usize(&args[i + 1], "--quota-gb")?);
                i += 2;
            }
            "--prefetch-mib" if i + 1 < args.len() => {
                prefetch_mib = Some(parse_usize(&args[i + 1], "--prefetch-mib")?);
                i += 2;
            }
            other => return Err(format!("unknown arg '{other}'")),
        }
    }

    let artifact = artifact_dir.unwrap_or_else(|| {
        env::temp_dir().join(format!("askel-v72-{}", std::process::id()))
    });
    fs::create_dir_all(&artifact).map_err(|e| format!("create artifact dir: {e}"))?;

    if gate2_only {
        println!("=== Askel V72 Verification (mode=gate2-only; GPU window — A1–A9 pre-registered in V72.md) ===");
        let home = env::var("HOME").unwrap_or_default();
        let opts = Gate2Opts {
            model: model_override.unwrap_or_else(default_model_125b),
            kv_dir: kv_dir.unwrap_or_else(|| PathBuf::from(&home).join(".cache/askel-kv")),
            artifact_dir: artifact.clone(),
            ctx: ctx.unwrap_or(4096),
            decode: decode.unwrap_or(128),
            runs: runs.unwrap_or(3).max(1),
            hbm_budget_mb: hbm_budget_mb.unwrap_or(8),
            ddr5_highwater_mb: ddr5_highwater_mb.unwrap_or(32),
            quota_gb: quota_gb.unwrap_or(8),
            prefetch_mib: prefetch_mib.unwrap_or(2),
        };
        return run_gate2(&opts, &artifact);
    }
    if gate2_dry {
        println!("=== Askel V72 Verification (mode=gate2-dry-run; CPU-only comparison-logic self-test) ===");
        return run_gate2_dry_run(&artifact);
    }

    println!("=== Askel V72 Verification (mode=gate1, CPU-only; NVMe KV tier Stage 1) ===");
    let t0 = Instant::now();
    let loc = if skip_loc {
        println!("[Gate 1A] LOC ratchet skipped (--skip-loc): V73 raised caps supersede v72 for grown modules");
        json!({ "skipped": true, "reason": "V73 raised caps supersede the v72 LOC ratchet for grown modules" })
    } else {
        run_loc_caps()?
    };
    let sass = run_sass_audit()?;
    let maps = run_maps_audit()?;
    let store = run_store_receipts(&artifact)?;
    let planner = run_planner_receipts(&artifact)?;

    let model = model_override.unwrap_or_else(default_model_15b);
    if !model.is_file() {
        return Err(format!(
            "Gate 1 FAIL: parity model missing at {} (override with --model <path>)",
            model.display()
        ));
    }
    let parity = run_cpu_parity(&artifact, &model)?;
    let cold = run_cold_wake(&artifact, &model)?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let receipt = json!({
        "milestone": "V72",
        "mode": "gate1",
        "artifact_dir": artifact.to_string_lossy(),
        "total_ms": total_ms,
        "gate1": {
            "loc_caps": loc,
            "sass_audit": sass,
            "proc_maps": maps,
            "store_receipts": store,
            "planner_receipts": planner,
            "cpu_parity": parity,
            "cold_wake": cold,
        },
        "gate2": {
            "run": false,
            "reason": "harness implemented (A1-A9, --gate2-only); GPU run deferred to the human-approved window; --gate2-dry-run self-verifies the comparison logic CPU-only",
        },
    });
    let receipt_path = artifact.join("receipt.json");
    fs::write(&receipt_path, serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?)
        .map_err(|e| format!("write receipt: {e}"))?;
    println!(
        "[Gate 1 PASS] loc={} rows | sass_ran={} | store=10 receipts | planner=S1-S9 | parity max_abs_diff=0.000e0 tokens identical | cold-wake bit-exact | maps clean | {} ms",
        loc["rows_checked"].as_u64().unwrap_or(0),
        sass["sass_ran"].as_bool().unwrap_or(false),
        total_ms as u64,
    );
    println!("=== V72 GATE 1 PASSED (receipt: {}) ===", receipt_path.display());
    Ok(())
}