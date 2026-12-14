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
//! Gate 2 (GPU window, HUMAN APPROVAL REQUIRED — **NOT RUN** at this landing):
//!   Assertions A1–A9 are pre-registered in `forge/verification/V72.md`
//!   BEFORE the run, per house style. `--gate2-only` records the live VRAM
//!   state and refuses cleanly (exit 1); the GPU harness lands with the
//!   approved window. No untestable GPU code ships ahead of its gate run.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use askel_engine::kv_block_planner::{DemoteTarget, GlobalKvPlanner, PageState, PlannerConfig};
use askel_engine::nvml::NvmlProbe;
use askel_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use askel_runtime::kv_nvme::{NvmeKvBlockStore, NvmeStoreConfig};
use askel_runtime::kv_transport::{kv_block_crc32, AlignedBuf, BlockKey, KvBlockTransport, KV_BLOCK_BYTES};
use askel_runtime::qwen4_block::max_abs_diff_f32;
use askel_runtime::qwen_engine::{argmax_f32, NeuralKvBranch, QwenModel};
use askel_runtime::sha256::{digest_to_hex, sha256_bytes};
use askel_runtime::slab::SlabStore;
use askel_runtime::v9_verify::{cmd_cold_compile, cmd_cold_wake, default_model_15b};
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
// Gate 2: pre-registered, NOT RUN at this landing — honest refusal
// ---------------------------------------------------------------------------

fn run_gate2_refusal(artifact: &Path) -> Result<(), String> {
    let (vram, vram_err) = match NvmlProbe::snapshot() {
        Ok(snap) => (snap.iter().map(|g| g.used_mib).collect::<Vec<u64>>(), None),
        Err(e) => (Vec::new(), Some(e)),
    };
    let refusal = format!(
        "Gate 2 is NOT RUN at this landing. The GPU harness is deferred to a separate \
         human-approved window (AGENTS.md: never stop llama-qwen.service autonomously). \
         Assertions A1-A9 (token/logit parity, tier counters, tok/s delta like-for-like, \
         capacity beyond DDR5, CoW across tiers, cache identity + stale-manifest flip, \
         quota-floor probe, durability posture, post-exit VRAM [0,0,0] MiB) are \
         pre-registered in forge/verification/V72.md BEFORE the run. \
         Live VRAM at refusal: {vram:?} MiB{}.",
        match &vram_err {
            Some(e) => format!(" (NVML snapshot failed: {e})"),
            None => String::new(),
        }
    );
    let receipt = json!({
        "milestone": "V72",
        "mode": "gate2",
        "refused": true,
        "vram_mib": vram,
        "vram_error": vram_err,
        "reason": refusal,
    });
    let receipt_path = artifact.join("receipt-gate2-refusal.json");
    let _ = fs::write(
        &receipt_path,
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?,
    );
    eprintln!("[Gate 2 REFUSED] {refusal}");
    eprintln!("receipt: {}", receipt_path.display());
    eprintln!(
        "Operator window (per approved plan): systemctl --user stop llama-qwen.service \
         (human approval required), then run the Gate-2 harness once it lands with the \
         window, then systemctl --user start llama-qwen.service."
    );
    Err(refusal)
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();

    // Child modes (Run C): one JSON line on stdout, then exit.
    if args.len() == 4 && args[0] == "--child-cold-compile" {
        return cmd_cold_compile(Path::new(&args[1]), Path::new(&args[2]), &args[3]);
    }
    if args.len() == 4 && args[0] == "--child-cold-wake" {
        return cmd_cold_wake(Path::new(&args[1]), Path::new(&args[2]), &args[3]);
    }

    let mut gate2_only = false;
    let mut skip_loc = false;
    let mut artifact_dir: Option<PathBuf> = None;
    let mut model_override: Option<PathBuf> = None;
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
            "--artifact-dir" if i + 1 < args.len() => {
                artifact_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model_override = Some(PathBuf::from(&args[i + 1]));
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
        println!("=== Askel V72 Verification (mode=gate2-only) ===");
        return run_gate2_refusal(&artifact);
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
            "reason": "deferred to human-approved GPU window; assertions A1-A9 pre-registered in forge/verification/V72.md",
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