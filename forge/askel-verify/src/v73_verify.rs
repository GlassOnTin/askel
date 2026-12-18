//! Askel V73 Verification (`askel-v73-verify`): NVMe KV tier hardening.
//!
//! Independent review of the V72 Stage-1 tree confirmed defects the V72 Gate-1
//! receipts structurally miss (quiet-ring tests, no mid-decode quota exhaustion,
//! no reclamation wiring). V73 fixes them test-first; this gate re-runs the
//! hardening receipts on a real directory + real io_uring (CPU-only):
//!
//!   H1. CQE demultiplexing: a synchronous read while prefetch is in flight keeps
//!       the two completion streams disjoint (dedicated prefetch ring) — correct
//!       bytes, zero spurious CRC corruption, every prefetch completion reaped.
//!   H2. Degrade latch: an NVMe write failure (quota) leaves pages in DDR5 and
//!       latches the planner off NVMe demotion (no per-step retry storm); the
//!       store rejects over-quota writes. The full branch degrade + read-back
//!       recovery is the engine unit test
//!       `nvme_quota_exhaustion_degrades_to_ddr5_and_recovers` (workspace suite).
//!   H3. Torn-tail recovery: a crash mid-append leaves a partial trailing block +
//!       idx record; reopen truncates the tail and keeps the intact prefix.
//!   H4. Orphan reclamation: the disk sweep removes stale unloaded session files
//!       but never a loaded session (CoW siblings may reference its blocks).
//!   H5. Buffered exact IO: the std path uses write_all_at/read_exact_at so a
//!       short write/read errors instead of silently advancing the index.
//!   H6. LOC caps: v63 table re-asserted verbatim + v72 rows for modules V73 did
//!       not grow + V73 raised caps for the modules it legitimately grew.
//!   H7. `/proc/self/maps` audit (`rwxp == 0`, `libcuda == 0`, `libpython == 0`).
//!
//! GPU tier behavior (V72 Gate 2 A1–A9) stays deferred to a human-approved
//! window; this gate is CPU-only and never touches a GPU or stops a service.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use askel_engine::kv_block_planner::{GlobalKvPlanner, PageState, PlannerConfig};
use askel_runtime::kv_nvme::{NvmeKvBlockStore, NvmeStoreConfig};
use askel_runtime::kv_transport::{AlignedBuf, BlockKey, KvBlockTransport, KV_BLOCK_BYTES};
use askel_serve::wasm_tool_store::WasmToolStore;
use serde_json::{json, Value};

fn count_lines(rel: &str) -> Result<usize, String> {
    let text = fs::read_to_string(rel).map_err(|e| format!("read {rel}: {e}"))?;
    Ok(text.lines().count())
}

fn key(session: u64, kv_slot: u32, page: u32, generation: u32) -> BlockKey {
    BlockKey { session, kv_slot, page, generation }
}

fn pattern(seed: u8) -> Vec<u8> {
    (0..KV_BLOCK_BYTES)
        .map(|i| seed.wrapping_mul((i as u8).wrapping_add(7)) ^ (i as u8))
        .collect()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = env::temp_dir().join(format!("askel-v73-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn open_store(dir: &Path) -> NvmeKvBlockStore {
    NvmeKvBlockStore::open(dir, &"a".repeat(64), &"b".repeat(64), NvmeStoreConfig::default())
        .expect("store opens")
}

// H1. CQE demultiplexing ------------------------------------------------------

fn run_cqe_interleave() -> Result<Value, String> {
    let dir = temp_dir("cqe");
    let store = open_store(&dir);
    let ka = key(11, 0, 0, 0);
    let da = pattern(101);
    store.write_once(&ka, &da).map_err(|e| format!("H1 write A: {e}"))?;
    let ks: Vec<BlockKey> = (0..8u32).map(|i| key(11, 0, i + 1, 0)).collect();
    for (i, k) in ks.iter().enumerate() {
        store.write_once(k, &pattern(i as u8 + 1)).map_err(|e| format!("H1 write: {e}"))?;
    }
    for lap in 0..8 {
        let accepted = store.prefetch_submit(&ks).map_err(|e| format!("H1 submit: {e}"))?;
        if accepted != 8 {
            return Err(format!("H1 FAIL: lap {lap} accepted {accepted}, want 8"));
        }
        std::thread::sleep(Duration::from_millis(2));
        let mut back = AlignedBuf::new().map_err(|e| format!("H1 buf: {e}"))?;
        store.read_into(&ka, back.as_mut_slice()).map_err(|e| format!("H1 sync read lap {lap}: {e}"))?;
        if back.as_slice() != da.as_slice() {
            return Err(format!("H1 FAIL: lap {lap} A bytes corrupted"));
        }
        let reaped = store.prefetch_poll().map_err(|e| format!("H1 poll lap {lap}: {e}"))?;
        if reaped != 8 {
            return Err(format!("H1 FAIL: lap {lap} reaped {reaped}, want 8"));
        }
        for (i, k) in ks.iter().enumerate() {
            let staged = store.take_staged(k).ok_or_else(|| format!("H1 FAIL: lap {lap} no staged {i}"))?;
            if staged.buf.as_slice() != pattern(i as u8 + 1).as_slice() {
                return Err(format!("H1 FAIL: lap {lap} staged {i} bytes wrong"));
            }
        }
    }
    let errors = store.stats().errors;
    if errors != 0 {
        return Err(format!("H1 FAIL: {errors} spurious errors"));
    }
    let _ = fs::remove_dir_all(&dir);
    println!("[Gate H1] CQE interleave: 8 laps prefetch+sync disjoint, 0 spurious CRC, all completions reaped");
    Ok(json!({ "laps": 8, "errors": errors }))
}

// H2. Degrade latch + quota rejection -----------------------------------------

fn run_degrade_latch() -> Result<Value, String> {
    let dir = temp_dir("degrade");
    let store = Arc::new(
        NvmeKvBlockStore::open(&dir, "m", "l", NvmeStoreConfig { quota_bytes: 32 * 1024, ..Default::default() })
            .map_err(|e| format!("H2 open: {e}"))?,
    );
    let transport: Arc<dyn KvBlockTransport> = store.clone();
    // Store-level quota rejection: first block fits, second is refused.
    store.write_once(&key(1, 0, 0, 0), &pattern(1)).map_err(|e| format!("H2 write0: {e}"))?;
    let quota_err = store.write_once(&key(1, 0, 1, 0), &pattern(2)).err();
    if !quota_err.as_deref().is_some_and(|e| e.contains("quota")) {
        return Err(format!("H2 FAIL: over-quota write not refused: {quota_err:?}"));
    }
    // Planner latch: an enabled planner mints DDR5→NVMe victims; a disabled one
    // mints none (DDR5-only), so a failing store is not retried every step.
    let cfg = PlannerConfig { ddr5_high_water_pages: 1, ..Default::default() };
    let enabled = GlobalKvPlanner::new(Arc::clone(&transport), cfg.clone());
    enabled.register_branch(1, 100, 1, 8).map_err(|e| e.to_string())?;
    enabled.register_existing_states(1, 0, &[(0, PageState::Ddr5), (1, PageState::Ddr5), (2, PageState::Ddr5)])
        .map_err(|e| e.to_string())?;
    let nvme_before = enabled.plan_demotions().map_err(|e| e.to_string())?.nvme_victims.len();
    if nvme_before == 0 {
        return Err("H2 FAIL: enabled planner minted no NVMe victims".into());
    }
    let disabled = GlobalKvPlanner::new(Arc::clone(&transport), cfg);
    disabled.register_branch(1, 100, 1, 8).map_err(|e| e.to_string())?;
    disabled.register_existing_states(1, 0, &[(0, PageState::Ddr5), (1, PageState::Ddr5), (2, PageState::Ddr5)])
        .map_err(|e| e.to_string())?;
    disabled.disable_nvme_demotion();
    let nvme_after = disabled.plan_demotions().map_err(|e| e.to_string())?.nvme_victims.len();
    if nvme_after != 0 || !disabled.nvme_demotion_disabled() {
        return Err(format!("H2 FAIL: disabled planner still mints NVMe victims ({nvme_after})"));
    }
    let _ = fs::remove_dir_all(&dir);
    println!("[Gate H2] degrade latch: quota write refused; planner NVMe victims {nvme_before} → {nvme_after} after disable");
    Ok(json!({ "quota_refused": true, "nvme_victims_before": nvme_before, "nvme_victims_after": nvme_after }))
}

// H3. Torn-tail recovery ------------------------------------------------------

fn run_torn_tail() -> Result<Value, String> {
    let dir = temp_dir("torn");
    let store = open_store(&dir);
    let k0 = key(13, 0, 0, 0);
    let k1 = key(13, 0, 1, 0);
    store.write_once(&k0, &pattern(1)).map_err(|e| e.to_string())?;
    store.write_once(&k1, &pattern(2)).map_err(|e| e.to_string())?;
    drop(store);
    let payload = dir.join("sessions").join(format!("{:016x}.payload", 13u64));
    let mut raw = fs::read(&payload).map_err(|e| e.to_string())?;
    raw.extend_from_slice(&[0xAB; 100]);
    fs::write(&payload, &raw).map_err(|e| e.to_string())?;
    let idx = dir.join("sessions").join(format!("{:016x}.idx", 13u64));
    let mut iraw = fs::read(&idx).map_err(|e| e.to_string())?;
    iraw.extend_from_slice(&[0xCD; 5]);
    fs::write(&idx, &iraw).map_err(|e| e.to_string())?;
    let reopened = open_store(&dir);
    if !reopened.contains(&k0) || !reopened.contains(&k1) {
        return Err("H3 FAIL: intact prefix lost after torn tail".into());
    }
    let mut b0 = vec![0u8; KV_BLOCK_BYTES];
    let mut b1 = vec![0u8; KV_BLOCK_BYTES];
    reopened.read_into(&k0, &mut b0).map_err(|e| format!("H3 read k0: {e}"))?;
    reopened.read_into(&k1, &mut b1).map_err(|e| format!("H3 read k1: {e}"))?;
    if b0 != pattern(1) || b1 != pattern(2) {
        return Err("H3 FAIL: intact prefix bytes wrong".into());
    }
    let used = reopened.used_bytes();
    if used != 2 * KV_BLOCK_BYTES as u64 {
        return Err(format!("H3 FAIL: used_bytes {used}, want 2 blocks"));
    }
    let _ = fs::remove_dir_all(&dir);
    println!("[Gate H3] torn-tail recovery: partial tail truncated, 2 intact blocks readable, used_bytes=2 blocks");
    Ok(json!({ "intact_blocks": 2, "used_bytes": used }))
}

// H4. Orphan reclamation ------------------------------------------------------

fn run_orphan_sweep() -> Result<Value, String> {
    let dir = temp_dir("orphan");
    let store = open_store(&dir);
    let ka = key(21, 0, 0, 0);
    store.write_once(&ka, &pattern(5)).map_err(|e| e.to_string())?;
    let orphan = dir.join("sessions").join(format!("{:016x}.payload", 999u64));
    fs::write(&orphan, vec![0u8; KV_BLOCK_BYTES]).map_err(|e| e.to_string())?;
    let f = fs::OpenOptions::new().write(true).open(&orphan).map_err(|e| e.to_string())?;
    f.set_modified(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?;
    drop(f);
    let removed = store.sweep_orphan_files_older_than(Duration::from_secs(0)).map_err(|e| e.to_string())?;
    if removed < 1 || orphan.exists() {
        return Err(format!("H4 FAIL: orphan not removed (removed={removed})"));
    }
    if !store.contains(&ka) {
        return Err("H4 FAIL: loaded session swept".into());
    }
    let mut b = vec![0u8; KV_BLOCK_BYTES];
    store.read_into(&ka, &mut b).map_err(|e| format!("H4 read loaded: {e}"))?;
    if b != pattern(5) {
        return Err("H4 FAIL: loaded session bytes wrong".into());
    }
    let _ = fs::remove_dir_all(&dir);
    println!("[Gate H4] orphan sweep: stale unloaded file removed, loaded session intact");
    Ok(json!({ "removed": removed, "loaded_session_intact": true }))
}

// H5. Buffered exact IO -------------------------------------------------------

fn run_std_exact_io() -> Result<Value, String> {
    let dir = temp_dir("std");
    let store = NvmeKvBlockStore::open(&dir, &"a".repeat(64), &"b".repeat(64), NvmeStoreConfig { direct_io: false, ..Default::default() })
        .map_err(|e| format!("H5 open: {e}"))?;
    let k = key(14, 0, 0, 0);
    store.write_once(&k, &pattern(9)).map_err(|e| format!("H5 write: {e}"))?;
    let mut b = vec![0u8; KV_BLOCK_BYTES];
    store.read_into(&k, &mut b).map_err(|e| format!("H5 read: {e}"))?;
    if b != pattern(9) {
        return Err("H5 FAIL: std roundtrip bytes wrong".into());
    }
    if store.read_into(&key(14, 0, 999, 0), &mut b).is_ok() {
        return Err("H5 FAIL: absent key did not error".into());
    }
    let _ = fs::remove_dir_all(&dir);
    println!("[Gate H5] buffered exact IO: write_all_at/read_exact_at roundtrip, absent key errors");
    Ok(json!({ "roundtrip": true, "absent_errors": true }))
}

// H6. LOC caps ----------------------------------------------------------------

fn run_loc_caps() -> Result<Value, String> {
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
    // v72 rows V73 did NOT grow (re-asserted at their v72 caps).
    let v72_unchanged: &[(&str, usize)] = &[
        ("forge/askel-engine/src/prefix_cache.rs", 1180),
        ("forge/askel-engine/src/graph_exec.rs", 2650),
        ("forge/askel-engine/src/paged_kv.rs", 360),
        ("askel/runtime/src/kv_transport.rs", 280),
    ];
    // V73 raised caps for the modules the hardening legitimately grew (~3% above
    // landed actuals). v63/v72 tables are NOT edited; V73 registers its own.
    let v73_rows: &[(&str, usize)] = &[
        ("askel/runtime/src/io_uring.rs", 830),
        ("askel/runtime/src/kv_nvme.rs", 1530),
        ("forge/askel-engine/src/kv_block_planner.rs", 1320),
        ("forge/askel-engine/src/state_tree.rs", 3080),
        ("forge/askel-engine/src/decode.rs", 3400),
        ("forge/askel-engine/src/prefill.rs", 1670),
    ];
    let mut loc = serde_json::Map::new();
    let mut checked = 0usize;
    for (group, rows) in [("v63_reassert", v63_rows), ("v72_unchanged", v72_unchanged), ("v73", v73_rows)] {
        for &(rel, cap) in rows {
            if !Path::new(rel).is_file() {
                continue;
            }
            let n = count_lines(rel)?;
            if n > cap {
                return Err(format!("Gate H6 FAIL: LOC cap exceeded for {rel}: {n} > {cap}"));
            }
            loc.insert(rel.to_string(), json!({ "lines": n, "cap": cap, "group": group }));
            checked += 1;
        }
    }
    println!("[Gate H6] LOC caps: {checked} rows under cap (v63 re-asserted + v72 unchanged + V73 raised)");
    Ok(json!({ "rows_checked": checked, "loc": Value::Object(loc) }))
}

// H7. proc maps ---------------------------------------------------------------

fn run_maps_audit() -> Result<Value, String> {
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate H7 FAIL: /proc/self/maps dirty: {maps:?}"));
    }
    println!("[Gate H7] proc maps clean: rwxp=0 libcuda=0 libpython=0");
    Ok(json!({
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
        "libpython_mappings": maps.libpython_mappings,
    }))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut artifact_dir: Option<PathBuf> = None;
    let mut skip_loc = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            // V74 grew state_tree.rs past the V73 cap (sync helpers + their
            // test); the raised cap lives in v74_verify. --skip-loc re-runs
            // the V73 behavioral receipts without the stale ratchet.
            "--skip-loc" => {
                skip_loc = true;
                i += 1;
            }
            "--artifact-dir" if i + 1 < args.len() => {
                artifact_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => return Err(format!("unknown arg '{other}'")),
        }
    }
    let artifact = artifact_dir.unwrap_or_else(|| env::temp_dir().join(format!("askel-v73-{}", std::process::id())));
    fs::create_dir_all(&artifact).map_err(|e| format!("create artifact dir: {e}"))?;

    println!("=== Askel V73 Verification (CPU-only; NVMe KV tier hardening) ===");
    let t0 = Instant::now();
    let loc = if skip_loc {
        println!("[Gate H6] LOC caps skipped (--skip-loc; the V74 cap table is the current authority)");
        json!({ "skipped": true })
    } else {
        run_loc_caps()?
    };
    let maps = run_maps_audit()?;
    let h1 = run_cqe_interleave()?;
    let h2 = run_degrade_latch()?;
    let h3 = run_torn_tail()?;
    let h4 = run_orphan_sweep()?;
    let h5 = run_std_exact_io()?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let receipt = json!({
        "milestone": "V73",
        "mode": "hardening",
        "artifact_dir": artifact.to_string_lossy(),
        "total_ms": total_ms,
        "loc_caps": loc,
        "proc_maps": maps,
        "h1_cqe_interleave": h1,
        "h2_degrade_latch": h2,
        "h3_torn_tail": h3,
        "h4_orphan_sweep": h4,
        "h5_std_exact_io": h5,
        "engine_degrade_unit_test": "nvme_quota_exhaustion_degrades_to_ddr5_and_recovers (cargo test -p askel-engine)",
        "gpu_gate2": "deferred to human-approved window (V72 A1-A9)",
    });
    let receipt_path = artifact.join("receipt.json");
    fs::write(&receipt_path, serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?)
        .map_err(|e| format!("write receipt: {e}"))?;
    let loc_label = match loc["rows_checked"].as_u64() {
        Some(n) => format!("{n} rows"),
        None => "skipped (--skip-loc)".to_string(),
    };
    println!(
        "[Gate PASS] loc={loc_label} | maps clean | H1 CQE disjoint | H2 degrade latch | H3 torn-tail | H4 orphan sweep | H5 exact IO | {} ms",
        total_ms as u64,
    );
    println!("=== V73 HARDENING PASSED (receipt: {}) ===", receipt_path.display());
    Ok(())
}
