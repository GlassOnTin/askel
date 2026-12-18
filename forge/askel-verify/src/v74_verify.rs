//! Askel V74 Verification (`askel-v74-verify`): NVMe tier planner-state
//! seeding (engine integration fix).
//!
//! V72 Gate-2 run 1 (2026-12-17) proved the tier inert: the ON child opened
//! the store but wrote zero blocks (manifest-only directory), because planner
//! page states start `Absent` and the engine only reported spill/hydrate
//! transitions — prefill-resident and decode-appended pages were invisible to
//! `plan_demotions`/`plan_warmup_persist`. V74 adds branch-side state seeding
//! at prefill end and a per-tier-step sync of the win set + slot tail, plus a
//! CPU receipt of the contract and a wiring canary. No kernel changes.
//!
//! Checks (CPU-only; no GPU, no service):
//!   H1. Seeding contract on a real store: grown pages are `Absent` → cold
//!       `plan_demotions`/`plan_warmup_persist` select nothing (the run-1
//!       gap); after `register_existing_states` (what the branch sync calls)
//!       the DDR5 high-water selects victims, the writes land real blocks,
//!       the planner mirrors them, and re-planning is bounded. The warm-up
//!       set becomes eligible only after seeding.
//!   H2. Wiring canary: the two engine call sites exist in the source
//!       (`sync_planner_slot` in prefill.rs, `sync_planner_pages` in
//!       decode.rs). Source presence only, not behavioral — the behavioral
//!       proof is the engine unit test (workspace suite) and the GPU window.
//!   H3. LOC caps: v63 verbatim + v72-unchanged + v73 rows re-asserted, with
//!       V74 raising `state_tree.rs` for the sync helpers + their test;
//!       v74_verify.rs self-cap.
//!   H4. `/proc/self/maps` audit (`rwxp == 0`, `libcuda == 0`, `libpython == 0`).
//!
//! GPU tier engagement (V72 Gate-2 A1–A9) is re-run later in a human-approved
//! window; the engagement assertion (store `used_bytes > 0`, `nvme_pages > 0`)
//! is the end-to-end proof of this fix.

use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use askel_engine::kv_block_planner::{DemoteTarget, GlobalKvPlanner, PageState, PlannerConfig};
use askel_runtime::kv_nvme::{NvmeKvBlockStore, NvmeStoreConfig};
use askel_runtime::kv_transport::{KvBlockTransport, KV_BLOCK_BYTES};
use askel_serve::wasm_tool_store::WasmToolStore;
use serde_json::{json, Value};

const V74_VERIFY_LOC_CAP: usize = 370;

fn count_lines(rel: &str) -> Result<usize, String> {
    let text = fs::read_to_string(rel).map_err(|e| format!("read {rel}: {e}"))?;
    Ok(text.lines().count())
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = env::temp_dir().join(format!("askel-v74-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

// H1. Seeding contract --------------------------------------------------------

fn run_seeding_contract() -> Result<Value, String> {
    let dir = temp_dir("seed");
    let store = Arc::new(
        NvmeKvBlockStore::open(&dir, "v74-model", "v74-ledger", NvmeStoreConfig::default())
            .map_err(|e| format!("H1 open: {e}"))?,
    );
    let transport: Arc<dyn KvBlockTransport> = store.clone();
    let planner = GlobalKvPlanner::new(
        Arc::clone(&transport),
        PlannerConfig {
            ddr5_high_water_pages: 2,
            warmup_tokens: 512,
            ..PlannerConfig::default()
        },
    );
    let bid = 11u64;
    planner
        .register_branch(bid, 0xA5, 1, 6)
        .map_err(|e| format!("H1 register: {e}"))?;
    planner
        .grow_branch(bid, 1, 6)
        .map_err(|e| format!("H1 grow: {e}"))?;

    // Cold: every grown page is `Absent`. This is the Gate-2 run-1 state —
    // the tier can neither demote nor persist, so the store stays empty.
    planner
        .note_warmup(bid, 0, &[4, 5])
        .map_err(|e| format!("H1 cold note_warmup: {e}"))?;
    let cold_warm = planner
        .plan_warmup_persist(bid)
        .map_err(|e| format!("H1 cold warm plan: {e}"))?;
    if !cold_warm.is_empty() {
        return Err(format!(
            "H1 FAIL: warm-up persist selected {} pages while all states are Absent",
            cold_warm.len()
        ));
    }
    let cold = planner
        .plan_demotions()
        .map_err(|e| format!("H1 cold plan: {e}"))?;
    if !cold.nvme_victims.is_empty() || !cold.hbm_victims.is_empty() {
        return Err(format!(
            "H1 FAIL: cold plan selected victims (hbm={}, nvme={}) with Absent states",
            cold.hbm_victims.len(),
            cold.nvme_victims.len()
        ));
    }

    // Sync: publish the branch's true states (the branch sync maps
    // Resident/SpilledHost/SpilledNvme → Resident/Ddr5/Nvme and calls this).
    let seeded: Vec<(u32, PageState)> = (0..6u32).map(|p| (p, PageState::Ddr5)).collect();
    planner
        .register_existing_states(bid, 0, &seeded)
        .map_err(|e| format!("H1 seed: {e}"))?;
    let st = planner.stats();
    if st.ddr5_page_pairs != 6 {
        return Err(format!("H1 FAIL: seeded ddr5 count {}", st.ddr5_page_pairs));
    }

    // Warm: the high-water (2) selects the four oldest pages as NVMe victims,
    // each with a minted write-once key.
    let plan = planner
        .plan_demotions()
        .map_err(|e| format!("H1 warm plan: {e}"))?;
    let pages: Vec<u32> = plan.nvme_victims.iter().map(|v| v.page).collect();
    if pages != vec![0, 1, 2, 3] {
        return Err(format!("H1 FAIL: warm victims {pages:?}, want [0, 1, 2, 3]"));
    }
    for v in &plan.nvme_victims {
        let k = v.key.ok_or("H1 FAIL: victim without a minted key")?;
        let block = vec![(v.page as u8).wrapping_add(0x40); KV_BLOCK_BYTES];
        store
            .write_once(&k, &block)
            .map_err(|e| format!("H1 write page {}: {e}", v.page))?;
        planner
            .set_demoted(bid, 0, &[v.page], DemoteTarget::Nvme(k))
            .map_err(|e| format!("H1 sync page {}: {e}", v.page))?;
    }
    let used = store.used_bytes();
    if used != 4 * KV_BLOCK_BYTES as u64 {
        return Err(format!("H1 FAIL: store used_bytes {used}, want 4 blocks"));
    }
    let st = planner.stats();
    if st.nvme_pages != 4 || st.ddr5_page_pairs != 2 {
        return Err(format!(
            "H1 FAIL: post-demote stats nvme={} ddr5={}",
            st.nvme_pages, st.ddr5_page_pairs
        ));
    }
    let again = planner
        .plan_demotions()
        .map_err(|e| format!("H1 re-plan: {e}"))?;
    if !again.nvme_victims.is_empty() {
        return Err(format!(
            "H1 FAIL: re-plan selected {} more victims (high-water not bounded)",
            again.nvme_victims.len()
        ));
    }

    // Warm-up eligibility after seeding: the two remaining DDR5 tail pages
    // are now selectable (Absent pages were not).
    planner
        .note_warmup(bid, 0, &[4, 5])
        .map_err(|e| format!("H1 warm note_warmup: {e}"))?;
    let warm = planner
        .plan_warmup_persist(bid)
        .map_err(|e| format!("H1 warm-up plan: {e}"))?;
    if warm.len() != 2 || warm.iter().any(|(_, _, k)| k.generation == 0) {
        return Err(format!(
            "H1 FAIL: warm-up persist selected {} pages with minted keys (want 2)",
            warm.len()
        ));
    }

    let _ = fs::remove_dir_all(&dir);
    println!(
        "[Gate H1] seeding contract: Absent plan empty (hbm=0 nvme=0), seeded victims [0..3] written (used={} B), re-plan bounded, warm-up eligible 2",
        used
    );
    Ok(json!({
        "cold_plan_victims": 0,
        "warm_victims_pages": pages,
        "store_used_bytes": used,
        "replan_victims": 0,
        "warmup_persist_pages": warm.len(),
        "victim_key_generations": plan.nvme_victims.iter().map(|v| v.key.unwrap().generation).collect::<Vec<u32>>(),
        "branch": bid,
        "session": 0xA5,
    }))
}

// H2. Wiring canary -----------------------------------------------------------

fn run_wiring_canary() -> Result<Value, String> {
    let prefill = fs::read_to_string("forge/askel-engine/src/prefill.rs")
        .map_err(|e| format!("H2 read prefill: {e}"))?;
    let decode = fs::read_to_string("forge/askel-engine/src/decode.rs")
        .map_err(|e| format!("H2 read decode: {e}"))?;
    let state_tree = fs::read_to_string("forge/askel-engine/src/state_tree.rs")
        .map_err(|e| format!("H2 read state_tree: {e}"))?;
    let prefill_ok = prefill.contains("sync_planner_slot(");
    let decode_ok = decode.contains("sync_planner_pages(");
    let helper_ok =
        state_tree.contains("pub fn sync_planner_pages(") && state_tree.contains("pub fn sync_planner_slot(");
    if !(prefill_ok && decode_ok && helper_ok) {
        return Err(format!(
            "H2 FAIL: wiring canary missing (prefill={prefill_ok}, decode={decode_ok}, helpers={helper_ok}) — the tier would go inert again"
        ));
    }
    println!("[Gate H2] wiring canary: prefill/decode sync call sites + branch helpers present (source presence only)");
    Ok(json!({
        "prefill_call_site": prefill_ok,
        "decode_call_site": decode_ok,
        "branch_helpers": helper_ok,
        "scope": "source presence only; behavioral proof = engine unit test + GPU window engagement assertion",
    }))
}

// H3. LOC caps ----------------------------------------------------------------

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
    let v72_unchanged: &[(&str, usize)] = &[
        ("forge/askel-engine/src/prefix_cache.rs", 1180),
        ("forge/askel-engine/src/graph_exec.rs", 2650),
        ("forge/askel-engine/src/paged_kv.rs", 360),
        ("askel/runtime/src/kv_transport.rs", 280),
    ];
    // v73 rows re-asserted; V74 raises ONLY `state_tree.rs` (landed 3122,
    // cap 3216 ≈ +3%) for the branch sync helpers + their unit test.
    // The v63/v72/v73 tables are not edited.
    let v74_rows: &[(&str, usize)] = &[
        ("askel/runtime/src/io_uring.rs", 830),
        ("askel/runtime/src/kv_nvme.rs", 1530),
        ("forge/askel-engine/src/kv_block_planner.rs", 1320),
        ("forge/askel-engine/src/state_tree.rs", 3216),
        ("forge/askel-engine/src/decode.rs", 3400),
        ("forge/askel-engine/src/prefill.rs", 1670),
    ];
    let mut loc = serde_json::Map::new();
    let mut checked = 0usize;
    for (group, rows) in [
        ("v63_reassert", v63_rows),
        ("v72_unchanged", v72_unchanged),
        ("v73_reassert_v74_state_tree_raised", v74_rows),
    ] {
        for &(rel, cap) in rows {
            if !Path::new(rel).is_file() {
                continue;
            }
            let n = count_lines(rel)?;
            if n > cap {
                return Err(format!("Gate H3 FAIL: LOC cap exceeded for {rel}: {n} > {cap}"));
            }
            loc.insert(rel.to_string(), json!({ "lines": n, "cap": cap, "group": group }));
            checked += 1;
        }
    }
    let self_n = count_lines("forge/askel-verify/src/v74_verify.rs")?;
    if self_n > V74_VERIFY_LOC_CAP {
        return Err(format!(
            "Gate H3 FAIL: v74_verify self-cap exceeded: {self_n} > {V74_VERIFY_LOC_CAP}"
        ));
    }
    loc.insert(
        "forge/askel-verify/src/v74_verify.rs".into(),
        json!({ "lines": self_n, "cap": V74_VERIFY_LOC_CAP, "group": "v74_self" }),
    );
    checked += 1;
    println!(
        "[Gate H3] LOC caps: {checked} rows under cap (v63 re-asserted + v72 unchanged + v73 re-asserted, state_tree raised to 3216)"
    );
    Ok(json!({ "rows_checked": checked, "loc": Value::Object(loc) }))
}

// H4. proc maps ---------------------------------------------------------------

fn run_maps_audit() -> Result<Value, String> {
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate H4 FAIL: /proc/self/maps dirty: {maps:?}"));
    }
    println!(
        "[Gate H4] proc maps clean: rwxp={} libcuda={} libpython={}",
        maps.rwxp_mappings, maps.libcuda_mappings, maps.libpython_mappings
    );
    Ok(json!({
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
        "libpython_mappings": maps.libpython_mappings,
    }))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut artifact_dir: Option<std::path::PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--artifact-dir" if i + 1 < args.len() => {
                artifact_dir = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => return Err(format!("unknown arg '{other}'")),
        }
    }
    let artifact = artifact_dir
        .unwrap_or_else(|| env::temp_dir().join(format!("askel-v74-{}", std::process::id())));
    fs::create_dir_all(&artifact).map_err(|e| format!("create artifact dir: {e}"))?;

    println!("=== Askel V74 Verification (CPU-only; NVMe tier planner-state seeding) ===");
    let t0 = Instant::now();
    let h1 = run_seeding_contract()?;
    let h2 = run_wiring_canary()?;
    let h3 = run_loc_caps()?;
    let h4 = run_maps_audit()?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let receipt = json!({
        "milestone": "V74",
        "mode": "seeding-fix",
        "artifact_dir": artifact.to_string_lossy(),
        "total_ms": total_ms,
        "h1_seeding_contract": h1,
        "h2_wiring_canary": h2,
        "h3_loc_caps": h3,
        "h4_proc_maps": h4,
        "engine_unit_test": "sync_planner_pages_engages_budget_demotion (cargo test -p askel-engine --lib)",
        "gpu_gate2": "re-run deferred to a new human-approved window; the engagement assertion (used_bytes > 0, nvme_pages > 0) is the end-to-end proof",
    });
    let receipt_path = artifact.join("receipt.json");
    fs::write(
        &receipt_path,
        serde_json::to_string_pretty(&receipt).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write receipt: {e}"))?;
    println!(
        "[Gate PASS] seeding contract | wiring canary | loc={} rows | maps clean | {} ms",
        h3["rows_checked"].as_u64().unwrap_or(0),
        total_ms as u64,
    );
    println!("=== V74 SEEDING FIX PASSED (receipt: {}) ===", receipt_path.display());
    Ok(())
}
