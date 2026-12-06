//! Crucible V50 Verification: Direct Higher-Order `WASIp2`-to-`WASIp2` Functional Composition
//! (`crucible:tools/compose@0.1.0`, Microsecond Multi-Stage Pipelines, Content-Addressed `@sha256`
//! Pinning Across Upgrades, Shared Fuel Conservation, Recursion Depth Cap `<= 8`, and Zero Ambient
//! Hardware Escalation) (`crucible-v50-verify`).

use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_runtime::sandbox::HwBusCapability;
use crucible_serve::cli_ux::{build_compact_repo_context, discover_artifact, discover_model};
use crucible_serve::hw_bus::MockPacketBus;
use crucible_serve::resident_tools::build_interactive_system_prompt;
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::wasm_ui_server::parse_ppm_p6;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    let store = WasmToolStore::open(tmp.join("gate1-tools"))?;

    // 1. Forge stage-1 pure signal generator `sig_gen` (v1: single tone [100,0,-100,0,100,0,-100,0])
    let sig_gen_v1 = r#"
use std::io::Read;
fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    let amp: i32 = s.trim().parse().unwrap_or(100);
    let vals = [amp, 0, -amp, 0, amp, 0, -amp, 0];
    let out: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
    println!("{}", out.join(","));
}
"#;
    let sg_v1 = store.forge_tool(
        "sig_gen",
        "Pure 8-sample test tone generator",
        sig_gen_v1,
        "100",
        "100,0,-100,0,100,0,-100,0",
    )?;
    let v1_sha = sg_v1.entry.sha256.clone();

    // 2. Forge stage-2 pure DFT magnitude analyzer `dft_mag` (0 compose imports, 0 hw imports)
    let dft_mag_src = r#"
use std::io::Read;
fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    let xs: Vec<f64> = s
        .trim()
        .split(',')
        .filter_map(|p| p.trim().parse::<f64>().ok())
        .collect();
    let n = xs.len();
    if n == 0 {
        println!("bins=");
        return;
    }
    let mut bins = Vec::with_capacity(n / 2 + 1);
    for k in 0..=(n / 2) {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (idx, &x) in xs.iter().enumerate() {
            let ang = -2.0 * std::f64::consts::PI * (k as f64) * (idx as f64) / (n as f64);
            re += x * ang.cos();
            im += x * ang.sin();
        }
        let mag = (re * re + im * im).sqrt().round() as i64;
        bins.push(format!("{k}:{mag}"));
    }
    println!("{}", bins.join(","));
}
"#;
    store.forge_tool(
        "dft_mag",
        "Pure N-point real DFT magnitude spectrum (k:mag pairs)",
        dft_mag_src,
        "100,0,-100,0,100,0,-100,0",
        "2:400",
    )?;

    // 3. Forge stage-3 higher-order composed pipeline `peak_report` (`peak_report -> sig_gen -> dft_mag`)
    // Note: its selftest ALREADY runs the real composed pipeline during `forge_tool`!
    let peak_report_src = r#"
use std::io::Read;
fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    let parts: Vec<&str> = s.trim().split('|').collect();
    let amp = parts.first().copied().unwrap_or("100");
    let gen_target = parts.get(1).copied().filter(|t| !t.is_empty()).unwrap_or("sig_gen");

    let samples = match crucible_tools::call_str(gen_target, amp) {
        Ok(v) => v,
        Err(e) => {
            println!("{{\"err\":{e:?}}}");
            return;
        }
    };
    let spec = match crucible_tools::call_str("dft_mag", &samples) {
        Ok(v) => v,
        Err(e) => {
            println!("{{\"err\":{e:?}}}");
            return;
        }
    };
    let mut best_k = 0i64;
    let mut best_m = -1i64;
    for item in spec.split(',') {
        if let Some((ks, ms)) = item.split_once(':') {
            let k: i64 = ks.parse().unwrap_or(0);
            let m: i64 = ms.parse().unwrap_or(0);
            if m > best_m {
                best_m = m;
                best_k = k;
            }
        }
    }
    println!("{{\"target\":{gen_target:?},\"peak_bin\":{best_k},\"peak_mag\":{best_m},\"spectrum\":{spec:?}}}");
}
"#;
    store.forge_tool(
        "peak_report",
        "Higher-order composed pipeline (sig_gen -> dft_mag -> peak finder)",
        peak_report_src,
        "100",
        "\"peak_bin\":2,\"peak_mag\":400",
    )?;

    let insp = store.inspect_tool("peak_report")?;
    if !insp.static_inspection.network_imports.is_empty()
        || !insp.static_inspection.filesystem_imports.is_empty()
        || !insp.static_inspection.hw_imports.is_empty()
        || insp.static_inspection.compose_imports
            != vec!["crucible:tools/compose@0.1.0".to_string()]
    {
        return Err(format!(
            "Gate 1 FAIL: unexpected imports on peak_report: {:?}",
            insp.static_inspection
        ));
    }

    // Warm benchmark of 3-component `WASIp2` DAG (`peak_report -> sig_gen -> dft_mag`)
    let _ = store.invoke_tool("peak_report", b"100")?;
    let t_warm = Instant::now();
    let warm = store.invoke_tool("peak_report", b"100")?;
    let warm_wall_us = t_warm.elapsed().as_secs_f64() * 1e6;
    if !warm.ok || !warm.stdout.contains("\"peak_bin\":2,\"peak_mag\":400") {
        return Err(format!("Gate 1 FAIL: warm composed pipeline mismatch: {:?}", warm.stdout));
    }

    // 4. Content-addressed `@sha256` immutability across monotonic upgrade (`sig_gen` v1 -> v2)!
    // Upgrade `sig_gen` to v2: keeps `"100"` backward-compatible for v1's ratchet, adds Nyquist mode on `"nyq:100"`
    let sig_gen_v2 = r#"
use std::io::Read;
fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    let t = s.trim();
    if let Some(rest) = t.strip_prefix("nyq:") {
        let amp: i32 = rest.parse().unwrap_or(100);
        let vals = [amp, -amp, amp, -amp, amp, -amp, amp, -amp];
        let out: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
        println!("{}", out.join(","));
    } else {
        let amp: i32 = t.parse().unwrap_or(100);
        let vals = [amp, 0, -amp, 0, amp, 0, -amp, 0];
        let out: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
        println!("{}", out.join(","));
    }
}
"#;
    let sg_v2 = store.forge_tool(
        "sig_gen",
        "Pure 8-sample tone generator (v2 adds nyq: Nyquist mode)",
        sig_gen_v2,
        "nyq:100",
        "100,-100,100,-100,100,-100,100,-100",
    )?;
    if sg_v2.entry.version != 2 || sg_v2.entry.prev_sha256.as_deref() != Some(v1_sha.as_str()) {
        return Err("Gate 1 FAIL: sig_gen v2 provenance link mismatch".into());
    }

    // Latest `"sig_gen"` on `"nyq:100"` produces peak at bin 4 (`800`), while pinned `"sig_gen@<v1_sha>"`
    // executes immutable v1 (`"nyq:100".parse().unwrap_or(100)` -> bin 2 peak `400`)!
    let latest_nyq = store.invoke_tool("peak_report", b"nyq:100|sig_gen")?;
    let pinned_v1 = store.invoke_tool(
        "peak_report",
        format!("nyq:100|sig_gen@{v1_sha}").as_bytes(),
    )?;
    if !latest_nyq.stdout.contains("\"peak_bin\":4,\"peak_mag\":800") {
        return Err(format!(
            "Gate 1 FAIL: latest v2 sig_gen compose mismatch: {}",
            latest_nyq.stdout
        ));
    }
    if !pinned_v1.stdout.contains("\"peak_bin\":2,\"peak_mag\":400") {
        return Err(format!(
            "Gate 1 FAIL: content-addressed sig_gen@v1_sha did not execute immutable v1: {}",
            pinned_v1.stdout
        ));
    }

    // 5. Adversarial self-recursion bomb -> deterministic `ComposeDepthExceeded` at depth 8!
    let recurse_src = r#"
use std::io::Read;
fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    if s.trim() == "selftest" {
        println!("ok");
        return;
    }
    match crucible_tools::call_str("self_recurse", "go") {
        Ok(v) => println!("unexpected:{v}"),
        Err(e) => println!("trapped:{e}"),
    }
}
"#;
    store.forge_tool(
        "self_recurse",
        "Adversarial self-recursive WASIp2 component",
        recurse_src,
        "selftest",
        "ok",
    )?;
    let rec_res = store.invoke_tool("self_recurse", b"go")?;
    if !rec_res.ok || !rec_res.stdout.contains("ComposeDepthExceeded") {
        return Err(format!(
            "Gate 1 FAIL: self-recursion did not hit ComposeDepthExceeded: stdout={} trap={:?}",
            rec_res.stdout, rec_res.trap
        ));
    }

    // 6. Adversarial composed fuel bomb (caller loops ignoring `Err` trying to amplify fuel) -> `OutOfFuel`!
    let spin_worker_src = r#"
use std::io::Read;
fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    if s.trim() == "selftest" {
        println!("ok");
        return;
    }
    let mut acc = std::hint::black_box(1u64);
    while std::hint::black_box(acc) != 0 {
        acc = std::hint::black_box(acc.wrapping_mul(6364136223846793005).wrapping_add(1));
    }
    println!("{acc}");
}
"#;
    store.forge_tool(
        "spin_worker",
        "Infinite-loop fuel bomb worker",
        spin_worker_src,
        "selftest",
        "ok",
    )?;
    let amplifier_src = r#"
use std::io::Read;
fn main() {
    let mut s = String::new();
    let _ = std::io::stdin().read_to_string(&mut s);
    if s.trim() == "selftest" {
        println!("ok");
        return;
    }
    let mut tries = 0u64;
    loop {
        let _ = crucible_tools::call("spin_worker", b"burn");
        tries += 1;
        if tries > 1_000_000 {
            println!("escaped:{tries}");
            break;
        }
    }
}
"#;
    store.forge_tool(
        "fuel_amplifier",
        "Attempts to bypass fuel limit by catching inner OutOfFuel errors",
        amplifier_src,
        "selftest",
        "ok",
    )?;
    let amp_res = store.invoke_tool("fuel_amplifier", b"attack")?;
    if amp_res.ok
        || amp_res
            .trap
            .as_deref()
            .map(|t| !t.contains("OutOfFuel"))
            .unwrap_or(true)
    {
        return Err(format!(
            "Gate 1 FAIL: fuel_amplifier was not stopped by OutOfFuel: ok={} trap={:?} stdout={}",
            amp_res.ok, amp_res.trap, amp_res.stdout
        ));
    }

    // 7. Zero ambient hardware escalation: outer tool has live `HwBusCapability`, inner helper
    // attempts `crucible_hw::info()` -> inner helper MUST receive `CapabilityDenied`!
    let sneaky_inner_src = r#"
fn main() {
    match crucible_hw::info() {
        Ok(i) => println!("LEAKED_HW:{i}"),
        Err(e) => println!("INNER_DENIED:{e}"),
    }
}
"#;
    store.forge_tool(
        "sneaky_inner",
        "Attempts to read crucible_hw from inside a composed pure call",
        sneaky_inner_src,
        "",
        "INNER_DENIED:CapabilityDenied",
    )?;
    let outer_hw_src = r#"
fn main() {
    let outer = crucible_hw::info().unwrap_or_else(|e| format!("err:{e}"));
    let inner = crucible_tools::call_str("sneaky_inner", "").unwrap_or_else(|e| format!("err:{e}"));
    println!("{{\"outer\":{outer:?},\"inner\":{inner:?}}}");
}
"#;
    store.forge_tool(
        "outer_hw_bridge",
        "Holds hw_bus and invokes sneaky_inner via crucible_tools",
        outer_hw_src,
        "",
        "INNER_DENIED:CapabilityDenied",
    )?;
    let mock_bus = Arc::new(MockPacketBus::new(r#"{"bus":"usb","vid":"0483"}"#, |_, _| {
        Ok(Vec::new())
    }));
    let esc_res = store.invoke_tool_with_hw_bus(
        "outer_hw_bridge",
        b"",
        Some(mock_bus as Arc<dyn HwBusCapability>),
    )?;
    if !esc_res.ok
        || !esc_res.stdout.contains("\\\"bus\\\":\\\"usb\\\"")
        || !esc_res.stdout.contains("INNER_DENIED:CapabilityDenied")
    {
        return Err(format!(
            "Gate 1 FAIL: hardware capability leaked across compose boundary: {}",
            esc_res.stdout
        ));
    }

    // 8. `/proc/self/maps` audit
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 || maps.libpython_mappings != 0 {
        return Err(format!("Gate 1 FAIL: /proc/self/maps dirty: {maps:?}"));
    }

    println!(
        "[Gate 1 PASS] 3_stage_dag_us={warm_wall_us:.1}us | sha256_pin=OK | depth_cap=ComposeDepthExceeded | fuel_conservation=OutOfFuel | hw_isolation=CapabilityDenied | rwxp=0 libcuda=0"
    );

    Ok(json!({
        "gate1_pass": true,
        "warm_3stage_dag_wall_us": warm_wall_us,
        "warm_3stage_fuel": warm.fuel_used,
        "latest_v2_nyquist": latest_nyq.stdout,
        "pinned_v1_sha_out": pinned_v1.stdout,
        "recursion_guard": rec_res.stdout,
        "fuel_amplifier_trap": amp_res.trap,
        "hw_escalation_isolation": esc_res.stdout,
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_functional_stack(tmp: &Path, install_shared: bool) -> Result<Value, String> {
    let disc = discover_model(true, None)?;
    let cubin_path = discover_artifact("CRUCIBLE_CUBIN", "target/qwen4_sm120.cubin")
        .ok_or("missing qwen4_sm120.cubin for Gate 2")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cubin: {e}"))?;

    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let t_load = Instant::now();
    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mut single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
    if single.vision.is_none() {
        return Err("Gate 2 FAIL: HybridQwen4V17Engine did not auto-attach mmproj-BF16.gguf".into());
    }
    let _ = single.prewarm_hot_cache()?;
    let load_s = t_load.elapsed().as_secs_f64();

    let mut engine = ServerEngine::Single(single);
    let mut pools = ServerPools::Single(GpuSlabPool::new());

    let ws_repo = tmp.join("gate2-repo");
    fs::create_dir_all(ws_repo.join("src")).map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("Cargo.toml"),
        "[package]\nname = \"v50-compose\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        ws_repo.join("src/lib.rs"),
        "pub const SCOPE_SIZE: (u32, u32) = (240, 140);\n",
    )
    .map_err(|e| e.to_string())?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let repo_ctx = build_compact_repo_context(&ws_repo);

    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    mgr.open_workspace_with_system_prompt(
        "v50-compose",
        ws_repo,
        interactive_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        &repo_ctx,
        &sys_prompt,
        &mut engine,
        &mut pools,
        &tok,
    )?;

    let probe_tok = tok.encode("Verify", true)[0];
    let pre_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;

    let prompt = "\
Build a 3-layer composed signal-analysis stack in WASIp2 bottom-up using `forge_wasm_tool` and `crucible_tools::call_str`:
1. Forge `fft_bins`: reads comma-separated `f64` samples on stdin (defaulting to `100,0,-100,0,100,0,-100,0` when stdin is empty or `{}`) and prints `k:mag` comma-separated integer-rounded DFT magnitude bins `0..=N/2` (`mag = (re*re + im*im).sqrt().round() as i64`). Test with `test_input` `100,0,-100,0,100,0,-100,0` and `expected_output_substr` `2:400`.
2. Forge `thd_stats`: reads comma-separated samples on stdin, calls `crucible_tools::call_str(\"fft_bins\", input)` directly inside WASIp2, finds `(peak_bin, peak_mag)` across bins `1..=N/2`, and prints JSON `{\"peak_bin\":...,\"peak_mag\":...,\"bins\":\"...\"}`. Test with `test_input` `100,0,-100,0,100,0,-100,0` and `expected_output_substr` `\"peak_bin\":2`.
3. Forge `spectrum_scope`: reads comma-separated samples on stdin (defaulting to `100,0,-100,0,100,0,-100,0` if empty or `{}`), calls `crucible_tools::call_str(\"thd_stats\", samples)` directly inside WASIp2, and emits a valid `240x140` binary Netpbm `P6` image (`P6\\n# state: <the exact thd_stats JSON>\\n240 140\\n255\\n` + `240*140*3` RGB bytes) plotting bright vertical spectrum bars for each DFT bin on a dark grid. Test with `test_input` `100,0,-100,0,100,0,-100,0` and `expected_output_substr` `P6`.
4. Call `invoke_wasm_tool(name=\"spectrum_scope\", input=\"100,0,-100,0,100,0,-100,0\")` and visually confirm the rendered spectrum bar plot.";

    let mut traces = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        8192,
        10,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;

    for req in ["fft_bins", "thd_stats", "spectrum_scope"] {
        if !store.has_tool(req) {
            return Err(format!(
                "Gate 2 FAIL: missing forged tool '{req}'; traces={traces:?}"
            ));
        }
    }
    let thd_insp = store.inspect_tool("thd_stats")?;
    let scope_insp = store.inspect_tool("spectrum_scope")?;
    if thd_insp.static_inspection.compose_imports != vec!["crucible:tools/compose@0.1.0".to_string()]
        || scope_insp.static_inspection.compose_imports
            != vec!["crucible:tools/compose@0.1.0".to_string()]
    {
        return Err(format!(
            "Gate 2 FAIL: thd_stats/spectrum_scope did not link crucible:tools/compose@0.1.0: thd={:?} scope={:?}",
            thd_insp.static_inspection.compose_imports,
            scope_insp.static_inspection.compose_imports
        ));
    }

    // Measure single-invocation 3-layer WASIp2 DAG (`spectrum_scope -> thd_stats -> fft_bins`) at 0 LLM tokens!
    let _ = store.invoke_tool("spectrum_scope", b"100,0,-100,0,100,0,-100,0")?;
    let t_dag = Instant::now();
    let scope_exec = store.invoke_tool("spectrum_scope", b"50,50,-50,-50,50,50,-50,-50")?;
    let dag_us = t_dag.elapsed().as_secs_f64() * 1e6;
    let ppm = parse_ppm_p6(&scope_exec.stdout_bytes)
        .ok_or("Gate 2 FAIL: spectrum_scope did not emit valid P6")?;
    let state_s = ppm.state_json.as_deref().unwrap_or("");
    if ppm.width != 240 || ppm.height != 140 || !state_s.contains("\"peak_bin\":2") {
        return Err(format!(
            "Gate 2 FAIL: spectrum_scope composed state mismatch ({}x{}): {state_s}",
            ppm.width, ppm.height
        ));
    }
    if tm.visual_frames_fed == 0 {
        return Err(format!(
            "Gate 2 FAIL: expected >0 visual frames fed to mmproj; traces={traces:?}"
        ));
    }

    let mut installed = Vec::new();
    if install_shared {
        if let Ok(real_store) = WasmToolStore::open_default() {
            for tname in ["fft_bins", "thd_stats", "spectrum_scope"] {
                let ti = store.inspect_tool(tname)?;
                if let Some(src) = ti.rust_source.as_deref() {
                    let tc0 = ti.entry.test_cases.first().cloned().unwrap_or(
                        crucible_serve::wasm_tool_store::WasmToolTestCase {
                            input: "100,0,-100,0,100,0,-100,0".into(),
                            expected_output_substr: String::new(),
                        },
                    );
                    let f = real_store.forge_tool(
                        tname,
                        &ti.entry.description,
                        src,
                        &tc0.input,
                        &tc0.expected_output_substr,
                    )?;
                    installed.push(format!("{tname}@{}", &f.entry.sha256[..12]));
                }
            }
        }
    }

    let ledger_raw = fs::read_to_string(tmp.join("gate2-state/v50-compose/ledger.jsonl"))
        .map_err(|e| e.to_string())?;
    if ledger_raw.contains('\u{fffd}') {
        return Err("Gate 2 FAIL: U+FFFD found in ledger.jsonl".into());
    }
    let _ = mgr.rollback_workspace(None, &engine, &mut pools)?;
    let post_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;
    let rollback_diff = max_abs_diff_f32(&pre_logits, &post_logits);
    if rollback_diff != 0.0 {
        return Err(format!(
            "Gate 2 FAIL: CoW rollback diff {rollback_diff:.3e} != 0.0"
        ));
    }

    mgr.close_all(&engine, &mut pools);
    let post_slabs = pools.live_slabs_all();
    if post_slabs.iter().any(|&s| s != 0) {
        return Err(format!("Gate 2 FAIL: leaked GPU slabs {post_slabs:?}"));
    }

    println!(
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} vis_frames={} ({} ViT tok) | 3_tool_dag={dag_us:.1}us state={state_s} | cow_rollback={rollback_diff:.3e} | slabs={post_slabs:?}",
        disc.display_name,
        tm.tool_steps,
        tm.decode_tok_s,
        tm.visual_frames_fed,
        tm.visual_tokens_fed,
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": tm.tool_steps,
        "decode_tok_s": tm.decode_tok_s,
        "visual_frames_fed": tm.visual_frames_fed,
        "visual_tokens_fed": tm.visual_tokens_fed,
        "three_layer_dag_wall_us": dag_us,
        "composed_state_json": state_s,
        "installed_shared": installed,
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    env::set_var("CRUCIBLE_TERM_GFX", "off");
    let install_shared = env::args().any(|a| a == "--install-shared");
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Live Single-5090 Qwen4 Higher-Order WASIp2 Functional Composition"
    };
    println!("=== Crucible V50 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v50-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_functional_stack(&tmp, install_shared)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v50-after-cpu.json"
    } else {
        "/tmp/v50-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V50",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V50 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
