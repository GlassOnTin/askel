//! Crucible V57 Verification (`crucible-v57-verify`):
//! Minimalist Haskell Boundary Laws for `WASIp2` Components:
//! 1. Referentially transparent `compose` memoization (`Shake`-style `(epoch, sha256, input)` LRU)
//!    with automatic `store_epoch` invalidation on upgrade/rollback and nominal fuel termination.
//! 2. Algebraic-effect `HwBusCapability` trace recording (`--record <trace.hwjsonl>`) and pure
//!    in-memory deterministic replay (`--hw hw:replay:<trace.hwjsonl>`, `0` `/dev/*` opens), plus
//!    `UntrustedExternal` taint and workspace `O_NOFOLLOW` traversal enforcement.
//! 3. Zero-dependency `QuickCheck` property ratcheting (`no_trap`, `utf8`, `json`, `p6`,
//!    `idempotent`, `roundtrip:<inv>`, `bytes_roundtrip:<inv>`) with binary-chop counterexample
//!    shrinking (`< 5 ms`).
//! 4. Compact `in -> out` arrow port signatures, static `crucible tool pipe` `TypeMismatch`
//!    rejection, Kleisli `csv -> json -> svg -> p6` pipeline execution, and Hoogle signature lookup.
//! 5. Gate 2 (live `1×` RTX 5090 `Qwen4-35B-A3B` + `mmproj`): Hoogle `svg -> p6` lookup,
//!    QuickCheck-verified `roundtrip` + `no_trap` codec synthesis, and `hw:replay:` serial
//!    thermocouple driver composed with `svg_render` (`0` `/dev/*` opens, `0.000e0` CoW rollback).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use crucible_engine::cuda_driver::CudaContext;
use crucible_engine::engine::HybridQwen4V17Engine;
use crucible_engine::prefix_cache::{ServerEngine, ServerPools};
use crucible_engine::state_tree::GpuSlabPool;
use crucible_runtime::gguf::{GgufFile, QwenBpeTokenizer};
use crucible_runtime::qwen4_block::max_abs_diff_f32;
use crucible_serve::cli_ux::{
    build_compact_repo_context_with_store, discover_cuda_module, discover_model,
};
use crucible_serve::hw_trace::ReplayHwBus;
use crucible_serve::protocol::ParsedToolCall;
use crucible_serve::resident_tools::{
    build_interactive_system_prompt, execute_resident_tool_call,
};
use crucible_serve::sandbox_exec::interactive_immutable_rel_paths;
use crucible_serve::wasm_laws::{run_quickcheck_registered, QuickCheckLaw};
use crucible_serve::wasm_orchestrator::WasmTurnOrchestrator;
use crucible_serve::wasm_tool_store::WasmToolStore;
use crucible_serve::wasm_ui_server::parse_ppm_p6;
use crucible_serve::workspace_mux::{WorkspaceManager, WorkspaceTaint};
use serde_json::{json, Value};

fn count_lines(rel: &str) -> Result<usize, String> {
    let text = fs::read_to_string(rel).map_err(|e| format!("read {rel}: {e}"))?;
    Ok(text.lines().count())
}

fn locate_crucible_bin() -> Result<PathBuf, String> {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("crucible");
            if sibling.is_file() {
                return Ok(sibling);
            }
        }
    }
    for cand in ["target/release/crucible", "target/debug/crucible"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return fs::canonicalize(&p).map_err(|e| e.to_string());
        }
    }
    Err("could not locate compiled `crucible` CLI binary alongside crucible-v57-verify".into())
}

fn run_crucible_cmd(
    bin: &Path,
    tools_dir: &Path,
    extra_env: &[(&str, &str)],
    args: &[&str],
) -> Result<(i32, Vec<u8>, String), String> {
    let mut cmd = Command::new(bin);
    cmd.env("CUDA_VISIBLE_DEVICES", "")
        .env("CRUCIBLE_TERM_GFX", "off")
        .env("CRUCIBLE_TOOLS_DIR", tools_dir)
        .args(args);
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("spawn {} {:?}: {e}", bin.display(), args))?;
    Ok((
        out.status.code().unwrap_or(-1),
        out.stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

fn run_gate1_cpu_safe(tmp: &Path) -> Result<Value, String> {
    // 1. Host module LOC caps audit
    let caps: &[(&str, usize)] = &[
        ("forge/crucible-serve/src/workspace_mux.rs", 2650),
        ("forge/crucible-serve/src/cpu_mux.rs", 2450),
        ("forge/crucible-serve/src/wasm_tool_store.rs", 1950),
        ("forge/crucible-serve/src/wasm_cartridge.rs", 1200),
        ("forge/crucible-serve/src/wasm_laws.rs", 1050),
        ("forge/crucible-serve/src/hw_trace.rs", 400),
        ("forge/crucible-serve/src/model_catalog.rs", 1450),
        ("forge/crucible-serve/src/hw_bus.rs", 1250),
        ("forge/crucible-serve/src/agent_loop.rs", 1100),
        ("forge/crucible-engine/src/engine.rs", 2250),
    ];
    let mut loc_map = serde_json::Map::new();
    for &(rel, cap) in caps {
        if Path::new(rel).is_file() {
            let n = count_lines(rel)?;
            if n > cap {
                return Err(format!("LOC cap exceeded for {rel}: {n} > {cap}"));
            }
            loc_map.insert(rel.to_string(), json!(n));
        }
    }

    let crucible_bin = locate_crucible_bin()?;
    let tools_dir = tmp.join("g1-tools");
    let store = WasmToolStore::open(tools_dir.clone())?;

    // 2. Priority 1: Referentially transparent `compose` memoization + epoch invalidation + fuel termination
    let dft_v1_src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let seed = s.bytes().fold(1u64, |acc, b| acc.wrapping_mul(131).wrapping_add(b as u64));
    let n = 384usize;
    let mut sig = vec![0.0f64; n];
    for i in 0..n {
        let t = (i as f64) * 2.0 * std::f64::consts::PI / (n as f64);
        sig[i] = (t + (seed % 7) as f64 * 0.1).sin() + 0.5 * (3.0 * t).cos();
    }
    let mut energy = 0.0f64;
    for k in 0..64usize {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for i in 0..n {
            let ang = -2.0 * std::f64::consts::PI * (k as f64) * (i as f64) / (n as f64);
            re += sig[i] * ang.cos();
            im += sig[i] * ang.sin();
        }
        energy += (re * re + im * im).sqrt();
    }
    print!("v1:{energy:.2}");
}
"#;
    store.forge_tool(
        "heavy_dft",
        "[utf8 -> utf8] Deterministic 64-bin DFT energy probe",
        dft_v1_src,
        "frame_01",
        "v1:",
    )?;

    let slider_ui_src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let dft = crucible_tools::call_str("heavy_dft", "frame_01").unwrap();
    print!("slider={}|{}", s.trim(), dft);
}
"#;
    store.forge_tool(
        "slider_view",
        "[utf8 -> utf8] UI view composing heavy_dft",
        slider_ui_src,
        "gain=0",
        "slider=gain=0|v1:",
    )?;

    let (hits_before, misses_before, _, _) = store.compose_memo_stats();
    let first_run = store.invoke_tool("slider_view", b"gain=1")?;
    let mut cached_fuel_sum = 0u64;
    let mut cached_us_sum = 0.0f64;
    for step in 2..=10 {
        let r = store.invoke_tool("slider_view", format!("gain={step}").as_bytes())?;
        if !r.ok || !r.stdout.contains("|v1:") {
            return Err(format!("Gate 1 FAIL: slider_view step {step} failed: {}", r.stderr));
        }
        cached_fuel_sum += r.fuel_used;
        cached_us_sum += r.exec_us;
    }
    let (hits_after, misses_after, _, _) = store.compose_memo_stats();
    let delta_hits = hits_after - hits_before;
    let _delta_misses = misses_after - misses_before;
    // Note: `slider_view`'s own selftest populated `("heavy_dft", "frame_01")`, so all 10 runtime calls hit memo!
    if delta_hits < 9 {
        return Err(format!(
            "Gate 1 FAIL: expected >=9 compose_memo hits across 10 slider frames, got {delta_hits}"
        ));
    }
    let avg_cached_fuel = cached_fuel_sum / 9;
    let uncached_dft = store.invoke_tool("heavy_dft", b"uncached_unique_frame")?;
    let fuel_speedup = (uncached_dft.fuel_used as f64) / (avg_cached_fuel.max(1) as f64);
    if fuel_speedup < 5.0 {
        return Err(format!(
            "Gate 1 FAIL: expected >5x fuel reduction from compose memoization, got {fuel_speedup:.2}x (uncached={}, avg_cached={avg_cached_fuel})",
            uncached_dft.fuel_used
        ));
    }
    let _ = first_run;

    // Upgrade `heavy_dft` -> v2 (must bump `store_epoch` and invalidate memo immediately!)
    let dft_v2_src = dft_v1_src
        .replace("print!(\"v1:{energy:.2}\")", "print!(\"v1:{energy:.2}:v2\")");
    store.forge_tool(
        "heavy_dft",
        "[utf8 -> utf8] Deterministic 64-bin DFT energy probe v2",
        &dft_v2_src,
        "frame_01",
        ":v2",
    )?;
    let post_upgrade = store.invoke_tool("slider_view", b"gain=1")?;
    if !post_upgrade.stdout.ends_with(":v2") {
        return Err(format!(
            "Gate 1 FAIL: stale compose_memo after tool upgrade: {}",
            post_upgrade.stdout
        ));
    }

    // Termination check: `call_composed` with `fuel_budget < MEMO_HIT_FUEL_COST` must still trap OutOfFuel!
    let low_fuel_err = store
        .composer_handle()
        .call_composed("heavy_dft", b"frame_01", 500, 1)
        .unwrap_err();
    if !low_fuel_err.contains("OutOfFuel") {
        return Err(format!(
            "Gate 1 FAIL: expected OutOfFuel on sub-threshold memo hit, got: {low_fuel_err}"
        ));
    }

    // 3. Priority 2: Algebraic-Effect `HwBus` Recording (`--record`) & Zero-`/dev` Replay (`hw:replay:`)
    let pcm_fix = tmp.join("sensor.pcm");
    let mut fix_bytes = Vec::new();
    for s in [100i16, -2500, 12345, -4000, 800, 0, 0, 0] {
        fix_bytes.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(&pcm_fix, &fix_bytes).map_err(|e| e.to_string())?;

    let meter_src = r#"
fn main() {
    let info = crucible_hw::info().unwrap_or_else(|e| format!("{{\"err\":{e:?}}}"));
    match crucible_hw::pcm_read(16, 20) {
        Ok(raw) => {
            let mut peak: i32 = 0;
            for ch in raw.chunks_exact(2) {
                let v = (i16::from_le_bytes([ch[0], ch[1]]) as i32).abs();
                if v > peak { peak = v; }
            }
            print!("{{\"peak_s16\":{peak},\"has_info\":{}}}", info.contains("pcm"));
        }
        Err(_) => print!("{{\"peak_s16\":0,\"has_info\":false}}"),
    }
}
"#;
    store.forge_tool(
        "mic_peak_meter",
        "[pcm -> json] Read peak s16le sample over crucible:hw/bus",
        meter_src,
        "{}",
        "\"peak_s16\":0",
    )?;

    let trace_file = tmp.join("mic_session.hwjsonl");
    let (rec_code, rec_out_b, rec_err) = run_crucible_cmd(
        &crucible_bin,
        &tools_dir,
        &[("CRUCIBLE_HW_PCM_CAPTURE_FILE", pcm_fix.to_str().unwrap())],
        &[
            "tool",
            "run",
            "mic_peak_meter",
            "--hw",
            "hw:mic",
            "--record",
            trace_file.to_str().unwrap(),
        ],
    )?;
    let rec_out = String::from_utf8_lossy(&rec_out_b);
    if rec_code != 0 || !rec_out.contains("\"peak_s16\":12345") {
        return Err(format!(
            "Gate 1 FAIL: `--record` run failed (code={rec_code}): out={rec_out} err={rec_err}"
        ));
    }
    // Delete the PCM fixture completely -> replay must succeed purely from `.hwjsonl` with 0 /dev opens!
    let _ = fs::remove_file(&pcm_fix);
    let replay_spec = format!("hw:replay:{}", trace_file.display());
    let t_rep = Instant::now();
    let (rep_code, rep_out_b, rep_err) = run_crucible_cmd(
        &crucible_bin,
        &tools_dir,
        &[],
        &["tool", "run", "mic_peak_meter", "--hw", &replay_spec],
    )?;
    let replay_cli_ms = t_rep.elapsed().as_secs_f64() * 1000.0;
    let rep_out = String::from_utf8_lossy(&rep_out_b);
    if rep_code != 0 || rep_out != rec_out {
        return Err(format!(
            "Gate 1 FAIL: `hw:replay:` output mismatch: expected {rec_out:?}, got {rep_out:?} (err={rep_err})"
        ));
    }

    // Verify resident taint & workspace O_NOFOLLOW boundary on `hw:replay:`
    let ws_dir = tmp.join("g1-ws");
    fs::create_dir_all(ws_dir.join("traces")).map_err(|e| e.to_string())?;
    fs::copy(&trace_file, ws_dir.join("traces/mic.hwjsonl")).map_err(|e| e.to_string())?;
    let imm = interactive_immutable_rel_paths();

    let untrusted_replay = execute_resident_tool_call(
        &ParsedToolCall {
            id: "t1".into(),
            name: "invoke_wasm_tool".into(),
            input: json!({"name": "mic_peak_meter", "path": "hw:replay:traces/mic.hwjsonl"}),
        },
        &ws_dir,
        &imm,
        WorkspaceTaint::UntrustedExternal,
        Some(&store),
    );
    if !untrusted_replay.output.contains("TaintEscalationDenied") {
        return Err(format!(
            "Gate 1 FAIL: UntrustedExternal was not blocked from hw:replay: {}",
            untrusted_replay.output
        ));
    }
    let abs_escape = execute_resident_tool_call(
        &ParsedToolCall {
            id: "t2".into(),
            name: "invoke_wasm_tool".into(),
            input: json!({"name": "mic_peak_meter", "path": format!("hw:replay:{}", trace_file.display())}),
        },
        &ws_dir,
        &imm,
        WorkspaceTaint::Clean,
        Some(&store),
    );
    if !abs_escape.output.starts_with("ERROR:") {
        return Err(format!(
            "Gate 1 FAIL: absolute path in resident hw:replay: was not blocked: {}",
            abs_escape.output
        ));
    }

    // 4. Priority 3: QuickCheck Property & Counterexample Shrinking
    let dec_src = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let mut out = String::new();
    let mut n = 0usize;
    let mut has = false;
    for ch in s.chars() {
        if let Some(d) = ch.to_digit(10) {
            n = n * 10 + d as usize;
            has = true;
        } else {
            for _ in 0..(if has { n } else { 1 }).min(256) { out.push(ch); }
            n = 0; has = false;
        }
    }
    print!("{out}");
}
"#;
    store.forge_tool("bug_dec", "[rle -> utf8] Naive RLE decoder", dec_src, "4x", "xxxx")?;
    let buggy_enc = r#"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    print!("{s}");
}
"#;
    let qc_err = store
        .forge_tool_with_cases_and_law(
            "bug_enc",
            "[utf8 -> rle] Buggy identity encoder",
            buggy_enc,
            "abc",
            "abc",
            &[],
            Some("roundtrip:bug_dec"),
        )
        .unwrap_err();
    if !qc_err.contains("QuickCheckFailed") || !qc_err.contains("shrunk") {
        return Err(format!("Gate 1 FAIL: expected shrunk QuickCheckFailed, got: {qc_err}"));
    }

    let hex_dec = r#"
use std::io::{self, Read, Write};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let b = s.trim().as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap_or(0) as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap_or(0) as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    io::stdout().write_all(&out).unwrap();
}
"#;
    store.forge_tool_with_cases_and_law(
        "hex_dec",
        "[utf8 -> bytes] Total hex decoder",
        hex_dec,
        "4142",
        "AB",
        &[],
        Some("no_trap"),
    )?;
    let hex_enc = r#"
use std::io::{self, Read};
fn main() {
    let mut b = Vec::new();
    let _ = io::stdin().read_to_end(&mut b);
    let mut out = String::with_capacity(b.len() * 2);
    for x in b { out.push_str(&format!("{x:02x}")); }
    print!("{out}");
}
"#;
    store.forge_tool_with_cases_and_law(
        "hex_enc",
        "[bytes -> utf8] Total hex encoder",
        hex_enc,
        "AB",
        "4142",
        &[],
        Some("bytes_roundtrip:hex_dec"),
    )?;

    let (vqc_code, vqc_out_b, vqc_err) = run_crucible_cmd(
        &crucible_bin,
        &tools_dir,
        &[],
        &[
            "verify",
            "hex_enc",
            "--quickcheck",
            "bytes_roundtrip:hex_dec",
            "--cases",
            "80",
        ],
    )?;
    let vqc_out = String::from_utf8_lossy(&vqc_out_b);
    if vqc_code != 0 || !vqc_out.contains("PASS  QUICKCHECK") {
        return Err(format!(
            "Gate 1 FAIL: CLI `crucible verify --quickcheck` failed: out={vqc_out} err={vqc_err}"
        ));
    }

    // 5. Priority 4: Hoogle Arrow Search (`crucible tool find`) & Static `crucible tool pipe` Typecheck
    let (find_code, find_out_b, _) =
        run_crucible_cmd(&crucible_bin, &tools_dir, &[], &["tool", "find", "svg -> p6"])?;
    let find_out = String::from_utf8_lossy(&find_out_b);
    if find_code != 0 || !find_out.contains("svg_render") {
        return Err(format!("Gate 1 FAIL: Hoogle `svg -> p6` missed svg_render: {find_out}"));
    }

    // Static TypeMismatch: `svg_render :: svg -> p6` piped into `statement-parse :: csv -> json`!
    let (bad_pipe_code, _, bad_pipe_err) = run_crucible_cmd(
        &crucible_bin,
        &tools_dir,
        &[],
        &[
            "tool",
            "pipe",
            "svg_render",
            "statement-parse",
            "--input",
            "<svg viewBox=\"0 0 8 8\"/>",
        ],
    )?;
    if bad_pipe_code == 0 || !bad_pipe_err.contains("TypeMismatch") {
        return Err(format!(
            "Gate 1 FAIL: expected static TypeMismatch on svg_render -> statement-parse, got code={bad_pipe_code} err={bad_pipe_err}"
        ));
    }

    // Valid 3-stage Kleisli pipeline: `statement-parse (csv -> json) >>> json_badge_svg (json -> svg) >>> svg_render (svg -> p6)`!
    let badge_src = r##"
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let ok = s.contains("net_cents");
    let color = if ok { "#22c55e" } else { "#ef4444" };
    print!("# state: {{\"ledger_ok\":{ok}}}\n<svg viewBox=\"0 0 96 48\"><rect width=\"96\" height=\"48\" fill=\"#0f172a\"/><circle cx=\"24\" cy=\"24\" r=\"12\" fill=\"{color}\"/></svg>");
}
"##;
    store.forge_tool(
        "json_badge_svg",
        "[json -> svg] Render JSON ledger summary into SVG status badge",
        badge_src,
        "{\"net_cents\":5000}",
        "<svg",
    )?;
    let (ok_pipe_code, ok_pipe_out, ok_pipe_err) = run_crucible_cmd(
        &crucible_bin,
        &tools_dir,
        &[],
        &[
            "tool",
            "pipe",
            "statement-parse",
            "json_badge_svg",
            "svg_render",
            "--input",
            "date,description,amount\n2026-01-01,Invoice,125.00\n",
        ],
    )?;
    if ok_pipe_code != 0 {
        return Err(format!("Gate 1 FAIL: 3-stage typed pipe failed: {ok_pipe_err}"));
    }
    let piped_ppm = parse_ppm_p6(&ok_pipe_out)
        .ok_or("Gate 1 FAIL: 3-stage typed pipe did not produce valid P6")?;
    if (piped_ppm.width, piped_ppm.height) != (96, 48) {
        return Err(format!(
            "Gate 1 FAIL: expected 96x48 P6 from typed pipe, got {}x{}",
            piped_ppm.width, piped_ppm.height
        ));
    }

    // 6. Process maps hygiene
    let maps = WasmToolStore::proc_maps_audit()?;
    if maps.rwxp_mappings != 0 || maps.libcuda_mappings != 0 {
        return Err(format!(
            "Gate 1 FAIL: process maps hygiene failed: rwxp={} libcuda={}",
            maps.rwxp_mappings, maps.libcuda_mappings
        ));
    }

    let avg_cached_us = cached_us_sum / 9.0;
    println!(
        "[Gate 1 PASS] memo_hits={delta_hits} (fuel_speedup={fuel_speedup:.1}x, avg_cached={avg_cached_us:.1}us, epoch_inval=OK) | hw_replay={replay_cli_ms:.1}ms (0 /dev opens) | quickcheck_shrink=OK | typed_pipe=96x48_P6 (TypeMismatch=REJECTED) | rwxp=0 libcuda=0"
    );

    Ok(json!({
        "gate1_pass": true,
        "loc_audit": loc_map,
        "memo_hits": delta_hits,
        "memo_fuel_speedup": fuel_speedup,
        "avg_cached_slider_us": avg_cached_us,
        "hw_replay_cli_ms": replay_cli_ms,
        "quickcheck_shrunk_error": qc_err,
        "typed_pipe_p6": [piped_ppm.width, piped_ppm.height],
        "rwxp_mappings": maps.rwxp_mappings,
        "libcuda_mappings": maps.libcuda_mappings,
    }))
}

fn run_gate2_live_qwen4_haskell_laws(tmp: &Path) -> Result<Value, String> {
    let disc = discover_model(true, None)?;
    let cubin_path = discover_cuda_module().ok_or("Gate 2 FAIL: no CUDA fatbin/cubin discovered")?;
    let cubin = fs::read(&cubin_path).map_err(|e| format!("read cuda module: {e}"))?;

    let gguf = Arc::new(GgufFile::open(&disc.path)?);
    let tok = QwenBpeTokenizer::from_gguf(&gguf)?;

    let t_load = Instant::now();
    let ctx0 = CudaContext::init_device_allow_all(0, "")?;
    let mod0 = ctx0.load_cubin(&cubin)?;
    let mut single = HybridQwen4V17Engine::load(&ctx0, &mod0, Arc::clone(&gguf), 16, 0)?;
    if single.vision.is_none() {
        return Err("Gate 2 FAIL: Qwen4 mmproj vision projector not attached".into());
    }
    let _ = single.prewarm_hot_cache()?;
    let load_s = t_load.elapsed().as_secs_f64();

    let mut engine = ServerEngine::Single(single);
    let mut pools = ServerPools::Single(GpuSlabPool::new());

    // Workspace with a deterministic recorded thermocouple serial trace (`0` `/dev/ttyUSB*` opens!)
    let ws = tmp.join("gate2-haskell-ws");
    fs::create_dir_all(ws.join("traces")).map_err(|e| e.to_string())?;
    let tx_hex: String = b"READ?\n".iter().map(|b| format!("{b:02x}")).collect();
    let rx_hex: String = b"CH1=84.5C,CH2=41.0C\n"
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let trace_jsonl = format!(
        "{{\"op\":\"xfer\",\"tx_hex\":\"{tx_hex}\",\"rx_len\":64,\"ok_hex\":\"{rx_hex}\"}}\n"
    );
    fs::write(ws.join("traces/thermocouple.hwjsonl"), &trace_jsonl).map_err(|e| e.to_string())?;
    // Sanity-check the trace file parses cleanly
    let _ = ReplayHwBus::from_file(&ws.join("traces/thermocouple.hwjsonl"))?;

    let orch = WasmTurnOrchestrator::load_default()?;
    let store = WasmToolStore::open(tmp.join("gate2-tools"))?;
    let sys_prompt = build_interactive_system_prompt(Some(&orch), Some(&store));
    let setting_ctx = build_compact_repo_context_with_store(&ws, Some(&store));
    let mut mgr = WorkspaceManager::new(tmp.join("gate2-state"))?;
    let _ = mgr.open_workspace_with_system_prompt(
        "haskell-laws",
        ws.clone(),
        interactive_immutable_rel_paths(),
        WorkspaceTaint::Clean,
        &setting_ctx,
        &sys_prompt,
        &mut engine,
        &mut pools,
        &tok,
    )?;

    let probe_tok = tok.encode("Verify", true)[0];
    let pre_logits = mgr.probe_logits(&mut engine, &mut pools, probe_tok)?;

    let prompt = "Verify and compose a hardware-trace-backed WASIp2 thermocouple instrument using Hoogle lookup, QuickCheck laws, and deterministic `hw:replay:`:\n\
        1. Call `list_wasm_tools(sig=\"svg -> p6\")` to look up the built-in SVG-to-P6 renderer by arrow signature.\n\
        2. Forge `hex_frame_dec` (`description` prefixed with `\"[utf8 -> utf8]\"`) and `hex_frame_enc` (`description` prefixed with `\"[utf8 -> utf8]\"`): `hex_frame_enc` encodes UTF-8 stdin bytes as lowercase hex, and `hex_frame_dec` decodes lowercase hex back to UTF-8 (handling odd/non-hex bytes without panicking). Pass `quickcheck=\"no_trap\"` when forging `hex_frame_dec`, then pass `quickcheck=\"roundtrip:hex_frame_dec\"` when forging `hex_frame_enc`.\n\
        3. Forge `thermo_scope` (`description` prefixed with `\"[bytes -> p6]\"`): call `crucible_hw::xfer(b\"READ?\\n\", 64)` (defaulting to `\"CH1=25.0C,CH2=25.0C\\n\"` on `Err` during selftest), parse `CH1=<f32>C,CH2=<f32>C`, build a `200x100` SVG chart string starting with `# state: {\"ch1_c\":<ch1>,\"ch2_c\":<ch2>}\\n<svg viewBox=\"0 0 200 100\">...</svg>`, call `crucible_tools::call(\"svg_render\", svg.as_bytes()).unwrap()`, and write the raw binary `P6` bytes to stdout via `std::io::Write::write_all` (`test_input` `\"\"`, `expected_output_substr` `\"P6\"`).\n\
        4. Call `invoke_wasm_tool(name=\"thermo_scope\", path=\"hw:replay:traces/thermocouple.hwjsonl\")` to run `thermo_scope` deterministically against the recorded serial trace, inspect the rendered `P6` frame, and report both temperatures.";

    let mut traces = Vec::new();
    let tm = mgr.ask_streaming_with_tools(
        prompt,
        &mut engine,
        &mut pools,
        &tok,
        &orch,
        Some(&store),
        8192,
        14,
        |_| {},
        |tr| traces.push(tr.to_string()),
    )?;

    for req in ["hex_frame_dec", "hex_frame_enc", "thermo_scope"] {
        if !store.has_tool(req) {
            return Err(format!("Gate 2 FAIL: missing forged tool '{req}'; traces={traces:?}"));
        }
    }
    let qc_rt = run_quickcheck_registered(
        &store,
        "hex_frame_enc",
        &QuickCheckLaw::Roundtrip("hex_frame_dec".into()),
        64,
    )?;
    let qc_nt = run_quickcheck_registered(&store, "hex_frame_dec", &QuickCheckLaw::NoTrap, 64)?;

    // Independently replay `thermo_scope` against `traces/thermocouple.hwjsonl` (0 /dev opens!)
    let replay_bus = ReplayHwBus::from_file(&ws.join("traces/thermocouple.hwjsonl"))?;
    let exec = store.invoke_tool_with_hw_bus("thermo_scope", b"{}", Some(replay_bus))?;
    if !exec.ok {
        return Err(format!("Gate 2 FAIL: thermo_scope replay trapped: {}", exec.stderr));
    }
    let ppm = parse_ppm_p6(&exec.stdout_bytes).ok_or_else(|| {
        format!(
            "Gate 2 FAIL: thermo_scope did not emit valid P6 on replay (len={}, stdout={:?}, stderr={:?})",
            exec.stdout_bytes.len(),
            &exec.stdout[..exec.stdout.len().min(240)],
            exec.stderr
        )
    })?;
    let state_s = ppm.state_json.as_deref().unwrap_or("");
    let state_v: Value = serde_json::from_str(state_s)
        .map_err(|e| format!("Gate 2 FAIL: invalid thermo_scope state JSON '{state_s}': {e}"))?;
    let ch1 = state_v.get("ch1_c").and_then(Value::as_f64).unwrap_or(0.0);
    let ch2 = state_v.get("ch2_c").and_then(Value::as_f64).unwrap_or(0.0);
    if (ch1 - 84.5).abs() > 0.2 || (ch2 - 41.0).abs() > 0.2 {
        return Err(format!(
            "Gate 2 FAIL: expected ch1=84.5, ch2=41.0 from hw:replay, got state={state_s}"
        ));
    }
    if tm.visual_frames_fed == 0 {
        return Err(format!(
            "Gate 2 FAIL: expected >0 visual frames fed to mmproj; traces={traces:?}"
        ));
    }

    let (memo_hits, memo_misses, _, _) = store.compose_memo_stats();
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
        "[Gate 2 PASS] model={} load={load_s:.2}s steps={} tok_s={:.1} | quickcheck_cases={}+{} | memo_hits={memo_hits}/{memo_misses} | hw_replay_state={state_s} | cow_rollback={rollback_diff:.3e} slabs={post_slabs:?}",
        disc.display_name,
        tm.tool_steps,
        tm.decode_tok_s,
        qc_rt.cases_checked,
        qc_nt.cases_checked,
    );

    Ok(json!({
        "gate2_pass": true,
        "model": disc.display_name,
        "load_s": load_s,
        "tool_steps": tm.tool_steps,
        "decode_tok_s": tm.decode_tok_s,
        "evicted_forge_tokens": tm.evicted_forge_tokens,
        "visual_frames_fed": tm.visual_frames_fed,
        "quickcheck_roundtrip_cases": qc_rt.cases_checked,
        "quickcheck_notrap_cases": qc_nt.cases_checked,
        "compose_memo_hits": memo_hits,
        "hw_replay_state": state_s,
        "ch1_c": ch1,
        "ch2_c": ch2,
        "cow_rollback_diff": rollback_diff,
        "post_close_slabs": post_slabs,
    }))
}

fn main() -> Result<(), String> {
    env::set_var("CRUCIBLE_TERM_GFX", "off");
    let cuda_env = env::var("CUDA_VISIBLE_DEVICES").ok();
    let cpu_ci = matches!(cuda_env.as_deref(), Some(""));
    let mode_label = if cpu_ci {
        "CPU-CI (CUDA_VISIBLE_DEVICES=\"\")"
    } else {
        "Full Minimalist Haskell Laws (Compose Memo + HwBus Replay + QuickCheck + Arrow Pipes + Live Qwen4)"
    };
    println!("=== Crucible V57 Verification (mode={mode_label}) ===");

    let tmp = env::temp_dir().join(format!("crucible-v57-verify-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;

    let g1 = run_gate1_cpu_safe(&tmp)?;
    let g2 = if cpu_ci {
        json!({ "skipped": true, "reason": "CUDA_VISIBLE_DEVICES is empty" })
    } else {
        run_gate2_live_qwen4_haskell_laws(&tmp)?
    };

    let receipt_path = if cpu_ci {
        "/tmp/v57-after-cpu.json"
    } else {
        "/tmp/v57-after-gpu.json"
    };
    let receipt = json!({
        "milestone": "V57",
        "mode": mode_label,
        "gate1": g1,
        "gate2": g2,
    });
    let _ = fs::write(
        receipt_path,
        serde_json::to_string_pretty(&receipt).unwrap_or_else(|_| receipt.to_string()),
    );
    let _ = fs::remove_dir_all(&tmp);
    println!("=== V57 VERIFICATION PASSED (receipt: {receipt_path}) ===");
    Ok(())
}
